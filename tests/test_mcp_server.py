"""Tests for `memclaw mcp`: what another AI tool can do with the memory,
and what it can't."""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from click.testing import CliRunner
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import Implementation

from memclaw.cli import cli
from memclaw.config import MemclawConfig
from memclaw.mcp_server import build_server
from memclaw.memory import MemoryVault


@pytest.fixture
def vault(tmp_config: MemclawConfig):
    with MemoryVault(tmp_config) as opened:
        yield opened


def _connect(vault: MemoryVault, *, read_only: bool = False, client: str = "Claude Code"):
    return create_connected_server_and_client_session(
        build_server(vault, read_only=read_only),
        client_info=Implementation(name=client, version="1"),
    )


async def _call(session: ClientSession, name: str, **arguments) -> str:
    """The text of a successful call."""
    result = await session.call_tool(name, arguments)
    assert not result.isError, result.content
    return result.content[0].text


async def _call_error(session: ClientSession, name: str, **arguments) -> str:
    result = await session.call_tool(name, arguments)
    assert result.isError, result.content
    return result.content[0].text


# ── Tools offered ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_offers_only_the_three_memory_tools(vault):
    async with _connect(vault) as session:
        tools = {t.name: t for t in (await session.list_tools()).tools}

    assert set(tools) == {"memory_search", "memory_read", "memory_save"}
    guidance = tools["memory_save"].description
    assert "Never save passwords" in guidance and "details of the current project" in guidance


@pytest.mark.asyncio
async def test_read_only_neither_offers_nor_accepts_saving(vault):
    async with _connect(vault, read_only=True) as session:
        tools = {t.name for t in (await session.list_tools()).tools}
        error = await _call_error(session, "memory_save", about="user", content="must not be kept")

    assert tools == {"memory_search", "memory_read"}
    assert "Unknown tool" in error
    assert not vault.config.daily_file().exists()


@pytest.mark.asyncio
async def test_memclaws_other_tools_are_not_reachable(vault):
    async with _connect(vault) as session:
        await _call_error(session, "file_write", file_path="x.md", content="x")
        await _call_error(session, "update_instructions", instruction="x")

    assert not (vault.config.memory_dir / "x.md").exists()


# ── Search ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_search_result_can_be_opened_by_its_path(vault):
    """The note was written by hand, so the search also has to index it."""
    (vault.config.memory_dir / "recipes").mkdir()
    note = vault.config.memory_dir / "recipes" / "bread.md"
    note.write_text("# Bread\n\nSourdough needs 500g flour\n")

    async with _connect(vault) as session:
        found = await _call(session, "memory_search", query="sourdough flour", limit=1)
        assert found.startswith("[recipes/bread.md] (score ")
        assert await _call(session, "memory_read", path="recipes/bread.md") == note.read_text()


@pytest.mark.asyncio
async def test_search_without_matches_and_with_a_bad_limit(vault):
    vault.config.memory_file.unlink()
    async with _connect(vault) as session:
        assert await _call(session, "memory_search", query="anything") == "No matching notes found."
        assert "maximum" in await _call_error(session, "memory_search", query="a", limit=1000)


@pytest.mark.asyncio
async def test_a_whole_number_limit_may_be_a_json_float(vault):
    async with _connect(vault) as session:
        await _call(session, "memory_save", about="user", content="A fact")
        assert "A fact" in await _call(session, "memory_search", query="fact", limit=5.0)


# ── Read ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_read_opens_the_overview(vault):
    async with _connect(vault) as session:
        assert "# Personal Memory" in await _call(session, "memory_read", path="MEMORY.md")


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [
    ".env", ".history/MEMORY-2026-01-01.md", "memclaw.db", "sessions.json", "bot.log",
    "slack/message.md", "Slack/message.md", "whatsapp/message.md", "photo.png",
    "AGENTS.md", "agents.md", "memory/../AGENTS.md",
    "../outside.md", "memory/../../outside.md", "link.md", "{outside}", "~/outside.md", ".",
])
async def test_read_refuses_everything_but_the_notes(vault, path):
    root = vault.config.memory_dir
    outside = root.parent / "outside.md"
    for file in (outside, root / ".env", root / "sessions.json", root / "bot.log", root / "photo.png",
                 root / ".history" / "MEMORY-2026-01-01.md",
                 root / "slack" / "message.md", root / "whatsapp" / "message.md"):
        file.parent.mkdir(exist_ok=True)
        file.write_text("private")
    (root / "link.md").symlink_to(outside)

    async with _connect(vault) as session:
        error = await _call_error(session, "memory_read", path=path.format(outside=outside))

    assert "No such note" in error


@pytest.mark.asyncio
async def test_search_covers_no_more_than_read(vault):
    folder = vault.config.memory_dir / "slack"
    folder.mkdir()
    (folder / "message.md").write_text("walrus message")
    async with _connect(vault) as session:
        assert "walrus" not in await _call(session, "memory_search", query="walrus message")


# ── Save ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_saved_entry_is_tagged_with_the_client_and_searchable(vault):
    async with _connect(vault) as session:
        reply = await _call(
            session, "memory_save", about="user", content="The Atlas project ships in March", tags=["atlas\nplan"],
        )
        found = await _call(session, "memory_search", query="Atlas project ships")

    daily = vault.config.daily_file()
    assert reply == f"Saved to memory/{daily.name}"
    assert "Tags: atlas plan, via:claude-code\n" in daily.read_text()
    assert "The Atlas project ships in March" in found


@pytest.mark.asyncio
@pytest.mark.parametrize("client, tag", [
    ("Evil\n## Heading, x", "via:evil-heading-x"), ("", "via:mcp"), ("x" * 99, "via:" + "x" * 40),
])
async def test_the_client_name_is_made_safe_for_a_tag(vault, client, tag):
    async with _connect(vault, client=client) as session:
        await _call(session, "memory_save", about="user", content="A fact")

    assert f"\nTags: {tag}\n" in vault.config.daily_file().read_text()


@pytest.mark.asyncio
async def test_a_project_detail_is_marked_with_the_repository_not_what_the_agent_says(vault, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    repo = tmp_path / "Atlas"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.chdir(repo)
    async with _connect(vault) as session:
        shutil.rmtree(repo)  # the session outlives its worktree
        await _call(session, "memory_save", about="project", content="Run make first", tags=["a, project:evil"])
        await _call(session, "memory_save", about="user", content="Prefers tea", tags=["Project:evil"])
        assert "Run make first" in await _call(session, "memory_search", query="make")

    text = vault.config.daily_file().read_text()
    assert "Run make first\n\nTags: a, project:~/Atlas, via:claude-code\n" in text
    assert "Prefers tea\n\nTags: via:claude-code\n" in text


@pytest.mark.asyncio
async def test_the_project_is_the_sessions_folder_as_it_is_now(vault, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "atlas"
    folder.mkdir()
    monkeypatch.chdir(folder)
    async with _connect(vault) as session:
        await _call(session, "memory_save", about="project", content="No repository yet")
        subprocess.run(["git", "init", "-q"], check=True)
        subprocess.run(["git", "remote", "add", "origin", "git@github.com:user/atlas.git"], check=True)
        await _call(session, "memory_save", about="project", content="Run make first")
        shutil.rmtree(folder)
    async with _connect(vault) as session:  # it also starts in a removed folder
        await _call(session, "memory_save", about="project", content="No folder")

    text = vault.config.daily_file().read_text()
    tags = [line for line in text.splitlines() if line.startswith("Tags: ")]
    assert tags == [
        "Tags: project:~/atlas, via:claude-code", "Tags: project:user/atlas, via:claude-code", "Tags: via:claude-code"]


@pytest.mark.asyncio
async def test_the_server_starts_in_a_folder_it_may_not_read(vault):
    with patch("memclaw.mcp_server.Path.cwd", side_effect=PermissionError):
        async with _connect(vault) as session:
            await _call(session, "memory_save", about="project", content="A fact")


@pytest.mark.asyncio
async def test_blank_or_huge_content_is_not_saved(vault):
    async with _connect(vault) as session:
        await _call_error(session, "memory_save", about="user", content=" \n")
        assert "Save a summary" in await _call_error(session, "memory_save", about="user", content="x" * 20_001)
    assert not vault.config.daily_file().exists()


@pytest.mark.asyncio
async def test_a_save_succeeds_when_indexing_fails(vault):
    """Reported as failed, the client would save the entry a second time."""
    with patch.object(vault.index, "get_embeddings", AsyncMock(side_effect=RuntimeError("offline"))):
        async with _connect(vault) as session:
            reply = await _call(session, "memory_save", about="user", content="Kept while offline")
    assert "not fully searchable yet" in reply

    async with _connect(vault) as session:
        assert "Kept while offline" in await _call(session, "memory_search", query="kept offline")


@pytest.mark.asyncio
async def test_a_save_doesnt_wait_for_slow_indexing(vault, monkeypatch):
    monkeypatch.setattr("memclaw.mcp_server._INDEX_TIMEOUT_S", 0.05)
    with patch.object(vault.index, "get_embeddings", lambda texts: asyncio.sleep(30)):
        async with _connect(vault) as session:
            assert "not fully searchable yet" in await _call(session, "memory_save", about="user", content="A fact")


@pytest.mark.asyncio
async def test_a_search_doesnt_wait_for_slow_embedding(vault, monkeypatch):
    monkeypatch.setattr("memclaw.mcp_server._INDEX_TIMEOUT_S", 0.05)
    monkeypatch.setattr("memclaw.memory.search._EMBEDDING_TIMEOUT_S", 0.05)
    for name in ("apples", "zebras"):
        (vault.config.memory_dir / f"{name}.md").write_text(f"A note about {name}")
    with patch.object(vault.index, "get_embeddings", lambda texts: asyncio.sleep(30)):
        async with _connect(vault) as session:
            assert "A note about zebras" in await _call(session, "memory_search", query="zebras")


# ── The command ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_command_over_stdio_keeps_text_out_of_its_logs(tmp_path: Path):
    """`memclaw mcp` as a client runs it. OpenAI is unreachable, so the save
    and the search also log warnings."""
    env = {**os.environ, "HOME": str(tmp_path), "OPENAI_API_KEY": "test",
           "OPENAI_BASE_URL": "http://127.0.0.1:9/v1"}
    params = StdioServerParameters(
        command=sys.executable, env=env,
        args=["-c", "from memclaw.cli import cli; cli()", "--memory-dir", str(tmp_path / "m"), "mcp"],
    )
    log = tmp_path / "stderr.log"
    with open(log, "w") as errlog:
        async with stdio_client(params, errlog=errlog) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await _call(session, "memory_save", about="user", content="zebra-content")
            assert "zebra-content" in await _call(session, "memory_search", query="zebra-query zebra-content")
            # Invalid on purpose: the MCP library would log the whole message.
            await _call_error(session, "memory_search", query=["zebra-invalid"])

    assert "zebra-content" in next((tmp_path / "m" / "memory").glob("*.md")).read_text()
    logged = log.read_text()
    assert "Index sync failed" in logged and "Indexing a saved note failed" in logged
    assert "zebra" not in logged


def test_the_command_uses_memclaws_own_key(tmp_path: Path, monkeypatch):
    """The AI tool may run with a work key in its environment."""
    (tmp_path / ".env").write_text("OPENAI_API_KEY=memclaws-own\n")
    monkeypatch.setattr("memclaw.config.ENV_FILE", tmp_path / ".env")
    monkeypatch.setenv("OPENAI_API_KEY", "from-work")
    with patch("memclaw.mcp_server.serve", AsyncMock()) as serve:
        CliRunner().invoke(cli, ["--memory-dir", str(tmp_path / "m"), "mcp"], obj={}, catch_exceptions=False)

    assert serve.call_args.args[0].openai.api_key == "memclaws-own"


@pytest.mark.asyncio
async def test_without_a_key_notes_are_found_by_keyword(tmp_path: Path):
    """`memclaw mcp` in a new home, with nothing set up."""
    env = {**os.environ, "HOME": str(tmp_path), "OPENAI_API_KEY": "", "OPENAI_BASE_URL": "http://127.0.0.1:9/v1",
           "MEMCLAW_MEMORY_DIR": str(tmp_path / "elsewhere")}
    params = StdioServerParameters(
        command=sys.executable, env=env, args=["-c", "from memclaw.cli import cli; cli()", "mcp"],
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        saved = await _call(session, "memory_save", about="user", content="Prefers pnpm over npm")
        assert "not searchable" not in saved
        assert "Prefers pnpm" in await _call(session, "memory_search", query="which one, pnpm?")

    assert list((tmp_path / "elsewhere" / "memory").glob("*.md"))
    assert not (tmp_path / ".memclaw").exists()
