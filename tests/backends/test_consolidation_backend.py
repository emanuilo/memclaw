"""Tests for what consolidates memory when no agent runs, above all the
user's own `codex`."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from memclaw.backends import ClaudeAgentBackend, consolidation_backend
from memclaw.backends.codex import CodexOneShot
from memclaw.config import MemclawConfig

FAKE_CODEX = """#!/bin/sh
echo "$@" > "{seen}/args"; cat > "{seen}/stdin"; echo "key=$OPENAI_API_KEY" > "{seen}/env"
while [ "$1" != "--output-last-message" ]; do shift; done
{body}
"""


@pytest.fixture
def bin_dir(tmp_path: Path, monkeypatch) -> Path:
    """The only folder on PATH with coding tools in it."""
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
    return folder


def _install(bin_dir: Path, name: str, script: str = "#!/bin/sh\n") -> None:
    (bin_dir / name).write_text(script)
    os.chmod(bin_dir / name, 0o755)


@pytest.fixture
def no_credentials(tmp_path: Path, monkeypatch, isolate_claude_env) -> MemclawConfig:
    monkeypatch.delenv("AGENT_BACKEND", raising=False)
    return MemclawConfig(memory_dir=tmp_path / "m")


def test_the_tool_asked_for_wins_over_the_configured_backend(tmp_config):
    assert isinstance(consolidation_backend(tmp_config, "codex"), CodexOneShot)
    assert isinstance(consolidation_backend(tmp_config), ClaudeAgentBackend)


def test_without_a_credential_an_installed_tool_is_used(bin_dir, no_credentials):
    assert consolidation_backend(no_credentials) is None
    _install(bin_dir, "codex")
    assert isinstance(consolidation_backend(no_credentials), CodexOneShot)
    _install(bin_dir, "claude")
    assert isinstance(consolidation_backend(no_credentials), ClaudeAgentBackend)


def test_a_chosen_backend_that_cant_run_isnt_replaced(bin_dir, no_credentials):
    _install(bin_dir, "claude")
    no_credentials.agent_backend = "nope"
    assert consolidation_backend(no_credentials) is None


@pytest.mark.asyncio
async def test_codex_gets_the_notes_but_no_tools_or_memclaws_key(bin_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "for-embeddings")
    _install(bin_dir, "codex", FAKE_CODEX.format(seen=tmp_path, body='echo "the reply" > "$2"'))

    reply = await CodexOneShot().run_one_shot(system_prompt="the rules", user_message="the notes")

    assert reply == "the reply\n"
    assert (tmp_path / "stdin").read_text() == "the rules\n\nthe notes"
    assert (tmp_path / "env").read_text() == "key=\n"
    args = (tmp_path / "args").read_text()
    assert "features.shell_tool=false" in args and "features.hooks=false" in args


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["echo 'not logged in' >&2; exit 1", "echo 'not logged in' >&2"])
async def test_a_codex_failure_is_raised_not_returned(bin_dir, tmp_path, body):
    _install(bin_dir, "codex", FAKE_CODEX.format(seen=tmp_path, body=body))
    with pytest.raises(RuntimeError, match="not logged in"):
        await CodexOneShot().run_one_shot(system_prompt="", user_message="")


@pytest.mark.asyncio
async def test_codex_runs_on_the_users_login_wherever_it_is_kept(bin_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_API_KEY", "a-projects")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text('model = "x"\ncli_auth_credentials_store = "keyring"\n')
    script = FAKE_CODEX.replace("key=$OPENAI_API_KEY", "key=$CODEX_API_KEY")
    _install(bin_dir, "codex", script.format(seen=tmp_path, body='echo "the reply" > "$2"'))

    await CodexOneShot().run_one_shot(system_prompt="", user_message="")

    assert (tmp_path / "env").read_text() == "key=\n"
    assert 'cli_auth_credentials_store="keyring"' in (tmp_path / "args").read_text()
