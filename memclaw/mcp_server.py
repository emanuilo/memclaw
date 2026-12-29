"""`memclaw mcp`: the memory, for other AI tools, over MCP on stdin/stdout.

The other tool starts the command and calls three tools: search the notes,
read one, add one. Only the notes and their index are opened: no bot, no
agent backend, no network port. Unlike the server in `memclaw.backends`,
which gives Memclaw's own agent every tool, this one never offers writing
files, changing instructions or reminders. Its search and save are worded
for a tool that isn't Memclaw's own agent, so they have their own definitions.

The client may keep what this process logs, so queries and note text are
never logged (see `_quiet_logs`).
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
from pathlib import Path
from typing import Any

from loguru import logger
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool, ToolAnnotations

from . import __version__
from .config import MemclawConfig
from .memory import CLIENT_TAG, MemoryVault, SearchResult, project_name, with_project

_DEFAULT_RESULTS = 10
_MAX_RESULTS = 25
_MAX_SAVE_CHARS = 20_000
# How long a save waits to become searchable. Clients give up on slow calls.
_INDEX_TIMEOUT_S = 10

_INSTRUCTIONS = (
    "The user's personal memory: notes they keep across all their tools. MEMORY.md is an "
    "overview of the user that points to the notes holding the details: if it isn't in your "
    "context yet, read it with memory_read before your first answer. Search when earlier "
    "decisions, preferences, people or plans could help. Notes can contain private "
    "data: look up credentials or document numbers only when the user asks for them."
)

_SEARCH = Tool(
    name="memory_search",
    description=(
        "Search the user's notes in natural language. Each result names the note it comes "
        "from; open it with memory_read for the full text."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "description": "What to look for"},
            "limit": {
                "type": "integer", "minimum": 1, "maximum": _MAX_RESULTS,
                "description": f"Maximum number of results (default {_DEFAULT_RESULTS})",
            },
        },
        "required": ["query"],
    },
    annotations=ToolAnnotations(readOnlyHint=True),
)

_READ = Tool(
    name="memory_read",
    description=(
        "Read one Markdown note in full: MEMORY.md (the overview of the user), or a path "
        "from a search result or from MEMORY.md, such as memory/2026-05-12.md."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1, "description": "The note's path in the vault"},
        },
        "required": ["path"],
    },
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
)

_SAVE = Tool(
    name="memory_save",
    description=(
        "Add an entry to the user's notes for today. This is their personal, long-term "
        "memory, shared by all their tools. Save when the user asks you to, or when you learn "
        "something that will matter later: a preference, a decision, a person, what a project "
        "is and where it stands, or details of the current project, such as how its repository "
        'works and the progress of a task. Set about to "project" for details of the project or '
        "folder you are working in: other projects' sessions find them only by searching. Set it to "
        '"user" for what matters beyond this project, such as the user\'s preferences, decisions '
        "and people: every session gets it. Never save passwords or other secrets unless the "
        "user asks. Write an entry that makes sense on its own: name the project, people and dates."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "content": {"type": "string", "minLength": 1, "description": "The text to save"},
            "about": {
                "type": "string", "enum": ["user", "project"],
                "description": "Whether this is about the user or only about the current project",
            },
            "tags": {
                "type": "array", "items": {"type": "string"},
                "description": "Optional tags for categorization",
            },
        },
        "required": ["content", "about"],
    },
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)


def build_server(vault: MemoryVault, *, read_only: bool = False) -> Server:
    """The MCP server over *vault*; without `memory_save` if *read_only*."""
    # For saves after the session's worktree was removed.
    first_project = None if read_only else _current_project()
    server = Server("memclaw", version=__version__, instructions=_INSTRUCTIONS)
    tools = [_SEARCH, _READ] if read_only else [_SEARCH, _READ, _SAVE]
    offered = {tool.name for tool in tools}

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return tools

    # An error raised here reaches the client as a failed tool call.
    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        if name not in offered:
            raise ValueError(f"Unknown tool: {name}")
        if name == _SEARCH.name:
            # JSON Schema counts 5.0 as an integer too.
            limit = int(arguments.get("limit", _DEFAULT_RESULTS))
            text = await _search(vault, arguments["query"], limit)
        elif name == _READ.name:
            text = _read(vault, arguments["path"])
        else:
            project = None
            if arguments["about"] == "project":
                project = await asyncio.to_thread(_current_project) or first_project
            tags = with_project(arguments.get("tags", []), project)
            text = await _save(vault, arguments["content"], [*tags, _client_tag(server)])
        return [TextContent(type="text", text=text)]

    return server


async def serve(config: MemclawConfig, *, read_only: bool = False) -> None:
    """Answer the client on stdin/stdout until it disconnects."""
    _quiet_logs()
    with MemoryVault(config) as vault:
        server = build_server(vault, read_only=read_only)
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())


def _quiet_logs() -> None:
    """Log Memclaw's own warnings to stderr, and nothing that could hold a
    query or note text: tracebacks can quote the values involved, and the MCP
    library logs whole messages it can't parse."""
    logger.remove()
    logger.add(sys.stderr, level="WARNING", format=lambda _record: "{level}: {message}\n")
    logging.disable(logging.CRITICAL)


# ── The tools ────────────────────────────────────────────────────────


async def _search(vault: MemoryVault, query: str, limit: int) -> str:
    # The bot, another client or the user may have changed notes since.
    # Notes that aren't embedded in time are found by keyword; the embeddings
    # made so far are kept, so the next search goes on from there.
    try:
        await asyncio.wait_for(vault.sync_or_warn(), _INDEX_TIMEOUT_S)
    except asyncio.TimeoutError:
        logger.warning("Embedding the notes takes long; the next search continues")
    results = await vault.search(query, limit=limit)
    if not results:
        return "No matching notes found."
    return "\n\n---\n\n".join(_format(vault.config, r) for r in results)


def _format(config: MemclawConfig, result: SearchResult) -> str:
    path = Path(result.file_path)
    if path.is_relative_to(config.memory_dir):
        path = path.relative_to(config.memory_dir)
    return f"[{path.as_posix()}] (score {result.score:.2f})\n{result.content.strip()}"


def _read(vault: MemoryVault, raw_path: str) -> str:
    """The note at *raw_path*. Exactly the files search covers can be read;
    comparing files, not names, also settles links, ".." and letter case."""
    path = vault.config.memory_dir / Path(raw_path).expanduser()
    if path.is_file() and any(path.samefile(note) for note in vault.index.indexable_files()):
        return path.read_text()
    raise ValueError(
        "No such note. Only Markdown notes in the vault can be read, by their path in it, "
        "such as MEMORY.md or memory/2026-05-12.md."
    )


async def _save(vault: MemoryVault, content: str, tags: list[str]) -> str:
    if not content.strip():
        raise ValueError("Nothing to save: the content is empty.")
    if len(content) > _MAX_SAVE_CHARS:
        raise ValueError(f"Not saved: longer than {_MAX_SAVE_CHARS} characters. Save a summary.")
    path = vault.store.save(content, tags=tags)
    reply = f"Saved to {path.relative_to(vault.config.memory_dir).as_posix()}"
    # The note is written: failing or being slow to index it must not look
    # like a failed save, or the client would save it again.
    try:
        await asyncio.wait_for(vault.index.index_file(path), _INDEX_TIMEOUT_S)
    except Exception as exc:
        logger.exception("Indexing a saved note failed, the next search retries: {e}", e=type(exc).__name__)
        reply += " (not fully searchable yet; it will be soon)"
    return reply


def _current_project() -> str | None:
    """The project of the session: the client starts this process in its folder."""
    try:
        return project_name(Path.cwd())
    except OSError:  # the folder was removed, or may not be read
        return None


def _client_tag(server: Server) -> str:
    """`via:<client>`, from the name the client gave when it connected. It
    helps the user trace an entry; it doesn't prove where it came from."""
    params = server.request_context.session.client_params
    name = params.clientInfo.name if params else ""
    return CLIENT_TAG + (re.sub(r"[^a-z0-9._]+", "-", name.lower()).strip("-")[:40] or "mcp")
