"""Install and verify Cursor SDK hooks that restrict tool use to Memclaw MCP."""

from __future__ import annotations

import importlib.resources
import json
import os
import re
import sys
from pathlib import Path

from ...config import MemclawConfig
from ..mcp_tools import MCP_SERVER_NAME
from ..tool_policy import (
    CURSOR_BUILTIN_TOOL_NAMES,
    CURSOR_PRETOOLUSE_MATCHER,
    HOOKS_VERSION,
    hook_policy_payload,
)

_HOOKS_JSON = "hooks.json"
_HOOK_SCRIPT = "allow_memclaw_tools.py"
_HOOK_POLICY_JSON = "hook_policy.json"
_VERSION_MARKER = re.compile(r"memclaw-hooks-version:\s*(\d+)")


def cursor_hooks_dir(memory_dir: Path) -> Path:
    return Path(memory_dir) / ".cursor"


def cursor_hook_script_path(memory_dir: Path) -> Path:
    return cursor_hooks_dir(memory_dir) / "hooks" / _HOOK_SCRIPT


def cursor_hooks_json_path(memory_dir: Path) -> Path:
    return cursor_hooks_dir(memory_dir) / _HOOKS_JSON


def cursor_hook_policy_path(memory_dir: Path) -> Path:
    return cursor_hooks_dir(memory_dir) / "hooks" / _HOOK_POLICY_JSON


def _packaged_script() -> str:
    folder = importlib.resources.files("memclaw.defaults") / "cursor_hooks"
    return (folder / _HOOK_SCRIPT).read_text(encoding="utf-8")


def _installed_hook_version(script_path: Path) -> int | None:
    if not script_path.is_file():
        return None
    match = _VERSION_MARKER.search(script_path.read_text(encoding="utf-8"))
    if not match:
        return None
    return int(match.group(1))


def _write(path: Path, text: str) -> None:
    """Replace the file in one step: Cursor may be reading it for a bot."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.chmod(0o755 if path.suffix == ".py" else 0o644)
    tmp.replace(path)


def _installed_policy(memory_dir: Path) -> dict:
    """The installed policy; {} if it can't be read."""
    try:
        policy = json.loads(cursor_hook_policy_path(memory_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return policy if isinstance(policy, dict) else {}


def _policy_intact(policy: dict) -> bool:
    """Whether it blocks all that ours blocks. The port and Memclaw's own
    tools may differ: another version's bot may be running."""
    port, tools = policy.get("mcp_http_port"), policy.get("memclaw_tool_names")
    if not isinstance(port, int) or not isinstance(tools, list):
        return False
    ours = hook_policy_payload(mcp_http_port=port)
    blocked = CURSOR_BUILTIN_TOOL_NAMES & {str(tool).strip().lower() for tool in tools}
    return not blocked and policy == ours | {"memclaw_tool_names": tools}


def _hooks_config(python: str, script_path: Path) -> dict:
    """What hooks.json holds: an absolute command path for reliable execution."""
    command = f"{python} {script_path}"
    hook_entry = {"command": command, "failClosed": True}
    return {
        "version": 1,
        "hooks": {
            "preToolUse": [
                {
                    "command": command,
                    "matcher": CURSOR_PRETOOLUSE_MATCHER,
                    "failClosed": True,
                },
                hook_entry,
            ],
            "beforeMCPExecution": [hook_entry],
            "beforeReadFile": [hook_entry],
            "beforeShellExecution": [hook_entry],
        },
    }


def _hooks_intact(memory_dir: Path) -> bool:
    """Whether the files are what Memclaw installs, for any port, tool list
    and Python that exists."""
    script_path = cursor_hook_script_path(memory_dir).resolve()
    try:
        config = json.loads(cursor_hooks_json_path(memory_dir).read_text(encoding="utf-8"))
        python = config["hooks"]["beforeShellExecution"][0]["command"].removesuffix(f" {script_path}")
        script = script_path.read_text(encoding="utf-8")
    except (OSError, ValueError, LookupError, TypeError, AttributeError):  # missing, or of another shape
        return False
    return (
        config == _hooks_config(python, script_path)
        and Path(python).name.startswith("python") and os.path.isfile(python) and os.access(python, os.X_OK)
        and script == _packaged_script()
        and _policy_intact(_installed_policy(memory_dir))
    )


def cursor_hooks_installed(memory_dir: Path) -> bool:
    """Return True when Memclaw's Cursor preToolUse hook is present and current."""
    hooks_json = cursor_hooks_json_path(memory_dir)
    script_path = cursor_hook_script_path(memory_dir)
    policy_path = cursor_hook_policy_path(memory_dir)
    if (
        not hooks_json.is_file()
        or not script_path.is_file()
        or not policy_path.is_file()
    ):
        return False
    return _installed_hook_version(script_path) == HOOKS_VERSION


def ensure_cursor_hooks(memory_dir: Path, *, keep_intact: bool = False) -> bool:
    """Install or refresh Cursor hooks under *memory_dir*. *keep_intact* is
    for a process that isn't the bot: files that are right stay as they are,
    since a running bot uses them, and a repair keeps the bot's port.

    Returns True when hooks are ready to use after this call.
    """
    memory_dir = Path(memory_dir)
    if keep_intact and _hooks_intact(memory_dir):
        return True
    script_path = cursor_hook_script_path(memory_dir)
    script_path.parent.mkdir(parents=True, exist_ok=True)
    policy = _installed_policy(memory_dir) if keep_intact else {}
    if not _policy_intact(policy):
        port = policy.get("mcp_http_port")
        if not isinstance(port, int):
            port = MemclawConfig(memory_dir=memory_dir).cursor.mcp_http_port
        policy = hook_policy_payload(mcp_http_port=port)
    _write(script_path, _packaged_script())
    _write(cursor_hook_policy_path(memory_dir), json.dumps(policy, indent=2) + "\n")
    config = _hooks_config(sys.executable, script_path.resolve())
    _write(cursor_hooks_json_path(memory_dir), json.dumps(config, indent=2) + "\n")

    return cursor_hooks_installed(memory_dir)


def cursor_hooks_status(memory_dir: Path) -> str:
    """Human-readable hook status for logs and configuration help."""
    hooks_json = cursor_hooks_json_path(memory_dir)
    script_path = cursor_hook_script_path(memory_dir)
    policy_path = cursor_hook_policy_path(memory_dir)
    if (
        not hooks_json.is_file()
        or not script_path.is_file()
        or not policy_path.is_file()
    ):
        return "missing"
    version = _installed_hook_version(script_path)
    if version != HOOKS_VERSION:
        return f"outdated (found v{version}, need v{HOOKS_VERSION})"
    try:
        problem = _hooks_json_problem(json.loads(hooks_json.read_text(encoding="utf-8")), script_path)
    except (ValueError, AttributeError, TypeError):  # not JSON, or of another shape
        problem = "invalid hooks.json"
    if problem:
        return problem
    return f"ready (memclaw MCP provider={MCP_SERVER_NAME!r}, setting_sources=project)"


def _hooks_json_problem(config: dict, script_path: Path) -> str | None:
    for hook_name in (
        "preToolUse",
        "beforeMCPExecution",
        "beforeReadFile",
        "beforeShellExecution",
    ):
        entries = config.get("hooks", {}).get(hook_name, [])
        if not entries:
            return f"{hook_name} hook not configured"
        for entry in entries:
            command = entry.get("command", "")
            if (
                str(script_path.resolve()) not in command
                and _HOOK_SCRIPT not in command
            ):
                return f"{hook_name} hook points elsewhere"
            if entry.get("failClosed") is not True:
                return f"{hook_name} hook doesn't block when it fails"
    return None

