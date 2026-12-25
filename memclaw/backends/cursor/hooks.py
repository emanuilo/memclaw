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
from ..tool_policy import CURSOR_PRETOOLUSE_MATCHER, HOOKS_VERSION, hook_policy_payload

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


def _packaged_defaults() -> Path:
    return Path(str(importlib.resources.files("memclaw.defaults") / "cursor_hooks"))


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


def _policy_port(memory_dir: Path) -> int | None:
    """The MCP port in the installed policy, if it can be read."""
    try:
        port = json.loads(cursor_hook_policy_path(memory_dir).read_text(encoding="utf-8"))["mcp_http_port"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return port if isinstance(port, int) else None


def _write_hooks_json(memory_dir: Path, script_path: Path) -> None:
    """Write hooks.json with an absolute command path for reliable execution."""
    command = f"{sys.executable} {script_path}"
    hook_entry = {"command": command, "failClosed": True}
    config = {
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
    _write(cursor_hooks_json_path(memory_dir), json.dumps(config, indent=2) + "\n")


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


def ensure_cursor_hooks(memory_dir: Path, *, keep_port: bool = False) -> bool:
    """Install or refresh Cursor hooks under *memory_dir*. *keep_port* is for
    a process that isn't the bot: a running bot's MCP port stays allowed.

    Returns True when hooks are ready to use after this call.
    """
    memory_dir = Path(memory_dir)
    cursor_hook_script_path(memory_dir).parent.mkdir(parents=True, exist_ok=True)

    script_path = cursor_hook_script_path(memory_dir)
    _write(script_path, (_packaged_defaults() / _HOOK_SCRIPT).read_text(encoding="utf-8"))
    port = _policy_port(memory_dir) if keep_port else None
    if port is None:
        port = MemclawConfig(memory_dir=memory_dir).cursor.mcp_http_port
    _write(cursor_hook_policy_path(memory_dir), json.dumps(hook_policy_payload(mcp_http_port=port), indent=2) + "\n")
    _write_hooks_json(memory_dir, script_path.resolve())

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

