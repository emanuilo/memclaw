"""What a coding tool's transcript says about a turn: whether the agent did
real work, and whether a script started it.

The one place that knows how Claude Code and Codex write their transcripts.
Neither format is documented: what isn't recognised counts as nothing, so a
change in it stops the reminder after a turn and breaks nothing else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

# From this many tool calls on, a turn did work worth a reminder: fewer is a
# question answered, or a look at how something is going. An agent that puts
# several commands in one call needs fewer to change something.
_CALLS_OF_WORK = 5
_CALLS_OF_A_CHANGE = 3

# How Codex names its tool calls.
_CODEX_CALLS = ("function_call", "custom_tool_call", "local_shell_call")

# These patterns search a call written as JSON. There, a line break before a
# command is a backslash and an "n".
_CHANGE = re.compile(
    r'"name": "(?:Edit|Write|NotebookEdit)"|\*\*\* Begin Patch'
    r"|(?:\b|\\n)(?:git (?:-\S+ \S+ )*commit\b|sed -i)|<<-?\s*[\\'\"]*[A-Za-z_]")  # <<: a file's text
# Work a subagent does, in a transcript of its own.
_DELEGATION = re.compile(r'"name": "(?:Agent|Task|SendMessage|spawn_agent)"|\btools\.spawn_agent\(')
# Tools that do no work: they read the user's notes, or keep track of it.
_NO_WORK = re.compile(
    r"ToolSearch|TodoWrite|update_plan|Task(?:Create|Update|List|Get)|AskUserQuestion|EnterPlanMode|ExitPlanMode"
    r"|\w*memory_(?:search|read)")
# Codex can call several tools in one script.
_IN_A_SCRIPT = re.compile(r"\btools\.(\w+)\(")


def did_work(transcript: Path, start: int) -> bool:
    """Whether the agent did real work after the first *start* bytes."""
    calls = {
        call.get("id") or call.get("call_id"): call
        for entry in _entries(transcript, start) for call in _tool_calls(entry)
    }
    texts = [json.dumps(call) for call in calls.values()]
    if any(_DELEGATION.search(text) for text in texts):
        return True
    tools = [
        tool for call, text in zip(calls.values(), texts, strict=True)
        for tool in _IN_A_SCRIPT.findall(text) or [call.get("name") or ""]
    ]
    work = sum(not _NO_WORK.fullmatch(tool) for tool in tools)
    changed = any(_CHANGE.search(text) for text in texts)
    return work >= (_CALLS_OF_A_CHANGE if changed else _CALLS_OF_WORK)


def codex_runs_in_a_script(transcript: Path) -> bool:
    """Whether `codex exec` started the last turn. The session may be older,
    and an older Codex only says what started the session."""
    started_by = None
    for entry in _entries(transcript):
        payload = entry.get("payload") or {}
        if entry.get("type") == "session_meta":
            started_by = payload.get("source")
        elif payload.get("type") == "task_started":
            started_by = (payload.get("turn_attribution") or {}).get("turn_trigger") or started_by
    return started_by == "exec"


def _tool_calls(entry: dict) -> list[dict]:
    """The tool calls in one entry. Other types of entry repeat calls, so
    only the agent's own messages count."""
    if entry.get("type") == "assistant":
        content = entry["message"]["content"]
        return [part for part in content if isinstance(part, dict) and part.get("type") == "tool_use"]
    if entry.get("type") == "response_item" and entry["payload"].get("type") in _CODEX_CALLS:
        return [entry["payload"]]
    return []


def _entries(transcript: Path, start: int = 0) -> Iterator[dict]:
    with open(transcript, "rb") as lines:
        lines.seek(start)
        for line in lines:
            try:
                yield json.loads(line)
            except ValueError:  # the tool is still writing it
                continue
