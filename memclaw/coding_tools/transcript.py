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
    r"|(?:\b|\\n)(?:git (?:-\S+ \S+ )*commit\b|sed -i)"
    # `cat > file <<EOF`, `cat <<EOF > file`, and a Python script that writes
    r"|(?:>|\btee\b) ?[^|;&<>]+<<-?\s*[\\'\"]*[A-Za-z_]|<<-?\s*[\\'\"]*\w+[\\'\"]* *>|\.write(?:_text)?\(")
# A subagent's work is in a transcript of its own.
_DELEGATIONS = {"Agent", "Task", "spawn_agent"}
# Tools that do no work: they read the user's notes, or keep track of it.
_NO_WORK = re.compile(
    r"ToolSearch|TodoWrite|update_plan|Task(?:Create|Update|List|Get)|EnterPlanMode|\w*memory_(?:search|read)")


def did_work(transcript: Path, start: int) -> bool:
    """Whether the agent did real work after the first *start* bytes."""
    calls = {
        call.get("id") or call.get("call_id"): call
        for entry in _entries(transcript, start) for call in _tool_calls(entry)
    }
    work: list[str] = []
    changed = False
    for call in calls.values():
        tools = [tool for tool in _tools(call) if not _NO_WORK.fullmatch(tool)]
        work += tools
        changed = changed or bool(tools and _CHANGE.search(json.dumps(call)))
    if _DELEGATIONS.intersection(work):
        return True
    return len(work) >= (_CALLS_OF_A_CHANGE if changed else _CALLS_OF_WORK)


def _tools(call: dict) -> list[str]:
    """The tools a call uses: several, if it is a script of Codex."""
    scripted = []
    if call.get("type") == "custom_tool_call":
        scripted = re.findall(r"\btools\.(\w+)\(", str(call.get("input")))
    return scripted or [call.get("name") or ""]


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
