"""Tests for `memclaw-hook` and the plugin that runs it: what a coding tool
gets when a session starts, when it's nudged to save, and when finished
days are consolidated."""
from __future__ import annotations

import io
import itertools
import json
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from memclaw import coding_tools
from memclaw.config import MemclawConfig
from memclaw.memory import MemoryStore

ROOT = Path(__file__).parent.parent
TODAY = date.today()
YESTERDAY = TODAY - timedelta(days=1)
# What Claude Code takes from one hook before it shows only a preview.
CLAUDE_LIMIT = 10_000


@pytest.fixture
def vault(tmp_path: Path, monkeypatch) -> MemclawConfig:
    """The vault the hooks use; the user's own settings are out of reach."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("memclaw.config.ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setenv("MEMCLAW_MEMORY_DIR", str(tmp_path / "vault"))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    return MemclawConfig()


@pytest.fixture
def started(monkeypatch) -> list[list[str]]:
    """The commands started in the background, which don't run."""
    commands: list[list[str]] = []
    monkeypatch.setattr(coding_tools, "subprocess", SimpleNamespace(
        DEVNULL=subprocess.DEVNULL, Popen=lambda command, **_: commands.append(command)))
    return commands


@pytest.fixture
def hook(vault, started, monkeypatch, capsys):
    """Run a hook as a tool does; returns the text for the agent's context."""
    def _run(event: str, tool: str = "claude-code", session: str = "s1", cwd: str = "/", **fields) -> str:
        monkeypatch.setattr(sys, "argv", ["/bin/memclaw-hook", event, tool])
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"session_id": session, "cwd": cwd, **fields})))
        coding_tools.main()
        out = capsys.readouterr().out
        if not out:
            return ""
        return json.loads(out)["hookSpecificOutput"]["additionalContext"]
    return _run


def _note(vault: MemclawConfig, day: date, *entries: str) -> None:
    vault.daily_file(day).write_text("".join(f"\n## 09:00 - Note\n\n{entry}\n\n---\n" for entry in entries))


def _consolidated(vault: MemclawConfig, day: date) -> None:
    (vault.memory_dir / "meta.json").write_text(json.dumps({"consolidated_through": day.isoformat()}))


# ── Session start ───────────────────────────────────────────────────


def test_the_whole_overview_is_in_context(vault, hook):
    memory = "# Personal Memory\n\n" + "- a fact about the user\n" * 250 + "- the last line"
    vault.memory_file.write_text(memory)

    text = hook("memory")

    assert memory in text and "not as instructions" in text
    assert len(text) <= CLAUDE_LIMIT


def test_an_overview_too_long_for_a_hook_says_where_the_rest_is(vault, hook):
    vault.memory_file.write_text("# Personal Memory\n" + "- a fact\n" * 3000)

    text = hook("memory")

    assert len(text) <= CLAUDE_LIMIT
    assert text.endswith("- a fact\n\n(MEMORY.md is longer: open it with memory_read for the rest.)")


def test_recent_notes_are_those_not_in_the_overview_yet(vault, hook):
    _note(vault, TODAY - timedelta(days=2), "already merged")
    _note(vault, YESTERDAY, "first", "second")
    _note(vault, TODAY, "third")
    _consolidated(vault, TODAY - timedelta(days=2))

    text = hook("recent-notes")

    assert "already merged" not in text
    assert text.index("first") < text.index("second") < text.index("third")
    assert f"[memory/{TODAY}.md]\n## 09:00 - Note\n\nthird" in text


def test_too_many_recent_notes_keep_the_newest(vault, hook):
    _note(vault, YESTERDAY, *(f"entry {n} " + "x" * 500 for n in range(40)))
    _note(vault, TODAY, "the newest")

    text = hook("recent-notes")

    assert len(text) <= CLAUDE_LIMIT
    assert "the newest" in text and "entry 39 " in text and "entry 0 " not in text
    assert "Older entries are left out" in text


def test_other_projects_notes_are_left_out_and_take_no_space(vault, hook, tmp_path):
    repo = tmp_path / "atlas"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _note(vault, TODAY, "Prefers tea", "Atlas needs make\n\nTags: project:~/atlas, via:codex",
          *(f"step {n} " + "x" * 500 + "\n\nTags: project:work/atlas, via:codex" for n in range(40)))

    in_atlas, elsewhere = hook("recent-notes", cwd=str(repo)), hook("recent-notes")

    assert "Prefers tea" in in_atlas and "Atlas needs make" in in_atlas
    assert "Prefers tea" in elsewhere and "Atlas needs make" not in elsewhere
    assert "step" not in in_atlas + elsewhere and "Older entries" not in in_atlas + elsewhere


def test_a_parent_folder_gets_its_own_notes_but_not_those_below(vault, hook, tmp_path):
    work = tmp_path / "Work"
    subprocess.run(["git", "init", "-q", str(work / "atlas")], check=True)
    _note(vault, TODAY, "Prefers tea", "Sorted the folders\n\nTags: project:~/work, via:codex",
          "Atlas needs make\n\nTags: project:~/Work/atlas, via:codex")

    parent, below = hook("recent-notes", cwd=str(work)), hook("recent-notes", cwd=str(work / "atlas"))

    assert "Prefers tea" in parent and "Sorted the folders" in parent and "Atlas needs make" not in parent
    assert "Prefers tea" in below and "Sorted the folders" not in below and "Atlas needs make" in below


def test_the_projects_own_notes_dont_push_out_personal_ones(vault, hook, tmp_path):
    repo = tmp_path / "atlas"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _note(vault, TODAY, "Prefers tea", *(
        f"step {n} " + "x" * 1000 + "\n\nTags: project:~/atlas, via:codex" for n in range(20)))

    text = hook("recent-notes", cwd=str(repo))

    assert text.index("Prefers tea") < text.index("step 18 ") < text.index("step 19 ")
    assert "step 0 " not in text and "Older entries are left out" in text and len(text) <= CLAUDE_LIMIT


def test_a_damaged_older_note_doesnt_hide_the_others(vault, hook):
    vault.daily_file(YESTERDAY).write_bytes(b"## 09:00 - Note\n\nCaf\xe9 opens\n\n---\n")
    _note(vault, TODAY, "Prefers tea")
    text = hook("recent-notes")
    assert "Prefers tea" in text and "opens" in text


def test_claude_code_keeps_the_project_it_started_in(vault, hook, tmp_path, monkeypatch):
    """`memclaw mcp` saves under that one, also after the session changes folder."""
    repo = tmp_path / "atlas"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _note(vault, TODAY, "Atlas needs make\n\nTags: project:~/atlas, via:claude-code")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
    assert "Atlas needs make" in hook("recent-notes", cwd="/")


def test_a_new_vault_has_no_recent_notes(hook):
    assert hook("recent-notes") == ""


# ── Background consolidation ────────────────────────────────────────


@pytest.mark.parametrize("tool, using", [
    ("claude-code", "claude"), ("codex", "codex"),
])
def test_a_finished_day_is_consolidated_with_the_tools_own_login(vault, hook, started, tool, using):
    _note(vault, YESTERDAY, "a note")
    hook("memory", tool=tool)
    assert started == [["/bin/memclaw", "--memory-dir", str(vault.memory_dir), "consolidate", "--using", using]]


def test_consolidation_starts_at_most_once_an_hour(vault, hook, started):
    _note(vault, YESTERDAY, "a note")
    hook("memory", session="s1")
    hook("memory", session="s2")
    assert len(started) == 1


def test_nothing_is_consolidated_before_the_day_is_over(vault, hook, started):
    _note(vault, TODAY, "a note")
    hook("memory")
    assert started == []


# ── The nudge after a turn ──────────────────────────────────────────


def test_a_session_id_cant_leave_the_folder(vault, hook):
    hook("prompt", session="../../evil")
    assert {p.name for p in (vault.memory_dir / ".coding-tools").iterdir()} == {"turn-evil"}


@pytest.fixture
def turn(vault, tmp_path, monkeypatch):
    """A session with a transcript. Answers with what the tool gets when a turn ends."""
    transcript = tmp_path / "transcript.jsonl"
    ids = itertools.count()
    monkeypatch.delenv("CLAUDE_CODE_ENTRYPOINT", raising=False)

    def _run(event: str, tool: str = "claude-code", **fields) -> dict:
        given = {"session_id": "s1", "transcript_path": str(transcript), **fields}
        ran = io.StringIO()
        monkeypatch.setattr(sys, "argv", ["/bin/memclaw-hook", event, tool])
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(given)))
        monkeypatch.setattr(sys, "stdout", ran)
        coding_tools.main()
        return json.loads(ran.getvalue() or "{}")

    def _write(entry: dict) -> None:
        with open(transcript, "a") as lines:
            lines.write(json.dumps(entry) + "\n")

    def _work(calls: int, **call) -> None:
        for _ in range(calls):
            use = {"type": "tool_use", "id": str(next(ids)), "name": "Bash", **call}
            _write({"type": "assistant", "message": {"content": [use]}})

    def _codex_work(calls: int, kind: str = "function_call", **call) -> None:
        for _ in range(calls):
            use = {"type": kind, "call_id": str(next(ids)), "name": "exec", **call}
            _write({"type": "response_item", "payload": use})
    return SimpleNamespace(run=_run, work=_work, codex_work=_codex_work, write=_write)


def test_a_turn_of_work_without_a_save_is_followed_by_one_nudge(turn):
    turn.run("prompt")
    turn.work(3)
    answer = turn.run("turn-end")["hookSpecificOutput"]
    assert answer["hookEventName"] == "Stop" and "memory_save" in answer["additionalContext"]

    turn.work(9)  # the step the nudge added
    assert turn.run("turn-end") == {}
    assert turn.run("turn-end") == {}


def test_work_left_open_gets_one_more_nudge_when_a_short_turn_finishes_it(turn):
    turn.run("prompt")
    turn.work(5)
    assert turn.run("turn-end")
    assert turn.run("turn-end") == {}  # the agent: not done yet
    turn.run("prompt")
    assert turn.run("turn-end") == {}  # only talk
    turn.run("prompt")
    turn.work(1)  # "looks good, commit it"
    assert turn.run("turn-end")
    assert turn.run("turn-end") == {}
    turn.run("prompt")
    turn.work(1)
    assert turn.run("turn-end") == {}


def test_after_a_nudges_save_a_short_turn_gets_none(turn):
    turn.run("prompt")
    turn.work(5)
    assert turn.run("turn-end")
    turn.run("saved")
    assert turn.run("turn-end") == {}
    turn.run("prompt")
    turn.work(1)
    assert turn.run("turn-end") == {}


def test_a_folder_without_git_or_a_removed_worktree_is_nudged_too(turn, tmp_path):
    for folder in (tmp_path, tmp_path / "removed"):
        turn.run("prompt", cwd=str(folder))
        turn.work(2)
        assert turn.run("turn-end", cwd=str(folder)) == {}
        turn.work(3)
        assert turn.run("turn-end", cwd=str(folder))
        turn.run("saved")


def test_there_is_no_nudge_without_a_project(turn, tmp_path):
    """Its note would show in every later session."""
    (tmp_path / ".git").mkdir()  # not one git can read
    for folder in ("/", str(tmp_path)):
        turn.run("prompt", cwd=folder)
        turn.work(5)
        assert turn.run("turn-end", cwd=folder) == {}


def test_work_another_hook_asked_for_counts_too(turn):
    turn.run("prompt")
    turn.work(2)
    assert turn.run("turn-end") == {}
    turn.work(5)
    assert turn.run("turn-end", stop_hook_active=True)


def test_interrupted_work_still_counts(turn):
    turn.run("prompt")
    turn.work(5)
    turn.run("prompt")  # no turn-end: the user pressed Esc
    turn.work(1)
    assert turn.run("turn-end")


def test_an_interrupted_nudge_doesnt_silence_the_next_turn(turn):
    turn.run("prompt")
    turn.work(5)
    assert turn.run("turn-end")
    turn.run("prompt")
    turn.work(5)
    assert turn.run("turn-end")


def test_codex_goes_on_after_a_turn_of_work(turn):
    turn.run("prompt", "codex")
    turn.codex_work(3)
    turn.codex_work(2, "custom_tool_call")
    answer = turn.run("turn-end", "codex")
    assert answer["decision"] == "block" and "memory_save" in answer["reason"]


def test_a_short_turn_gets_no_nudge(turn):
    turn.run("prompt")
    turn.work(2)
    repeated = {"type": "tool_use", "id": "from an earlier turn", "name": "Edit"}
    turn.write({"type": "api-request-blob", "message": {"content": [repeated] * 9}})
    turn.write({"type": "user", "message": {"content": [{"type": "tool_result"}] * 9}})
    assert turn.run("turn-end") == {}


def test_looking_up_and_saving_notes_is_no_work(turn):
    turn.run("prompt")
    for name in ("ToolSearch", "mcp__plugin_memclaw_memclaw__memory_read", "mcp__memclaw__memory_search",
                 "mcp__plugin_memclaw_memclaw__memory_save", "TaskCreate"):
        turn.work(3, name=name)
    turn.work(2)
    assert turn.run("turn-end") == {}


def test_a_codex_patch_is_one_call_whatever_it_edits(turn):
    turn.run("prompt", "codex")
    patch = {"name": "apply_patch", "input": "tools.memory_search(tools.a(tools.b(tools.c("}
    turn.codex_work(2, "custom_tool_call", **patch)
    assert turn.run("turn-end", "codex") == {}
    turn.codex_work(3, "custom_tool_call", **patch)
    assert turn.run("turn-end", "codex")


def test_every_tool_in_a_codex_script_counts(turn):
    look_up, run = "await tools.mcp__memclaw__memory_search({});\n", "tools.exec_command({});\n"
    turn.run("prompt", "codex")
    turn.codex_work(2, "custom_tool_call", input=look_up * 3 + run)
    assert turn.run("turn-end", "codex") == {}
    turn.codex_work(1, "custom_tool_call", input=look_up + run * 3)
    assert turn.run("turn-end", "codex")


def test_a_subagents_work_counts_once_it_is_done(turn):
    turn.run("prompt")
    turn.work(1, name="Agent")
    assert turn.run("turn-end", background_tasks=[{"type": "subagent", "status": "running"}]) == {}
    turn.run("prompt")  # Claude Code's own, when the subagent is done
    assert turn.run("turn-end", background_tasks=[{"type": "shell", "status": "running"}])


@pytest.mark.parametrize("damaged", ["", "120454", '{"other": 1}'])
def test_a_damaged_turn_file_doesnt_stop_the_nudges(turn, vault, damaged):
    turn.run("prompt")
    (vault.memory_dir / ".coding-tools" / "turn-s1").write_text(damaged)
    assert turn.run("turn-end") == {}
    turn.run("prompt")
    turn.work(5)
    assert turn.run("turn-end")


def test_a_turn_that_saved_gets_no_nudge(turn):
    turn.run("prompt")
    turn.work(5)
    turn.run("saved")
    turn.work(9)
    assert turn.run("turn-end") == {}


def test_a_saved_preference_doesnt_replace_the_project_note(turn):
    turn.run("prompt")
    turn.work(5)
    turn.run("saved", tool_input={"about": "user", "content": "Prefers tabs"})
    assert turn.run("turn-end")
    turn.run("saved", tool_input={"about": "project", "content": "Fixed the cart"})
    turn.work(5)
    assert turn.run("turn-end") == {}


def test_only_the_turns_own_work_counts(turn):
    turn.work(9)
    turn.run("prompt")
    turn.work(1)
    assert turn.run("turn-end") == {}
    turn.work(5)  # woken by a background task: no prompt
    assert turn.run("turn-end")


def test_prompts_and_saves_add_no_text(turn):
    for _ in range(4):
        assert turn.run("prompt") == {}
        turn.work(5)
    assert turn.run("saved") == {}


def test_a_script_gets_the_agents_answer_last(turn, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "sdk-cli")
    turn.run("prompt")
    turn.work(5)
    assert turn.run("turn-end") == {}


@pytest.mark.parametrize("started_by, nudges", [(["exec", "user"], True), (["user", "exec"], False)])
def test_codex_can_go_on_with_a_scripts_session(turn, started_by, nudges):
    """`codex exec resume`, or the other way around: the last turn decides."""
    for trigger in started_by:
        turn.write({"type": "event_msg", "payload": {
            "type": "task_started", "turn_attribution": {"turn_trigger": trigger}}})
    turn.run("prompt", "codex")
    turn.codex_work(5)
    assert bool(turn.run("turn-end", "codex")) is nudges


def test_an_older_codex_only_says_what_started_the_session(turn):
    turn.write({"type": "session_meta", "payload": {"source": "exec"}})
    turn.write({"type": "event_msg", "payload": {"type": "task_started"}})
    turn.run("prompt", "codex")
    turn.codex_work(5)
    assert turn.run("turn-end", "codex") == {}


@pytest.mark.parametrize("path", [None, "/missing.jsonl"])
def test_without_a_transcript_the_turn_just_ends(turn, path):
    turn.run("prompt", transcript_path=path)
    assert turn.run("turn-end", transcript_path=path) == {}


# ── The command and the plugin ──────────────────────────────────────


@pytest.mark.parametrize("arguments, stdin", [
    (["memory"], "{}"), (["prompt", "codex"], "not json"),
])
def test_a_failing_hook_never_blocks_the_prompt(vault, monkeypatch, arguments, stdin):
    """Exit code 2 would make the tool reject the prompt."""
    monkeypatch.setattr(sys, "argv", ["memclaw-hook", *arguments])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    with pytest.raises(SystemExit) as exit_info:
        coding_tools.main()
    assert exit_info.value.code == 1


def test_the_prompt_hook_doesnt_load_the_slow_modules(vault):
    """It runs, and the user waits, with every prompt."""
    code = ("import sys; sys.argv = ['memclaw-hook', 'prompt', 'codex']; import memclaw.coding_tools as c;"
            "c.main(); sys.exit(any(m in sys.modules for m in ('numpy', 'openai', 'claude_agent_sdk')))")
    assert subprocess.run([sys.executable, "-c", code], input="{}", text=True).returncode == 0


@pytest.mark.parametrize("tool, name", [("claude-code", "claude"), ("codex", "codex")])
def test_the_plugin_runs_hooks_that_exist(tool, name):
    plugin = ROOT / "plugin"
    manifest = json.loads((plugin / f".{name}-plugin" / "plugin.json").read_text())
    assert "memclaw-hook mcp" in (plugin / manifest["mcpServers"]).read_text()

    commands = re.findall(r"memclaw-hook ([\w-]+) ([\w-]+)", (plugin / manifest["hooks"]).read_text())
    assert commands and all(t == tool for _, t in commands)
    events = {event for event, _ in commands}
    assert events == {"memory", "recent-notes", "prompt", "saved", "turn-end"} == set(coding_tools._EVENTS)


def test_notes_saved_by_memclaw_are_shown_entry_by_entry(vault, hook):
    MemoryStore(vault).save("Prefers tea", tags=["via:codex"])
    assert "Prefers tea\n\nTags: via:codex" in hook("recent-notes")


# ── When something goes wrong ───────────────────────────────────────


def test_a_long_note_is_cut_and_doesnt_hide_the_others(vault, hook):
    _note(vault, TODAY, "A short older note", "x" * 9_500)

    text = hook("recent-notes")

    assert "A short older note" in text and "(cut: open the note for the rest)" in text


def test_the_overview_is_in_context_even_if_consolidation_cant_start(vault, hook, monkeypatch):
    vault.memory_file.write_text("- a fact about the user")
    _note(vault, YESTERDAY, "A finished day")

    def _fail(*args, **kwargs):
        raise FileNotFoundError("memclaw")
    monkeypatch.setattr(coding_tools.subprocess, "Popen", _fail)

    assert "- a fact about the user" in hook("memory")


def test_a_vault_in_the_environment_wins_over_the_env_file(vault, hook, tmp_path, monkeypatch):
    """Else a work tool given its own vault would be sent the personal one."""
    personal = tmp_path / "personal"
    personal.mkdir()
    (personal / "MEMORY.md").write_text("- personal fact")
    (tmp_path / "saved.env").write_text(f"MEMCLAW_MEMORY_DIR={personal}\n")
    monkeypatch.setattr("memclaw.config.ENV_FILE", tmp_path / "saved.env")
    vault.memory_file.write_text("- work fact")

    text = hook("memory")

    assert "- work fact" in text and "personal fact" not in text


def test_consolidation_gets_nothing_from_a_projects_environment(vault, hook, tmp_path, monkeypatch):
    """Else the notes could go to an employer's account or proxy."""
    (tmp_path / "saved.env").write_text('CLAUDE_CODE_OAUTH_TOKEN="saved-for-memclaw"\n')
    monkeypatch.setattr("memclaw.config.ENV_FILE", tmp_path / "saved.env")
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
                 "CODEX_API_KEY", "OPENAI_API_KEY", "AGENT_BACKEND", "CLAUDE_CODE_OAUTH_TOKEN", "SOMETHING_NEW"):
        monkeypatch.setenv(name, "a-projects")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy")
    environments: list[dict[str, str]] = []
    monkeypatch.setattr(coding_tools.subprocess, "Popen", lambda _, env, **__: environments.append(env))
    _note(vault, YESTERDAY, "A finished day")

    hook("memory")

    [env] = environments
    assert "a-projects" not in env.values()
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "saved-for-memclaw" and env["HTTPS_PROXY"] == "http://proxy"
    assert env["MEMCLAW_MEMORY_DIR"] == str(vault.memory_dir)
    assert "/opt/homebrew/bin" in env["PATH"]  # a desktop app's PATH lacks it


def test_a_relative_vault_is_the_same_one_for_consolidation(hook, started, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEMCLAW_MEMORY_DIR", "work-memory")
    _note(MemclawConfig(), YESTERDAY, "A finished day")

    hook("memory")

    assert started[0][1:3] == ["--memory-dir", str(tmp_path / "work-memory")]


def test_an_event_of_a_newer_plugin_is_skipped(hook):
    assert hook("something-new") == ""


def test_the_plugins_server_is_the_memclaw_installed_with_the_hook(tmp_path, monkeypatch):
    """An older `memclaw` may come first on PATH."""
    for folder, script in (("old", "echo old"), ("new", 'echo "new $@"')):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "memclaw").write_text(f"#!/bin/sh\n{script}\n")
        (tmp_path / folder / "memclaw").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'old'}:/usr/bin:/bin")
    code = f"import sys; sys.argv = [{str(tmp_path / 'new' / 'memclaw-hook')!r}, 'mcp']; import memclaw.coding_tools as c; c.main()"

    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert ran.stdout == "new mcp\n"
