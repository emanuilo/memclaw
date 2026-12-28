"""Tests for the system prompt a session starts with, and its fingerprint."""
from __future__ import annotations

from pathlib import Path

import pytest

from memclaw.config import ClaudeSettings, MemclawConfig, OpenAISettings
from memclaw.instructions import (
    _MEMORY_PROMPT_CHARS,
    _SYSTEM_PROMPT_TEMPLATE,
    build_system_prompt,
    instructions_fingerprint,
    load_agent_instructions,
    load_permanent_memory,
)
from memclaw.agent_file import ensure_agent_file
from memclaw.defaults import default_agent_file
from memclaw.tools.memory import _MAX_SEARCH_RESULTS

DATA = Path(__file__).parent / "fixtures"
MARKER = ".agents-rules-moved"


@pytest.fixture
def cfg(tmp_path: Path) -> MemclawConfig:
    return MemclawConfig(
        memory_dir=tmp_path / "m",
        openai=OpenAISettings(api_key="test-openai-key"),
        claude=ClaudeSettings(api_key="test-anthropic-key"),
    )


class TestPermanentMemoryPrompt:
    def test_small_memory_included_in_full(self, cfg: MemclawConfig):
        cfg.memory_file.write_text("## Key Facts\n\n- I like Python")
        assert load_permanent_memory(cfg) == "## Key Facts\n\n- I like Python"

    def test_runaway_memory_is_truncated(self, cfg: MemclawConfig):
        cfg.memory_file.write_text("x" * (_MEMORY_PROMPT_CHARS + 100))
        text = load_permanent_memory(cfg)
        assert len(text) < _MEMORY_PROMPT_CHARS + 100
        assert "truncated" in text

    def test_empty_memory(self, cfg: MemclawConfig):
        cfg.memory_file.write_text("")
        assert load_permanent_memory(cfg) == "(empty)"


class TestAgentInstructions:
    def test_agents_md_is_used(self, cfg: MemclawConfig):
        cfg.agent_file.write_text("  You are Test.\n")
        assert load_agent_instructions(cfg) == "You are Test."

    def test_default_without_agents_md(self, cfg: MemclawConfig):
        cfg.agent_file.unlink(missing_ok=True)
        assert load_agent_instructions(cfg) == "You are Memclaw, a personal memory assistant."


class TestSystemPrompt:
    def test_holds_instructions_then_memory(self):
        prompt = build_system_prompt("You are Test.", "- likes tea")
        assert prompt.startswith("You are Test.\n\n=== MEMCLAW RULES ===")
        assert prompt.index("=== MEMCLAW RULES ===") < prompt.index("=== REPLY FORMATTING ===")
        assert prompt.index("=== PERMANENT MEMORY (MEMORY.md) ===") < prompt.index("- likes tea")

    def test_explains_references(self):
        assert "file_read" in _SYSTEM_PROMPT_TEMPLATE and "→ memory/" in _SYSTEM_PROMPT_TEMPLATE

    def test_context_memories_are_partial(self):
        prompt = build_system_prompt("x", "y")
        context = prompt[prompt.index("=== PER-MESSAGE CONTEXT ==="):prompt.index("=== PERMANENT MEMORY")]
        assert "partial" in context and "Search rules" in context

    def test_counts_order_and_current_facts_need_a_search(self):
        prompt = build_system_prompt("x", "y")
        search = prompt[prompt.index("2. **Search**"):prompt.index("3. **Images**")]
        for needle in ("memory_search", "ALWAYS call memory_search", f"limit {_MAX_SEARCH_RESULTS} (the maximum)", "reminder_list", "Counts", "Order", "Current facts"):
            assert needle in search, needle

    def test_corrections_win_over_what_they_correct(self):
        prompt = build_system_prompt("x", "y")
        [rule] = [line for line in prompt.splitlines() if line.startswith("- If information conflicts")]
        for needle in ("correction always overrides", "true today", "unconfirmed", "has ended", "newer information"):
            assert needle in rule, needle

    def test_fingerprint_is_per_backend_and_stable(self):
        assert instructions_fingerprint("claude") == instructions_fingerprint("claude")
        assert instructions_fingerprint("claude") != instructions_fingerprint("cursor")
        assert len(instructions_fingerprint("claude")) == 16


class TestAgentFileUpgrade:
    OLD = "# Old default\n\n## Capabilities\n- use image_search\n\n## User instructions\n"

    @pytest.fixture(autouse=True)
    def _from_before_the_upgrade(self, cfg: MemclawConfig):
        """*cfg* is a new install; these tests start from an older one,
        which the upgrade hasn't run on yet."""
        (cfg.memory_dir / MARKER).unlink()

    def _ship(self, monkeypatch, text: str):
        import hashlib
        monkeypatch.setattr(
            "memclaw.agent_file._SHIPPED_AGENT_FILES",
            ((len(text), hashlib.sha256(text.encode()).hexdigest()),),
        )

    def test_old_default_is_slimmed_and_user_lines_kept(self, cfg: MemclawConfig, monkeypatch):
        self._ship(monkeypatch, self.OLD)
        cfg.agent_file.write_text(self.OLD + "\n- Always answer in Serbian ✓\n", encoding="utf-8")
        ensure_agent_file(cfg.agent_file)
        text = cfg.agent_file.read_text(encoding="utf-8")
        assert text == default_agent_file() + "\n- Always answer in Serbian ✓\n"
        assert "image_search" not in text
        assert list(cfg.agent_file.parent.glob("*.tmp")) == []  # swapped in, nothing left over
        assert len(list((cfg.memory_dir / ".history").glob("AGENTS-*.md"))) == 1
        ensure_agent_file(cfg.agent_file)  # once only
        assert cfg.agent_file.read_text(encoding="utf-8") == text

    def test_config_runs_the_upgrade(self, cfg: MemclawConfig, monkeypatch):
        self._ship(monkeypatch, self.OLD)
        cfg.agent_file.write_text(self.OLD + "\n- be brief\n", encoding="utf-8")
        MemclawConfig(memory_dir=cfg.memory_dir, openai=cfg.openai, claude=cfg.claude)
        assert cfg.agent_file.read_text(encoding="utf-8") == default_agent_file() + "\n- be brief\n"

    def _ship_paragraphs(self, monkeypatch, *paragraphs: str):
        import hashlib
        monkeypatch.setattr(
            "memclaw.agent_file._SHIPPED_RULE_PARAGRAPHS",
            frozenset(hashlib.sha256(p.encode()).hexdigest()[:16] for p in paragraphs),
        )

    def test_edited_file_loses_only_unchanged_sections(self, cfg: MemclawConfig, monkeypatch):
        self._ship(monkeypatch, self.OLD)
        self._ship_paragraphs(monkeypatch, "## Capabilities", "- use image_search", "## Storage", "- save it")
        edited = (
            "# My own persona\n\n## Capabilities\n\n- use image_search\n\n"
            "## Storage\n\n- save it\n\n- and answer in rhymes\n\n"  # added to: kept whole
            "## User instructions\n\n- be brief\n"
        )
        cfg.agent_file.write_text(edited, encoding="utf-8")
        ensure_agent_file(cfg.agent_file)
        assert cfg.agent_file.read_text(encoding="utf-8") == (
            "# My own persona\n\n## Storage\n\n- save it\n\n- and answer in rhymes\n\n"
            "## User instructions\n\n- be brief\n"
        )
        [backup] = (cfg.memory_dir / ".history").glob("AGENTS-*.md")
        assert backup.read_text(encoding="utf-8") == edited
        assert [p.name for p in cfg.agent_file.parent.iterdir() if p.suffix == ".tmp"] == []

    def test_reworded_section_keeps_its_heading(self, cfg: MemclawConfig, monkeypatch):
        self._ship(monkeypatch, self.OLD)
        self._ship_paragraphs(monkeypatch, "## Capabilities", "- use image_search")
        own = "# Mine\n\n## Capabilities\n\n- use image_search, then answer in rhymes\n"
        cfg.agent_file.write_text(own, encoding="utf-8")
        ensure_agent_file(cfg.agent_file)
        assert cfg.agent_file.read_text(encoding="utf-8") == own

    def test_file_without_shipped_paragraphs_is_left_alone(self, cfg: MemclawConfig, monkeypatch):
        self._ship(monkeypatch, self.OLD)
        self._ship_paragraphs(monkeypatch, "## Capabilities")
        own = "# Mine\n\n- be brief\n"
        cfg.agent_file.write_text(own, encoding="utf-8")
        ensure_agent_file(cfg.agent_file)
        assert cfg.agent_file.read_text(encoding="utf-8") == own
        assert not (cfg.memory_dir / ".history").exists()

    def test_unreadable_file_does_not_stop_startup(self, cfg: MemclawConfig):
        cfg.agent_file.write_bytes(b"# persona \xff\xfe not utf-8\n")
        ensure_agent_file(cfg.agent_file)  # no exception
        MemclawConfig(memory_dir=cfg.memory_dir, openai=cfg.openai, claude=cfg.claude)
        assert cfg.agent_file.read_bytes() == b"# persona \xff\xfe not utf-8\n"
        assert not (cfg.memory_dir / MARKER).exists()  # tried again next start

    def test_failed_write_keeps_the_file(self, cfg: MemclawConfig, monkeypatch):
        self._ship(monkeypatch, self.OLD)
        cfg.agent_file.write_text(self.OLD + "- be brief\n", encoding="utf-8")

        def disk_full(*_args):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr("memclaw.agent_file.os.replace", disk_full)
        ensure_agent_file(cfg.agent_file)  # no exception
        assert cfg.agent_file.read_text(encoding="utf-8") == self.OLD + "- be brief\n"
        assert [p.name for p in cfg.agent_file.parent.iterdir() if p.suffix == ".tmp"] == []
        assert not (cfg.memory_dir / MARKER).exists()  # tried again next start

    def test_runs_once_so_restored_rules_stay(self, cfg: MemclawConfig):
        old = (DATA / "AGENTS-2025-10.md").read_text(encoding="utf-8")
        cfg.agent_file.write_text(old.replace("You are Memclaw", "You are Mimi"), encoding="utf-8")
        ensure_agent_file(cfg.agent_file)
        assert "## Filesystem boundary" not in cfg.agent_file.read_text(encoding="utf-8")
        # The user puts an old section back from .history/, on purpose.
        boundary = old[old.index("## Filesystem boundary"):old.index("## Response guidelines")]
        restored = cfg.agent_file.read_text(encoding="utf-8") + "\n" + boundary
        cfg.agent_file.write_text(restored, encoding="utf-8")
        ensure_agent_file(cfg.agent_file)
        MemclawConfig(memory_dir=cfg.memory_dir, openai=cfg.openai, claude=cfg.claude)
        assert cfg.agent_file.read_text(encoding="utf-8") == restored
        assert len(list((cfg.memory_dir / ".history").glob("AGENTS-*.md"))) == 1

    def test_clean_file_is_marked_without_a_copy(self, cfg: MemclawConfig):
        ensure_agent_file(cfg.agent_file)
        assert (cfg.memory_dir / MARKER).exists()
        assert not (cfg.memory_dir / ".history").exists()

    def test_real_old_install(self, cfg: MemclawConfig):
        """An AGENTS.md from an install of October 2025, with one instruction
        the user gave in chat."""
        old = (DATA / "AGENTS-2025-10.md").read_text(encoding="utf-8")
        cfg.agent_file.write_text(old, encoding="utf-8")
        ensure_agent_file(cfg.agent_file)
        assert cfg.agent_file.read_text(encoding="utf-8") == (
            default_agent_file() + "\n- Always respond with emojis.\n"
        )

    def test_real_old_install_with_edited_persona(self, cfg: MemclawConfig):
        old = (DATA / "AGENTS-2025-10.md").read_text(encoding="utf-8")
        cfg.agent_file.write_text(old.replace("You are Memclaw", "You are Mimi"), encoding="utf-8")
        ensure_agent_file(cfg.agent_file)
        assert cfg.agent_file.read_text(encoding="utf-8") == (
            "# Memclaw Agent Instructions\n\n"
            "You are Mimi, a personal memory assistant. You help users store and retrieve "
            "their thoughts, notes, ideas, and images.\n\n"
            "## User instructions\n\n"
            "(User-specific behavior instructions will be appended below automatically)\n\n"
            "- Always respond with emojis.\n"
        )

    def test_new_install_gets_the_default_and_is_never_upgraded(self, cfg: MemclawConfig):
        cfg.agent_file.unlink()
        ensure_agent_file(cfg.agent_file)
        assert cfg.agent_file.read_text(encoding="utf-8") == default_agent_file()
        assert (cfg.memory_dir / MARKER).exists()
        old = (DATA / "AGENTS-2025-10.md").read_text(encoding="utf-8")
        cfg.agent_file.write_text(old, encoding="utf-8")  # pasted in by the user
        ensure_agent_file(cfg.agent_file)
        assert cfg.agent_file.read_text(encoding="utf-8") == old


class TestMemclawRules:
    """The tool rules live in the system prompt, not in the user's AGENTS.md."""

    def test_rules_name_the_current_tools_and_markers(self):
        prompt = build_system_prompt("x", "y")
        for needle in ("memory_save", "media_search", "media_send", "image_save",
                       "[Voice message]", "[PDF]", "[Link summary]", "NOT been saved yet",
                       "MEMORY.md", "file_write", "update_instructions"):
            assert needle in prompt, needle

    def test_rules_say_what_a_note_must_keep(self):
        rules = build_system_prompt("x", "y").split("## Storage guidelines")[1].split("\n## ")[0]
        for needle in ("why, not only what", "names as given", "each photo", "never make up"):
            assert needle in rules, needle
        assert "For a PDF or a link summary, extract the key points" in rules

    def test_default_agents_md_names_no_tools(self, cfg: MemclawConfig):
        text = cfg.agent_file.read_text()
        assert "User instructions" in text
        for tool in ("memory_save", "media_search", "image_save", "file_write"):
            assert tool not in text
