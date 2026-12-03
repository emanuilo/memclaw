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
    upgrade_agent_file,
)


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

    def test_fingerprint_is_per_backend_and_stable(self):
        assert instructions_fingerprint("claude") == instructions_fingerprint("claude")
        assert instructions_fingerprint("claude") != instructions_fingerprint("cursor")
        assert len(instructions_fingerprint("claude")) == 16


class TestAgentFileUpgrade:
    OLD = "# Old default\n\n## Capabilities\n- use image_search\n\n## User instructions\n"

    def _ship(self, monkeypatch, text: str):
        import hashlib
        monkeypatch.setattr(
            "memclaw.instructions._SHIPPED_AGENT_FILES",
            ((len(text), hashlib.sha256(text.encode()).hexdigest()),),
        )

    def _default(self) -> str:
        import importlib.resources
        return importlib.resources.files("memclaw.defaults").joinpath("AGENTS.md").read_text()

    def test_old_default_is_slimmed_and_user_lines_kept(self, cfg: MemclawConfig, monkeypatch):
        self._ship(monkeypatch, self.OLD)
        cfg.agent_file.write_text(self.OLD + "\n- Always answer in Serbian\n")
        assert upgrade_agent_file(cfg) is True
        text = cfg.agent_file.read_text()
        assert text == self._default() + "\n- Always answer in Serbian\n"
        assert "image_search" not in text
        assert upgrade_agent_file(cfg) is False  # once only

    def test_edited_file_is_left_alone(self, cfg: MemclawConfig, monkeypatch):
        self._ship(monkeypatch, self.OLD)
        edited = self.OLD.replace("Old default", "My own persona") + "\n- be brief\n"
        cfg.agent_file.write_text(edited)
        assert upgrade_agent_file(cfg) is False
        assert cfg.agent_file.read_text() == edited

    def test_new_install_is_untouched(self, cfg: MemclawConfig):
        assert cfg.agent_file.read_text() == self._default()
        assert upgrade_agent_file(cfg) is False

    def test_missing_file(self, cfg: MemclawConfig):
        cfg.agent_file.unlink()
        assert upgrade_agent_file(cfg) is False


class TestMemclawRules:
    """The tool rules live in the system prompt, not in the user's AGENTS.md."""

    def test_rules_name_the_current_tools_and_markers(self):
        prompt = build_system_prompt("x", "y")
        for needle in ("memory_save", "media_search", "media_send", "image_save",
                       "[Voice message]", "[PDF]", "[Link summary]", "NOT been saved yet",
                       "MEMORY.md", "file_write"):
            assert needle in prompt, needle

    def test_default_agents_md_names_no_tools(self, cfg: MemclawConfig):
        text = cfg.agent_file.read_text()
        assert "User instructions" in text
        for tool in ("memory_save", "media_search", "image_save", "file_write"):
            assert tool not in text
