"""The shared message pipeline (memclaw.bot.inbound). Its prompts and
replies are checked on every platform in test_parity.py; here: what the
pipeline must not do, and the agent instructions its prompts rely on."""
from __future__ import annotations

import inspect

import memclaw.bot.inbound as inbound
from memclaw.bot.inbound import _link_note, _without_link_content, is_allowed


def test_pipeline_never_saves_on_its_own():
    """Voice transcriptions, link summaries, photos and PDF text are left for
    the agent to save (spec #7: no double storage): the prompts say they are
    NOT saved yet (test_parity.py) and nothing here calls the store. (A PDF's
    file reference goes in the media registry, like a photo's media_ref.)"""
    assert "store.save" not in inspect.getsource(inbound)


def test_page_text_is_not_searched_for():
    notes = [_link_note({"url": f"https://a.com/{n}", "content": "Flat for rent"}) for n in range(2)]
    searched = _without_link_content("\n".join(["Is this Marko's flat?", *notes]))
    assert searched.startswith("Is this Marko's flat?")
    assert "a.com" not in searched and "Flat for rent" not in searched
    assert _without_link_content("no links\nhere") == "no links\nhere"


def test_is_allowed():
    assert is_allowed("a", ["a", "b"])
    assert not is_allowed("c", ["a", "b"])
    assert not is_allowed("c", [])  # an empty allowlist lets nobody in


class TestPromptRules:
    """The rules the prompts rely on (content marked NOT saved yet is for the
    agent to save or not) are in the system prompt Memclaw builds."""

    def _rules(self) -> str:
        from memclaw.instructions import build_system_prompt
        return build_system_prompt("", "")

    def test_mentions_permanent_memory(self):
        content = self._rules()
        assert "MEMORY.md" in content
        assert "memory_save" in content
        assert "permanent=true" not in content

    def test_mentions_not_saved_yet(self):
        assert "NOT been saved yet" in self._rules()

    def test_mentions_voice_pdf_and_link_markers(self):
        content = self._rules()
        for marker in ("[Voice message]", "[PDF]", "[Link summary]"):
            assert marker in content

    def test_agents_md_has_user_instructions_section(self, tmp_config):
        assert "User instructions" in tmp_config.agent_file.read_text()
