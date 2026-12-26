"""Tests for the setup wizard (`run_setup`), driven by the settings in memclaw.config."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from memclaw.config import MemclawConfig, all_settings
from memclaw.setup import wizard as setup


def _envs(settings) -> list[str]:
    return [s.env for s in settings]


class TestQuestions:
    def test_asked_on_every_install(self):
        assert _envs(setup.questions()) == ["OPENAI_API_KEY"]

    def test_asked_per_platform(self):
        assert _envs(setup.questions("telegram")) == ["TELEGRAM_BOT_TOKEN", "ALLOWED_USER_IDS"]
        assert _envs(setup.questions("slack")) == [
            "SLACK_BOT_TOKEN", "SLACK_APP_TOKEN", "SLACK_ALLOWED_CHANNELS", "SLACK_ALLOWED_USERS",
        ]
        assert setup.questions("whatsapp") == setup.questions("terminal") == []

    def test_platforms_come_from_the_bot_registry(self):
        assert setup.PLATFORMS == [
            ("telegram", "Telegram"), ("whatsapp", "WhatsApp"), ("slack", "Slack"),
            ("terminal", "Terminal chat"),
        ]

    def test_every_question_belongs_to_a_known_platform_or_none(self):
        platforms = {name for name, _ in setup.PLATFORMS}
        asked = setup.questions() + [s for p in platforms for s in setup.questions(p)]
        assert sorted(_envs(asked)) == sorted(s.env for s in all_settings() if s.prompt)


@pytest.fixture
def wizard(tmp_path: Path, monkeypatch):
    """Run `run_setup` with every prompt mocked and ~/.memclaw/.env in tmp_path.

    Returns a function(answers, platform, existing="", search_voice="openai")
    -> (env file text, prompts).
    """
    env_file = tmp_path / ".env"
    monkeypatch.setattr("memclaw.config.ENV_FILE", env_file)
    for s in all_settings():
        monkeypatch.delenv(s.env, raising=False)
    config = MemclawConfig(memory_dir=tmp_path / "m")

    def _run(answers: list[str], platform: str, existing: str = "", search_voice: str = "openai"):
        if existing:
            env_file.write_text(existing)
        prompts: list[str] = []

        def _answer(_console, text):
            prompts.append(text)
            return answers[len(prompts) - 1]

        backend = ({"CLAUDE_CODE_OAUTH_TOKEN": "oat-token"}, ["ANTHROPIC_API_KEY"])
        with patch.object(setup, "_select_backend", return_value="claude"), \
                patch("memclaw.backends.ClaudeAgentBackend.wizard_setup", return_value=backend), \
                patch.object(setup, "_select_search_voice", return_value=search_voice), \
                patch.object(setup, "_select_platform", return_value=platform), \
                patch.object(setup, "masked_input", side_effect=_answer), \
                patch.object(setup, "check_after_setup"):
            setup.run_setup(config)
        return env_file.read_text(), prompts

    with patch.dict(os.environ):  # run_setup syncs its answers into os.environ
        yield _run


class TestRunSetup:
    def test_first_run_writes_the_answers(self, wizard):
        text, prompts = wizard(["sk-openai-1234", "xoxb-1", "xapp-1", "", "U1"], "slack")
        assert prompts == [
            "OpenAI API key (for embeddings + voice transcription) (required)",
            "Slack bot token (xoxb-...) (required)",
            "Slack app-level token for Socket Mode (xapp-...) (required)",
            "Allowed Slack channel IDs (comma-separated) (optional)",
            "Allowed Slack user IDs (comma-separated) (required)",
        ]
        assert text == (
            "AGENT_BACKEND=claude\nCLAUDE_CODE_OAUTH_TOKEN=oat-token\n"
            "SEARCH_VOICE_BACKEND=openai\nOPENAI_API_KEY=sk-openai-1234\nMEMCLAW_PLATFORM=slack\n"
            "SLACK_BOT_TOKEN=xoxb-1\nSLACK_APP_TOKEN=xapp-1\nSLACK_ALLOWED_USERS=U1\n"
        )
        assert os.environ["SLACK_BOT_TOKEN"] == "xoxb-1"  # synced for the config made next

    def test_enter_keeps_saved_values_and_other_platforms_keys(self, wizard):
        existing = ("ANTHROPIC_API_KEY=sk-ant-old\nOPENAI_API_KEY=sk-openai-1234\n"
                    "TELEGRAM_BOT_TOKEN=123:abc\nALLOWED_USER_IDS=42\n")
        text, prompts = wizard([""], "whatsapp", existing)
        assert prompts == ["OpenAI API key (for embeddings + voice transcription) [sk-o...1234]"]
        assert text == (
            "OPENAI_API_KEY=sk-openai-1234\nTELEGRAM_BOT_TOKEN=123:abc\nALLOWED_USER_IDS=42\n"
            "AGENT_BACKEND=claude\nCLAUDE_CODE_OAUTH_TOKEN=oat-token\n"
            "SEARCH_VOICE_BACKEND=openai\nMEMCLAW_PLATFORM=whatsapp\n"
        )
        assert "ANTHROPIC_API_KEY" not in os.environ  # dropped by the backend

    def test_local_models_need_no_openai_key(self, wizard):
        text, prompts = wizard([], "terminal", search_voice="local")
        assert prompts == []
        assert "SEARCH_VOICE_BACKEND=local\n" in text and "OPENAI_API_KEY" not in text

    def test_a_saved_openai_key_is_kept_for_switching_back(self, wizard):
        text, prompts = wizard([], "terminal", "OPENAI_API_KEY=sk-openai-1234\n", search_voice="local")
        assert prompts == []
        assert "OPENAI_API_KEY=sk-openai-1234\n" in text

    def test_a_missing_required_answer_stops_before_saving(self, wizard, tmp_path: Path):
        with pytest.raises(SystemExit):
            wizard(["sk-openai-1234", "", ""], "telegram")
        assert not (tmp_path / ".env").exists()


class TestSetupPickers:
    def test_search_voice_defaults_to_openai_then_to_the_saved_one(self):
        for saved, default in (({}, "1"), ({"SEARCH_VOICE_BACKEND": "local"}, "2")):
            with patch("memclaw.terminal_input.Prompt.ask", return_value=default) as ask:
                chosen = setup._select_search_voice(saved)
            assert ask.call_args.kwargs["default"] == default
            assert chosen == saved.get("SEARCH_VOICE_BACKEND", "openai")

    def test_search_voice_is_not_asked_where_local_models_cannot_run(self, monkeypatch):
        monkeypatch.setattr(setup, "is_supported", lambda: False)
        with patch("memclaw.terminal_input.Prompt.ask") as ask:
            assert setup._select_search_voice({"SEARCH_VOICE_BACKEND": "local"}) == "openai"
        ask.assert_not_called()

    def test_platform_defaults_to_the_saved_one(self):
        with patch("memclaw.terminal_input.Prompt.ask", return_value="3") as ask:
            platform = setup._select_platform({"MEMCLAW_PLATFORM": "whatsapp"})
        expected = [name for name, _ in setup.PLATFORMS].index("whatsapp") + 1
        assert ask.call_args.kwargs["default"] == str(expected)
        assert platform == setup.PLATFORMS[2][0]

    def test_backend_defaults_to_the_saved_one(self):
        backends = setup.list_backends()
        with patch("memclaw.terminal_input.Prompt.ask", return_value="2") as ask:
            name = setup._select_backend({"AGENT_BACKEND": "cursor"})
        expected = [cls.name for cls in backends].index("cursor") + 1
        assert ask.call_args.kwargs["default"] == str(expected)
        assert name == backends[1].name
