"""Tests for the search and voice model report (`memclaw doctor`, and the wizard after saving)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console

from memclaw.config import MemclawConfig, OpenAISettings
from memclaw.local_models import LocalModels, ModelDownloadError
from memclaw.openai_client import ProbeOutcome
from memclaw.setup import doctor


def _outcomes(chat_ok: bool) -> list[ProbeOutcome]:
    return [
        ProbeOutcome("Embeddings (search)", "text-embedding-3-small", True),
        ProbeOutcome("Chat (link summaries)", "gpt-6.1-terra", chat_ok, None if chat_ok else "no [access]"),
        ProbeOutcome("Audio (voice messages)", "whisper-1", True),
    ]


def _probe(outcomes_or_error):
    async def _run(_key):
        if isinstance(outcomes_or_error, Exception):
            raise outcomes_or_error
        return outcomes_or_error
    return patch.object(doctor, "probe_openai", _run)


@pytest.fixture
def console() -> Console:
    return Console(record=True, width=80, color_system=None)


@pytest.fixture
def openai(tmp_path: Path) -> MemclawConfig:
    return MemclawConfig(memory_dir=tmp_path, openai=OpenAISettings(api_key="sk-1"))


@pytest.fixture
def local(tmp_path: Path) -> MemclawConfig:
    return MemclawConfig(memory_dir=tmp_path, search_voice_backend="local")


class TestOpenAI:
    def test_doctor_all_models_reachable(self, openai, console):
        with _probe(_outcomes(chat_ok=True)):
            assert doctor.run_doctor(openai, console) is True
        text = console.export_text()
        assert "OpenAI model access" in text
        assert text.count("✓") == 3 and "✗" not in text
        assert "Enable the missing models" not in text

    def test_doctor_shows_a_missing_models_error_and_where_to_enable_it(self, openai, console):
        with _probe(_outcomes(chat_ok=False)):
            assert doctor.run_doctor(openai, console) is False
        text = console.export_text()
        assert "✗ Chat (link summaries)  (gpt-6.1-terra)" in text
        assert "no [access]" in text
        assert "platform.openai.com/settings/organization/limits" in text

    def test_after_setup_a_failing_probe_is_skipped_not_raised(self, openai, console):
        with _probe(RuntimeError("offline")):
            doctor.check_after_setup(openai, console)
        assert "Skipping model check: offline" in console.export_text()


class TestLocal:
    def test_after_setup_the_models_are_downloaded_and_tried(self, local, console):
        with patch.object(LocalModels, "download") as download, \
                patch.object(LocalModels, "_embed", return_value=[[1.0]]), \
                patch.object(LocalModels, "_transcribe", side_effect=RuntimeError("bad audio")):
            doctor.check_after_setup(local, console)
        download.assert_called_once()
        text = console.export_text()
        assert "about 1.3 GB, once" in text
        assert "✓ Embeddings (search)" in text and "✗ Audio (voice messages)" in text
        assert "bad audio" in text and "platform.openai.com" not in text

    def test_an_unsupported_system_is_explained(self, local, console):
        with patch.object(doctor, "is_supported", return_value=False), \
                patch.object(LocalModels, "download") as download:
            assert doctor.ensure_local_models(local, console) is False
        download.assert_not_called()
        assert "Python 3.13" in console.export_text()

    def test_nothing_is_downloaded_twice(self, local, console):
        with patch.object(LocalModels, "is_downloaded", return_value=True), \
                patch.object(LocalModels, "download") as download:
            assert doctor.ensure_local_models(local, console) is True
        download.assert_not_called()

    def test_a_failed_download_is_explained_and_nothing_is_tried(self, local, console):
        with patch.object(LocalModels, "download", side_effect=ModelDownloadError("offline")), \
                patch.object(doctor, "run_doctor") as run:
            doctor.check_after_setup(local, console)
        run.assert_not_called()
        assert "the download failed: offline" in console.export_text()
