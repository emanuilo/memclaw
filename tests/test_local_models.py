"""memclaw.local_models without the real models (they are 1.3 GB): what is
downloaded and when, and the arithmetic around them. tests/e2e runs them."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import huggingface_hub
import numpy as np
import pytest

from memclaw.config import MemclawConfig, OpenAISettings
from memclaw.local_models import EMBEDDING, WHISPER, LocalModels, ModelDownloadError, _mean_vectors
from memclaw.openai_client import OpenAIClient
from memclaw.search_voice import build_search_voice, link_summarizer


@pytest.fixture
def hub(monkeypatch):
    """Stands in for Hugging Face: records (repo, file, revision)."""
    calls = []

    def _download(repo, file, *, revision, local_dir):
        if hub.fail_on == file:
            raise ConnectionError("offline")
        calls.append((repo, file, revision))
        path = Path(local_dir) / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    hub = type("Hub", (), {"calls": calls, "fail_on": None})()
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    return hub


def test_download_resumes_and_never_repeats(tmp_path: Path, hub):
    models = LocalModels(tmp_path)
    hub.fail_on = "config.json"
    with pytest.raises(ModelDownloadError, match="offline"):
        models.download()
    assert not models.is_downloaded()

    hub.fail_on = None
    models.download()
    models.download()
    assert models.is_downloaded()
    assert hub.calls == [
        (m.repo, f, m.revision) for m in (EMBEDDING, WHISPER) for f in m.files]


def test_revisions_are_pinned_commits():
    for model in (EMBEDDING, WHISPER):
        assert len(model.revision) == 40


def test_mean_vectors_ignore_padding():
    tokens = np.array([[[3.0, 4.0], [100.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    vectors = _mean_vectors(tokens, np.array([[1, 0], [1, 1]]))
    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.5 ** 0.5, 0.5 ** 0.5]], rtol=1e-6)


def test_the_config_chooses(tmp_path: Path):
    local = build_search_voice(MemclawConfig(memory_dir=tmp_path, search_voice_backend="local"))
    assert isinstance(local, LocalModels)
    assert link_summarizer(local) is None
    openai = build_search_voice(MemclawConfig(memory_dir=tmp_path, openai=OpenAISettings(api_key="k")))
    assert isinstance(openai, OpenAIClient)
    assert link_summarizer(openai) is openai


def test_the_libraries_are_not_loaded_until_a_model_is_used():
    code = (
        "import sys, memclaw.cli, memclaw.bot.inbound\n"
        "print([m for m in ('onnxruntime', 'faster_whisper', 'ctranslate2', 'av', 'huggingface_hub',"
        " 'tokenizers') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
