"""memclaw.local_models without the real models (they are 1.4 GB): what is
downloaded and when, and the arithmetic around them. tests/e2e runs them."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import huggingface_hub
import numpy as np
import pytest

from memclaw.config import MemclawConfig, OpenAISettings
from memclaw.local_models import EMBEDDING, WHISPER, LocalModels, ModelDownloadError, _batches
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


def test_batches_stay_small_enough_for_memory():
    windows = [[0] * n for n in (*[20] * 9, 2048, 2048, 2048, 5)]
    batches = list(_batches(windows))
    assert [w for batch in batches for w in batch] == windows
    assert [len(batch) for batch in batches] == [8, 1, 1, 1, 1, 1]


class _FakeTokenizer:
    """One token per word, cut into windows of 3."""

    def encode(self, text):
        words = [int(w) for w in text.split()]
        windows = [type("E", (), {"ids": words[i:i + 3]})() for i in range(0, len(words), 3)]
        windows[0].overflowing = windows[1:]
        return windows[0]


class _FakeSession:
    """Every token's vector is (token id, 1)."""

    def run(self, _outputs, inputs, _options):
        ids = inputs["input_ids"].astype(np.float32)
        return [np.stack([ids, np.ones_like(ids)], axis=2)]


@pytest.mark.asyncio
async def test_a_vector_is_the_first_tokens_averaged_over_windows(tmp_path: Path):
    models = LocalModels(tmp_path)
    models._embedder = (_FakeTokenizer(), _FakeSession())
    short, long = await models.embed(["0 7", "0 5 5 7 9"])
    np.testing.assert_allclose(short, [0.0, 1.0])
    first_tokens = np.array([[0, 1], np.array([7, 1]) / 50 ** 0.5])
    expected = first_tokens.mean(axis=0)
    np.testing.assert_allclose(long, expected / np.linalg.norm(expected), rtol=1e-6)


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
