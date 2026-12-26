"""Memory search and voice transcription on this computer, without OpenAI.

`LocalModels` runs two models in this process, on the CPU:

  - bge-m3 (ONNX), int8-compressed          — embeddings for search
  - Whisper large-v3-turbo, int8-compressed — voice messages

Their files are downloaded once from Hugging Face into the memory dir
(`MemclawConfig.models_dir`); after that nothing here uses the network. The
libraries are imported only when a model is used, so an install that uses
OpenAI never loads them.
"""

from __future__ import annotations

import asyncio
import io
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from onnxruntime import InferenceSession
    from tokenizers import Tokenizer


@dataclass(frozen=True)
class ModelFiles:
    """The files of one model on Hugging Face, at a fixed revision (so every
    install runs the same bytes)."""

    name: str  # also its folder: give a new version of a model a new name
    repo: str
    revision: str
    files: tuple[str, ...]

    def missing(self, models_dir: Path) -> list[str]:
        return [f for f in self.files if not (models_dir / self.name / f).is_file()]

    def download(self, models_dir: Path) -> Path:
        """The model's folder, after downloading what isn't there yet. A file
        only appears under its name once it is complete."""
        folder = models_dir / self.name
        missing = self.missing(models_dir)
        if missing:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.utils import logging

            logging.set_verbosity_error()  # no advice to sign in to Hugging Face
            for file in missing:
                hf_hub_download(self.repo, file, revision=self.revision, local_dir=folder)
        return folder


EMBEDDING = ModelFiles(
    "bge-m3-int8", "Xenova/bge-m3", "4de13258303883538bd53b696b452bf8099f0858",
    ("onnx/model_quantized.onnx", "tokenizer.json"),
)
WHISPER = ModelFiles(
    "whisper-large-v3-turbo-int8", "Zoont/faster-whisper-large-v3-turbo-int8-ct2",
    "846f74797293e5f605d509a6ab5395a1f2f2874e",
    ("model.bin", "config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"),
)
DOWNLOAD_SIZE = "1.4 GB"

_MAX_TOKENS = 2048  # read at once; bge-m3 can take more, for more memory
_OVERLAP = 50  # tokens a longer text's windows share
# Windows embedded at once, and their tokens (padding included): memory use
# grows with both. 2,048 tokens peak at about 1.7 GB.
_BATCH = 8
_BATCH_TOKENS = 2048
_PAD = 1  # bge-m3's padding token


def is_supported() -> bool:
    """Whether the libraries are installed: pyproject.toml leaves them out on
    systems they aren't made for."""
    return all(find_spec(name) for name in ("onnxruntime", "faster_whisper"))


class ModelDownloadError(Exception):
    """The local models could not be downloaded."""


class LocalModels:
    """The local counterpart of `OpenAIClient` (see memclaw.search_voice)."""

    embedding_model = EMBEDDING.name

    def __init__(self, models_dir: Path):
        self._dir = models_dir
        self._embedder: tuple[Tokenizer, InferenceSession] | None = None
        self._loading = threading.Lock()
        self._transcribing = threading.Lock()

    def is_downloaded(self) -> bool:
        return not any(model.missing(self._dir) for model in (EMBEDDING, WHISPER))

    def download(self) -> None:
        """Download the missing files, with progress bars in the terminal.
        Raises ModelDownloadError if that fails; finished files are kept."""
        try:
            for model in (EMBEDDING, WHISPER):
                model.download(self._dir)
        except Exception as exc:  # network, disk or Hugging Face errors, all of their own types
            raise ModelDownloadError(str(exc)) from exc

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """One embedding vector per text, in order."""
        return await asyncio.to_thread(self._embed, texts)

    async def transcribe(self, audio: bytes, *, filename: str, mime_type: str) -> str:
        """Speech to text. The format is read from the audio itself, so
        *filename* and *mime_type* (which OpenAI needs) are unused."""
        return await asyncio.to_thread(self._transcribe, audio)

    async def close(self) -> None:
        self._embedder = None

    def _load_embedder(self) -> tuple[Tokenizer, InferenceSession]:
        with self._loading:
            if self._embedder is None:
                from onnxruntime import InferenceSession
                from tokenizers import Tokenizer

                folder = EMBEDDING.download(self._dir)
                tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
                tokenizer.enable_truncation(_MAX_TOKENS, stride=_OVERLAP)
                session = InferenceSession(
                    str(folder / "onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])
                self._embedder = (tokenizer, session)
            return self._embedder

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """A text longer than the model reads at once is cut into windows; its
        vector is the mean of theirs, so its end can be found too."""
        tokenizer, session = self._load_embedder()
        windows: list[list[int]] = []
        owners: list[int] = []  # the index of each window's text
        for i, text in enumerate(texts):
            encoded = tokenizer.encode(text)
            for window in (encoded, *encoded.overflowing):
                windows.append(window.ids)
                owners.append(i)
        vectors = np.concatenate([_run(session, batch) for batch in _batches(windows)])
        means = np.stack([vectors[np.array(owners) == i].mean(axis=0) for i in range(len(texts))])
        return _unit(means).tolist()

    def _transcribe(self, audio: bytes) -> str:
        # Loaded for each message (about half a second) rather than kept: it
        # takes over 1 GB of memory, and voice messages are rare. One at a
        # time, for the same reason.
        with self._transcribing:
            from faster_whisper import WhisperModel

            folder = WHISPER.download(self._dir)
            model = WhisperModel(
                str(folder), device="cpu", compute_type="int8", local_files_only=True)
            segments, _ = model.transcribe(io.BytesIO(audio))
            return " ".join(segment.text.strip() for segment in segments)


def _batches(windows: list[list[int]]) -> Iterator[list[list[int]]]:
    """*windows* in order, as many together as the limits allow."""
    batch: list[list[int]] = []
    for window in windows:
        longest = max(map(len, (*batch, window)))
        if batch and (len(batch) == _BATCH or longest * (len(batch) + 1) > _BATCH_TOKENS):
            yield batch
            batch = []
        batch.append(window)
    if batch:
        yield batch


def _run(session: InferenceSession, windows: list[list[int]]) -> np.ndarray:
    """The model's vector for each window (a list of token ids): what it makes
    of the first token, which bge-m3 is trained to use for the whole text."""
    from onnxruntime import RunOptions

    # Give memory back after each call: otherwise the peak is kept for as long
    # as the bot runs, next to what a voice message needs.
    options = RunOptions()
    options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
    ids = np.full((len(windows), max(map(len, windows))), _PAD, dtype=np.int64)
    for row, window in zip(ids, windows):
        row[:len(window)] = window
    mask = (ids != _PAD).astype(np.int64)
    [tokens, *_] = session.run(None, {"input_ids": ids, "attention_mask": mask}, options)
    return _unit(np.asarray(tokens)[:, 0])


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
