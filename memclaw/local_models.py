"""Memory search and voice transcription on this computer, without OpenAI.

`LocalModels` runs two models in this process, on the CPU:

  - multilingual-e5-small (ONNX)           — embeddings for search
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
    "multilingual-e5-small", "intfloat/multilingual-e5-small",
    "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    ("onnx/model.onnx", "onnx/tokenizer.json"),
)
WHISPER = ModelFiles(
    "whisper-large-v3-turbo-int8", "Zoont/faster-whisper-large-v3-turbo-int8-ct2",
    "846f74797293e5f605d509a6ab5395a1f2f2874e",
    ("model.bin", "config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"),
)
DOWNLOAD_SIZE = "1.3 GB"

_MAX_TOKENS = 512  # what multilingual-e5-small reads of a text
_OVERLAP = 50  # tokens a longer text's windows share
_BATCH = 8  # windows embedded at once; keeps memory use low
_PAD = 1  # multilingual-e5-small's padding token


def is_supported() -> bool:
    """Whether the libraries are installed: pyproject.toml leaves them out on
    systems they aren't made for."""
    return all(find_spec(name) for name in ("onnxruntime", "faster_whisper"))


class ModelDownloadError(Exception):
    """The local models could not be downloaded."""


class LocalModels:
    """The local counterpart of `OpenAIClient` (see memclaw.search_voice)."""

    embedding_model = EMBEDDING.name
    # multilingual-e5 is trained with these in front of every text.
    query_prefix = "query: "
    passage_prefix = "passage: "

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

                folder = EMBEDDING.download(self._dir) / "onnx"
                tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
                tokenizer.enable_truncation(_MAX_TOKENS, stride=_OVERLAP)
                session = InferenceSession(
                    str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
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
        vectors = np.concatenate([
            _run(session, windows[start:start + _BATCH])
            for start in range(0, len(windows), _BATCH)
        ])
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


def _run(session: InferenceSession, windows: list[list[int]]) -> np.ndarray:
    """The model's vector for each window (a list of token ids)."""
    ids = np.full((len(windows), max(map(len, windows))), _PAD, dtype=np.int64)
    for row, window in zip(ids, windows):
        row[:len(window)] = window
    mask = (ids != _PAD).astype(np.int64)
    inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    wanted = {i.name for i in session.get_inputs()}
    [tokens, *_] = session.run(None, {k: v for k, v in inputs.items() if k in wanted})
    return _mean_vectors(np.asarray(tokens), mask)


def _mean_vectors(tokens: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Each window's vector: the mean of its real (not padding) tokens'
    vectors, scaled to length 1."""
    weights = mask[:, :, None].astype(np.float32)
    return _unit((tokens * weights).sum(axis=1) / weights.sum(axis=1))


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
