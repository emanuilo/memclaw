"""Local embedding models Memclaw doesn't use, for comparison. See README.md."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from onnxruntime import InferenceSession
from tokenizers import Tokenizer

BATCH = 8


@dataclass(frozen=True)
class Candidate:
    repo: str
    revision: str
    files: tuple[str, ...]  # the ONNX model first
    pooling: str  # "mean", "first" token, or "output": the model pools itself
    max_tokens: int
    query_prefix: str = ""
    passage_prefix: str = ""


CANDIDATES = {
    "bge-m3-int8": Candidate(
        "Xenova/bge-m3", "4de13258303883538bd53b696b452bf8099f0858",
        ("onnx/model_quantized.onnx",), "first", 2048),
    "minilm": Candidate(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42", ("onnx/model.onnx",), "mean", 128),
    "embeddinggemma-300m-int8": Candidate(
        "onnx-community/embeddinggemma-300m-ONNX", "5090578d9565bb06545b4552f76e6bc2c93e4a66",
        ("onnx/model_quantized.onnx", "onnx/model_quantized.onnx_data"), "output", 2048,
        "task: search result | query: ", "title: none | text: "),
    "e5-base-int8": Candidate(
        "Xenova/multilingual-e5-base", "1ec9243030a27d1a115d5c340572074c125b58b2",
        ("onnx/model_quantized.onnx",), "mean", 512, "query: ", "passage: "),
}


class CandidateModel:
    """A candidate, with what the eval needs of `LocalModels`."""

    def __init__(self, name: str, models_dir: Path):
        spec = CANDIDATES[name]
        self.embedding_model = name
        self.query_prefix, self.passage_prefix = spec.query_prefix, spec.passage_prefix
        folder = models_dir / name
        for file in (*spec.files, "tokenizer.json"):
            hf_hub_download(spec.repo, file, revision=spec.revision, local_dir=folder)
        self._pooling = spec.pooling
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(spec.max_tokens)
        self._pad = self._tokenizer.token_to_id("<pad>") or 0
        self._session = InferenceSession(
            str(folder / spec.files[0]), providers=["CPUExecutionProvider"])

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed, texts)

    async def close(self) -> None:
        pass

    def _embed(self, texts: list[str]) -> list[list[float]]:
        ids = [self._tokenizer.encode(text).ids for text in texts]
        by_length = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        vectors: dict[int, list[float]] = {}
        for start in range(0, len(ids), BATCH):
            batch = by_length[start:start + BATCH]
            vectors.update(zip(batch, self._run([ids[i] for i in batch])))
        return [vectors[i] for i in range(len(ids))]

    def _run(self, batch: list[list[int]]) -> list[list[float]]:
        ids = np.full((len(batch), max(map(len, batch))), self._pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for row, tokens in enumerate(batch):
            ids[row, :len(tokens)] = tokens
            mask[row, :len(tokens)] = 1
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        wanted = {i.name for i in self._session.get_inputs()}
        inputs = {name: value for name, value in inputs.items() if name in wanted}
        if self._pooling == "output":
            vectors = np.asarray(self._session.run(["sentence_embedding"], inputs)[0])
        else:
            tokens = np.asarray(self._session.run(None, inputs)[0])
            weights = mask[:, :, None]
            vectors = (tokens[:, 0] if self._pooling == "first"
                       else (tokens * weights).sum(axis=1) / weights.sum(axis=1))
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).tolist()
