"""Compare embedding models on the same searches, through Memclaw's own index
and search. See README.md.

    python -m evals.embeddings run MODEL OUT_DIR
    python -m evals.embeddings report OUT_DIR

`run openai` needs OPENAI_API_KEY and sends only the public dataset and the
made-up notes in notes.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np

from memclaw.config import MemclawConfig
from memclaw.local_models import LocalModels
from memclaw.memory.index import MemoryIndex
from memclaw.memory.search import HybridSearch
from memclaw.openai_client import OpenAIClient

from .candidates import CANDIDATES, CandidateModel

DATASET = ("https://huggingface.co/datasets/facebook/belebele/resolve/"
           "c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/{}.jsonl")
LATIN = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
                 "a b v g d đ e ž z i j k l lj m n nj o p r s t ć u f h c č dž š".split()))
PER_CHUNK = 4  # Belebele passages in a "long" note: about Memclaw's 300 words
BATCH = 100


# What Memclaw can run (OpenAIClient, LocalModels), and what it could.
Model: TypeAlias = "OpenAIClient | LocalModels | CandidateModel"


@dataclass
class Task:
    name: str
    notes: list[str]
    questions: list[tuple[str, int]]  # (question, index of the note that answers it)


def latin(text: str) -> str:
    out = []
    for c in text:
        new = LATIN.get(c.lower(), c)
        out.append(new.capitalize() if c.isupper() and c.lower() in LATIN else new)
    return "".join(out)


def belebele(out: Path, code: str) -> tuple[list[str], list[tuple[str, int]]]:
    """The passages, and each question with its passage's index. The dataset
    has the same order in every language."""
    file = out / f"{code}.jsonl"
    if not file.exists():
        partial = file.with_suffix(".partial")
        urllib.request.urlretrieve(DATASET.format(code), partial)
        partial.rename(file)
    passages: dict[str, int] = {}
    questions = []
    for row in map(json.loads, file.read_text().splitlines()):
        passage = passages.setdefault(row["flores_passage"], len(passages))
        questions.append((row["question"], passage))
    return list(passages), questions


def long_notes(name: str, passages: list[str], questions: list[tuple[str, int]]) -> Task:
    """Several unrelated passages in one long entry, which gets one vector."""
    n = len(passages) // PER_CHUNK
    return Task(name, ["\n\n".join(passages[i::n]) for i in range(n)],
                [(q, i % n) for q, i in questions])


def tasks(out: Path) -> list[Task]:
    en, en_q = belebele(out, "eng_Latn")
    cyr, cyr_q = belebele(out, "srp_Cyrl")
    sr, sr_q = [latin(p) for p in cyr], [(latin(q), i) for q, i in cyr_q]
    mine = json.loads((Path(__file__).parent / "notes.json").read_text())
    note_en, note_sr, ask_en, ask_sr = (list(column) for column in zip(*mine))

    def ask(questions: list[str]) -> list[tuple[str, int]]:
        return [(q, i) for i, q in enumerate(questions)]

    return [
        Task("public: English", en, en_q),
        Task("public: Serbian", sr, sr_q),
        Task("public: Serbian, Cyrillic", cyr, cyr_q),
        Task("public: Serbian question, English notes", en, sr_q),
        Task("public: English question, Serbian notes", sr, en_q),
        long_notes("public, long notes: English", en, en_q),
        long_notes("public, long notes: Serbian", sr, sr_q),
        Task("memories: English", note_en, ask(ask_en)),
        Task("memories: Serbian", note_sr, ask(ask_sr)),
        Task("memories: Serbian question, English notes", note_en, ask(ask_sr)),
        Task("memories: English question, Serbian notes", note_sr, ask(ask_en)),
    ]


class EvalIndex(MemoryIndex):
    """Memclaw's index, with the prefixes some candidates want."""

    prefixes = ("", "")  # before a question, before a note

    async def get_embedding(self, text: str) -> np.ndarray:  # only questions, here
        return (await super().get_embeddings([self.prefixes[0] + text]))[0]

    async def get_embeddings(self, texts: list[str]) -> list[np.ndarray]:
        return await super().get_embeddings([self.prefixes[1] + t for t in texts])


def rank(files: list[str], answer: int) -> int:
    """The answer's place among the files found, from 1; 0 if not found."""
    found = [int(Path(f).stem) for f in dict.fromkeys(files)]
    return found.index(answer) + 1 if answer in found else 0


async def run_task(task: Task, models: Model) -> dict[str, list[int]]:
    """Each question's rank by the embeddings alone, and by Memclaw's search."""
    with tempfile.TemporaryDirectory() as home:
        config = MemclawConfig(memory_dir=Path(home))
        for file in config.memory_dir.glob("*.md"):  # the default MEMORY.md, AGENTS.md
            file.unlink()
        for i, note in enumerate(task.notes):
            (config.memory_dir / f"{i}.md").write_text(note)
        index = EvalIndex(config)
        index._models = models
        if isinstance(models, CandidateModel):
            index.prefixes = models.prefixes
        # In batches first: sync and search then find every vector in the cache.
        question_prefix, note_prefix = index.prefixes
        texts = [note_prefix + note for note in task.notes]
        texts += [question_prefix + question for question, _ in task.questions]
        for start in range(0, len(texts), BATCH):
            await MemoryIndex.get_embeddings(index, texts[start:start + BATCH])
        await index.sync()
        search = HybridSearch(config, index)
        ranks: dict[str, list[int]] = {"embeddings": [], "search": []}
        for question, answer in task.questions:
            vector = await index.get_embedding(question)
            chunks = [index.get_chunk(i) for i, _ in search._vector_search(vector, limit=50)]
            ranks["embeddings"].append(rank([c.file_path for c in chunks if c], answer))
            ranks["search"].append(
                rank([r.file_path for r in await search.search(question)], answer))
        index.close()
    return ranks


def load(name: str, models_dir: Path) -> Model:
    if name == "openai":
        return OpenAIClient(os.environ["OPENAI_API_KEY"])
    return LocalModels(models_dir) if name == "bge-m3" else CandidateModel(name, models_dir)


async def run(name: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    models = load(name, out / "models")
    todo = tasks(out)
    await models.embed(["warm up"])
    times = []
    for question, _ in todo[0].questions[:20]:
        start = time.perf_counter()
        await models.embed([question])
        times.append(time.perf_counter() - start)
    ranks = {}
    for task in todo:
        ranks[task.name] = await run_task(task, models)
        print(name, task.name, flush=True)
    results = {"ms_per_question": round(float(np.median(times)) * 1000), "ranks": ranks}
    (out / f"{name}.json").write_text(json.dumps(results))
    await models.close()


def found(ranks: list[int], first: int) -> np.ndarray:
    """1 for each question whose note is among the *first* results, else 0."""
    r = np.array(ranks)
    return ((r > 0) & (r <= first)).astype(int)


def beyond_chance(difference: np.ndarray, answers: np.ndarray) -> bool:
    """Whether the mean difference keeps its sign in 95% of 4,000 resamples of
    the notes (questions about one note aren't independent)."""
    notes, which = np.unique(answers, return_inverse=True)
    total, count = np.bincount(which, difference), np.bincount(which)
    picks = np.random.default_rng(0).multinomial(
        len(notes), np.ones(len(notes)) / len(notes), size=4000)
    low, high = np.percentile((picks @ total) / (picks @ count), [2.5, 97.5])
    return bool(low > 0 or high < 0)


def report(out: Path) -> None:
    """Share of questions whose note came first / in the first five. "+" or "-":
    better or worse than OpenAI by more than chance."""
    answers = {t.name: np.array([i for _, i in t.questions]) for t in tasks(out)}
    openai = json.loads((out / "openai.json").read_text())["ranks"]
    for file in sorted(out.glob("*.json")):
        results = json.loads(file.read_text())
        print(f"\n{file.stem}: {results['ms_per_question']} ms per question")
        for task, kinds in results["ranks"].items():
            cells = []
            for kind, ranks in kinds.items():
                for first in (1, 5):
                    ours = found(ranks, first)
                    difference = ours - found(openai[task][kind], first)
                    mark = " "
                    if beyond_chance(difference, answers[task]):
                        mark = "+" if difference.mean() > 0 else "-"
                    cells.append(f"{kind} {first}: {ours.mean():4.0%}{mark}")
            print(f"  {task:44} " + "  ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("model", choices=["openai", "bge-m3", *CANDIDATES])
    report_parser = commands.add_parser("report")
    for command in (run_parser, report_parser):
        command.add_argument("out", type=Path)
    options = parser.parse_args()
    if options.command == "report":
        report(options.out)
    else:
        asyncio.run(run(options.model, options.out))


if __name__ == "__main__":
    main()
