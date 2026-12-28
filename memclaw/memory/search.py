from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from itertools import islice
from pathlib import Path

import numpy as np

from ..config import MemclawConfig
from .index import MemoryIndex

# Keyword-query tokenizer: words and numbers (same notion of a token as
# FTS5's unicode61 tokenizer). Very common words are dropped — they match
# nearly every chunk and only add noise to the BM25 ranking.
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_MAX_QUERY_TERMS = 32
_STOPWORDS = frozenset("""
a about after all also am an and any are as at be been before but by can could
did do does doing don for from had has have he her here hers him his how i if
in into is it its just me my myself no not now of on or our ours out over she
so some than that the their them then there these they this those to too up
very was we were what when where which while who whom why will with would you
your yours
""".split())

# The share of its score a memory keeps however old it is.
_DECAY_FLOOR = 0.5


@dataclass
class SearchResult:
    file_path: str
    line_start: int
    line_end: int
    content: str
    score: float
    match_type: str  # "hybrid", "vector", "keyword"


class HybridSearch:
    """Hybrid search combining vector cosine similarity and BM25 keyword matching.

    Inspired by OpenClaw's approach: weighted merge of vector and text scores
    with configurable weights (default 70 % vector / 30 % keyword).
    """

    def __init__(self, config: MemclawConfig, index: MemoryIndex):
        self.config = config
        self.index = index

        # Spec #8 Phase 1: cache the embedding matrix to avoid re-reading
        # all embeddings from SQLite on every search call. Keyed on the chunk
        # count and the highest chunk id: re-indexing a file replaces its
        # rows with new (higher) ids even when the count stays the same.
        self._embedding_cache: tuple[np.ndarray, list[int]] | None = None
        self._cache_key: tuple[int, int] = (0, 0)

    async def search_media(
        self, query: str, limit: int = 5, platform: str | None = None,
    ) -> list[dict]:
        """Search stored photos and PDFs by semantic similarity, optionally
        only those saved on *platform*."""
        query_embedding = await self.index.get_embedding(query)
        return self.index.media.search(query_embedding, limit=limit, platform=platform)

    async def search(
        self,
        query: str,
        limit: int = 10,
        file_filter: str | None = None,
        *,
        exclude_file: str | None = None,
    ) -> list[SearchResult]:
        """The *limit* chunks that best match *query*, from files whose path
        contains *file_filter*. The chunks of files named *exclude_file* are
        left out before the candidates are picked, so they take no slots."""
        query_embedding = await self.index.get_embedding(query)

        # Oversample: retrieve 3x candidates for MMR filtering
        internal_limit = limit * 3

        # With a file filter, rank everything so the filter can't empty a
        # candidate list filled by other files.
        pool = None if file_filter is not None else internal_limit
        excluded = self.index.chunk_ids(exclude_file) if exclude_file else frozenset()
        vector_hits = self._vector_search(query_embedding, limit=pool, excluded=excluded)
        keyword_hits = self._keyword_search(query, limit=pool, excluded=excluded)

        # Merge produces internal_limit candidates (not yet truncated)
        candidates = self._merge(
            vector_hits, keyword_hits, internal_limit, file_filter=file_filter,
        )

        # Apply temporal decay (spec #4)
        candidates = self._apply_decay(candidates)

        # Apply MMR deduplication (spec #5) and return final top-k
        return self._apply_mmr(candidates, limit)

    # ------------------------------------------------------------------
    # Vector search (cosine similarity via numpy)
    # ------------------------------------------------------------------

    def _vector_search(
        self, query_embedding: np.ndarray, limit: int | None,
        excluded: frozenset[int] = frozenset(),
    ) -> list[tuple[int, float]]:
        # Spec #8 Phase 1: use the cached embedding matrix while the chunks
        # haven't changed, avoiding repeated deserialization from SQLite.
        version = self.index.embeddings_version()
        if version[0] == 0:
            return []

        if self._embedding_cache is None or version != self._cache_key:
            rows = self.index.chunk_embeddings(query_embedding.size)
            if not rows:
                return []
            ids = [chunk_id for chunk_id, _ in rows]
            self._embedding_cache = (np.stack([emb for _, emb in rows]), ids)
            self._cache_key = version
        matrix, ids = self._embedding_cache

        norms = np.linalg.norm(matrix, axis=1)
        q_norm = np.linalg.norm(query_embedding)
        similarities = (matrix @ query_embedding) / (norms * q_norm + 1e-8)

        ranked = np.argsort(similarities)[::-1]
        kept = (i for i in ranked if ids[i] not in excluded)
        return [(ids[i], float(similarities[i])) for i in islice(kept, limit)]

    # ------------------------------------------------------------------
    # Keyword search (FTS5 / BM25)
    # ------------------------------------------------------------------

    @staticmethod
    def _fts_query(query: str) -> str | None:
        """Turn free text into a safe FTS5 query: each word quoted (so
        punctuation and operators can't break the syntax), OR-ed so BM25
        ranks chunks by how many — and how rare — the matching words are."""
        terms: list[str] = []
        for word in _WORD_RE.findall(query.lower()):
            if word in _STOPWORDS or word in terms or len(word) < 2 and not word.isdigit():
                continue
            terms.append(word)
        if not terms:
            return None
        return " OR ".join(f'"{t}"' for t in terms[:_MAX_QUERY_TERMS])

    def _keyword_search(
        self, query: str, limit: int | None, excluded: frozenset[int] = frozenset(),
    ) -> list[tuple[int, float]]:
        fts_query = self._fts_query(query)
        if fts_query is None:
            return []
        # Enough matches that *limit* are left once the excluded are dropped.
        fetch = None if limit is None else limit + len(excluded)
        matches = self.index.keyword_matches(fts_query, fetch)
        rows = [r for r in matches if r[0] not in excluded][:limit]
        if not rows:
            return []

        # FTS5 rank is BM25 negated: more negative = better match. Scale so
        # the best match scores 1.0.
        max_abs = max(abs(r[1]) for r in rows) or 1.0
        return [(row[0], abs(row[1]) / max_abs) for row in rows]

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def _merge(
        self,
        vector_hits: list[tuple[int, float]],
        keyword_hits: list[tuple[int, float]],
        limit: int,
        file_filter: str | None = None,
    ) -> list[SearchResult]:
        combined = self._combine(_normalise(vector_hits), dict(keyword_hits))
        return self._load(combined, limit, file_filter)

    def _combine(
        self, v_scores: dict[int, float], k_scores: dict[int, float],
    ) -> list[tuple[int, float, str]]:
        """(chunk id, weighted score, match type) for every hit, best first."""
        vw = self.config.memory.vector_weight
        tw = self.config.memory.text_weight
        combined: list[tuple[int, float, str]] = []
        for cid in set(v_scores) | set(k_scores):
            final = vw * v_scores.get(cid, 0.0) + tw * k_scores.get(cid, 0.0)
            combined.append((cid, final, _match_type(in_vector=cid in v_scores, in_keyword=cid in k_scores)))
        combined.sort(key=lambda x: x[1], reverse=True)
        return combined

    def _load(
        self, combined: list[tuple[int, float, str]], limit: int, file_filter: str | None,
    ) -> list[SearchResult]:
        """The first *limit* of *combined* whose file path contains
        *file_filter*, as SearchResults."""
        results: list[SearchResult] = []
        for cid, score, match_type in combined:
            if len(results) >= limit:
                break
            chunk = self.index.get_chunk(cid)
            if chunk and (file_filter is None or file_filter in chunk.file_path):
                results.append(SearchResult(
                    file_path=chunk.file_path,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    content=chunk.content,
                    score=score,
                    match_type=match_type,
                ))
        return results

    # ------------------------------------------------------------------
    # Temporal Decay (spec #4)
    # ------------------------------------------------------------------

    _DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})\.md$")

    def _apply_decay(self, results: list[SearchResult]) -> list[SearchResult]:
        """Apply exponential time-decay, down to a floor, to search scores.

        Chunks from files matching ``YYYY-MM-DD.md`` are decayed based on age:
        the part of the score above ``_DECAY_FLOOR`` halves every
        ``decay_half_life_days``. So an old memory keeps at least that share
        of its score, and a newer one still ranks above an older one that
        matches equally well (a hard cut-off would tie all old memories).
        Evergreen files (MEMORY.md or anything not matching the date pattern)
        retain their full score.  If ``decay_half_life_days`` is 0, decay is
        disabled entirely.
        """
        half_life = self.config.memory.decay_half_life_days
        if half_life <= 0:
            return results

        lam = math.log(2) / half_life
        today = date.today()

        for result in results:
            stem = Path(result.file_path).name
            m = self._DATE_RE.search(stem)
            if m is None:
                # Evergreen file (e.g. MEMORY.md) -- no decay
                continue
            file_date = date.fromisoformat(m.group(1))
            age_days = (today - file_date).days
            if age_days < 0:
                age_days = 0
            result.score *= _DECAY_FLOOR + (1 - _DECAY_FLOOR) * math.exp(-lam * age_days)

        # Re-sort after decay
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    # ------------------------------------------------------------------
    # MMR Deduplication (spec #5)
    # ------------------------------------------------------------------

    @staticmethod
    def _jaccard_similarity(text_a: str, text_b: str) -> float:
        """Word-level Jaccard similarity between two texts."""
        set_a = set(text_a.split())
        set_b = set(text_b.split())
        if not set_a and not set_b:
            return 1.0
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    def _apply_mmr(
        self, candidates: list[SearchResult], limit: int
    ) -> list[SearchResult]:
        """Maximal Marginal Relevance filtering.

        Greedily selects results that are both relevant (high score) and
        diverse (low similarity to already-selected results).
        """
        if not candidates:
            return []

        mmr_lambda = self.config.memory.mmr_lambda
        selected: list[SearchResult] = []

        # Work with a mutable copy so we can remove picked items
        remaining = list(candidates)

        while remaining and len(selected) < limit:
            best_idx = -1
            best_mmr = -float("inf")

            for i, candidate in enumerate(remaining):
                relevance = candidate.score

                if selected:
                    max_sim = max(
                        self._jaccard_similarity(candidate.content, s.content)
                        for s in selected
                    )
                else:
                    max_sim = 0.0

                mmr_score = mmr_lambda * relevance - (1 - mmr_lambda) * max_sim

                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i

            selected.append(remaining.pop(best_idx))

        return selected


def _normalise(vector_hits: list[tuple[int, float]]) -> dict[int, float]:
    """Vector scores scaled to 0-1 (all 1.0 when they are equal)."""
    if not vector_hits:
        return {}
    max_v = max(s for _, s in vector_hits)
    min_v = min(s for _, s in vector_hits)
    range_v = max_v - min_v
    return {
        cid: (s - min_v) / range_v if range_v > 0 else 1.0
        for cid, s in vector_hits
    }


def _match_type(*, in_vector: bool, in_keyword: bool) -> str:
    if in_vector and in_keyword:
        return "hybrid"
    return "vector" if in_vector else "keyword"
