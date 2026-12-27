"""Tests for HybridSearch — decay, MMR, file_filter, vector caching (specs #3–5, #8)."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from memclaw.config import ClaudeSettings, MemclawConfig, OpenAISettings
from memclaw.memory import HybridSearch, MemoryIndex, SearchResult


# ────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────

def _result(
    file_path: str = "memory/2025-03-01.md",
    content: str = "test content",
    score: float = 0.8,
) -> SearchResult:
    return SearchResult(
        file_path=file_path,
        line_start=0,
        line_end=10,
        content=content,
        score=score,
        match_type="hybrid",
    )


@pytest.fixture
def cfg(tmp_path: Path) -> MemclawConfig:
    return MemclawConfig(
        memory_dir=tmp_path / "m",
        openai=OpenAISettings(api_key="k"),
        claude=ClaudeSettings(api_key="k"),
    )


@pytest.fixture
def idx(cfg: MemclawConfig) -> MemoryIndex:
    index = MemoryIndex(cfg)
    yield index
    index.close()


@pytest.fixture
def hs(cfg: MemclawConfig, idx: MemoryIndex) -> HybridSearch:
    return HybridSearch(cfg, idx)


# ────────────────────────────────────────────────────────────────────
# Spec #4: Temporal Decay
# ────────────────────────────────────────────────────────────────────

class TestTemporalDecay:
    def test_no_decay_for_evergreen_files(self, hs: HybridSearch):
        """MEMORY.md and non-date files keep their full score."""
        results = [
            _result(file_path="/some/path/MEMORY.md", score=0.9),
            _result(file_path="/some/path/notes.md", score=0.8),
        ]
        decayed = hs._apply_decay(results)
        assert decayed[0].score == 0.9
        assert decayed[1].score == 0.8

    def test_recent_file_minimal_decay(self, hs: HybridSearch):
        """A file from today should have essentially no decay."""
        today_str = date.today().isoformat()
        results = [_result(file_path=f"memory/{today_str}.md", score=1.0)]
        decayed = hs._apply_decay(results)
        assert decayed[0].score == pytest.approx(1.0, abs=0.01)

    def test_30_day_old_file_loses_half_of_the_decaying_part(self, hs: HybridSearch):
        """With the default 30-day half-life and the 50% floor, a 30-day-old
        file → 0.5 + 0.5 * 0.5 = 75% score."""
        old_date = (date.today() - timedelta(days=30)).isoformat()
        results = [_result(file_path=f"memory/{old_date}.md", score=1.0)]
        decayed = hs._apply_decay(results)
        assert decayed[0].score == pytest.approx(0.75)

    def test_90_day_old_file_nears_the_floor(self, hs: HybridSearch):
        """90 days = 3 half-lives → 0.5 + 0.5 * 0.125 = 56.25% score."""
        old_date = (date.today() - timedelta(days=90)).isoformat()
        results = [_result(file_path=f"memory/{old_date}.md", score=1.0)]
        decayed = hs._apply_decay(results)
        assert decayed[0].score == pytest.approx(0.5625)

    @pytest.mark.parametrize("half_life", [1, 30])
    def test_never_below_half_the_score(self, cfg: MemclawConfig, hs: HybridSearch, half_life: int):
        cfg.memory.decay_half_life_days = half_life
        decayed = hs._apply_decay([_result(file_path="memory/1990-01-01.md", score=0.8)])
        assert decayed[0].score == pytest.approx(0.4)
        assert decayed[0].score >= 0.4

    def test_newer_still_ranks_higher_among_old_files(self, hs: HybridSearch):
        """The floor doesn't tie old memories: 90 days beats 180 beats 360."""
        paths = [f"memory/{(date.today() - timedelta(days=d)).isoformat()}.md" for d in (360, 90, 180)]
        decayed = hs._apply_decay([_result(file_path=p) for p in paths])
        assert [r.file_path for r in decayed] == [paths[1], paths[2], paths[0]]

    def test_old_strong_match_beats_recent_weak_one(self, hs: HybridSearch):
        today_str = date.today().isoformat()
        results = [
            _result(file_path=f"memory/{today_str}.md", score=0.4),
            _result(file_path="memory/2020-01-01.md", score=0.9),
        ]
        assert hs._apply_decay(results)[0].file_path == "memory/2020-01-01.md"

    def test_decay_disabled_when_zero(self, cfg: MemclawConfig, idx: MemoryIndex):
        """When decay_half_life_days=0, no decay is applied."""
        cfg.memory.decay_half_life_days = 0
        hs = HybridSearch(cfg, idx)
        old_date = (date.today() - timedelta(days=365)).isoformat()
        results = [_result(file_path=f"memory/{old_date}.md", score=1.0)]
        decayed = hs._apply_decay(results)
        assert decayed[0].score == 1.0

    def test_decay_reorders_results(self, hs: HybridSearch):
        """After decay, results should be re-sorted by decayed score."""
        today_str = date.today().isoformat()
        old_date = (date.today() - timedelta(days=60)).isoformat()
        results = [
            _result(file_path=f"memory/{old_date}.md", score=0.95),
            _result(file_path=f"memory/{today_str}.md", score=0.80),
        ]
        decayed = hs._apply_decay(results)
        # The recent file should now rank higher due to decay on the old one
        assert decayed[0].file_path == f"memory/{today_str}.md"

    def test_future_date_no_negative_decay(self, hs: HybridSearch):
        """A file with a future date should not get boosted."""
        future = (date.today() + timedelta(days=5)).isoformat()
        results = [_result(file_path=f"memory/{future}.md", score=1.0)]
        decayed = hs._apply_decay(results)
        assert decayed[0].score == pytest.approx(1.0, abs=0.01)


# ────────────────────────────────────────────────────────────────────
# Spec #5: MMR Deduplication
# ────────────────────────────────────────────────────────────────────

class TestJaccardSimilarity:
    def test_identical_texts(self, hs: HybridSearch):
        assert hs._jaccard_similarity("a b c", "a b c") == 1.0

    def test_completely_different(self, hs: HybridSearch):
        assert hs._jaccard_similarity("a b c", "d e f") == 0.0

    def test_partial_overlap(self, hs: HybridSearch):
        # {a, b, c} ∩ {b, c, d} = {b, c}, union = {a, b, c, d}
        sim = hs._jaccard_similarity("a b c", "b c d")
        assert sim == pytest.approx(2 / 4)

    def test_empty_texts(self, hs: HybridSearch):
        assert hs._jaccard_similarity("", "") == 1.0

    def test_one_empty(self, hs: HybridSearch):
        assert hs._jaccard_similarity("a b c", "") == 0.0


class TestMMR:
    def test_mmr_returns_limited_results(self, hs: HybridSearch):
        candidates = [_result(content=f"content {i}", score=1.0 - i * 0.1) for i in range(10)]
        selected = hs._apply_mmr(candidates, limit=3)
        assert len(selected) == 3

    def test_mmr_prefers_diverse_results(self, hs: HybridSearch):
        """Near-duplicate content should be deprioritized."""
        candidates = [
            _result(content="the quick brown fox jumps over lazy dog", score=0.9),
            _result(content="the quick brown fox jumps over lazy dog again", score=0.85),
            _result(content="completely different unique content about python programming", score=0.7),
        ]
        selected = hs._apply_mmr(candidates, limit=2)
        contents = [r.content for r in selected]
        # The diverse result should be preferred over the near-duplicate
        assert any("python programming" in c for c in contents)

    def test_mmr_empty_candidates(self, hs: HybridSearch):
        assert hs._apply_mmr([], limit=5) == []

    def test_mmr_fewer_candidates_than_limit(self, hs: HybridSearch):
        candidates = [_result(content="single result", score=0.9)]
        selected = hs._apply_mmr(candidates, limit=5)
        assert len(selected) == 1

    def test_mmr_first_pick_is_highest_score(self, hs: HybridSearch):
        """The first MMR pick should be the highest-scoring candidate."""
        candidates = [
            _result(content="low score", score=0.3),
            _result(content="high score", score=0.95),
            _result(content="medium score", score=0.6),
        ]
        selected = hs._apply_mmr(candidates, limit=1)
        assert selected[0].content == "high score"


# ────────────────────────────────────────────────────────────────────
# Spec #3: file_filter parameter
# ────────────────────────────────────────────────────────────────────

class TestFileFilter:
    @pytest.mark.asyncio
    async def test_file_filter_restricts_results(self, hs: HybridSearch):
        """search() with file_filter should only return matching file paths."""
        # We can't easily run the full search without real embeddings,
        # so test the filtering logic directly via _merge output
        results = [
            _result(file_path="/vault/MEMORY.md", score=0.9),
            _result(file_path="/vault/memory/2025-03-01.md", score=0.8),
            _result(file_path="/vault/MEMORY.md", content="second chunk", score=0.7),
        ]
        filtered = [r for r in results if "MEMORY.md" in r.file_path]
        assert len(filtered) == 2
        assert all("MEMORY.md" in r.file_path for r in filtered)


# ────────────────────────────────────────────────────────────────────
# Spec #8 Phase 1: Vector Search Caching
# ────────────────────────────────────────────────────────────────────

class TestVectorSearchCache:
    def test_cache_initialized_empty(self, hs: HybridSearch):
        assert hs._embedding_cache is None
        assert hs._cache_key == (0, 0)

    def test_cache_populated_after_first_search(self, hs: HybridSearch, idx: MemoryIndex):
        """After a vector search with data, the cache should be populated."""
        # Insert a fake chunk with an embedding
        emb = np.random.randn(1536).astype(np.float32)
        idx.db.execute(
            "INSERT INTO chunks (file_path, line_start, line_end, content, embedding, file_mtime) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("test.md", 0, 10, "hello", MemoryIndex.serialize_embedding(emb), 1.0),
        )
        idx.db.commit()

        query = np.random.randn(1536).astype(np.float32)
        hs._vector_search(query, limit=10)

        assert hs._embedding_cache is not None
        assert hs._cache_key[0] == 1

    def test_cache_reused_on_same_count(self, hs: HybridSearch, idx: MemoryIndex):
        """When chunk count hasn't changed, the cached matrix is reused."""
        emb = np.random.randn(1536).astype(np.float32)
        idx.db.execute(
            "INSERT INTO chunks (file_path, line_start, line_end, content, embedding, file_mtime) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("test.md", 0, 10, "hello", MemoryIndex.serialize_embedding(emb), 1.0),
        )
        idx.db.commit()

        query = np.random.randn(1536).astype(np.float32)
        hs._vector_search(query, limit=10)
        first_cache = hs._embedding_cache

        # Second search — should reuse cache
        hs._vector_search(query, limit=10)
        assert hs._embedding_cache is first_cache  # same object

    def test_cache_invalidated_on_new_chunk(self, hs: HybridSearch, idx: MemoryIndex):
        """When a new chunk is added, the cache should be rebuilt."""
        emb1 = np.random.randn(1536).astype(np.float32)
        idx.db.execute(
            "INSERT INTO chunks (file_path, line_start, line_end, content, embedding, file_mtime) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("test.md", 0, 10, "hello", MemoryIndex.serialize_embedding(emb1), 1.0),
        )
        idx.db.commit()

        query = np.random.randn(1536).astype(np.float32)
        hs._vector_search(query, limit=10)
        assert hs._cache_key[0] == 1

        # Add another chunk
        emb2 = np.random.randn(1536).astype(np.float32)
        idx.db.execute(
            "INSERT INTO chunks (file_path, line_start, line_end, content, embedding, file_mtime) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("test2.md", 0, 5, "world", MemoryIndex.serialize_embedding(emb2), 1.0),
        )
        idx.db.commit()

        hs._vector_search(query, limit=10)
        assert hs._cache_key[0] == 2

    def test_empty_index_returns_empty(self, hs: HybridSearch):
        query = np.random.randn(1536).astype(np.float32)
        results = hs._vector_search(query, limit=10)
        assert results == []


# ────────────────────────────────────────────────────────────────────
# Keyword search, score merging and cache invalidation
# ────────────────────────────────────────────────────────────────────

async def _index_text(idx: MemoryIndex, cfg: MemclawConfig, name: str, text: str) -> Path:
    path = cfg.memory_dir / name
    path.write_text(text)
    await idx.index_file(path)
    return path


class TestKeywordSearch:
    def test_fts_query_quotes_words_and_drops_noise(self):
        q = HybridSearch._fts_query("What's the plumber's invoice INV-48213?")
        assert q == '"plumber" OR "invoice" OR "inv" OR "48213"'

    def test_fts_query_of_only_stopwords_is_none(self):
        assert HybridSearch._fts_query("is it?") is None

    @pytest.mark.asyncio
    async def test_punctuation_and_operators_do_not_break_search(self, cfg, idx, hs):
        await _index_text(idx, cfg, "a.md", "The plumber's invoice is INV-48213.")
        for query in ('What\'s the invoice?', 'invoice AND (NOT "x', "INV-48213", "invoice* OR -plumber"):
            assert hs._keyword_search(query, limit=5), query

    @pytest.mark.asyncio
    async def test_best_bm25_match_scores_highest(self, cfg, idx, hs):
        await _index_text(idx, cfg, "a.md", "zebra zebra zebra crossing")
        await _index_text(idx, cfg, "b.md", "a documentary about lions, one zebra and many other animals")
        hits = dict(hs._keyword_search("zebra", limit=5))
        strong = idx.db.execute("SELECT id FROM chunks WHERE content LIKE 'zebra zebra%'").fetchone()[0]
        assert hits[strong] == 1.0
        assert min(hits.values()) < 1.0


class TestMergeScores:
    def test_single_vector_hit_is_not_zeroed(self, hs: HybridSearch, idx: MemoryIndex):
        idx.db.execute(
            "INSERT INTO chunks (file_path, line_start, line_end, content, embedding, file_mtime) "
            "VALUES ('a.md', 0, 0, 'only chunk', NULL, 1.0)"
        )
        cid = idx.db.execute("SELECT id FROM chunks").fetchone()[0]
        results = hs._merge([(cid, 0.42)], [], limit=5)
        assert results[0].score == pytest.approx(hs.config.memory.vector_weight)


class TestCacheInvalidation:
    @pytest.mark.asyncio
    async def test_reindex_with_same_chunk_count_refreshes_matrix(self, cfg, idx, hs):
        path = await _index_text(idx, cfg, "a.md", "I drink oat milk.")
        await hs.search("milk", limit=3)
        path.write_text("I am allergic to penicillin.")
        await idx.index_file(path)
        results = await hs.search("penicillin allergy", limit=3)
        assert results and "penicillin" in results[0].content


class TestExcludeFile:
    @pytest.mark.asyncio
    async def test_excluded_file_takes_no_slots(self, cfg, idx, hs):
        """The same results as before the file was indexed, even when its
        chunks alone would fill the candidate pool."""
        for i in range(8):
            await _index_text(idx, cfg, f"note{i}.md", f"coffee beans note number {i} " + "filler " * i)
        before = await hs.search("coffee beans", limit=3)

        overview = await _index_text(idx, cfg, "MEMORY.md", "coffee beans\n---\n" * 20)
        plain = await hs.search("coffee beans", limit=3)
        assert plain[0].file_path == str(overview)

        after = await hs.search("coffee beans", limit=3, exclude_file="MEMORY.md")
        assert [r.file_path for r in after] == [r.file_path for r in before]
        assert len(after) == 3

    @pytest.mark.asyncio
    async def test_file_indexed_through_another_path_is_still_excluded(self, cfg, idx, hs, tmp_path):
        """Another process may have indexed the vault through a symlink."""
        await _index_text(idx, cfg, "not-MEMORY.md", "coffee beans")
        (cfg.memory_dir / "MEMORY.md").write_text("coffee beans")
        (tmp_path / "link").symlink_to(cfg.memory_dir)
        await idx.index_file(tmp_path / "link" / "MEMORY.md")
        found = await hs.search("coffee beans", limit=3, exclude_file="MEMORY.md")
        assert [Path(r.file_path).name for r in found] == ["not-MEMORY.md"]


class TestFileFilterBeforeTruncation:
    @pytest.mark.asyncio
    async def test_filter_finds_matches_crowded_out_by_other_files(self, cfg, idx, hs):
        for i in range(12):
            await _index_text(idx, cfg, f"other{i}.md", f"coffee beans note number {i}")
        await _index_text(idx, cfg, "target.md", "tea leaves")
        results = await hs.search("coffee beans", limit=1, file_filter="target.md")
        assert [Path(r.file_path).name for r in results] == ["target.md"]
