"""Tests for MemoryIndex — particularly the embedding cache (spec #6)."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from memclaw.config import ClaudeSettings, MemclawConfig, OpenAISettings
from memclaw.memory import HybridSearch, MemoryIndex, MemoryVault, PdfMeta
from memclaw.openai_client import OpenAIClient


@pytest.fixture
def cfg(tmp_path: Path) -> MemclawConfig:
    return MemclawConfig(
        memory_dir=tmp_path / "m",
        openai=OpenAISettings(api_key="test-key"),
        claude=ClaudeSettings(api_key="test-key"),
    )


@pytest.fixture
def idx(cfg: MemclawConfig) -> MemoryIndex:
    index = MemoryIndex(cfg)
    yield index
    index.close()


class TestEmbeddingCacheTable:
    def test_embedding_cache_table_exists(self, idx: MemoryIndex):
        """The embedding_cache table should be created on init."""
        row = idx.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='embedding_cache'"
        ).fetchone()
        assert row is not None

    def test_embedding_cache_schema(self, idx: MemoryIndex):
        """Check the cache table has the expected columns."""
        cursor = idx.db.execute("PRAGMA table_info(embedding_cache)")
        cols = {row[1] for row in cursor.fetchall()}
        assert {"content_hash", "embedding", "model", "created_at"} <= cols


class TestEmbeddingCacheBehavior:
    @pytest.mark.asyncio
    async def test_cache_miss_calls_api(self, idx: MemoryIndex):
        """On cache miss, the OpenAI API is called."""
        fake_emb = np.random.randn(1536).astype(np.float32)
        vectors = [fake_emb.tolist()]

        with patch.object(idx, "_models", OpenAIClient("k")) as mock_openai:
            mock_openai.embed = AsyncMock(return_value=vectors)

            result = await idx.get_embeddings(["hello world"])
            assert len(result) == 1
            assert result[0].shape == (1536,)
            mock_openai.embed.assert_called_once()

    @pytest.mark.asyncio
    async def test_cache_hit_skips_api(self, idx: MemoryIndex):
        """On cache hit (same hash + same model), the API is NOT called."""
        text = "hello world"
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        fake_emb = np.random.randn(1536).astype(np.float32)

        # Pre-populate the cache
        idx.db.execute(
            "INSERT INTO embedding_cache (content_hash, embedding, model) VALUES (?, ?, ?)",
            (content_hash, MemoryIndex.serialize_embedding(fake_emb), idx.config.memory.embedding_model),
        )
        idx.db.commit()

        with patch.object(idx, "_models", OpenAIClient("k")) as mock_openai:
            mock_openai.embed = AsyncMock()

            result = await idx.get_embeddings([text])
            assert len(result) == 1
            np.testing.assert_array_almost_equal(result[0], fake_emb, decimal=5)
            # API should NOT have been called
            mock_openai.embed.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_miss_on_different_model(self, idx: MemoryIndex):
        """Cache entries with a different model are NOT used."""
        text = "hello world"
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        fake_emb = np.random.randn(1536).astype(np.float32)

        # Insert with a DIFFERENT model
        idx.db.execute(
            "INSERT INTO embedding_cache (content_hash, embedding, model) VALUES (?, ?, ?)",
            (content_hash, MemoryIndex.serialize_embedding(fake_emb), "text-embedding-OLD"),
        )
        idx.db.commit()

        new_emb = np.random.randn(1536).astype(np.float32)
        vectors = [new_emb.tolist()]

        with patch.object(idx, "_models", OpenAIClient("k")) as mock_openai:
            mock_openai.embed = AsyncMock(return_value=vectors)

            await idx.get_embeddings([text])
            # API should have been called because model doesn't match
            mock_openai.embed.assert_called_once()

    @pytest.mark.asyncio
    async def test_mixed_cache_hits_and_misses(self, idx: MemoryIndex):
        """When some texts are cached and some aren't, only uncached hit the API."""
        cached_text = "cached"
        uncached_text = "uncached"

        cached_hash = hashlib.sha256(cached_text.encode()).hexdigest()
        cached_emb = np.random.randn(1536).astype(np.float32)
        idx.db.execute(
            "INSERT INTO embedding_cache (content_hash, embedding, model) VALUES (?, ?, ?)",
            (cached_hash, MemoryIndex.serialize_embedding(cached_emb), idx.config.memory.embedding_model),
        )
        idx.db.commit()

        uncached_emb = np.random.randn(1536).astype(np.float32)
        vectors = [uncached_emb.tolist()]

        with patch.object(idx, "_models", OpenAIClient("k")) as mock_openai:
            mock_openai.embed = AsyncMock(return_value=vectors)

            result = await idx.get_embeddings([cached_text, uncached_text])
            assert len(result) == 2
            # First result should be the cached one
            np.testing.assert_array_almost_equal(result[0], cached_emb, decimal=5)
            # API called with only the uncached text
            call_args = mock_openai.embed.call_args
            assert call_args.args[0] == [uncached_text]

    @pytest.mark.asyncio
    async def test_empty_input(self, idx: MemoryIndex):
        """get_embeddings with empty list returns empty list without API calls."""
        result = await idx.get_embeddings([])
        assert result == []


class TestIndexScope:
    @pytest.mark.asyncio
    async def test_agents_md_and_hidden_dirs_are_not_indexed(self, cfg: MemclawConfig, idx: MemoryIndex):
        (cfg.memory_dir / ".cursor").mkdir()
        (cfg.memory_dir / ".cursor" / "notes.md").write_text("hidden")
        (cfg.memory_dir / "todos.md").write_text("- buy milk")
        await idx.sync()
        files = {Path(r[0]).name for r in idx.db.execute("SELECT file_path FROM file_meta")}
        assert files == {"MEMORY.md", "todos.md"}

    @pytest.mark.asyncio
    async def test_previously_indexed_agents_md_is_removed(self, cfg: MemclawConfig, idx: MemoryIndex):
        await idx.index_file(cfg.agent_file)  # what older versions did
        await idx.sync()
        rows = idx.db.execute(
            "SELECT COUNT(*) FROM chunks WHERE file_path = ?", (str(cfg.agent_file),),
        ).fetchone()[0]
        assert rows == 0

    @pytest.mark.asyncio
    async def test_emptied_file_drops_its_chunks(self, cfg: MemclawConfig, idx: MemoryIndex):
        path = cfg.memory_dir / "todos.md"
        path.write_text("- buy milk")
        await idx.index_file(path)
        path.write_text("")
        await idx.index_file(path)
        assert idx.get_stats()["chunks"] == 0

    @pytest.mark.asyncio
    async def test_failed_embedding_keeps_previous_chunks(self, cfg: MemclawConfig, idx: MemoryIndex):
        path = cfg.memory_dir / "todos.md"
        path.write_text("- buy milk")
        await idx.index_file(path)
        path.write_text("- buy bread")
        idx.get_embeddings = AsyncMock(side_effect=RuntimeError("OpenAI down"))
        with pytest.raises(RuntimeError):
            await idx.index_file(path)
        contents = [r[0] for r in idx.db.execute("SELECT content FROM chunks")]
        assert contents == ["- buy milk"]

    @pytest.mark.asyncio
    async def test_sync_reindexes_a_file_with_an_older_mtime(self, cfg: MemclawConfig, idx: MemoryIndex):
        import os

        path = cfg.memory_dir / "todos.md"
        path.write_text("- buy milk")
        await idx.sync()
        path.write_text("- restored from backup")
        os.utime(path, (1_000_000, 1_000_000))
        assert await idx.sync()
        contents = [r[0] for r in idx.db.execute(
            "SELECT content FROM chunks WHERE file_path = ?", (str(path),))]
        assert contents == ["- restored from backup"]

    @pytest.mark.asyncio
    async def test_stats_count_images_from_every_platform(self, idx: MemoryIndex):
        await idx.media.store("whatsapp", "wa-1", "a cat")
        await idx.media.store("telegram", "tg-1", "a dog")
        assert idx.get_stats()["images"] == 2

    @pytest.mark.asyncio
    async def test_photos_and_pdfs_share_one_store(self, idx: MemoryIndex):
        image_id = await idx.media.store("telegram", "tg-1", "a cat")
        pdf_id = await idx.media.store(
            "telegram", "tg-pdf", "PDF: the lease", None, PdfMeta("lease.pdf", "abc"),
        )
        assert idx.media.find("telegram", "pdf", "abc") == (pdf_id, "", "lease.pdf", "tg-pdf")
        assert idx.media.find("slack", "pdf", "abc") is None
        assert (idx.get_stats()["images"], idx.get_stats()["pdfs"]) == (1, 1)
        found = idx.media.search(await idx.get_embedding("lease"))
        assert {(item["id"], item["kind"]) for item in found} == {(image_id, "image"), (pdf_id, "pdf")}
        [pdf] = idx.media.get([pdf_id], platform="telegram")
        assert (pdf["media_ref"], pdf["filename"], pdf["kind"]) == ("tg-pdf", "lease.pdf", "pdf")
        idx.media.relink(pdf_id, "tg-pdf-2")
        assert idx.media.get([pdf_id])[0]["media_ref"] == "tg-pdf-2"


    @pytest.mark.asyncio
    async def test_recaption_updates_caption_text_and_search(self, idx: MemoryIndex):
        pdf_id = await idx.media.store(
            "slack", "/m/a.pdf", "PDF: a.pdf\nCaption: tax", "tax", PdfMeta("a.pdf", "h"),
        )
        await idx.media.store("slack", "/m/cat.jpg", "a cat on a sofa")
        query = await idx.get_embedding("insurance")
        assert all(hit["score"] < 0.01 for hit in idx.media.search(query))  # nothing matches yet
        await idx.media.recaption(pdf_id, "tax\ninsurance", "PDF: a.pdf\nCaption: tax\ninsurance")
        [row] = idx.media.get([pdf_id])
        assert (row["caption"], row["description"]) == ("tax\ninsurance", "PDF: a.pdf\nCaption: tax\ninsurance")
        top = idx.media.search(query)[0]
        assert top["id"] == pdf_id and top["score"] > 0.1


class TestMediaMigration:
    def test_platform_images_is_renamed_with_its_rows(self, cfg: MemclawConfig):
        """A database from before PDFs keeps every image, id and caption."""
        cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
        old = sqlite3.connect(cfg.db_path)
        old.execute(
            "CREATE TABLE platform_images (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "platform TEXT NOT NULL, media_ref TEXT NOT NULL, description TEXT NOT NULL, "
            "caption TEXT, embedding BLOB, created_at TEXT DEFAULT (datetime('now')))"
        )
        old.execute(
            "INSERT INTO platform_images (id, platform, media_ref, description, caption) "
            "VALUES (7, 'whatsapp', '/m/a.jpg', 'Image: a cat', 'Tom')"
        )
        old.commit()
        old.close()
        index = MemoryIndex(cfg)
        tables = {row[0] for row in index.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert "platform_images" not in tables
        [row] = index.media.get([7])
        assert (row["platform"], row["media_ref"], row["caption"], row["kind"]) == (
            "whatsapp", "/m/a.jpg", "Tom", "image",
        )
        index.close()
        MemoryIndex(cfg).close()  # opening again is a no-op


class TestSearchQueries:
    """The queries HybridSearch runs through the index (it has no SQL of its own)."""

    @pytest.mark.asyncio
    async def test_chunks_and_their_embeddings(self, cfg: MemclawConfig, idx: MemoryIndex):
        assert idx.embeddings_version() == (0, 0)
        assert idx.chunk_embeddings(1536) == []
        path = cfg.memory_subdir / "2026-01-01.md"
        path.write_text("## 10:00 - Note\n\nmy dog is called Max\n\n---\n")
        await idx.index_file(path)

        [(chunk_id, emb)] = idx.chunk_embeddings(1536)
        assert idx.embeddings_version() == (1, chunk_id)
        assert emb.dtype == np.float32
        chunk = idx.get_chunk(chunk_id)
        assert (chunk.file_path, chunk.line_start, chunk.line_end) == (str(path), 0, 4)
        assert "my dog is called Max" in chunk.content
        assert idx.get_chunk(chunk_id + 1) is None

    @pytest.mark.asyncio
    async def test_keyword_matches(self, cfg: MemclawConfig, idx: MemoryIndex):
        path = cfg.memory_subdir / "2026-01-01.md"
        path.write_text("## 10:00 - Note\n\nmy dog is called Max\n\n---\n")
        await idx.index_file(path)
        [(chunk_id, rank)] = idx.keyword_matches('"max"', limit=None)
        assert idx.get_chunk(chunk_id) is not None and rank < 0
        assert idx.keyword_matches('"nothing"', limit=5) == []

    def test_a_malformed_keyword_query_finds_nothing(self, idx: MemoryIndex):
        assert idx.keyword_matches('"unterminated', limit=5) == []


class _LocalStandIn:
    """A local model's stand-in: other vector size, call log."""

    embedding_model = "local-model"

    def __init__(self):
        self.texts: list[str] = []
        self.down = False

    async def embed(self, texts):
        if self.down:
            raise RuntimeError("not downloaded")
        self.texts += texts
        return [[float(len(t)), 1.0, 0.5] for t in texts]


class TestModelSwitch:
    """Going from OpenAI to local models (or back) re-embeds everything."""

    async def _switched(self, cfg: MemclawConfig) -> tuple[MemoryIndex, _LocalStandIn]:
        cfg.daily_file().write_text("the spare key is under the flowerpot")
        old = MemoryIndex(cfg)
        await old.sync()
        await old.media.store("slack", "/f.pdf", "the lease")
        assert not old.needs_embedding()
        old.close()
        index, local = MemoryIndex(cfg), _LocalStandIn()
        index._models = local
        return index, local

    @pytest.mark.asyncio
    async def test_sync_re_embeds_unchanged_notes_and_media(self, cfg: MemclawConfig):
        index, local = await self._switched(cfg)
        assert index.needs_embedding()
        assert await index.sync() is True
        assert "the spare key is under the flowerpot" in local.texts
        assert "the lease" in local.texts
        assert len(index.chunk_embeddings(3)) == index.get_stats()["chunks"]
        assert index.media.search(await index.get_embedding("lease"))[0]["media_ref"] == "/f.pdf"
        assert local.texts[-1] == "lease"
        assert not index.needs_embedding()
        assert await index.sync() is False
        index.close()

    @pytest.mark.asyncio
    async def test_switching_back_uses_the_cache(self, cfg: MemclawConfig):
        index, local = await self._switched(cfg)
        await index.sync()
        embedded = len(local.texts)
        other = _LocalStandIn()
        other.embedding_model = "another-model"
        index._models = other
        await index.sync()
        assert other.texts
        index._models = local
        await index.sync()
        assert len(local.texts) == embedded
        assert not index.needs_embedding()
        index.close()

    def test_a_cache_of_one_model_is_kept(self, cfg: MemclawConfig):
        """Up to 3.1 the cache's key was the text alone."""
        db = sqlite3.connect(cfg.db_path)
        db.execute("""CREATE TABLE embedding_cache (content_hash TEXT PRIMARY KEY,
            embedding BLOB NOT NULL, model TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')))""")
        db.execute("INSERT INTO embedding_cache (content_hash, embedding, model) VALUES ('h', x'00', 'a')")
        db.commit()
        db.close()
        for _ in range(2):  # the second time there is nothing to migrate
            index = MemoryIndex(cfg)
            index.db.execute(
                "INSERT OR REPLACE INTO embedding_cache (content_hash, embedding, model) VALUES ('h', x'01', 'b')")
            index.db.commit()
            rows = index.db.execute("SELECT content_hash, model FROM embedding_cache ORDER BY model").fetchall()
            assert rows == [("h", "a"), ("h", "b")]
            index.close()

    def test_a_failed_cache_migration_changes_nothing(self, cfg: MemclawConfig):
        db = sqlite3.connect(cfg.db_path)
        db.execute("CREATE TABLE embedding_cache (content_hash TEXT PRIMARY KEY, embedding BLOB, model TEXT, created_at TEXT)")
        db.execute("INSERT INTO embedding_cache VALUES ('h', NULL, 'a', 'now')")  # the new table takes no NULL
        db.commit()
        with pytest.raises(sqlite3.IntegrityError):
            MemoryIndex(cfg)
        assert db.execute("SELECT content_hash FROM embedding_cache").fetchall() == [("h",)]
        assert db.execute("SELECT name FROM sqlite_master WHERE name LIKE '%_old'").fetchall() == []
        db.close()

    @pytest.mark.asyncio
    async def test_keyword_search_works_before_the_sync(self, cfg: MemclawConfig):
        index, _ = await self._switched(cfg)
        [hit, *_] = await HybridSearch(cfg, index).search("flowerpot")
        assert (hit.match_type, "flowerpot" in hit.content) == ("keyword", True)
        assert await HybridSearch(cfg, index).search_media("lease") == []
        index.close()

    @pytest.mark.asyncio
    async def test_a_sync_that_failed_halfway_is_finished_by_the_next(self, cfg: MemclawConfig):
        index, local = await self._switched(cfg)
        local.down = True
        with pytest.raises(RuntimeError):
            await index.sync()
        assert index.keyword_matches("flowerpot", None)
        local.down = False
        await index.sync()
        assert not index.needs_embedding()
        index.close()

    @pytest.mark.asyncio
    async def test_vectors_added_later_by_the_old_model_are_repaired(self, cfg: MemclawConfig):
        """A bot still running on the old settings saves a note and a photo."""
        index, _ = await self._switched(cfg)
        await index.sync()
        old = MemoryIndex.serialize_embedding(np.ones(1536))
        index.db.execute("UPDATE chunks SET embedding = ? WHERE content LIKE '%flowerpot%'", (old,))
        index.db.execute("UPDATE media SET embedding = ?", (old,))
        assert await HybridSearch(cfg, index).search("flowerpot")  # doesn't raise
        assert await HybridSearch(cfg, index).search_media("lease") == []
        await index.sync()
        assert len(index.chunk_embeddings(3)) == index.get_stats()["chunks"]
        assert len(await HybridSearch(cfg, index).search_media("lease")) == 1
        index.close()

    @pytest.mark.asyncio
    async def test_one_bad_note_does_not_stop_the_others(self, cfg: MemclawConfig):
        index, local = await self._switched(cfg)
        (cfg.memory_dir / "a.md").write_text("too long")
        embed = local.embed

        async def _reject_long(texts):
            if any("too long" in t for t in texts):
                raise ValueError("maximum context length")
            return await embed(texts)

        local.embed = _reject_long
        with pytest.raises(ValueError, match="maximum context length"):
            await index.sync()
        assert "the spare key is under the flowerpot" in local.texts
        assert "the lease" in local.texts
        index.close()

    @pytest.mark.asyncio
    async def test_an_outage_is_not_tried_for_every_note(self, cfg: MemclawConfig, idx: MemoryIndex):
        for n in range(9):
            (cfg.memory_dir / f"{n}.md").write_text(f"note {n}")
        idx.get_embeddings = AsyncMock(side_effect=RuntimeError("OpenAI down"))
        with pytest.raises(RuntimeError, match="OpenAI down"):
            await idx.sync()
        assert idx.get_embeddings.await_count == 3

    @pytest.mark.asyncio
    async def test_the_search_command_re_embeds_first(self, cfg: MemclawConfig):
        index, local = await self._switched(cfg)
        index.close()
        with MemoryVault(cfg) as vault:
            vault.index._models = local
            hits = await vault.search("flowerpot", limit=5)
            assert not vault.index.needs_embedding()
        assert "hybrid" in {hit.match_type for hit in hits}

    @pytest.mark.asyncio
    async def test_a_database_from_before_the_switch_existed_is_kept(self, cfg: MemclawConfig, idx: MemoryIndex):
        """No recorded model means OpenAI's: upgrading re-embeds nothing."""
        cfg.daily_file().write_text("a note")
        await idx.sync()
        assert idx.db.execute("SELECT COUNT(*) FROM index_meta").fetchone() == (0,)
        assert not idx.needs_embedding()
