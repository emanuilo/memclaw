"""Tests for MemoryIndex — particularly the embedding cache (spec #6)."""
from __future__ import annotations

import asyncio
import hashlib
import multiprocessing
import os
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from memclaw.config import ClaudeSettings, MemclawConfig, OpenAISettings
from memclaw.memory import MemoryIndex, PdfMeta
from memclaw.openai_client import EmbeddingUnavailableError, TextRefusedError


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

        with patch.object(idx, "_openai") as mock_openai:
            mock_openai.embed = AsyncMock(return_value=vectors)
            idx._openai = mock_openai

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

        with patch.object(idx, "_openai") as mock_openai:
            mock_openai.embed = AsyncMock()
            idx._openai = mock_openai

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

        with patch.object(idx, "_openai") as mock_openai:
            mock_openai.embed = AsyncMock(return_value=vectors)
            idx._openai = mock_openai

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

        with patch.object(idx, "_openai") as mock_openai:
            mock_openai.embed = AsyncMock(return_value=vectors)
            idx._openai = mock_openai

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
    async def test_failed_embedding_still_stores_the_new_text(self, cfg: MemclawConfig, idx: MemoryIndex):
        path = cfg.memory_dir / "todos.md"
        path.write_text("- buy milk")
        await idx.index_file(path)
        path.write_text("- buy bread")
        idx.get_embeddings = AsyncMock(side_effect=RuntimeError("OpenAI down"))
        with pytest.raises(RuntimeError):
            await idx.index_file(path)
        contents = [r[0] for r in idx.db.execute("SELECT content FROM chunks")]
        assert contents == ["- buy bread"]

    @pytest.mark.asyncio
    async def test_a_failed_sync_makes_every_file_findable_and_the_next_embeds_them(
        self, cfg: MemclawConfig, idx: MemoryIndex,
    ):
        for name in ("a", "b", "c"):
            (cfg.memory_dir / f"{name}.md").write_text(f"- note {name}")
        with patch.object(idx, "get_embeddings", AsyncMock(side_effect=RuntimeError("OpenAI down"))):
            with pytest.raises(RuntimeError):
                await idx.sync()
        contents = {r[0] for r in idx.db.execute("SELECT content FROM chunks")}
        assert {"- note a", "- note b", "- note c"} <= contents

        assert await idx.sync()
        missing = idx.db.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NULL").fetchone()[0]
        assert missing == 0

    @pytest.mark.asyncio
    async def test_a_note_that_cant_be_indexed_doesnt_keep_the_others_out(
        self, cfg: MemclawConfig, idx: MemoryIndex,
    ):
        (cfg.memory_dir / "a.md").write_bytes("caf\u00e9".encode("latin-1"))
        (cfg.memory_dir / "b.md").write_text("- refused")
        (cfg.memory_dir / "c.md").write_text("- a good note")
        embed, asked = idx.openai.embed, []

        async def _embed(texts, *, model):
            asked.extend(texts)
            if "- refused" in texts:
                raise TextRefusedError("too long")
            return await embed(texts, model=model)
        with patch.object(idx.openai, "embed", _embed):
            assert await idx.sync()
            embedded = dict(idx.db.execute("SELECT content, embedding IS NOT NULL FROM chunks"))
            assert embedded["- refused"] == 0 and embedded["- a good note"] == 1

            assert not await idx.sync()
        assert asked.count("- refused") == 1
        assert {Path(p).name for p in idx.skipped} == {"a.md", "b.md"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [{7}, {0, 1}, {31, 32, 49}])
    async def test_a_refused_text_costs_only_itself(self, idx: MemoryIndex, bad: set[int]):
        embed = idx.openai.embed

        async def _embed(texts, *, model):
            if any(f"part {i}" in texts for i in bad):
                raise TextRefusedError("too long")
            return await embed(texts, model=model)
        texts = [f"part {i}" for i in range(50)]
        with patch.object(idx.openai, "embed", _embed), pytest.raises(TextRefusedError):
            await idx.get_embeddings(texts)
        assert set(range(50)) - set(idx._cached_embeddings(texts)) == bad

    @pytest.mark.asyncio
    @pytest.mark.parametrize("accepted", [0, 1])
    async def test_when_openai_refuses_everything_it_stops_at_once(self, idx: MemoryIndex, accepted: int):
        """E.g. a billing limit, reached before or while a long note is embedded."""
        embed, calls = idx.openai.embed, []

        async def _embed(texts, *, model):
            calls.append(texts)
            if len(calls) > accepted:
                raise TextRefusedError("billing limit")
            return await embed(texts, model=model)
        with patch.object(idx.openai, "embed", _embed), pytest.raises(EmbeddingUnavailableError):
            await idx.get_embeddings([f"part {i}" for i in range(320)])
        assert len(calls) == accepted + 2

    @pytest.mark.asyncio
    async def test_a_stopped_search_for_refused_texts_goes_on_from_there(self, idx: MemoryIndex):
        embed, asked = idx.openai.embed, []

        async def _embed(texts, *, model):
            asked.append(texts)
            if len(asked) == 20:
                raise asyncio.CancelledError
            if texts != ["test"]:
                raise TextRefusedError("too long")
            return await embed(texts, model=model)
        texts = [f"part {i}" for i in range(32)]
        with patch.object(idx.openai, "embed", _embed):
            with pytest.raises(asyncio.CancelledError):
                await idx.get_embeddings(texts)
            for _ in range(2):
                with pytest.raises(TextRefusedError):
                    await idx.get_embeddings(texts)
        alone = [t[0] for t in asked if len(t) == 1 and t != ["test"]]
        assert sorted(set(alone)) == sorted(texts)
        assert len(alone) <= len(texts) + 1  # the one that was stopped

    @pytest.mark.asyncio
    async def test_notes_arent_blamed_when_openai_refuses_everything(self, cfg: MemclawConfig, idx: MemoryIndex):
        for name in ("a", "b"):
            (cfg.memory_dir / f"{name}.md").write_text(f"- note {name}")
        refuse = AsyncMock(side_effect=TextRefusedError("billing limit"))
        with patch.object(idx.openai, "embed", refuse), pytest.raises(EmbeddingUnavailableError):
            await idx.sync()
        assert refuse.await_count == 2 and not idx.skipped
        assert await idx.sync()
        assert not idx._files_without_embeddings()

    @pytest.mark.asyncio
    async def test_a_limit_reached_while_splitting_isnt_blamed_on_the_texts(self, idx: MemoryIndex):
        embed, calls = idx.openai.embed, []

        async def _embed(texts, *, model):
            calls.append(texts)
            if "part 0" in texts or len(calls) > 4:
                raise TextRefusedError("no")
            return await embed(texts, model=model)
        texts = [f"part {i}" for i in range(32)]
        with patch.object(idx.openai, "embed", _embed), pytest.raises(EmbeddingUnavailableError):
            await idx.get_embeddings(texts)
        assert len(await idx.get_embeddings(texts)) == 32  # nothing is paused

    @pytest.mark.asyncio
    async def test_a_text_refused_once_and_accepted_later_in_the_note(self, idx: MemoryIndex):
        embed, refused = idx.openai.embed, []

        async def _embed(texts, *, model):
            if "same" in texts and len(refused) < 6:  # the first batch of 32, down to the text
                refused.append(texts)
                raise TextRefusedError("a passing problem")
            return await embed(texts, model=model)
        texts = ["same", *(f"part {i}" for i in range(39)), "same"]
        with patch.object(idx.openai, "embed", _embed):
            with pytest.raises(TextRefusedError):
                await idx.get_embeddings(texts)
            assert len(await idx.get_embeddings(texts)) == 41

    @pytest.mark.asyncio
    async def test_a_long_note_is_embedded_in_parts_that_are_kept(self, idx: MemoryIndex):
        embed, calls = idx.openai.embed, []

        async def _embed(texts, *, model):
            calls.append(len(texts))
            if len(calls) == 2:
                raise RuntimeError("stopped")
            return await embed(texts, model=model)
        texts = [f"part {i}" for i in range(50)]
        with patch.object(idx.openai, "embed", _embed):
            with pytest.raises(RuntimeError):
                await idx.get_embeddings(texts)
            assert len(await idx.get_embeddings(texts)) == 50
        assert calls == [32, 18, 18]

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
        assert idx.chunk_embeddings() == []
        path = cfg.memory_subdir / "2026-01-01.md"
        path.write_text("## 10:00 - Note\n\nmy dog is called Max\n\n---\n")
        await idx.index_file(path)

        [(chunk_id, emb)] = idx.chunk_embeddings()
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


@pytest.mark.asyncio
async def test_an_entry_added_while_a_note_is_read_is_indexed_next(
    idx: MemoryIndex, cfg: MemclawConfig, monkeypatch
):
    """Another process (the bot, `memclaw mcp`) may append at any moment."""
    monkeypatch.setattr(idx, "get_embeddings", AsyncMock(
        side_effect=lambda texts: [np.ones(3, dtype=np.float32) for _ in texts]))
    note = cfg.memory_subdir / "2026-01-01.md"
    note.write_text("First entry\n")
    os.utime(note, (1, 1))
    read_text = Path.read_text

    def read_then_append(self: Path, *args, **kwargs) -> str:
        text = read_text(self, *args, **kwargs)
        if self == note and "Second" not in text:
            with open(note, "a") as f:
                f.write("Second entry\n")
        return text

    monkeypatch.setattr(Path, "read_text", read_then_append)
    await idx.index_file(note)
    assert await idx.sync() is True

    chunks = [row[0] for row in idx.db.execute("SELECT content FROM chunks WHERE file_path = ?", (str(note),))]
    assert any("Second entry" in chunk for chunk in chunks)


def _open_vault(folder: str, together, results) -> None:
    config = MemclawConfig(memory_dir=Path(folder))
    together.wait()
    try:
        MemoryIndex(config).close()
        results.put("opened")
    except Exception as exc:
        results.put(repr(exc))


def test_several_processes_can_open_a_new_vault_at_once(tmp_path: Path):
    """A coding tool starts `memclaw mcp` and a consolidation together."""
    spawn = multiprocessing.get_context("spawn")
    together, results = spawn.Barrier(6), spawn.Queue()
    openers = [spawn.Process(target=_open_vault, args=(str(tmp_path / "new"), together, results)) for _ in range(6)]
    for opener in openers:
        opener.start()
    assert [results.get(timeout=30) for _ in openers] == ["opened"] * 6
    for opener in openers:
        opener.join()
