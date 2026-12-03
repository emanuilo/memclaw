from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger

from .chunking import Chunk, chunk_text
from ..config import MemclawConfig
from ..openai_client import OpenAIClient


def _create_schema(db: sqlite3.Connection) -> None:
    """Create the tables, the FTS5 index and its triggers if missing.

    SQLite stores each statement's text, indentation included, in
    sqlite_master: keep the text unchanged so every database has the same
    schema.
    """
    db.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                line_start INTEGER NOT NULL,
                line_end INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB,
                file_mtime REAL NOT NULL,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

    db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                content,
                content='chunks',
                content_rowid='id',
                tokenize='porter unicode61'
            )
        """)

    # Triggers keep FTS5 in sync with the chunks table.
    db.execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
            END
        """)
    db.execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, content)
                VALUES ('delete', old.id, old.content);
            END
        """)
    db.execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, content)
                VALUES ('delete', old.id, old.content);
                INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
            END
        """)

    db.execute("""
            CREATE TABLE IF NOT EXISTS file_meta (
                file_path TEXT PRIMARY KEY,
                mtime REAL NOT NULL
            )
        """)

    # Embedding cache — avoids redundant OpenAI API calls for unchanged content.
    db.execute("""
            CREATE TABLE IF NOT EXISTS embedding_cache (
                content_hash TEXT PRIMARY KEY,
                embedding    BLOB NOT NULL,
                model        TEXT NOT NULL,
                created_at   TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)

    # Telegram image registry — maps file_ids to descriptions for retrieval.
    db.execute("""
            CREATE TABLE IF NOT EXISTS telegram_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id TEXT NOT NULL,
                description TEXT NOT NULL,
                caption TEXT,
                embedding BLOB,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

    # Platform-agnostic image registry (Telegram, WhatsApp, Slack, etc.)
    db.execute("""
            CREATE TABLE IF NOT EXISTS platform_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                platform TEXT NOT NULL,
                media_ref TEXT NOT NULL,
                description TEXT NOT NULL,
                caption TEXT,
                embedding BLOB,
                created_at TEXT DEFAULT (datetime('now')),
                kind TEXT NOT NULL DEFAULT 'image',
                filename TEXT,
                content_hash TEXT
            )
        """)

    _migrate_telegram_images(db)
    _ensure_media_columns(db)


def _migrate_telegram_images(db: sqlite3.Connection) -> None:
    """One-time migration: copy telegram_images rows into platform_images."""
    existing = db.execute(
        "SELECT COUNT(*) FROM platform_images WHERE platform = 'telegram'"
    ).fetchone()[0]
    if existing > 0:
        return
    telegram_count = db.execute("SELECT COUNT(*) FROM telegram_images").fetchone()[0]
    if telegram_count == 0:
        return
    db.execute("""
            INSERT INTO platform_images (platform, media_ref, description, caption, embedding, created_at)
            SELECT 'telegram', file_id, description, caption, embedding, created_at
            FROM telegram_images
        """)


def _ensure_media_columns(db: sqlite3.Connection) -> None:
    """Add kind/filename/content_hash on databases created before PDFs were stored here."""
    cols = {row[1] for row in db.execute("PRAGMA table_info(platform_images)")}
    if "kind" not in cols:
        db.execute(
            "ALTER TABLE platform_images ADD COLUMN kind TEXT NOT NULL DEFAULT 'image'"
        )
    if "filename" not in cols:
        db.execute("ALTER TABLE platform_images ADD COLUMN filename TEXT")
    if "content_hash" not in cols:
        db.execute("ALTER TABLE platform_images ADD COLUMN content_hash TEXT")


@dataclass(frozen=True)
class PdfMeta:
    """A PDF's name, and its bytes' hash so a re-sent file is stored once."""

    filename: str
    content_hash: str


def _image_dict(row: tuple, score: float | None = None) -> dict:
    """(id, platform, media_ref, description, caption, created_at, kind, filename, ...)
    as the dict the bots send images and PDFs from."""
    return {
        "id": row[0],
        "platform": row[1],
        "media_ref": row[2],
        "file_id": row[2],  # backward compat alias
        "description": row[3],
        "caption": row[4],
        "created_at": row[5],
        "kind": row[6],
        "filename": row[7],
        "score": score,
    }


class MemoryIndex:
    """SQLite-based index with FTS5 keyword search and numpy vector search.

    Embeddings are stored as BLOBs in SQLite and cosine similarity is computed
    in-memory with numpy — lightweight and dependency-free beyond numpy.
    """

    def __init__(self, config: MemclawConfig):
        self.config = config
        self._openai: OpenAIClient | None = None
        self._init_db()

    def _init_db(self):
        self.db = sqlite3.connect(str(self.config.db_path))
        self.db.execute("PRAGMA journal_mode=WAL")
        _create_schema(self.db)
        self.db.commit()

    @property
    def openai(self) -> OpenAIClient:
        if self._openai is None:
            self._openai = OpenAIClient(self.config.openai.api_key)
        return self._openai

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def get_embeddings(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []

        model = self.config.memory.embedding_model

        # Compute content hashes and check cache
        hashes = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        found: dict[int, np.ndarray] = {}
        uncached_indices: list[int] = []

        for i, h in enumerate(hashes):
            row = self.db.execute(
                "SELECT embedding FROM embedding_cache WHERE content_hash = ? AND model = ?",
                (h, model),
            ).fetchone()
            if row is not None:
                found[i] = self.deserialize_embedding(row[0])
            else:
                uncached_indices.append(i)

        # Fetch embeddings for uncached texts only
        if uncached_indices:
            uncached_texts = [texts[i] for i in uncached_indices]
            vectors = await self.openai.embed(uncached_texts, model=model)
            new_embeddings = [np.array(v, dtype=np.float32) for v in vectors]

            for idx, emb in zip(uncached_indices, new_embeddings):
                found[idx] = emb
                self.db.execute(
                    "INSERT OR REPLACE INTO embedding_cache (content_hash, embedding, model) VALUES (?, ?, ?)",
                    (hashes[idx], self.serialize_embedding(emb), model),
                )
            self.db.commit()

        return [found[i] for i in range(len(texts))]

    async def get_embedding(self, text: str) -> np.ndarray:
        results = await self.get_embeddings([text])
        return results[0]

    @staticmethod
    def serialize_embedding(embedding: np.ndarray) -> bytes:
        return embedding.astype(np.float32).tobytes()

    @staticmethod
    def deserialize_embedding(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def is_indexable(self, path: Path) -> bool:
        """Whether *path* holds memories: any ``.md`` under the memory dir
        except AGENTS.md (instructions, already in the system prompt) and
        files in hidden directories."""
        try:
            rel = Path(path).resolve().relative_to(self.config.memory_dir.resolve())
        except ValueError:
            return False
        if rel.suffix != ".md" or rel == Path(self.config.agent_file.name):
            return False
        return not any(part.startswith(".") for part in rel.parts)

    def indexable_files(self) -> list[Path]:
        return sorted(
            p for p in self.config.memory_dir.glob("**/*.md")
            if p.is_file() and self.is_indexable(p)
        )

    async def index_file(self, file_path: Path):
        """Re-index a single file: chunk, embed, store.

        Embeddings are fetched before anything is replaced, so a failed
        embedding call leaves the file's previous chunks in place.
        """
        content = file_path.read_text()
        mtime = file_path.stat().st_mtime
        path_str = str(file_path)

        memory = self.config.memory
        chunks = chunk_text(
            content, path_str,
            target_words=memory.chunk_target_words, overlap_words=memory.chunk_overlap_words,
        ) if content.strip() else []
        embeddings = await self.get_embeddings([c.content for c in chunks])

        with self.db:
            self.db.execute("DELETE FROM chunks WHERE file_path = ?", (path_str,))
            for chunk, emb in zip(chunks, embeddings):
                self.db.execute(
                    """INSERT INTO chunks
                       (file_path, line_start, line_end, content, embedding, file_mtime)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        chunk.file_path,
                        chunk.line_start,
                        chunk.line_end,
                        chunk.content,
                        self.serialize_embedding(emb),
                        mtime,
                    ),
                )
            self.db.execute(
                "INSERT OR REPLACE INTO file_meta (file_path, mtime) VALUES (?, ?)",
                (path_str, mtime),
            )

    async def sync(self) -> bool:
        """Re-index any memory files that have changed since last indexed.

        Returns True if anything was updated.
        """
        changed = False
        files = self.indexable_files()
        for md_file in files:
            mtime = md_file.stat().st_mtime
            row = self.db.execute(
                "SELECT mtime FROM file_meta WHERE file_path = ?",
                (str(md_file),),
            ).fetchone()
            if row is None or mtime != row[0]:
                await self.index_file(md_file)
                changed = True

        # Remove entries for deleted (or no longer indexable) files
        stored = {r[0] for r in self.db.execute("SELECT file_path FROM file_meta").fetchall()}
        stored |= {r[0] for r in self.db.execute("SELECT DISTINCT file_path FROM chunks").fetchall()}
        existing = {str(f) for f in files}
        for gone in stored - existing:
            self.db.execute("DELETE FROM chunks WHERE file_path = ?", (gone,))
            self.db.execute("DELETE FROM file_meta WHERE file_path = ?", (gone,))
            changed = True

        if changed:
            self.db.commit()
        return changed

    # ------------------------------------------------------------------
    # Queries for HybridSearch
    # ------------------------------------------------------------------

    def embeddings_version(self) -> tuple[int, int]:
        """(count, highest id) of the chunks that have an embedding. It
        changes whenever chunks change (re-indexing a file gives its rows
        new, higher ids), so a search can cache the embeddings until then."""
        count, max_id = self.db.execute(
            "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks WHERE embedding IS NOT NULL"
        ).fetchone()
        return count, max_id

    def chunk_embeddings(self) -> list[tuple[int, np.ndarray]]:
        """(chunk id, embedding) of every chunk that has one."""
        rows = self.db.execute(
            "SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL"
        ).fetchall()
        return [(chunk_id, self.deserialize_embedding(blob)) for chunk_id, blob in rows]

    def keyword_matches(self, fts_query: str, limit: int | None) -> list[tuple[int, float]]:
        """(chunk id, FTS5 rank) of the best *limit* matches (all with None)
        for an FTS5 query, best first. FTS5's rank is BM25 negated: more
        negative is a better match. Empty if the query fails."""
        try:
            return self.db.execute(
                """SELECT rowid, rank FROM chunks_fts
                   WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?""",
                (fts_query, -1 if limit is None else limit),
            ).fetchall()
        except sqlite3.Error as exc:
            logger.warning("Keyword search failed for {q!r}: {exc}", q=fts_query, exc=exc)
            return []

    def get_chunk(self, chunk_id: int) -> Chunk | None:
        """The stored chunk with this id (without its embedding)."""
        row = self.db.execute(
            "SELECT file_path, line_start, line_end, content FROM chunks WHERE id = ?",
            (chunk_id,),
        ).fetchone()
        return Chunk(*row) if row else None

    # ------------------------------------------------------------------
    # Platform-agnostic image registry
    # ------------------------------------------------------------------

    async def store_platform_image(
        self, platform: str, media_ref: str, description: str, caption: str | None = None,
        pdf: PdfMeta | None = None,
    ) -> int:
        """Store an image (or, with *pdf*, a PDF) reference and return its id.
        A PDF whose bytes are already stored on *platform* keeps its id."""
        if pdf is not None:
            existing = self.find_platform_media(platform, "pdf", pdf.content_hash)
            if existing is not None:
                return existing
        embedding = await self.get_embedding(description)
        cursor = self.db.execute(
            "INSERT INTO platform_images "
            "(platform, media_ref, description, caption, embedding, kind, filename, content_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (platform, media_ref, description, caption, self.serialize_embedding(embedding),
             "pdf" if pdf else "image", pdf and pdf.filename, pdf and pdf.content_hash),
        )
        self.db.commit()
        if cursor.lastrowid is None:
            raise RuntimeError("platform_images insert did not return an id")
        return cursor.lastrowid

    def find_platform_media(self, platform: str, kind: str, content_hash: str) -> int | None:
        """The id of a stored file with these bytes (by hash), if any."""
        row = self.db.execute(
            "SELECT id FROM platform_images WHERE platform = ? AND kind = ? AND content_hash = ? "
            "ORDER BY id LIMIT 1",
            (platform, kind, content_hash),
        ).fetchone()
        return None if row is None else int(row[0])

    def search_platform_images(
        self, query_embedding: np.ndarray, limit: int = 5, platform: str | None = None,
        *, kind: str = "image",
    ) -> list[dict]:
        """Vector search over stored images or PDFs, optionally one platform."""
        return _search_media(self, query_embedding, limit, platform, kind)

    def get_platform_images(
        self, ids: list[int], platform: str | None = None, *, kind: str = "image",
    ) -> list[dict]:
        """Stored images or PDFs by id, in order. Other kinds and platforms are left out."""
        return _get_media(self, ids, platform, kind)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        files = self.db.execute("SELECT COUNT(*) FROM file_meta").fetchone()[0]
        images = self.db.execute(
            "SELECT COUNT(*) FROM platform_images WHERE kind = 'image'"
        ).fetchone()[0]
        return {"chunks": chunks, "files": files, "images": images}

    def status_rows(self) -> list[tuple[str, object]]:
        """``(label, value)`` pairs `memclaw status` shows for the index."""
        stats = self.get_stats()
        return [
            ("Indexed chunks", stats["chunks"]),
            ("Stored images", stats["images"]),
            ("Database", self.config.db_path),
        ]

    def close(self):
        self.db.close()


def _search_media(
    index: MemoryIndex,
    query_embedding: np.ndarray,
    limit: int,
    platform: str | None,
    kind: str,
) -> list[dict]:
    if platform:
        rows = index.db.execute(
            "SELECT id, platform, media_ref, description, caption, created_at, "
            "kind, filename, embedding FROM platform_images "
            "WHERE embedding IS NOT NULL AND platform = ? AND kind = ?",
            (platform, kind),
        ).fetchall()
    else:
        rows = index.db.execute(
            "SELECT id, platform, media_ref, description, caption, created_at, "
            "kind, filename, embedding FROM platform_images "
            "WHERE embedding IS NOT NULL AND kind = ?",
            (kind,),
        ).fetchall()
    if not rows:
        return []
    results = []
    for row in rows:
        stored = index.deserialize_embedding(row[8])
        similarity = float(
            np.dot(query_embedding, stored)
            / (np.linalg.norm(query_embedding) * np.linalg.norm(stored) + 1e-8)
        )
        results.append(_image_dict(row, score=similarity))
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:limit]


def _get_media(
    index: MemoryIndex, ids: list[int], platform: str | None, kind: str,
) -> list[dict]:
    found = {}
    for media_id in ids:
        row = index.db.execute(
            "SELECT id, platform, media_ref, description, caption, created_at, "
            "kind, filename FROM platform_images "
            "WHERE id = ? AND (? IS NULL OR platform = ?) AND kind = ?",
            (media_id, platform, platform, kind),
        ).fetchone()
        if row is not None:
            found[row[0]] = _image_dict(row)
    return list(found.values())
