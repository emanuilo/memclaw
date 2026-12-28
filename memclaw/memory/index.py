from __future__ import annotations

import asyncio
import hashlib
import sqlite3
from pathlib import Path

import numpy as np
from loguru import logger

from .chunking import Chunk, chunk_text
from .media import Failures, MediaStore
from ..config import MemclawConfig
from ..openai_client import EMBEDDING_MODEL
from ..search_voice import SearchVoice, build_search_voice


_EMBEDDING_CACHE = """
            CREATE TABLE IF NOT EXISTS embedding_cache (
                content_hash TEXT NOT NULL,
                embedding    BLOB NOT NULL,
                model        TEXT NOT NULL,
                created_at   TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY (content_hash, model)
            )
        """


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

    # Embedding cache — avoids embedding unchanged content again.
    db.execute(_EMBEDDING_CACHE)
    _migrate_embedding_cache(db)

    # What the stored embeddings were made with ("embedding_model"). No row:
    # a database from before local models, made with OpenAI's.
    db.execute("""
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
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

    # Files received in chat (photos, PDFs) on any platform: Telegram,
    # WhatsApp, Slack. Was platform_images before PDFs were kept here.
    _rename_platform_images(db)
    db.execute("""
            CREATE TABLE IF NOT EXISTS media (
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

    _ensure_media_columns(db)
    _migrate_telegram_images(db)


def _migrate_embedding_cache(db: sqlite3.Connection) -> None:
    """One-time migration: the cache kept one embedding per text, so a switch
    of models overwrote the other's. All or nothing, and safe when the bot and
    a command start together."""
    if not _keeps_one_model(db):
        return
    db.execute("BEGIN IMMEDIATE")
    with db:
        if _keeps_one_model(db):  # not migrated by another process meanwhile
            db.execute("ALTER TABLE embedding_cache RENAME TO embedding_cache_old")
            db.execute(_EMBEDDING_CACHE)
            db.execute("INSERT INTO embedding_cache SELECT * FROM embedding_cache_old")
            db.execute("DROP TABLE embedding_cache_old")


def _keeps_one_model(db: sqlite3.Connection) -> bool:
    columns = db.execute("PRAGMA table_info(embedding_cache)").fetchall()
    return [name for _, name, *_, in_key in columns if in_key] == ["content_hash"]


def _rename_platform_images(db: sqlite3.Connection) -> None:
    """One-time migration: the image registry became `media` when PDFs
    joined it. A rename keeps every row and id; no file on disk moves."""
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "platform_images" in tables and "media" not in tables:
        db.execute("ALTER TABLE platform_images RENAME TO media")


def _migrate_telegram_images(db: sqlite3.Connection) -> None:
    """One-time migration: copy telegram_images rows into media."""
    existing = db.execute(
        "SELECT COUNT(*) FROM media WHERE platform = 'telegram'"
    ).fetchone()[0]
    if existing > 0:
        return
    telegram_count = db.execute("SELECT COUNT(*) FROM telegram_images").fetchone()[0]
    if telegram_count == 0:
        return
    db.execute("""
            INSERT INTO media (platform, media_ref, description, caption, embedding, created_at)
            SELECT 'telegram', file_id, description, caption, embedding, created_at
            FROM telegram_images
        """)


def _ensure_media_columns(db: sqlite3.Connection) -> None:
    """Add kind/filename/content_hash on databases from before PDFs were kept."""
    cols = {row[1] for row in db.execute("PRAGMA table_info(media)")}
    if "kind" not in cols:
        db.execute("ALTER TABLE media ADD COLUMN kind TEXT NOT NULL DEFAULT 'image'")
    if "filename" not in cols:
        db.execute("ALTER TABLE media ADD COLUMN filename TEXT")
    if "content_hash" not in cols:
        db.execute("ALTER TABLE media ADD COLUMN content_hash TEXT")


def _drop_embeddings_of_other_sizes(db: sqlite3.Connection, media: MediaStore, model: str) -> None:
    """Forget vectors that can't be *model*'s, the current one: a Memclaw still
    running on the old settings may have added some after the switch."""
    row = db.execute(
        "SELECT length(embedding) FROM embedding_cache WHERE model = ? LIMIT 1", (model,),
    ).fetchone()
    if row is None:
        return
    with db:
        db.execute("UPDATE chunks SET embedding = NULL WHERE length(embedding) != ?", row)
        media.drop_embeddings(keep_size=row[0])


class MemoryIndex:
    """SQLite-based index with FTS5 keyword search and numpy vector search.

    Embeddings are stored as BLOBs in SQLite and cosine similarity is computed
    in-memory with numpy — lightweight and dependency-free beyond numpy.
    """

    def __init__(self, config: MemclawConfig):
        self.config = config
        self._models: SearchVoice | None = None
        self._syncing = asyncio.Lock()
        self._init_db()
        # Photos and PDFs kept from chat, in this database's `media` table.
        # Looked up per call, so they always embed the way the index does.
        self.media = MediaStore(self.db, lambda text: self.get_embedding(text))

    def _init_db(self):
        self.db = sqlite3.connect(str(self.config.db_path))
        self.db.execute("PRAGMA journal_mode=WAL")
        _create_schema(self.db)
        self.db.commit()

    @property
    def models(self) -> SearchVoice:
        """What makes the embeddings: OpenAI or the local model."""
        if self._models is None:
            self._models = build_search_voice(self.config)
        return self._models

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def get_embedding(self, text: str) -> np.ndarray:
        results = await self.get_embeddings([text])
        return results[0]

    async def get_embeddings(self, texts: list[str]) -> list[np.ndarray]:
        """The embeddings of *texts*, in order."""
        if not texts:
            return []

        self._drop_other_models_embeddings()
        model = self.models.embedding_model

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
            vectors = await self.models.embed(uncached_texts)
            new_embeddings = [np.array(v, dtype=np.float32) for v in vectors]

            for idx, emb in zip(uncached_indices, new_embeddings):
                found[idx] = emb
                self.db.execute(
                    "INSERT OR REPLACE INTO embedding_cache (content_hash, embedding, model) VALUES (?, ?, ?)",
                    (hashes[idx], self.serialize_embedding(emb), model),
                )
            self.db.commit()

        return [found[i] for i in range(len(texts))]

    def _made_with_current_model(self) -> bool:
        row = self.db.execute(
            "SELECT value FROM index_meta WHERE key = 'embedding_model'").fetchone()
        return (row[0] if row else EMBEDDING_MODEL) == self.models.embedding_model

    def _drop_other_models_embeddings(self) -> None:
        """After a switch between OpenAI and local models, forget the stored
        embeddings: they can't be compared with the new model's. The texts
        stay, so keyword search works until `sync` has embedded them again."""
        if self._made_with_current_model():
            return
        with self.db:
            self.db.execute("UPDATE chunks SET embedding = NULL WHERE embedding IS NOT NULL")
            self.media.drop_embeddings()
            self.db.execute(
                "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('embedding_model', ?)",
                (self.models.embedding_model,),
            )

    def needs_embedding(self) -> bool:
        """Whether stored texts still wait for the current model's embeddings."""
        return (
            not self._made_with_current_model()
            or bool(self._files_without_embeddings())
            or self.media.lacks_embeddings()
        )

    def _files_without_embeddings(self) -> set[str]:
        return {r[0] for r in self.db.execute(
            "SELECT DISTINCT file_path FROM chunks WHERE embedding IS NULL")}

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
        """Re-index any memory files that have changed since last indexed,
        and everything after a switch to another embedding model.

        Returns True if anything was updated. A file that can't be indexed
        doesn't stop the others; its error is raised at the end.
        """
        async with self._syncing:
            return await self._sync()

    async def _sync(self) -> bool:
        self._drop_other_models_embeddings()
        _drop_embeddings_of_other_sizes(self.db, self.media, self.models.embedding_model)
        changed = False
        failures = Failures()
        files = self.indexable_files()
        without_embeddings = self._files_without_embeddings()
        for md_file in files:
            mtime = md_file.stat().st_mtime
            row = self.db.execute(
                "SELECT mtime FROM file_meta WHERE file_path = ?",
                (str(md_file),),
            ).fetchone()
            if row is None or mtime != row[0] or str(md_file) in without_embeddings:
                await failures.run(self.index_file(md_file))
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
        changed = await self.media.embed_missing(failures) or changed
        failures.raise_first()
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

    def chunk_embeddings(self, size: int) -> list[tuple[int, np.ndarray]]:
        """(chunk id, embedding) of every chunk that has one with *size*
        numbers, the size of the query's."""
        rows = self.db.execute(
            "SELECT id, embedding FROM chunks WHERE length(embedding) = ?",
            (size * np.dtype(np.float32).itemsize,),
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

    def chunk_ids(self, file_name: str) -> frozenset[int]:
        """The ids of the chunks of files named *file_name*. By name, because
        the stored paths depend on how the memory dir was spelled (e.g.
        through a symlink) by whichever process indexed last."""
        rows = self.db.execute(
            "SELECT id FROM chunks WHERE substr('/' || file_path, -length(?1)) = ?1",
            (f"/{file_name}",),
        )
        return frozenset(chunk_id for (chunk_id,) in rows)

    def get_chunk(self, chunk_id: int) -> Chunk | None:
        """The stored chunk with this id (without its embedding)."""
        row = self.db.execute(
            "SELECT file_path, line_start, line_end, content FROM chunks WHERE id = ?",
            (chunk_id,),
        ).fetchone()
        return Chunk(*row) if row else None

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        files = self.db.execute("SELECT COUNT(*) FROM file_meta").fetchone()[0]
        counts = dict(self.db.execute("SELECT kind, COUNT(*) FROM media GROUP BY kind").fetchall())
        return {
            "chunks": chunks, "files": files,
            "images": counts.get("image", 0), "pdfs": counts.get("pdf", 0),
        }

    def status_rows(self) -> list[tuple[str, object]]:
        """``(label, value)`` pairs `memclaw status` shows for the index."""
        stats = self.get_stats()
        return [
            ("Indexed chunks", stats["chunks"]),
            ("Stored images", stats["images"]),
            ("Stored PDFs", stats["pdfs"]),
            ("Database", self.config.db_path),
        ]

    def close(self):
        self.db.close()

