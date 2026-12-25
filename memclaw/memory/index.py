from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path

import numpy as np
from loguru import logger

from .chunking import Chunk, chunk_text
from .lock import file_lock
from .media import MediaStore
from ..config import INTERNAL_DIRS, MemclawConfig
from ..openai_client import OpenAIClient, TextRefusedError, embed_in_parts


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


_REFUSAL_PAUSE_S = 3600


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class MemoryIndex:
    """SQLite-based index with FTS5 keyword search and numpy vector search.

    Embeddings are stored as BLOBs in SQLite and cosine similarity is computed
    in-memory with numpy — lightweight and dependency-free beyond numpy.
    """

    def __init__(self, config: MemclawConfig):
        self.config = config
        self._openai: OpenAIClient | None = None
        # What the last sync couldn't index, or only for keyword search: the
        # reason by file.
        self.skipped: dict[str, str] = {}
        # Refused files: their modified time, when it was, and the reason. Not
        # asked again for a while; it may have been a passing problem.
        self._refused: dict[str, tuple[float, float, str]] = {}
        self._init_db()
        # Photos and PDFs kept from chat, in this database's `media` table.
        # Looked up per call, so they always embed the way the index does.
        self.media = MediaStore(self.db, lambda text: self.get_embedding(text))

    def _init_db(self):
        self.db = sqlite3.connect(str(self.config.db_path))
        # A coding tool's session start opens a new vault from several
        # processes at once, and SQLite doesn't queue the switch to WAL.
        with file_lock(self.config.memory_dir / ".database.lock", wait=True):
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

    @property
    def can_embed(self) -> bool:
        """Whether there is a key to make embeddings with. If not, search is
        by keyword only."""
        return bool(self.config.openai.api_key)

    async def get_embeddings(self, texts: list[str]) -> list[np.ndarray]:
        """Raises TextRefusedError if OpenAI refuses any of the *texts*, once
        the others are in the cache."""
        if not texts:
            return []

        model = self.config.memory.embedding_model
        hashes = [_content_hash(t) for t in texts]
        found = self._cached_embeddings(texts)
        uncached_indices = [i for i in range(len(texts)) if i not in found]

        # Fetch embeddings for uncached texts only
        if uncached_indices:
            refusals: list[TextRefusedError] = []
            uncached_texts = [texts[i] for i in uncached_indices]
            async for part in embed_in_parts(self.openai, uncached_texts, refusals, model=model):
                for position, vector in part:
                    idx = uncached_indices[position]
                    found[idx] = np.array(vector, dtype=np.float32)
                    self.db.execute(
                        "INSERT OR REPLACE INTO embedding_cache (content_hash, embedding, model) VALUES (?, ?, ?)",
                        (hashes[idx], self.serialize_embedding(found[idx]), model),
                    )
                self.db.commit()
            if refusals:
                raise refusals[0]

        return [found[i] for i in range(len(texts))]

    def _cached_embeddings(self, texts: list[str]) -> dict[int, np.ndarray]:
        """The embeddings made before, by the text's position in *texts*."""
        found: dict[int, np.ndarray] = {}
        for i, text in enumerate(texts):
            row = self.db.execute(
                "SELECT embedding FROM embedding_cache WHERE content_hash = ? AND model = ?",
                (_content_hash(text), self.config.memory.embedding_model),
            ).fetchone()
            if row is not None:
                found[i] = self.deserialize_embedding(row[0])
        return found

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
        files in hidden directories or the chat apps' own."""
        try:
            rel = Path(path).resolve().relative_to(self.config.memory_dir.resolve())
        except ValueError:
            return False
        if rel.suffix != ".md" or rel == Path(self.config.agent_file.name):
            return False
        return rel.parts[0] not in INTERNAL_DIRS and not any(part.startswith(".") for part in rel.parts)

    def indexable_files(self) -> list[Path]:
        return sorted(
            p for p in self.config.memory_dir.glob("**/*.md")
            if p.is_file() and self.is_indexable(p)
        )

    async def index_file(self, file_path: Path, *, embed: bool = True):
        """Re-index a single file: chunk, embed, store.

        Without a key, with *embed* off, or if embedding fails (which raises),
        the new chunks are stored with only the embeddings made before, so
        keyword search finds them; `sync` adds the missing embeddings later.
        """
        # The time first: if another process appends in between, the recorded
        # time is too old and the next sync indexes the file again.
        mtime = file_path.stat().st_mtime
        content = file_path.read_text()
        path_str = str(file_path)

        memory = self.config.memory
        chunks = chunk_text(
            content, path_str,
            target_words=memory.chunk_target_words, overlap_words=memory.chunk_overlap_words,
        ) if content.strip() else []
        texts = [c.content for c in chunks]
        try:
            if embed and self.can_embed:
                await self.get_embeddings(texts)  # now cached
        finally:
            self._store_chunks(file_path, mtime, chunks)

    def _store_chunks(self, file_path: Path, mtime: float, chunks: list[Chunk]) -> None:
        """Replace the file's chunks, each with its embedding if one is cached."""
        path_str = str(file_path)
        embeddings = self._cached_embeddings([c.content for c in chunks])
        with self.db:
            self.db.execute("DELETE FROM chunks WHERE file_path = ?", (path_str,))
            for i, chunk in enumerate(chunks):
                emb = embeddings.get(i)
                self.db.execute(
                    """INSERT INTO chunks
                       (file_path, line_start, line_end, content, embedding, file_mtime)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        chunk.file_path,
                        chunk.line_start,
                        chunk.line_end,
                        chunk.content,
                        None if emb is None else self.serialize_embedding(emb),
                        mtime,
                    ),
                )
            self.db.execute(
                "INSERT OR REPLACE INTO file_meta (file_path, mtime) VALUES (?, ?)",
                (path_str, mtime),
            )

    async def sync(self) -> bool:
        """Re-index any memory files that have changed since last indexed, or
        were indexed without embeddings when there is a key for them now.

        Returns True if anything was updated.
        """
        files = self.indexable_files()
        changed = self._forget_missing({str(f) for f in files})
        self.skipped = {}
        # Keyword search first: it takes no network, so every change can be
        # found even if embedding fails or is stopped halfway.
        for md_file in [f for f in files if self._is_modified(f)]:
            changed |= await self._try_index(md_file, embed=False)
        for path_str in sorted(self._files_without_embeddings() if self.can_embed else ()):
            changed |= await self._try_index(Path(path_str), embed=True)
        return changed

    async def _try_index(self, file_path: Path, *, embed: bool) -> bool:
        """`index_file`, unless something is wrong with this one file, which
        must not keep the others out: then it's added to `skipped`. Returns
        whether it worked."""
        path_str = str(file_path)
        try:
            mtime = file_path.stat().st_mtime
            refused_mtime, since, reason = self._refused.get(path_str, (None, 0.0, ""))
            if embed and refused_mtime == mtime and time.monotonic() - since < _REFUSAL_PAUSE_S:
                self.skipped[path_str] = reason
                return False
            await self.index_file(file_path, embed=embed)
            return True
        except TextRefusedError as exc:
            self._refused[path_str] = (mtime, time.monotonic(), str(exc))
            self.skipped[path_str] = str(exc)
            problem = type(exc).__name__
        except (OSError, UnicodeDecodeError) as exc:
            self.skipped[path_str] = problem = type(exc).__name__
        # Not OpenAI's message: it could quote the note.
        logger.warning("Could not index {name}: {problem}", name=file_path.name, problem=problem)
        return False

    def _is_modified(self, file_path: Path) -> bool:
        row = self.db.execute(
            "SELECT mtime FROM file_meta WHERE file_path = ?", (str(file_path),),
        ).fetchone()
        return row is None or file_path.stat().st_mtime != row[0]

    def _forget_missing(self, existing: set[str]) -> bool:
        """Remove deleted (or no longer indexable) files. Returns whether
        there were any."""
        stored = {r[0] for r in self.db.execute("SELECT file_path FROM file_meta").fetchall()}
        stored |= {r[0] for r in self.db.execute("SELECT DISTINCT file_path FROM chunks").fetchall()}
        with self.db:
            for gone in stored - existing:
                self.db.execute("DELETE FROM chunks WHERE file_path = ?", (gone,))
                self.db.execute("DELETE FROM file_meta WHERE file_path = ?", (gone,))
        return bool(stored - existing)

    def _files_without_embeddings(self) -> set[str]:
        return {r[0] for r in self.db.execute(
            "SELECT DISTINCT file_path FROM chunks WHERE embedding IS NULL")}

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
            logger.warning("Keyword search failed: {exc}", exc=exc)
            return []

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

