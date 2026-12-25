"""Photos and PDFs received in chat: the `media` table of the search index.

Each row is a file reference (a Telegram file_id or a local path), a search
description and its embedding. `MemoryIndex` creates and migrates the table
and hands its connection and embedding function to `MediaStore`, reached as
`index.media`.
"""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass
from typing import Awaitable, Callable, Coroutine, NamedTuple

import numpy as np


@dataclass(frozen=True)
class PdfMeta:
    """A PDF's name, and its bytes' hash so a re-sent file is stored once."""

    filename: str
    content_hash: str


class Failures:
    """Runs the steps of a re-index so that one bad file (e.g. too long for
    OpenAI) doesn't stop the rest, but an outage does."""

    _OUTAGE = 3  # failures in a row

    def __init__(self) -> None:
        self._first: BaseException | None = None
        self._in_a_row = 0

    async def run(self, step: Coroutine[object, object, None]) -> None:
        """Await *step*, keeping its error for `raise_first`, unless the last
        ones failed as well."""
        [error] = await asyncio.gather(step, return_exceptions=True)
        if error is None:
            self._in_a_row = 0
            return
        self._first = self._first or error
        self._in_a_row += 1
        if self._in_a_row >= self._OUTAGE:
            self.raise_first()

    def raise_first(self) -> None:
        if self._first is not None:
            raise self._first


class StoredMedia(NamedTuple):
    """A file already in the store, as `MediaStore.find` returns it."""

    id: int
    caption: str
    filename: str
    media_ref: str


class MediaStore:
    """Store, find, re-caption and search the photos and PDFs kept from chat."""

    def __init__(self, db: sqlite3.Connection, embed: Callable[[str], Awaitable[np.ndarray]]):
        self.db = db
        self._embed = embed

    async def store(
        self, platform: str, media_ref: str, description: str, caption: str | None = None,
        pdf: PdfMeta | None = None,
    ) -> int:
        """Store a photo (or, with *pdf*, a PDF) reference and return its id.
        Whether the same bytes are already stored is the caller's check
        (`find`), made before it keeps a copy of the file."""
        embedding = await self._embed(description)
        cursor = self.db.execute(
            "INSERT INTO media "
            "(platform, media_ref, description, caption, embedding, kind, filename, content_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (platform, media_ref, description, caption, _blob(embedding),
             "pdf" if pdf else "image", pdf and pdf.filename, pdf and pdf.content_hash),
        )
        self.db.commit()
        if cursor.lastrowid is None:
            raise RuntimeError("media insert did not return an id")
        return cursor.lastrowid

    def find(self, platform: str, kind: str, content_hash: str) -> StoredMedia | None:
        """The stored file with these bytes (by hash), if any."""
        row = self.db.execute(
            "SELECT id, caption, filename, media_ref FROM media "
            "WHERE platform = ? AND kind = ? AND content_hash = ? ORDER BY id LIMIT 1",
            (platform, kind, content_hash),
        ).fetchone()
        return None if row is None else StoredMedia(int(row[0]), row[1] or "", row[2] or "", row[3])

    def relink(self, media_id: int, media_ref: str) -> None:
        """Point a stored file at a new copy (its old one is gone)."""
        self.db.execute("UPDATE media SET media_ref = ? WHERE id = ?", (media_ref, media_id))
        self.db.commit()

    async def recaption(self, media_id: int, caption: str, description: str) -> None:
        """Give a stored file a new caption and search text, and re-embed it
        so a search finds it by the new words."""
        embedding = await self._embed(description)
        self.db.execute(
            "UPDATE media SET caption = ?, description = ?, embedding = ? WHERE id = ?",
            (caption, description, _blob(embedding), media_id),
        )
        self.db.commit()

    def drop_embeddings(self, keep_size: int = 0) -> None:
        """Forget every embedding (but those of *keep_size* bytes), as part of
        the caller's transaction."""
        self.db.execute("UPDATE media SET embedding = NULL WHERE length(embedding) != ?", (keep_size,))

    def lacks_embeddings(self) -> bool:
        return self.db.execute(
            "SELECT 1 FROM media WHERE embedding IS NULL LIMIT 1").fetchone() is not None

    async def embed_missing(self, failures: Failures) -> bool:
        """Embed the files that have no embedding. Returns whether there were any."""
        rows = self.db.execute(
            "SELECT id, description FROM media WHERE embedding IS NULL").fetchall()
        for media_id, description in rows:
            await failures.run(self._embed_one(media_id, description))
        return bool(rows)

    async def _embed_one(self, media_id: int, description: str) -> None:
        embedding = await self._embed(description)
        # Unless it got a new description, and embedding, meanwhile.
        self.db.execute(
            "UPDATE media SET embedding = ? WHERE id = ? AND embedding IS NULL",
            (_blob(embedding), media_id),
        )
        self.db.commit()

    def search(
        self, query_embedding: np.ndarray, limit: int = 5, platform: str | None = None,
    ) -> list[dict]:
        """Vector search over stored photos and PDFs, optionally one platform."""
        rows = self.db.execute(
            "SELECT id, platform, media_ref, description, caption, created_at, "
            "kind, filename, embedding FROM media "
            "WHERE length(embedding) = ? AND (? IS NULL OR platform = ?)",
            (len(_blob(query_embedding)), platform, platform),
        ).fetchall()
        results = []
        for row in rows:
            stored = np.frombuffer(row[8], dtype=np.float32)
            similarity = float(
                np.dot(query_embedding, stored)
                / (np.linalg.norm(query_embedding) * np.linalg.norm(stored) + 1e-8)
            )
            results.append(_media_dict(row, score=similarity))
        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:limit]

    def get(self, ids: list[int], platform: str | None = None) -> list[dict]:
        """Stored photos and PDFs by id, in order. Other platforms' are left out."""
        found = {}
        for media_id in ids:
            row = self.db.execute(
                "SELECT id, platform, media_ref, description, caption, created_at, "
                "kind, filename FROM media WHERE id = ? AND (? IS NULL OR platform = ?)",
                (media_id, platform, platform),
            ).fetchone()
            if row is not None:
                found[row[0]] = _media_dict(row)
        return list(found.values())


def _blob(embedding: np.ndarray) -> bytes:
    """An embedding as stored in SQLite (float32 bytes, like the chunks')."""
    return embedding.astype(np.float32).tobytes()


def _media_dict(row: tuple, score: float | None = None) -> dict:
    """(id, platform, media_ref, description, caption, created_at, kind, filename, ...)
    as the dict the bots send photos and PDFs from."""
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
