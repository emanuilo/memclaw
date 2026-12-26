"""Locks between Memclaw's processes: the bot, the commands, `memclaw mcp` and
what the coding-tool plugin starts may work on the same vault at once."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from loguru import logger


@contextmanager
def file_lock(path: Path, *, wait: bool) -> Iterator[bool]:
    """Hold the lock file *path* for the `with` block. If someone else holds
    it, wait for them or, without *wait*, yield False. The system releases it
    when the holder exits, however it does."""
    if sys.platform == "win32":  # no flock there: go on without the lock
        yield True
        return
    file = _open(path)
    try:
        yield _lock(file, wait=wait)
    finally:
        os.close(file)


def _open(path: Path) -> int:
    try:
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except PermissionError:  # made by another user, such as root in Docker
        return os.open(path, os.O_RDONLY)


def _lock(file: int, *, wait: bool) -> bool:
    import fcntl

    try:
        fcntl.flock(file, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError as exc:  # e.g. a network drive: work as if alone
        logger.warning("Memclaw can't lock files here: {exc}", exc=exc)
    return True
