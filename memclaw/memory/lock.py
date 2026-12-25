"""Locks between Memclaw's processes: the bot, the commands, `memclaw mcp` and
what the coding-tool plugin starts may work on the same vault at once."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def file_lock(path: Path, *, wait: bool) -> Iterator[bool]:
    """Hold the lock file *path* for the `with` block. If someone else holds
    it, wait for them or, without *wait*, yield False. The system releases it
    when the holder exits, however it does."""
    if sys.platform == "win32":  # no flock there: go on without the lock
        yield True
        return
    import fcntl

    # Read-only, so that a file another user made (root, in Docker) works too.
    file = os.open(path, os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(file, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        yield False
    else:
        yield True
    finally:
        os.close(file)
