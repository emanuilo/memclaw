"""Dated copies of Memclaw's own files from before it rewrote them.

They go to a hidden `.history/` folder in the memory directory, so they are
not indexed and the file tools can't reach them. Consolidation keeps one of
MEMORY.md per run; the AGENTS.md upgrade keeps the file it changed.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

HISTORY_DIR = ".history"


def save_copy(memory_dir: Path, stem: str, text: str, *, keep: int | None = None) -> Path:
    """Save *text* as `.history/<stem>-<date and time>.md` and return its path.
    With *keep*, only the newest *keep* copies of *stem* stay."""
    history = memory_dir / HISTORY_DIR
    history.mkdir(exist_ok=True)
    path = history / f"{stem}-{datetime.now():%Y-%m-%d-%H%M%S}.md"
    path.write_text(text, encoding="utf-8")
    if keep is not None:
        for old in sorted(history.glob(f"{stem}-*.md"))[:-keep]:
            old.unlink()
    return path
