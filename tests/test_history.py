"""Tests for the dated copies in .history/."""
from __future__ import annotations

from pathlib import Path

from memclaw.history import save_copy


def test_copy_is_saved_as_utf8(tmp_path: Path):
    path = save_copy(tmp_path, "AGENTS", "- odgovaraj na srpskom ✓\n")
    assert path.parent == tmp_path / ".history"
    assert path.name.startswith("AGENTS-") and path.suffix == ".md"
    assert path.read_bytes() == "- odgovaraj na srpskom ✓\n".encode()


def test_keep_prunes_only_copies_of_the_same_file(tmp_path: Path):
    history = tmp_path / ".history"
    history.mkdir()
    for day in ("01", "02", "03"):
        (history / f"MEMORY-2026-01-{day}-120000.md").write_text("old")
    (history / "AGENTS-2025-12-01-120000.md").write_text("agents")
    newest = save_copy(tmp_path, "MEMORY", "new", keep=2)
    assert sorted(p.name for p in history.iterdir()) == sorted([
        "AGENTS-2025-12-01-120000.md", "MEMORY-2026-01-03-120000.md", newest.name,
    ])
