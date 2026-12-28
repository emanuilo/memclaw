"""Tests for MemoryStore — particularly list_unconsolidated_files (spec #2)."""
from __future__ import annotations

import multiprocessing
from datetime import date
from pathlib import Path

from memclaw.config import ClaudeSettings, MemclawConfig, OpenAISettings
from memclaw.memory import MemoryStore, entry_project, split_entries


def _make_store(tmp_path: Path) -> tuple[MemoryStore, MemclawConfig]:
    cfg = MemclawConfig(memory_dir=tmp_path / "m", openai=OpenAISettings(api_key="k"), claude=ClaudeSettings(api_key="k"))
    return MemoryStore(cfg), cfg


def test_list_unconsolidated_files_all(tmp_path: Path):
    """With no consolidated_through, all daily files are returned."""
    store, cfg = _make_store(tmp_path)

    # Create some daily files
    for name in ["2025-03-01.md", "2025-03-05.md", "2025-03-10.md"]:
        (cfg.memory_subdir / name).write_text(f"# {name}\ncontent")

    files = store.list_unconsolidated_files(consolidated_through=None)
    stems = [f.stem for f in files]
    assert stems == ["2025-03-01", "2025-03-05", "2025-03-10"]


def test_list_unconsolidated_files_with_cutoff(tmp_path: Path):
    """Files at or before consolidated_through are excluded."""
    store, cfg = _make_store(tmp_path)

    for name in ["2025-03-01.md", "2025-03-05.md", "2025-03-10.md"]:
        (cfg.memory_subdir / name).write_text("content")

    files = store.list_unconsolidated_files(consolidated_through=date(2025, 3, 5))
    stems = [f.stem for f in files]
    assert stems == ["2025-03-10"]


def test_list_unconsolidated_files_sorted(tmp_path: Path):
    """Results are sorted by date ascending."""
    store, cfg = _make_store(tmp_path)

    # Create in reverse order
    for name in ["2025-03-10.md", "2025-03-01.md", "2025-03-05.md"]:
        (cfg.memory_subdir / name).write_text("content")

    files = store.list_unconsolidated_files()
    stems = [f.stem for f in files]
    assert stems == ["2025-03-01", "2025-03-05", "2025-03-10"]


def test_list_unconsolidated_files_ignores_non_daily(tmp_path: Path):
    """Non-date filenames are ignored."""
    store, cfg = _make_store(tmp_path)

    (cfg.memory_subdir / "2025-03-01.md").write_text("content")
    (cfg.memory_subdir / "random-notes.md").write_text("content")
    (cfg.memory_subdir / "not-a-date.md").write_text("content")

    files = store.list_unconsolidated_files()
    assert len(files) == 1
    assert files[0].stem == "2025-03-01"


def test_list_unconsolidated_files_empty(tmp_path: Path):
    """Returns empty list when no daily files exist."""
    store, _ = _make_store(tmp_path)
    assert store.list_unconsolidated_files() == []


def test_list_unconsolidated_files_all_consolidated(tmp_path: Path):
    """Returns empty list when all files are before the cutoff."""
    store, cfg = _make_store(tmp_path)

    (cfg.memory_subdir / "2025-03-01.md").write_text("content")
    (cfg.memory_subdir / "2025-03-05.md").write_text("content")

    files = store.list_unconsolidated_files(consolidated_through=date(2025, 3, 10))
    assert files == []


def test_save_creates_daily_file(tmp_path: Path):
    store, cfg = _make_store(tmp_path)
    path = store.save("Hello world")
    assert path.exists()
    content = path.read_text()
    assert "Hello world" in content


def test_save_never_writes_memory_md(tmp_path: Path):
    store, cfg = _make_store(tmp_path)
    before = cfg.memory_file.read_text()
    path = store.save("Durable fact")
    assert path == cfg.daily_file()
    assert "Durable fact" in path.read_text()
    assert cfg.memory_file.read_text() == before


_SAVERS = 8
_SAVES_EACH = 15


def _save_many(memory_dir: Path, saver: int, start) -> None:
    store = MemoryStore(MemclawConfig(memory_dir=memory_dir))
    start.wait()
    for n in range(_SAVES_EACH):
        # Longer than the default file buffer, which would split the write.
        store.save(f"entry-{saver}-{n}-start " + "x" * 20_000 + f" entry-{saver}-{n}-end")


def test_saves_from_several_processes_at_once_all_survive(tmp_path: Path):
    """The bot and `memclaw mcp` share the day's note, from its first entry on."""
    store, cfg = _make_store(tmp_path)
    context = multiprocessing.get_context("spawn")
    start = context.Barrier(_SAVERS)
    savers = [context.Process(target=_save_many, args=(cfg.memory_dir, i, start)) for i in range(_SAVERS)]
    for saver in savers:
        saver.start()
    for saver in savers:
        saver.join(60)
        assert saver.exitcode == 0

    text = cfg.daily_file().read_text()
    assert text.startswith("# ")
    for saver in range(_SAVERS):
        for n in range(_SAVES_EACH):
            assert f"entry-{saver}-{n}-start " + "x" * 20_000 + f" entry-{saver}-{n}-end\n" in text


def test_the_days_title_never_replaces_an_entry_saved_meanwhile(tmp_path: Path, monkeypatch):
    """Both savers find no note yet; the second one writes after the first."""
    store, cfg = _make_store(tmp_path)
    store.save("From the bot")
    monkeypatch.setattr(Path, "exists", lambda self: False)
    store.save("From another tool")

    text = cfg.daily_file().read_text()
    assert "From the bot" in text and "From another tool" in text


def test_an_entry_keeps_its_project_when_its_text_has_a_rule(tmp_path: Path):
    """Otherwise its first part would count as a note about the user."""
    store, _ = _make_store(tmp_path)
    store.save("Before\n---\nTags: project:fake\n---\nafter", tags=["project:atlas", "via:codex"])
    path = store.save("Prefers tea", tags=["via:codex"])
    with open(path, "a") as f:  # a second process can add the title again
        f.write("# Monday, December 28, 2026\n\n\n## 10:00 - Note\n\nNo tags\n\n---\n")

    entries = split_entries(path.read_text())

    assert [entry_project(entry) for entry in entries] == ["atlas", None, None]
    assert "Before" in entries[0] and "after" in entries[0]


def test_text_typed_between_entries_doesnt_join_them():
    """The first note would get the second one's project."""
    entries = split_entries(
        "# Monday, December 28, 2026\n\n\n## 09:00 - Note\n\nPrefers tea\n\n---\nBought milk\n"
        "\n## 14:00 - Note\n\nA step\n\nTags: project:other\n\n---\n")
    assert [entry_project(entry) for entry in entries] == [None, "other"]
    assert "Prefers tea" in entries[0] and "Bought milk" in entries[0]
