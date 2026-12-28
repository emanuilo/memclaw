from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path

from ..config import MemclawConfig

_ENTRY_HEADING = re.compile(r"^(?=## \d\d:\d\d - )", re.MULTILINE)
# How `MemoryStore.save` ends an entry.
_ENTRY_END = re.compile(r"\n\n---$", re.MULTILINE)
# An entry saved over MCP, which tags each one, and what the user typed below.
_TAGGED_ENTRY = re.compile(r"(.*^Tags: [^\n]*\bvia:.*?)\n\n---$(.*)", re.MULTILINE | re.DOTALL)
# The first saves of a day can each add the title.
_TITLE = re.compile(r"^# \w+, \w+ \d\d, \d{4}$", re.MULTILINE)


def split_entries(daily_text: str) -> list[str]:
    """The entries of a daily file, oldest first. The text of one may contain
    a "---" or a heading like an entry's. Text the user typed is kept apart
    from the tagged entries around it, so it never gets their project."""
    parts: list[str] = []
    unfinished = ""
    for piece in _ENTRY_HEADING.split(_TITLE.sub("", daily_text)):
        block = unfinished + piece
        if _ENTRY_HEADING.match(block) and not _ENTRY_END.search(block):
            unfinished = block  # the next heading is in this entry's text
            continue
        unfinished = ""
        tagged = _TAGGED_ENTRY.match(block)
        parts.extend(tagged.groups() if tagged else (block,))
    entries = (f"\n{part.strip()}".removesuffix("\n---").strip() for part in [*parts, unfinished])
    return [entry for entry in entries if entry]


class MemoryStore:
    """Manages reading and writing memory markdown files.

    Memories are stored as plain Markdown — daily logs in memory/YYYY-MM-DD.md
    and curated long-term facts in MEMORY.md.
    """

    def __init__(self, config: MemclawConfig):
        self.config = config

    def save(
        self,
        content: str,
        *,
        entry_type: str = "note",
        tags: list[str] | None = None,
    ) -> Path:
        """Append a new entry to today's daily file.

        The daily files are the complete, append-only record. MEMORY.md is
        written only by consolidation, which distills it from them.

        Args:
            content: The text content to save.
            entry_type: Type label (note, image, link, voice).
            tags: Optional tags for categorization.

        Returns:
            Path to the daily file.
        """
        now = datetime.now()
        timestamp = now.strftime("%H:%M")

        entry = f"\n## {timestamp} - {entry_type.title()}\n\n"
        entry += content.strip() + "\n"
        if tags:
            entry += f"\nTags: {', '.join(tags)}\n"
        entry += "\n---\n"

        daily = self.config.daily_file()
        if not daily.exists() or daily.stat().st_size == 0:
            entry = f"# {date.today().strftime('%A, %B %d, %Y')}\n\n" + entry
        # The bot, `memclaw mcp` and the commands may save at the same time, so
        # only ever append, and in one write: the buffer holds the whole entry
        # (at most 4 bytes a character). Several first saves of the day can each
        # add the title, but no entry is lost.
        with open(daily, "a", buffering=4 * len(entry) + 1) as f:
            f.write(entry)
        return daily

    def read_file(self, path: Path) -> str:
        if path.exists():
            return path.read_text()
        return ""

    def list_files(self) -> list[Path]:
        """List all memory markdown files, MEMORY.md first then daily files sorted."""
        files = []
        if self.config.memory_file.exists():
            files.append(self.config.memory_file)
        files.extend(sorted(self.config.memory_subdir.glob("*.md")))
        return files

    def status_rows(self) -> list[tuple[str, object]]:
        """``(label, value)`` pairs `memclaw status` shows for the notes."""
        return [
            ("Memory directory", self.config.memory_dir),
            ("Memory files", len(self.list_files())),
        ]

    _DAILY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.md$")

    def list_unconsolidated_files(self, consolidated_through: date | None = None) -> list[Path]:
        """List daily files whose date is after *consolidated_through*.

        If *consolidated_through* is None, returns all daily files.
        Results are sorted by date ascending.
        """
        daily_files: list[tuple[date, Path]] = []
        for path in self.config.memory_subdir.glob("*.md"):
            m = self._DAILY_RE.match(path.name)
            if m is None:
                continue
            try:
                file_date = date.fromisoformat(m.group(1))
            except ValueError:  # not a day, e.g. 2026-13-01
                continue
            if consolidated_through is not None and file_date <= consolidated_through:
                continue
            daily_files.append((file_date, path))

        daily_files.sort(key=lambda t: t[0])
        return [path for _, path in daily_files]
