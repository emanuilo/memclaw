"""What a vault's MEMORY.md may be and how far consolidation got with it: the
size limit, and the marker in `meta.json`.

`Consolidator` writes both files; the plugin's session-start hook only asks
whether there is something to do.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from ..config import MemclawConfig

# The most characters MEMORY.md may have, so whoever loads it gets all of it,
# with some room for lines added by hand. The bot's prompt cuts it at 20,000
# (memclaw/instructions.py); the plugin's session-start hook has room for about
# 9,150 (memclaw/coding_tools.py).
BOT_MEMORY_CHARS = 19_000
PLUGIN_MEMORY_CHARS = 9_000


def memory_limit(config: MemclawConfig) -> int:
    """The most characters this vault's MEMORY.md may have. A vault that
    coding tools start sessions with has their folder in it; if the bot uses
    the same vault, the lower limit suits both."""
    return PLUGIN_MEMORY_CHARS if config.coding_tools_dir.is_dir() else BOT_MEMORY_CHARS


def memory_too_long(config: MemclawConfig) -> bool:
    """Whether MEMORY.md is over this vault's limit and should be shortened,
    also when no day is waiting. Not if the model already had all its tries at
    this limit: that version is accepted until it changes."""
    if not config.memory_file.exists():
        return False
    memory, limit = config.memory_file.read_text(errors="replace"), memory_limit(config)
    if len(memory.strip()) <= limit:
        return False
    return _read_meta(config).get("accepted_too_long") != accepted_version(memory, limit)


def accepted_version(memory: str, limit: int) -> str:
    """What meta.json's `accepted_too_long` holds for a *memory* that stayed
    over *limit*."""
    return f"{limit}:{hashlib.sha256(memory.strip().encode()).hexdigest()[:16]}"


def consolidated_through(config: MemclawConfig) -> date | None:
    """The date of the last daily file that is in MEMORY.md, if any."""
    try:
        return date.fromisoformat(_read_meta(config).get("consolidated_through") or "")
    except ValueError:
        return None


def _meta_path(config: MemclawConfig) -> Path:
    return config.memory_dir / "meta.json"


def _read_meta(config: MemclawConfig) -> dict:
    try:
        meta = json.loads(_meta_path(config).read_text())
    except (OSError, ValueError):  # missing or unreadable: start over
        return {}
    return meta if isinstance(meta, dict) else {}


def write_meta(config: MemclawConfig, **values: str | None) -> None:
    """Set *values* in meta.json; None removes one."""
    meta = {k: v for k, v in (_read_meta(config) | values).items() if v is not None}
    path = _meta_path(config)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(path)
