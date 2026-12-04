"""Files Memclaw puts in ~/.memclaw on first run, and keeping them current.

AGENTS.md is the user's (persona and standing instructions). Memclaw's own
rules used to be in it too; they are in the code now (`memclaw.instructions`),
so an old, unedited copy is slimmed once to today's default.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import os
import re
from datetime import datetime
from pathlib import Path

from loguru import logger

# Every AGENTS.md Memclaw has shipped before its rules moved into the code,
# as (length in characters, sha256), oldest first. A user's AGENTS.md that
# starts with one of these, unedited, is slimmed to today's default.
_SHIPPED_AGENT_FILES: tuple[tuple[int, str], ...] = (
    (1990, "c2414d7d1b115612c759b47fdd5e12c84654b8bb8e4b75cdf054ecd889161924"),  # 6d45a7e
    (2660, "acb74d79b5588a73b5d75741ba8ff687ad13c7e9061f46b19277ea010906ab01"),  # d7bb4d2
    (2600, "6cc43971726ea6fc5d404a0bd9f7ce11f08b3b95a1fabd26d6b3bd266fb2c29e"),  # 2ff9ba2
    (2811, "777e52c82cbc62fd128913ae17339e95d115672f0fffb3532ce6e30662ed055f"),  # ea4d20b
    (3287, "b14b19acf6f31c6d16caafeece4a3f4c6c74cd7c85d6536ae2874b16821570d9"),  # 12d6c00
    (3290, "1146d7d313481668320be331355acc75d3ea2405bf23a622071316fbb7c4c7f8"),  # 6d15b22
    (3319, "343f0f74debb6cc26d31596e4a775cb77c9cd686508961b4510588eb1acd839a"),  # f77e012
    (3506, "67834ea55421a8a8533d950c2b78edf43e06046edd0a717ca29524293c5e866f"),  # f16c356
    (3619, "d6bfd44ee96b36fcb0aa30a376f4e96952e75fe8ab60f52fec91db2c21358eef"),  # 85f0c48
    (4035, "1470bbb4bae16db3959f8d184ea5184bf5610da6b91e78e25fd31f41b521e5fc"),  # de551b8
    (4017, "01df7f620a3c79c5eceabbc7317f76873ce84d69b4d6ce95c0a0b0f58860c010"),  # 6608792
    (4036, "4239d74be37b1e3196d45d50f0a077d16f7f57478697225fb1bb790d89b51822"),  # 7e1065a
)


# Every paragraph of those shipped files that held Memclaw's own rules (not
# the title, persona or "User instructions" heading), by the first 16 hex
# digits of its sha256. In a file the user edited, these exact paragraphs
# are removed and everything else is kept; a reworded one stays.
_SHIPPED_RULE_PARAGRAPHS: frozenset[str] = frozenset({
    "7a252696b8ac8e6c",  # 6d45a7e ## Capabilities
    "12f781818c9502de",  # 6d45a7e 1. **Store**: When the user shares information w
    "c851b17fcf67bb48",  # 6d45a7e ## Storage guidelines
    "55880e112c2fa61b",  # 6d45a7e - When the user shares a durable fact, preferenc
    "565cb08015167b1b",  # 6d45a7e ## Pre-processed content
    "9c932ca65a061c0d",  # 6d45a7e - "[Voice message]" — transcribed but NOT yet sa
    "bcb32ef5b7768268",  # 6d45a7e ## Response guidelines
    "9ef1500ab8d885ca",  # 6d45a7e - Always respond to the user. Never be silent.
    "5448d4a25db4d083",  # d7bb4d2 ## Filesystem boundary
    "12e80ffb30112356",  # d7bb4d2 **CRITICAL: You may ONLY create, modify, or read
    "b0c18f4223e35b74",  # d7bb4d2 - When the user asks you to create a file (e.g. 
    "872f713fea81cca0",  # 2ff9ba2 1. **Store**: When the user shares information w
    "d1f88cb19fbf5668",  # ea4d20b 1. **Store**: When the user shares information w
    "6be0d5607dcd039e",  # 12d6c00 1. **Store**: When the user shares information w
    "add3071e800d9025",  # 6d15b22 - When the user asks you to create a file (e.g. 
    "5128814e558757db",  # f77e012 1. **Store**: When the user shares information w
    "c506aae54f01b657",  # f16c356 1. **Store**: When the user shares information w
    "d6a3168dbbac47fd",  # f16c356 - Save anything worth remembering with memory_sa
    "a460348d2fd0ad97",  # 85f0c48 - "[Voice message]" — transcribed but NOT yet sa
    "f088bc6126abcc10",  # de551b8 1. **Store**: When the user shares information w
    "0f486f8eed53f9b5",  # de551b8 - "[Voice message]" — transcribed but NOT yet sa
    "32a67e4a2beabf9d",  # 6608792 1. **Store**: When the user shares information w
    "57e5497fc987622d",  # 7e1065a 1. **Store**: When the user shares information w
    "5a596dceea795015",  # 7e1065a - "[Voice message]" — transcribed but NOT yet sa
})

# Where the copy from before an upgrade goes: hidden, so it isn't indexed,
# next to MEMORY.md's dated copies.
_HISTORY_DIR = ".history"


def default_agent_file() -> str:
    """Today's default AGENTS.md, as shipped in this package."""
    return importlib.resources.files(__name__).joinpath("AGENTS.md").read_text(encoding="utf-8")


def ensure_agent_file(path: Path) -> None:
    """Create AGENTS.md from the default, or take Memclaw's old rules out of
    it: an unedited old default at its top becomes today's default, and in an
    edited file only the exact paragraphs Memclaw shipped are removed. What
    the user wrote stays; a copy from before goes to .history/."""
    if not path.exists():
        path.write_text(default_agent_file(), encoding="utf-8")
        return
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        # Startup must not fail on it; the chat turn reports it if it matters.
        logger.warning("AGENTS.md could not be read, so it was not updated: {exc}", exc=exc)
        return
    upgraded, removed = _without_old_rules(text)
    if upgraded == text:
        return
    _save_history(path, text)
    # Write beside it, then swap: the user's instructions exist nowhere
    # else, so a crash mid-write must not lose them.
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(upgraded, encoding="utf-8")
    os.replace(tmp, path)
    logger.info(
        "AGENTS.md: removed Memclaw's old rules ({removed}); they come with the app now. "
        "Your own instructions are kept; the previous file is in {dir}/",
        removed=removed, dir=_HISTORY_DIR,
    )


def _without_old_rules(text: str) -> tuple[str, str]:
    """*text* without Memclaw's old rules, and a short note of what went."""
    for length, digest in _SHIPPED_AGENT_FILES:
        if hashlib.sha256(text[:length].encode()).hexdigest() == digest:
            return default_agent_file() + text[length:], "the whole old default"
    paragraphs = re.split(r"\n[ \t]*\n", text)
    kept: list[str] = []
    gone: list[str] = []
    for paragraph in paragraphs:
        digest = hashlib.sha256(paragraph.strip().encode()).hexdigest()[:16]
        (gone if digest in _SHIPPED_RULE_PARAGRAPHS else kept).append(paragraph)
    if not gone:
        return text, ""
    headings = [p.strip() for p in gone if p.strip().startswith("## ")]
    note = f"{len(gone)} paragraph(s)" + (f": {', '.join(headings)}" if headings else "")
    return "\n\n".join(kept).rstrip("\n") + "\n", note


def _save_history(path: Path, text: str) -> None:
    history = path.parent / _HISTORY_DIR
    history.mkdir(exist_ok=True)
    (history / f"AGENTS-{datetime.now():%Y-%m-%d-%H%M%S}.md").write_text(text, encoding="utf-8")
