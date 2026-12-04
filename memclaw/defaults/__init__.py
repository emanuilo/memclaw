"""Files Memclaw puts in ~/.memclaw on first run, and keeping them current.

AGENTS.md is the user's (persona and standing instructions). Memclaw's own
rules used to be in it too; they are in the code now (`memclaw.instructions`),
so an old, unedited copy is slimmed once to today's default.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import os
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


def default_agent_file() -> str:
    """Today's default AGENTS.md, as shipped in this package."""
    return importlib.resources.files(__name__).joinpath("AGENTS.md").read_text(encoding="utf-8")


def ensure_agent_file(path: Path) -> None:
    """Create AGENTS.md from the default, or slim an old unedited default at
    its top, keeping the instructions appended after it. An edited file is
    left as it is (the rules in the system prompt still win on tools)."""
    if not path.exists():
        path.write_text(default_agent_file(), encoding="utf-8")
        return
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        # Startup must not fail on it; the chat turn reports it if it matters.
        logger.warning("AGENTS.md could not be read, so it was not updated: {exc}", exc=exc)
        return
    for length, digest in _SHIPPED_AGENT_FILES:
        if hashlib.sha256(text[:length].encode()).hexdigest() == digest:
            # Write beside it, then swap: the appended instructions exist
            # nowhere else, so a crash mid-write must not lose them.
            tmp = path.with_suffix(".md.tmp")
            tmp.write_text(default_agent_file() + text[length:], encoding="utf-8")
            os.replace(tmp, path)
            logger.info("AGENTS.md: replaced the old default; your own instructions are kept")
            return
