"""Files Memclaw puts in ~/.memclaw on first run (AGENTS.md) or copies out
and runs on its own (the Cursor hook script). Data, not code: keeping
AGENTS.md current is `memclaw.agent_file`.
"""

from __future__ import annotations

import importlib.resources


def default_agent_file() -> str:
    """Today's default AGENTS.md, as shipped in this package."""
    return importlib.resources.files(__name__).joinpath("AGENTS.md").read_text(encoding="utf-8")
