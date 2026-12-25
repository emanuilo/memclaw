"""Agent-backend registry.

Each backend package (e.g. `claude/`) exposes a class that satisfies the
`AgentBackend` protocol. To register one, add it to `REGISTRY` below.

Selection at runtime is driven by the `AGENT_BACKEND` env var (mirrored on
`MemclawConfig.agent_backend`). The default is `claude`.
"""

from __future__ import annotations

import shutil
from copy import copy
from typing import TYPE_CHECKING

from ..config import env_name, read_env_file
from .base import AgentBackend, TurnRequest, TurnResult
from .claude import ClaudeAgentBackend
from .codex import CodexOneShot
from .cursor import CursorAgentBackend

if TYPE_CHECKING:
    from ..config import MemclawConfig


DEFAULT_BACKEND = "claude"

REGISTRY: dict[str, type[AgentBackend]] = {
    ClaudeAgentBackend.name: ClaudeAgentBackend,
    CursorAgentBackend.name: CursorAgentBackend,
}


def list_backends() -> list[type[AgentBackend]]:
    return list(REGISTRY.values())


def get_backend_class(name: str) -> type[AgentBackend]:
    """Look up a backend class by short name. Raises ValueError if unknown."""
    cls = REGISTRY.get(name)
    if cls is None:
        known = ", ".join(REGISTRY) or "(none)"
        raise ValueError(f"Unknown agent backend {name!r}. Available: {known}")
    return cls


def resolve_backend_name(config: "MemclawConfig") -> str:
    """Return the backend name the config selects, falling back to default."""
    return config.agent_backend or DEFAULT_BACKEND


def build_backend(config: "MemclawConfig") -> AgentBackend:
    """Instantiate the backend chosen by *config*."""
    return get_backend_class(resolve_backend_name(config))(config)


def configuration_problem(config: "MemclawConfig") -> str | None:
    """Why the backend *config* chooses can't run (an unknown name, missing
    credentials), as a message for the user with Rich markup; None if it can."""
    name = resolve_backend_name(config)
    backend_cls = REGISTRY.get(name)
    if backend_cls is None:
        known = ", ".join(REGISTRY) or "(none)"
        return (
            f"unknown agent backend [bold]{name}[/bold] "
            f"(set via AGENT_BACKEND). Available: {known}.\n"
            "Run [bold]memclaw configure[/bold] to pick a valid backend."
        )
    if backend_cls.is_configured(config):
        return None
    return f"{backend_cls.configuration_help()}\nRun [bold]memclaw configure[/bold] to set it."


def consolidation_backend(
    config: "MemclawConfig", using: str | None = None,
) -> AgentBackend | CodexOneShot | None:
    """What consolidates memory when no agent runs. *using* "claude" or
    "codex" is that tool, on the user's own login. By default it is the
    configured backend or, if none was ever chosen, whichever of the two is
    installed. None if there is nothing to use."""
    if using is None:
        problem = configuration_problem(config)
        if problem is None:
            return build_backend(config)
        if config.agent_backend:
            return None
    using = using or next((name for name in ("claude", "codex") if shutil.which(name)), None)
    if using is None:
        return None
    return CodexOneShot() if using == "codex" else ClaudeAgentBackend(_with_own_claude_login(config))


def _with_own_claude_login(config: "MemclawConfig") -> "MemclawConfig":
    """*config* with only the Claude credential saved in ~/.memclaw/.env. One
    in the environment may be a project's or an employer's, as a coding tool
    runs us; without it, the CLI uses the user's own login."""
    saved = read_env_file()
    config = copy(config)
    config.claude = copy(config.claude)
    for name in ("api_key", "oauth_token"):
        setattr(config.claude, name, saved.get(env_name(config.claude, name), ""))
    return config


def status_rows(config: "MemclawConfig") -> list[tuple[str, str]]:
    """``(label, value)`` pairs `memclaw status` shows for the chosen backend."""
    return get_backend_class(resolve_backend_name(config)).status_rows(config)


__all__ = [
    "AgentBackend",
    "ClaudeAgentBackend",
    "CursorAgentBackend",
    "DEFAULT_BACKEND",
    "REGISTRY",
    "TurnRequest",
    "TurnResult",
    "build_backend",
    "configuration_problem",
    "consolidation_backend",
    "get_backend_class",
    "list_backends",
    "resolve_backend_name",
    "status_rows",
]
