"""The project an entry is about: the git repository the coding session worked
in, kept as a tag on the entry.

Not the folder's name, because a worktree's folder is named after its branch.
All worktrees and clones of a repository are the same project.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_PROJECT_TAG = "project:"
_GIT_TIMEOUT_S = 5


def project_name(folder: Path) -> str | None:
    """The name of *folder*'s repository, safe for a tag: from its `origin`
    address or, without one, from the main checkout's folder. None outside a
    repository."""
    git_dir = _git(folder, "rev-parse", "--git-common-dir")  # may be relative to the folder
    if not git_dir:
        return None
    origin = _git(folder, "config", "--get", "remote.origin.url")
    return _tag_safe(_last_part(origin)) or _tag_safe(_repository_folder((folder / git_dir).resolve()))


def entry_project(entry: str) -> str | None:
    """The project an entry is about; None if it isn't about one."""
    lines = entry.rstrip().split("\n")
    # Its own tags are on the last line, or higher if the user typed below
    # them: over MCP they always include "via:".
    saved_tags = [line for line in lines if line.startswith("Tags: ") and "via:" in line]
    own = saved_tags[-1] if saved_tags else lines[-1]
    if own.startswith("Tags: "):
        for tag in own.removeprefix("Tags: ").split(", "):
            if tag.startswith(_PROJECT_TAG):
                return _tag_safe(tag.removeprefix(_PROJECT_TAG))
    return None


def with_project(tags: list[str], project: str | None) -> list[str]:
    """*tags* marked with *project*, replacing any project they name."""
    singles = [" ".join(tag.split()) for joined in tags for tag in joined.split(",")]
    kept = [tag for tag in singles if tag and not tag.lower().startswith(_PROJECT_TAG)]
    return [*kept, _PROJECT_TAG + project] if project else kept


def _repository_folder(git_dir: Path) -> str:
    # ".git" or ".bare" in the repository's folder; otherwise a bare
    # "name.git", or a submodule's ".git/modules/name".
    return git_dir.parent.name if git_dir.name.startswith(".") else _last_part(str(git_dir))


def _last_part(address: str) -> str:
    """`memclaw` from "https://host/user/memclaw.git" or "git@host:memclaw"."""
    return re.split(r"[/:\\]", address.rstrip("/"))[-1].removesuffix(".git")


def _tag_safe(name: str) -> str | None:
    return re.sub(r"[^\w.]+", "-", name.lower())[:80].strip("-") or None


def _git(folder: Path, *arguments: str) -> str:
    """What git answers, or "" if it fails or isn't installed."""
    try:
        result = subprocess.run(
            ["git", "-C", str(folder), *arguments],
            capture_output=True, text=True, errors="replace", timeout=_GIT_TIMEOUT_S, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""
