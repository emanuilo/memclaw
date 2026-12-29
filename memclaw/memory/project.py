"""The project an entry is about: the git repository or the folder the coding
session worked in, kept as a tag on the entry.

- In a repository with a remote: its owner and name, such as
  "emanuilo/memclaw", so all worktrees and clones are the same project.
- In one without: the path of its main checkout.
- In any other folder: the folder's path, such as "~/Development". Folders
  below it are projects of their own.
"""

from __future__ import annotations

import os
import re
import subprocess
import unicodedata
from pathlib import Path
from urllib.parse import quote

_PROJECT_TAG = "project:"
_GIT_TIMEOUT_S = 5
# How many clones of clones on this computer are followed to the first one.
_MAX_LOCAL_CLONES = 5

# "https://host/owner/name.git" or "git@host:owner/name.git"; not a path, nor
# "file://". Anything unusual is no match: the address may hold a password.
_REMOTE_PATH = re.compile(r"(?:(?!file:)[\w+.-]+://[^/]*/|[^/:]+:(?!//))([^:@]+)")
# What Bitbucket and Azure DevOps add to only the HTTPS or only the SSH address.
_HOSTS_OWN = re.compile(r"^(?:scm|v3)/(?=.+/)|(?<=/)_git/")
# What would end a tag or its line, or be lost at its ends.
_NOT_IN_A_TAG = re.compile(r"[,\x00-\x1f\x7f\x85\u2028\u2029\ud800-\udfff]|^\s|\s$")


def project_name(folder: Path) -> str | None:
    """The project of a session in *folder*, safe for a tag. None if git can't
    read the folder's repository now, and in "/", where apps without a folder
    start `memclaw mcp`."""
    git_dir = _git_dir(folder)
    if not git_dir:
        return None if _has_repository(folder) else _path_name(folder)
    for _ in range(_MAX_LOCAL_CLONES):
        address = _remote_address(folder)
        name = _owner_and_name(address)
        if name:
            return name
        folder = Path(address.removeprefix("file://"))
        original = _git_dir(folder) if folder.is_absolute() else None
        if not original:
            break
        git_dir = original
    return _path_name(_main_checkout(git_dir))


def entry_project(entry: str) -> str | None:
    """The project an entry is about; None if it isn't about one."""
    # A line higher up may be a quote, and would hide a note about the user.
    last_line = entry.rstrip().rpartition("\n")[2]
    if last_line.startswith("Tags: "):
        for tag in last_line.removeprefix("Tags: ").split(", "):
            if tag.startswith(_PROJECT_TAG):
                return tag.removeprefix(_PROJECT_TAG).strip() or None
    return None


def with_project(tags: list[str], project: str | None) -> list[str]:
    """*tags* marked with *project*, replacing any project they name."""
    singles = [" ".join(tag.split()) for joined in tags for tag in joined.split(",")]
    kept = [tag for tag in singles if tag and not tag.lower().startswith(_PROJECT_TAG)]
    return [*kept, _PROJECT_TAG + project] if project else kept


def _remote_address(folder: Path) -> str:
    """The address of `origin` or, without one, of the only remote."""
    remotes = _git(folder, "remote").split()
    if "origin" not in remotes and len(remotes) != 1:
        return ""
    return _git(folder, "remote", "get-url", "origin" if "origin" in remotes else remotes[0])


def _owner_and_name(address: str) -> str | None:
    """`owner/name`, or None for an address without an owner."""
    remote = _REMOTE_PATH.fullmatch(address)
    if not remote:
        return None
    path = remote[1].strip("/").removeprefix("~/").removesuffix(".git").lower()
    path = _HOSTS_OWN.sub("", path)
    return _tag_safe(path) if "/" in path else None


def _main_checkout(git_dir: Path) -> Path:
    git_dir = git_dir.resolve()
    # Otherwise a bare "name.git", or a submodule's ".git/modules/name".
    return git_dir.parent if git_dir.name in (".git", ".bare") else git_dir


def _git_dir(folder: Path) -> Path | None:
    """The one all worktrees share; None outside a repository, or if git fails."""
    git_dir = _git(folder, "rev-parse", "--git-common-dir")  # may be relative to the folder
    return folder / git_dir if git_dir else None


def _has_repository(folder: Path) -> bool:
    folder = folder.resolve()
    return any(os.path.exists(parent / ".git") for parent in (folder, *folder.parents))


def _path_name(folder: Path) -> str | None:
    folder, home = folder.resolve(), Path.home().resolve()
    if folder == Path(folder.anchor):
        return None
    if folder.is_relative_to(home):
        folder = "~" / folder.relative_to(home)
    return _tag_safe(str(folder))


def _tag_safe(name: str) -> str:
    return _NOT_IN_A_TAG.sub(lambda found: quote(found[0], errors="replace"), unicodedata.normalize("NFC", name))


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
