"""The project an entry is about: the git repository or the folder the coding
session worked in, kept as a tag on the entry.

- In a repository with a remote: its owner and name, such as
  "emanuilo/memclaw", so all worktrees and clones are the same project.
- In one without: the path of its main checkout.
- In any other folder: the folder's path, such as "~/Development". Folders
  below it are projects of their own.
"""

from __future__ import annotations

import re
import subprocess
import unicodedata
from pathlib import Path
from urllib.parse import quote, urlsplit

_PROJECT_TAG = "project:"
_GIT_TIMEOUT_S = 5

# The short form of a remote's address, "git@host:owner/name.git". A slash
# before the colon makes it a path.
_SHORT_ADDRESS = re.compile(r"[^/:]+:(?!//)(.+)")
# What would end a tag, or its line.
_NOT_IN_A_TAG = re.compile(r"[,\x00-\x1f\x7f\x85\u2028\u2029\ud800-\udfff]")


def project_name(folder: Path) -> str | None:
    """The project of a session in *folder*, safe for a tag. None in "/",
    where apps without a folder start `memclaw mcp`."""
    git_dir = _git_dir(folder)
    if not git_dir:
        return _path_name(folder)
    address = _remote_address(folder)
    if not _owner_and_name(address) and address.startswith("/"):
        original = _git_dir(Path(address))
        if original:  # a clone of a repository on this computer
            git_dir, address = original, _remote_address(Path(address))
    return _owner_and_name(address) or _path_name(_main_checkout(git_dir))


def same_project(one: str, other: str) -> bool:
    """A folder's path can come in another letter case."""
    return one.casefold() == other.casefold()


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
    remote = "origin" if "origin" in remotes else remotes[0]
    return _git(folder, "config", "--get", f"remote.{remote}.url")


def _owner_and_name(address: str) -> str | None:
    """`owner/name` from "https://host/Owner/name.git" or "git@host:owner/name".
    None for a path on this computer, and without an owner."""
    short = _SHORT_ADDRESS.fullmatch(address)
    if short:
        path = short[1]
    elif "://" in address and not address.startswith("file:"):
        path = urlsplit(address).path
    else:
        return None
    path = path.removeprefix("~/").strip("/").removesuffix(".git").lower()
    return _tag_safe(path) if "/" in path else None


def _main_checkout(git_dir: Path) -> Path:
    git_dir = git_dir.resolve()
    # ".git" or ".bare" in the repository's folder; otherwise a bare
    # "name.git", or a submodule's ".git/modules/name".
    return git_dir.parent if git_dir.name.startswith(".") else git_dir


def _git_dir(folder: Path) -> Path | None:
    """The one all worktrees share; None outside a repository."""
    git_dir = _git(folder, "rev-parse", "--git-common-dir")  # may be relative to the folder
    return folder / git_dir if git_dir else None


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
