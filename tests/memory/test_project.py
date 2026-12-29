"""Tests for project_name: a repository with all its worktrees and clones, or a folder."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from memclaw.memory import entry_project, project_name, with_project


def _git(folder: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(folder), *identity, *arguments], check=True, capture_output=True)


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    folder = tmp_path / "Atlas App"
    folder.mkdir()
    _git(folder, "init")
    _git(folder, "commit", "--allow-empty", "-m", "first")
    return folder


def test_a_worktree_and_a_subfolder_count_as_the_main_checkout(repo, tmp_path):
    worktree = tmp_path / "some-branch"
    _git(repo, "worktree", "add", str(worktree))
    (worktree / "src").mkdir()
    assert project_name(repo) == project_name(worktree) == project_name(worktree / "src") == "~/Atlas App"


@pytest.mark.parametrize("origin", [
    "https://github.com/User/Atlas.git", "https://x:secret@github.com/user/atlas/", "git@github.com:user/atlas.git",
    "ssh://git@host:7999/user/atlas.git", "work:user/atlas", "git@host:/user/atlas.git",
    "https://host/scm/user/atlas.git", "https://x:p[w@host/user/atlas.git",
])
def test_a_repository_is_named_after_its_remotes_owner_and_name(repo, tmp_path, origin):
    _git(repo, "remote", "add", "origin", origin)
    _git(repo, "worktree", "add", str(tmp_path / "branch"))
    assert project_name(repo) == project_name(tmp_path / "branch") == "user/atlas"


def test_repositories_of_the_same_name_are_told_apart(repo):
    _git(repo, "remote", "add", "origin", "https://gitlab.com/work/backend/api.git")
    assert project_name(repo) == "work/backend/api"
    _git(repo, "remote", "set-url", "origin", "https://gitlab.com/work/frontend/api.git")
    assert project_name(repo) == "work/frontend/api"


def test_both_addresses_of_an_azure_repository_give_one_project(repo):
    _git(repo, "remote", "add", "origin", "https://me@dev.azure.com/org/team/_git/atlas")
    assert project_name(repo) == "org/team/atlas"
    _git(repo, "remote", "set-url", "origin", "git@ssh.dev.azure.com:v3/org/team/atlas")
    assert project_name(repo) == "org/team/atlas"


def test_gits_shortcuts_for_addresses_are_applied(repo):
    _git(repo, "config", "url.https://github.com/user/.insteadOf", "me:")
    _git(repo, "remote", "add", "origin", "me:atlas")
    assert project_name(repo) == "user/atlas"


@pytest.mark.parametrize("origin", [
    "git@host:atlas", "git@host:~/atlas.git", "ssh://git@host/~/atlas.git", "../atlas", "/missing/atlas.git",
    "file:///missing/atlas", "hg::https://me:secret@host/user/atlas",
])
def test_a_remote_without_an_owner_leaves_the_folder(repo, origin):
    _git(repo, "remote", "add", "origin", origin)
    assert project_name(repo) == "~/Atlas App"


def test_the_only_remote_may_have_another_name(repo):
    _git(repo, "remote", "add", "github", "git@github.com:user/atlas.git")
    assert project_name(repo) == "user/atlas"
    _git(repo, "remote", "add", "fork", "git@github.com:other/atlas.git")
    assert project_name(repo) == "~/Atlas App"


def test_a_clone_of_a_local_repository_is_the_same_project(repo, tmp_path):
    _git(tmp_path, "clone", str(repo), "copy")
    _git(tmp_path, "clone", f"file://{tmp_path / 'copy'}", "copy of copy")
    copies = [tmp_path / "copy", tmp_path / "copy of copy"]
    assert [project_name(copy) for copy in copies] == ["~/Atlas App"] * 2
    _git(repo, "remote", "add", "origin", "git@github.com:user/atlas.git")
    assert [project_name(copy) for copy in copies] == ["user/atlas"] * 2


def test_two_clones_of_each_other_end(repo, tmp_path):
    _git(tmp_path, "clone", str(repo), "copy")
    _git(repo, "remote", "add", "origin", str(tmp_path / "copy"))
    assert project_name(repo)


@pytest.mark.parametrize("bare, name", [("atlas.git", "~/atlas.git"), ("atlas/.bare", "~/atlas"), (".dotfiles", "~/.dotfiles")])
def test_a_worktree_of_a_bare_repository(repo, tmp_path, bare, name):
    _git(tmp_path, "clone", "--bare", str(repo), str(tmp_path / bare))
    _git(tmp_path / bare, "remote", "remove", "origin")
    _git(tmp_path / bare, "worktree", "add", str(tmp_path / "branch"), "-b", "branch")
    assert project_name(tmp_path / "branch") == name


def test_any_other_folder_is_a_project_by_its_path(repo, tmp_path, monkeypatch):
    (tmp_path / "work" / "Notes").mkdir(parents=True)
    assert project_name(tmp_path / "work") == "~/work"
    assert project_name(tmp_path / "work" / "Notes") == "~/work/Notes"
    assert project_name(tmp_path) == "~"
    assert project_name(Path("/")) is None
    monkeypatch.setenv("HOME", "/elsewhere")
    assert project_name(tmp_path) == str(tmp_path.resolve())
    monkeypatch.setenv("PATH", "")  # without git
    assert project_name(tmp_path) == str(tmp_path.resolve())


def test_a_repository_git_cant_read_has_no_project(repo, tmp_path):
    """Its path would hide the note from the repository's other sessions."""
    worktree = tmp_path / "branch"
    _git(repo, "worktree", "add", str(worktree))
    (repo / ".git").rename(tmp_path / "gone")
    (worktree / "src").mkdir()
    assert project_name(worktree) is None and project_name(worktree / "src") is None


def test_a_folders_path_stays_whole_in_the_tags_line(tmp_path):
    folder = tmp_path / ("a, project:b\n" + "x" * 200 + " ")
    folder.mkdir()
    tags = ", ".join(with_project(["plan"], project_name(folder)) + ["via:codex"])
    assert "\n" not in tags
    assert entry_project(f"Launch moved\n\nTags: {tags}") == project_name(folder)
