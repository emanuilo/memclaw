"""Tests for project_name: worktrees and clones of a repository are one project."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from memclaw.memory import entry_project, project_name


def _git(folder: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(folder), *identity, *arguments], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    folder = tmp_path / "Atlas App"
    folder.mkdir()
    _git(folder, "init")
    _git(folder, "commit", "--allow-empty", "-m", "first")
    return folder


def test_a_worktree_and_a_subfolder_count_as_the_repository(repo, tmp_path):
    worktree = tmp_path / "some-branch"
    _git(repo, "worktree", "add", str(worktree))
    (worktree / "src").mkdir()
    assert project_name(repo) == project_name(worktree) == project_name(worktree / "src") == "atlas-app"


@pytest.mark.parametrize("origin", [
    "https://github.com/user/Atlas.git", "https://github.com/user/atlas/", "git@github.com:user/atlas.git",
    "git@host:atlas", "/srv/git/atlas.git",
])
def test_a_clone_in_another_folder_is_named_after_its_origin(repo, origin):
    _git(repo, "remote", "add", "origin", origin)
    assert project_name(repo) == "atlas"


@pytest.mark.parametrize("bare, name", [("atlas.git", "atlas"), ("atlas/.bare", "atlas")])
def test_a_worktree_of_a_bare_repository(repo, tmp_path, bare, name):
    _git(tmp_path, "clone", "--bare", str(repo), str(tmp_path / bare))
    _git(tmp_path / bare, "remote", "remove", "origin")
    _git(tmp_path / bare, "worktree", "add", str(tmp_path / "branch"), "-b", "branch")
    assert project_name(tmp_path / "branch") == name


def test_no_project_outside_a_repository_or_without_git(tmp_path, monkeypatch):
    assert project_name(tmp_path) is None
    assert project_name(tmp_path / "missing") is None
    monkeypatch.setenv("PATH", "")
    assert project_name(tmp_path) is None


def test_a_project_written_by_hand_is_matched_by_its_name():
    long_name = "x" * 79 + "-app"
    assert entry_project(f"Tags: project:{long_name}") == entry_project(f"Tags: project:{'x' * 79}")
    assert entry_project("Launch moved\n\nTags: plan, project:Atlas App") == "atlas-app"
