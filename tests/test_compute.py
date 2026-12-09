"""Tests for compute accounting helpers."""

import subprocess
from pathlib import Path

import pytest

from sc_fm_bench import compute


def test_timed_and_rss() -> None:
    """Stopwatch records non-negative time; RSS is positive."""
    with compute.timed() as watch:
        sum(range(1000))
    assert watch.seconds >= 0
    assert compute.peak_rss_mb() > 0


def test_environment_and_versions() -> None:
    """Environment info and package versions are collected."""
    info = compute.environment_info()
    assert info["python_version"]
    versions = compute.package_versions(["numpy", "definitely-not-installed"])
    assert "numpy" in versions and "definitely-not-installed" not in versions
    assert compute.detect_device().startswith(("cpu", "cuda"))


def test_git_commit_tolerates_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside a repository, or without git, the commit is None."""
    assert compute.git_commit(tmp_path) is None

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", boom)
    assert compute.git_commit() is None


def test_git_commit_marks_dirty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uncommitted changes add a -dirty suffix."""
    outputs = iter(["abc123", " M file.py"])
    monkeypatch.setattr(compute, "_git", lambda args, cwd: next(outputs))
    assert compute.git_commit() == "abc123-dirty"
