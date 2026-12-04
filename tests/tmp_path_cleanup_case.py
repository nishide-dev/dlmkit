"""Tests that leave read-only directories behind, run in a child pytest by
``test_tmp_path_cleanup.py`` with the repository's configuration and root
conftest. The suite does not collect this file (its name does not match
``test_*.py``); the child names it explicitly."""

import os
from pathlib import Path

import pytest


def leave_read_only(root: Path) -> None:
    """Leave under ``root`` a read-only directory holding a read-only
    directory, a mode-000 file and a mode-000 directory."""
    outer = root / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    (inner / "data").write_bytes(b"data")
    (outer / "sealed").write_bytes(b"sealed")
    os.chmod(outer / "sealed", 0)
    locked = root / "locked"
    (locked / "below").mkdir(parents=True)
    os.chmod(locked, 0)
    os.chmod(inner, 0o555)
    os.chmod(outer, 0o555)


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("shared")
    leave_read_only(root)
    return root


def test_passes_leaving_read_only_directories(tmp_path: Path, shared: Path) -> None:
    leave_read_only(tmp_path)


def test_fails_leaving_read_only_directories(tmp_path: Path) -> None:
    leave_read_only(tmp_path)
    pytest.fail("fails on purpose")
