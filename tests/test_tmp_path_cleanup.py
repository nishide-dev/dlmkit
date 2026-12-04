"""A test run leaves no temporary directory it cannot remove.

Tests may make directories read-only or mode 000 on purpose. pytest
ignores what it cannot remove, so such directories, and every run that held
them, would stay in the base temporary directory until it filled the disk.
These tests run ``tmp_path_cleanup_case.py`` in a child pytest with the
repository's configuration (``pyproject.toml`` and the root ``conftest.py``),
with and without pytest-xdist, and check what is left.
"""

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CASE = ROOT / "tests" / "tmp_path_cleanup_case.py"
PROCESSES = pytest.mark.parametrize(
    "processes", [(), ("-n", "2")], ids=["one process", "two workers"]
)


def _pytest(cwd: Path, *arguments: str, **environment: str) -> str:
    """Run the cases in a child pytest; return its output."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *arguments],
        cwd=cwd,
        env={**base, **environment},
        capture_output=True,
        text=True,
        check=False,
    )
    return f"exit {result.returncode}\n{result.stdout}{result.stderr}"


def _unremovable(root: Path) -> list[str]:
    """The directories under ``root`` whose owner cannot list, enter or
    change them."""
    return [
        f"{oct(stat.S_IMODE(os.lstat(path).st_mode))} {path.relative_to(root)}"
        for path in [root, *root.rglob("*")]
        if path.is_dir() and not path.is_symlink()
        if stat.S_IMODE(os.lstat(path).st_mode) & 0o700 != 0o700
    ]


@PROCESSES
def test_a_given_base_directory_keeps_only_removable_directories(
    tmp_path: Path, processes: tuple[str, ...]
) -> None:
    basetemp = tmp_path / "basetemp"

    output = _pytest(tmp_path, *processes, f"--basetemp={basetemp}", str(CASE))

    assert output.startswith("exit 1\n") and "1 failed, 1 passed" in output, output
    # The passed test's directory is removed; the failed test's is kept.
    assert not list(basetemp.rglob("test_passes_leaving_read_only*")), output
    assert list(basetemp.rglob("test_fails_leaving_read_only*")), output
    assert _unremovable(basetemp) == []
    shutil.rmtree(basetemp)  # without restoring any permission first


@PROCESSES
def test_a_passed_run_leaves_nothing_in_the_default_base_directory(
    tmp_path: Path, processes: tuple[str, ...]
) -> None:
    temporary = tmp_path / "temporary"
    temporary.mkdir()

    output = _pytest(
        tmp_path,
        *processes,
        "-k",
        "passes",
        str(CASE),
        PYTEST_DEBUG_TEMPROOT=str(temporary),
    )

    assert output.startswith("exit 0\n") and "1 passed" in output, output
    (user,) = temporary.iterdir()  # pytest-of-<user>
    assert list(user.iterdir()) == [], output
