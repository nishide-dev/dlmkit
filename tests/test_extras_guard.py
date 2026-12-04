"""The guard of the extras' tests in the root conftest: where an extra's
libraries are meant to be installed, its tests cannot be skipped silently.

Each case copies the root conftest into a temporary tree with a directory
``tests/extras/fake`` and runs pytest there in a new process.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PASSING = "def test_passes() -> None:\n    pass\n"
SKIPPED = "import pytest\n\n\ndef test_skips() -> None:\n    pytest.skip('no')\n"
XFAIL = (
    "import pytest\n\n\n@pytest.mark.xfail(strict=False)\n"
    "def test_fails() -> None:\n    raise AssertionError\n"
)
MISSING_LIBRARY = "import pytest\n\npytest.importorskip('dlmkit_no_such_library')\n"


def _run(
    tmp_path: Path,
    files: dict[str, str],
    *,
    extras: str | None,
    workers: int = 0,
) -> subprocess.CompletedProcess[str]:
    shutil.copy(ROOT / "conftest.py", tmp_path / "conftest.py")
    directory = tmp_path / "tests" / "extras" / "fake"
    directory.mkdir(parents=True)
    for name, text in files.items():
        (directory / name).write_text(text)
    (tmp_path / "tests" / "test_other.py").write_text(PASSING)
    environment = {k: v for k, v in os.environ.items() if k != "DLMKIT_TEST_EXTRAS"}
    if extras is not None:
        environment["DLMKIT_TEST_EXTRAS"] = extras
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"]
    command += ["--rootdir", str(tmp_path), "-n", str(workers), str(tmp_path)]
    return subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_run_of_passing_tests_passes(tmp_path: Path) -> None:
    result = _run(tmp_path, {"test_a.py": PASSING}, extras="fake")
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("workers", [0, 2])
def test_a_skipped_test_fails_the_run(tmp_path: Path, workers: int) -> None:
    files = {"test_a.py": PASSING, "test_b.py": SKIPPED}
    result = _run(tmp_path, files, extras="fake", workers=workers)
    assert result.returncode == 1, result.stdout
    assert "test_b.py::test_skips was skipped" in result.stdout


def test_an_expected_failure_fails_the_run(tmp_path: Path) -> None:
    result = _run(tmp_path, {"test_a.py": PASSING, "test_b.py": XFAIL}, extras="fake")
    assert result.returncode == 1, result.stdout
    assert "test_b.py::test_fails was skipped" in result.stdout


@pytest.mark.parametrize("workers", [0, 2])
def test_a_missing_library_fails_the_run(tmp_path: Path, workers: int) -> None:
    files = {"conftest.py": MISSING_LIBRARY, "test_a.py": PASSING}
    result = _run(tmp_path, files, extras="fake", workers=workers)
    assert result.returncode == 1, result.stdout
    assert "no test of fake ran" in result.stdout


def test_a_directory_without_tests_fails_the_run(tmp_path: Path) -> None:
    result = _run(tmp_path, {"helpers.py": ""}, extras="fake")
    assert result.returncode == 1, result.stdout
    assert "no test of fake ran" in result.stdout


def test_without_the_variable_a_skip_is_a_skip(tmp_path: Path) -> None:
    files = {"conftest.py": MISSING_LIBRARY, "test_a.py": PASSING}
    result = _run(tmp_path, files, extras=None)
    assert result.returncode == 0, result.stdout


def test_an_unknown_name_is_a_usage_error(tmp_path: Path) -> None:
    result = _run(tmp_path, {"test_a.py": PASSING}, extras="fake,other")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr
    assert "'other'" in result.stderr


def test_ci_guards_every_directory_of_extras_tests() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    named = {
        name.strip()
        for value in re.findall(r"DLMKIT_TEST_EXTRAS: (\S+)", ci)
        for name in value.split(",")
    }
    directories = {
        path.name for path in (ROOT / "tests" / "extras").iterdir() if path.is_dir()
    }
    assert named == directories
