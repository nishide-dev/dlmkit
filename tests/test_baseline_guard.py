"""The strict mode of the baseline comparisons in the root conftest: with
``DLMKIT_BASELINE_STRICT=1``, a run fails unless the comparison of every
required case ran and passed.

Each case copies the root conftest into a temporary tree with a stand-in
``tests/plain/test_baseline.py`` and record files, and runs pytest there in
a new process.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "0123456789ab" + "0" * 28
COMPARISONS = """\
import os

import pytest


@pytest.mark.parametrize("case", ["one", "two"])
def test_the_current_classes_match_the_baseline(case: str) -> None:
    if os.environ.get("BASELINE_GUARD_SKIP") == case:
        pytest.skip("not run: the environment differs")
    assert os.environ.get("BASELINE_GUARD_FAIL") != case
"""
PASSING = "def test_passes() -> None:\n    pass\n"


def _run(
    tmp_path: Path,
    *,
    strict: str | None,
    workers: int = 0,
    arguments: tuple[str, ...] = (),
    skip: str = "",
    fail: str = "",
) -> subprocess.CompletedProcess[str]:
    tree = tmp_path / "tree"
    baseline = tree / "tests" / "plain" / "baseline"
    baseline.mkdir(parents=True)
    shutil.copy(ROOT / "conftest.py", tree / "conftest.py")
    (baseline / "baseline.json").write_text(
        json.dumps({"commit": COMMIT, "retired_cases": ["old"]})
    )
    cases = {"one": {}, "two": {}, "old": {}}
    (baseline / f"{COMMIT[:12]}-1.json").write_text(json.dumps({"cases": cases}))
    (tree / "tests" / "plain" / "test_baseline.py").write_text(COMPARISONS)
    (tree / "tests" / "test_other.py").write_text(PASSING)
    environment = {k: v for k, v in os.environ.items() if k != "DLMKIT_BASELINE_STRICT"}
    environment.update(BASELINE_GUARD_SKIP=skip, BASELINE_GUARD_FAIL=fail)
    if strict is not None:
        environment["DLMKIT_BASELINE_STRICT"] = strict
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"]
    command += ["--rootdir", str(tree), "--basetemp", str(tmp_path / "basetemp")]
    command += ["-n", str(workers), *(arguments or (str(tree),))]
    return subprocess.run(
        command, cwd=tree, env=environment, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("workers", [0, 2])
def test_a_strict_run_of_every_required_comparison_passes(
    tmp_path: Path, workers: int
) -> None:
    result = _run(tmp_path, strict="1", workers=workers)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("workers", [0, 2])
def test_a_skipped_comparison_fails_a_strict_run(tmp_path: Path, workers: int) -> None:
    result = _run(tmp_path, strict="1", workers=workers, skip="two")
    assert result.returncode == 1, result.stdout
    assert "baseline comparison of two was skipped" in result.stdout


def test_a_skipped_comparison_passes_a_run_that_is_not_strict(
    tmp_path: Path,
) -> None:
    for strict in (None, "0"):
        result = _run(tmp_path / str(strict), strict=strict, skip="two")
        assert result.returncode == 0, result.stdout


def test_a_deselected_comparison_fails_a_strict_run(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", arguments=("-k", "not two"))
    assert result.returncode == 1, result.stdout
    assert "baseline comparison of two did not pass" in result.stdout


def test_a_strict_run_without_the_comparisons_fails(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", arguments=("tests/test_other.py",))
    assert result.returncode == 1, result.stdout
    assert "baseline comparison of one did not pass" in result.stdout


def test_a_failed_comparison_is_reported_as_not_passed(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", fail="one")
    assert result.returncode == 1, result.stdout
    assert "baseline comparison of one did not pass" in result.stdout
    assert "baseline comparison of two" not in result.stdout


def test_a_retired_case_is_not_required(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1")
    assert result.returncode == 0, result.stdout
    assert "old" not in result.stdout


def test_another_value_is_a_usage_error(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="yes")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr


def test_the_main_test_run_of_ci_is_strict() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    step = ci[
        ci.index("      - name: Pytest\n") : ci.index("      - name: Pytest, torchao")
    ]
    assert 'DLMKIT_BASELINE_STRICT: "1"' in step
