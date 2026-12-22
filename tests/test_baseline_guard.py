"""The strict mode of the baseline tests in the root conftest: with
``DLMKIT_BASELINE_STRICT=1``, a run fails unless every baseline test that
the manifest requires ran and passed: the integrity checks and the
comparison of every required case.

Each case copies the root conftest into a temporary tree with a manifest,
record files and a stand-in ``tests/plain/test_baseline.py``, and runs
pytest there in a new process. The stand-in takes its parts and cases from
the record files, as a test that trusted them would: the guard must still
require what the manifest lists.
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
PART = f"{COMMIT[:12]}-1"
STAND_IN = """\
import json
import os
from pathlib import Path

import pytest

BASELINE = Path(__file__).parent / "baseline"
PARTS = sorted(path.stem for path in BASELINE.glob("*-*.json"))
CASES = sorted(
    case
    for part in PARTS
    for case in json.loads((BASELINE / f"{part}.json").read_text())["cases"]
    if case != "old"
)


def _outcome(name: str) -> None:
    if os.environ.get("BASELINE_GUARD_SKIP") == name:
        pytest.skip("not run: the environment differs")
    assert os.environ.get("BASELINE_GUARD_FAIL") != name


def test_the_record_parts_match_the_manifest() -> None:
    _outcome("parts")


def test_retirements_are_justified() -> None:
    _outcome("retirements")


def test_every_case_is_recorded_once_and_compared_unless_retired() -> None:
    _outcome("cases")


@pytest.mark.parametrize("part", PARTS)
def test_a_record_file_names_its_commit_and_tensors(part: str) -> None:
    _outcome(part)


@pytest.mark.parametrize("part", PARTS)
def test_a_record_file_holds_the_environment(part: str) -> None:
    _outcome(part)


@pytest.mark.parametrize("case", CASES)
def test_the_procedure_of_a_case_is_the_recorded_one(case: str) -> None:
    _outcome("procedure-" + case)


@pytest.mark.parametrize("case", CASES)
def test_the_current_classes_match_the_baseline(case: str) -> None:
    _outcome(case)
"""
PASSING = "def test_passes() -> None:\n    pass\n"
COMPARISON = "tests/plain/test_baseline.py::test_the_current_classes_match_the_baseline"


def _run(
    tmp_path: Path,
    *,
    strict: str | None,
    workers: int = 0,
    arguments: tuple[str, ...] = (),
    skip: str = "",
    fail: str = "",
    recorded: tuple[str, ...] = ("one", "two", "old"),
    part_file: bool = True,
) -> subprocess.CompletedProcess[str]:
    tree = tmp_path / "tree"
    baseline = tree / "tests" / "plain" / "baseline"
    baseline.mkdir(parents=True)
    shutil.copy(ROOT / "conftest.py", tree / "conftest.py")
    manifest = {
        "commit": COMMIT,
        "parts": [
            {
                "name": PART,
                "json_sha256": "",
                "tensors_sha256": "",
                "cases": ["one", "two", "old"],
            }
        ],
        "retired": [{"case": "old", "reason": "renamed", "replacement": "one"}],
    }
    (baseline / "baseline.json").write_text(json.dumps(manifest))
    if part_file:
        content = {"cases": {key: {} for key in recorded}}
        (baseline / f"{PART}.json").write_text(json.dumps(content))
    (tree / "tests" / "plain" / "test_baseline.py").write_text(STAND_IN)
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
    assert f"{COMPARISON}[two] was skipped" in result.stdout


def test_a_skipped_comparison_passes_a_run_that_is_not_strict(
    tmp_path: Path,
) -> None:
    for strict in (None, "0"):
        result = _run(tmp_path / str(strict), strict=strict, skip="two")
        assert result.returncode == 0, result.stdout


def test_a_deselected_comparison_fails_a_strict_run(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", arguments=("-k", "not two"))
    assert result.returncode == 1, result.stdout
    assert f"{COMPARISON}[two] did not pass" in result.stdout


def test_a_strict_run_without_the_comparisons_fails(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", arguments=("tests/test_other.py",))
    assert result.returncode == 1, result.stdout
    assert f"{COMPARISON}[one] did not pass" in result.stdout


def test_a_failed_comparison_is_reported_as_not_passed(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", fail="one")
    assert result.returncode == 1, result.stdout
    assert f"{COMPARISON}[one] did not pass" in result.stdout
    assert f"{COMPARISON}[two]" not in result.stdout


def test_a_retired_case_is_not_required(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1")
    assert result.returncode == 0, result.stdout
    assert "[old]" not in result.stdout


def test_a_strict_run_of_the_comparisons_alone_fails(tmp_path: Path) -> None:
    """Selecting only the comparisons leaves out the integrity checks."""
    result = _run(tmp_path, strict="1", arguments=("-k", "match_the_baseline"))
    assert result.returncode == 1, result.stdout
    for name in (
        "test_the_record_parts_match_the_manifest",
        "test_retirements_are_justified",
        "test_every_case_is_recorded_once_and_compared_unless_retired",
        f"test_a_record_file_names_its_commit_and_tensors[{PART}]",
        "test_the_procedure_of_a_case_is_the_recorded_one[two]",
    ):
        assert f"{name} did not pass" in result.stdout


def test_a_failed_integrity_check_fails_a_strict_run(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", fail="procedure-two")
    assert result.returncode == 1, result.stdout
    assert "test_the_procedure_of_a_case_is_the_recorded_one[two] did not pass" in (
        result.stdout
    )


def test_a_missing_record_part_fails_a_strict_run(tmp_path: Path) -> None:
    """The stand-in then has no part and no case to test; the manifest still
    requires them."""
    result = _run(tmp_path, strict="1", part_file=False)
    assert result.returncode == 1, result.stdout
    assert f"test_a_record_file_names_its_commit_and_tensors[{PART}] did not pass" in (
        result.stdout
    )
    assert f"{COMPARISON}[one] did not pass" in result.stdout


def test_a_case_removed_from_a_record_fails_a_strict_run(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", recorded=("one", "old"))
    assert result.returncode == 1, result.stdout
    assert f"{COMPARISON}[two] did not pass" in result.stdout


def test_another_value_is_a_usage_error(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="yes")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr


def test_the_main_test_run_of_ci_is_strict() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    step = ci[
        ci.index("      - name: Pytest\n") : ci.index("      - name: Pytest, torchao")
    ]
    assert 'DLMKIT_BASELINE_STRICT: "1"' in step
