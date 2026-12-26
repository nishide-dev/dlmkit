"""The strict mode of the baseline tests in the root conftest: with
``DLMKIT_BASELINE_STRICT=1``, a run fails unless every baseline test that
the manifest requires ran and passed: the integrity checks and the
comparison of every required case.

Each case copies the root conftest into a temporary tree with a manifest,
record files and a stand-in ``tests/plain/test_baseline.py``, and runs
pytest there in a new process. The stand-in takes its parts and cases from
the record files, as a test that trusted them would: the guard must still
require what the manifest lists. The second record set is stood in for by its
manifest and a ``tests/plain/test_weighted_baseline.py``.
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
WEIGHTED_STAND_IN = """\
import os

import pytest


def test_the_weighted_records_match_their_manifest() -> None:
    pass


def test_every_case_has_a_weighted_record() -> None:
    pass


@pytest.mark.parametrize("case", ["one", "three"])
def test_the_outputs_match_the_weighted_baseline(case: str) -> None:
    if os.environ.get("BASELINE_GUARD_SKIP") == "weighted-" + case:
        pytest.skip("not run: the environment differs")
"""
WEIGHTED = "tests/plain/test_weighted_baseline.py::"
PASSING = "def test_passes() -> None:\n    pass\n"
COMPARISON = "tests/plain/test_baseline.py::test_the_current_classes_match_the_baseline"


def write_weighted(tree: Path, cases: tuple[str, ...] = ("one", "three")) -> None:
    """The second record set of a tree: a manifest that lists ``cases``, and its
    tests, whose cases are always "one" and "three"."""
    manifest = {"parts": [{"name": "w-1", "cases": list(cases)}], "retired": []}
    plain = tree / "tests" / "plain"
    (plain / "baseline" / "weighted.json").write_text(json.dumps(manifest))
    (plain / "test_weighted_baseline.py").write_text(WEIGHTED_STAND_IN)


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
    weighted: tuple[str, ...] | str | None = ("one", "three"),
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
    if isinstance(weighted, str):
        (baseline / "weighted.json").write_text(weighted)
    elif weighted is not None:
        write_weighted(tree, weighted)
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


def test_the_second_record_set_is_required_too(tmp_path: Path) -> None:
    outputs = f"{WEIGHTED}test_the_outputs_match_the_weighted_baseline"
    skipped = _run(tmp_path / "skipped", strict="1", skip="weighted-three")
    assert skipped.returncode == 1, skipped.stdout
    assert f"{outputs}[three] was skipped" in skipped.stdout
    alone = _run(
        tmp_path / "alone", strict="1", arguments=("tests/plain/test_baseline.py",)
    )
    assert alone.returncode == 1, alone.stdout
    for test in (
        f"{WEIGHTED}test_the_weighted_records_match_their_manifest",
        f"{WEIGHTED}test_every_case_has_a_weighted_record",
        f"{outputs}[one]",
        f"{outputs}[three]",
    ):
        assert f"{test} did not pass" in alone.stdout


def test_the_second_manifest_decides_which_cases_are_required(tmp_path: Path) -> None:
    """The tests of the tree are the same; only the manifest's cases vary."""
    outputs = f"{WEIGHTED}test_the_outputs_match_the_weighted_baseline"
    fewer = _run(
        tmp_path / "fewer", strict="1", skip="weighted-three", weighted=("one",)
    )
    assert fewer.returncode == 0, fewer.stdout
    more = _run(tmp_path / "more", strict="1", weighted=("one", "three", "four"))
    assert more.returncode == 1, more.stdout
    assert f"{outputs}[four] did not pass" in more.stdout
    assert f"{outputs}[three] did not pass" not in more.stdout


@pytest.mark.parametrize(
    "weighted",
    [None, "{", '{"parts": [], "retired": [], "comparisons": {}}'],
    ids=["missing", "unreadable", "comparisons"],
)
def test_a_strict_run_needs_a_valid_manifest_of_the_second_record_set(
    tmp_path: Path, weighted: str | None
) -> None:
    result = _run(tmp_path, strict="1", weighted=weighted)
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr
    assert "weighted.json" in result.stderr


def test_another_value_is_a_usage_error(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="yes")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr


def test_the_main_test_run_of_ci_is_strict() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    step = ci[
        ci.index("      - name: Pytest\n") : ci.index("      - name: Pytest, torchao")
    ]
    assert 'DLMKIT_BASELINE_STRICT: "1"' in step
