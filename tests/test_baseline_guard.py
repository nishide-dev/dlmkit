"""The strict mode of the baseline tests in the root conftest: with
``DLMKIT_BASELINE_STRICT=1``, a run fails unless every baseline test that
the manifest requires ran and passed: the integrity checks, the
comparison of every required case, and the tests elsewhere that the root
conftest names for one.

Each case copies the root conftest into a temporary tree with a manifest and
a stand-in ``tests/baseline/test_weighted_baseline.py``, and runs pytest there in
a new process. The stand-in's cases do not follow the manifest: the guard must
still require what the manifest lists.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
STAND_IN = """\
import os

import pytest


def _outcome(name: str) -> None:
    if os.environ.get("BASELINE_GUARD_SKIP") == name:
        pytest.skip("not run: the environment differs")
    assert os.environ.get("BASELINE_GUARD_FAIL") != name


def test_the_weighted_records_match_their_manifest() -> None:
    _outcome("records")


def test_every_case_has_a_weighted_record() -> None:
    _outcome("cases")


@pytest.mark.parametrize("case", CASES)
def test_the_outputs_match_the_weighted_baseline(case: str) -> None:
    _outcome(case)
"""
BATCHES_STAND_IN = """\
import os

import pytest


@pytest.mark.parametrize("form", ["dataset", "list"])
@pytest.mark.parametrize("model", ["llada", "transformer"])
def test_the_batches_reach_the_method_as_recorded(model: str, form: str) -> None:
    if os.environ.get("BASELINE_GUARD_SKIP") == f"{model}-{form}":
        pytest.skip("not run: the environment differs")
"""
TESTS = "tests/baseline/test_weighted_baseline.py::"
PASSING = "def test_passes() -> None:\n    pass\n"
COMPARISON = f"{TESTS}test_the_outputs_match_the_weighted_baseline"
BATCHES = (
    "tests/extras/accelerate/test_trainer.py"
    "::test_the_batches_reach_the_method_as_recorded"
)
BATCHES_CASE = "collator"
"""The case that the root conftest names the tests ``BATCHES`` for."""


def _run(
    tmp_path: Path,
    *,
    strict: str | None,
    tolerant: str | None = None,
    workers: int = 0,
    arguments: tuple[str, ...] = (),
    skip: str = "",
    fail: str = "",
    tested: tuple[str, ...] = ("one", "two"),
    listed: tuple[str, ...] | str | None = ("one", "two", "old"),
) -> subprocess.CompletedProcess[str]:
    """A run in a tree whose tests have the cases ``tested`` and whose manifest
    lists ``listed`` (or has that text; ``None`` for no manifest), of which
    "old" is retired."""
    tree = tmp_path / "tree"
    baseline = tree / "tests" / "baseline"
    baseline.mkdir(parents=True)
    shutil.copy(ROOT / "conftest.py", tree / "conftest.py")
    if isinstance(listed, tuple):
        manifest = {
            "parts": [{"name": "part-1", "cases": list(listed)}],
            "retired": [{"case": "old", "reason": "renamed", "replacement": "one"}],
        }
        listed = json.dumps(manifest)
    if listed is not None:
        (baseline / "weighted.json").write_text(listed)
    (baseline / "test_weighted_baseline.py").write_text(
        STAND_IN.replace("CASES", repr(list(tested)))
    )
    batches = tree / "tests" / "extras" / "accelerate" / "test_trainer.py"
    batches.parent.mkdir(parents=True)
    batches.write_text(BATCHES_STAND_IN)
    (tree / "tests" / "test_other.py").write_text(PASSING)
    # CI sets the variable for the tolerant goldens; the runs here do not inherit it.
    ours = ("DLMKIT_BASELINE_STRICT", "DLMKIT_GOLDEN_TOLERANT")
    environment = {k: v for k, v in os.environ.items() if k not in ours}
    environment.update(BASELINE_GUARD_SKIP=skip, BASELINE_GUARD_FAIL=fail)
    if strict is not None:
        environment["DLMKIT_BASELINE_STRICT"] = strict
    if tolerant is not None:
        environment["DLMKIT_GOLDEN_TOLERANT"] = tolerant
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
def test_a_strict_run_refuses_tolerant_goldens(tmp_path: Path, workers: int) -> None:
    result = _run(tmp_path, strict="1", tolerant="1", workers=workers)
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout
    assert "DLMKIT_GOLDEN_TOLERANT=1" in result.stderr
    assert "DLMKIT_BASELINE_STRICT=1" in result.stderr


@pytest.mark.parametrize(("strict", "tolerant"), [("1", "0"), ("0", "1"), (None, "1")])
def test_only_the_two_together_are_refused(
    tmp_path: Path, strict: str | None, tolerant: str
) -> None:
    result = _run(tmp_path, strict=strict, tolerant=tolerant)
    assert result.returncode == 0, result.stdout + result.stderr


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
    result = _run(tmp_path, strict="1", arguments=("-k", "test_the_outputs_match"))
    assert result.returncode == 1, result.stdout
    for name in (
        "test_the_weighted_records_match_their_manifest",
        "test_every_case_has_a_weighted_record",
    ):
        assert f"{TESTS}{name} did not pass" in result.stdout


@pytest.mark.parametrize(
    ("fail", "test"),
    [
        ("records", "test_the_weighted_records_match_their_manifest"),
        ("cases", "test_every_case_has_a_weighted_record"),
    ],
)
def test_a_failed_integrity_check_fails_a_strict_run(
    tmp_path: Path, fail: str, test: str
) -> None:
    result = _run(tmp_path, strict="1", fail=fail)
    assert result.returncode == 1, result.stdout
    assert f"{TESTS}{test} did not pass" in result.stdout


def test_the_manifest_decides_which_cases_are_required(tmp_path: Path) -> None:
    """The tests of the tree are the same; only the manifest's cases vary."""
    fewer = _run(tmp_path / "fewer", strict="1", skip="two", listed=("one",))
    assert fewer.returncode == 0, fewer.stdout
    more = _run(tmp_path / "more", strict="1", listed=("one", "two", "three"))
    assert more.returncode == 1, more.stdout
    assert f"{COMPARISON}[three] did not pass" in more.stdout
    assert f"{COMPARISON}[two] did not pass" not in more.stdout


@pytest.mark.parametrize("form", ["llada-dataset", "transformer-list"])
def test_a_strict_run_requires_the_tests_named_for_a_case(
    tmp_path: Path, form: str
) -> None:
    cases: Any = {
        "tested": ("one", BATCHES_CASE),
        "listed": ("one", BATCHES_CASE),
    }
    passed = _run(tmp_path / "passed", strict="1", **cases)
    assert passed.returncode == 0, passed.stdout
    skipped = _run(tmp_path / "skipped", strict="1", skip=form, **cases)
    assert skipped.returncode == 1, skipped.stdout
    assert f"{BATCHES}[{form}] was skipped" in skipped.stdout
    deselected = _run(
        tmp_path / "deselected",
        strict="1",
        arguments=(".", "--deselect", f"{BATCHES}[{form}]"),
        **cases,
    )
    assert deselected.returncode == 1, deselected.stdout
    assert f"{BATCHES}[{form}] did not pass" in deselected.stdout
    assert deselected.stdout.count(f"{BATCHES}[") == 1
    # Of a case that is not required, nothing is.
    other = _run(tmp_path / "other", strict="1", skip=form)
    assert other.returncode == 0, other.stdout


def test_the_tests_named_for_the_cases_are_required_here() -> None:
    """Of this repository's own manifest, and every case named is one of its."""
    spec = importlib.util.spec_from_file_location("root_conftest", ROOT / "conftest.py")
    assert spec is not None and spec.loader is not None
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = module.required_weighted_tests(module.BASELINE_DIRECTORY)
    evaluation = "tests/evaluation/test_evaluation.py::"
    assert {
        *(
            f"{BATCHES}[{model}-{form}]"
            for model in ("llada", "transformer")
            for form in ("dataset", "list")
        ),
        f"{evaluation}test_the_bound_evaluation_matches_the_baseline",
        f"{evaluation}test_the_bound_llada_evaluation_matches_the_baseline",
    } <= required
    others = {
        f"{TESTS}{test}_the_weighted_baseline[{case}]"
        for test, case in (
            ("test_the_step_form_matches", "transformer_mdlm_sampler"),
            ("test_the_step_form_matches", "llada_sampler"),
            ("test_the_step_form_matches", "llada_sampler_more"),
            ("test_the_checkpointed_losses_match", "llada_block"),
            ("test_the_checkpointed_losses_match", "nemotron_block"),
            ("test_the_checkpointed_losses_match", "nemotron_block_causal"),
            ("test_sedd_in_bd3lms_layout_matches", "sedd"),
            ("test_sedd_in_bd3lms_layout_matches", "sedd_sampler"),
            ("test_sedd_in_bd3lms_layout_matches", "sedd_bound"),
        )
    }
    assert others <= required
    manifest = json.loads((module.BASELINE_DIRECTORY / "weighted.json").read_text())
    assert set(module.WEIGHTED_COMPARISONS) <= set(module._required_cases(manifest))


@pytest.mark.parametrize(
    "listed",
    [None, "{", '{"parts": [], "retired": [], "comparisons": {}}'],
    ids=["missing", "unreadable", "comparisons"],
)
def test_a_strict_run_needs_a_valid_manifest(
    tmp_path: Path, listed: str | None
) -> None:
    result = _run(tmp_path, strict="1", listed=listed)
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr
    assert "weighted.json" in result.stderr


def test_another_value_is_a_usage_error(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="yes")
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr
