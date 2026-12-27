"""The strict mode of the baseline also requires the comparisons of other
code paths that the manifest lists under ``comparisons``: with
``DLMKIT_BASELINE_STRICT=1``, a run fails unless each listed comparison of
a required case ran and passed; one of a retired case is not required. So it
does for the comparisons with the second record set that the root conftest names
itself.

Each case copies the root conftest into a temporary tree with a manifest, a
stand-in ``tests/plain/test_baseline.py`` whose tests all pass, and a
stand-in comparison of another path, and runs pytest there in a new
process (as ``tests/test_baseline_guard.py`` does for the baseline's own
tests).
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

from tests.test_baseline_guard import write_weighted

WEIGHTED_CASE = "collator"
"""The case of the second record set with comparisons elsewhere."""
ROOT = Path(__file__).resolve().parents[1]
COMMIT = "0123456789ab" + "0" * 28
PART = f"{COMMIT[:12]}-1"
BASELINE_STAND_IN = f"""\
import pytest

PARTS = [{PART!r}]
CASES = ["one", "two"]


def test_the_record_parts_match_the_manifest() -> None:
    pass


def test_retirements_are_justified() -> None:
    pass


def test_every_case_is_recorded_once_and_compared_unless_retired() -> None:
    pass


@pytest.mark.parametrize("part", PARTS)
def test_a_record_file_names_its_commit_and_tensors(part: str) -> None:
    pass


@pytest.mark.parametrize("part", PARTS)
def test_a_record_file_holds_the_environment(part: str) -> None:
    pass


@pytest.mark.parametrize("case", CASES)
def test_the_procedure_of_a_case_is_the_recorded_one(case: str) -> None:
    pass


@pytest.mark.parametrize("case", CASES)
def test_the_current_classes_match_the_baseline(case: str) -> None:
    pass
"""
PATH_STAND_IN = """\
import os

import pytest


@pytest.mark.parametrize("form", ["loop", "step"])
def test_the_new_path_matches(form: str) -> None:
    if os.environ.get("COMPARISON_SKIP") == form:
        pytest.skip("not run: the environment differs")


def test_the_retired_path_matches() -> None:
    pytest.skip("not run")
"""
BATCHES_STAND_IN = """\
import os

import pytest


@pytest.mark.parametrize("form", ["dataset", "list"])
@pytest.mark.parametrize("model", ["llada", "transformer"])
def test_the_batches_reach_the_method_as_recorded(model: str, form: str) -> None:
    if os.environ.get("COMPARISON_SKIP") == f"{model}-{form}":
        pytest.skip("not run: the environment differs")
"""
BATCHES = (
    "tests/extras/accelerate/test_plain_trainer.py"
    "::test_the_batches_reach_the_method_as_recorded"
)
NEW_PATH = "tests/plain/test_new_path.py::test_the_new_path_matches"
COMPARISONS = {
    "one": [f"{NEW_PATH}[loop]", f"{NEW_PATH}[step]"],
    "old": ["tests/plain/test_new_path.py::test_the_retired_path_matches"],
}


def _run(
    tmp_path: Path,
    *,
    strict: str,
    arguments: tuple[str, ...] = (),
    skip: str = "",
    weighted: tuple[str, ...] = ("one", "three"),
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
        "comparisons": COMPARISONS,
    }
    (baseline / "baseline.json").write_text(json.dumps(manifest))
    (tree / "tests" / "plain" / "test_baseline.py").write_text(BASELINE_STAND_IN)
    (tree / "tests" / "plain" / "test_new_path.py").write_text(PATH_STAND_IN)
    write_weighted(tree, weighted)
    outputs = tree / "tests" / "plain" / "test_weighted_baseline.py"
    outputs.write_text(
        outputs.read_text().replace('["one", "three"]', json.dumps(weighted))
    )
    batches = tree / "tests" / "extras" / "accelerate" / "test_plain_trainer.py"
    batches.parent.mkdir(parents=True)
    batches.write_text(BATCHES_STAND_IN)
    environment = {k: v for k, v in os.environ.items() if k != "DLMKIT_BASELINE_STRICT"}
    environment.update(COMPARISON_SKIP=skip, DLMKIT_BASELINE_STRICT=strict)
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"]
    command += ["--rootdir", str(tree), "--basetemp", str(tmp_path / "basetemp")]
    command += ["-n", "0", *(arguments or (str(tree),))]
    return subprocess.run(
        command, cwd=tree, env=environment, capture_output=True, text=True, check=False
    )


def test_a_strict_run_of_every_listed_comparison_passes(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1")
    assert result.returncode == 0, result.stdout
    # The comparison of a retired case is not required.
    assert "test_the_retired_path_matches" not in result.stdout.split("short test")[0]


def test_a_skipped_listed_comparison_fails_a_strict_run(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", skip="step")
    assert result.returncode == 1, result.stdout
    assert f"{NEW_PATH}[step] was skipped" in result.stdout


def test_a_deselected_listed_comparison_fails_a_strict_run(tmp_path: Path) -> None:
    result = _run(tmp_path, strict="1", arguments=("-k", "not loop"))
    assert result.returncode == 1, result.stdout
    assert f"{NEW_PATH}[loop] did not pass" in result.stdout


def test_a_skipped_listed_comparison_passes_a_run_that_is_not_strict(
    tmp_path: Path,
) -> None:
    result = _run(tmp_path, strict="0", skip="step")
    assert result.returncode == 0, result.stdout


def _root_conftest() -> Any:
    spec = importlib.util.spec_from_file_location("root_conftest", ROOT / "conftest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("form", ["llada-dataset", "transformer-list"])
def test_a_strict_run_requires_the_batches_of_the_second_record_set(
    tmp_path: Path, form: str
) -> None:
    cases = ("one", "three", WEIGHTED_CASE)
    passed = _run(tmp_path / "passed", strict="1", weighted=cases)
    assert passed.returncode == 0, passed.stdout
    skipped = _run(tmp_path / "skipped", strict="1", skip=form, weighted=cases)
    assert skipped.returncode == 1, skipped.stdout
    assert f"{BATCHES}[{form}] was skipped" in skipped.stdout
    deselected = _run(
        tmp_path / "deselected",
        strict="1",
        arguments=(".", "--deselect", f"{BATCHES}[{form}]"),
        weighted=cases,
    )
    assert deselected.returncode == 1, deselected.stdout
    assert f"{BATCHES}[{form}] did not pass" in deselected.stdout
    assert deselected.stdout.count(f"{BATCHES}[") == 1
    # As for the first manifest: of a case that is not required, nothing is.
    other = _run(tmp_path / "other", strict="1", skip=form)
    assert other.returncode == 0, other.stdout


def test_the_second_record_sets_comparisons_are_required_here() -> None:
    """Of this repository's own manifest, and every case named is one of its."""
    module = _root_conftest()
    required = module.required_weighted_tests(module.BASELINE_DIRECTORY)
    assert {
        f"{BATCHES}[{model}-{form}]"
        for model in ("llada", "transformer")
        for form in ("dataset", "list")
    } <= required
    weighted = "tests/plain/test_weighted_baseline.py::"
    others = {
        f"{weighted}{test}_the_weighted_baseline[{case}]"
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


@pytest.mark.parametrize("value", [[], {"one": "not a list"}])
def test_the_required_set_reads_only_lists_of_node_ids(value: object) -> None:
    manifest = {
        "commit": COMMIT,
        "parts": [{"name": PART, "cases": ["one"]}],
        "retired": [],
        "comparisons": value,
    }
    with pytest.raises(ValueError, match="comparisons"):
        _root_conftest().required_comparisons(manifest)
