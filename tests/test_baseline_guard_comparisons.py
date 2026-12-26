"""The strict mode of the baseline also requires the comparisons of other
code paths that the manifest lists under ``comparisons``: with
``DLMKIT_BASELINE_STRICT=1``, a run fails unless each listed comparison of
a required case ran and passed; one of a retired case is not required.

Each case copies the root conftest into a temporary tree with a manifest, a
stand-in ``tests/plain/test_baseline.py`` whose tests all pass, and a
stand-in comparison of another path, and runs pytest there in a new
process (as ``tests/test_baseline_guard.py`` does for the baseline's own
tests).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_baseline_guard import write_weighted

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
    write_weighted(tree)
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


@pytest.mark.parametrize("value", [[], {"one": "not a list"}])
def test_the_required_set_reads_only_lists_of_node_ids(value: object) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("root_conftest", ROOT / "conftest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = {
        "commit": COMMIT,
        "parts": [{"name": PART, "cases": ["one"]}],
        "retired": [],
        "comparisons": value,
    }
    with pytest.raises(ValueError, match="comparisons"):
        module.required_comparisons(manifest)
