"""Every test that compares with recorded outputs says where its record
holds, with one of two markers:

- ``recorded_environment``: the record holds only in the environment it was
  made in. These are the comparisons with the baseline (the current classes,
  and every comparison of another code path that the baseline's manifest
  lists): they are bitwise, and they skip unless every item of the record's
  environment (library versions, torch's build, BLAS, CPU capability) is the
  same here. A run in another environment (the lowest declared dependencies,
  ``scripts/check_wheel.sh --lowest --tests``) deselects them instead of
  skipping them.
- ``recorded_across_versions``: the record is compared in any environment.
  These are the comparisons with the goldens of the earlier implementation
  (bitwise under the recorded torch release, within a measured tolerance
  under another) and with the recorded LLaDA samples (integer tokens, call
  counts and generator draws, compared exactly). The lower-bound run selects
  them, and fails if one of them is skipped.

The markers only select: a run that does not deselect them runs these tests
as before, and the strict baseline run still requires the baseline's. The
decorators are read from the source, so that the tests of the extras are
checked without importing their libraries."""

import ast
import json
import tomllib
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "tests" / "plain" / "baseline" / "baseline.json"
SCRIPT = ROOT / "scripts" / "check_wheel.sh"
ENVIRONMENT = "recorded_environment"
ACROSS_VERSIONS = "recorded_across_versions"

BASELINE_RECORDED = [
    "tests/plain/test_baseline.py::test_the_current_classes_match_the_baseline",
]
"""The comparisons with the baseline that the manifest's ``comparisons`` does
not list, by test function."""

ACROSS_VERSIONS_RECORDED = [
    "tests/plain/test_transformer_mdlm.py::test_the_golden_predictions",
    "tests/plain/test_transformer_mdlm.py::test_the_golden_losses",
    "tests/plain/test_transformer_mdlm.py::test_the_golden_samples",
    "tests/plain/test_llada_method.py::test_the_recorded_samples",
]
"""The comparisons with records that are compared in any environment, by
test function."""


def _manifest_comparisons() -> list[str]:
    manifest = json.loads(MANIFEST.read_text())
    retired = {entry.get("case") for entry in manifest["retired"]}
    return sorted(
        {
            node_id.split("[")[0]
            for case, node_ids in manifest["comparisons"].items()
            if case not in retired
            for node_id in node_ids
        }
    )


@cache
def _markers(path: str) -> dict[str, set[str]]:
    """The ``pytest.mark.<name>`` decorators of each test function in the
    module at ``path`` (relative to the repository's root)."""
    tree = ast.parse((ROOT / path).read_text())
    found: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names = set()
            for decorator in node.decorator_list:
                target = (
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                )
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr == "mark"
                ):
                    names.add(target.attr)
            found[node.name] = names
    return found


def _recorded_markers(test: str) -> set[str]:
    """The markers of the test function ``test`` that say where its record
    holds."""
    path, name = test.split("::")
    markers = _markers(path)
    assert name in markers, f"{test} is not a test function of {path}"
    return markers[name] & {ENVIRONMENT, ACROSS_VERSIONS}


def test_the_manifest_lists_comparisons() -> None:
    assert len(_manifest_comparisons()) > 0


@pytest.mark.parametrize("test", [*_manifest_comparisons(), *BASELINE_RECORDED])
def test_a_comparison_with_the_baseline_holds_only_in_its_environment(
    test: str,
) -> None:
    assert _recorded_markers(test) == {ENVIRONMENT}, (
        f"{test} must be marked {ENVIRONMENT} and not {ACROSS_VERSIONS}"
    )


@pytest.mark.parametrize("test", ACROSS_VERSIONS_RECORDED)
def test_a_comparison_made_in_any_environment_says_so(test: str) -> None:
    assert _recorded_markers(test) == {ACROSS_VERSIONS}, (
        f"{test} must be marked {ACROSS_VERSIONS} and not {ENVIRONMENT}"
    )


@pytest.mark.parametrize("marker", [ENVIRONMENT, ACROSS_VERSIONS])
def test_the_marker_is_registered(marker: str) -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        markers = tomllib.load(file)["tool"]["pytest"]["ini_options"]["markers"]
    assert any(entry.startswith(f"{marker}:") for entry in markers)


def test_the_lower_bound_run_deselects_only_the_environment_bound_records() -> None:
    script = SCRIPT.read_text()
    # One marker expression (`-m pytest` names the module, not markers).
    assert script.count(' -m "') == 1
    assert f' -m "not {ENVIRONMENT}"' in script
