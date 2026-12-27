"""The comparisons of other code paths with the baseline, as the manifest
lists them (``comparisons`` in ``baseline.json``): the strict mode requires
each listed comparison of a required case to run and pass, so the list must
name real tests of listed cases."""

import ast
from pathlib import Path
from typing import Any

import pytest

from tests.plain.baseline import manifest, record

BASELINE = Path(record.__file__).resolve().parent
ROOT = BASELINE.parents[2]
MANIFEST = manifest.load(BASELINE)

BOUND_EVALUATION = "tests/evaluation/test_plain_evaluation.py::"


def test_the_listed_comparisons_are_well_formed() -> None:
    assert manifest.comparison_problems(MANIFEST) == []


BOUND_EVALUATION_COMPARISONS = {
    "evaluation": [BOUND_EVALUATION + "test_the_bound_evaluation_matches_the_baseline"],
    "llada_evaluation": [
        BOUND_EVALUATION + "test_the_bound_llada_evaluation_matches_the_baseline"
    ],
}


def test_the_bound_comparisons_are_listed() -> None:
    """What the evaluations' tests give for the models bound to their methods;
    the other comparisons with the baseline are those of its second record
    set (``WEIGHTED_COMPARISONS`` in the root ``conftest.py``)."""
    assert MANIFEST["comparisons"] == BOUND_EVALUATION_COMPARISONS


def _functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


def test_each_listed_comparison_is_a_test_function() -> None:
    for node_ids in MANIFEST["comparisons"].values():
        for node_id in node_ids:
            path, _, name = node_id.partition("::")
            assert name.split("[")[0] in _functions(ROOT / path), node_id


def _manifest(comparisons: Any) -> dict[str, Any]:
    return {
        "commit": "0" * 40,
        "parts": [{"name": "p-1", "cases": ["one", "two"]}],
        "retired": [],
        "comparisons": comparisons,
    }


@pytest.mark.parametrize(
    ("comparisons", "problem"),
    [
        ([], "must map cases to lists of node ids"),
        ({"one": "tests/a.py::test_a"}, "must map cases to lists of node ids"),
        ({"three": ["tests/a.py::test_a"]}, "three: not a listed case"),
        ({"one": ["a.py::test_a"]}, "not a test under tests/"),
        ({"one": ["tests/a.py"]}, "not a test under tests/"),
        (
            {"one": ["tests/a.py::test_a"], "two": ["tests/a.py::test_a"]},
            "listed more than once",
        ),
        (
            {"one": ["tests/plain/test_baseline.py::test_x"]},
            "the baseline's own tests are required already",
        ),
    ],
)
def test_malformed_comparisons_are_reported(comparisons: Any, problem: str) -> None:
    problems = manifest.comparison_problems(_manifest(comparisons))
    assert any(problem in item for item in problems), problems


def test_a_manifest_without_comparisons_has_no_problem() -> None:
    plain = _manifest({})
    del plain["comparisons"]
    assert manifest.comparison_problems(plain) == []
