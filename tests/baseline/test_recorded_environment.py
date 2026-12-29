"""The bitwise comparisons of the models with outputs recorded in one
environment carry the marker ``recorded_environment``, so that a run in another
environment (the lowest declared dependencies, ``scripts/check_wheel.sh --lowest
--tests``) deselects them instead of skipping them: the comparisons of the
publisher-named models, of the batches that the trainer passes on and of the
evaluation records with the baseline, and the comparisons of the publisher-named
FLUNG and Nemotron-Labs-Sigma networks, and of their samplers on the bound
models, with the outputs recorded from their publishers' code. They skip unless
every item of the record's environment is the same here.

Twenty-two other comparisons of the models with records are listed here as
not carrying the marker: those with the goldens of the earlier
implementation and with the recorded LLaDA samples. They compare in any
environment, and the lower-bound run is meant to run them.

The checks cover the explicit lists of this module only: they do not discover a
new comparison with records elsewhere, and other comparisons with goldens in the
repository carry no marker. The marker only selects: a run that does not
deselect it runs these tests as before, and the strict baseline run still
requires them. The decorators are read from the source, so that the tests of the
extras are checked without importing their libraries."""

import ast
import tomllib
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MARKER = "recorded_environment"

RECORDED = [
    "tests/models/ports/test_8b_validation.py"
    "::test_every_item_passes_on_the_publishers_tiny_record",
    "tests/models/ports/test_8b_validation.py"
    "::test_a_changed_weight_fails_the_comparison",
    "tests/methods/test_flung_method.py::test_the_tokens_and_calls_are_the_publishers",
    "tests/evaluation/test_evaluation.py"
    "::test_the_bound_evaluation_matches_the_baseline",
    "tests/evaluation/test_evaluation.py"
    "::test_the_bound_llada_evaluation_matches_the_baseline",
    "tests/baseline/test_weighted_baseline.py"
    "::test_the_outputs_match_the_weighted_baseline",
    "tests/baseline/test_weighted_baseline.py"
    "::test_the_step_form_matches_the_weighted_baseline",
    "tests/baseline/test_weighted_baseline.py"
    "::test_the_checkpointed_losses_match_the_weighted_baseline",
    "tests/baseline/test_weighted_baseline.py"
    "::test_sedd_in_bd3lms_layout_matches_the_weighted_baseline",
    "tests/extras/accelerate/test_trainer.py"
    "::test_the_batches_reach_the_method_as_recorded",
    "tests/models/test_flung_generate.py"
    "::test_the_tokens_are_those_recorded_from_the_publishers_routine",
    "tests/models/test_flung_network.py"
    "::test_the_calls_give_the_publishers_values_and_layouts",
    "tests/models/test_sigma_network.py"
    "::test_the_calls_give_the_publishers_values_and_layouts",
    "tests/methods/test_sigma_method.py::test_the_generation_gives_the_publishers_bits",
]
"""The marked comparisons, by test function: those with the baseline (its cases,
the cases computed by other paths, the batches that the trainer passes on, the
evaluation records), and those of the
publisher-named FLUNG and Nemotron-Labs-Sigma networks, of their samplers on
the bound models, and of the tool of their published comparisons on tiny
checkpoints, with the outputs recorded from their publishers' code."""

COMPARED_IN_ANY_ENVIRONMENT = [
    "tests/methods/test_transformer_mdlm.py::test_the_golden_predictions",
    "tests/methods/test_transformer_mdlm.py::test_the_golden_losses",
    "tests/methods/test_transformer_mdlm.py::test_the_golden_samples",
    "tests/methods/test_llada_method.py::test_the_recorded_samples",
    "tests/models/test_mdlm_network.py::test_the_golden_network_outputs",
    "tests/methods/test_mdlm_method.py::test_the_golden_predictions",
    "tests/methods/test_mdlm_method.py::test_the_golden_losses",
    "tests/methods/test_mdlm_method.py::test_the_golden_samples",
    "tests/methods/test_d3pm_method.py::test_the_golden_predictions",
    "tests/methods/test_d3pm_method.py::test_the_golden_losses",
    "tests/methods/test_d3pm_method.py::test_the_golden_samples",
    "tests/methods/test_elf_method.py::test_the_golden_predictions",
    "tests/methods/test_elf_method.py::test_the_golden_representation",
    "tests/methods/test_elf_method.py::test_the_golden_losses",
    "tests/methods/test_elf_method.py::test_the_golden_samples",
    "tests/methods/test_embedding_diffusion_method.py::test_the_golden_predictions",
    "tests/methods/test_embedding_diffusion_method.py::test_the_golden_representation",
    "tests/methods/test_embedding_diffusion_method.py::test_the_golden_losses",
    "tests/methods/test_embedding_diffusion_method.py::test_the_golden_samples",
    "tests/methods/test_sedd_method.py::test_the_golden_predictions",
    "tests/methods/test_sedd_method.py::test_the_golden_losses",
    "tests/methods/test_sedd_method.py::test_the_golden_samples",
]
"""The comparisons with records that the lower-bound run selects, by test
function. They pass at the declared lower bounds and at the locked versions;
the marker on one of them would deselect it there without a failure."""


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


def _markers_of(test: str) -> set[str]:
    path, name = test.split("::")
    markers = _markers(path)
    assert name in markers, f"{test} is not a test function of {path}"
    return markers[name]


@pytest.mark.parametrize("test", RECORDED)
def test_a_comparison_with_records_carries_the_marker(test: str) -> None:
    assert MARKER in _markers_of(test), f"{test} is not marked {MARKER}"


@pytest.mark.parametrize("test", COMPARED_IN_ANY_ENVIRONMENT)
def test_a_comparison_made_in_any_environment_is_not_deselected(test: str) -> None:
    # The marker would deselect it in the lower-bound run, where it passes,
    # so that a later edit would stop checking it there without a failure.
    assert MARKER not in _markers_of(test), (
        f"{test} is marked {MARKER}, which deselects it in the lower-bound run"
    )


def test_the_marker_is_registered() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        markers = tomllib.load(file)["tool"]["pytest"]["ini_options"]["markers"]
    assert any(entry.startswith(f"{MARKER}:") for entry in markers)
