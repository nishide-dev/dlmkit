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

BOUND_MDLM = "tests/plain/test_transformer_mdlm.py::"
BOUND_PUBLISHED_MDLM = "tests/plain/test_mdlm_method.py::"
BOUND_BD3LM = "tests/plain/test_bd3lm_method.py::"
BOUND_LLADA = "tests/plain/test_llada_method.py::"
BOUND_DIFFUSION_GEMMA = "tests/plain/test_diffusion_gemma_method.py::"
BOUND_NEMOTRON = "tests/plain/test_nemotron_method.py::"
BOUND_DREAM = "tests/plain/test_dream_method.py::"
BOUND_FLUNG = "tests/plain/test_flung_method.py::"
BOUND_BLOCK = "tests/plain/test_block_diffusion_method.py::"
BOUND_SIGMA = "tests/plain/test_sigma_method.py::"
BOUND_D3PM = "tests/plain/test_d3pm_method.py::"
BOUND_ELF = "tests/plain/test_elf_method.py::"
BOUND_EMBEDDING_FLOW = "tests/plain/test_embedding_flow_method.py::"
BOUND_GAUSSIAN = "tests/plain/test_embedding_diffusion_method.py::"
BOUND_SEDD = "tests/plain/test_sedd_method.py::"
BOUND_UDLM_DUO = "tests/plain/test_udlm_duo_method.py::"
BOUND_EVALUATION = "tests/evaluation/test_plain_evaluation.py::"
PLAIN_TRAINER = "tests/extras/accelerate/test_plain_trainer.py::"
PLAIN_MODULE = "tests/extras/lightning/test_plain_module.py::"


def test_the_listed_comparisons_are_well_formed() -> None:
    assert manifest.comparison_problems(MANIFEST) == []


BOUND_MDLM_COMPARISONS = {
    "transformer_mdlm": [
        BOUND_MDLM + "test_the_bound_prediction_loss_and_gradients_match_the_baseline"
    ],
    "transformer_mdlm_sampler": [
        BOUND_MDLM + "test_the_bound_samples_match_the_baseline[loop]",
        BOUND_MDLM + "test_the_bound_samples_match_the_baseline[step]",
    ],
}
BOUND_PUBLISHED_MDLM_COMPARISONS = {
    "ddit_mdlm": [
        BOUND_PUBLISHED_MDLM
        + "test_the_bound_predictions_losses_and_gradients_match_the_baseline"
    ],
    "ddit_mdlm_sampler": [
        BOUND_PUBLISHED_MDLM + "test_the_bound_samples_match_the_baseline"
    ],
}
BOUND_BD3LM_COMPARISONS = {
    case: [BOUND_BD3LM + f"test_the_bound_{what}_the_baseline"]
    for case, what in (
        ("bd3lm", "predictions_losses_and_gradients_match"),
        ("bd3lm_sampler", "samples_match"),
        ("bd3lm_bound", "likelihood_matches"),
    )
}
BOUND_LLADA_COMPARISONS = {
    "llada": [
        BOUND_LLADA + "test_the_bound_predictions_loss_and_gradients_match_the_baseline"
    ],
    "llada_sampler": [
        BOUND_LLADA + "test_the_bound_samples_match_the_baseline[loop]",
        BOUND_LLADA + "test_the_bound_samples_match_the_baseline[step]",
    ],
    "llada_sampler_more": [
        BOUND_LLADA
        + "test_the_bound_samples_with_the_defaults_and_guidance_match_the_baseline"
        + f"[{form}]"
        for form in ("loop", "step")
    ],
}
BOUND_DIFFUSION_GEMMA_COMPARISONS = {
    case: [
        BOUND_DIFFUSION_GEMMA + f"test_the_bound_wrapper_matches_the_baseline[{case}]"
    ]
    for case in ("diffusion_gemma", "diffusion_gemma_sampler")
}
BOUND_DREAM_COMPARISONS = {
    "dream": [
        BOUND_DREAM + "test_the_bound_predictions_loss_and_gradients_match_the_baseline"
    ],
    "dream_unshifted": [
        BOUND_DREAM
        + "test_the_bound_unshifted_predictions_and_cache_match_the_baseline"
    ],
    "dream_sampler": [BOUND_DREAM + "test_the_bound_samples_match_the_baseline[loop]"],
    "dream_sampler_step": [
        BOUND_DREAM + "test_the_bound_samples_match_the_baseline[step]"
    ],
}

BOUND_NEMOTRON_COMPARISONS = {
    "nemotron": [
        BOUND_NEMOTRON
        + "test_the_bound_predictions_loss_and_gradients_match_the_baseline"
    ],
    "nemotron_sampler": [BOUND_NEMOTRON + "test_the_bound_samples_match_the_baseline"],
}

BOUND_BLOCK_COMPARISONS = {
    **{
        case: [
            BOUND_BLOCK
            + "test_the_bound_predictions_losses_and_gradients_match_the_baseline"
            + f"[{family}-{form}]"
            for form in ("checkpointed", "direct")
        ]
        for case, family in (
            ("llada_block", "llada"),
            ("nemotron_block", "nemotron"),
            ("nemotron_block_causal", "nemotron_causal"),
        )
    },
    **{
        f"{family}_block_{kind}": [BOUND_BLOCK + f"{test}[{family}]"]
        for family in ("llada", "nemotron")
        for kind, test in (
            ("sampler", "test_the_bound_samples_match_the_baseline"),
            ("bound", "test_the_bound_likelihood_matches_the_baseline"),
        )
    },
}

BOUND_FLUNG_COMPARISONS = {
    "flung": [BOUND_FLUNG + "test_the_bound_predictions_match_the_baseline"],
    "flung_sampler": [BOUND_FLUNG + "test_the_bound_samples_match_the_baseline"],
}

BOUND_SIGMA_COMPARISONS = {
    case: [BOUND_SIGMA + f"test_the_bound_procedures_match_the_baseline[{case}]"]
    for case in ("sigma", "sigma_sampler")
}

BOUND_D3PM_COMPARISONS = {
    f"d3pm_{graph}{kind}": [BOUND_D3PM + test.format(graph)]
    for graph in ("absorbing", "uniform")
    for kind, test in (
        ("", "test_the_bound_{}_outputs_match_the_baseline"),
        ("_sampler", "test_the_bound_{}_samples_match_the_baseline"),
        ("_bound", "test_the_bound_likelihood_matches_the_baseline[{}]"),
    )
}

BOUND_ELF_COMPARISONS = {
    "elf": [
        BOUND_ELF + "test_the_bound_predictions_losses_and_gradients_match_the_baseline"
    ],
    "elf_sampler": [BOUND_ELF + "test_the_bound_samples_match_the_baseline"],
}

BOUND_EMBEDDING_FLOW_COMPARISONS = {
    "embedding_flow": [
        BOUND_EMBEDDING_FLOW
        + "test_the_bound_predictions_losses_and_gradients_match_the_baseline"
    ],
    "embedding_flow_sampler": [
        BOUND_EMBEDDING_FLOW + "test_the_bound_samples_match_the_baseline"
    ],
}

BOUND_GAUSSIAN_COMPARISONS = {
    **{
        f"gaussian_{prediction}": [
            BOUND_GAUSSIAN + f"test_the_bound_{prediction}_outputs_match_the_baseline"
        ]
        for prediction in ("velocity", "x0")
    },
    **{
        f"gaussian_{prediction}_sampler": [
            BOUND_GAUSSIAN + f"test_the_bound_samples_match_the_baseline[{prediction}]"
        ]
        for prediction in ("velocity", "x0")
    },
}

BOUND_SEDD_COMPARISONS = {
    f"{case}{kind}": [
        BOUND_SEDD + f"test_the_bound_{what}_the_baseline[{variant}]"
        for variant in variants
    ]
    for case, variants in (
        ("sedd", ("bd3lm-absorbing", "sedd-absorbing")),
        ("sedd_uniform", ("sedd-uniform",)),
    )
    for kind, what in (
        ("", "predictions_losses_and_gradients_match"),
        ("_sampler", "samples_match"),
        ("_bound", "likelihood_matches"),
    )
}

BOUND_UDLM_DUO_COMPARISONS = {
    f"{family}{kind}": [
        BOUND_UDLM_DUO + f"test_the_bound_{what}_the_baseline[{family}]"
    ]
    for family in ("udlm", "duo")
    for kind, what in (
        ("", "predictions_losses_and_gradients_match"),
        ("_sampler", "samples_match"),
        ("_bound", "likelihoods_match"),
    )
}

BOUND_EVALUATION_COMPARISONS = {
    "evaluation": [BOUND_EVALUATION + "test_the_bound_evaluation_matches_the_baseline"],
    "llada_evaluation": [
        BOUND_EVALUATION + "test_the_bound_llada_evaluation_matches_the_baseline"
    ],
}

PLAIN_MODULE_COMPARISONS = {
    **{
        case: [PLAIN_MODULE + f"test_the_plain_module_matches_the_baseline[{case}]"]
        for case in (
            "lightning",
            "lightning_muon",
            "llada_lightning",
            "llada_lightning_muon",
        )
    },
    **{
        case: [
            PLAIN_MODULE
            + f"test_the_plain_muon_groups_and_steps_match_the_baseline[{case}-{kind}]"
        ]
        for case, kind in (("muon", "transformer"), ("llada_muon", "llada"))
    },
}


PLAIN_TRAINER_COMPARISONS = {
    "collator": [
        PLAIN_TRAINER + f"test_the_batches_reach_the_method_as_recorded[{kind}-{form}]"
        for kind in ("llada", "transformer")
        for form in ("dataset", "list")
    ],
    **{
        case: [PLAIN_TRAINER + f"test_the_plain_trainer_matches_the_baseline[{case}]"]
        for case in (
            "trainer",
            "trainer_accumulation",
            "llada_trainer",
            "llada_trainer_accumulation",
        )
    },
}


def test_the_bound_comparisons_are_listed() -> None:
    assert MANIFEST["comparisons"] == (
        BOUND_MDLM_COMPARISONS
        | BOUND_PUBLISHED_MDLM_COMPARISONS
        | BOUND_BD3LM_COMPARISONS
        | BOUND_LLADA_COMPARISONS
        | BOUND_DIFFUSION_GEMMA_COMPARISONS
        | BOUND_NEMOTRON_COMPARISONS
        | BOUND_DREAM_COMPARISONS
        | BOUND_BLOCK_COMPARISONS
        | BOUND_FLUNG_COMPARISONS
        | BOUND_SIGMA_COMPARISONS
        | BOUND_D3PM_COMPARISONS
        | BOUND_ELF_COMPARISONS
        | BOUND_EMBEDDING_FLOW_COMPARISONS
        | BOUND_GAUSSIAN_COMPARISONS
        | BOUND_SEDD_COMPARISONS
        | BOUND_UDLM_DUO_COMPARISONS
        | BOUND_EVALUATION_COMPARISONS
        | PLAIN_TRAINER_COMPARISONS
        | PLAIN_MODULE_COMPARISONS
    )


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
