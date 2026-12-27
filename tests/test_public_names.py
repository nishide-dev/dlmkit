"""The public names of each subpackage and module, and how they are reached.

A name added to or removed from an ``__all__`` must be added to or removed from
this list too, so that a change of the public API is a visible decision.
"""

import importlib
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

import dlmkit
from dlmkit._optional import MODULES_WITH_EXTRAS

PUBLISHER_NAMED = {
    "BD3LM",
    "BD3LMConfig",
    "DUO",
    "DUOConfig",
    "DiffusionGemmaWrapper",
    "ELF",
    "EmbeddingDiffusionConfig",
    "EmbeddingDiffusionModel",
    "FlungConfig",
    "FlungModel",
    "LLaDAModelLM",
    "MDLM",
    "MDLMConfig",
    "NemotronLabsDiffusionConfig",
    "NemotronLabsDiffusionModel",
    "NemotronLabsSigmaConfig",
    "NemotronLabsSigmaModel",
    "SEDD",
    "SEDDConfig",
    "UDLM",
    "UDLMConfig",
}
"""The models with the publishers' names, DLMKit's model of an embedding table
with a network over continuous states and the wrapper of DiffusionGemma, but
for the names that ``dlmkit.models`` still gives to other classes
(:data:`HELD`)."""

HELD = {
    "DreamConfig": "dlmkit.models.dream.configuration_dream",
    "DreamModel": "dlmkit.models.dream.modeling_dream",
    "ELFConfig": "dlmkit.models.elf.configuration_elf",
    "LLaDAConfig": "dlmkit.models.llada.configuration_llada",
}
"""The names that two classes have, and the module of the public one: the
network of the composed model."""

PUBLIC = {
    "dlmkit.exceptions": {
        "ComponentConfigError",
        "EvaluationContractError",
        "IncompatibleComponentsError",
    },
    "dlmkit.types": {
        "CorruptionOutput",
        "DiffusionState",
        "LossOutput",
        "Prediction",
    },
    "dlmkit.protocols": {
        "NETWORK_CAPABILITIES",
        "PROCESS_CAPABILITIES",
        "HasDifferentiableGaussianSchedule",
        "HasEncodingWithMask",
        "HasGaussianSchedule",
        "HasInterpolatingMarginal",
        "HasMaskingSchedule",
        "HasTokenDecoding",
        "HasTokenEncoding",
        "HasUnembedding",
        "check_capabilities",
        "check_components",
        "check_required_structure",
        "check_requirements",
        "declared_guarantees",
        "requires_structure",
        "satisfies",
        "unsatisfied",
    },
    "dlmkit.registry": {
        "Component",
        "ComponentConfigError",
        "JSONValue",
        "from_config",
        "register",
        "registered",
        "to_config",
    },
    "dlmkit.functional": {
        "entropy_bound_accept",
        "eos_end",
        "newton_schulz",
        "sample_categorical",
        "sample_exponential_race",
    },
    "dlmkit.functional.block": {
        "block_causal_structure",
        "block_diffusion_structure",
        "block_ids",
        "block_masked_nll",
        "two_stream_position_ids",
        "two_stream_structure",
    },
    "dlmkit.functional.masked": {
        "CONFIDENCE_RULES",
        "REMASKING_SCHEDULES",
        "all_mask_conditioned_mask_probability",
        "ancestral_step",
        "argmax_unmask",
        "cart_weight",
        "confidence_unmask_step",
        "loop_alpha",
        "mask_tokens",
        "masked_nll",
        "mdlm_weight",
        "remask_probability",
        "remasking_step",
        "remasking_unmask_probability",
        "reveal_counts",
        "subs_log_probs",
        "unmask_probability",
    },
    "dlmkit.functional.interpolating": {
        "analytic_score_log_probs",
        "log_score_from_x0",
        "marginal_log_probs",
        "posterior_kl",
        "posterior_log_probs",
        "prior_kl",
        "reverse_log_probs",
        "score_entropy",
        "score_entropy_from_log_score",
        "total_noise",
    },
    "dlmkit.functional.uniform": {
        "plug_in_log_probs",
        "plug_in_log_score",
        "resample_tokens",
    },
    "dlmkit.functional.remasking": {
        "ENTROPY_EPSILON",
        "DreamConfidence",
        "dream_confidence_step",
        "dream_origin_step",
        "dream_tokens",
        "dream_transfer_count",
        "guided_logits",
        "gumbel_scores",
        "llada_step",
        "top_k_filter",
        "top_p_filter",
        "transfer_counts",
        "writable_positions",
    },
    "dlmkit.functional.gaussian": {
        "decodability_boundary",
        "elf_flow_step",
        "elf_guidance_scale",
        "elf_guided_velocity",
        "elf_renoise",
        "elf_renoise_time",
        "elf_time_grid",
        "elf_velocity",
        "expected_embedding",
        "flung_backtrack",
        "gaussian_corrupt",
        "gaussian_posterior",
        "sample_elf_guidance_scale",
        "sample_logit_normal",
        "velocity_from_x0",
        "velocity_loss_weight",
        "x0_from_velocity",
    },
    "dlmkit.processes": {
        "GaussianDiffusion",
        "GenerativeProcess",
        "MaskedDiffusion",
        "UniformDiffusion",
    },
    "dlmkit.schedules": {
        "ClippedUniformTimeSampler",
        "CosineGaussianSchedule",
        "DifferentiableGaussianSchedule",
        "DiscreteTimeSampler",
        "GaussianSchedule",
        "InterpolatingSchedule",
        "LinearGaussianSchedule",
        "LinearTimeGrid",
        "LogLinearInterpolatingSchedule",
        "LogitNormalMixtureTimeSampler",
        "LogitNormalTimeSampler",
        "TimeGrid",
        "TimeSampler",
        "UniformTimeSampler",
    },
    "dlmkit.parameterizations": {
        "LogScoreParameterization",
        "Parameterization",
        "PlugInParameterization",
        "SUBSParameterization",
        "SoftmaxParameterization",
        "VelocityParameterization",
        "X0Parameterization",
    },
    "dlmkit.objectives": {
        "BlockDiffusionObjective",
        "D3PMObjective",
        "DenoisingModel",
        "ELFObjective",
        "ELFState",
        "GaussianCrossEntropyObjective",
        "GaussianX0Objective",
        "InferenceOnlyObjective",
        "MDLMObjective",
        "Objective",
        "ScoreEntropyObjective",
        "check_target_mask",
        "clipped_range_variance",
        "keep_context",
        "reject_target_mask",
        "scored_positions",
        "two_stream_state",
    },
    "dlmkit.samplers": {
        "AnalyticScoreSampler",
        "AnalyticScoreScheduler",
        "BlockDiffusionSampler",
        "BlockDiffusionScheduler",
        "Canvas",
        "ConfidenceUnmaskingSampler",
        "ConfidenceUnmaskingScheduler",
        "DiffusionGemmaSampler",
        "DreamSampler",
        "DreamScheduler",
        "ELFSampler",
        "ELFScheduler",
        "FLUNGBlockSampler",
        "FLUNGSampler",
        "FLUNGScheduler",
        "GaussianAncestralSampler",
        "GaussianAncestralScheduler",
        "GaussianODESampler",
        "GaussianODEScheduler",
        "InterpolatingAncestralSampler",
        "InterpolatingAncestralScheduler",
        "LLaDASampler",
        "LLaDAScheduler",
        "MaskedAncestralSampler",
        "MaskedAncestralScheduler",
        "NemotronDiffusionSampler",
        "NemotronSigmaSampler",
        "ReMDMSampler",
        "ReMDMScheduler",
        "Sampler",
        "SamplerOutput",
        "SamplingModel",
        "StepOutput",
        "StepSampler",
        "StepScheduler",
        "default_sampler",
        "sampling_mode",
    },
    "dlmkit.methods": {
        "BoundMethod",
        "DiffusionMethod",
        "bd3lm_method",
        "bd3lm_sampler",
        "diffucoder_sampler",
        "diffusion_gemma_method",
        "diffusion_gemma_sampler",
        "dream_method",
        "dream_sampler",
        "duo_distilled_sampler",
        "duo_method",
        "duo_sampler",
        "elf_method",
        "elf_sampler",
        "flung_8b_method",
        "flung_8b_sampler",
        "flung_method",
        "flung_sampler",
        "gaussian_ancestral_sampler",
        "gaussian_embedding_method",
        "gaussian_ode_sampler",
        "llada_method",
        "llada_sampler",
        "mdlm_method",
        "mdlm_sampler",
        "nemotron_diffusion_method",
        "nemotron_diffusion_sampler",
        "nemotron_sigma_distilled_sampler",
        "nemotron_sigma_method",
        "nemotron_sigma_sampler",
        "sedd_method",
        "sedd_sampler",
        "sedd_uniform_method",
        "udlm_method",
        "udlm_sampler",
    },
    "dlmkit.models": {
        "BackboneNetwork",
        "CheckpointOrigin",
        "DDiTConfig",
        "DDiTModel",
        "DiffusionGemmaConfig",
        "DiffusionGemmaModel",
        "DiffusionLanguageModelConfig",
        "DiffusionLanguageModel",
        "DiffusionLanguageModelOutput",
        "DiffusionNetwork",
        "DreamConfig",
        "DreamModel",
        "ELFConfig",
        "ELFModel",
        "ELFRepresentation",
        "ELFRepresentationConfig",
        "EmbeddingRepresentation",
        "EmbeddingRepresentationConfig",
        "FLUNGConfig",
        "FLUNGModel",
        "KnownCheckpoint",
        "LLaDAConfig",
        "LLaDAModel",
        "NemotronDiffusionConfig",
        "NemotronDiffusionModel",
        "NemotronSigmaConfig",
        "NemotronSigmaModel",
        "NetworkOutput",
        "PublishedFormat",
        "TransformerConfig",
        "TransformerModel",
        "convert_checkpoint",
        "diffucoder_config",
        "diffusion_gemma_config",
        "dream_config",
        "elf_config",
        "flung_8b_config",
        "flung_config",
        "llada_config",
        "bd3lm_config",
        "mdlm_config",
        "nemotron_diffusion_config",
        "nemotron_sigma_config",
        "sedd_config",
        "udlm_config",
        "duo_config",
        *PUBLISHER_NAMED,
    },
    "dlmkit.data": {
        "DiffusionCollator",
        "Packed",
        "ShuffledBatches",
        "SudokuCollator",
        "TEXT8_ALPHABET",
        "TEXT8_MASK_TOKEN_ID",
        "TEXT8_NUM_CHARACTERS",
        "TEXT8_SHA256",
        "TEXT8_SPLITS",
        "TEXT8_VOCAB_SIZE",
        "balanced_subset",
        "decode_text8",
        "encode_text8",
        "load_hub_dataset",
        "pack_documents",
        "packing_map",
        "sudoku_symmetry",
        "text8_sequences",
        "tokenize_documents",
        "truncate_and_pad",
    },
    "dlmkit.evaluation": {
        "CountdownPrompted",
        "HUMANEVAL_INFILLING",
        "HumanEvalInfilling",
        "SamplerSweep",
        "Sudoku4x4Prompted",
        "check_countdown_answer",
        "extract_countdown_expression",
        "extract_sudoku_answer",
        "generate_sudoku_4x4",
        "is_solution_4x4",
        "normalise_lines",
        "score_sudoku_answer",
        "sweep_samplers",
        "EquivalenceVerdict",
        "EvaluationResult",
        "GPT2_LARGE",
        "GenerationRequest",
        "GenerationTask",
        "GenerativePerplexity",
        "LikelihoodBound",
        "MauveScore",
        "MauveSeeds",
        "DiscreteTimeBound",
        "DiscreteTimeLikelihoodBound",
        "HeldOutBatchOneLoss",
        "MaskedLikelihoodBound",
        "ModelScoringTask",
        "ScoreEntropyBound",
        "ScoreEntropyLikelihoodBound",
        "ScoredTexts",
        "Scorer",
        "ScorerPin",
        "SeedClusterInterval",
        "SudokuInfilling",
        "Task",
        "TaskScores",
        "TextFeatures",
        "UnconditionalGeneration",
        "check_discrete_time_bound",
        "check_masked_bound",
        "check_score_entropy_bound",
        "discrete_time_nelbo",
        "equivalence_verdict",
        "evaluate",
        "frequent_word_share",
        "generate_sudoku",
        "generative_perplexity",
        "is_solution",
        "load_scorer",
        "make_task",
        "masked_diffusion_nelbo",
        "mauve_over_seeds",
        "mauve_score",
        "perplexity_from_nll",
        "reference_word_counts",
        "register_task",
        "registered_tasks",
        "score_entropy_nelbo",
        "score_texts",
        "seed_cluster_interval",
        "sequence_unigram_entropy",
        "task_class",
        "text_features",
        "text_words",
        "token_words",
        "unigram_entropy",
    },
    "dlmkit.training": {
        "DiffusionCollator",
        "DiffusionLanguageModule",
        "DiffusionModule",
        "DiffusionTrainer",
        "EMACallback",
        "EMATrainerCallback",
        "EvaluationCallback",
        "EvaluationTrainerCallback",
        "Muon",
        "StepSeedCallback",
        "derive_seed",
        "muon_param_groups",
    },
}


def _needs_a_missing_extra(module_name: str, name: str) -> bool:
    """Whether ``name`` is defined in a module that needs an extra whose
    library is not installed (its tests are in tests/extras)."""
    defined_in = getattr(importlib.import_module(module_name), "_DEFINED_IN", {})
    extra = MODULES_WITH_EXTRAS.get(defined_in.get(name, ""))
    return extra is not None and importlib.util.find_spec(extra) is None


@pytest.mark.parametrize("module_name", sorted(PUBLIC))
def test_all_lists_the_public_names(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert set(module.__all__) == PUBLIC[module_name]
    for name in module.__all__:
        if not _needs_a_missing_extra(module_name, name):
            assert hasattr(module, name), name


def test_the_models_package_does_not_rename_state_dict_prefixes() -> None:
    from dlmkit import models
    from dlmkit.models import conversion

    # Mapping ``denoiser.`` names to ``network.`` is a concern of the tests
    # that read the recorded reference weights, not of the library.
    for module in (models, conversion):
        assert not hasattr(module, "convert_legacy_state_dict"), module.__name__


def test_the_exceptions_module_holds_every_exception_of_the_library() -> None:
    from dlmkit import exceptions, registry

    # One class, reachable from both modules: an except clause on either name
    # catches what the registry raises.
    assert exceptions.ComponentConfigError is registry.ComponentConfigError
    assert issubclass(exceptions.ComponentConfigError, ValueError)


def test_the_target_mask_helpers_are_exported_from_objectives() -> None:
    from dlmkit import objectives
    from dlmkit.objectives import base

    # A user objective needs these helpers to honour the target mask (or to
    # refuse it); the package exports the very objects the shared module
    # defines, which also stay importable from there.
    assert objectives.check_target_mask is base.check_target_mask
    assert objectives.scored_positions is base.scored_positions
    assert objectives.keep_context is base.keep_context
    assert objectives.reject_target_mask is base.reject_target_mask


def test_top_level_modules_load_on_attribute_access() -> None:
    assert set(dlmkit.MODULES) == {"exceptions", "protocols", "registry", "types"}
    assert set(dlmkit.MODULES) <= set(dlmkit.__all__)
    assert set(dlmkit.MODULES) <= set(dir(dlmkit))
    for name in dlmkit.MODULES:
        assert getattr(dlmkit, name).__name__ == f"dlmkit.{name}"


def test_a_public_name_is_reached_through_the_lazy_subpackage() -> None:
    code = (
        "import sys, dlmkit\n"
        "before = 'dlmkit.processes' in sys.modules\n"
        "process = dlmkit.processes.MaskedDiffusion(\n"
        "    dlmkit.schedules.LogLinearInterpolatingSchedule(), 3)\n"
        "print(before, type(process).__name__, 'dlmkit.processes' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "MaskedDiffusion", "True"]


def test_the_publisher_named_models_are_public_but_for_the_held_names() -> None:
    from dlmkit import models
    from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper

    classes: dict[str, type] = {"DiffusionGemmaWrapper": DiffusionGemmaWrapper}
    for pair in REGISTERED_PUBLISHER_NAMED.values():
        for path in pair:
            module, name = path.rsplit(".", 1)
            classes[name] = getattr(
                importlib.import_module(f"dlmkit.models.{module}"), name
            )
    assert set(classes) == PUBLISHER_NAMED | set(HELD)
    for name in PUBLISHER_NAMED:
        assert getattr(models, name) is classes[name], name
    for name, module in HELD.items():
        assert getattr(models, name).__module__ == module
        assert getattr(models, name) is not classes[name], name


def test_the_names_of_the_methods_package_are_its_modules_objects() -> None:
    from dlmkit import methods
    from dlmkit.methods import method, presets

    for name in methods.__all__:
        source = presets if name[0].islower() else method
        assert getattr(methods, name) is getattr(source, name), name
        assert getattr(methods, name).__module__ == source.__name__, name
    # Every preset function is public; the constants beside them are not.
    functions = {
        name
        for name, value in vars(presets).items()
        if inspect.isfunction(value)
        and value.__module__ == presets.__name__
        and not name.startswith("_")
    }
    assert functions == {name for name in methods.__all__ if name[0].islower()}


REGISTERED_COMPOSED = {
    "dlmkit_ddit": (
        "ddit.configuration_ddit.DDiTConfig",
        "ddit.modeling_ddit.DDiTModel",
    ),
    "dlmkit_transformer": (
        "transformer.configuration_transformer.TransformerConfig",
        "transformer.modeling_transformer.TransformerModel",
    ),
    "dlmkit_elf": (
        "elf.configuration_elf.ELFConfig",
        "elf.modeling_elf.ELFModel",
    ),
    "dlmkit_embedding_representation": (
        "embedding.configuration_embedding.EmbeddingRepresentationConfig",
        "embedding.modeling_embedding.EmbeddingRepresentation",
    ),
    "dlmkit_elf_representation": (
        "elf.configuration_elf.ELFRepresentationConfig",
        "elf.modeling_elf.ELFRepresentation",
    ),
    "dlmkit_llada": (
        "llada.configuration_llada.LLaDAConfig",
        "llada.modeling_llada.LLaDAModel",
    ),
    "dlmkit_dream": (
        "dream.configuration_dream.DreamConfig",
        "dream.modeling_dream.DreamModel",
    ),
    "dlmkit_nemotron_diffusion": (
        "nemotron_diffusion.configuration_nemotron_diffusion.NemotronDiffusionConfig",
        "nemotron_diffusion.modeling_nemotron_diffusion.NemotronDiffusionModel",
    ),
    "dlmkit_diffusion_gemma": (
        "diffusion_gemma.configuration_diffusion_gemma.DiffusionGemmaConfig",
        "diffusion_gemma.modeling_diffusion_gemma.DiffusionGemmaModel",
    ),
    "dlmkit_flung": (
        "flung.configuration_flung.FLUNGConfig",
        "flung.modeling_flung.FLUNGModel",
    ),
    "dlmkit_nemotron_sigma": (
        "nemotron_sigma.configuration_nemotron_sigma.NemotronSigmaConfig",
        "nemotron_sigma.modeling_nemotron_sigma.NemotronSigmaModel",
    ),
    "dlmkit_diffusion_language_model": (
        "diffusion_language_model.configuration_diffusion_language_model.DiffusionLanguageModelConfig",
        "diffusion_language_model.modeling_diffusion_language_model.DiffusionLanguageModel",
    ),
}
"""The networks and representations of the composed model and the composed model
itself: the ``model_type``, with its configuration and model classes."""

REGISTERED_PUBLISHER_NAMED = {
    "Dream": (
        "dream._plain_configuration.DreamConfig",
        "dream._plain_modeling.DreamModel",
    ),
    "DUO": ("ddit._plain_udlm_duo.DUOConfig", "ddit._plain_udlm_duo.DUO"),
    "bd3lm": (
        "ddit._plain_configuration.BD3LMConfig",
        "ddit._plain_modeling.BD3LM",
    ),
    "dlmkit_embedding_diffusion": (
        "embedding._plain_configuration.EmbeddingDiffusionConfig",
        "embedding._plain_modeling.EmbeddingDiffusionModel",
    ),
    "elf": ("elf._plain_configuration.ELFConfig", "elf._plain_modeling.ELF"),
    "flung": (
        "flung._plain_configuration.FlungConfig",
        "flung._plain_modeling.FlungModel",
    ),
    "llada": (
        "llada._plain_configuration.LLaDAConfig",
        "llada._plain_modeling.LLaDAModelLM",
    ),
    "mdlm": ("ddit._plain_configuration.MDLMConfig", "ddit._plain_modeling.MDLM"),
    "nemotron_labs_diffusion": (
        "nemotron_diffusion._plain_configuration.NemotronLabsDiffusionConfig",
        "nemotron_diffusion._plain_modeling.NemotronLabsDiffusionModel",
    ),
    "nemotron_labs_sigma": (
        "nemotron_sigma._plain_configuration.NemotronLabsSigmaConfig",
        "nemotron_sigma._plain_modeling.NemotronLabsSigmaModel",
    ),
    "sedd": ("ddit._plain_configuration.SEDDConfig", "ddit._plain_modeling.SEDD"),
    "udlm": ("ddit._plain_udlm_duo.UDLMConfig", "ddit._plain_udlm_duo.UDLM"),
}
"""The publisher-named classes, and DLMKit's model of an embedding table with a
network over continuous states."""


@pytest.mark.parametrize(
    "first",
    [
        "dlmkit",
        "dlmkit.evaluation",
        "dlmkit.methods",
        "dlmkit.models",
        "dlmkit.models.nemotron_diffusion._plain_modeling",
        "dlmkit.samplers",
        "dlmkit.training",
    ],
)
def test_importing_dlmkit_registers_exactly_the_listed_models(first: str) -> None:
    """In a fresh interpreter, whichever module is imported first; ``import
    dlmkit`` alone registers nothing, ``import dlmkit.models`` all of them, and
    the names used afterwards none more."""
    code = f"""
import importlib, json
from transformers import AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

def registered():
    types = {{name: CONFIG_MAPPING[name] for name in CONFIG_MAPPING._extra_content}}
    return set(CONFIG_MAPPING), types, dict(AutoModel._model_mapping._extra_content)

def named(cls):
    return cls.__module__ + "." + cls.__qualname__

names, types, models = registered()
assert not types and not models
importlib.import_module({first!r})
import dlmkit
if {first!r} == "dlmkit":
    assert registered() == (names, types, models)
import dlmkit.models
imported = registered()
for package in dlmkit.SUBPACKAGES:
    module = getattr(dlmkit, package)
    if package in ("models", "methods"):
        for name in module.__all__:
            getattr(module, name)
after, types, models = registered()
assert (after, types, models) == imported
assert after - names == set(types) and names <= after
assert set(types.values()) == set(models)
print(json.dumps({{k: [named(c), named(models[c])] for k, c in types.items()}}))
"""
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        model_type: [f"dlmkit.models.{name}" for name in pair]
        for model_type, pair in (
            REGISTERED_COMPOSED | REGISTERED_PUBLISHER_NAMED
        ).items()
    }


@pytest.mark.parametrize(
    ("name", "module", "library"),
    [
        ("DiffusionModule", "dlmkit.training._lightning", "lightning"),
        ("DiffusionTrainer", "dlmkit.training._plain_trainer", "accelerate"),
    ],
)
def test_the_training_entry_points_are_their_modules_classes(
    name: str, module: str, library: str
) -> None:
    pytest.importorskip(library)
    from dlmkit import training

    public = getattr(training, name)
    assert public is getattr(importlib.import_module(module), name)
    assert (public.__module__, public.__name__) == (module, name)


# The names a rename took away, written in two parts so that this file does not
# hold them.
OLD_COLLATOR = "DiffusionLanguageModel" + "Collator"
OLD_METHODS = "dlmkit." + "_methods"
OCCURRENCES = {
    OLD_COLLATOR: {
        # Tells users of the rename.
        "docs/releases/unreleased.md": 1,
        # The name in a function whose text enters the hashes of recorded
        # procedures, and its import from the current and the pinned library.
        "tests/plain/baseline/inputs.py": 4,
    },
    # The import from the library of the pinned commit, for recording.
    OLD_METHODS: {"tests/plain/baseline/weighted.py": 3},
}
"""How often the tracked files hold each old name."""


def test_the_renamed_names_are_gone_from_the_tree() -> None:
    root = Path(__file__).resolve().parents[1]
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    found: dict[str, dict[str, int]] = {old: {} for old in OCCURRENCES}
    for name in filter(None, listed):
        # Notes of released versions record what those versions had.
        if name.startswith("docs/releases/v") or not (root / name).is_file():
            continue
        text = (root / name).read_bytes()
        for old, files in found.items():
            if count := text.count(old.encode()):
                files[name] = count
    assert found == OCCURRENCES


def test_the_renamed_names_have_no_alias() -> None:
    from dlmkit import data, training

    for package in (data, training):
        assert not hasattr(package, OLD_COLLATOR), package.__name__
    assert importlib.util.find_spec(OLD_METHODS) is None
    assert "methods" in dlmkit.SUBPACKAGES
