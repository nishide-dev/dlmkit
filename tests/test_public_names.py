"""The public names of each subpackage and module, and how they are reached.

A name added to or removed from an ``__all__`` must be added to or removed from
this list too, so that a change of the public API is a visible decision.
"""

import importlib
import importlib.util
import subprocess
import sys

import pytest

import dlmkit
from dlmkit._optional import MODULES_WITH_EXTRAS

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
    },
    "dlmkit.data": {
        "DiffusionLanguageModelCollator",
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
        "DiffusionLanguageModelCollator",
        "DiffusionLanguageModule",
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
