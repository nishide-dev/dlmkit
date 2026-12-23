"""The methods and samplers of MDLM, LLaDA and DiffusionGemma, without a
network.

Each method has the components of the composed model's preset
(:func:`dlmkit.models.mdlm_config`, :func:`dlmkit.models.llada_config`), and
each sampler is the one those presets store as ``config.sampler``; the
docstrings of DiffusionGemma's say where they differ. The
network is chosen apart from the method: the mask token of MDLM, which the
composed preset took from the network's vocabulary, is an argument without
a default.
"""

from dlmkit._methods.method import DiffusionMethod
from dlmkit.objectives import InferenceOnlyObjective, MDLMObjective
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.samplers import (
    DiffusionGemmaSampler,
    LLaDASampler,
    MaskedAncestralSampler,
)
from dlmkit.schedules import (
    InterpolatingSchedule,
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)

LLADA_MASK_TOKEN_ID = 126336
"""The mask token of the published LLaDA-8B models."""

DIFFUSION_GEMMA_VOCAB_SIZE = 262144
"""The number of token ids of the published DiffusionGemma model."""


def mdlm_method(
    *,
    mask_token_id: int,
    schedule: InterpolatingSchedule | None = None,
    objective: Objective | None = None,
) -> DiffusionMethod:
    """MDLM (Sahoo et al., 2024): masked diffusion, SUBS, the MDLM objective.

    The components of :func:`dlmkit.models.mdlm_config`:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3),
    mask_token_id)``, ``SUBSParameterization()`` and
    ``MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))``
    (times drawn within ordered strata, so the rows of each training batch
    must be exchangeable, as with shuffled data; see ``mdlm_config``), with
    the time ``t`` as the network's time input.

    Args:
        mask_token_id: The mask token, an id of the network's vocabulary.
        schedule: Another schedule of the masked process.
        objective: Another objective.
    """
    return DiffusionMethod(
        MaskedDiffusion(
            LogLinearInterpolatingSchedule(eps=1e-3) if schedule is None else schedule,
            mask_token_id,
        ),
        SUBSParameterization(),
        (
            MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))
            if objective is None
            else objective
        ),
    )


def llada_method(
    *,
    mask_token_id: int = LLADA_MASK_TOKEN_ID,
    objective: Objective | None = None,
) -> DiffusionMethod:
    """LLaDA (Nie et al., 2025): masked diffusion with LLaDA's training loss.

    The components of :func:`dlmkit.models.llada_config`:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    mask_token_id)`` (``alpha(t) = 1 - t``: the mask ratio is ``t``),
    ``SoftmaxParameterization()`` and ``MDLMObjective(UniformTimeSampler(
    eps=1e-3, low_discrepancy=False))``, with the time ``t`` as the
    network's time input (which LLaDA's network does not read).

    Args:
        mask_token_id: The mask token; by default that of the published
            LLaDA-8B models, 126336.
        objective: Another objective (``llada_config`` describes the
            per-sequence normalisation of LLaDA's fine-tuning).
    """
    return DiffusionMethod(
        MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id),
        SoftmaxParameterization(),
        (
            MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))
            if objective is None
            else objective
        ),
    )


def mdlm_sampler() -> MaskedAncestralSampler:
    """The sampler that :func:`dlmkit.models.mdlm_config` stores:
    ``MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5),
    final_step="argmax")``, 1,000 updates and the argmax of one more
    prediction (1,001 model calls)."""
    return MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")


def llada_sampler() -> LLaDASampler:
    """The sampler that :func:`dlmkit.models.llada_config` stores:
    ``LLaDASampler()``, the defaults of LLaDA's published routine (128
    steps, one block, temperature 0, low-confidence remasking)."""
    return LLaDASampler()


def diffusion_gemma_method(
    *, vocab_size: int = DIFFUSION_GEMMA_VOCAB_SIZE
) -> DiffusionMethod:
    """DiffusionGemma (arXiv:2608.00146), for inference only: uniform
    diffusion with the network's logits.

    The process and the parameterization of
    :func:`dlmkit.models.diffusion_gemma_config`:
    ``UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    vocab_size)`` (``alpha(t) = 1 - t``: each token is replaced by a
    uniformly drawn one with probability ``t``) and
    ``SoftmaxParameterization()``. The objective is
    ``InferenceOnlyObjective()``, which refuses the loss with its own
    message; the composed preset has ``D3PMObjective()``, whose state the
    network refuses.

    Bind transformers' model inside
    ``dlmkit.models.diffusion_gemma._plain_modeling.DiffusionGemmaWrapper``.
    ``bind`` also accepts that model bare, or a ``PeftModel`` around it: it
    compares what the components require, and this objective requires
    nothing. Such a model declares no capabilities, so ``predict`` refuses
    the network's one state (it has an attention structure and positions),
    and the sampler refuses the model at the start, both before the model
    runs. A state of tokens and times alone needs no capability and is not
    refused: the bare model then runs its own ``forward``, which is not this
    method's prediction.

    Args:
        vocab_size: The number of token ids of the network; by default that
            of the published model, 262144.
    """
    return DiffusionMethod(
        UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), vocab_size),
        SoftmaxParameterization(),
        InferenceOnlyObjective(),
    )


def diffusion_gemma_sampler() -> DiffusionGemmaSampler:
    """DiffusionGemma's generation routine with the publisher's settings:
    ``DiffusionGemmaSampler()`` (at most 48 steps for each canvas of 256
    positions, with the cache). The composed preset stores no sampler."""
    return DiffusionGemmaSampler()
