"""The methods and samplers of MDLM, LLaDA and Dream, without a network.

Each method has the components of the composed model's preset
(:func:`dlmkit.models.mdlm_config`, :func:`dlmkit.models.llada_config`,
:func:`dlmkit.models.dream_config`), and
each sampler is the one those presets store as ``config.sampler``. The
network is chosen apart from the method: the mask token of MDLM, which the
composed preset took from the network's vocabulary, is an argument without
a default.
"""

from dlmkit._methods.method import DiffusionMethod
from dlmkit.objectives import MDLMObjective
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.samplers import DreamSampler, LLaDASampler, MaskedAncestralSampler
from dlmkit.schedules import (
    InterpolatingSchedule,
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)

LLADA_MASK_TOKEN_ID = 126336
"""The mask token of the published LLaDA-8B models."""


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


DREAM_MASK_TOKEN_ID = 151666
"""The mask token of the published Dream-7B and DiffuCoder-7B models."""


def dream_method(
    *,
    mask_token_id: int = DREAM_MASK_TOKEN_ID,
    objective: Objective | None = None,
) -> DiffusionMethod:
    """Dream (Ye et al., 2025) and DiffuCoder (Gong et al., 2025): masked
    diffusion with the masked-diffusion loss.

    The components of :func:`dlmkit.models.dream_config` and
    :func:`dlmkit.models.diffucoder_config`, which are those of
    :func:`llada_method` with Dream's mask token:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    mask_token_id)``, ``SoftmaxParameterization()`` and
    ``MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))``,
    with the time ``t`` as the network's time input (which Dream's network
    does not read).

    Args:
        mask_token_id: The mask token; by default that of the published
            Dream-7B and DiffuCoder-7B models, 151666.
        objective: Another objective. ``MDLMObjective(cart_p=0.1,
            normalization="masked")`` weights each masked token by its
            context-adaptive weight (CART), the form of Dream's published
            fine-tuning (``dream_config`` describes it).
    """
    return llada_method(mask_token_id=mask_token_id, objective=objective)


def dream_sampler() -> DreamSampler:
    """The sampler that :func:`dlmkit.models.dream_config` stores:
    ``DreamSampler()``, the defaults of Dream's published routine (512
    steps, ``eps=1e-3``, the ``"origin"`` algorithm, temperature 1,
    ``top_k=50``)."""
    return DreamSampler()


def diffucoder_sampler() -> DreamSampler:
    """The sampler that :func:`dlmkit.models.diffucoder_config` stores:
    ``DreamSampler(eps=1e-12)``, :func:`dream_sampler` with the time grid
    ending where DiffuCoder's published routine ends it."""
    return DreamSampler(eps=1e-12)
