"""The methods and samplers of MDLM, BD3-LM, SEDD, UDLM, Duo, LLaDA, Dream,
DiffusionGemma, Nemotron-Labs-Diffusion, FLUNG, ELF and Nemotron-Labs-Sigma,
without a network, and those of Gaussian embedding diffusion.

Each method has the components that the family's papers and published code
describe, and each sampler the settings of its published routine; the docstrings
say where a value is DLMKit's choice. The network is chosen apart from the
method: the mask token of MDLM, BD3-LM and SEDD (for uniform diffusion, the
vocabulary of SEDD, UDLM and Duo) is an argument without a default, and so are
the block length of BD3-LM and the time range of BD3-LM and SEDD. FLUNG's training
objective takes the sizes and row norm of the table, or the mean of its times. A
method reads nothing from a model, so the caller passes what a checkpoint holds.
"""

import math
from collections.abc import Sequence

from dlmkit.functional.gaussian import _positive_real, decodability_boundary
from dlmkit.methods.method import DiffusionMethod
from dlmkit.objectives import (
    BlockDiffusionObjective,
    ELFObjective,
    GaussianCrossEntropyObjective,
    GaussianX0Objective,
    InferenceOnlyObjective,
    MDLMObjective,
    ScoreEntropyObjective,
)
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations import (
    LogScoreParameterization,
    PlugInParameterization,
    SoftmaxParameterization,
    SUBSParameterization,
    VelocityParameterization,
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion, UniformDiffusion
from dlmkit.samplers import (
    AnalyticScoreSampler,
    BlockDiffusionSampler,
    DiffusionGemmaSampler,
    DreamSampler,
    ELFSampler,
    FLUNGBlockSampler,
    GaussianAncestralSampler,
    GaussianODESampler,
    InterpolatingAncestralSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
    NemotronSigmaSampler,
)
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    CosineGaussianSchedule,
    InterpolatingSchedule,
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogitNormalMixtureTimeSampler,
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

    The components:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3),
    mask_token_id)``, ``SUBSParameterization()`` and
    ``MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))``
    (times drawn independently within ordered strata, the reference
    implementation's way), with the time ``t`` as the network's time input.

    Row ``i`` of a batch takes stratum ``i``, so the rows of each training
    batch must be exchangeable, as with shuffled data; sorted,
    length-grouped, unshuffled or streamed rows and a repeated fixed batch
    can bias the loss. To assign the strata to the rows at random instead,
    pass ``objective=MDLMObjective(UniformTimeSampler(eps=1e-3,
    independent_strata=True, permute_strata=True))``.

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

    The components:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    mask_token_id)`` (``alpha(t) = 1 - t``: the mask ratio is ``t``),
    ``SoftmaxParameterization()`` and ``MDLMObjective(UniformTimeSampler(
    eps=1e-3, low_discrepancy=False))``, with the time ``t`` as the
    network's time input (which LLaDA's network does not read).

    The loss is LLaDA's: mask ratios drawn independently and uniformly from
    ``[1e-3, 1]``, the cross-entropy of the masked tokens over the whole
    vocabulary weighted by the inverse of the ratio, divided by the number of
    scored tokens of the batch. LLaDA's supervised fine-tuning divides each
    sequence's loss by its own response length before averaging over the
    batch; pass ``objective=MDLMObjective(UniformTimeSampler(eps=1e-3,
    low_discrepancy=False), normalization="sequence")`` for that form
    (``docs/models/llada-and-dream.md``). The two agree when the responses
    have equal lengths.

    Args:
        mask_token_id: The mask token; by default that of the published
            LLaDA-8B models, 126336.
        objective: Another objective.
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
    """MDLM's sampler, the reference implementation's:
    ``MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5),
    final_step="argmax")``, 1,000 updates and the argmax of one more
    prediction (1,001 model calls)."""
    return MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")


def bd3lm_method(
    *, mask_token_id: int, block_size: int, time_range: tuple[float, float] | None
) -> DiffusionMethod:
    """BD3-LM (Arriola et al., 2025): block diffusion over masked diffusion.

    The components:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    mask_token_id)`` (the mask rate is ``t``), ``SUBSParameterization()`` and
    ``BlockDiffusionObjective(block_size, time_sampler)``. The time sampler is
    ``ClippedUniformTimeSampler(*time_range)``, or with ``None`` the
    objective's own, ``UniformTimeSampler(eps=1e-3,
    independent_strata=True)``. With more than one block per row the
    objective permutes the blocks' times; with one block per row
    (``block_size`` equal to the training length) the strata are in row
    order, as in :func:`mdlm_method`, so the rows of each training batch must
    then be exchangeable, or the time sampler given ``permute_strata=True``.

    Every argument is required: a checkpoint holds the last two, and the
    method does not look inside a model. For a published checkpoint::

        method = bd3lm_method(
            mask_token_id=50257,
            block_size=model.config.block_size,
            time_range=model.time_range(),
        )

    Args:
        mask_token_id: The mask token, an id of the network's vocabulary
            (50257 for the published models).
        block_size: Positions per block.
        time_range: The smallest and the largest block time of the training
            loss, or ``None`` for ``[1e-3, 1]``. Sampling does not read it.

    For another objective, use ``method.swap(objective=...)``.
    """
    return DiffusionMethod(
        MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id),
        SUBSParameterization(),
        BlockDiffusionObjective(
            block_size,
            None if time_range is None else ClippedUniformTimeSampler(*time_range),
        ),
    )


def bd3lm_sampler(*, block_size: int) -> BlockDiffusionSampler:
    """BD3-LM's sampler: ``BlockDiffusionSampler(block_size)`` (first hitting,
    no nucleus, no cache)."""
    return BlockDiffusionSampler(block_size)


def sedd_method(
    *,
    mask_token_id: int,
    time_range: tuple[float, float] | None,
    schedule: InterpolatingSchedule | None = None,
) -> DiffusionMethod:
    """SEDD (Lou et al., 2024) on absorbing diffusion: score entropy on the
    log-score that the network outputs.

    The components:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3),
    mask_token_id)``, ``LogScoreParameterization(scale_by_noise=True)`` and
    ``ScoreEntropyObjective(time_sampler, score_from="log_score")``, with the
    total noise as the network's time input. The network returns raw logits;
    the parameterization scales them by the noise, so a network that scales
    its own output must not be bound. The training times are independent and
    uniform: ``UniformTimeSampler(eps=1e-3, low_discrepancy=False)`` with
    ``time_range=None``, else ``ClippedUniformTimeSampler(*time_range,
    low_discrepancy=False, independent_strata=False)``. The range ``(0.001,
    1.0)`` gives the same times as ``None``.

    For the two published layouts::

        # SEDD, converted from louaaron/sedd-small
        sedd_method(mask_token_id=50257, time_range=None)
        # BD3LM, read from kuleshov-group/sedd-noeos-owt
        sedd_method(mask_token_id=50257, time_range=model.time_range())

    Args:
        mask_token_id: The mask token, an id of the network's vocabulary
            (50257 for the published models).
        time_range: The smallest and the largest time of the training loss,
            or ``None`` for ``[1e-3, 1]``. Required, since a checkpoint may
            store one and the method does not look inside a model. Sampling
            and the likelihood bound do not read it.
        schedule: Another schedule of the masked process.

    For another objective, use ``method.swap(objective=...)``.
    """
    return DiffusionMethod(
        MaskedDiffusion(_sedd_schedule(schedule), mask_token_id),
        LogScoreParameterization(scale_by_noise=True),
        ScoreEntropyObjective(
            UniformTimeSampler(eps=1e-3, low_discrepancy=False)
            if time_range is None
            else ClippedUniformTimeSampler(
                *time_range, low_discrepancy=False, independent_strata=False
            ),
            score_from="log_score",
        ),
        time_input="total_noise",
    )


def sedd_uniform_method(
    *, vocab_size: int, schedule: InterpolatingSchedule | None = None
) -> DiffusionMethod:
    """SEDD (Lou et al., 2024) on uniform diffusion.

    The components:
    ``UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3),
    vocab_size)``, ``LogScoreParameterization()`` (not scaled by the noise)
    and the objective of :func:`sedd_method` with ``time_range=None``, with
    the total noise as the network's time input.

    Args:
        vocab_size: The number of token ids of the network; there is no mask
            token.
        schedule: Another schedule of the uniform process.

    For another objective, use ``method.swap(objective=...)``.
    """
    return DiffusionMethod(
        UniformDiffusion(_sedd_schedule(schedule), vocab_size),
        LogScoreParameterization(),
        ScoreEntropyObjective(
            UniformTimeSampler(eps=1e-3, low_discrepancy=False),
            score_from="log_score",
        ),
        time_input="total_noise",
    )


def _sedd_schedule(schedule: InterpolatingSchedule | None) -> InterpolatingSchedule:
    return LogLinearInterpolatingSchedule(eps=1e-3) if schedule is None else schedule


def sedd_sampler() -> AnalyticScoreSampler:
    """SEDD's sampler, for both processes: ``AnalyticScoreSampler(LinearTimeGrid(1024,
    t_end=1e-5), final_step="denoise")``, 1,024 updates and a denoising step (1,025
    model calls)."""
    return AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5), final_step="denoise")


def udlm_method(
    *, vocab_size: int, schedule: InterpolatingSchedule | None = None
) -> DiffusionMethod:
    """UDLM (Schiff et al., 2025): uniform diffusion, the network's output
    read as the plug-in prediction of the clean token.

    The components:
    ``UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3),
    vocab_size)``, ``PlugInParameterization()`` and
    ``ScoreEntropyObjective(UniformTimeSampler(eps=1e-3,
    low_discrepancy=True), score_from="log_score")`` (one shared uniform
    draw, stratified over the batch), with the total noise as the network's
    time input. The published files hold no value of the method.

    Args:
        vocab_size: The number of token ids of the network (30522 for the
            published model); there is no mask token.
        schedule: Another schedule of the uniform process.

    For another objective, use ``method.swap(objective=...)``.
    """
    return _uniform_plug_in(vocab_size, schedule)


def duo_method(
    *, vocab_size: int, schedule: InterpolatingSchedule | None = None
) -> DiffusionMethod:
    """Duo (Sahoo et al., 2025), before and after distillation: the
    components of :func:`udlm_method`. The training curriculum of the paper and its
    distillation are not represented.

    Args:
        vocab_size: The number of token ids of the network (50258 for the
            published models, ``[PAD]`` included); there is no mask token.
        schedule: Another schedule of the uniform process.

    For another objective, use ``method.swap(objective=...)``.
    """
    return _uniform_plug_in(vocab_size, schedule)


def _uniform_plug_in(
    vocab_size: int, schedule: InterpolatingSchedule | None
) -> DiffusionMethod:
    if schedule is None:
        schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    return DiffusionMethod(
        UniformDiffusion(schedule, vocab_size),
        PlugInParameterization(),
        ScoreEntropyObjective(
            UniformTimeSampler(eps=1e-3, low_discrepancy=True),
            score_from="log_score",
        ),
        time_input="total_noise",
    )


def udlm_sampler() -> InterpolatingAncestralSampler:
    """UDLM's sampler: ``InterpolatingAncestralSampler(LinearTimeGrid(128,
    t_end=1e-5), final_step="stop")``, 128 steps in the model's precision,
    ending at ``1e-5`` with no further call (128 model calls)."""
    return InterpolatingAncestralSampler(
        LinearTimeGrid(128, t_end=1e-5), final_step="stop"
    )


def duo_sampler() -> InterpolatingAncestralSampler:
    """Duo's sampler: ``InterpolatingAncestralSampler(LinearTimeGrid(1024,
    t_end=1e-5), sampling_dtype="float64", final_step="denoise")``, 1,024 steps
    in float64 and a draw from the prediction at ``1e-5`` (1,025 model calls).

    For the few-step setting of ``duo-distilled``, use
    :func:`duo_distilled_sampler`."""
    return InterpolatingAncestralSampler(
        LinearTimeGrid(1024, t_end=1e-5),
        sampling_dtype="float64",
        final_step="denoise",
    )


def duo_distilled_sampler() -> InterpolatingAncestralSampler:
    """The few-step setting of the distilled Duo model (``duo-distilled``):
    ``InterpolatingAncestralSampler(LinearTimeGrid(8, t_end=1e-5),
    sampling_dtype="float64", final_step="greedy")``, 8 steps in float64 and
    the token with the largest logit at every position of one more prediction
    at ``1e-5`` (9 model calls).

    The number of steps and the last step (Greedy-Tail) are those of the paper
    (Section 5.2, Fig. 4), and float64 is that of the configuration of Duo's
    code (``use_float64: True``), as ``docs/models/udlm-and-duo.md`` records
    them. A model does not say whether it was distilled, so nothing refuses it
    with the ``duo`` checkpoint, nor :func:`duo_sampler` with ``duo-distilled``.
    The sampler has no step form (``"greedy"`` has none)."""
    return InterpolatingAncestralSampler(
        LinearTimeGrid(8, t_end=1e-5),
        sampling_dtype="float64",
        final_step="greedy",
    )


def llada_sampler() -> LLaDASampler:
    """LLaDA's sampler: ``LLaDASampler()``, the defaults of LLaDA's published
    routine (128 steps, one block, temperature 0, low-confidence remasking)."""
    return LLaDASampler()


def diffusion_gemma_method(
    *, vocab_size: int = DIFFUSION_GEMMA_VOCAB_SIZE
) -> DiffusionMethod:
    """DiffusionGemma (arXiv:2608.00146), for inference only: uniform
    diffusion with the network's logits.

    The components:
    ``UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    vocab_size)`` (``alpha(t) = 1 - t``: each token is replaced by a
    uniformly drawn one with probability ``t``) and
    ``SoftmaxParameterization()``. The objective is
    ``InferenceOnlyObjective()``, which refuses the loss.

    :class:`dlmkit.models.DiffusionGemmaForBlockDiffusion` declares this method
    as its default, so the samplers take that model without ``method=``.
    ``bind`` also accepts transformers' class of the same name, or a
    ``PeftModel`` around it: it compares what the components require, and this
    objective requires nothing. transformers' class declares no
    capabilities, so ``predict`` refuses the network's one state (it has an
    attention structure and positions), and the sampler refuses the model at the
    start, both before the model runs. A state of tokens and times alone needs
    no capability and is not refused: that model then runs its own
    ``forward``, which is not this method's prediction.

    Args:
        vocab_size: The number of token ids of the network; by default that
            of the published model, 262144.
    """
    return DiffusionMethod(
        UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), vocab_size),
        SoftmaxParameterization(),
        InferenceOnlyObjective(),
    )


def diffusion_gemma_sampler(*, canvas_length: int = 256) -> DiffusionGemmaSampler:
    """DiffusionGemma's generation routine with the publisher's settings:
    ``DiffusionGemmaSampler(canvas_length=canvas_length)`` (at most 48 steps
    for each canvas, with the cache). With the canvas length of the model's
    configuration it is the default sampler of
    :class:`dlmkit.models.DiffusionGemmaForBlockDiffusion`.

    Args:
        canvas_length: Positions per canvas; by default those of the
            published model, 256.
    """
    return DiffusionGemmaSampler(canvas_length=canvas_length)


NEMOTRON_DIFFUSION_MASK_TOKEN_ID = 100
"""The mask token of the published Nemotron-Labs-Diffusion models."""


def nemotron_diffusion_method(
    *,
    mask_token_id: int = NEMOTRON_DIFFUSION_MASK_TOKEN_ID,
    objective: Objective | None = None,
) -> DiffusionMethod:
    """Nemotron-Labs-Diffusion (NVIDIA, 2026) in its diffusion mode: masked
    diffusion with the masked-diffusion loss of its bidirectional paradigm.

    The components are those of :func:`llada_method` with another mask token:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    mask_token_id)``, ``SoftmaxParameterization()`` and
    ``MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))``.
    The network does not read the time. The publishers' joint training loss
    is not this default: an autoregressive loss plus a weighted
    block-diffusion loss computed in one forward pass over the noisy and the
    clean sequence. Pass it as ``objective``:
    ``BlockDiffusionObjective(block_size, UniformTimeSampler(eps=1e-3,
    low_discrepancy=False), clean_stream="causal", time_per="row",
    ar_weight=1.0, diffusion_weight=0.3)``. It differs from the publishers'
    training in its normalisation (each term per its own counted tokens) and
    in which positions the autoregressive term counts
    (``docs/models/nemotron-labs-diffusion.md``).

    Args:
        mask_token_id: The mask token; by default that of the published
            models, 100.
        objective: Another objective.
    """
    return llada_method(mask_token_id=mask_token_id, objective=objective)


def nemotron_diffusion_sampler(
    *,
    block_length: int = 32,
    threshold: float | None = 0.9,
    eos_token_id: int | Sequence[int] | None = 11,
    pad_token_id: int | None = 11,
    use_cache: bool = True,
) -> NemotronDiffusionSampler:
    """The publishers' generation routine with the values of the example call
    on the model card of ``nvidia/Nemotron-Labs-Diffusion-8B``, at
    temperature 0 (which the example leaves at the routine's default).

    The routine itself has no default for ``block_length`` and uses no threshold
    unless given one, so these are the example's values, not the routine's
    defaults. Two of the values are **not** stated by the model card:

    - ``pad_token_id=11``, the end-of-sequence id again. The sampler returns
      rows of one length and needs an id to write after each row's end; the
      routine takes no such id and writes none (it cuts its output one past
      the latest first end-of-sequence token among the rows). Read
      ``lengths`` for the ends: an 11 after a row's end is padding.
    - ``use_cache=True``. The routine always runs on a cache of the clean
      prefix and has no option for it; the sampler's own default is False.

    For another temperature, build
    :class:`~dlmkit.samplers.NemotronDiffusionSampler`, which also describes
    each option and where it differs from the routine.

    Args:
        block_length: Positions per block (the example's 32).
        threshold: The confidence threshold (the example's 0.9), or ``None``
            to reveal by count.
        eos_token_id: The end-of-sequence id or ids, or ``None`` for no rule.
            The example passes its tokenizer's id; 11 is the id in the
            configuration of the published Instruct models (the Base models'
            is 2).
        pad_token_id: The id written after each row's end (see above).
        use_cache: Cache the clean prefix between calls (see above).
    """
    return NemotronDiffusionSampler(
        block_length,
        threshold=threshold,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        use_cache=use_cache,
    )


def nemotron_sigma_method() -> DiffusionMethod:
    """Nemotron-Labs-Sigma (NVIDIA, 2026, arXiv:2610.02665), for inference
    only: Gaussian diffusion of token embeddings with the network's logits.

    The components: ``GaussianDiffusion(CosineGaussianSchedule())``, a nominal
    process (the publisher's generation has only noise levels, and the network
    reads the time only to tell the clean positions from the noisy ones),
    ``SoftmaxParameterization()`` and ``InferenceOnlyObjective()``, which
    refuses the loss: the publisher's training is not implemented.

    The method holds nothing of a checkpoint: the embedding table and the
    ends of the noise level are the network's, and the sampler reads them
    there.
    """
    return DiffusionMethod(
        GaussianDiffusion(CosineGaussianSchedule()),
        SoftmaxParameterization(),
        InferenceOnlyObjective(),
    )


def nemotron_sigma_sampler() -> NemotronSigmaSampler:
    """Nemotron-Labs-Sigma's sampler: ``NemotronSigmaSampler()``, the defaults
    of the publisher's generation (the ancestral method, 32 steps, blocks of 64,
    score temperature 0.75, no guidance, 128 new tokens). A distilled checkpoint
    refuses it: use :func:`nemotron_sigma_distilled_sampler`."""
    return NemotronSigmaSampler()


def nemotron_sigma_distilled_sampler(steps: int) -> NemotronSigmaSampler:
    """The generation of the distilled Nemotron-Labs-Sigma checkpoints:
    ``NemotronSigmaSampler(steps, method="fresh_x0", block_length=32,
    score_temp=1.0)``.

    Args:
        steps: The number of steps the checkpoint is distilled for
            (``native_nfe`` of its configuration: 2, 4, 8 or 16). The sampler
            refuses a network whose configuration names another.
    """
    return NemotronSigmaSampler(
        steps, method="fresh_x0", block_length=32, score_temp=1.0
    )


GAUSSIAN_PREDICTIONS = ("x0", "velocity")
"""What the network of :func:`gaussian_embedding_method` predicts."""


def gaussian_embedding_method(
    *, prediction: str = "x0", objective: Objective | None = None
) -> DiffusionMethod:
    """Gaussian diffusion of a learned embedding table, in the style of
    Diffusion-LM (Li et al., 2022; ``docs/continuous-diffusion.md`` lists
    where it differs from the paper).

    No published weights exist for it, so the two combinations are DLMKit's, those of
    its tests:

    - ``prediction="x0"``: ``GaussianDiffusion(CosineGaussianSchedule())``,
      ``X0Parameterization()`` and ``GaussianX0Objective()``, the network
      predicting the clean state;
    - ``prediction="velocity"``: ``GaussianDiffusion(LinearGaussianSchedule())``
      (the straight path ``x_t = (1 - t) x_0 + t noise``),
      ``VelocityParameterization()`` and
      ``GaussianX0Objective(weighting="velocity")``, the network predicting
      the velocity and the squared error weighted for it.

    The objective encodes the data and rounds the predictions with the
    model's table, which the model declares (its ``token_representation``,
    as ``EmbeddingDiffusionModel`` does); ``bind`` refuses a model that
    declares none.

    Args:
        prediction: ``"x0"`` or ``"velocity"``.
        objective: Another objective, in place of the combination's.

    Raises:
        ValueError: If ``prediction`` is not one of the two.
    """
    if prediction not in GAUSSIAN_PREDICTIONS:
        raise ValueError(
            f"prediction must be one of {GAUSSIAN_PREDICTIONS}, got {prediction!r}"
        )
    if prediction == "x0":
        return DiffusionMethod(
            GaussianDiffusion(CosineGaussianSchedule()),
            X0Parameterization(),
            GaussianX0Objective() if objective is None else objective,
        )
    return DiffusionMethod(
        GaussianDiffusion(LinearGaussianSchedule()),
        VelocityParameterization(),
        GaussianX0Objective(weighting="velocity") if objective is None else objective,
    )


def gaussian_ancestral_sampler(
    num_steps: int, *, float64_posterior: bool = False
) -> GaussianAncestralSampler:
    """Ancestral sampling of :func:`gaussian_embedding_method`:
    ``GaussianAncestralSampler(LinearTimeGrid(num_steps),
    float64_posterior=float64_posterior)``. The method has no published sampler,
    so the number of steps has no default.

    Args:
        num_steps: The number of steps, each one model call.
        float64_posterior: Compute the posterior in float64.
    """
    return GaussianAncestralSampler(
        LinearTimeGrid(num_steps), float64_posterior=float64_posterior
    )


def gaussian_ode_sampler(
    num_steps: int, *, method: str = "euler"
) -> GaussianODESampler:
    """The probability-flow ODE of :func:`gaussian_embedding_method`:
    ``GaussianODESampler(LinearTimeGrid(num_steps, t_end=0.0), method=method)``.
    The grid ends at 0, so that the last time used approaches 0 as the steps
    increase. The method has no published sampler, so the number of steps has no
    default.

    Args:
        num_steps: The number of steps (``num_steps`` model calls with
            ``"euler"``, ``2 * num_steps - 1`` with ``"heun"``).
        method: ``"euler"`` or ``"heun"``.
    """
    return GaussianODESampler(LinearTimeGrid(num_steps, t_end=0.0), method=method)


DREAM_MASK_TOKEN_ID = 151666
"""The mask token of the published Dream-7B and DiffuCoder-7B models."""


def dream_method(
    *,
    mask_token_id: int = DREAM_MASK_TOKEN_ID,
    objective: Objective | None = None,
) -> DiffusionMethod:
    """Dream (Ye et al., 2025) and DiffuCoder (Gong et al., 2025): masked
    diffusion with the masked-diffusion loss.

    The components are those of :func:`llada_method` with Dream's mask token:
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)``,
    ``SoftmaxParameterization()`` and
    ``MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))``, with
    the time ``t`` as the network's time input (which Dream's network does not
    read).

    Args:
        mask_token_id: The mask token; by default that of the published
            Dream-7B and DiffuCoder-7B models, 151666.
        objective: Another objective. ``MDLMObjective(cart_p=0.1,
            normalization="masked")`` weights each masked token by its
            context-adaptive weight (CART), instead of ``1 / t`` and divides by
            the number of masked tokens, the form of Dream's published
            fine-tuning (``docs/models/llada-and-dream.md``, which also lists
            what differs).
    """
    return llada_method(mask_token_id=mask_token_id, objective=objective)


def dream_sampler() -> DreamSampler:
    """Dream's sampler: ``DreamSampler()``, the defaults of Dream's published
    routine (512 steps, ``eps=1e-3``, the ``"origin"`` algorithm, temperature 1,
    ``top_k=50``)."""
    return DreamSampler()


def diffucoder_sampler() -> DreamSampler:
    """DiffuCoder's sampler: ``DreamSampler(eps=1e-12)``, :func:`dream_sampler`
    with the time grid ending where DiffuCoder's published routine ends it."""
    return DreamSampler(eps=1e-12)


def flung_method(*, objective: Objective | None = None) -> DiffusionMethod:
    """FLUNG (Abdessaied et al., 2026, "Towards Training Your Language Flow
    Model from Scratch"): a flow over the rows of an embedding table, with the
    network's logits over the vocabulary.

    The components: ``GaussianDiffusion(LinearGaussianSchedule())`` (the path
    ``x_t = (1 - t) x_0 + t noise``) and ``SoftmaxParameterization()``, with
    the time ``t`` as the network's time input. Without ``objective`` the
    method is for inference only: the objective is
    ``InferenceOnlyObjective()``, which refuses the loss with ``ValueError``
    before anything is computed. To train, pass the objective of
    :func:`flung_objective` and bind an ``EmbeddingDiffusionModel``.

    The table is the model's, and two models declare one:

    - :class:`~dlmkit.models.FlungModel`, the network of the published
      weights, with ``flung_method()`` and :func:`flung_sampler`. It is for
      inference only: its declaration does not round (it has no
      ``decode_logits``), so ``bind`` refuses the objective of
      :func:`flung_objective` with it.
    - :class:`~dlmkit.models.EmbeddingDiffusionModel` over a DDiT, a network
      of DLMKit's to train, with
      ``flung_method(objective=flung_objective(...))`` and
      :class:`~dlmkit.samplers.FLUNGSampler`. Nothing of the paper has been
      reproduced with it.

    Args:
        objective: The training objective, such as that of
            :func:`flung_objective`.
    """
    return DiffusionMethod(
        GaussianDiffusion(LinearGaussianSchedule()),
        SoftmaxParameterization(),
        InferenceOnlyObjective() if objective is None else objective,
    )


def flung_objective(
    *,
    vocab_size: int | None = None,
    embedding_dim: int | None = None,
    row_norm: float | None = None,
    time_mean: float | None = None,
) -> GaussianCrossEntropyObjective:
    """The objective that trains :func:`flung_method` over a learned embedding
    of fixed row norm: ``GaussianCrossEntropyObjective(0.5,
    LogitNormalMixtureTimeSampler(time_mean))``, the cross-entropy of the clean
    tokens with self-conditioning.

    Give either ``time_mean`` or the three values of the table. The three give
    ``time_mean = logit(t*)``, ``t*`` the decodability boundary
    ``decodability_boundary(row_norm, vocab_size, embedding_dim)``. The paper
    gives the mean only relative to a reference, ``mu(c) = mu_ref + ln(c /
    sqrt(D))`` (its Appendix A), with no value for ``mu_ref``, and uses the
    same mean at all model sizes; the alignment to the boundary and its
    computation for each table are DLMKit's choices.

    The table is the model's (``EmbeddingDiffusionModel`` holds it and
    declares it), and an objective reads nothing from a model when it is built,
    so the caller reads the values from the model's configuration::

        table = model.config.representation
        method = flung_method(
            objective=flung_objective(
                vocab_size=table.vocab_size,
                embedding_dim=table.embedding_dim,
                row_norm=table.row_norm,
            )
        )

    The paper's small-scale experiments have ``vocab_size=151936``,
    ``embedding_dim=768`` and ``row_norm=1.2``. The three values are used
    only to compute the time mean, and the objective keeps none of them: the
    Gaussian process declares no vocabulary or width, so ``bind`` cannot
    compare them with the model's table, and values that are not the model's
    bind without an error and only move the times.

    Args:
        vocab_size: The number of tokens of the table.
        embedding_dim: The width of the table and of the state.
        row_norm: The norm of every row of the table.
        time_mean: The location of the logit-normal body of the times, instead
            of the three values.

    Raises:
        ValueError: If neither ``time_mean`` nor all three values are given
            (the message names the missing ones); if ``time_mean`` is given
            with any of the three, which it would leave unused; if ``2
            ln(vocab_size) >= embedding_dim`` (the boundary is not defined);
            or if a value is out of its range (``row_norm`` must be positive
            and finite, ``vocab_size`` at least 2, ``embedding_dim`` at least
            1, ``time_mean`` finite).
        TypeError: If ``vocab_size`` or ``embedding_dim`` is not an integer,
            or ``row_norm`` or ``time_mean`` is not a real number.
    """
    table = {
        "vocab_size": vocab_size,
        "embedding_dim": embedding_dim,
        "row_norm": row_norm,
    }
    if time_mean is not None:
        given = [name for name, value in table.items() if value is not None]
        if given:
            raise ValueError(
                "flung_objective uses time_mean as it is, so it does not take the "
                f"table's values with it; given: {', '.join(given)}"
            )
    elif vocab_size is None or embedding_dim is None or row_norm is None:
        missing = [name for name, value in table.items() if value is None]
        raise ValueError(
            "flung_objective needs time_mean, or all of vocab_size, embedding_dim "
            f"and row_norm to compute it; missing: {', '.join(missing)}"
        )
    else:
        # The boundary's own check would name its argument, ``scale``.
        _positive_real("row_norm", row_norm)
        boundary = decodability_boundary(row_norm, vocab_size, embedding_dim)
        time_mean = math.log(boundary / (1 - boundary))
    return GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(time_mean))


def flung_sampler() -> FLUNGBlockSampler:
    """FLUNG's sampler: ``FLUNGBlockSampler(eos_token_id=151645,
    pad_token_id=151643)``, the publisher's generation routine for
    :class:`~dlmkit.models.FlungModel`, block by block, with its default
    settings (64 steps, an early stop after 4 unchanged steps, temperature 0.3,
    top-p 0.9, at most 2048 new tokens); the ids are those of the published
    tokenizer's ``<|im_end|>`` and the published configuration's padding.

    An :class:`~dlmkit.models.EmbeddingDiffusionModel` generates the whole
    sequence at once with :class:`~dlmkit.samplers.FLUNGSampler`, which has no
    published settings and so no function here."""
    return FLUNGBlockSampler(eos_token_id=151645, pad_token_id=151643)


def elf_method(*, objective: Objective | None = None) -> DiffusionMethod:
    """ELF (Embedded Language Flows; Hu et al., 2026): a flow in the space of a
    frozen T5 encoder, with a decoding head.

    The components:
    ``GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))`` (the path
    ``x_t = (1 - t) x_0 + 2 t noise``), ``X0Parameterization()`` and
    ``ELFObjective`` with the values of the published training: a row is
    decoded with probability 0.2, and otherwise denoised, self-conditioned with
    probability 0.5. The time ``t`` is the network's time input. The published
    training gives the network no padding mask, so
    ``mask_padding_in_denoiser=False``, which is not the default of
    ``ELFObjective``; the encoder and the losses use the mask.

    The method has no argument for a value of a model: the encoder, the
    normalisation of its states and the unembedding are the model's
    (:class:`~dlmkit.models.ELF` declares them), and the objective reads them
    there. The values above are not recorded in a model, so ``bind`` does not
    compare them with it.

    Args:
        objective: Another objective.
    """
    return DiffusionMethod(
        GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        X0Parameterization(),
        # Times in DLMKit's direction (t = 0 is data): ELF's own time runs from
        # noise to data, so its location -1.5 is 1.5 here.
        ELFObjective(
            decode_probability=0.2,
            self_condition_probability=0.5,
            min_time=0.05,
            time_mean=1.5,
            time_std=0.8,
            guidance_low=0.5,
            guidance_high=5.0,
            decode_signal_mean=0.8,
            decode_signal_std=0.8,
            decode_noise_scale=5.0,
            mask_padding_in_denoiser=False,
        )
        if objective is None
        else objective,
    )


def elf_sampler() -> ELFSampler:
    """ELF's sampler: ``ELFSampler(32, gamma=1.5, guidance_scale=3.0)``, 32
    steps and a decoding call (33 model calls). The guidance scale is an input
    of the network, so no call is made without guidance."""
    return ELFSampler(32, gamma=1.5, guidance_scale=3.0)
