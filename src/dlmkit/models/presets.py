"""Configurations of the validated methods (MDLM, SEDD, ELF), of FLUNG's
method (no published weights; nothing of it reproduced), and of the ports of
published models (LLaDA, Dream, Nemotron-Labs-Diffusion, DiffusionGemma, FLUNG 8B,
Nemotron-Labs-Sigma).

Each function returns a :class:`~dlmkit.models.DiffusionLanguageModelConfig`; build the
model with ``DiffusionLanguageModel(config)`` (random weights, nothing downloaded)
or load published weights with ``DiffusionLanguageModel.from_pretrained`` or
:func:`dlmkit.models.convert_checkpoint`.
With no arguments, MDLM, SEDD and ELF give the structure of the method's
published OpenWebText weights and the training configuration of the recorded
reference outputs (which approximates the papers' setups, checked against
them); LLaDA, Dream and Nemotron-Labs-Diffusion give the structure of
the published models and the masked-diffusion loss of fine-tuning;
DiffusionGemma, FLUNG 8B and Nemotron-Labs-Sigma give the structure of the
published networks for inference only (their objectives are there for
construction, and their losses raise). One part
can be replaced: the network's sizes by keyword, or the network, the schedule
or the objective whole; after building, ``model.swap(...)`` replaces any
component.

UDLM and Duo give the structure of their published weights and the settings
read in the publishers' code. Their networks, with the published weights,
were compared with the publishers' on the CPU in float32 (flash-attn's GPU
kernels replaced), and their sampler with the publishers' sampling loops on a
stand-in network (``docs/models/udlm-and-duo.md``).
"""

import copy
import math
from collections.abc import Mapping
from typing import Any, Literal, cast

from transformers import PreTrainedConfig
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit.functional.gaussian import decodability_boundary
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
)
from dlmkit.models.diffusion_language_model import (
    DiffusionLanguageModelConfig,
)
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.elf.configuration_elf import (
    T5_SMALL_ENCODER,
    T5_SMALL_REVISION,
    T5_SMALL_SOURCE,
    ELFConfig,
    ELFRepresentationConfig,
)
from dlmkit.models.embedding.configuration_embedding import (
    EmbeddingRepresentationConfig,
)
from dlmkit.models.flung.configuration_flung import FLUNGConfig
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronDiffusionConfig,
)
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronSigmaConfig,
)
from dlmkit.objectives import (
    BlockDiffusionObjective,
    D3PMObjective,
    ELFObjective,
    GaussianCrossEntropyObjective,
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
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion, UniformDiffusion
from dlmkit.samplers import (
    AnalyticScoreSampler,
    BlockDiffusionSampler,
    DreamSampler,
    ELFSampler,
    FLUNGBlockSampler,
    FLUNGSampler,
    InterpolatingAncestralSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronSigmaSampler,
    Sampler,
)
from dlmkit.schedules import (
    CosineGaussianSchedule,
    InterpolatingSchedule,
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogitNormalMixtureTimeSampler,
    LogLinearInterpolatingSchedule,
    TimeSampler,
    UniformTimeSampler,
)

GPT2_VOCAB_WITH_MASK = 50258
"""GPT-2's 50,257 tokens and the mask (absorbing) token, the vocabulary of the
published MDLM and SEDD weights."""

# The DDiT of the MDLM and SEDD OpenWebText models (MDLM's appendix D.4 and
# SEDD's small configuration).
_OWT_DDIT: dict[str, Any] = {
    "hidden_size": 768,
    "num_layers": 12,
    "num_heads": 12,
    "cond_dim": 128,
    "dropout": 0.1,
}


def _owt_ddit(
    vocab_size: int, time_conditioning: bool, options: Mapping[str, Any]
) -> DDiTConfig:
    """The DDiT of the OpenWebText presets, with ``options`` replacing its
    arguments."""
    arguments: dict[str, Any] = {
        **_OWT_DDIT,
        "time_conditioning": time_conditioning,
        **options,
    }
    return DDiTConfig(vocab_size=vocab_size, **arguments)


def _network(
    network: PreTrainedConfig | None,
    options: Mapping[str, Any],
    build: Any,
) -> PreTrainedConfig:
    if network is not None:
        if options:
            raise ValueError(
                "give either network or its options, not both: network was given "
                f"with {', '.join(sorted(options))}"
            )
        return network
    return build(**options)


def _vocab_size(vocab_size: int | None, network: PreTrainedConfig | None) -> int:
    if vocab_size is not None:
        return vocab_size
    if network is not None and getattr(network, "vocab_size", None) is not None:
        return network.vocab_size
    return GPT2_VOCAB_WITH_MASK


def mdlm_config(
    *,
    vocab_size: int | None = None,
    mask_token_id: int | None = None,
    network: PreTrainedConfig | None = None,
    schedule: InterpolatingSchedule | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """MDLM (Sahoo et al., 2024): masked diffusion, SUBS, the MDLM objective.

    With no arguments: ``DDiTConfig(vocab_size=50258, hidden_size=768,
    num_layers=12, num_heads=12, cond_dim=128, dropout=0.1,
    time_conditioning=False)``, ``MaskedDiffusion(LogLinearInterpolatingSchedule(
    eps=1e-3), mask_token_id=50257)``, ``SUBSParameterization()`` and
    ``MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))``
    (times drawn independently within ordered strata, the reference
    implementation's way: row ``i`` of a batch takes stratum ``i``, so the
    rows of each training batch must be exchangeable, as with shuffled data;
    sorted, length-grouped, unshuffled or streamed rows and a repeated fixed
    batch can bias the loss). To assign the strata to the rows at random
    instead, pass ``objective=MDLMObjective(UniformTimeSampler(eps=1e-3,
    independent_strata=True, permute_strata=True))``; the preset keeps the
    ordered strata. The default sampler (``config.sampler``) is
    ``MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5),
    final_step="argmax")``: the reference implementation's 1,000 updates over
    ``linspace(1, 1e-5, 1001)``, then the argmax of one more prediction for
    the masks left (1,001 model calls).

    Args:
        vocab_size: Number of token ids, the mask included; by default the
            network's (when given) or 50258.
        mask_token_id: The mask token; the last id by default.
        network: Another network configuration in place of the DDiT (its
            vocabulary must hold the mask token).
        schedule: Another schedule of the masked process.
        objective: Another objective.
        sampler: Another default sampler.
        **network_options: Arguments of ``DDiTConfig`` that replace the
            preset's (``hidden_size``, ``num_layers``, ``dropout``, ...).

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    size = _vocab_size(vocab_size, network)
    net = _network(
        network,
        network_options,
        lambda **options: _owt_ddit(size, False, options),
    )
    return DiffusionLanguageModelConfig(
        network=net,
        process=MaskedDiffusion(
            LogLinearInterpolatingSchedule(eps=1e-3) if schedule is None else schedule,
            size - 1 if mask_token_id is None else mask_token_id,
        ),
        parameterization=SUBSParameterization(),
        objective=(
            MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))
            if objective is None
            else objective
        ),
        sampler=(
            MaskedAncestralSampler(
                LinearTimeGrid(1000, t_end=1e-5), final_step="argmax"
            )
            if sampler is None
            else sampler
        ),
    )


def bd3lm_config(
    *,
    block_size: int = 4,
    vocab_size: int | None = None,
    mask_token_id: int | None = None,
    network: PreTrainedConfig | None = None,
    time_sampler: TimeSampler | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """BD3-LM (Arriola et al., 2025): block diffusion over masked diffusion.

    With no arguments: the DDiT layout of the released BD3-LM checkpoints
    (``DDiTConfig(vocab_size=50258, hidden_size=768, num_layers=12,
    num_heads=12, cond_dim=128, dropout=0.1, time_conditioning=False)``),
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    mask_token_id=50257)`` (the mask rate is ``t``, the publisher's linear
    schedule), ``SUBSParameterization()`` and
    ``BlockDiffusionObjective(4, UniformTimeSampler(eps=1e-3,
    independent_strata=True))``. With more than one block per row the
    objective permutes the blocks' times; with one block per row
    (``block_size`` equal to the training length) the strata are in row
    order, as in ``mdlm_config``, so the rows of each training batch must
    then be exchangeable, or the time sampler given ``permute_strata=True``
    (the preset keeps the ordered strata). The default sampler is
    ``BlockDiffusionSampler(block_size)`` (first hitting, no nucleus, float64
    draws; with ``objective`` a ``BlockDiffusionObjective``, its block size).
    Pass ``time_sampler`` (for example
    ``ClippedUniformTimeSampler(0.45, 0.95)``, the range stored in the
    released block-size-4 checkpoint) to train with a clipped range.

    The DDiT keeps the library's expression of the rotary frequencies
    (``rotary_frequencies="negative_power"``), while a published BD3-LM
    checkpoint is read with the publisher's (``"reciprocal"``). The
    publisher's expression is selected through the network options:
    ``bd3lm_config(rotary_frequencies="reciprocal")``.

    Args:
        block_size: Positions per block.
        vocab_size: Number of token ids, the mask included; by default the
            network's (when given) or 50258.
        mask_token_id: The mask token; the last id by default.
        network: Another network configuration in place of the DDiT (it must
            take structured masks, position ids and a time per position).
        time_sampler: The distribution of the block times.
        objective: Another objective (``block_size`` and ``time_sampler`` are
            then not used).
        sampler: Another default sampler.
        **network_options: Arguments of ``DDiTConfig`` that replace the
            preset's.

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    size = _vocab_size(vocab_size, network)
    net = _network(
        network,
        network_options,
        lambda **options: _owt_ddit(size, False, options),
    )
    chosen = (
        BlockDiffusionObjective(block_size, time_sampler)
        if objective is None
        else objective
    )
    return DiffusionLanguageModelConfig(
        network=net,
        process=MaskedDiffusion(
            LogLinearInterpolatingSchedule(eps=0.0),
            size - 1 if mask_token_id is None else mask_token_id,
        ),
        parameterization=SUBSParameterization(),
        objective=chosen,
        sampler=(
            BlockDiffusionSampler(
                chosen.block_size
                if isinstance(chosen, BlockDiffusionObjective)
                else block_size
            )
            if sampler is None
            else sampler
        ),
    )


def sedd_config(
    *,
    graph: Literal["absorbing", "uniform"] = "absorbing",
    vocab_size: int | None = None,
    network: PreTrainedConfig | None = None,
    schedule: InterpolatingSchedule | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """SEDD (Lou et al., 2024): score entropy on a log-score that the network
    outputs directly, the network conditioned on the total noise.

    With no arguments, the structure of the published SEDD small weights
    (``louaaron/sedd-small``; ``kuleshov-group/sedd-noeos-owt`` has the same):
    ``DDiTConfig(vocab_size=50258, hidden_size=768, num_layers=12,
    num_heads=12, cond_dim=128, dropout=0.1, time_conditioning=True)`` on the
    total noise (``time_input="total_noise"``), ``MaskedDiffusion(
    LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id=50257)``,
    ``LogScoreParameterization(scale_by_noise=True)`` and
    ``ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False),
    score_from="log_score")`` (independent uniform times, the reference
    implementation's way). The default sampler (``config.sampler``) is
    ``AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5),
    final_step="denoise")``: the reference implementation's 1,024 analytic
    updates over ``linspace(1, 1e-5, 1025)`` and a final denoising step (1,025
    model calls); ``sedd-noeos-owt`` publishes no sampling settings of its
    own, and gets the same.

    With ``graph="uniform"``: uniform diffusion over the whole vocabulary
    (``UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), vocab_size)``,
    no mask token) and ``LogScoreParameterization()`` (not scaled by the
    noise, which needs a mask token); the rest as above.

    Args:
        graph: ``"absorbing"`` or ``"uniform"``.
        vocab_size: Number of token ids; by default the network's (when given)
            or 50258. With ``"absorbing"`` the last id is the mask.
        network: Another network configuration in place of the DDiT.
        schedule: Another schedule of the process.
        objective: Another objective.
        sampler: Another default sampler.
        **network_options: Arguments of ``DDiTConfig`` that replace the
            preset's.

    Raises:
        ValueError: If ``graph`` is unknown, ``network`` is given with network
            options, or a value is rejected by its component.
    """
    size = _vocab_size(vocab_size, network)
    net = _network(
        network,
        network_options,
        lambda **options: _owt_ddit(size, True, options),
    )
    schedule = (
        LogLinearInterpolatingSchedule(eps=1e-3) if schedule is None else schedule
    )
    if graph == "absorbing":
        process: MaskedDiffusion | UniformDiffusion = MaskedDiffusion(
            schedule, size - 1
        )
        parameterization = LogScoreParameterization(scale_by_noise=True)
    elif graph == "uniform":
        process = UniformDiffusion(schedule, size)
        parameterization = LogScoreParameterization()
    else:
        raise ValueError(f"graph must be 'absorbing' or 'uniform', got {graph!r}")
    return DiffusionLanguageModelConfig(
        network=net,
        process=process,
        parameterization=parameterization,
        objective=(
            ScoreEntropyObjective(
                UniformTimeSampler(eps=1e-3, low_discrepancy=False),
                score_from="log_score",
            )
            if objective is None
            else objective
        ),
        sampler=(
            AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5), final_step="denoise")
            if sampler is None
            else sampler
        ),
        time_input="total_noise",
    )


_BERT_UNCASED_VOCAB = 30522
"""The vocabulary of ``bert-base-uncased``, UDLM's LM1B tokenizer."""

_GPT2_VOCAB_WITH_PAD = 50258
"""GPT-2's 50,257 tokens and the ``[PAD]`` token Duo's data pipeline adds
(id 50257). Under uniform diffusion it is an ordinary state, not a mask."""


def _uniform_plug_in(
    default_vocab_size: int,
    vocab_size: int | None,
    network: PreTrainedConfig | None,
    schedule: InterpolatingSchedule | None,
    objective: Objective | None,
    sampler: Sampler,
    network_options: Mapping[str, Any],
) -> DiffusionLanguageModelConfig:
    """Uniform diffusion read with the plug-in parameterization, the network
    conditioned on the total noise: the method shared by UDLM and Duo."""
    if vocab_size is not None:
        size = vocab_size
    elif network is not None and getattr(network, "vocab_size", None) is not None:
        size = network.vocab_size
    else:
        size = default_vocab_size
    net = _network(
        network,
        network_options,
        lambda **options: _owt_ddit(
            size, True, {"rotary_frequencies": "reciprocal", **options}
        ),
    )
    schedule = (
        LogLinearInterpolatingSchedule(eps=1e-3) if schedule is None else schedule
    )
    return DiffusionLanguageModelConfig(
        network=net,
        process=UniformDiffusion(schedule, size),
        parameterization=PlugInParameterization(),
        objective=(
            ScoreEntropyObjective(
                UniformTimeSampler(eps=1e-3, low_discrepancy=True),
                score_from="log_score",
            )
            if objective is None
            else objective
        ),
        sampler=sampler,
        time_input="total_noise",
    )


def udlm_config(
    *,
    vocab_size: int | None = None,
    network: PreTrainedConfig | None = None,
    schedule: InterpolatingSchedule | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """UDLM (Schiff et al., 2025): uniform diffusion, the network's output read
    as the plug-in prediction of the clean token, the network conditioned on
    the total noise.

    With no arguments, the structure of the published LM1B weights
    (``kuleshov-group/udlm-lm1b``): ``DDiTConfig(vocab_size=30522,
    hidden_size=768, num_layers=12, num_heads=12, cond_dim=128, dropout=0.1,
    time_conditioning=True, rotary_frequencies="reciprocal")`` on the total
    noise (``time_input="total_noise"``), ``UniformDiffusion(
    LogLinearInterpolatingSchedule(eps=1e-3), 30522)`` over the whole
    vocabulary of ``bert-base-uncased`` (its special tokens are ordinary
    states; there is no mask), ``PlugInParameterization()`` and
    ``ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=True),
    score_from="log_score")`` (one shared uniform draw, stratified over the
    batch, as the publisher's antithetic sampling). The default sampler
    (``config.sampler``) is ``InterpolatingAncestralSampler(LinearTimeGrid(128,
    t_end=1e-5), final_step="stop")``: the publisher's 128 ancestral steps over
    ``linspace(1, 1e-5, 129)`` in the model's precision, ending at ``1e-5``
    with no further call (128 model calls). The context of the published
    weights is 128 tokens.

    Args:
        vocab_size: Number of token ids; by default the network's (when given)
            or 30522.
        network: Another network configuration in place of the DDiT.
        schedule: Another schedule of the process.
        objective: Another objective.
        sampler: Another default sampler.
        **network_options: Arguments of ``DDiTConfig`` that replace the
            preset's.

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    return _uniform_plug_in(
        _BERT_UNCASED_VOCAB,
        vocab_size,
        network,
        schedule,
        objective,
        InterpolatingAncestralSampler(
            LinearTimeGrid(128, t_end=1e-5), final_step="stop"
        )
        if sampler is None
        else sampler,
        network_options,
    )


def duo_config(
    *,
    vocab_size: int | None = None,
    network: PreTrainedConfig | None = None,
    schedule: InterpolatingSchedule | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """Duo (Sahoo et al., 2025) as published before distillation: the method
    of :func:`udlm_config` on OpenWebText.

    With no arguments, the structure of the published weights
    (``s-sahoo/duo``; ``s-sahoo/duo-distilled`` has the same):
    ``DDiTConfig(vocab_size=50258, hidden_size=768, num_layers=12,
    num_heads=12, cond_dim=128, dropout=0.1, time_conditioning=True,
    rotary_frequencies="reciprocal")`` on the total noise,
    ``UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), 50258)`` over
    GPT-2's tokens and the ``[PAD]`` token (id 50257) the publisher's data
    pipeline adds, which is an ordinary state under uniform diffusion, not a
    mask; ``PlugInParameterization()`` and the objective of
    :func:`udlm_config`. The default sampler is
    ``InterpolatingAncestralSampler(LinearTimeGrid(1024, t_end=1e-5),
    sampling_dtype="float64", final_step="denoise")``: ancestral steps over
    ``linspace(1, 1e-5, 1025)`` in float64, as the publisher's sampling, and
    a final ancestral step from ``1e-5`` to ``0``, a draw from the prediction
    at every position (1,025 model calls). 1,024 is the paper's base setting
    (it reports ``T`` from 8 to 1,024 and speed-ups from 1,024 steps); the
    publisher's configuration defaults to 1,000. For ``duo-distilled``,
    the publisher's example uses 8 steps with ``final_step="greedy"``. The
    context of the published weights is 1,024 tokens.

    Args:
        vocab_size: Number of token ids; by default the network's (when given)
            or 50258.
        network: Another network configuration in place of the DDiT.
        schedule: Another schedule of the process.
        objective: Another objective.
        sampler: Another default sampler.
        **network_options: Arguments of ``DDiTConfig`` that replace the
            preset's.

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    return _uniform_plug_in(
        _GPT2_VOCAB_WITH_PAD,
        vocab_size,
        network,
        schedule,
        objective,
        InterpolatingAncestralSampler(
            LinearTimeGrid(1024, t_end=1e-5),
            sampling_dtype="float64",
            final_step="denoise",
        )
        if sampler is None
        else sampler,
        network_options,
    )


def _elf_objective() -> ELFObjective:
    # Times in DLMKit's direction (t = 0 is data): ELF's sigmoid(N(-1.5, 0.8^2))
    # from noise to data is sigmoid(N(1.5, 0.8^2)). The publishers' training
    # noises padded positions and gives the network no padding mask; the
    # encoder and the losses still use it.
    return ELFObjective(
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


def elf_config(
    *,
    encoder: T5Config | Mapping[str, Any] | None = None,
    encoder_source: str | None = None,
    encoder_revision: str | None = None,
    vocab_size: int = 32100,
    allow_random_encoder: bool = False,
    network: ELFConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """ELF (Hu et al., 2026): a flow in a frozen T5 encoder's space, with a
    decoding head.

    With no arguments, the structure of the published ELF-B weights for
    OpenWebText and the configuration of their training:

    - representation: ``ELFRepresentationConfig`` with T5-small's encoder
      referenced by source (``google-t5/t5-small`` at revision ``df1b051``,
      read by ``from_pretrained``, not saved with the model),
      ``vocab_size=32100``, ``latent_mean=0.0``, ``latent_std=0.2``;
    - network: ``ELFConfig(embedding_dim=512, hidden_size=768, num_layers=12,
      num_heads=12, max_position_embeddings=1024, bottleneck_dim=128)``;
    - process: ``GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))``;
    - parameterization: ``X0Parameterization()``;
    - objective: ``ELFObjective`` with the published training's values and
      ``mask_padding_in_denoiser=False``;
    - default sampler (``config.sampler``): ``ELFSampler(32, gamma=1.5,
      guidance_scale=3.0)``, the publishers' unconditional 32-step stochastic
      configuration (their 64-step one uses ``gamma=1.0``).

    Args:
        encoder: Another T5 configuration of the encoder. Then the encoder is
            part of the model's weights unless ``encoder_source`` is given.
        encoder_source: The pretrained encoder to reference (a Hub repository
            or a local directory); by default T5-small's when ``encoder`` is
            not given.
        encoder_revision: Its revision; by default T5-small's when the source
            is T5-small's.
        vocab_size: Number of tokens of the unembedding.
        allow_random_encoder: Let the representation encode with random
            encoder weights (for tests with a tiny random encoder); see
            ``ELFRepresentationConfig``.
        network: Another ``ELFConfig``; its ``embedding_dim`` must be the
            encoder's width.
        objective: Another objective.
        sampler: Another default sampler.
        **network_options: Arguments of ``ELFConfig`` that replace the
            preset's (``hidden_size``, ``num_layers``, ``num_heads``,
            ``max_position_embeddings``, ``bottleneck_dim``).

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    if encoder is None:
        encoder = T5Config(**T5_SMALL_ENCODER)
        if encoder_source is None:
            encoder_source = T5_SMALL_SOURCE
            if encoder_revision is None:
                encoder_revision = T5_SMALL_REVISION
    representation = ELFRepresentationConfig(
        encoder=encoder,
        vocab_size=vocab_size,
        latent_mean=0.0,
        latent_std=0.2,
        encoder_source=encoder_source,
        encoder_revision=encoder_revision,
        allow_random_encoder=allow_random_encoder,
    )
    width = int(representation.encoder.d_model)
    net = _network(
        network,
        network_options,
        lambda **options: ELFConfig(**{"embedding_dim": width, **options}),
    )
    return DiffusionLanguageModelConfig(
        network=net,
        representation=representation,
        process=GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        parameterization=X0Parameterization(),
        objective=_elf_objective() if objective is None else objective,
        sampler=(
            ELFSampler(32, gamma=1.5, guidance_scale=3.0)
            if sampler is None
            else sampler
        ),
    )


_QWEN3_VOCAB = 151936
"""The vocabulary of the Qwen3 tokenizer, the one of FLUNG's experiments."""


def _from_network(
    value: int | None, network: PreTrainedConfig | None, name: str, default: int
) -> int:
    """``value``, else the given network's attribute ``name``, else
    ``default``."""
    if value is not None:
        return value
    if network is not None and getattr(network, name, None) is not None:
        return getattr(network, name)
    return default


def flung_config(
    *,
    vocab_size: int | None = None,
    embedding_dim: int | None = None,
    row_norm: float = 1.2,
    unit_norm_init: bool = False,
    time_mean: float | None = None,
    network: PreTrainedConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """FLUNG (Abdessaied et al., 2026, "Towards Training Your Language Flow
    Model from Scratch"): a flow over a learned embedding of fixed row norm,
    trained with the cross-entropy of the clean tokens and self-conditioning.

    No published weights are read, and nothing of the paper has been
    reproduced with this configuration. With no arguments it has the shape of
    the paper's small-scale experiments (its section 4: 12 layers of width
    768, ``d_e = 768``, the Qwen3 tokenizer's 151,936 tokens, row norm
    ``c = 1.2``, self-conditioning with probability 0.5):

    - representation: ``EmbeddingRepresentationConfig(vocab_size,
      embedding_dim, row_norm=1.2)``; its rows start ``N(0, 1)`` and are
      normalised when read; ``unit_norm_init=True`` starts them at norm 1,
      as the publisher's code does;
    - network: ``DDiTConfig(vocab_size, embedding_dim=embedding_dim,
      output="logits", self_condition=True, hidden_size=768, num_layers=12,
      num_heads=12, cond_dim=128, dropout=0.1, time_conditioning=True)``; the
      head count, ``cond_dim`` and dropout are those of the MDLM OpenWebText
      DDiT, DLMKit's choice where the paper does not state them;
    - process: ``GaussianDiffusion(LinearGaussianSchedule())``, the paper's
      path ``x_t = (1 - t) x_0 + t noise``;
    - parameterization: ``SoftmaxParameterization()``;
    - objective: ``GaussianCrossEntropyObjective(0.5,
      LogitNormalMixtureTimeSampler(time_mean))`` with the paper's tails and
      body width. The paper gives the body's mean only relative to a
      reference, ``mu(c) = mu_ref + ln(c / sqrt(D))`` (its Appendix A), with
      no value for ``mu_ref``, and uses the same mean at all model sizes.
      ``time_mean=None`` takes ``logit(t*)``, ``t*`` the decodability
      boundary (``decodability_boundary(row_norm, vocab_size,
      embedding_dim)``; -1.4196 with the defaults), computed again for each
      ``row_norm``, ``vocab_size`` and ``embedding_dim``: both the alignment
      to the boundary and the recomputation are DLMKit's choices;
    - default sampler (``config.sampler``): ``FLUNGSampler(LinearTimeGrid(128,
      t_end=0.01))`` (``gamma = 5``, temperature 1, top-p 1). The paper's
      small-scale experiments sample with a 64-step Euler ODE on times drawn
      as quantiles of the training distribution, at temperature 1.0 and
      top-p 0.9, which is not implemented; its 1B and 8B models use this
      stochastic sampler on a linear grid per block with ``gamma = 5``,
      temperature 0.3 and top-p 0.9, with 128 steps per block by default
      (the 1B models also with 64, 32 and 16; the 8B base and the 8B
      teacher with 128; the released, distilled 8B model with 64 or 32,
      and 64 is the default of its published generation settings). The
      linear grid of 128 steps and ``gamma = 5`` are taken from those
      larger models' default settings and applied here to the whole
      sequence at once. Temperature 1, top-p 1
      (the estimate the objective trains the self-conditioning input with)
      and ``t_end = 0.01`` are DLMKit's choices.

    Args:
        vocab_size: Number of tokens of the embedding and the network's head;
            by default the network's (when given) or 151,936.
        embedding_dim: The width ``D`` of the embedding and of the state; by
            default the network's (when given) or 768.
        row_norm: The norm ``c`` of every embedding row.
        unit_norm_init: Start the stored rows at norm 1
            (``EmbeddingRepresentationConfig(unit_norm_init=...)``).
        time_mean: The location of the time distribution's logit-normal body;
            ``None`` is ``logit(t*)`` as above. Not used when ``objective`` is
            given.
        network: Another network configuration in place of the DDiT; it must
            read continuous states of width ``embedding_dim``, return logits
            over ``vocab_size`` tokens and declare ``self_condition``.
        objective: Another objective.
        sampler: Another default sampler.
        **network_options: Arguments of ``DDiTConfig`` that replace the
            preset's.

    Raises:
        ValueError: If ``network`` is given with network options, ``time_mean``
            is ``None`` with ``2 ln(vocab_size) >= embedding_dim`` (the
            boundary is not defined; give ``time_mean``), or a value is
            rejected by its component.
    """
    vocab_size = _from_network(vocab_size, network, "vocab_size", _QWEN3_VOCAB)
    embedding_dim = _from_network(embedding_dim, network, "embedding_dim", 768)
    net = _network(
        network,
        network_options,
        lambda **options: _owt_ddit(
            vocab_size,
            True,
            {
                "embedding_dim": embedding_dim,
                "output": "logits",
                "self_condition": True,
                **options,
            },
        ),
    )
    if objective is None:
        objective = _flung_objective(time_mean, row_norm, vocab_size, embedding_dim)
    return DiffusionLanguageModelConfig(
        network=net,
        representation=EmbeddingRepresentationConfig(
            vocab_size,
            embedding_dim,
            row_norm=row_norm,
            unit_norm_init=unit_norm_init,
        ),
        process=GaussianDiffusion(LinearGaussianSchedule()),
        parameterization=SoftmaxParameterization(),
        objective=objective,
        sampler=(
            FLUNGSampler(LinearTimeGrid(128, t_end=0.01))
            if sampler is None
            else sampler
        ),
    )


def _flung_objective(
    time_mean: float | None, row_norm: float, vocab_size: int, embedding_dim: int
) -> GaussianCrossEntropyObjective:
    """The objective of :func:`flung_config`: ``time_mean=None`` is
    ``logit(t*)``, ``t*`` the decodability boundary."""
    if time_mean is None:
        boundary = decodability_boundary(row_norm, vocab_size, embedding_dim)
        time_mean = math.log(boundary / (1 - boundary))
    return GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(time_mean))


_FLUNG_8B_ROW_NORM = 1.2
"""The norm of the embedding rows of the published FLUNG 8B checkpoint (its
``config.json``'s ``embed_scale``)."""
_FLUNG_8B_END_OF_TURN = 151645
"""``<|im_end|>`` of the published tokenizer, the end token of the
publisher's generation routine (its default)."""
_FLUNG_8B_PADDING = 151643
"""The ``pad_token_id`` of the published configuration."""


def flung_8b_config(
    *,
    network: FLUNGConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """FLUNG 8B (Abdessaied et al., 2026, "Towards Training Your Language Flow
    Model from Scratch"; ``black-forest-labs/flung-8b``), for inference:
    DLMKit's network of the published weights with FLUNG's flow over a
    learned embedding of fixed row norm. Not for training.

    With no arguments, the structure of the published checkpoint:

    - network: ``FLUNGConfig()`` (151,936 tokens, width 3584, 34 layers, 56
      heads, MLP width 9600);
    - representation: ``EmbeddingRepresentationConfig(vocab_size,
      hidden_size, row_norm=1.2)``, the published embedding table (read into
      it from the checkpoint's ``embed_table.weight``), whose rows are
      normalised and scaled to 1.2 when read;
    - process: ``GaussianDiffusion(LinearGaussianSchedule())``, the path
      ``x_t = (1 - t) x_0 + t noise``;
    - parameterization: ``SoftmaxParameterization()`` (the network returns
      the publisher's logits).

    The objective, by default that of :func:`flung_config`
    (``GaussianCrossEntropyObjective(0.5,
    LogitNormalMixtureTimeSampler(logit(t*)))``, ``t*`` the decodability
    boundary for this vocabulary and width), is there only because the
    composed model needs one. It is not the publisher's training (the
    published weights are distilled and trained with reinforcement
    learning, none of which is implemented), and computing the loss raises
    ``ValueError``: the objective's noisy states carry no target time, and
    the network refuses a state with a positive time and no target time
    before it computes anything, as the publisher's generation always
    passes one. The same holds for another objective that does not set
    ``target_time``.

    The default sampler (``config.sampler``) is the publisher's generation
    routine with its default settings, ``FLUNGBlockSampler(eos_token_id=151645,
    pad_token_id=151643)`` (64 steps, early stop after 4 unchanged steps,
    temperature 0.3, top-p 0.9, at most 2048 new tokens; the end token is
    ``<|im_end|>`` of the published tokenizer, and the padding the published
    configuration's ``pad_token_id``). The published checkpoint is not
    output-validated.

    Args:
        network: Another ``FLUNGConfig``; the representation takes its
            ``vocab_size`` and ``hidden_size``.
        objective: Another objective (see above: the loss raises unless it
            builds states with a target time).
        sampler: Another default sampler.
        **network_options: Arguments of ``FLUNGConfig`` that replace the
            preset's.

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    net = cast(FLUNGConfig, _network(network, network_options, FLUNGConfig))
    return DiffusionLanguageModelConfig(
        network=net,
        representation=EmbeddingRepresentationConfig(
            net.vocab_size, net.hidden_size, row_norm=_FLUNG_8B_ROW_NORM
        ),
        process=GaussianDiffusion(LinearGaussianSchedule()),
        parameterization=SoftmaxParameterization(),
        objective=(
            _flung_objective(None, _FLUNG_8B_ROW_NORM, net.vocab_size, net.hidden_size)
            if objective is None
            else objective
        ),
        sampler=(
            FLUNGBlockSampler(
                eos_token_id=_FLUNG_8B_END_OF_TURN, pad_token_id=_FLUNG_8B_PADDING
            )
            if sampler is None
            else sampler
        ),
    )


def _masked_diffusion_fine_tuning(
    network: PreTrainedConfig, objective: Objective | None, sampler: Sampler | None
) -> DiffusionLanguageModelConfig:
    # The loss of LLaDA's pre-training and fine-tuning (Nie et al., 2025,
    # eq. 3 and the published training guidelines): a mask ratio ``p`` drawn
    # uniformly from ``[eps, 1]`` with ``eps = 1e-3``, each token masked with
    # probability ``p``, the cross-entropy of the masked tokens over the whole
    # vocabulary weighted by ``1 / p``. With ``alpha(t) = 1 - t`` the mask
    # ratio is ``t`` itself, the MDLM weight ``-alpha'(t) / (1 - alpha(t))``
    # is ``1 / t``, and the softmax parameterization keeps the mask token in
    # the normalisation, as their cross-entropy does.
    return DiffusionLanguageModelConfig(
        network=network,
        process=MaskedDiffusion(
            LogLinearInterpolatingSchedule(eps=0.0), network.mask_token_id
        ),
        parameterization=SoftmaxParameterization(),
        objective=(
            MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))
            if objective is None
            else objective
        ),
        sampler=sampler,
    )


def llada_config(
    *,
    network: LLaDAConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """LLaDA (Nie et al., 2025): DLMKit's port of the LLaDA network with
    masked diffusion and LLaDA's training loss.

    With no arguments, the structure of the published LLaDA-8B models
    (``GSAI-ML/LLaDA-8B-Base``, ``GSAI-ML/LLaDA-8B-Instruct``):
    ``LLaDAConfig()`` (32 layers, width 4096, 126,464 token ids, mask token
    126336, sequences of up to 4096 positions),
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    mask_token_id=126336)`` (``alpha(t) = 1 - t``: the mask ratio is ``t``),
    ``SoftmaxParameterization()`` and ``MDLMObjective(UniformTimeSampler(
    eps=1e-3, low_discrepancy=False))``. The loss is LLaDA's: mask ratios
    drawn independently and uniformly from ``[1e-3, 1]``, the cross-entropy
    of the masked tokens over the whole vocabulary weighted by the inverse
    of the ratio, divided by the number of scored tokens (the sequence
    length times the batch size in pre-training; prompts given as context
    positions, labels of ``-100``, are kept clean and not scored).

    The preset's objective uses the default normalisation (``"token"``):
    the batch's summed loss divided by its number of scored tokens. LLaDA's
    supervised fine-tuning divides each sequence's loss by its own response
    length before averaging over the batch; pass
    ``objective=MDLMObjective(UniformTimeSampler(eps=1e-3,
    low_discrepancy=False), normalization="sequence")`` for that form
    (``docs/models/llada-and-dream.md``). The two agree when the responses
    have equal lengths.

    Build with random weights: ``DiffusionLanguageModel(llada_config(...))``; load
    the published weights with ``DiffusionLanguageModel.from_pretrained``.

    Args:
        network: Another ``LLaDAConfig``.
        objective: Another objective.
        sampler: Another default sampler (``config.sampler``); by default
            ``LLaDASampler()``, the defaults of LLaDA's published routine
            ``generate`` (128 steps, one block, temperature 0, low-confidence
            remasking), whose tokens it reproduces on the published weights.
        **network_options: Arguments of ``LLaDAConfig`` that replace the
            defaults (``num_hidden_layers``, ``hidden_size``, ...).

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    net = _network(network, network_options, LLaDAConfig)
    return _masked_diffusion_fine_tuning(
        net, objective, LLaDASampler() if sampler is None else sampler
    )


def dream_config(
    *,
    network: DreamConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """Dream (Ye et al., 2025): DLMKit's port of the Dream network with masked
    diffusion and the masked-diffusion loss.

    With no arguments, the structure of the published Dream-7B models
    (``Dream-org/Dream-v0-Base-7B``, ``Dream-org/Dream-v0-Instruct-7B``):
    ``DreamConfig()`` (Qwen2.5-7B's shape, 152,064 token ids, mask token
    151666, outputs shifted to their positions), with the process,
    parameterization and objective of :func:`llada_config` (``alpha(t) = 1 -
    t``, the softmax parameterization, the MDLM objective weighting the
    masked tokens' cross-entropy by ``1 / t``, ``t`` uniform on ``[1e-3,
    1]``).

    The preset's objective keeps the ``1 / t`` weight and the default
    normalisation. Dream's published SFT code weights each masked token by
    its context-adaptive weight (CART) instead of ``1 / t`` and divides by
    the number of masked tokens; pass ``objective=MDLMObjective(cart_p=0.1,
    normalization="masked")`` for that form
    (``docs/models/llada-and-dream.md``, which also lists what differs).

    Args:
        network: Another ``DreamConfig``.
        objective: Another objective.
        sampler: Another default sampler (``config.sampler``); by default
            ``DreamSampler()``, what Dream's published routine
            ``diffusion_generate`` uses without a generation configuration
            (512 steps, ``eps=1e-3``, the ``"origin"`` algorithm,
            temperature 1, ``top_k=50``), whose tokens it reproduces on the
            published weights.
        **network_options: Arguments of ``DreamConfig`` that replace the
            defaults.

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    net = _network(network, network_options, DreamConfig)
    return _masked_diffusion_fine_tuning(
        net, objective, DreamSampler() if sampler is None else sampler
    )


def diffucoder_config(
    *,
    network: DreamConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """DiffuCoder (Gong et al., 2025): the Dream network and model of
    :func:`dream_config`, with the default sampler of DiffuCoder's generation
    routine.

    The published DiffuCoder-7B models (``apple/DiffuCoder-7B-Base``,
    ``apple/DiffuCoder-7B-Instruct``, ``apple/DiffuCoder-7B-cpGRPO``) ship
    Dream's network code unchanged and a copy of Dream's routine
    ``diffusion_generate`` that differs in one respect: it ends its time grid
    at ``1e-12`` whatever ``eps`` it is given. The structure, process,
    parameterization and objective are those of :func:`dream_config`.

    Args:
        network: Another ``DreamConfig``.
        objective: Another objective.
        sampler: Another default sampler (``config.sampler``); by default
            ``DreamSampler(eps=1e-12)``, what DiffuCoder's routine uses
            without a generation configuration (512 steps, the ``"origin"``
            algorithm, temperature 1, ``top_k=50``, the grid ending at
            ``1e-12``), whose tokens it reproduces on the published weights.
            A sampler that reproduces the routine with other settings (the
            publishers' recommended ones, for instance) keeps ``eps=1e-12``.
        **network_options: Arguments of ``DreamConfig`` that replace the
            defaults.

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    net = _network(network, network_options, DreamConfig)
    return _masked_diffusion_fine_tuning(
        net, objective, DreamSampler(eps=1e-12) if sampler is None else sampler
    )


def nemotron_diffusion_config(
    *,
    network: NemotronDiffusionConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """Nemotron-Labs-Diffusion (NVIDIA, 2026): DLMKit's port of the network in
    its diffusion mode (bidirectional attention) with masked diffusion and
    the masked-diffusion loss of its bidirectional paradigm.

    With no arguments, the structure of the published 8B Instruct model
    (``nvidia/Nemotron-Labs-Diffusion-8B``): ``NemotronDiffusionConfig()``
    (34 layers, width 4096, 131,072 token ids, mask token 100),
    ``MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0),
    mask_token_id=100)`` (``alpha(t) = 1 - t``: the mask ratio is ``t``),
    ``SoftmaxParameterization()`` and ``MDLMObjective(UniformTimeSampler(
    eps=1e-3, low_discrepancy=False))``: the diffusion loss of the published
    code's bidirectional paradigm, LLaDA's (a mask ratio drawn uniformly from
    ``[1e-3, 1]``, the masked tokens' cross-entropy weighted by its inverse).

    No default sampler (``config.sampler`` is None). The publishers decode
    block by block with a causal cache of the prefix, a first token of each
    block predicted autoregressively, threshold unmasking and an early stop
    at the end-of-sequence token;
    :class:`~dlmkit.samplers.NemotronDiffusionSampler` follows that routine.
    It was compared with the routine on the published 8B Instruct weights,
    on four fixed sets of single-row runs, each judged by a criterion fixed
    before its runs (``docs/validation/published-ports.md``). The first CPU
    set (float32) and the first GPU confirmation set (bfloat16) are recorded
    as fails, and remain so. After changes to how the port passes its
    attention, a second CPU set and a second GPU confirmation set passed in
    the cached form (``use_cache=True``): every paired call gave the
    routine's logits bit for bit. On the GPU the uncached form was not
    judged. Batches of more than one row and the other published
    checkpoints were not compared.

    A masked sampler over the whole canvas also runs on this network
    (``sampler.sample(model, ...)``), but it is not the publishers' routine
    and the quality of its outputs is unverified.

    The publishers' joint training loss, an autoregressive loss plus a
    weighted block-diffusion loss computed in one forward pass over the noisy
    and the clean sequence, is not the default; pass it as ``objective``:
    ``BlockDiffusionObjective(block_size, UniformTimeSampler(eps=1e-3,
    low_discrepancy=False), clean_stream="causal", time_per="row",
    ar_weight=1.0, diffusion_weight=0.3)``. It differs from the publishers'
    training in its normalisation (each term per its own counted tokens) and
    in which positions the autoregressive term counts
    (``docs/models/nemotron-labs-diffusion.md``).

    Args:
        network: Another ``NemotronDiffusionConfig``.
        objective: Another objective.
        sampler: A default sampler (``config.sampler``); None by default.
        **network_options: Arguments of ``NemotronDiffusionConfig`` that
            replace the defaults.

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    net = _network(network, network_options, NemotronDiffusionConfig)
    return _masked_diffusion_fine_tuning(net, objective, sampler)


# The text network of google/diffusiongemma-26B-A4B-it (its config.json's
# text_config): 30 layers, five sliding-window layers to one full-attention
# layer, 128 experts of which 8 are used.
_DIFFUSION_GEMMA_26B_TEXT: dict[str, Any] = {
    "vocab_size": 262144,
    "hidden_size": 2816,
    "intermediate_size": 2112,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 256,
    "global_head_dim": 512,
    "num_global_key_value_heads": 2,
    "hidden_activation": "gelu_pytorch_tanh",
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "sliding_window": 1024,
    "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 5,
    "rope_parameters": {
        "full_attention": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
            "rope_type": "proportional",
        },
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
    "final_logit_softcapping": 30.0,
    "num_experts": 128,
    "top_k_experts": 8,
    "moe_intermediate_size": 704,
    "use_bidirectional_attention": "vision",
    "pad_token_id": 0,
    "bos_token_id": 2,
    "eos_token_id": 1,
}


def _diffusion_gemma_26b(**options: Any) -> DiffusionGemmaConfig:
    arguments: dict[str, Any] = {
        "text_config": copy.deepcopy(_DIFFUSION_GEMMA_26B_TEXT),
        "canvas_length": 256,
        "eos_token_id": [1, 106],
        **options,
    }
    return DiffusionGemmaConfig(**arguments)


def diffusion_gemma_config(
    *,
    network: DiffusionGemmaConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """DiffusionGemma (arXiv:2608.00146), text only, for inference: DLMKit's
    port of the DiffusionGemma network with uniform diffusion. Not for
    training.

    With no arguments, the structure of the published text network
    (``google/diffusiongemma-26B-A4B-it``): ``DiffusionGemmaConfig`` with its
    ``text_config`` (30 layers of width 2816, five sliding-window layers of
    window 1024 to one full-attention layer, 128 experts of which 8 are
    used, 262,144 token ids, the soft cap 30), a canvas of 256 positions and
    the end-of-sequence ids ``[1, 106]``;
    ``UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), vocab_size)``
    (``alpha(t) = 1 - t``: each token is replaced by a uniformly drawn one
    with probability ``t``) and ``SoftmaxParameterization()`` (the network
    returns the publisher's logits after the soft cap).

    The objective, ``D3PMObjective()`` by default, is there only because the
    composed model needs one. It is not the publisher's training objective
    (the paper's encoder and decoder losses over a clean and a noisy
    stream, not implemented), and this network computes only the state of a
    clean prefix followed by one canvas, with one time per position: the
    objective's states have one time per row, so computing the loss raises
    ``ValueError``: the objective draws the times and corrupts the input,
    and the network refuses the state before its encoder or decoder runs.
    The same holds for another objective that does not build that state.

    No default sampler (``config.sampler`` is None). The publisher's
    generation routine is :class:`~dlmkit.samplers.DiffusionGemmaSampler`
    (its defaults are the publisher's generation settings); pass it as
    ``sampler`` here, to ``model.generate``, or call it directly.

    Args:
        network: Another ``DiffusionGemmaConfig``.
        objective: Another objective (see above: the loss raises unless it
            builds the network's one accepted state).
        sampler: A default sampler (``config.sampler``); None by default.
        **network_options: Arguments of ``DiffusionGemmaConfig`` that
            replace the preset's (``text_config`` replaces the whole text
            configuration).

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    net = _network(network, network_options, _diffusion_gemma_26b)
    text = cast(DiffusionGemmaConfig, net).get_text_config()
    return DiffusionLanguageModelConfig(
        network=net,
        process=UniformDiffusion(
            LogLinearInterpolatingSchedule(eps=0.0), text.vocab_size
        ),
        parameterization=SoftmaxParameterization(),
        objective=D3PMObjective() if objective is None else objective,
        sampler=sampler,
    )


def nemotron_sigma_config(
    *,
    network: NemotronSigmaConfig | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLanguageModelConfig:
    """Nemotron-Labs-Sigma (NVIDIA, 2026, arXiv:2610.02665), for inference:
    DLMKit's port of the network, which denoises a Gaussian state in a
    16-dimensional space of token embeddings block by block. Not for
    training.

    With no arguments, the structure of the published 8B Base network
    (``nvidia/Nemotron-Labs-Sigma-8B``): ``NemotronSigmaConfig()`` (34
    layers, width 4096, 131,072 token ids, 4096 positions, the embedding
    width 16); ``GaussianDiffusion(CosineGaussianSchedule())``, a nominal
    variance-preserving process (the publisher's generation has no time,
    only the noise level ``gamma``; the cosine schedule's time ``t``
    corresponds to ``gamma = 2 log tan(pi t / 2)``, and the network reads
    ``t`` only to tell the clean positions, of time 0, from the noisy ones);
    and ``SoftmaxParameterization()`` (the network returns logits). No
    representation: the network holds the embedding table and reads it
    itself (:meth:`~dlmkit.models.NemotronSigmaModel.normalized_embedding_matrix`).

    The objective, ``InferenceOnlyObjective()`` by default, is there only
    because the composed model needs one: computing the loss raises
    ``ValueError``. The publisher's training is not implemented.

    The default sampler (``config.sampler``) is the publisher's generation
    with its default settings, ``NemotronSigmaSampler()`` (the ancestral
    method, 32 steps, blocks of 64, score temperature 0.75, no guidance, the
    learned noise-level ends, 128 new tokens). ``from_pretrained`` of a
    distilled checkpoint replaces it with the settings its ``config.json``
    fixes (the published format's ``method_options``).

    Args:
        network: Another ``NemotronSigmaConfig``.
        objective: Another objective.
        sampler: Another default sampler.
        **network_options: Arguments of ``NemotronSigmaConfig`` that replace
            the preset's.

    Raises:
        ValueError: If ``network`` is given with network options, or a value
            is rejected by its component.
    """
    net = _network(network, network_options, NemotronSigmaConfig)
    return DiffusionLanguageModelConfig(
        network=net,
        process=GaussianDiffusion(CosineGaussianSchedule()),
        parameterization=SoftmaxParameterization(),
        objective=InferenceOnlyObjective() if objective is None else objective,
        sampler=NemotronSigmaSampler() if sampler is None else sampler,
    )
