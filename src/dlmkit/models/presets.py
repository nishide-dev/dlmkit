"""Configurations of the validated methods: MDLM, SEDD and ELF.

Each function returns a :class:`~dlmkit.models.DiffusionLMConfig`; build the
model with ``DiffusionLMModel(config)`` (random weights, nothing downloaded)
or load published weights with :func:`dlmkit.models.load_published`. With no
arguments, each gives the structure of the method's published OpenWebText
weights and the training configuration of the earlier implementation's
audited presets (an audited approximation of the papers' setups). One part
can be replaced: the network's sizes by keyword, or the network, the schedule
or the objective whole; after building, ``model.swap(...)`` replaces any
component.
"""

from collections.abc import Mapping
from typing import Any, Literal

from transformers import PreTrainedConfig
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.diffusion_lm.configuration_diffusion_lm import DiffusionLMConfig
from dlmkit.models.elf.configuration_elf import (
    T5_SMALL_ENCODER,
    T5_SMALL_REVISION,
    T5_SMALL_SOURCE,
    ELFConfig,
    ELFRepresentationConfig,
)
from dlmkit.objectives import ELFObjective, MDLMObjective, ScoreEntropyObjective
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations import (
    LogScoreParameterization,
    SUBSParameterization,
    X0Prediction,
)
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion, UniformDiffusion
from dlmkit.samplers import (
    AnalyticScoreSampler,
    ELFSampler,
    MaskedAncestralSampler,
    Sampler,
)
from dlmkit.schedules import (
    InterpolatingSchedule,
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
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
) -> DiffusionLMConfig:
    """MDLM (Sahoo et al., 2024): masked diffusion, SUBS, the MDLM objective.

    With no arguments: ``DDiTConfig(vocab_size=50258, hidden_size=768,
    num_layers=12, num_heads=12, cond_dim=128, dropout=0.1,
    time_conditioning=False)``, ``MaskedDiffusion(LogLinearInterpolatingSchedule(
    eps=1e-3), mask_token_id=50257)``, ``SUBSParameterization()`` and
    ``MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))``
    (times drawn independently within ordered strata, the reference
    implementation's way). The default sampler (``config.sampler``) is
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
        lambda **options: DDiTConfig(
            vocab_size=size,
            **{**_OWT_DDIT, "time_conditioning": False, **options},
        ),
    )
    return DiffusionLMConfig(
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


def sedd_config(
    *,
    graph: Literal["absorbing", "uniform"] = "absorbing",
    vocab_size: int | None = None,
    network: PreTrainedConfig | None = None,
    schedule: InterpolatingSchedule | None = None,
    objective: Objective | None = None,
    sampler: Sampler | None = None,
    **network_options: Any,
) -> DiffusionLMConfig:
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
        lambda **options: DDiTConfig(
            vocab_size=size,
            **{**_OWT_DDIT, "time_conditioning": True, **options},
        ),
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
    return DiffusionLMConfig(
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
) -> DiffusionLMConfig:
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
    - parameterization: ``X0Prediction()``;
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
    return DiffusionLMConfig(
        network=net,
        representation=representation,
        process=GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        parameterization=X0Prediction(),
        objective=_elf_objective() if objective is None else objective,
        sampler=(
            ELFSampler(32, gamma=1.5, guidance_scale=3.0)
            if sampler is None
            else sampler
        ),
    )
