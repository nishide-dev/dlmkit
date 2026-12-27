"""The composed models of the baseline's cases, with random weights; and, taken
from ``inputs.py``, what the cases give them.

``record.py`` builds its cases from these functions, in the environment of
the pinned commit, and ``tests/plain/test_baseline.py`` builds the same cases
on the current branch. They must therefore work at the pinned commit: this
module imports only torch, public transformers names and public DLMKit
names that existed there, never the code that the later changes add
(``tests/plain/test_cases_imports.py`` checks the spelling of the imports).
Every value is a function of the arguments: weights come from seeded
generators, never from torch's default generator. A test that replaces a value
of ``inputs.py`` which a function there reads must replace it there too.
"""

from typing import Any, Literal

import torch
from torch import nn

from dlmkit.models import (
    DDiTConfig,
    DiffusionGemmaConfig,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DreamConfig,
    EmbeddingRepresentationConfig,
    FLUNGConfig,
    LLaDAConfig,
    NemotronDiffusionConfig,
    NemotronSigmaConfig,
    TransformerConfig,
    bd3lm_config,
    diffusion_gemma_config,
    dream_config,
    duo_config,
    elf_config,
    flung_8b_config,
    flung_config,
    llada_config,
    mdlm_config,
    nemotron_diffusion_config,
    nemotron_sigma_config,
    sedd_config,
    udlm_config,
)
from dlmkit.objectives import (
    BlockDiffusionObjective,
    D3PMObjective,
    ELFObjective,
    GaussianX0Objective,
    MDLMObjective,
)
from dlmkit.parameterizations import (
    SoftmaxParameterization,
    VelocityParameterization,
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion, UniformDiffusion
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    CosineGaussianSchedule,
    LinearGaussianSchedule,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from tests.plain.baseline.inputs import (  # noqa: F401
    ABSENT,
    BLOCK,
    CANVAS,
    D3PM_STEPS,
    EMBEDDING_WIDTH,
    EOS,
    FLOW_WIDTH,
    FREQUENT,
    MASK,
    PAD,
    SCALE,
    SIGMA_NEW_TOKENS,
    SIGMA_STEPS,
    SIGMA_WIDTH,
    USER_TASKS,
    VOCAB,
    WINDOW,
    CharacterTokenizer,
    PromptedCopy,
    TokenLoss,
    _causal_state,
    _sigma_time,
    _sigma_written,
    analytic_samplers,
    ancestral_sampler,
    batches,
    block_batches,
    block_samplers,
    block_states,
    bound_batch,
    bound_context,
    bound_sampler,
    canvas_state,
    causal,
    collator,
    continuous_states,
    ddit_mdlm_samplers,
    diffusion_gemma_samplers,
    distilled_sigma_sampler,
    dream_samplers,
    elf_objectives,
    elf_samplers,
    elf_states,
    embedding_flow_samplers,
    evaluation_sequences,
    evaluation_tasks,
    examples,
    flung_row_states,
    flung_samplers,
    flung_states,
    gaussian_samplers,
    interpolating_samplers,
    llada_prompted_sampler,
    llada_prompted_task,
    llada_samplers,
    masked_state,
    more_llada_samplers,
    nemotron_samplers,
    nemotron_states,
    padded_state,
    prefix_block,
    register_user_tasks,
    self_conditions,
    sigma_block_state,
    sigma_samplers,
    sigma_states,
    tokens,
    training_tasks,
    transformer_network,
    uniform_state,
    whole_batches,
    with_right_padding,
)

for _each in (PromptedCopy, TokenLoss, CharacterTokenizer):
    # The records of the composed model name these classes as this module's.
    _each.__module__ = __name__


def randomize(module: nn.Module, seed: int) -> nn.Module:
    """Overwrite every parameter, in the order of ``named_parameters``, with
    seeded normal noise times :data:`SCALE`."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.copy_(SCALE * noise.to(parameter.dtype))
    return module


def transformer_mdlm(seed: int = 0, dropout: float = 0.0) -> DiffusionLanguageModel:
    """MDLM with DLMKit's Transformer network, with random weights."""
    model = DiffusionLanguageModel(mdlm_config(network=transformer_network(dropout)))
    randomize(model, seed)
    return model


def llada_network() -> LLaDAConfig:
    return LLaDAConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=160,
        rope_theta=10000.0,
        mask_token_id=MASK,
        pad_token_id=PAD,
        eos_token_id=1,
    )


def llada(seed: int = 1) -> DiffusionLanguageModel:
    """LLaDA's preset with a small port of the network, with random weights."""
    model = DiffusionLanguageModel(llada_config(network=llada_network()))
    randomize(model, seed)
    return model


def dream_network(shift: bool = True) -> DreamConfig:
    """A small port of the Dream network, with the published shift of its
    outputs or without it."""
    return DreamConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=160,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        mask_token_id=MASK,
        shift_logits=shift,
        pad_token_id=PAD,
        bos_token_id=EOS,
        eos_token_id=EOS,
    )


def dream(
    seed: int = 1, shift: bool = True, cart: bool = False
) -> DiffusionLanguageModel:
    """Dream's preset with a small port of the network, with random weights;
    with ``cart``, the objective of Dream's published fine-tuning (each
    masked token weighted by its context-adaptive weight, normalised by
    the masked tokens)."""
    objective = MDLMObjective(cart_p=0.1, normalization="masked") if cart else None
    config = dream_config(network=dream_network(shift), objective=objective)
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def nemotron_network() -> NemotronDiffusionConfig:
    """A small port of the Nemotron-Labs-Diffusion network with the
    published kind of rotary embedding (YaRN with Llama 4's query scaling),
    its original length short enough for the calls below to cross it."""
    return NemotronDiffusionConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=160,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 8,
            "llama_4_scaling_beta": 0.1,
        },
        mask_token_id=MASK,
        pad_token_id=PAD,
        bos_token_id=2,
        eos_token_id=EOS,
    )


def nemotron(seed: int = 1) -> DiffusionLanguageModel:
    """Nemotron-Labs-Diffusion's preset with a small port of the network,
    with random weights."""
    model = DiffusionLanguageModel(
        nemotron_diffusion_config(network=nemotron_network())
    )
    randomize(model, seed)
    return model


def diffusion_gemma_network() -> DiffusionGemmaConfig:
    """A small port of the DiffusionGemma text network: three sliding-window
    layers and one full-attention layer, with experts."""
    return DiffusionGemmaConfig(
        text_config={
            "vocab_size": VOCAB,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 16,
            "num_global_key_value_heads": 1,
            "sliding_window": WINDOW,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 8,
            "use_bidirectional_attention": "vision",
            "max_position_embeddings": 160,
            "pad_token_id": PAD,
            "bos_token_id": 2,
            "eos_token_id": EOS,
        },
        canvas_length=CANVAS,
    )


def diffusion_gemma(seed: int = 1) -> DiffusionLanguageModel:
    """DiffusionGemma's preset with a small port of the text network, with
    random weights."""
    model = DiffusionLanguageModel(
        diffusion_gemma_config(network=diffusion_gemma_network())
    )
    randomize(model, seed)
    return model


# --- the DDiT of MDLM and BD3-LM -----------------------------------------------


def ddit_network(rotary_frequencies: str) -> DDiTConfig:
    """A small DDiT without time conditioning, as the published MDLM and
    BD3-LM weights have, with either expression of the rotary frequencies
    (``"negative_power"`` for MDLM, ``"reciprocal"`` for BD3-LM). The width
    per head is 16 (8 frequencies): the two expressions round to other
    float32 values at some of them."""
    return DDiTConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
        time_conditioning=False,
        rotary_frequencies=rotary_frequencies,
    )


def ddit_mdlm(seed: int) -> DiffusionLanguageModel:
    """MDLM's preset with a small DDiT, with random weights."""
    config = mdlm_config(network=ddit_network("negative_power"))
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def block_model(
    network: DDiTConfig | LLaDAConfig | NemotronDiffusionConfig,
    seed: int,
    clipped: bool = False,
) -> DiffusionLanguageModel:
    """BD3-LM's preset over ``network``, with random weights; with
    ``clipped``, the times of its objective are drawn in the range stored in
    the published block-size-4 checkpoint."""
    config = bd3lm_config(
        block_size=BLOCK,
        network=network,
        time_sampler=ClippedUniformTimeSampler(0.45, 0.95) if clipped else None,
    )
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def nemotron_causal_block(seed: int) -> DiffusionLanguageModel:
    """Nemotron-Labs-Diffusion's preset with the objective of its joint
    training: a clean stream causal token by token, one time per row, and the
    autoregressive term on the clean stream."""
    objective = BlockDiffusionObjective(
        BLOCK,
        UniformTimeSampler(eps=1e-3, low_discrepancy=False),
        clean_stream="causal",
        time_per="row",
        ar_weight=1.0,
        diffusion_weight=0.3,
    )
    model = DiffusionLanguageModel(
        nemotron_diffusion_config(network=nemotron_network(), objective=objective)
    )
    randomize(model, seed)
    return model


# --- FLUNG 8B ------------------------------------------------------------------


def flung(seed: int) -> DiffusionLanguageModel:
    """FLUNG 8B's preset with a small network, with random weights."""
    network = FLUNGConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        num_layers=2,
        num_heads=2,
        intermediate_size=24,
    )
    model = DiffusionLanguageModel(flung_8b_config(network=network))
    randomize(model, seed)
    return model


def sigma(seed: int, distilled: bool = False) -> DiffusionLanguageModel:
    """Nemotron-Labs-Sigma's preset with a small network, with random
    weights and the noise-level ends of a new network; with ``distilled``,
    the configuration of a distilled checkpoint (its number of steps and its
    own ends of the noise level)."""
    settings: dict[str, Any] = (
        {
            "native_family": "phased_dmd",
            "native_nfe": SIGMA_STEPS,
            "sampling_gamma_bounds": [-4.0, 5.0],
        }
        if distilled
        else {}
    )
    network = NemotronSigmaConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        embed_dim=SIGMA_WIDTH,
        eos_token_id=EOS,
        **settings,
    )
    model = DiffusionLanguageModel(nemotron_sigma_config(network=network))
    ends = model.network.get_parameter("gamma_bounds.endpoint_values")
    learned = ends.detach().clone()
    randomize(model, seed)
    with torch.no_grad():
        ends.copy_(learned)
    return model


# --- the discrete families on the total noise or the time: SEDD, UDLM, Duo, D3PM


def noise_network() -> DDiTConfig:
    """A small time-conditioned DDiT with the publishers' expression of the
    rotary frequencies, as SEDD, UDLM and Duo have it. The width per head is
    16, where the two expressions round to other float32 values."""
    return DDiTConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
        time_conditioning=True,
        rotary_frequencies="reciprocal",
    )


def sedd(seed: int, graph: Literal["absorbing", "uniform"]) -> DiffusionLanguageModel:
    """SEDD's preset (``"absorbing"`` or ``"uniform"``) with a small DDiT,
    with random weights."""
    config = sedd_config(graph=graph, network=noise_network())
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def udlm(seed: int) -> DiffusionLanguageModel:
    """UDLM's preset with a small DDiT, with random weights."""
    model = DiffusionLanguageModel(udlm_config(network=noise_network()))
    randomize(model, seed)
    return model


def duo(seed: int) -> DiffusionLanguageModel:
    """Duo's preset with a small DDiT, with random weights."""
    model = DiffusionLanguageModel(duo_config(network=noise_network()))
    randomize(model, seed)
    return model


def d3pm(seed: int, graph: Literal["absorbing", "uniform"]) -> DiffusionLanguageModel:
    """D3PM's objective with DLMKit's Transformer network on absorbing or
    uniform diffusion (a schedule that ends in the prior), with random
    weights."""
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    objective = D3PMObjective(D3PM_STEPS)
    if graph == "absorbing":
        config = mdlm_config(
            network=transformer_network(), schedule=schedule, objective=objective
        )
    else:
        config = DiffusionLanguageModelConfig(
            network=transformer_network(),
            process=UniformDiffusion(schedule, VOCAB),
            parameterization=SoftmaxParameterization(),
            objective=objective,
        )
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def gaussian(seed: int, prediction: str) -> DiffusionLanguageModel:
    """Gaussian diffusion of a learned embedding table, with random weights:
    ``"x0"`` predicts the clean state with the Transformer on the cosine
    schedule; ``"velocity"`` predicts the velocity with a time-conditioned
    DDiT on the straight path, with the objective weighted for it."""
    representation = EmbeddingRepresentationConfig(VOCAB, EMBEDDING_WIDTH)
    if prediction == "x0":
        config = DiffusionLanguageModelConfig(
            network=TransformerConfig(
                embedding_dim=EMBEDDING_WIDTH,
                hidden_size=16,
                num_layers=2,
                num_heads=2,
                dropout=0.0,
            ),
            representation=representation,
            process=GaussianDiffusion(CosineGaussianSchedule()),
            parameterization=X0Parameterization(),
            objective=GaussianX0Objective(),
        )
    else:
        config = DiffusionLanguageModelConfig(
            network=DDiTConfig(
                embedding_dim=EMBEDDING_WIDTH,
                hidden_size=32,
                num_layers=2,
                num_heads=2,
                cond_dim=8,
                dropout=0.0,
                time_conditioning=True,
            ),
            representation=representation,
            process=GaussianDiffusion(LinearGaussianSchedule()),
            parameterization=VelocityParameterization(),
            objective=GaussianX0Objective(weighting="velocity"),
        )
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


def embedding_flow(
    seed: int, self_condition_probability: float | None = None
) -> DiffusionLanguageModel:
    """FLUNG's preset over a learned embedding with a small DDiT, with random
    weights; with ``self_condition_probability``, that probability of
    self-conditioning in place of the preset's 0.5, and the rest of the
    preset's objective (its distribution of times) as it is."""
    config = flung_config(
        vocab_size=VOCAB,
        embedding_dim=FLOW_WIDTH,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    if self_condition_probability is not None:
        assert config.objective is not None  # the preset has one
        config.objective = {
            **config.objective,
            "self_condition_probability": self_condition_probability,
        }
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model


# --- ELF -----------------------------------------------------------------------


def elf(seed: int, objective: ELFObjective | None = None) -> DiffusionLanguageModel:
    """ELF's preset with a small network and a tiny T5 encoder, both with
    random weights."""
    config = elf_config(
        encoder={
            "model_type": "t5",
            "vocab_size": VOCAB,
            "d_model": 16,
            "d_kv": 4,
            "d_ff": 32,
            "num_layers": 2,
            "num_heads": 4,
            "dropout_rate": 0.0,
        },
        allow_random_encoder=True,
        vocab_size=VOCAB,
        objective=objective,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        max_position_embeddings=16,
        bottleneck_dim=8,
    )
    model = DiffusionLanguageModel(config)
    randomize(model, seed)
    return model
