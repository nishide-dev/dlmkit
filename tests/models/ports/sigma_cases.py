"""The fixed weights and calls of the comparison of ``NemotronSigmaModel``
with the network of the published Nemotron-Labs-Sigma models
(``nvidia/Nemotron-Labs-Sigma-*``), at small sizes with seeded random
weights.

There are four settings (``SETTINGS``), each recorded in its own reference
file: a tiny network with the Base models' context (4096 positions, the YaRN
factor 0.25); the same sizes with the Instruct models' context (8192, the
factor 0.5), the published vocabulary and positions near the top of the
context; and the published head dimension (128) with two query heads per
key-value head. The calls are the same in each, at the setting's lengths.

Read by both sides: the recording script
(``generate_sigma_references.py``, run with the publisher's code in a
throwaway environment) and the tests (``test_nemotron_sigma.py``, in this
repository's environment). It imports only torch and the standard library,
so that it loads in both, and holds none of the publisher's code: the sizes,
the names of the published tensors (the keys of the published checkpoints)
and the inputs are written here.

The weights are DLMKit's, drawn from a seeded generator, never the
publisher's. They are given under the names of ``NemotronSigmaModel``; the
recording script loads them under the published names (``published_name``),
with the one published tensor the network does not hold (the increments of
the noise schedule), which none of the recorded outputs reads.

The publisher's network is read as its model card reads the published
checkpoints: ``from_pretrained`` (in the checkpoint's dtype) followed by
``.to(dtype)``, which also rounds the rotary frequencies to bf16 in a bf16
run. The checkpoint holds the weights in the run's dtype, except the three
tensors the published checkpoints store in float32
(``published_checkpoint``).

The calls are those of the publisher's generation on one row, in the order
it makes them, each continuing the cache the previous ones wrote: the prompt
written (time 0), two denoising steps on a block with guidance (the first
without a self-conditioning estimate, the second with one; each a call with
the cache and a call of the block alone, without the cache, the
self-conditioning input or a mask), the block written once denoised, and a
step on the next block without guidance. Every value is drawn here from a
generator seeded per tensor; the states are float64 and the estimates
float32, as the publisher's generation forms them, whatever the weights'
dtype.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

REPOSITORY = "nvidia/Nemotron-Labs-Sigma-8B"
REVISION = "1ce07d33fb6af06b6d2bf8a60decd360f114caa8"
EMBED_DIM = 16
ORIGINAL_MAX_POSITIONS = 16384
SEED = 2612
GENERATOR_DEVICE = "cpu"
"""The device of every generator that draws the weights and the inputs."""


@dataclass(frozen=True)
class Setting:
    """The sizes of one recorded comparison, its context, and the lengths
    and positions of its calls: the prompt of ``prompt`` tokens at the
    positions ``first_position ..``, followed by blocks of ``block``."""

    name: str
    vocab: int
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    max_positions: int
    prompt: int
    block: int
    first_position: int = 0

    @property
    def factor(self) -> float:
        """The YaRN factor of the setting's context."""
        return self.max_positions / ORIGINAL_MAX_POSITIONS

    def sizes(self) -> dict[str, int]:
        """The sizes as the arguments of ``NemotronSigmaConfig``."""
        return {
            "vocab_size": self.vocab,
            "hidden_size": self.hidden,
            "intermediate_size": self.intermediate,
            "num_hidden_layers": self.layers,
            "num_attention_heads": self.heads,
            "num_key_value_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_positions,
        }


# The Base models' context; 16-dimensional heads, two query heads per
# key-value head, a small vocabulary.
BASE = Setting(
    "tiny-base",
    vocab=97,
    hidden=64,
    intermediate=128,
    layers=2,
    heads=4,
    kv_heads=2,
    head_dim=16,
    max_positions=4096,
    prompt=37,
    block=32,
)
# The Instruct models' context, the published vocabulary, a short prompt and
# short blocks at positions near the top of the context.
INSTRUCT = Setting(
    "tiny-instruct-published-vocabulary",
    vocab=131072,
    hidden=64,
    intermediate=128,
    layers=2,
    heads=4,
    kv_heads=2,
    head_dim=16,
    max_positions=8192,
    prompt=5,
    block=8,
    first_position=8192 - 5 - 2 * 8,
)
# The published head dimension, with the published ratio of query heads to
# key-value heads (4) and positions in the thousands.
HEAD_128 = Setting(
    "head-128",
    vocab=97,
    hidden=256,
    intermediate=256,
    layers=1,
    heads=4,
    kv_heads=1,
    head_dim=128,
    max_positions=4096,
    prompt=20,
    block=16,
    first_position=3000,
)
# One query head per key-value head, and a second block that runs past
# max_position_embeddings (the publisher denoises whole blocks and cuts the
# returned tokens), below the original context of YaRN.
PAST_CONTEXT = Setting(
    "tiny-one-copy-past-context",
    vocab=97,
    hidden=64,
    intermediate=128,
    layers=2,
    heads=4,
    kv_heads=4,
    head_dim=16,
    max_positions=4096,
    prompt=37,
    block=32,
    first_position=4096 - 37 - 32 - 16,
)
SETTINGS = (BASE, INSTRUCT, HEAD_128, PAST_CONTEXT)


def published_config(setting: Setting) -> dict[str, object]:
    """The published ``config.json`` of ``nvidia/Nemotron-Labs-Sigma-8B``
    (Base) at the pinned revision, with the setting's sizes and context."""
    rope = {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 16.0,
        "llama_4_scaling_beta": 0.1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": ORIGINAL_MAX_POSITIONS,
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
        "type": "yarn",
    }
    return {
        "architectures": ["NemotronLabsSigmaModel"],
        "auto_map": {
            "AutoConfig": "configuration_nemotron_labs_sigma.NemotronLabsSigmaConfig",
            "AutoModel": "modeling_nemotron_labs_sigma.NemotronLabsSigmaModel",
        },
        "block_size": 32,
        "bos_token_id": 1,
        "embed_dim": EMBED_DIM,
        "eos_token_id": 2,
        "head_dim": setting.head_dim,
        "hidden_act": "silu",
        "hidden_size": setting.hidden,
        "intermediate_size": setting.intermediate,
        "max_position_embeddings": setting.max_positions,
        "model_type": "nemotron_labs_sigma",
        "num_attention_heads": setting.heads,
        "num_hidden_layers": setting.layers,
        "num_key_value_heads": setting.kv_heads,
        "pad_token_id": None,
        "replaid_clean_ar_embedding": True,
        "replaid_disable_output_prior": False,
        "replaid_disable_time_conditioning": False,
        "replaid_selfcond": True,
        "rms_norm_eps": 1e-05,
        "rope_parameters": dict(rope),
        "rope_scaling": dict(rope),
        "rope_theta": 1000000.0,
        "schedule_degree": 32,
        "schedule_parameterization": "projected_bernstein",
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": setting.vocab,
    }


def parameter_shapes(setting: Setting = BASE) -> dict[str, tuple[int, ...]]:
    """The parameters of ``NemotronSigmaModel`` in ``setting``, by name, in
    the order in which they are drawn."""
    h, i, d = setting.hidden, setting.intermediate, setting.head_dim
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (setting.vocab, h)
    }
    for layer in range(setting.layers):
        prefix = f"model.layers.{layer}"
        shapes[f"{prefix}.self_attn.q_proj.weight"] = (setting.heads * d, h)
        shapes[f"{prefix}.self_attn.k_proj.weight"] = (setting.kv_heads * d, h)
        shapes[f"{prefix}.self_attn.v_proj.weight"] = (setting.kv_heads * d, h)
        shapes[f"{prefix}.self_attn.o_proj.weight"] = (h, setting.heads * d)
        shapes[f"{prefix}.mlp.gate_proj.weight"] = (i, h)
        shapes[f"{prefix}.mlp.up_proj.weight"] = (i, h)
        shapes[f"{prefix}.mlp.down_proj.weight"] = (h, i)
        shapes[f"{prefix}.input_layernorm.weight"] = (h,)
        shapes[f"{prefix}.post_attention_layernorm.weight"] = (h,)
    shapes["model.norm.weight"] = (h,)
    shapes["lm_head.weight"] = (setting.vocab, h)
    shapes["replaid_input_linear.weight"] = (h, EMBED_DIM)
    shapes["replaid_selfcond_linear.weight"] = (h, EMBED_DIM)
    shapes["replaid_gamma_linear.weight"] = (h, 64)
    shapes["replaid_embedding_matrix.matrix"] = (setting.vocab, EMBED_DIM)
    shapes["gamma_bounds.endpoint_values"] = (2,)
    return shapes


def published_name(name: str) -> str:
    """The published tensor name of the parameter ``name`` of
    ``NemotronSigmaModel``."""
    if name.startswith("model."):
        return "encoder." + name.removeprefix("model.")
    if name.startswith("lm_head."):
        return "diffusion_head." + name.removeprefix("lm_head.")
    return name


# The published tensors the network does not hold.
SCHEDULE_DEGREE = 32
SCHEDULE_INCREMENTS = "noise_schedule.increment_values"


def _draw(name: str, shape: tuple[int, ...], index: int) -> Tensor:
    generator = _generator(SEED + index)
    noise = torch.randn(shape, generator=generator, dtype=torch.float32)
    if name.endswith("norm.weight"):
        return 1 + 0.1 * noise
    if name == "gamma_bounds.endpoint_values":
        return torch.tensor([-3.0, 6.0]) + 0.1 * noise
    if name == "replaid_embedding_matrix.matrix":
        return noise
    return noise / math.sqrt(shape[1])


def weights(
    dtype: torch.dtype = torch.float32, setting: Setting = BASE
) -> dict[str, Tensor]:
    """The weights of ``NemotronSigmaModel`` in ``setting``, drawn in float32
    (each tensor from its own seeded generator) and rounded to ``dtype``."""
    return {
        name: _draw(name, shape, index).to(dtype)
        for index, (name, shape) in enumerate(parameter_shapes(setting).items())
    }


def published_only(dtype: torch.dtype = torch.float32) -> dict[str, Tensor]:
    """The published tensor the network does not hold: the increments of the
    noise schedule (uniform, the publisher's initial value)."""
    return {
        SCHEDULE_INCREMENTS: torch.full(
            (SCHEDULE_DEGREE,), 1.0 / SCHEDULE_DEGREE, dtype=torch.float32
        ).to(dtype)
    }


# The tensors the published checkpoints store in float32 (the others are
# bf16).
FLOAT32_TENSORS = (
    "gamma_bounds.endpoint_values",
    "replaid_embedding_matrix.matrix",
    SCHEDULE_INCREMENTS,
)


def published_checkpoint(
    dtype: torch.dtype = torch.float32, setting: Setting = BASE
) -> dict[str, Tensor]:
    """The tensors of a checkpoint in the publisher's layout, under the
    published names: the weights of ``weights`` and the noise schedule's
    increments, in ``dtype`` except those the published checkpoints store in
    float32 (``FLOAT32_TENSORS``), which stay float32."""
    drawn = {
        published_name(name): tensor
        for name, tensor in weights(torch.float32, setting).items()
    }
    drawn.update(published_only(torch.float32))
    return {
        name: tensor if name in FLOAT32_TENSORS else tensor.to(dtype)
        for name, tensor in drawn.items()
    }


@dataclass(frozen=True)
class Call:
    """One call of the publisher's generation on one row.

    ``kind`` is ``"write"`` (clean tokens written to the cache, attending
    causally to everything before) or ``"step"`` (a denoising step on a
    block: the state ``z`` at the noise level ``gamma`` (the negative
    log-SNR), the self-conditioning estimate or None, with the cache and
    guidance ``guidance``; a guidance other than 1 adds a call of the block
    alone, without the cache, the estimate or a mask). ``start`` is the
    number of positions written before it."""

    name: str
    kind: str
    start: int
    positions: Tensor
    ids: Tensor | None = None
    z: Tensor | None = None
    gamma: Tensor | None = None
    self_condition: Tensor | None = None
    guidance: float = 1.0


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device=GENERATOR_DEVICE).manual_seed(seed)


def _ids(count: int, vocab: int, index: int) -> Tensor:
    generator = _generator(SEED + 1000 + index)
    return torch.randint(0, vocab, (1, count), generator=generator)


def _state(count: int, index: int) -> Tensor:
    generator = _generator(SEED + 2000 + index)
    return torch.randn(1, count, EMBED_DIM, generator=generator, dtype=torch.float64)


def _estimate(count: int, index: int) -> Tensor:
    """An estimate of the clean embedding: rows inside the unit ball,
    float32."""
    generator = _generator(SEED + 3000 + index)
    rows = torch.randn(1, count, EMBED_DIM, generator=generator, dtype=torch.float32)
    return 0.8 * torch.nn.functional.normalize(rows, dim=-1)


def _gamma(value: float) -> Tensor:
    return torch.tensor([value], dtype=torch.float64)


# The noise levels of the steps: near the noisy end, the middle, near the
# clean end of the published endpoints [-3, 6].
STEP_GAMMAS = (5.75, 1.25, -2.5)
GUIDANCE = 3.0


def calls(setting: Setting = BASE) -> list[Call]:
    """The calls of the comparison in ``setting``, in order."""
    p, b, first = setting.prompt, setting.block, setting.first_position

    def positions(start: int, count: int) -> Tensor:
        return (first + torch.arange(start, start + count))[None]

    return [
        Call(
            "prompt_write",
            "write",
            start=0,
            positions=positions(0, p),
            ids=_ids(p, setting.vocab, 0),
        ),
        Call(
            "block_1_step_1",
            "step",
            start=p,
            positions=positions(p, b),
            z=_state(b, 1),
            gamma=_gamma(STEP_GAMMAS[0]),
            self_condition=None,
            guidance=GUIDANCE,
        ),
        Call(
            "block_1_step_2",
            "step",
            start=p,
            positions=positions(p, b),
            z=_state(b, 2),
            gamma=_gamma(STEP_GAMMAS[1]),
            self_condition=_estimate(b, 2),
            guidance=GUIDANCE,
        ),
        Call(
            "block_1_write",
            "write",
            start=p,
            positions=positions(p, b),
            ids=_ids(b, setting.vocab, 3),
        ),
        Call(
            "block_2_step_1",
            "step",
            start=p + b,
            positions=positions(p + b, b),
            z=_state(b, 4),
            gamma=_gamma(STEP_GAMMAS[2]),
            self_condition=_estimate(b, 4),
            guidance=1.0,
        ),
    ]


# --- the generation runs -----------------------------------------------------

# The fields a distilled checkpoint's config.json adds (the published
# distilled 8B checkpoint with four calls per block, at the pinned revision of
# the distilled checkpoints; ``native_nfe`` is the run's).
DISTILLED_FIELDS: dict[str, object] = {
    "native_family": "phased_dmd",
    "include_ar_head": True,
    "phased_dmd_training_config": None,
    "sampling_gamma_bounds": [-3.0, 6.0],
}
# The autoregressive head the distilled checkpoints hold, which neither side
# evaluates.
AR_HEAD = "ar_head.weight"


@dataclass(frozen=True)
class GenerationCase:
    """One run of the publisher's ``generate`` on one row: the setting's
    weights, a prompt of ``prompt_length`` ids drawn here, and the settings.

    ``distilled`` runs a distilled checkpoint's configuration
    (``DISTILLED_FIELDS`` with ``native_nfe = steps``) and lets the publisher
    take its distilled defaults (the number of steps, the sampler, the score
    temperature, the block length of the configuration and its
    ``sampling_gamma_bounds``); ``method``, ``score_temp`` and ``block`` are
    then those defaults. Otherwise every setting is passed, and
    ``sampling_gamma_bounds`` (None for the learned ends) as the argument."""

    name: str
    setting: Setting
    prompt_length: int
    max_new_tokens: int
    steps: int
    block: int
    method: str
    guidance: float
    score_temp: float
    seed: int
    sampling_gamma_bounds: tuple[float, float] | None = None
    distilled: bool = False

    @property
    def blocks(self) -> int:
        """The number of blocks the run denoises."""
        return math.ceil(self.max_new_tokens / self.block)


GENERATION_CASES = (
    # The publisher's defaults but for the number of steps; the last block
    # is cut.
    GenerationCase(
        "ddpm-two-blocks",
        BASE,
        prompt_length=37,
        max_new_tokens=50,
        steps=4,
        block=32,
        method="ddpm",
        guidance=1.0,
        score_temp=0.75,
        seed=7,
    ),
    # The model card's recommendation (DDIM, guidance 3, score temperature
    # 0.3) with fewer steps.
    GenerationCase(
        "ddim-guided",
        BASE,
        prompt_length=37,
        max_new_tokens=50,
        steps=4,
        block=32,
        method="ddim",
        guidance=3.0,
        score_temp=0.3,
        seed=8,
    ),
    # No guidance and no score temperature, three blocks, the last cut in
    # half.
    GenerationCase(
        "ddim-three-blocks",
        BASE,
        prompt_length=20,
        max_new_tokens=40,
        steps=3,
        block=16,
        method="ddim",
        guidance=1.0,
        score_temp=1.0,
        seed=9,
    ),
    # A distilled configuration with its defaults: fresh noise at each
    # transition, the configuration's block length and noise-level range; two
    # whole blocks.
    GenerationCase(
        "fresh-x0-distilled",
        BASE,
        prompt_length=37,
        max_new_tokens=64,
        steps=4,
        block=32,
        method="fresh_x0",
        guidance=1.0,
        score_temp=1.0,
        seed=10,
        distilled=True,
    ),
    # Another noise-level range given as the argument, with guidance and a
    # score temperature, on the published head dimension.
    GenerationCase(
        "ddpm-guided-gamma-bounds",
        HEAD_128,
        prompt_length=20,
        max_new_tokens=24,
        steps=3,
        block=16,
        method="ddpm",
        guidance=2.0,
        score_temp=0.5,
        seed=11,
        sampling_gamma_bounds=(-2.5, 5.5),
    ),
    # The published vocabulary and the Instruct context, three blocks, the
    # last cut in half.
    GenerationCase(
        "ddpm-guided-published-vocabulary",
        INSTRUCT,
        prompt_length=5,
        max_new_tokens=20,
        steps=3,
        block=8,
        method="ddpm",
        guidance=1.5,
        score_temp=1.0,
        seed=12,
    ),
    # A long prompt whose one block runs past max_position_embeddings
    # (positions 4070 .. 4101 of a 4096-position network); the returned
    # tokens end at 4089.
    GenerationCase(
        "ddim-guided-past-context",
        PAST_CONTEXT,
        prompt_length=4070,
        max_new_tokens=20,
        steps=2,
        block=32,
        method="ddim",
        guidance=1.5,
        score_temp=0.75,
        seed=13,
    ),
    # The returned sequence itself runs past max_position_embeddings (to
    # position 4119 of 4096), and its blocks to position 4143.
    GenerationCase(
        "ddpm-guided-returned-past-context",
        PAST_CONTEXT,
        prompt_length=4080,
        max_new_tokens=40,
        steps=2,
        block=32,
        method="ddpm",
        guidance=2.0,
        score_temp=0.75,
        seed=14,
    ),
)


def generation_config(case: GenerationCase) -> dict[str, object]:
    """The published ``config.json`` of the case: that of its setting, with
    the distilled fields when the case is distilled (whose block length is
    the configuration's ``block_size``, 32)."""
    config = published_config(case.setting)
    if case.distilled:
        config.update(DISTILLED_FIELDS)
        config["native_nfe"] = case.steps
    return config


def generation_prompt(case: GenerationCase) -> Tensor:
    """The prompt ``[1, P]`` of the case."""
    index = GENERATION_CASES.index(case)
    return _ids(case.prompt_length, case.setting.vocab, 100 + index)


def ar_head(setting: Setting) -> Tensor:
    """The distilled checkpoints' autoregressive head of ``setting``
    (float32), which neither side evaluates."""
    generator = _generator(SEED + 4000)
    shape = (setting.vocab, setting.hidden)
    noise = torch.randn(shape, generator=generator, dtype=torch.float32)
    return noise / math.sqrt(setting.hidden)
