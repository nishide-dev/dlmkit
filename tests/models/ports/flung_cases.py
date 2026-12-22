"""The fixed weights and calls of the comparison of ``FLUNGModel`` with the
network of the published FLUNG 8B (``black-forest-labs/flung-8b``), at small
sizes with seeded random weights.

There are three settings (``SETTINGS``), each recorded in its own reference
file: a tiny one; one with the published head dimension (64) and positions
near the top of the published range, those of one block thousands apart; and
one with the published vocabulary. The calls are the same in each.

Read by both sides: the recording script (``generate_flung_references.py``,
run with the publisher's code in a throwaway environment) and the tests
(``test_flung.py``, in this repository's environment). It imports only torch
and the standard library, so that it loads in both, and holds none of the
publisher's code: the sizes, the names of the published tensors (the keys of
the published ``model.safetensors``) and the inputs are written here.

The weights are DLMKit's, drawn from a seeded generator, never the
publisher's. They are given under the names of ``FLUNGModel``; the recording
script loads them under the published names (``published_name``), and adds
the two published tensors the network does not hold (the embedding table and
the velocity head), which none of the recorded outputs reads.

The calls are those of the publisher's generation routine on one row, in
the order it makes them, each continuing the cache the previous ones wrote:
the prompt written chunk by chunk on the block grid shifted by the prompt's
length (time 0, the clean state as its own self-conditioning input, no
target time), denoising steps on a block (a positive time per position and
the target time, the self-conditioning input zero at the first step and an
estimate later; nothing is kept in the cache), the block written once
denoised, and a step on a last, shorter block. The routine passes no
attention mask in any of them.

Every value is drawn here in float32 from a generator seeded per tensor.
For the run with bf16 weights, the weights are rounded to bf16 and the clean
states and estimates are given in bf16, the dtype in which the publisher's
routine forms them under autocast; the noisy states and the times stay
float32, as there.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

REPOSITORY = "black-forest-labs/flung-8b"
REVISION = "38e2406e4850e04e78f2032a7ad4c07e57ce81fe"

# The prompt's length; the block grid is shifted by (-PROMPT) mod 128.
PROMPT = 150
BLOCK = 128
LAST_BLOCK = 40
ROW_NORM = 1.2
SEED = 2026
# The published routine's context (prompt and reply); with the shift of the
# block grid, the positions it gives reach a little past it.
CONTEXT = 16384


@dataclass(frozen=True)
class Setting:
    """The sizes of one recorded comparison and where its positions lie.

    The calls are the same in every setting; the position of the ``i``-th
    token of the routine's row (counted from the start of the shifted grid,
    so that the first prompt token is at ``(-PROMPT) mod BLOCK``) is
    ``first_position + stride * i``. A stride above 1 puts the positions of
    one block thousands apart without a long sequence."""

    name: str
    vocab: int
    hidden: int
    layers: int
    heads: int
    first_position: int = 0
    stride: int = 1

    @property
    def intermediate(self) -> int:
        """The published width rule of the gated MLP: 8/3 of the hidden
        size, rounded up to a multiple of 64."""
        return -(-8 * self.hidden // (3 * 64)) * 64

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    def sizes(self) -> dict[str, int]:
        """The sizes as the arguments of ``FLUNGConfig``."""
        return {
            "vocab_size": self.vocab,
            "hidden_size": self.hidden,
            "num_layers": self.layers,
            "num_heads": self.heads,
            "intermediate_size": self.intermediate,
        }


# 16-dimensional heads, a small vocabulary and positions from 106 to 423.
TINY = Setting("tiny-network", vocab=97, hidden=64, layers=2, heads=4)
# The published head dimension (64), with the positions of the last calls near
# the top of the published range and those of one block about 3,000 apart.
FAR = Setting(
    "head-64-far-positions",
    vocab=97,
    hidden=128,
    layers=2,
    heads=2,
    first_position=6350,
    stride=24,
)
# The published vocabulary (and the published head dimension), with
# consecutive positions near the top of the published range.
VOCABULARY = Setting(
    "published-vocabulary",
    vocab=151936,
    hidden=64,
    layers=1,
    heads=1,
    first_position=CONTEXT - 304,
)
SETTINGS = (TINY, FAR, VOCABULARY)

# The sizes of the first setting, for the tests of DLMKit's own promises.
VOCAB = TINY.vocab
HIDDEN = TINY.hidden
LAYERS = TINY.layers
HEADS = TINY.heads
INTERMEDIATE = TINY.intermediate


@dataclass(frozen=True)
class Call:
    """One call of the network: its input state, times, self-conditioning
    input and positions (``[B, n, ...]``; the times ``[B, n]`` or ``[B]``),
    and whether the routine keeps the keys and values it writes."""

    name: str
    x: Tensor
    t: Tensor
    target_time: Tensor | None
    self_condition: Tensor
    positions: Tensor
    keep: bool


def parameter_shapes(setting: Setting = TINY) -> dict[str, tuple[int, ...]]:
    """The parameters of ``FLUNGModel`` in ``setting``, by name, in the order
    in which they are drawn."""
    h, i, d = setting.hidden, setting.intermediate, setting.head_dim
    shapes: dict[str, tuple[int, ...]] = {
        "self_condition_proj.weight": (h, 2 * h),
        "self_condition_proj.bias": (h,),
    }
    for embedding in ("time_embedding", "target_time_embedding"):
        shapes[f"{embedding}.linear_in.weight"] = (h, 256)
        shapes[f"{embedding}.linear_in.bias"] = (h,)
        shapes[f"{embedding}.linear_out.weight"] = (h, h)
        shapes[f"{embedding}.linear_out.bias"] = (h,)
    for layer in range(setting.layers):
        block = f"blocks.{layer}"
        shapes[f"{block}.attention_modulation.weight"] = (3 * h, h)
        shapes[f"{block}.qkv.weight"] = (3 * h, h)
        shapes[f"{block}.query_norm.weight"] = (d,)
        shapes[f"{block}.key_norm.weight"] = (d,)
        shapes[f"{block}.attention_out.weight"] = (h, h)
        shapes[f"{block}.mlp_modulation.weight"] = (3 * h, h)
        shapes[f"{block}.mlp_in.weight"] = (2 * i, h)
        shapes[f"{block}.mlp_out.weight"] = (h, i)
    shapes["head.weight"] = (setting.vocab, h)
    shapes["head.bias"] = (setting.vocab,)
    return shapes


# The published tensor of each parameter (the keys of the published
# model.safetensors).
_PUBLISHED_PARTS = {
    "self_condition_proj": "self_cond_proj",
    "time_embedding.linear_in": "time_embed.mlp.in_layer",
    "time_embedding.linear_out": "time_embed.mlp.out_layer",
    "target_time_embedding.linear_in": "ref_time_embed.mlp.in_layer",
    "target_time_embedding.linear_out": "ref_time_embed.mlp.out_layer",
    "attention_modulation": "mod1.lin",
    "qkv": "attn.qkv",
    "query_norm.weight": "attn.norm.query_norm.scale",
    "key_norm.weight": "attn.norm.key_norm.scale",
    "attention_out": "attn.proj",
    "mlp_modulation": "mod2.lin",
    "mlp_in": "mlp.0",
    "mlp_out": "mlp.2",
    "head": "output_head.proj",
}


def published_name(name: str) -> str:
    """The published tensor name of the parameter ``name`` of
    ``FLUNGModel``."""
    prefix, rest = "", name
    if name.startswith("blocks."):
        _, layer, rest = name.split(".", 2)
        prefix = f"blocks.{layer}."
    for part, published in _PUBLISHED_PARTS.items():
        if rest == part or rest.startswith(part + "."):
            return prefix + published + rest[len(part) :]
    raise KeyError(name)


def _draw(name: str, shape: tuple[int, ...], index: int) -> Tensor:
    generator = torch.Generator().manual_seed(SEED + index)
    noise = torch.randn(shape, generator=generator, dtype=torch.float32)
    if name.endswith("norm.weight"):
        return 1 + 0.1 * noise
    if len(shape) == 1:
        return 0.1 * noise
    return noise / math.sqrt(shape[1])


def weights(
    dtype: torch.dtype = torch.float32, setting: Setting = TINY
) -> dict[str, Tensor]:
    """The weights of ``FLUNGModel`` in ``setting``, drawn in float32 (each
    tensor from its own seeded generator) and rounded to ``dtype``."""
    return {
        name: _draw(name, shape, index).to(dtype)
        for index, (name, shape) in enumerate(parameter_shapes(setting).items())
    }


def published_only(
    dtype: torch.dtype = torch.float32, setting: Setting = TINY
) -> dict[str, Tensor]:
    """The published tensors that the network does not hold, drawn like the
    weights: the embedding table (read outside the network) and the velocity
    head (computed by the publisher's routine, never part of its result)."""
    base = len(parameter_shapes(setting))
    h = setting.hidden
    shapes = {
        "embed_table.weight": (setting.vocab, h),
        "flow_velocity_head.weight": (h, h),
        "flow_velocity_head.bias": (h,),
    }
    return {
        name: _draw(name, shape, base + index).to(dtype)
        for index, (name, shape) in enumerate(shapes.items())
    }


def _clean(count: int, width: int, index: int) -> Tensor:
    """A clean state (or an estimate): rows of norm ``ROW_NORM``,
    ``[1, count, width]``."""
    generator = torch.Generator().manual_seed(SEED + 1000 + index)
    rows = torch.randn(1, count, width, generator=generator, dtype=torch.float32)
    return ROW_NORM * torch.nn.functional.normalize(rows, dim=-1)


def _noise(count: int, width: int, index: int) -> Tensor:
    generator = torch.Generator().manual_seed(SEED + 2000 + index)
    return torch.randn(1, count, width, generator=generator, dtype=torch.float32)


def _times(value: float, count: int) -> Tensor:
    return torch.full((1, count), value, dtype=torch.float32)


def _backtracked(t: float, target: float, gamma: float = 5.0) -> float:
    """The time a denoising step of the routine moves back to before its
    call (double precision): ``1 - a (1 - t)`` with ``a = clip(1 - gamma (t -
    target), 0, 1)``."""
    a = min(max(1.0 - gamma * (t - target), 0.0), 1.0)
    return 1.0 - a * (1.0 - t)


def grid_times(steps: int = 64) -> list[float]:
    """The routine's time grid, ``linspace(1, 0.01, steps + 1)`` in float32,
    as Python floats."""
    return torch.linspace(1.0, 0.01, steps + 1, dtype=torch.float32).tolist()


def calls(dtype: torch.dtype = torch.float32, setting: Setting = TINY) -> list[Call]:
    """The calls of the comparison in ``setting``, in order. ``dtype`` is the
    weights': with bf16, the clean states and estimates are given in bf16."""
    pad = (-PROMPT) % BLOCK
    head = BLOCK - pad
    clean_dtype = dtype
    width = setting.hidden
    grid = grid_times()
    result: list[Call] = []

    def positions(start: int, count: int) -> Tensor:
        index = torch.arange(start, start + count)
        return (setting.first_position + setting.stride * index)[None]

    def write(name: str, start: int, count: int, index: int) -> None:
        clean = _clean(count, width, index).to(clean_dtype)
        result.append(
            Call(
                name=name,
                x=clean,
                t=_times(0.0, count),
                target_time=None,
                self_condition=clean,
                positions=positions(start, count),
                keep=True,
            )
        )

    def step(
        name: str, start: int, count: int, index: int, step_index: int, first: bool
    ) -> None:
        t, target = grid[step_index], grid[step_index + 1]
        backtracked = float(torch.tensor(_backtracked(t, target), dtype=torch.float32))
        hint = (
            torch.zeros(1, count, width, dtype=clean_dtype)
            if first
            else _clean(count, width, 100 + index).to(clean_dtype)
        )
        result.append(
            Call(
                name=name,
                x=_noise(count, width, index),
                t=_times(backtracked, count),
                target_time=_times(target, count),
                self_condition=hint,
                positions=positions(start, count),
                keep=False,
            )
        )

    write("prompt_chunk_1", pad, head, 0)
    write("prompt_chunk_2", pad + head, PROMPT - head, 1)
    block = pad + PROMPT
    step("block_1_step_1", block, BLOCK, 2, 0, True)
    step("block_1_step_2", block, BLOCK, 3, 1, False)
    write("block_1_write", block, BLOCK, 4)
    step("block_2_step_1", block + BLOCK, LAST_BLOCK, 5, 30, False)
    return result


# The rows of the whole-state call with one time per row: two noisy rows and
# one clean (time 0, where the target time is not read).
ROW_TIMES = (0.7, 0.0, 0.3)
ROW_TARGETS = (0.6, 0.45, 0.25)
ROW_LENGTH = 24


def row_time_call(dtype: torch.dtype = torch.float32, setting: Setting = TINY) -> Call:
    """A call on a whole state of three rows without a cache, with one time
    and one target time per row (``[B]``), the self-conditioning input an
    estimate, at the setting's positions from the start of the shifted grid.
    No routine call has this form; it checks the per-row times."""
    batch, count, width = len(ROW_TIMES), ROW_LENGTH, setting.hidden
    generator = torch.Generator().manual_seed(SEED + 3000)
    x = torch.randn(batch, count, width, generator=generator, dtype=torch.float32)
    rows = torch.randn(batch, count, width, generator=generator, dtype=torch.float32)
    estimate = ROW_NORM * torch.nn.functional.normalize(rows, dim=-1)
    index = torch.arange((-PROMPT) % BLOCK, (-PROMPT) % BLOCK + count)
    positions = setting.first_position + setting.stride * index
    return Call(
        name="rows_whole_state",
        x=x,
        t=torch.tensor(ROW_TIMES, dtype=torch.float32),
        target_time=torch.tensor(ROW_TARGETS, dtype=torch.float32),
        self_condition=estimate.to(dtype),
        positions=positions[None].expand(batch, count),
        keep=False,
    )
