"""The network call of the DDiT networks (private).

The layers and the computation of :class:`~dlmkit.models.DDiTModel`, moved
here unchanged, so that network classes that hold the layers under other
names (DLMKit's, or the publishers') share one copy of it: the order of the
operations, their precision and the memory layout of the attention's inputs
decide the last bits of the output. The blocks, the time embedding and the
norms have the same parameter names in both, and are the same classes; a
network gives them to :func:`run_backbone`, and its own ends to
:func:`run_network`. The module docstring of
``dlmkit.models.ddit.modeling_ddit`` describes the computation.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import Cache
from transformers import initialization as init

from dlmkit.models._layers import (
    ZeroLinear,
    checked_position_ids,
    input_dtype,
    network_mask,
    rotary_angles,
)
from dlmkit.models._prefix_cache import network_prefix_length
from dlmkit.models.ddit.configuration_ddit import ROTARY_FREQUENCIES

TIME_FEATURES = 256
TIME_MAX_PERIOD = 10_000.0
ROPE_BASE = 10_000.0
MLP_RATIO = 4
NORM_EPS = 1e-5
_ROTARY_TOLERANCE = 2.0**-20
"""Relative tolerance of the published rotary frequencies (computed by the
publishers in float32) against ``1 / 10000^(2j / d)``."""


def _time_features(t: Tensor) -> Tensor:
    """Sinusoidal features of time, ``[B]`` -> ``[B, 256]`` float32.

    ``features[:, i] = cos(t * f_i)`` and ``features[:, 128 + i] = sin(t * f_i)``
    for ``i = 0, ..., 127``, with ``f_i = 10000^(-i / 128)`` and ``t`` unscaled.
    """
    half = TIME_FEATURES // 2
    exponents = torch.arange(half, device=t.device, dtype=torch.float32) / half
    freqs = torch.exp(-math.log(TIME_MAX_PERIOD) * exponents)
    angles = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each pair ``(x[..., i], x[..., i + d/2])`` of ``x`` ``[..., L, d]``
    by the angles whose cosines and sines are ``[L, d/2]``; float32 inside."""
    first, second = x.float().chunk(2, dim=-1)
    rotated = torch.cat(
        [first * cos - second * sin, second * cos + first * sin], dim=-1
    )
    return rotated.to(x.dtype)


class _TimeEmbedding(nn.Module):
    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(TIME_FEATURES, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        return self.mlp(_time_features(t).to(input_dtype(self.mlp[0])))


class _Norm(nn.Module):
    """Layer norm with a weight and no bias, in float32 whatever the autocast,
    rounded back to the dtype of the input."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def reset_parameters(self) -> None:
        init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        with torch.autocast(x.device.type, enabled=False):
            normed = F.layer_norm(x.float(), (x.shape[-1],), eps=NORM_EPS)
            return (normed * self.weight.float()).to(x.dtype)


class DDiTBlock(nn.Module):
    """One adaLN-Zero block of the DDiT network."""

    def __init__(
        self, hidden_size: int, num_heads: int, cond_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = _Norm(hidden_size)
        self.attn_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.attn_out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm2 = _Norm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, MLP_RATIO * hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(MLP_RATIO * hidden_size, hidden_size),
        )
        self.branch_dropout = nn.Dropout(dropout)
        self.adaLN_modulation = ZeroLinear(cond_dim, 6 * hidden_size)

    def forward(
        self,
        h: Tensor,
        cond: Tensor,
        rotary: tuple[Tensor, Tensor],
        key_mask: Tensor | None,
        *,
        cache: Cache | None = None,
        layer_index: int = 0,
    ) -> Tensor:
        modulation = self.adaLN_modulation(cond)[:, None, :]
        shift1, scale1, gate1, shift2, scale2, gate2 = modulation.chunk(6, dim=-1)
        x = self.norm1(h) * (1 + scale1) + shift1
        attention = self._attention(x, rotary, key_mask, cache, layer_index)
        h = h + gate1 * self.branch_dropout(attention)
        x = self.norm2(h) * (1 + scale2) + shift2
        return h + gate2 * self.branch_dropout(self.mlp(x))

    def _attention(
        self,
        x: Tensor,
        rotary: tuple[Tensor, Tensor],
        key_mask: Tensor | None,
        cache: Cache | None = None,
        layer_index: int = 0,
    ) -> Tensor:
        batch, length, hidden = x.shape
        head_dim = hidden // self.num_heads
        # Rows of the fused projection: [3 (q, k, v), heads, head_dim].
        qkv = self.attn_qkv(x).reshape(batch, length, 3, self.num_heads, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [B, heads, L, d]
        cos, sin = rotary
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if cache is not None:
            # The cached positions' keys (rotated at their positions) and
            # values come first, then this call's.
            k, v = cache.update(k, v, layer_index)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        return self.attn_out(out.transpose(1, 2).reshape(batch, length, hidden))


class _OutputLayer(nn.Module):
    def __init__(self, hidden_size: int, cond_dim: int) -> None:
        super().__init__()
        self.norm_final = _Norm(hidden_size)
        self.adaLN_modulation = ZeroLinear(cond_dim, 2 * hidden_size)

    def forward(self, h: Tensor, cond: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(cond)[:, None, :].chunk(2, dim=-1)
        return self.norm_final(h) * (1 + scale) + shift


def rotary_frequencies(
    head_dim: int, expression: str, device: torch.device | None = None
) -> Tensor:
    """``ROPE_BASE^(-2i / d)``, or ``1 / ROPE_BASE^(2i / d)`` with the
    ``"reciprocal"`` expression, ``[d/2]`` float32.

    Raises:
        ValueError: If ``expression`` is not one of ``ROTARY_FREQUENCIES``.
    """
    if expression not in ROTARY_FREQUENCIES:
        raise ValueError(
            f"rotary_frequencies must be one of {ROTARY_FREQUENCIES}, "
            f"got {expression!r}"
        )
    half = head_dim // 2
    exponents = torch.arange(half, device=device, dtype=torch.float32) / half
    if expression == "reciprocal":
        return 1.0 / ROPE_BASE**exponents
    return ROPE_BASE ** (-exponents)


def _check_rotary(name: str, values: Tensor, head_dim: int) -> None:
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim
    expected = 1.0 / ROPE_BASE**exponents
    if values.shape != expected.shape:
        raise ValueError(
            f"{name} has shape {tuple(values.shape)}, expected {(head_dim // 2,)}"
        )
    relative = ((values.double() - expected).abs() / expected).max().item()
    if not relative <= _ROTARY_TOLERANCE:
        raise ValueError(
            f"{name} deviates from 1 / 10000^(2j / {head_dim}) by {relative} "
            f"(relative), more than {_ROTARY_TOLERANCE}; the network computes the "
            "rotation from that formula"
        )


class BackboneLayers(NamedTuple):
    """The layers around and including the blocks, whatever names a network
    holds them under. ``output_layer`` is called with the hidden states and
    the condition."""

    time_embedding: nn.Module
    blocks: nn.ModuleList
    output_layer: nn.Module


def run_backbone(
    layers: BackboneLayers,
    h: Tensor,
    t: Tensor,
    attention_mask: Tensor | None,
    position_ids: Tensor | None,
    cache: Cache | None,
    *,
    time_conditioning: bool,
    frequencies: Callable[[torch.device], Tensor],
) -> Tensor:
    """The output layer's result for the hidden states ``h`` ``[B, L, H]``
    after the blocks. ``frequencies`` gives the rotary frequencies ``[d/2]``
    (float32) on a device; the masks are booleans, ``[B, L]`` or ``[B, 1, L,
    L]``."""
    if not time_conditioning:
        # The time is replaced by 0 per row; a time per position by 0 per
        # row too, since the network does not read it.
        t = torch.zeros_like(t) if t.dim() == 1 else t.new_zeros(h.shape[0])
    # SiLU before every adaLN regression, as in DiT; computed once and shared.
    cond = F.silu(layers.time_embedding(t))
    if position_ids is None:
        positions = torch.arange(h.shape[1], device=h.device, dtype=torch.float32)
        angles = positions[:, None] * frequencies(h.device)[None, :]
    else:
        angles = rotary_angles(position_ids, frequencies(h.device))
    rotary = (torch.cos(angles), torch.sin(angles))
    if attention_mask is None:
        key_mask = None
    elif attention_mask.dim() == 4:
        key_mask = attention_mask
    else:
        key_mask = attention_mask[:, None, None, :]
    if cache is None:
        for block in layers.blocks:
            h = block(h, cond, rotary, key_mask)
    else:
        for index, block in enumerate(layers.blocks):
            h = block(h, cond, rotary, key_mask, cache=cache, layer_index=index)
    return layers.output_layer(h, cond)


def network_capabilities(*, time_conditioning: bool) -> tuple[str, ...]:
    """What the call of a DDiT network takes: structured masks and position
    ids; also, when the network does not read the time, a time per position
    and the cache of a clean prefix (with time conditioning, the time of the
    row conditions every position and changes from call to call, so cached
    keys and values would not be those of the current call)."""
    names = ("attention_structure", "position_ids")
    if time_conditioning:
        return names
    return (*names, "positionwise_time", "prefix_cache")


def run_network(
    run: Callable[..., Tensor],
    state: Tensor,
    timestep: Tensor | None,
    attention_mask: Tensor | None,
    position_ids: Tensor | None,
    cache: Cache | None,
    *,
    name: str,
    num_layers: int,
    time_conditioning: bool,
) -> Tensor:
    """Check the inputs of a call on ``state`` (``[B, L]`` tokens or ``[B, L,
    D]``) and run the network.

    ``run`` embeds the state, runs the backbone and projects out. It is
    called as ``run(state, timestep, mask)`` without position ids, as
    ``run(state, timestep, mask, position_ids)`` with them, and with the
    keyword ``cache`` too after the positions a cache holds. ``name`` is the
    class named in the messages.

    Raises:
        ValueError: As the ``forward`` of :class:`~dlmkit.models.DDiTModel`,
            for the time, the mask, the position ids and the cache.
    """
    if timestep is None:
        if time_conditioning:
            raise ValueError(f"{name} with time conditioning needs timestep")
        timestep = torch.zeros(state.shape[0], device=state.device)
    elif time_conditioning and timestep.dim() != 1:
        raise ValueError(
            f"{name} with time conditioning reads one time per row, "
            f"timestep [B]; got {tuple(timestep.shape)}"
        )
    if cache is None:
        mask = network_mask(attention_mask, state.shape)
        positions = checked_position_ids(position_ids, state.shape)
        # The three-argument call of 0.1 without position ids, so that a
        # subclass overriding run_ends(state, time, mask) keeps working.
        if positions is None:
            return run(state, timestep, mask)
        return run(state, timestep, mask, positions)
    if time_conditioning:
        raise ValueError(
            f"{name} with time conditioning does not take a cache: the "
            "time of the row conditions every position, so cached keys and "
            "values would not be those of a call at another time"
        )
    past = network_prefix_length(cache, num_layers, name)
    batch, length = int(state.shape[0]), int(state.shape[1])
    mask = network_mask(attention_mask, state.shape, past)
    positions = checked_position_ids(position_ids, state.shape)
    if positions is None:
        positions = torch.arange(past, past + length, device=state.device)
        positions = positions[None].expand(batch, length)
    return run(state, timestep, mask, positions, cache=cache)
