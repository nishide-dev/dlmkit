"""The network of the published FLUNG 8B weights (Abdessaied et al., 2026,
"Towards Training Your Language Flow Model from Scratch";
``black-forest-labs/flung-8b``).

The publisher's code is under a non-commercial licence and is not used: this
network is written from a description of the computation, the order of the
operations and their precision included, so that its outputs equal the
publisher's network bit for bit (checked against outputs recorded from the
publisher's code, ``tests/models/ports/test_flung.py``). It returns the
publisher's logits; the velocity head of the published checkpoint, which
the publisher's generation never uses, is not part of it.

Computation (H the hidden size, h the heads, d = H / h, I the MLP width):

- Input: a continuous state ``[B, L, H]`` and a self-conditioning input of
  the same shape (zeros when absent), joined as ``[state, self_condition]``
  and mapped back to ``H`` by a linear layer with a bias
  (``self_condition_proj``). There is no other input projection and no
  input norm.
- Condition: two time embeddings of the same form, one of the state's time
  ``t`` (``time_embedding``) and one of the target time
  (``target_time_embedding``). Each takes 256 sinusoidal features of its
  time, read as given (no scaling): with ``f_k = exp(k * (-ln 10000) /
  128)`` for ``k = 0 .. 127`` (the product with ``-ln 10000`` formed
  first, then divided by 128, in float32), the cosines of ``time * f_k``
  then their sines, in float32; then a linear layer to ``H``, SiLU and a
  linear layer, both with biases. A time is one per row ``[B]`` or one per
  position ``[B, L]``, and the embedding keeps that form. The condition of
  a position whose time is positive is ``time_embedding(t) +
  target_time_embedding(target)``; that of a position whose time is 0 is
  ``time_embedding(t)`` alone, chosen per position, so that nothing at such
  a position depends on its target time (a NaN or an infinity there
  included). A state whose times are all 0 does not compute the target
  time's embedding at all.
- Blocks: each has two stages, attention then MLP, each modulated by a
  bias-free linear map of ``SiLU(condition)`` split into (shift, scale,
  gate) in that order (per row, or per position for a per-position
  condition). A stage computes ``(1 + scale) * LN(x) + shift`` (a layer
  norm without weights, eps 1e-6), its branch, and ``x + gate * branch``.
- Attention: a bias-free projection to ``3H``, laid out ``[3, h, d]``
  (queries, keys, values); an RMS norm of each query and key over ``d``
  (computed in float32 as ``x * rsqrt(mean(x^2) + 1e-6)``, rounded back to
  the input's dtype, then multiplied by a learned weight) and the result
  given the values' dtype; the rotary embedding; scaled dot-product
  attention (``torch.nn.functional.scaled_dot_product_attention``), and a
  bias-free output projection. With every key allowed to every query, no
  mask is passed.
- Rotary embedding: element ``2i`` paired with element ``2i + 1`` (adjacent
  pairs), with the frequencies ``1 / 10000^(2i / d)`` in float64; the angle
  of a position is its index in float32 (converted with autocast off, so
  that indices above 256 are not rounded to bf16) times the frequency, in
  float64; its cosine and sine are rounded to float32. The rotation is
  computed in float32 (``cos * even - sin * odd``, ``sin * even + cos *
  odd``) and rounded back to the dtype of the queries and keys.
- MLP: a bias-free linear layer to ``2I``, split in halves ``(a, b)``,
  ``SiLU(a) * b``, a bias-free linear layer to ``H``.
- Output: two layer norms without weights (eps 1e-6) in a row, then a linear
  layer with a bias to the vocabulary (``head``).

Precision: with float32 weights everything is float32, apart from the
rotary frequencies and angles (float64). Under autocast (the publisher's
generation enters the CPU or CUDA bf16 autocast), the network calls the
same operations in the same order and leaves the choice of each
operation's dtype to autocast; only the time features and the state are
given to the first linear layers in the weights' dtype, which is what
autocast gives them, so that bf16 weights also run without autocast.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import Cache
from transformers import initialization as init

from dlmkit.models._layers import (
    SelfConditionProjection,
    ZeroLinear,
    checked_position_ids,
    input_dtype,
    network_mask,
)
from dlmkit.models._network import (
    BackboneNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
)
from dlmkit.models._prefix_cache import network_prefix_length
from dlmkit.models.flung.configuration_flung import FLUNGConfig

TIME_FEATURES = 256
TIME_PERIOD = 10_000.0
ROPE_BASE = 10_000.0
NORM_EPS = 1e-6
INIT_STD = 0.02


def _time_features(time: Tensor) -> Tensor:
    """Sinusoidal features of a time ``[...]``, ``[..., 256]`` float32 (see
    the module's docstring)."""
    half = TIME_FEATURES // 2
    index = torch.arange(half, device=time.device, dtype=torch.float32)
    frequencies = torch.exp(-math.log(TIME_PERIOD) * index / half)
    angles = time.float()[..., None] * frequencies
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


def _rotary(positions: Tensor, head_dim: int) -> tuple[Tensor, Tensor]:
    """The cosines and sines of the rotary angles of ``positions`` ``[B,
    L]``, ``[B, 1, L, d/2]`` float32 (see the module's docstring)."""
    with torch.autocast(positions.device.type, enabled=False):
        exponents = (
            torch.arange(0, head_dim, 2, dtype=torch.float64, device=positions.device)
            / head_dim
        )
        frequencies = 1.0 / ROPE_BASE**exponents
        indices = positions.to(torch.float32)
        angles = indices.double()[..., None] * frequencies
        return (
            torch.cos(angles).float()[:, None],
            torch.sin(angles).float()[:, None],
        )


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the adjacent pairs of ``x`` ``[B, h, L, d]`` in float32, and
    round back to its dtype."""
    pairs = x.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack([cos * even - sin * odd, sin * even + cos * odd], dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def _time_form(value: Tensor, batch: int, length: int, name: str) -> Tensor:
    """A time as one per row ``[B]`` or one per position ``[B, L]``; a single
    time (``[]`` or ``[1]``) becomes one per row."""
    if value.dim() == 0 or tuple(value.shape) == (1,):
        return value.reshape(1).expand(batch)
    if tuple(value.shape) in ((batch,), (batch, length)):
        return value
    raise ValueError(
        f"{name} must be a single time, one per row [B] or one per position "
        f"[B, L] with B = {batch}, L = {length}; got {tuple(value.shape)}"
    )


class _TimeEmbedding(nn.Module):
    """Sinusoidal features of a time through ``Linear``, SiLU, ``Linear``.
    The output layer of the target time's embedding starts at zero
    (``zero_output``)."""

    def __init__(self, hidden_size: int, *, zero_output: bool = False) -> None:
        super().__init__()
        self.linear_in = nn.Linear(TIME_FEATURES, hidden_size)
        out = ZeroLinear if zero_output else nn.Linear
        self.linear_out = out(hidden_size, hidden_size)

    def forward(self, time: Tensor) -> Tensor:
        features = _time_features(time).to(input_dtype(self.linear_in))
        return self.linear_out(F.silu(self.linear_in(features)))


class _RMSNorm(nn.Module):
    """RMS norm over the last dimension in float32, rounded back to the
    input's dtype, times a learned weight (initialised to 1)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def reset_parameters(self) -> None:
        init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        wide = x.float()
        normed = wide * torch.rsqrt(wide.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
        return normed.to(x.dtype) * self.weight


class _TruncatedNormalLinear(nn.Linear):
    """A bias-free ``nn.Linear`` drawn from ``N(0, 0.02^2)`` truncated at two
    standard deviations."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)

    def reset_parameters(self) -> None:
        init.trunc_normal_(self.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD)


def _modulation(layer: nn.Linear, condition: Tensor) -> list[Tensor]:
    """(shift, scale, gate) from ``SiLU(condition)``, each ``[B, 1, H]`` for
    a condition per row or ``[B, L, H]`` per position."""
    out = layer(F.silu(condition))
    if out.dim() == 2:
        out = out[:, None, :]
    return list(out.chunk(3, dim=-1))


def _norm(x: Tensor) -> Tensor:
    return F.layer_norm(x, (x.shape[-1],), eps=NORM_EPS)


class FLUNGBlock(nn.Module):
    """One block of the FLUNG network: modulated attention, then a modulated
    gated MLP (see the module's docstring)."""

    def __init__(
        self, hidden_size: int, num_heads: int, intermediate_size: int
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.attention_modulation = ZeroLinear(hidden_size, 3 * hidden_size, bias=False)
        self.qkv = _TruncatedNormalLinear(hidden_size, 3 * hidden_size)
        self.query_norm = _RMSNorm(self.head_dim)
        self.key_norm = _RMSNorm(self.head_dim)
        self.attention_out = _TruncatedNormalLinear(hidden_size, hidden_size)
        self.mlp_modulation = ZeroLinear(hidden_size, 3 * hidden_size, bias=False)
        self.mlp_in = _TruncatedNormalLinear(hidden_size, 2 * intermediate_size)
        self.mlp_out = _TruncatedNormalLinear(intermediate_size, hidden_size)

    def forward(
        self,
        h: Tensor,
        condition: Tensor,
        rotary: tuple[Tensor, Tensor],
        mask: Tensor | None,
        cache: Cache | None,
        layer_index: int,
    ) -> Tensor:
        shift, scale, gate = _modulation(self.attention_modulation, condition)
        x = (1.0 + scale) * _norm(h) + shift
        h = h + gate * self._attention(x, rotary, mask, cache, layer_index)
        shift, scale, gate = _modulation(self.mlp_modulation, condition)
        x = (1.0 + scale) * _norm(h) + shift
        first, second = self.mlp_in(x).chunk(2, dim=-1)
        return h + gate * self.mlp_out(F.silu(first) * second)

    def _attention(
        self,
        x: Tensor,
        rotary: tuple[Tensor, Tensor],
        mask: Tensor | None,
        cache: Cache | None,
        layer_index: int,
    ) -> Tensor:
        batch, length, hidden = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [B, heads, L, d]
        q = self.query_norm(q).to(v.dtype)
        k = self.key_norm(k).to(v.dtype)
        cos, sin = rotary
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if cache is not None:
            # The cached positions' keys (normalised and rotated) and values
            # come first, then this call's.
            k, v = cache.update(k, v, layer_index)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.attention_out(out.transpose(1, 2).reshape(batch, length, hidden))


class FLUNGModel(SDPAAttention, BackboneNetwork):
    """The network of the published FLUNG 8B weights, as a standalone
    ``PreTrainedModel`` (see the module's docstring for the computation).

    It reads a continuous state of width ``H`` (``latents``), its time and
    target time and a self-conditioning input, and returns logits over the
    vocabulary. The call is the networks' common one (see
    :class:`~dlmkit.models.DiffusionNetwork`) with the keywords of its
    capabilities.

    The rule of the target time: the target time has a meaning only at the
    positions whose time is positive, and the network computes nothing from
    it at a position whose time is 0. A call with a positive time and no
    target time is refused, since the published network is always given
    one there by the publisher's generation; a call whose times are all 0
    needs none.

    The cache of a clean prefix: outside the attention every position is
    computed from its own state, time, target time (when its time is
    positive), self-conditioning input and position, with rotary
    frequencies that do not depend on the call, so the network declares
    ``"prefix_cache"``.
    """

    config_class = FLUNGConfig
    config: FLUNGConfig
    _no_split_modules = ["FLUNGBlock"]  # noqa: RUF012 - transformers reads and replaces it
    capabilities: tuple[str, ...] = (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
        "self_condition",
        "target_time",
    )

    def __init__(self, config: FLUNGConfig) -> None:
        super().__init__(config)
        hidden = config.hidden_size
        self.reads_tokens = False
        self.vocab_size = config.vocab_size
        self.embedding_dim = hidden
        self.time_embedding = _TimeEmbedding(hidden)
        self.target_time_embedding = _TimeEmbedding(hidden, zero_output=True)
        self.blocks = nn.ModuleList(
            FLUNGBlock(hidden, config.num_heads, config.intermediate_size)
            for _ in range(config.num_layers)
        )
        self.head = ZeroLinear(hidden, config.vocab_size)
        self.self_condition_proj = SelfConditionProjection(hidden)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        """The first layer the state goes through, the projection of the state
        and its self-conditioning input (the network has no token
        embedding)."""
        return self.self_condition_proj

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
        self_condition: Tensor | None = None,
        target_time: Tensor | None = None,
    ) -> NetworkOutput:
        """Run the network.

        Args:
            input_ids: Not read (the network reads continuous states); must
                be ``None``.
            timestep: The time, a single one (``[]`` or ``[1]``), one per row
                ``[B]`` or one per position ``[B, L]``.
            attention_mask: ``[B, L]``, true or 1 at valid positions; or a
                structured mask ``[B, 1, L, L]``, true (or 1) where the query
                may attend to the key, applied as given. After ``p`` cached
                positions, ``[B, p + L]`` or ``[B, 1, L, p + L]``. A mask
                that allows every key to every query is not passed to the
                attention.
            latents: The state ``[B, L, H]``.
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers; ``None`` is ``0 .. L - 1`` (``p .. p + L - 1``
                after ``p`` cached positions).
            cache: A transformers ``DynamicCache`` holding the keys and
                values of ``p`` earlier positions in every layer (one per
                layer when ``p > 0``; an empty one to start). Each layer
                appends those of the ``L`` positions given and attends to
                all ``p + L``. The cache keeps what was appended (the
                model's ``predict`` cuts it back).
            self_condition: A previous estimate of the clean state, the
                shape of ``latents``; ``None`` reads zeros.
            target_time: The target time, in the forms of ``timestep``; read
                only at the positions whose time is positive, and required
                when there is one.

        Returns:
            ``NetworkOutput`` whose ``logits`` are ``[B, L, V]``, in the
            dtype of the head's output (bf16 under a bf16 autocast).

        Raises:
            ValueError: If ``input_ids`` is given or ``latents`` missing,
                ``timestep`` is missing, a time or the target time has
                another shape, a time is positive and ``target_time`` is
                missing, the mask or the position ids have another shape
                (or the mask other values), ``self_condition`` has another
                shape, or the cache holds positions in another number of
                layers than the network's, or in layers of different
                lengths.
        """
        state = check_inputs(self, input_ids, latents)
        batch, length = int(state.shape[0]), int(state.shape[1])
        if timestep is None:
            raise ValueError("FLUNGModel needs timestep")
        time = _time_form(timestep, batch, length, "timestep")
        target = (
            None
            if target_time is None
            else _time_form(target_time, batch, length, "target_time")
        )
        positive = time != 0
        if target is None and bool(positive.any()):
            raise ValueError(
                "FLUNGModel needs a target_time for a state with a positive "
                "time: the published network is given one at every such call "
                "of its generation, and a call without it is not that network's "
                "computation"
            )
        past = 0
        if cache is not None:
            past = network_prefix_length(cache, self.config.num_layers, "FLUNGModel")
        mask = network_mask(attention_mask, state.shape, past)
        if mask is not None:
            if mask.dim() == 2:
                mask = mask[:, None, None, :]
            if bool(mask.all()):
                mask = None
        positions = checked_position_ids(position_ids, state.shape)
        if positions is None:
            positions = torch.arange(past, past + length, device=state.device)
            positions = positions[None].expand(batch, length)

        h = self.self_conditioned(state, self_condition)
        condition = self._condition(time, target, positive)
        rotary = _rotary(positions, self.config.hidden_size // self.config.num_heads)
        for index, block in enumerate(self.blocks):
            h = block(h, condition, rotary, mask, cache, index)
        return NetworkOutput(logits=self.head(_norm(_norm(h))))

    def _condition(
        self, time: Tensor, target: Tensor | None, positive: Tensor
    ) -> Tensor:
        """The condition of every position: the time's embedding, plus the
        target time's at the positions whose time is positive (chosen per
        position)."""
        condition = self.time_embedding(time)
        if target is None or not bool(positive.any()):
            return condition
        jump = self.target_time_embedding(target)
        if condition.dim() < jump.dim():
            condition, positive = condition[:, None], positive[:, None]
        elif jump.dim() < condition.dim():
            jump = jump[:, None]
        return torch.where(positive[..., None], condition + jump, condition)
