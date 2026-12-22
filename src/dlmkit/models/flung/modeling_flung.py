"""The network of the published FLUNG 8B weights (Abdessaied et al., 2026,
"Towards Training Your Language Flow Model from Scratch";
``black-forest-labs/flung-8b``).

The publisher's code is under a non-commercial licence and is not used: this
network is written from a description of the computation, the order of the
operations, their precision and the memory layout of the attention's inputs
included. On the CPU, in the configurations, weights and calls recorded from
the publisher's code (``tests/models/ports/test_flung.py``: float32 weights
without autocast and bf16 weights under the bf16 autocast, one thread), its
outputs equal the publisher's network bit for bit; other devices and inputs
are not compared. It returns the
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
  position ``[B, L]``, and the condition keeps that form (``[B, H]`` or
  ``[B, L, H]``). When some time is positive, the target time must have
  the time's form (a single value counts as one per row), as the published
  network takes the two in one shape; another form raises ``ValueError``.
  The condition of
  a position whose time is positive is ``time_embedding(t) +
  target_time_embedding(target)``; that of a position whose time is 0 is
  ``time_embedding(t)`` alone, chosen per position, so that nothing at such
  a position depends on its target time (a NaN or an infinity there
  included). A state whose times are all 0 is computed as without a target
  time: same forms, same shapes, same operations.
- Blocks: each has two stages, attention then MLP. Each stage has its own
  bias-free linear map of ``SiLU(condition)`` to ``3H``, read as three
  consecutive parts of width ``H``: shift, scale and gate (one per row, or
  per position, applied to every position of the row). A stage computes
  ``(1 + scale) * LN(x) + shift`` (a layer norm without weights, eps 1e-6),
  its branch, and ``x + gate * branch``.
- Attention: a bias-free projection to ``3H``, laid out ``[3, h, d]``
  (queries, keys, values); an RMS norm of each query and key over ``d``
  (computed in float32 as ``x * rsqrt(mean(x^2) + 1e-6)``, rounded back to
  the input's dtype, then multiplied by a learned weight) and the result
  given the values' dtype; the rotary embedding; scaled dot-product
  attention (``torch.nn.functional.scaled_dot_product_attention``), and a
  bias-free output projection. With every key allowed to every query, no
  mask is passed. The attention is given its inputs in the publisher's
  memory layout, ``[B, h, L, d]`` views of position-major storage: the
  queries and keys are normalised and rotated while position-major (``[B,
  L, h, d]``) and then viewed head-first; the values are a view of the
  projection; with cached positions, the keys and values are the cache's
  (contiguous), and with none, the call's own. Its output is viewed back as
  ``[B, L, H]`` for the output projection.
- Rotary embedding: element ``2i`` paired with element ``2i + 1`` (adjacent
  pairs), with the frequencies ``1 / 10000^(2i / d)`` in float64. The angle
  of a position is its index, made float32 and then float64, times the
  frequency, in float64, and its cosine and sine are rounded to float32;
  all of this runs with autocast disabled, since bf16 represents integers
  exactly only up to 256. The rotation is elementwise, in float32 (the
  queries and keys made float32): ``cos * even - sin * odd`` and ``sin *
  even + cos * odd``, each product rounded and then the two added, with no
  matrix product; the result is rounded back to the dtype of the queries
  and keys.
- MLP: a bias-free linear layer to ``2I``, split in halves ``(a, b)``,
  ``SiLU(a) * b``, a bias-free linear layer to ``H``.
- Output: two layer norms without weights (eps 1e-6) in a row, then a linear
  layer with a bias to the vocabulary (``head``).

Precision: with float32 weights and without autocast everything is float32,
apart from the rotary frequencies and angles (float64). The time features and the joined
state and self-conditioning input are cast to the weights' dtype before
their first linear layers, so that bf16 weights also run without autocast.
Under an autocast whose dtype is the weights' dtype (the publisher's
generation enters the bf16 autocast for bf16 weights), autocast would give
those linear layers the same inputs, so the cast changes nothing there. No
agreement is claimed for other combinations of autocast and weights'
dtype; the comparison with the publisher covers float32 weights without
autocast and bf16 weights under the CPU bf16 autocast.
"""

import math
from typing import Any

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
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
    refuse_output_replacement,
    refuse_resizing,
    self_conditioned,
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
    count = TIME_FEATURES // 2
    rates = (
        torch.arange(count, device=time.device, dtype=torch.float32)
        .mul(-math.log(TIME_PERIOD))
        .div(count)
        .exp()
    )
    phases = time.float().unsqueeze(-1) * rates
    return torch.cat([phases.cos(), phases.sin()], dim=-1)


def _rotary(positions: Tensor, head_dim: int) -> tuple[Tensor, Tensor]:
    """The cosines and sines of the rotary angles of ``positions`` ``[B,
    L]``, ``[B, L, 1, d/2]`` float32 (see the module's docstring)."""
    with torch.autocast(positions.device.type, enabled=False):
        exponents = (
            torch.arange(0, head_dim, 2, dtype=torch.float64, device=positions.device)
            / head_dim
        )
        frequencies = 1.0 / ROPE_BASE**exponents
        indices = positions.to(torch.float32)
        angles = indices.double()[..., None] * frequencies
        return (
            torch.cos(angles).float()[:, :, None],
            torch.sin(angles).float()[:, :, None],
        )


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the adjacent pairs of ``x`` ``[B, L, h, d]`` (position-major) in
    float32, round back to its dtype, and return the head-first view ``[B, h,
    L, d]``: the pairs are joined after the heads are moved first, so that
    the view's strides are those of a reshape of the head-first pairs."""
    pairs = x.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack([cos * even - sin * odd, sin * even + cos * odd], dim=-1)
    return rotated.to(x.dtype).transpose(1, 2).flatten(-2)


_FORMS = {1: "one per row [B]", 2: "one per position [B, L]"}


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


def _norm(x: Tensor) -> Tensor:
    """A layer norm over the last dimension, without weights."""
    return F.layer_norm(x, (x.shape[-1],), eps=NORM_EPS)


def _modulated(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """``(1 + scale) * LN(x) + shift``."""
    return (1.0 + scale) * _norm(x) + shift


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
        """``h`` ``[B, L, H]`` through both stages; ``condition`` is ``[B, H]``
        or ``[B, L, H]``."""
        signal = F.silu(condition)
        batch, _, hidden = h.shape
        # Shift, scale and gate of each stage: three consecutive parts of
        # width H of its modulation, each [B, 1, H] or [B, L, H].
        (a_shift, a_scale, a_gate), (m_shift, m_scale, m_gate) = (
            linear(signal).view(batch, -1, 3, hidden).unbind(dim=-2)
            for linear in (self.attention_modulation, self.mlp_modulation)
        )
        x = _modulated(h, a_shift, a_scale)
        h = h + a_gate * self._attention(x, rotary, mask, cache, layer_index)
        return h + m_gate * self._mlp(_modulated(h, m_shift, m_scale))

    def _mlp(self, x: Tensor) -> Tensor:
        gated, linear = self.mlp_in(x).unflatten(-1, (2, -1)).unbind(dim=-2)
        return self.mlp_out(F.silu(gated) * linear)

    def _attention(
        self,
        x: Tensor,
        rotary: tuple[Tensor, Tensor],
        mask: Tensor | None,
        cache: Cache | None,
        layer_index: int,
    ) -> Tensor:
        projected = self.qkv(x).unflatten(-1, (3, self.num_heads, self.head_dim))
        # Queries, keys and values, each [B, L, heads, d] (position-major).
        q, k, v = projected.unbind(dim=2)
        cos, sin = rotary
        # Head-first views, [B, heads, L, d], of the position-major storage.
        q = _rotate(self.query_norm(q).to(v.dtype), cos, sin)
        k = _rotate(self.key_norm(k).to(v.dtype), cos, sin)
        v = v.transpose(1, 2)
        if cache is not None:
            earlier = cache.get_seq_length(layer_index)
            # The cached positions' keys (normalised and rotated) and values
            # come first, then this call's; with none cached, the call's own
            # are attended to as they are (the values the cache returns, in
            # the layout the call computed them).
            keys, values = cache.update(k, v, layer_index)
            if earlier > 0:
                k, v = keys, values
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.attention_out(attended.transpose(1, 2).flatten(2))


class FLUNGModel(SDPAAttention, DiffusionNetwork):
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

    def get_output_embeddings(self) -> nn.Module:
        """The projection to the vocabulary (``head``), which transformers'
        quantizers and PEFT's ``all-linear`` targets treat as a language
        model's output layer."""
        return self.head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_output_replacement`)."""
        refuse_output_replacement(self)

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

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
                when there is one. When a time is positive it must have the
                form of ``timestep`` (a single value counts as one per row);
                when none is, it is not read and any form is taken.

        Returns:
            ``NetworkOutput`` whose ``logits`` are ``[B, L, V]``, in the
            dtype of the head's output (bf16 under a bf16 autocast).

        Raises:
            ValueError: If ``input_ids`` is given or ``latents`` missing,
                ``timestep`` is missing, a time or the target time has
                another shape, a time is positive and ``target_time`` is
                missing or in another form than ``timestep``, the mask or
                the position ids have another shape (or the mask other
                values), ``self_condition`` has another shape, or the cache
                holds positions in another number of layers than the
                network's, or in layers of different lengths.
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
        noisy = bool((time != 0).any())
        if target is None and noisy:
            raise ValueError(
                "FLUNGModel needs a target_time for a state with a positive "
                "time: the published network is given one at every such call "
                "of its generation, and a call without it is not that network's "
                "computation"
            )
        if not noisy:
            # Without a positive time the target time is not read: the call
            # is the call without it, in the same forms and shapes.
            target = None
        elif target is not None and target.dim() != time.dim():
            raise ValueError(
                "FLUNGModel takes target_time in the form of timestep when a "
                f"time is positive, as the published network does: timestep "
                f"is {_FORMS[time.dim()]}, target_time {_FORMS[target.dim()]} "
                "(a single value counts as one per row)"
            )
        positive = time != 0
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

        h = self_conditioned(self.self_condition_proj, state, self_condition)
        condition = self._condition(time, target, positive)
        rotary = _rotary(positions, self.config.hidden_size // self.config.num_heads)
        for index, block in enumerate(self.blocks):
            h = block(h, condition, rotary, mask, cache, index)
        return NetworkOutput(logits=self.head(_norm(_norm(h))))

    def _condition(
        self, time: Tensor, target: Tensor | None, positive: Tensor
    ) -> Tensor:
        """The condition, ``[B, H]`` or ``[B, L, H]`` for times ``[B]`` or
        ``[B, L]`` (the target time, when given, of the same form): the time's
        embedding, plus the target time's where the time is positive (chosen
        per row or per position)."""
        condition = self.time_embedding(time)
        if target is None or not bool(positive.any()):
            return condition
        jump = self.target_time_embedding(target)
        return torch.where(positive.unsqueeze(-1), condition + jump, condition)
