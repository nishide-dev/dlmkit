"""The FLUNG network under the publisher's parameter names (private).

It is the network of the published weights (Abdessaied et al., 2026, "Towards
Training Your Language Flow Model from Scratch"; ``black-forest-labs/flung-8b``).
The modules are named as in the published checkpoint, so that the checkpoint is
read and written without a renaming: ``embed_table``,
``self_cond_proj``, ``time_embed.mlp.{in_layer, out_layer}``,
``ref_time_embed.mlp.{in_layer, out_layer}``, ``blocks.N.{mod1.lin, attn.qkv,
attn.norm.query_norm.scale, attn.norm.key_norm.scale, attn.proj, mod2.lin,
mlp.0, mlp.2}`` and ``output_head.proj``. Only the names are the publisher's;
the code is DLMKit's own.

The computation is written apart from the names under which a class holds the
layers. A class gives its layers through ``_ends`` (the network), ``_layers``
(a block) and the arguments of the functions below, so that every layer stays
a real attribute under one name. The names in the description below are those
of :class:`NetworkEnds`.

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
import re
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import Cache
from transformers import initialization as init

from dlmkit._validation import positive_int
from dlmkit.models._generate import DiffusionGenerateOutput, generate_with_defaults
from dlmkit.models._layers import (
    SelfConditionProjection,
    ZeroLinear,
    checked_position_ids,
    input_dtype,
    network_mask,
)
from dlmkit.models._network import (
    DiffusionModelOutput,
    DiffusionPreTrainedModel,
    SDPAAttention,
    check_inputs,
    refuse_output_replacement,
    refuse_resizing,
    self_conditioned,
)
from dlmkit.models._prefix_cache import network_prefix_length
from dlmkit.models.flung.configuration_flung import _PUBLISHED_ROW_NORM, FlungConfig

if TYPE_CHECKING:
    from dlmkit.methods import DiffusionMethod
    from dlmkit.samplers import FLUNGBlockSampler

TIME_FEATURES = 256
TIME_PERIOD = 10_000.0
ROPE_BASE = 10_000.0
NORM_EPS = 1e-6
INIT_STD = 0.02

FLUNG_IGNORED_KEYS = ("flow_velocity_head.weight", "flow_velocity_head.bias")
"""The publisher's tensors that are not part of the model: the velocity head,
a linear layer that the publisher's generation computes but whose output it
uses only in an update reached when the next time of the grid is at most
0.001; the grid of the published generation settings ends at 0.01, a fixed
setting (``sampler_fixed``, checked at loading), so its output never enters
the result. The network does not hold it, so a model saved with
``save_pretrained`` has no velocity head."""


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


def time_embedding(linear_in: nn.Module, linear_out: nn.Module, time: Tensor) -> Tensor:
    """The features of ``time`` through ``linear_in``, SiLU, ``linear_out``."""
    features = _time_features(time).to(input_dtype(linear_in))
    return linear_out(F.silu(linear_in(features)))


def rms_norm(x: Tensor, weight: Tensor) -> Tensor:
    """RMS norm over the last dimension in float32, rounded back to the
    input's dtype, times ``weight``."""
    wide = x.float()
    normed = wide * torch.rsqrt(wide.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
    return normed.to(x.dtype) * weight


class TruncatedNormalLinear(nn.Linear):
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


class BlockLayers(NamedTuple):
    """The layers of a block, whatever names it holds them under."""

    attention_modulation: nn.Module
    qkv: nn.Module
    query_norm: nn.Module
    key_norm: nn.Module
    attention_out: nn.Module
    mlp_modulation: nn.Module
    mlp_in: nn.Module
    mlp_out: nn.Module


class FLUNGBlockCall(nn.Module):
    """The call of one block: modulated attention, then a modulated gated
    MLP. A block class sets ``num_heads`` and ``head_dim`` and gives its
    layers through ``_layers``."""

    num_heads: int
    head_dim: int

    def _layers(self) -> BlockLayers:
        raise NotImplementedError(f"{type(self).__name__} does not give its layers")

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
        layers = self._layers()
        signal = F.silu(condition)
        batch, _, hidden = h.shape
        # Shift, scale and gate of each stage: three consecutive parts of
        # width H of its modulation, each [B, 1, H] or [B, L, H].
        (a_shift, a_scale, a_gate), (m_shift, m_scale, m_gate) = (
            linear(signal).view(batch, -1, 3, hidden).unbind(dim=-2)
            for linear in (layers.attention_modulation, layers.mlp_modulation)
        )
        x = _modulated(h, a_shift, a_scale)
        h = h + a_gate * self._attention(layers, x, rotary, mask, cache, layer_index)
        return h + m_gate * self._mlp(layers, _modulated(h, m_shift, m_scale))

    def _mlp(self, layers: BlockLayers, x: Tensor) -> Tensor:
        gated, linear = layers.mlp_in(x).unflatten(-1, (2, -1)).unbind(dim=-2)
        return layers.mlp_out(F.silu(gated) * linear)

    def _attention(
        self,
        layers: BlockLayers,
        x: Tensor,
        rotary: tuple[Tensor, Tensor],
        mask: Tensor | None,
        cache: Cache | None,
        layer_index: int,
    ) -> Tensor:
        projected = layers.qkv(x).unflatten(-1, (3, self.num_heads, self.head_dim))
        # Queries, keys and values, each [B, L, heads, d] (position-major).
        q, k, v = projected.unbind(dim=2)
        cos, sin = rotary
        # Head-first views, [B, heads, L, d], of the position-major storage.
        q = _rotate(layers.query_norm(q).to(v.dtype), cos, sin)
        k = _rotate(layers.key_norm(k).to(v.dtype), cos, sin)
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
        return layers.attention_out(attended.transpose(1, 2).flatten(2))


class NetworkEnds(NamedTuple):
    """The layers of a network, whatever names it holds them under."""

    self_condition_proj: nn.Module
    time_embedding: nn.Module
    target_time_embedding: nn.Module
    blocks: nn.ModuleList
    head: nn.Module


class FlungTimeMLP(nn.Module):
    """The two layers of a time embedding. The output layer of the target
    time's embedding starts at zero (``zero_output``)."""

    def __init__(self, width: int, *, zero_output: bool) -> None:
        super().__init__()
        self.in_layer = nn.Linear(TIME_FEATURES, width)
        self.out_layer = (ZeroLinear if zero_output else nn.Linear)(width, width)


class FlungTimeEmbedding(nn.Module):
    """Sinusoidal features of a time through ``Linear``, SiLU, ``Linear``."""

    def __init__(self, width: int, *, zero_output: bool = False) -> None:
        super().__init__()
        self.mlp = FlungTimeMLP(width, zero_output=zero_output)

    def forward(self, time: Tensor) -> Tensor:
        return time_embedding(self.mlp.in_layer, self.mlp.out_layer, time)


class FlungRMSNorm(nn.Module):
    """RMS norm over the last dimension in float32, rounded back to the
    input's dtype, times the learned ``scale`` (initialised to 1)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def reset_parameters(self) -> None:
        init.ones_(self.scale)

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.scale)


class FlungQueryKeyNorm(nn.Module):
    """The norms of the queries and of the keys (a container without a
    forward of its own)."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.query_norm = FlungRMSNorm(head_dim)
        self.key_norm = FlungRMSNorm(head_dim)


class FlungAttention(nn.Module):
    """The layers of a block's attention (a container without a forward of
    its own)."""

    def __init__(self, width: int, head_dim: int) -> None:
        super().__init__()
        self.qkv = TruncatedNormalLinear(width, 3 * width)
        self.norm = FlungQueryKeyNorm(head_dim)
        self.proj = TruncatedNormalLinear(width, width)


class FlungModulation(nn.Module):
    """The map of the condition to a stage's shift, scale and gate, zero at
    initialisation (a container without a forward of its own)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.lin = ZeroLinear(width, 3 * width, bias=False)


class FlungOutputHead(nn.Module):
    """The output layer, zero at initialisation (a container without a
    forward of its own)."""

    def __init__(self, width: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = ZeroLinear(width, vocab_size)


class FlungBlock(FLUNGBlockCall):
    """One block under the publisher's names: modulated attention, then a
    modulated gated MLP."""

    def __init__(self, config: FlungConfig) -> None:
        super().__init__()
        width, inner = config.d_model, config.intermediate_size
        self.num_heads = config.n_heads
        self.head_dim = width // config.n_heads
        self.mod1 = FlungModulation(width)
        self.attn = FlungAttention(width, self.head_dim)
        self.mod2 = FlungModulation(width)
        # Named 0 and 2 as in the checkpoint; the gated activation between
        # them, which halves the width, has no weights.
        self.mlp = nn.ModuleDict(
            {
                "0": TruncatedNormalLinear(width, 2 * inner),
                "2": TruncatedNormalLinear(inner, width),
            }
        )

    def _layers(self) -> BlockLayers:
        return BlockLayers(
            attention_modulation=self.mod1.lin,
            qkv=self.attn.qkv,
            query_norm=self.attn.norm.query_norm,
            key_norm=self.attn.norm.key_norm,
            attention_out=self.attn.proj,
            mlp_modulation=self.mod2.lin,
            mlp_in=self.mlp["0"],
            mlp_out=self.mlp["2"],
        )


class FlungTokenRepresentation(nn.Module):
    """How the embedding table of a :class:`FlungModel` is read: what
    :class:`~dlmkit.samplers.FLUNGBlockSampler` asks of a representation,
    computed as :class:`~dlmkit.models.EmbeddingRepresentation` with
    ``normalize`` computes it.

    A view: ``embedding`` is the model's own table, called as a module (so
    that its hooks apply), and the view holds no tensor of its own. A clean
    state is a row rescaled to the norm 1.2, the published ``embed_scale``,
    the only one :class:`FlungConfig` accepts."""

    normalize = True

    def __init__(self, embedding: nn.Module, vocab_size: int, width: int) -> None:
        super().__init__()
        self.embedding = embedding
        self.vocab_size = vocab_size
        self.embedding_dim = width

    def _row_scale(self) -> float:
        """The norm of the rows in use."""
        return _PUBLISHED_ROW_NORM

    def _rows(self, device: torch.device) -> Tensor:
        """The learned rows, ``[V, D]``, before any rescaling. The ids are
        made on ``device``, the device of the computation, not read from the
        weight, which an offloading hook may keep on the meta device."""
        return self.embedding(torch.arange(self.vocab_size, device=device))

    def encode(self, input_ids: Tensor) -> Tensor:
        """The clean states of tokens, ``[B, L]`` long -> ``[B, L, D]``."""
        return self._row_scale() * F.normalize(self.embedding(input_ids), dim=-1)


class FlungModel(SDPAAttention, DiffusionPreTrainedModel):
    """The FLUNG network with the publisher's parameter names and
    configuration (:class:`FlungConfig`, ``model_type`` ``"flung"``).

    The published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The network reads a continuous state
    (``latents``) with its time, target time and self-conditioning input, and
    takes a structured attention mask, position ids and the cache of a clean
    prefix; attention is computed with ``scaled_dot_product_attention`` only.

    The target time has a meaning only at the positions whose time is
    positive, and the network computes nothing from it at a position whose
    time is 0. A call with a positive time and no target time is refused,
    since the publisher's generation always gives the published network one
    there; a call whose times are all 0 needs none.

    Outside the attention every position is computed from its own state,
    time, target time (when its time is positive), self-conditioning input
    and position, with rotary frequencies that do not depend on the call, so
    the network declares ``"prefix_cache"``.

    The model holds the embedding table (``embed_table``), whose rows give
    the clean states. ``forward`` reads states and not the table; the table's
    rows are the learned ones, before the normalisation with which a clean
    state is formed. ``token_representation`` declares how the table is read.
    A new table is drawn from ``N(0, 1)``.

    It does not hold the checkpoint's velocity head
    (``flow_velocity_head.{weight, bias}``), which the publisher's generation
    with its fixed settings never uses: loading ignores those two tensors
    without looking at their values, and a saved model has none.

    The network refuses, when it is built, a configuration that
    :meth:`FlungConfig.check` refuses (one changed after it was built).

    :meth:`generate` runs :class:`~dlmkit.samplers.FLUNGBlockSampler` with the
    settings of the published model. It is neither the publisher's method of that
    name nor transformers' (the class has no ``GenerationMixin``, and
    ``can_generate()`` is false).
    """

    config_class = FlungConfig
    config: FlungConfig
    _no_split_modules = ["FlungBlock"]  # noqa: RUF012 - transformers reads and replaces it
    _keys_to_ignore_on_load_unexpected = [  # noqa: RUF012 - transformers reads and replaces it
        # \Z, not $, which also matches before a final newline.
        rf"^{re.escape(key)}\Z"
        for key in FLUNG_IGNORED_KEYS
    ]
    reads_tokens = False
    capabilities: tuple[str, ...] = (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
        "self_condition",
        "target_time",
    )

    def __init__(self, config: FlungConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        super().__init__(config)
        width = config.d_model
        self.vocab_size = config.vocab_size
        self.embedding_dim = width
        self.embed_table = nn.Embedding(config.vocab_size, width)
        self.self_cond_proj = SelfConditionProjection(width)
        self.time_embed = FlungTimeEmbedding(width)
        self.ref_time_embed = FlungTimeEmbedding(width, zero_output=True)
        self.blocks = nn.ModuleList(FlungBlock(config) for _ in range(config.depth))
        self.output_head = FlungOutputHead(width, config.vocab_size)
        self.post_init()

    def _ends(self) -> NetworkEnds:
        return NetworkEnds(
            self_condition_proj=self.self_cond_proj,
            time_embedding=self.time_embed,
            target_time_embedding=self.ref_time_embed,
            blocks=self.blocks,
            head=self.output_head.proj,
        )

    @property
    def token_representation(self) -> FlungTokenRepresentation:
        """The declaration of how the embedding table is read, which a method
        bound to the model gives as its ``representation``: a view of the
        table, made at each access and not a child of the model."""
        return FlungTokenRepresentation(
            self.embed_table, self.vocab_size, self.embedding_dim
        )

    def get_input_embeddings(self) -> nn.Module:
        """The embedding table (which ``forward`` does not read)."""
        return self.embed_table

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def get_output_embeddings(self) -> nn.Module:
        """The projection to the vocabulary (``output_head.proj``)."""
        return self.output_head.proj

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_output_replacement`)."""
        refuse_output_replacement(self)

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def default_method(self) -> "DiffusionMethod":
        """:func:`~dlmkit.methods.flung_method`: what :meth:`generate`, DLMKit's
        samplers and evaluation use without ``method=``. It is for inference; it
        computes no loss."""
        from dlmkit.methods import flung_method

        return flung_method()

    def default_sampler(
        self,
        *,
        steps: int | None = None,
        stable_stop: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_new_tokens: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
    ) -> "FLUNGBlockSampler":
        """:func:`~dlmkit.methods.flung_sampler` for ``max_new_tokens`` tokens,
        with the settings of :meth:`generate` that are given in the place of its
        own: what ``generate`` uses.

        The sampler holds the number of tokens that it generates and takes no
        canvas of another length, except that it generates no more than the
        context of 16,384 positions leaves after the prompt. The configuration
        is not read: its ``eos_token_id`` is not the token that ends the
        published model's replies.

        Raises:
            TypeError: Without ``max_new_tokens``. Evaluation calls this without
                arguments when ``sampler=`` is left out, and so refuses.
        """
        from dlmkit.methods import flung_sampler
        from dlmkit.samplers import FLUNGBlockSampler

        if max_new_tokens is None:
            raise TypeError(
                "FlungModel needs max_new_tokens for its sampler, which generates "
                "one number of tokens and takes no other length. Where a sampler "
                "is taken, pass sampler=model.default_sampler(max_new_tokens=N), "
                "with N the number of tokens that the task or the request generates"
            )
        preset = flung_sampler()
        return FLUNGBlockSampler(
            preset.steps if steps is None else steps,
            stable_stop=preset.stable_stop if stable_stop is None else stable_stop,
            temperature=preset.temperature if temperature is None else temperature,
            top_p=preset.top_p if top_p is None else top_p,
            max_new_tokens=max_new_tokens,
            eos_token_id=preset.eos_token_id if eos_token_id is None else eos_token_id,
            pad_token_id=preset.pad_token_id if pad_token_id is None else pad_token_id,
        )

    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        max_new_tokens: int = 2048,
        generator: torch.Generator | None = None,
        return_dict_in_generate: bool = False,
        steps: int | None = None,
        stable_stop: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
    ) -> Tensor | DiffusionGenerateOutput:
        """Generate at most ``max_new_tokens`` tokens after one prompt, block by
        block, with :meth:`default_method` and :meth:`default_sampler`: the
        result is that of ``sampler.sample(model, ...)`` with these two, cut
        where the row ends. For another method or sampler, call the sampler.

        A setting left at ``None`` has the value of
        :func:`~dlmkit.methods.flung_sampler`, which is the publisher's default.
        The row ends one past its first generated end-of-sequence token, and no
        block is generated after the one that holds it.

        This is neither the publisher's ``generate`` nor transformers': the
        publisher's draws from a fixed seed by default and returns a dictionary,
        and other arguments (``end_id``, ``seed``; ``generation_config``,
        ``logits_processor``, ``streamer``, ...) are a ``TypeError``.

        Args:
            input_ids: The prompt, ``[1, P]``: one row, already in the
                publisher's chat format where that is wanted.
            attention_mask: ``[1, P]``. Accepted when it marks no padding, which
                the sampler does not take.
            max_new_tokens: The most tokens to generate. As the publisher's
                routine, no more are generated than the context of 16,384
                positions leaves after the prompt. The sampler is built with the
                number that results.
            generator: The generator every random number is drawn from, on the
                model's device; ``None`` draws from torch's default one.
            return_dict_in_generate: Return the counts beside the tokens.
            steps: The most denoising calls on a block, at least 2 and at least
                ``stable_stop``; 64 by default.
            stable_stop: End a block early when its argmax has equalled the
                previous step's, at every position, in this many steps in a row;
                4 by default, 0 for no early end.
            temperature: The temperature of the distribution whose mean is the
                estimate of the clean state, positive; 0.3 by default.
            top_p: The probability mass kept in that distribution; 0.9 by
                default.
            eos_token_id: The token that ends the row. ``None`` is 151645, the
                ``<|im_end|>`` of the published tokenizer, and not the
                configuration's ``eos_token_id``. The rule cannot be switched
                off; a token that the model does not generate ends nothing.
            pad_token_id: The id that the sampler writes after the end of the
                row; those positions are cut off here.

        Returns:
            The prompt and the generated tokens, ``[1, L]`` with ``L`` at most
            ``P + max_new_tokens``; with ``return_dict_in_generate``, a
            ``ModelOutput`` with them as ``sequences``, the number of model
            calls ``nfe`` (those that write the prompt and the finished blocks
            to the cache included) and ``lengths``, where the row ends (the
            prompt included).

        Raises:
            TypeError: If the class of the model overrides ``forward`` without
                declaring the defaults again, or declares none.
            TypeError, ValueError, IncompatibleComponentsError: For invalid
                arguments, more than one row, padding, or a prompt that fills
                the context, as :class:`~dlmkit.samplers.FLUNGBlockSampler` and
                its ``sample``; all before any random draw or model call.
        """
        # Imported here: the samplers and the methods' presets import the models.
        from dlmkit.samplers.flung_block import _budget

        new = positive_int("max_new_tokens", max_new_tokens)
        if isinstance(input_ids, Tensor) and input_ids.dim() == 2:
            # A prompt that leaves no room is the sampler's to refuse.
            new = max(_budget(input_ids.shape[1], new), 1)
        return generate_with_defaults(
            self,
            input_ids,
            attention_mask,
            max_new_tokens=new,
            generator=generator,
            return_dict_in_generate=return_dict_in_generate,
            settings={
                "steps": steps,
                "stable_stop": stable_stop,
                "temperature": temperature,
                "top_p": top_p,
                # The sampler generates its own number of tokens and takes no
                # other length.
                "max_new_tokens": new,
                "eos_token_id": eos_token_id,
                "pad_token_id": pad_token_id,
            },
        )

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
    ) -> DiffusionModelOutput:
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
                all ``p + L``. The cache keeps what was appended
                (:meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` cuts it back).
            self_condition: A previous estimate of the clean state, the
                shape of ``latents``; ``None`` reads zeros.
            target_time: The target time, in the forms of ``timestep``; read
                only at the positions whose time is positive, and required
                when there is one. When a time is positive it must have the
                form of ``timestep`` (a single value counts as one per row);
                when none is, it is not read and any form is taken.

        Returns:
            ``DiffusionModelOutput`` whose ``logits`` are ``[B, L, V]``, in the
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
        name = type(self).__name__
        state = check_inputs(self, input_ids, latents)
        batch, length = int(state.shape[0]), int(state.shape[1])
        if timestep is None:
            raise ValueError(f"{name} needs timestep")
        time = _time_form(timestep, batch, length, "timestep")
        target = (
            None
            if target_time is None
            else _time_form(target_time, batch, length, "target_time")
        )
        noisy = bool((time != 0).any())
        if target is None and noisy:
            raise ValueError(
                f"{name} needs a target_time for a state with a positive "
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
                f"{name} takes target_time in the form of timestep when a "
                f"time is positive, as the published network does: timestep "
                f"is {_FORMS[time.dim()]}, target_time {_FORMS[target.dim()]} "
                "(a single value counts as one per row)"
            )
        positive = time != 0
        past = 0
        if cache is not None:
            past = network_prefix_length(cache, self.config.num_hidden_layers, name)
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

        ends = self._ends()
        h = self_conditioned(ends.self_condition_proj, state, self_condition)
        condition = self._condition(ends, time, target, positive)
        rotary = _rotary(
            positions, self.config.hidden_size // self.config.num_attention_heads
        )
        for index, block in enumerate(ends.blocks):
            h = block(h, condition, rotary, mask, cache, index)
        return DiffusionModelOutput(logits=ends.head(_norm(_norm(h))))

    def _condition(
        self,
        ends: NetworkEnds,
        time: Tensor,
        target: Tensor | None,
        positive: Tensor,
    ) -> Tensor:
        """The condition, ``[B, H]`` or ``[B, L, H]`` for times ``[B]`` or
        ``[B, L]`` (the target time, when given, of the same form): the time's
        embedding, plus the target time's where the time is positive (chosen
        per row or per position)."""
        condition = ends.time_embedding(time)
        if target is None or not bool(positive.any()):
            return condition
        jump = ends.target_time_embedding(target)
        return torch.where(positive.unsqueeze(-1), condition + jump, condition)
