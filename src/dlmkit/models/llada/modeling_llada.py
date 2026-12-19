"""DLMKit's port of the LLaDA network.

Written from the description of the published network's behaviour (Nie et
al., 2025, and the published checkpoint's names and shapes), with
transformers' building blocks for the normalisation and the feed-forward
layer. No code of the publishers is copied (``docs/licensing.md``).

What the port reproduces of the published network, because its logits depend
on it bit for bit in bfloat16:

- the rotary embedding's sine and cosine table is computed once in float32 on
  the CPU, for ``max_position_embeddings`` positions, and moved to the
  activations' device (CPU and CUDA give different last bits for sin and cos);
- queries and keys are rotated in float32 and returned to their dtype
  (``rope_full_precision``);
- key padding enters the attention as an additive float32 bias (zero for
  valid keys, float32's lowest value for padded ones), which each layer casts
  to the activations' dtype and clamps to that dtype's lowest finite value;
  without padding no mask is passed;
- with ``exact_attention_kernel`` (the default), the attention calls do not
  use torch's memory-efficient backend. The published network disables it
  for the whole process when it is built; the port sets torch's process-wide
  backend flags with ``torch.nn.attention.sdpa_kernel`` for the duration of
  each attention call and restores them afterwards. Other threads of the
  process see the restricted setting during the call, so with the option on
  the model must not run concurrently with other attention calls in the same
  process. With the option off, the flags are never touched.

Beyond the published network's call, the port takes a structured attention
mask and position ids (the capabilities ``"attention_structure"`` and
``"position_ids"``). The published weights were not trained with structured
masks or explicit position ids. Their behaviour and output quality under these
inputs have not been validated; training may be needed for a particular use.
The port handles them as follows:

- a structured mask ``[B, 1, L, L]`` (True where the query may attend to the
  key) enters the attention as a float32 bias of the same form as the
  padding bias (zero where allowed, float32's lowest value elsewhere), cast
  and clamped by each layer in the same way;
- position ids select the rows of the rotary table at those positions, so
  the ids ``0 .. L - 1`` give the default call bit for bit; for ids beyond
  the table or below 0, a table is computed in the same way for that call
  only, and not kept.

The port also takes the cache of a clean prefix (the capability
``"prefix_cache"``): with a transformers ``DynamicCache`` holding the rotated
keys and the values of ``p`` earlier positions in every layer, the call on
the next ``q`` positions appends theirs (``cache.update``, before the keys
and values are shared among the query heads) and attends to all ``p + q``;
the mask is then ``[B, 1, q, p + q]`` (the same float32 bias as above) or
``[B, p + q]``, and the positions default to ``p .. p + q - 1``. Every other
part of the computation is per position, and the rotary frequencies depend
on ``rope_theta`` alone, so this gives the rows of the call on all ``p + q``
positions in every configuration. The published weights were trained with
bidirectional attention, under which the cached positions would see later
ones: the model's ``predict`` refuses such a call on a non-empty cache.
Declaring the capability is a statement about the exactness of the cached
call under a structure whose prefix does not look forward, not about what
the published weights produce under such a structure.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Cache, PreTrainedModel
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

from dlmkit.models._layers import checked_position_ids, network_mask
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
)
from dlmkit.models._prefix_cache import network_prefix_length
from dlmkit.models.llada.configuration_llada import LLaDAConfig


def _rotate_half(x: Tensor) -> Tensor:
    """``(-x2, x1)`` for the halves ``x1, x2`` of the last dimension."""
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class LLaDAAttention(nn.Module):
    """Bidirectional multi-head attention with rotary embeddings and
    optional key/value head sharing; no biases."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.full_precision = config.rope_full_precision
        width = config.hidden_size
        self.q_proj = nn.Linear(width, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            width, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            width, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, width, bias=False)
        # Every backend but the memory-efficient one (and the ERROR value).
        self.backends: list[SDPBackend] | None = (
            [
                backend
                for name, backend in SDPBackend.__members__.items()
                if name not in ("ERROR", "EFFICIENT_ATTENTION")
            ]
            if config.exact_attention_kernel
            else None
        )

    def rotate(self, x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
        """``x`` rotated by the table, in float32 with ``full_precision``,
        else in ``x``'s dtype; returned in ``x``'s dtype."""
        work = x.float() if self.full_precision else x
        with torch.autocast(x.device.type, enabled=False):
            # x cos + rotate_half(x) sin, in the working dtype.
            rotated = work * cos.to(work.dtype) + _rotate_half(work) * sin.to(
                work.dtype
            )
        return rotated.to(x.dtype)

    def forward(
        self,
        hidden: Tensor,
        sin: Tensor,
        cos: Tensor,
        bias: Tensor | None,
        *,
        cache: Cache | None = None,
        layer_index: int = 0,
    ) -> Tensor:
        batch, length, width = hidden.shape
        q = self.q_proj(hidden).view(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        v = self.v_proj(hidden).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = self.rotate(q, sin, cos), self.rotate(k, sin, cos)
        if cache is not None:
            # The cached positions' keys (rotated at their positions) and
            # values come first, then this call's; each key head once.
            k, v = cache.update(k, v, layer_index)
        if bias is not None and bias.dtype != k.dtype:
            # float32's lowest value overflows to -inf in a narrower dtype;
            # the bias is clamped to that dtype's lowest finite value instead.
            bias = bias.to(k.dtype).clamp(min=torch.finfo(k.dtype).min)
        if self.num_key_value_heads != self.num_heads:
            repeats = self.num_heads // self.num_key_value_heads
            k = k.repeat_interleave(repeats, dim=1, output_size=self.num_heads)
            v = v.repeat_interleave(repeats, dim=1, output_size=self.num_heads)
        if self.backends is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            # Process-wide flags, set for this call and restored after it.
            with sdpa_kernel(self.backends):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = out.transpose(1, 2).contiguous().view(batch, length, width)
        return self.o_proj(out)


class LLaDADecoderLayer(GradientCheckpointingLayer):
    """A pre-norm block: attention and a SwiGLU feed-forward layer, each
    after an RMS normalisation and added to the residual stream."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = LLaDAAttention(config)
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = LlamaMLP(config)

    def forward(
        self,
        hidden: Tensor,
        sin: Tensor,
        cos: Tensor,
        bias: Tensor | None,
        *,
        cache: Cache | None = None,
        layer_index: int = 0,
    ) -> Tensor:
        if cache is None:
            hidden = hidden + self.self_attn(
                self.input_layernorm(hidden), sin, cos, bias
            )
        else:
            hidden = hidden + self.self_attn(
                self.input_layernorm(hidden),
                sin,
                cos,
                bias,
                cache=cache,
                layer_index=layer_index,
            )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class LLaDABody(nn.Module):
    """The token embedding, the blocks and the final normalisation (the
    ``model`` of :class:`LLaDAModel`, a container without a forward of its
    own)."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        # Typed as a module: resizing the vocabulary may replace it.
        self.embed_tokens: nn.Module = nn.Embedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            LLaDADecoderLayer(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class LLaDAModel(SDPAAttention, DiffusionNetwork):
    """DLMKit's port of the LLaDA network, a ``PreTrainedModel`` with the
    network call of :class:`~dlmkit.models.DiffusionNetwork`.

    The modules have transformers' Llama names (``model.embed_tokens``,
    ``model.layers.N.self_attn.q_proj``, ``model.layers.N.mlp.gate_proj``,
    ``model.norm``, ``lm_head``); reading a published checkpoint
    (``DiffusionLanguageModel.from_pretrained``) maps its names onto them, and
    ``save_pretrained`` writes these names, so a saved port is read back
    without a mapping. The module
    docstring lists the numerical details reproduced from the published
    network.

    The network is not conditioned on time: ``timestep`` is accepted, as by
    every network, and not read. Gradient checkpointing is supported
    (``supports_gradient_checkpointing``): enable it with transformers'
    ``activation_checkpointing_enable`` (transformers 5.23.0 and later, which
    deprecate the older name) or ``gradient_checkpointing_enable`` (before
    5.23.0). Attention is computed with
    ``torch.nn.functional.scaled_dot_product_attention``: the configuration's
    ``_attn_implementation`` is ``"sdpa"``, and another ``attn_implementation``
    is refused. The keys and values of a clean prefix can be cached between
    calls (``cache``, the module docstring).
    """

    config_class = LLaDAConfig
    config: LLaDAConfig
    base_model_prefix = "model"
    _no_split_modules = ["LLaDADecoderLayer"]  # noqa: RUF012 - transformers reads and replaces it
    # Tied when config.tie_word_embeddings is set (False by default and in
    # every published checkpoint), as in transformers' causal language models.
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}  # noqa: RUF012 - transformers reads and replaces it
    supports_gradient_checkpointing = True

    # The initialisation of the published network's family, not
    # DiffusionNetwork's rule of the layers' reset_parameters.
    _init_weights = PreTrainedModel._init_weights

    reads_time = False
    # The time is not read, so a time per position is accepted (and ignored).
    # Structured masks and position ids are taken, though the published
    # network was not trained with them (the module docstring). The cache of
    # a clean prefix in every configuration: no option makes a position's
    # computation outside the attention depend on other positions or on the
    # call (the rotary frequencies depend on rope_theta alone).
    capabilities: tuple[str, ...] = (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
    )

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = LLaDABody(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # The rotary table, built on first use (not a buffer: it is computed
        # on the CPU, whatever device the model is built or loaded on).
        self._rotary: dict[Any, tuple[Tensor, Tensor]] = {}
        self.post_init()

    def _cpu_rotary(self, start: int, stop: int) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[1, 1, stop - start, head_dim]`` of the
        positions ``start .. stop - 1``, computed in float32 on the CPU."""
        dim = self.config.hidden_size // self.config.num_attention_heads
        with torch.autocast("cpu", enabled=False):
            exponents = torch.arange(0, dim, 2, dtype=torch.float) / dim
            inv_freq = 1.0 / (self.config.rope_theta**exponents)
            positions = torch.arange(start, stop, dtype=torch.float)
            angles = torch.outer(positions, inv_freq)
            angles = torch.cat((angles, angles), dim=-1)
            return angles.sin()[None, None], angles.cos()[None, None]

    def rotary_table(self, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[1, 1, length, head_dim]`` in float32,
        on ``device``, computed on the CPU for at least
        ``max_position_embeddings`` positions."""
        size = max(length, self.config.max_position_embeddings)
        table = self._rotary.get(("cpu", size))
        if table is None:
            table = self._cpu_rotary(0, size)
            self._rotary[("cpu", size)] = table
        key = (device, size)
        if key not in self._rotary:
            self._rotary[key] = (table[0].to(device), table[1].to(device))
        sin, cos = self._rotary[key]
        return sin[:, :, :length], cos[:, :, :length]

    def rotary_at(
        self, position_ids: Tensor, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[B, 1, L, head_dim]`` in float32, on
        ``device``, at the positions ``position_ids`` ``[B, L]``.

        Positions within ``0 .. max_position_embeddings - 1`` take the rows of
        the cached default table (:meth:`rotary_table`), so the positions
        ``0 .. L - 1`` give its values bit for bit. Otherwise a table is
        computed for this call only, and not kept: from position 0 up to the
        largest position (the table the default call of that length builds,
        row for row), or, with a negative position, from the lowest one.
        """
        index = position_ids.to(device=device, dtype=torch.long)
        low, high = int(index.min()), int(index.max()) + 1
        if low >= 0 and high <= self.config.max_position_embeddings:
            sin, cos = self.rotary_table(high, device)
        else:
            start = min(low, 0)
            sin, cos = self._cpu_rotary(start, high)
            sin, cos = sin.to(device), cos.to(device)
            index = index - start
        return sin[0, 0][index].unsqueeze(1), cos[0, 0][index].unsqueeze(1)

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
    ) -> NetworkOutput:
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``.

        Args:
            input_ids: The tokens.
            timestep: Not read (the network has no time input).
            attention_mask: Either a padding mask ``[B, L]``, true (or 1) at
                valid positions, whose padded keys are not attended to; or a
                structured mask ``[B, 1, L, L]``, true (or 1) where the query
                may attend to the key, applied as given. Every query must
                allow at least one key: the model's ``predict`` builds the
                mask from the state's structure and validity mask and adds
                each query's own key; in a direct call, the output of a row
                that allows none is unspecified (it is not refused). A
                ``[B, L]`` mask is converted to booleans without a check of
                its shape or values; a mask of another number of dimensions
                is checked as a structured one.
            latents: Not accepted (the network reads tokens).
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers; ``None`` is ``0 .. L - 1`` (also with padding;
                ``p .. p + L - 1`` after ``p`` cached positions).
                With a position beyond ``max_position_embeddings - 1`` or
                below 0, the call computes a rotary table spanning from the
                smaller of zero and the lowest position through the largest
                position, so its time and temporary memory grow with that
                span, not with the sequence length.
            cache: A transformers ``DynamicCache`` holding the keys and
                values of ``p`` earlier positions in every layer (one per
                layer when ``p > 0``; an empty one to start). Each layer
                appends those of the ``L`` positions given and attends to all
                ``p + L``; the mask is then ``[B, p + L]`` or ``[B, 1, L, p +
                L]``, checked. The cache keeps what was appended (the
                model's ``predict`` cuts it back).

        Raises:
            ValueError: If ``latents`` is given, ``input_ids`` is missing, or
                a mask that is not 2-dimensional is not ``[B, 1, L, L]`` or
                holds other values than 0 and 1, or the position ids have
                another shape or dtype; or, with a ``cache``, the mask is not
                ``[B, p + L]`` or ``[B, 1, L, p + L]``, or the cache holds
                positions in another number of layers than the network's, or
                in layers of different lengths.
            TypeError: If ``cache`` is not a ``DynamicCache``.
        """
        del timestep
        tokens = check_inputs(self, input_ids, latents)
        if cache is not None:
            return self._run_cached(tokens, attention_mask, position_ids, cache)
        mask = network_mask(attention_mask, tokens.shape)
        positions = checked_position_ids(position_ids, tokens.shape)
        hidden = self.model.embed_tokens(tokens)
        batch, length = tokens.shape
        if positions is None:
            sin, cos = self.rotary_table(length, hidden.device)
        else:
            sin, cos = self.rotary_at(positions, hidden.device)
        bias = None
        if mask is not None and (mask.dim() == 4 or not bool(mask.all())):
            # 0 where attention is allowed, float32's lowest value elsewhere:
            # the structure [B, 1, L, L], or a key bias [B, 1, 1, L] for
            # padding, broadcast over the queries.
            allowed = mask if mask.dim() == 4 else mask.view(batch, 1, 1, length)
            lowest = torch.finfo(torch.float32).min
            bias = torch.where(
                allowed,
                torch.zeros((), dtype=torch.float32, device=mask.device),
                torch.full((), lowest, dtype=torch.float32, device=mask.device),
            )
        for layer in self.model.layers:
            hidden = layer(hidden, sin, cos, bias)
        return NetworkOutput(logits=self.lm_head(self.model.norm(hidden)))

    def _run_cached(
        self,
        tokens: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor | None,
        cache: Cache,
    ) -> NetworkOutput:
        """The call after the positions ``cache`` holds (see ``forward``)."""
        past = network_prefix_length(
            cache, self.config.num_hidden_layers, type(self).__name__
        )
        batch, length = tokens.shape
        mask = network_mask(attention_mask, tokens.shape, past)
        positions = checked_position_ids(position_ids, tokens.shape)
        if positions is None:
            positions = torch.arange(past, past + length, device=tokens.device)
            positions = positions[None].expand(batch, length)
        hidden = self.model.embed_tokens(tokens)
        sin, cos = self.rotary_at(positions, hidden.device)
        bias = None
        if mask is not None and (mask.dim() == 4 or not bool(mask.all())):
            # As in the call without a cache: the rectangular structure
            # [B, 1, L, p + L], or a key bias [B, 1, 1, p + L] for padding.
            allowed = mask if mask.dim() == 4 else mask[:, None, None, :]
            lowest = torch.finfo(torch.float32).min
            bias = torch.where(
                allowed,
                torch.zeros((), dtype=torch.float32, device=mask.device),
                torch.full((), lowest, dtype=torch.float32, device=mask.device),
            )
        for index, layer in enumerate(self.model.layers):
            hidden = layer(hidden, sin, cos, bias, cache=cache, layer_index=index)
        return NetworkOutput(logits=self.lm_head(self.model.norm(hidden)))
