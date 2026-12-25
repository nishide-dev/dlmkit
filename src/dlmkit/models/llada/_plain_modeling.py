"""The LLaDA network under the publishers' parameter names (private).

The same computation as :class:`~dlmkit.models.LLaDAModel` (the module
docstring of ``dlmkit.models.llada.modeling_llada`` lists what it reproduces
of the published network), with the modules named as in the published
checkpoint, so that the checkpoint is read and written without a renaming:
``model.transformer.wte``, ``model.transformer.blocks.N.{attn_norm, q_proj,
k_proj, v_proj, attn_out, ff_norm, ff_proj, up_proj, ff_out}``,
``model.transformer.ln_f`` and ``model.transformer.ff_out``. Only the names
are the publishers'; the code is DLMKit's own.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Cache, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from dlmkit.models._layers import checked_position_ids, network_mask
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
)
from dlmkit.models._prefix_cache import (
    network_prefix_length,
    refuse_checkpointed_cache,
)
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._rotary import LLaDARotary
from dlmkit.models.llada.modeling_llada import _rotate_half


class LLaDABlock(GradientCheckpointingLayer):
    """A pre-norm block under the publishers' names: bidirectional attention
    with rotary embeddings and a SwiGLU feed-forward layer, each after an RMS
    normalisation and added to the residual stream; no biases."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        width = config.d_model
        self.num_heads = config.n_heads
        self.num_key_value_heads = config.n_kv_heads
        self.head_dim = width // config.n_heads
        self.full_precision = config.rope_full_precision
        self.attn_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.q_proj = nn.Linear(width, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            width, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            width, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.attn_out = nn.Linear(self.num_heads * self.head_dim, width, bias=False)
        self.ff_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.ff_proj = nn.Linear(width, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(width, config.intermediate_size, bias=False)
        self.ff_out = nn.Linear(config.intermediate_size, width, bias=False)
        self.act_fn = ACT2FN["silu"]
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

    def attention(
        self,
        hidden: Tensor,
        sin: Tensor,
        cos: Tensor,
        bias: Tensor | None,
        cache: Cache | None,
        layer_index: int,
    ) -> Tensor:
        """The attention of the normalised ``hidden``, projected out."""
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
        return self.attn_out(out)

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
        hidden = hidden + self.attention(
            self.attn_norm(hidden), sin, cos, bias, cache, layer_index
        )
        x = self.ff_norm(hidden)
        return hidden + self.ff_out(self.act_fn(self.ff_proj(x)) * self.up_proj(x))


class LLaDATransformer(nn.Module):
    """The embedding, the blocks, the final normalisation and the output
    layer (a container without a forward of its own)."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        vocab = config.network_vocab_size
        # Typed as a module: resizing the vocabulary may replace it.
        self.wte: nn.Module = nn.Embedding(vocab, config.d_model)
        self.blocks = nn.ModuleList(LLaDABlock(config) for _ in range(config.n_layers))
        self.ln_f = LlamaRMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ff_out: nn.Module = nn.Linear(config.d_model, vocab, bias=False)


class LLaDAContainer(nn.Module):
    """The ``model`` of :class:`LLaDAModelLM`, holding ``transformer``."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        self.transformer = LLaDATransformer(config)


def _attention_bias(mask: Tensor | None) -> Tensor | None:
    """The float32 attention bias of a checked mask: 0 where attention is
    allowed and float32's lowest value elsewhere, for a structure
    ``[B, 1, L, K]`` as given or a key mask ``[B, K]`` as ``[B, 1, 1, K]``;
    ``None`` without a mask or when every key is valid."""
    if mask is None or not (mask.dim() == 4 or not bool(mask.all())):
        return None
    allowed = mask if mask.dim() == 4 else mask[:, None, None, :]
    lowest = torch.finfo(torch.float32).min
    return torch.where(
        allowed,
        torch.zeros((), dtype=torch.float32, device=mask.device),
        torch.full((), lowest, dtype=torch.float32, device=mask.device),
    )


class LLaDAModelLM(SDPAAttention, LLaDARotary, DiffusionNetwork):
    """The LLaDA network with the publishers' parameter names and
    configuration (:class:`LLaDAConfig`, ``model_type`` ``"llada"``).

    The published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The call and its options are
    those of :class:`~dlmkit.models.LLaDAModel`: the network is not
    conditioned on time (``timestep`` is accepted and not read); it takes a
    structured attention mask, position ids and the cache of a clean prefix;
    attention is computed with ``scaled_dot_product_attention`` only.
    Gradient checkpointing is supported.

    With ``exact_attention_kernel`` (the default), each attention call
    excludes torch's memory-efficient backend, as the published network
    does: it sets torch's process-wide backend flags with
    ``torch.nn.attention.sdpa_kernel`` for the duration of the call and
    restores them afterwards. Other threads of the process see the
    restricted setting during the call, so with the option on the model must
    not run concurrently with other attention calls in the same process.

    The network refuses, when it is built, a configuration that
    :meth:`LLaDAConfig.check` refuses (one changed after it was built). The
    model does not generate (it has no ``generate``): sampling is a
    sampler's.
    """

    config_class = LLaDAConfig
    config: LLaDAConfig
    base_model_prefix = "model"
    _no_split_modules = ["LLaDABlock"]  # noqa: RUF012 - transformers reads and replaces it
    # Tied only with config.tie_word_embeddings, which the configuration
    # refuses (False in every published checkpoint).
    _tied_weights_keys = {  # noqa: RUF012 - transformers reads and replaces it
        "model.transformer.ff_out.weight": "model.transformer.wte.weight"
    }
    supports_gradient_checkpointing = True

    # The initialisation of transformers' models, not DiffusionNetwork's rule
    # of the layers' reset_parameters (as LLaDAModel).
    _init_weights = PreTrainedModel._init_weights

    reads_time = False
    # As LLaDAModel: the time is not read, so a time per position is accepted
    # (and ignored); structured masks, position ids and the cache of a clean
    # prefix are taken.
    capabilities: tuple[str, ...] = (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
    )

    def __init__(self, config: LLaDAConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        super().__init__(config)
        self.vocab_size = config.network_vocab_size
        self.model = LLaDAContainer(config)
        # The rotary table, built on first use (LLaDARotary).
        self._rotary: dict[Any, tuple[Tensor, Tensor]] = {}
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.transformer.wte

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.transformer.wte = value

    def get_output_embeddings(self) -> nn.Module:
        return self.model.transformer.ff_out

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.model.transformer.ff_out = new_embeddings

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
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``; the
        arguments, checks and errors are those of
        :meth:`dlmkit.models.LLaDAModel.forward`."""
        del timestep
        tokens = check_inputs(self, input_ids, latents)
        transformer = self.model.transformer
        batch, length = tokens.shape
        if cache is None:
            mask = network_mask(attention_mask, tokens.shape)
            positions = checked_position_ids(position_ids, tokens.shape)
            hidden = transformer.wte(tokens)
            if positions is None:
                sin, cos = self.rotary_table(length, hidden.device)
            else:
                sin, cos = self.rotary_at(positions, hidden.device)
            bias = _attention_bias(mask)
            for block in transformer.blocks:
                hidden = block(hidden, sin, cos, bias)
            return NetworkOutput(logits=transformer.ff_out(transformer.ln_f(hidden)))
        past = network_prefix_length(cache, self.config.n_layers, type(self).__name__)
        refuse_checkpointed_cache(self)
        mask = network_mask(attention_mask, tokens.shape, past)
        positions = checked_position_ids(position_ids, tokens.shape)
        if positions is None:
            positions = torch.arange(past, past + length, device=tokens.device)
            positions = positions[None].expand(batch, length)
        hidden = transformer.wte(tokens)
        sin, cos = self.rotary_at(positions, hidden.device)
        bias = _attention_bias(mask)
        for index, block in enumerate(transformer.blocks):
            hidden = block(hidden, sin, cos, bias, cache=cache, layer_index=index)
        return NetworkOutput(logits=transformer.ff_out(transformer.ln_f(hidden)))
