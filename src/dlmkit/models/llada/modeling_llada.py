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
"""

from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

from dlmkit.models._layers import bool_mask
from dlmkit.models._network import NetworkOutput, check_inputs
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.types import DiffusionState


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
        self, hidden: Tensor, sin: Tensor, cos: Tensor, bias: Tensor | None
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
        self, hidden: Tensor, sin: Tensor, cos: Tensor, bias: Tensor | None
    ) -> Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), sin, cos, bias)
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


class LLaDAModel(OwnNamesOnSave):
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
    (``gradient_checkpointing_enable``); there is no key/value cache.
    """

    config_class = LLaDAConfig
    config: LLaDAConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"
    _no_split_modules = ["LLaDADecoderLayer"]  # noqa: RUF012 - transformers reads and replaces it
    supports_gradient_checkpointing = True
    _supports_sdpa = True

    reads_tokens = True
    reads_time = False
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[dict[str, str]] = {}
    # The time is not read, so a time per position is accepted (and ignored).
    # No structured mask or external position ids: LLaDA was not trained with
    # them, and objectives or samplers that need them are refused when the
    # model is assembled.
    capabilities: tuple[str, ...] = ("positionwise_time",)

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = LLaDABody(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # The rotary table, built on first use (not a buffer: it is computed
        # on the CPU, whatever device the model is built or loaded on).
        self._rotary: dict[Any, tuple[Tensor, Tensor]] = {}
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def rotary_table(self, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[1, 1, length, head_dim]`` in float32,
        on ``device``, computed on the CPU for at least
        ``max_position_embeddings`` positions."""
        size = max(length, self.config.max_position_embeddings)
        table = self._rotary.get(("cpu", size))
        if table is None:
            dim = self.config.hidden_size // self.config.num_attention_heads
            with torch.autocast("cpu", enabled=False):
                exponents = torch.arange(0, dim, 2, dtype=torch.float) / dim
                inv_freq = 1.0 / (self.config.rope_theta**exponents)
                positions = torch.arange(size, dtype=torch.float)
                angles = torch.outer(positions, inv_freq)
                angles = torch.cat((angles, angles), dim=-1)
                table = (angles.sin()[None, None], angles.cos()[None, None])
            self._rotary[("cpu", size)] = table
        key = (device, size)
        if key not in self._rotary:
            self._rotary[key] = (table[0].to(device), table[1].to(device))
        sin, cos = self._rotary[key]
        return sin[:, :, :length], cos[:, :, :length]

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
    ) -> NetworkOutput:
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``.

        Args:
            input_ids: The tokens.
            timestep: Not read (the network has no time input).
            attention_mask: ``[B, L]``, true (or 1) at valid positions; padded
                keys are not attended to.
            latents: Not accepted (the network reads tokens).

        Raises:
            ValueError: If ``latents`` is given or ``input_ids`` is missing.
        """
        del timestep
        tokens = check_inputs(self, input_ids, latents)
        hidden = self.model.embed_tokens(tokens)
        batch, length = tokens.shape
        sin, cos = self.rotary_table(length, hidden.device)
        valid = bool_mask(attention_mask)
        bias = None
        if valid is not None and not bool(valid.all()):
            # A key bias [B, 1, 1, L], broadcast over the queries: 0 for a
            # valid key, float32's lowest value for a padded one.
            lowest = torch.finfo(torch.float32).min
            bias = torch.where(
                valid.view(batch, 1, 1, length),
                torch.zeros((), dtype=torch.float32, device=valid.device),
                torch.full((), lowest, dtype=torch.float32, device=valid.device),
            )
        for layer in self.model.layers:
            hidden = layer(hidden, sin, cos, bias)
        return NetworkOutput(logits=self.lm_head(self.model.norm(hidden)))
