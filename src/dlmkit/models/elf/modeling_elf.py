"""The network and the representation of ELF (Embedded Language Flows; Hu et
al., 2026).

The network was written from the description in the paper and the parameter
names, shapes and counts of the published PyTorch weights; its conventions
were then confirmed by reading the publishers' PyTorch model code as text (no
code was copied or run). It follows the published network.

Specification of the backbone (H = hidden size, d = H / heads):

- Conditioning is in context: twelve prefix positions come before the text.
  Four time tokens and four guidance tokens are each four learned vectors
  plus an embedding of the value (sinusoidal features, 256 wide, through
  ``Linear(256, H)``, SiLU and ``Linear(H, H)``). Four mode tokens are
  learned vectors multiplied by 1 in a decoding row and by 0 in a denoising
  row. The prefix is computed in float32 with autocast off, and its outputs
  are dropped after the last block.
- Positions: rotary position embedding on q and k (after their norms) of the
  text positions only, the text at positions ``0, ..., L - 1``. Adjacent
  coordinates ``(2i, 2i + 1)`` form a pair, rotated by
  ``position * 10000^(-2i / d)``, in the dtype of q and k. The text is at most
  ``max_position_embeddings`` positions long.
- Blocks (pre-norm): ``h + attn(norm1(h))`` then ``h + mlp(norm2(h))``, RMSNorm
  with a learned weight and epsilon 1e-6 (the inverse RMS in float32, rounded
  to the input dtype), a fused ``qkv`` projection with a bias, RMSNorm on each
  head of q and k, an output projection with a bias, and a SwiGLU MLP of inner
  width ``int(4 * H * 2 / 3)``. No dropout.
- Initialisation: linear weights Xavier uniform, biases zero; the
  value-embedding MLPs and the prefix tokens ``N(0, 0.02^2)``; norm weights
  one.

Around the backbone (the network): ``[x, self_condition]`` through
``self_cond_proj`` (``2D -> D``) and the bottleneck ``text_proj``; the backbone
gets the network's time ``1 - t`` (it runs from noise to data); the denoising
head (``final_layer``: RMSNorm and a zero-initialised ``H -> D``) gives the
clean state and the decoding head (``GELU_tanh(decode_proj(h))``) the input of
the representation's unembedding. The input projections, the prefix and the
heads compute in float32 whatever the dtype of the parameters; the blocks
compute in the dtype of their parameters.

Known differences from the publishers' code: the text may be shorter than the
rotation table, and the float32 regions turn autocast off on the device of
the input, not only on CUDA.
"""

import math
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple, Protocol, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init
from transformers.models.t5.modeling_t5 import T5EncoderModel

from dlmkit.models._layers import (
    INIT_STD,
    NormalLinear,
    XavierLinear,
    ZeroLinear,
    bool_mask,
    linear_float32,
    reset_module,
)
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
    refuse_resizing,
)
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.elf._frozen_encoder import FrozenEncoderModel
from dlmkit.models.elf.configuration_elf import ELFConfig, ELFRepresentationConfig
from dlmkit.objectives.elf import ELFState

PREFIX_TOKENS = 4
EMBEDDING_FEATURES = 256
MAX_PERIOD = 10_000.0
ROPE_BASE = 10_000.0
NORM_EPS = 1e-6


def _features(value: Tensor) -> Tensor:
    """Sinusoidal features of a value, ``[B]`` -> ``[B, 256]`` float32."""
    half = EMBEDDING_FEATURES // 2
    exponents = torch.arange(half, device=value.device, dtype=torch.float32) / half
    freqs = torch.exp(-math.log(MAX_PERIOD) * exponents)
    angles = value.float()[:, None] * freqs[None, :]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each adjacent pair ``(x[..., 2i], x[..., 2i + 1])`` by the angles
    whose cosines and sines are ``[L, d]`` (each angle twice), in the dtype of
    ``x``."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    pairs = x.unflatten(-1, (-1, 2))
    swapped = torch.stack([-pairs[..., 1], pairs[..., 0]], dim=-1).flatten(-2)
    return x * cos + swapped * sin


class RMSNorm(nn.Module):
    """RMSNorm with a learned weight; the inverse RMS in float32, rounded to the
    input dtype, as is the weight, before the products in that dtype."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def reset_parameters(self) -> None:
        init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + NORM_EPS).to(x.dtype)
        return self.weight.to(x.dtype) * (x * inv_rms)


def embed_value(first: nn.Linear, second: nn.Linear, value: Tensor) -> Tensor:
    """The sinusoidal features of ``value`` ``[B]`` through ``first``, SiLU and
    ``second``, in float32."""
    return linear_float32(second, F.silu(linear_float32(first, _features(value))))


class _ValueEmbedding(nn.Module):
    """Sinusoidal features of a scalar per row through a two-layer MLP, in
    float32."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            NormalLinear(EMBEDDING_FEATURES, hidden_size),
            nn.SiLU(),
            NormalLinear(hidden_size, hidden_size),
        )

    def forward(self, value: Tensor) -> Tensor:
        first, second = self.mlp[0], self.mlp[2]
        assert isinstance(first, nn.Linear) and isinstance(second, nn.Linear)
        return embed_value(first, second, value)


class _Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.qkv = XavierLinear(hidden_size, 3 * hidden_size)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.proj = XavierLinear(hidden_size, hidden_size)

    def forward(
        self,
        x: Tensor,
        rotary: tuple[Tensor, Tensor],
        prefix: int,
        key_mask: Tensor | None,
    ) -> Tensor:
        batch, length, hidden = x.shape
        head_dim = hidden // self.num_heads
        # Rows of the fused projection: [3 (q, k, v), heads, head_dim].
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [B, heads, L, d]
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = rotary
        # Only the text positions, after the prefix, are rotated.
        q = torch.cat([q[:, :, :prefix], _rotate(q[:, :, prefix:], cos, sin)], dim=2)
        k = torch.cat([k[:, :, :prefix], _rotate(k[:, :, prefix:], cos, sin)], dim=2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        return self.proj(out.transpose(1, 2).reshape(batch, length, hidden))


class _SwiGLU(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        inner = int(4 * hidden_size * 2 / 3)
        self.w12 = XavierLinear(hidden_size, 2 * inner)
        self.w3 = XavierLinear(inner, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * value)


class ELFBlock(nn.Module):
    """One pre-norm block of the ELF backbone."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = _Attention(hidden_size, num_heads)
        self.norm2 = RMSNorm(hidden_size)
        self.mlp = _SwiGLU(hidden_size)

    def forward(
        self,
        h: Tensor,
        rotary: tuple[Tensor, Tensor],
        prefix: int,
        key_mask: Tensor | None,
    ) -> Tensor:
        h = h + self.attn(self.norm1(h), rotary, prefix, key_mask)
        return h + self.mlp(self.norm2(h))


class BackboneLayers(NamedTuple):
    """The tensors and layers :func:`run_backbone` computes with, whatever
    their names in the model that holds them."""

    time_tokens: Tensor
    guidance_tokens: Tensor
    mode_tokens: Tensor
    time_embedder: nn.Module
    guidance_embedder: nn.Module
    blocks: Iterable[nn.Module]


def run_backbone(
    layers: BackboneLayers,
    h: Tensor,
    t: Tensor,
    guidance_scale: Tensor,
    decode: Tensor,
    attention_mask: Tensor | None,
    *,
    head_dim: int,
    max_length: int,
) -> Tensor:
    """The computation of :class:`ELFBackbone` with ``layers``.

    Raises:
        ValueError: If ``attention_mask`` is not ``[B, L]`` or the text is
            longer than ``max_length``.
    """
    batch, length, _ = h.shape
    if attention_mask is not None and tuple(attention_mask.shape) != (batch, length):
        raise ValueError(
            f"attention_mask must have shape [{batch}, {length}], got "
            f"{list(attention_mask.shape)}"
        )
    if length > max_length:
        raise ValueError(
            f"the text has {length} positions, more than "
            f"max_position_embeddings ({max_length})"
        )
    prefix = _prefix(layers, t, guidance_scale, decode)
    num_prefix = prefix.shape[1]
    blocks = list(layers.blocks)
    first = blocks[0]
    assert isinstance(first, ELFBlock)
    x = torch.cat([prefix, h.float()], dim=1).to(first.norm1.weight.dtype)
    key_mask = None
    if attention_mask is not None:
        prefix_mask = attention_mask.new_ones(batch, num_prefix)
        key_mask = torch.cat([prefix_mask, attention_mask], dim=1)[:, None, None, :]
    rotary = _rotary(head_dim, length, h.device)
    for block in blocks:
        x = block(x, rotary, num_prefix, key_mask)
    return x[:, num_prefix:]


def _prefix(
    layers: BackboneLayers, t: Tensor, guidance_scale: Tensor, decode: Tensor
) -> Tensor:
    """The twelve prefix tokens, ``[B, 12, H]`` float32, autocast off."""
    with torch.autocast(t.device.type, enabled=False):
        time = layers.time_tokens.float() + layers.time_embedder(t)[:, None, :]
        guidance = (
            layers.guidance_tokens.float()
            + layers.guidance_embedder(guidance_scale)[:, None, :]
        )
        on = decode.to(torch.float32)[:, None, None]
        mode = layers.mode_tokens.float() * on
        return torch.cat([time, guidance, mode], dim=1)


def _rotary(head_dim: int, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Cosines and sines of ``position * ROPE_BASE^(-2i / d)``, float32
    ``[L, d]``: the angle of pair ``i`` at columns ``2i`` and ``2i + 1``."""
    half = head_dim // 2
    exponents = torch.arange(half, device=device, dtype=torch.float32) / half
    inv_freq = ROPE_BASE ** (-exponents)
    positions = torch.arange(length, device=device, dtype=torch.float32)
    angles = (positions[:, None] * inv_freq[None, :]).repeat_interleave(2, dim=-1)
    return torch.cos(angles), torch.sin(angles)


class ELFBackbone(nn.Module):
    """The ELF transformer, conditioned in context: the projected text ``h``
    ``[B, L, H]``, the network's time ``[B]`` (0 noise, 1 data), the guidance
    scale ``[B]``, the mode ``decode`` ``[B]`` and a bool validity mask to
    hidden states at the text positions ``[B, L, H]``, in the dtype of the
    blocks."""

    def __init__(
        self, hidden_size: int, num_layers: int, num_heads: int, max_length: int
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.max_length = max_length
        self.time_tokens = nn.Parameter(torch.empty(1, PREFIX_TOKENS, hidden_size))
        self.guidance_tokens = nn.Parameter(torch.empty(1, PREFIX_TOKENS, hidden_size))
        self.mode_tokens = nn.Parameter(torch.empty(1, PREFIX_TOKENS, hidden_size))
        self.reset_parameters()
        self.time_embedder = _ValueEmbedding(hidden_size)
        self.guidance_embedder = _ValueEmbedding(hidden_size)
        self.blocks = nn.ModuleList(
            ELFBlock(hidden_size, num_heads) for _ in range(num_layers)
        )

    def reset_parameters(self) -> None:
        for tokens in (self.time_tokens, self.guidance_tokens, self.mode_tokens):
            init.normal_(tokens, std=INIT_STD)

    def forward(
        self,
        h: Tensor,
        t: Tensor,
        guidance_scale: Tensor,
        decode: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        return run_backbone(
            BackboneLayers(
                self.time_tokens,
                self.guidance_tokens,
                self.mode_tokens,
                self.time_embedder,
                self.guidance_embedder,
                self.blocks,
            ),
            h,
            t,
            guidance_scale,
            decode,
            attention_mask,
            head_dim=self.head_dim,
            max_length=self.max_length,
        )


class TextProjection(nn.Module):
    """The bottleneck from the state width to the backbone width."""

    def __init__(
        self, embedding_dim: int, bottleneck_dim: int, hidden_size: int
    ) -> None:
        super().__init__()
        self.proj1 = XavierLinear(embedding_dim, bottleneck_dim, bias=False)
        self.proj2 = XavierLinear(bottleneck_dim, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        return linear_float32(self.proj2, linear_float32(self.proj1, x))


class _FinalLayer(nn.Module):
    """RMSNorm and a linear map that starts at zero: the denoising head."""

    def __init__(self, hidden_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size)
        self.linear = ZeroLinear(hidden_size, embedding_dim)

    def forward(self, h: Tensor) -> Tensor:
        return linear_float32(self.linear, self.norm(h))


class _NetworkEnds(Protocol):
    """What :func:`run_network` reads of the network around the backbone."""

    @property
    def embedding_dim(self) -> int: ...
    @property
    def self_cond_proj(self) -> nn.Linear: ...
    @property
    def text_proj(self) -> nn.Module: ...
    @property
    def final_layer(self) -> nn.Module: ...


def run_network(
    network: _NetworkEnds,
    backbone: Callable[..., Tensor],
    decode_proj: Callable[[Tensor], Tensor],
    input_ids: Tensor | None,
    timestep: Tensor | None,
    attention_mask: Tensor | None,
    *,
    latents: Tensor | None,
    self_condition: Tensor | None,
    guidance_scale: Tensor | None,
    decode: Tensor | None,
    name: str = "ELFModel",
) -> NetworkOutput:
    """The checks and the computation of :meth:`ELFModel.forward` for
    ``network``, ``name`` in the messages. ``backbone(h, t, guidance_scale,
    decode, mask)`` runs the transformer; ``decode_proj(h)`` is the float32
    projection of the decoding head, before its GELU."""
    x = check_inputs(cast(nn.Module, network), input_ids, latents)
    if x.ndim != 3 or x.shape[-1] != network.embedding_dim:
        raise ValueError(
            f"latents must be [B, L, {network.embedding_dim}], got {list(x.shape)}"
        )
    if self_condition is None:
        self_condition = torch.zeros_like(x)
    batch = x.shape[0]
    given = {
        "timestep": (timestep, (batch,)),
        "self_condition": (self_condition, tuple(x.shape)),
        "guidance_scale": (guidance_scale, (batch,)),
        "decode": (decode, (batch,)),
    }
    for argument, (value, shape) in given.items():
        if value is None:
            raise ValueError(f"{name} needs {argument}")
        if tuple(value.shape) != shape:
            raise ValueError(
                f"{argument} must have shape {list(shape)}, got {list(value.shape)}"
            )
    assert timestep is not None and guidance_scale is not None
    assert decode is not None
    if decode.dtype != torch.bool:
        raise TypeError(f"decode must be torch.bool, got {decode.dtype}")
    device = x.device.type
    with torch.autocast(device, enabled=False):
        joined = torch.cat([x.float(), self_condition.float()], dim=-1)
        h = network.text_proj(linear_float32(network.self_cond_proj, joined))
    h = backbone(h, 1.0 - timestep, guidance_scale, decode, bool_mask(attention_mask))
    with torch.autocast(device, enabled=False):
        h = h.float()
        denoised = network.final_layer(h)
        decoded = F.gelu(decode_proj(h), approximate="tanh")
        output = torch.where(decode[:, None, None], decoded, denoised)
    return NetworkOutput(logits=output)


class ELFModel(SDPAAttention, DiffusionNetwork):
    """The ELF network as a standalone ``PreTrainedModel``: one backbone with a
    denoising and a decoding head.

    It reads continuous states (``latents``, ``[B, L, D]``) and, besides the
    networks' common inputs, ``self_condition`` (the previous prediction of
    the clean state, the shape of ``latents``; zeros when omitted),
    ``guidance_scale`` (``[B]``) and ``decode`` (``[B]`` bool, the mode of each
    row). Its ``state_type`` is ``ELFState``: the composed model fills these
    inputs from the fields of that state, ``self_condition`` through the
    capability of that name and the other two through ``state_inputs``. The
    output is ``[B, L, D]`` float32: the clean state in a denoising row, the
    input of the unembedding in a decoding row.
    """

    config_class = ELFConfig
    config: ELFConfig
    backbone: ELFBackbone
    _no_split_modules = ["ELFBlock"]  # noqa: RUF012 - transformers reads and replaces it
    reads_tokens = False
    state_type = ELFState
    # Declared on the class that defines forward, as capabilities are read.
    capabilities: tuple[str, ...] = ("self_condition",)
    state_inputs = {  # noqa: RUF012 - a class constant, never mutated
        "guidance_scale": "guidance_scale",
        "decode": "decode",
    }

    def __init__(self, config: ELFConfig) -> None:
        super().__init__(config)
        self.embedding_dim = config.embedding_dim
        self.backbone = ELFBackbone(
            config.hidden_size,
            config.num_layers,
            config.num_heads,
            config.max_position_embeddings,
        )
        dim = config.embedding_dim
        self.self_cond_proj = XavierLinear(2 * dim, dim)
        self.text_proj = TextProjection(dim, config.bottleneck_dim, config.hidden_size)
        self.final_layer = _FinalLayer(config.hidden_size, dim)
        self.decode_proj = XavierLinear(config.hidden_size, dim)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        """The first layer the state goes through (``self_cond_proj``)."""
        return self.self_cond_proj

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
        self_condition: Tensor | None = None,
        guidance_scale: Tensor | None = None,
        decode: Tensor | None = None,
    ) -> NetworkOutput:
        """Run the network.

        Args:
            input_ids: Not read (the network reads continuous states); must be
                ``None``.
            timestep: The time ``t`` ``[B]`` (``t = 0`` data).
            attention_mask: ``[B, L]``, true or 1 at valid positions.
            latents: The state ``[B, L, D]``.
            self_condition: The previous prediction of the clean state, the
                shape of ``latents``; zeros when ``None``.
            guidance_scale: ``[B]``.
            decode: ``[B]`` bool, True for a row in the decoding mode.

        Raises:
            ValueError: If an input is missing or of the wrong shape, or
                ``input_ids`` is given.
            TypeError: If ``decode`` is not ``torch.bool``.
        """
        return run_network(
            self,
            self.backbone,
            lambda h: linear_float32(self.decode_proj, h),
            input_ids,
            timestep,
            attention_mask,
            latents=latents,
            self_condition=self_condition,
            guidance_scale=guidance_scale,
            decode=decode,
        )


class ELFRepresentation(FrozenEncoderModel, OwnNamesOnSave):
    """The representation of ELF: a frozen T5 encoder with a scalar
    normalisation, and a learned unembedding.

    ``encode(input_ids, attention_mask)`` maps tokens to ``(h - latent_mean) /
    latent_std``, ``h`` the last hidden state of the encoder, ``[B, L, D]``.
    The encoder is frozen: its parameters do not require gradients, ``encode``
    runs without gradients, and ``train()`` leaves the encoder in evaluation
    mode. ``unembed_logits(y)`` maps the output of the network's decoding head
    to logits ``y U^T + c`` over ``vocab_size`` tokens, in float32;
    ``unembed`` takes their argmax. ``y`` need not lie in the encoder's space,
    so the representation satisfies ``HasUnembedding`` and
    ``HasEncodingWithMask``, and neither ``HasTokenEncoding`` nor
    ``HasTokenDecoding``.

    With ``config.encoder_source`` set, the encoder is referenced: its
    weights are not saved with the model, and :meth:`load_encoder` (called by
    ``from_pretrained`` of this class and of the composed model) reads them
    from the source at ``config.encoder_revision``. Building the model from
    its configuration alone never downloads: the encoder then has random
    weights until :meth:`load_encoder` is called.
    """

    config_class = ELFRepresentationConfig
    config: ELFRepresentationConfig
    _config_name = "ELFRepresentationConfig"
    _no_split_modules = ["T5Block"]  # noqa: RUF012 - transformers reads and replaces it

    def __init__(self, config: ELFRepresentationConfig) -> None:
        super().__init__(config)
        self.encoder = T5EncoderModel(config.encoder)
        self.embedding_dim = int(config.encoder.d_model)
        self.vocab_size = config.vocab_size
        self.latent_mean = config.latent_mean
        self.latent_std = config.latent_std
        self.unembedding = nn.Linear(self.embedding_dim, config.vocab_size)
        self.finish_init()

    def _init_weights(self, module: nn.Module) -> None:
        reset_module(module)

    def get_input_embeddings(self) -> nn.Module:
        return self.encoder.get_input_embeddings()

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def _unembedded(self, y: Tensor) -> Tensor:
        return linear_float32(self.unembedding, y)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None
    ) -> NetworkOutput:
        """``encode`` as a model call: the normalised states as ``logits``."""
        return NetworkOutput(logits=self.encode(input_ids, attention_mask))
