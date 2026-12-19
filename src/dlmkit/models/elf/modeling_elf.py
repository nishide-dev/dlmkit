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
import re
from collections.abc import Collection
from typing import Any, Self, cast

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
from dlmkit.models._loading import hub_options, load_with_info
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
    no_vocabulary_message,
)
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.elf.configuration_elf import ELFConfig, ELFRepresentationConfig
from dlmkit.objectives.elf import ELFState

PREFIX_TOKENS = 4
EMBEDDING_FEATURES = 256
MAX_PERIOD = 10_000.0
ROPE_BASE = 10_000.0
NORM_EPS = 1e-6

_ENCODER_KEY = re.compile(r"(^|\.)encoder\.")
"""A key of the representation's encoder, with or without a prefix."""


def _mark_encoder_loaded(module: "ELFRepresentation", incompatible: Any) -> None:
    """After ``load_state_dict``: the encoder holds loaded weights when none of
    its keys was missing."""
    if not any(_ENCODER_KEY.search(key) for key in incompatible.missing_keys):
        module.encoder_loaded = True


# Positions per chunk of ``ELFRepresentation.unembed``: one chunk's float32
# logits over ELF-B's 32,100 tokens take about 1.05 GB.
_UNEMBED_CHUNK = 8192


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


class _RMSNorm(nn.Module):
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
        return linear_float32(second, F.silu(linear_float32(first, _features(value))))


class _Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.qkv = XavierLinear(hidden_size, 3 * hidden_size)
        self.q_norm = _RMSNorm(head_dim)
        self.k_norm = _RMSNorm(head_dim)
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
        self.norm1 = _RMSNorm(hidden_size)
        self.attn = _Attention(hidden_size, num_heads)
        self.norm2 = _RMSNorm(hidden_size)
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
        batch, length, _ = h.shape
        if attention_mask is not None and tuple(attention_mask.shape) != (
            batch,
            length,
        ):
            raise ValueError(
                f"attention_mask must have shape [{batch}, {length}], got "
                f"{list(attention_mask.shape)}"
            )
        if length > self.max_length:
            raise ValueError(
                f"the text has {length} positions, more than "
                f"max_position_embeddings ({self.max_length})"
            )
        prefix = self._prefix(t, guidance_scale, decode)
        num_prefix = prefix.shape[1]
        first = self.blocks[0]
        assert isinstance(first, ELFBlock)
        x = torch.cat([prefix, h.float()], dim=1).to(first.norm1.weight.dtype)
        key_mask = None
        if attention_mask is not None:
            prefix_mask = attention_mask.new_ones(batch, num_prefix)
            key_mask = torch.cat([prefix_mask, attention_mask], dim=1)[:, None, None, :]
        rotary = self._rotary(length, h.device)
        for block in self.blocks:
            x = block(x, rotary, num_prefix, key_mask)
        return x[:, num_prefix:]

    def _prefix(self, t: Tensor, guidance_scale: Tensor, decode: Tensor) -> Tensor:
        """The twelve prefix tokens, ``[B, 12, H]`` float32, autocast off."""
        with torch.autocast(t.device.type, enabled=False):
            time = self.time_tokens.float() + self.time_embedder(t)[:, None, :]
            guidance = (
                self.guidance_tokens.float()
                + self.guidance_embedder(guidance_scale)[:, None, :]
            )
            on = decode.to(torch.float32)[:, None, None]
            mode = self.mode_tokens.float() * on
            return torch.cat([time, guidance, mode], dim=1)

    def _rotary(self, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """Cosines and sines of ``position * ROPE_BASE^(-2i / d)``, float32
        ``[L, d]``: the angle of pair ``i`` at columns ``2i`` and ``2i + 1``."""
        half = self.head_dim // 2
        exponents = torch.arange(half, device=device, dtype=torch.float32) / half
        inv_freq = ROPE_BASE ** (-exponents)
        positions = torch.arange(length, device=device, dtype=torch.float32)
        angles = (positions[:, None] * inv_freq[None, :]).repeat_interleave(2, dim=-1)
        return torch.cos(angles), torch.sin(angles)


class _TextProjection(nn.Module):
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
        self.norm = _RMSNorm(hidden_size)
        self.linear = ZeroLinear(hidden_size, embedding_dim)

    def forward(self, h: Tensor) -> Tensor:
        return linear_float32(self.linear, self.norm(h))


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
        self.text_proj = _TextProjection(dim, config.bottleneck_dim, config.hidden_size)
        self.final_layer = _FinalLayer(config.hidden_size, dim)
        self.decode_proj = XavierLinear(config.hidden_size, dim)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        """The first layer the state goes through (``self_cond_proj``)."""
        return self.self_cond_proj

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused: the network reads and returns continuous states.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(no_vocabulary_message(self))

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
        x = check_inputs(self, input_ids, latents)
        if x.ndim != 3 or x.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"latents must be [B, L, {self.embedding_dim}], got {list(x.shape)}"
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
        for name, (value, shape) in given.items():
            if value is None:
                raise ValueError(f"ELFModel needs {name}")
            if tuple(value.shape) != shape:
                raise ValueError(
                    f"{name} must have shape {list(shape)}, got {list(value.shape)}"
                )
        assert timestep is not None and guidance_scale is not None
        assert decode is not None
        if decode.dtype != torch.bool:
            raise TypeError(f"decode must be torch.bool, got {decode.dtype}")
        device = x.device.type
        with torch.autocast(device, enabled=False):
            joined = torch.cat([x.float(), self_condition.float()], dim=-1)
            h = self.text_proj(linear_float32(self.self_cond_proj, joined))
        h = self.backbone(
            h, 1.0 - timestep, guidance_scale, decode, bool_mask(attention_mask)
        )
        with torch.autocast(device, enabled=False):
            h = h.float()
            denoised = self.final_layer(h)
            decoded = F.gelu(linear_float32(self.decode_proj, h), approximate="tanh")
            output = torch.where(decode[:, None, None], decoded, denoised)
        return NetworkOutput(logits=output)


class ELFRepresentation(OwnNamesOnSave):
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
    _no_split_modules = ["T5Block"]  # noqa: RUF012 - transformers reads and replaces it

    def __init__(self, config: ELFRepresentationConfig) -> None:
        super().__init__(config)
        self.encoder = T5EncoderModel(config.encoder)
        self.embedding_dim = int(config.encoder.d_model)
        self.vocab_size = config.vocab_size
        self.latent_mean = config.latent_mean
        self.latent_std = config.latent_std
        self.unembedding = nn.Linear(self.embedding_dim, config.vocab_size)
        if config.encoder_source is not None:
            # Matched exactly by save_pretrained, and by regex on loading.
            self._keys_to_ignore_on_save = [
                f"encoder.{name}" for name in self.encoder.state_dict()
            ]
            self._keys_to_ignore_on_load_missing = [r"(^|\.)encoder\."]
        self.post_init()
        # Whether the encoder holds pretrained weights (read from the
        # reference, a checkpoint or a state dict); encode refuses random ones.
        self.encoder_loaded = False
        self.register_load_state_dict_post_hook(_mark_encoder_loaded)
        if config.encoder_source is not None:
            # The referenced encoder is not in a checkpoint of this model, so
            # transformers would report its tied embedding as corrupted on
            # loading; load_encoder ties it again before reading the weights.
            self.all_tied_weights_keys = {}
        self.freeze_encoder()

    def _init_weights(self, module: nn.Module) -> None:
        reset_module(module)

    def freeze_encoder(self) -> None:
        """Make the encoder frozen: no gradients and evaluation mode.

        Loading resets ``requires_grad`` of every parameter, so the composed
        model's ``from_pretrained`` calls this again after loading.
        """
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def load_encoder(
        self, source: str | None = None, revision: str | None = None, **kwargs: Any
    ) -> None:
        """Read the encoder's weights from a pretrained T5.

        Args:
            source: A Hub repository or a local directory; by default
                ``config.encoder_source``. Passing one does not change the
                configuration (a local copy of the configured source, for
                instance).
            revision: The revision to read; by default
                ``config.encoder_revision`` (when ``source`` is not given).
            **kwargs: Passed to ``T5EncoderModel.from_pretrained`` (``token``,
                ``local_files_only``, ...).

        Raises:
            OSError: If the source cannot be read.
            ValueError: If the source lacks some of the encoder's weights.
            ValueError: If neither ``source`` nor ``config.encoder_source`` is
                given.
        """
        if source is None:
            revision = self.config.encoder_revision if revision is None else revision
        where = self.config.encoder_source if source is None else source
        if where is None:
            raise ValueError("no encoder source: give one or set encoder_source")
        if revision is not None:
            kwargs["revision"] = revision
        try:
            result = T5EncoderModel.from_pretrained(
                where, output_loading_info=True, **kwargs
            )
        except OSError as error:
            raise OSError(
                f"cannot read the frozen T5 encoder of {type(self).__name__} from "
                f"{where!r} (revision {revision or 'default'}): {error}"
            ) from error
        # With output_loading_info, transformers returns (model, info).
        loaded, info = cast(tuple[T5EncoderModel, dict[str, Any]], result)
        missing = sorted(info["missing_keys"])
        if missing:
            raise ValueError(
                f"the T5 encoder at {where!r} (revision {revision or 'default'}) "
                f"lacks the weights {missing}; it would be partly random"
            )
        self.encoder.tie_weights()
        state = loaded.state_dict()
        target = self.encoder.state_dict()
        with torch.no_grad():
            for name, tensor in target.items():
                tensor.copy_(state[name])
        self.encoder_loaded = True
        self.freeze_encoder()

    def load_referenced_weights(
        self, missing_keys: Collection[str] | None = None, **kwargs: Any
    ) -> None:
        """Read the referenced encoder (when ``config.encoder_source`` is set)
        and freeze the encoder again.

        Called after loading by ``from_pretrained`` of this class and of the
        composed model, with the keys the checkpoint lacked (relative to this
        model): an encoder that is part of the weights counts as loaded when
        none of its keys was missing. Call it without ``missing_keys`` after
        building the model from a configuration that references an encoder.

        Args:
            missing_keys: The keys of this model that a checkpoint just loaded
                lacked, or ``None`` when no checkpoint was loaded.
            **kwargs: Passed to :meth:`load_encoder` (``token``,
                ``cache_dir``, ``local_files_only``, ...).
        """
        if self.config.encoder_source is not None:
            self.load_encoder(**kwargs)
        elif missing_keys is not None and not any(
            _ENCODER_KEY.search(key) for key in missing_keys
        ):
            self.encoder_loaded = True
        self.freeze_encoder()

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
        """``PreTrainedModel.from_pretrained``, then
        :meth:`load_referenced_weights`.

        ``cache_dir``, ``token``, ``local_files_only`` and ``proxies`` are
        passed on to the reading of a referenced encoder; ``revision`` is not
        (it names the revision of this checkpoint, and the encoder has its
        own, ``config.encoder_revision``). With ``output_loading_info=True``
        the result is ``(model, loading_info)``, as transformers returns it.
        """
        model, info = load_with_info(super().from_pretrained, args, kwargs)
        model.load_referenced_weights(
            missing_keys=info["missing_keys"], **hub_options(kwargs)
        )
        return (model, info) if kwargs.get("output_loading_info") else model

    def train(self, mode: bool = True) -> Self:
        """Set the mode of the unembedding; the encoder stays in evaluation."""
        super().train(mode)
        self.encoder.eval()
        return self

    def get_input_embeddings(self) -> nn.Module:
        return self.encoder.get_input_embeddings()

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused: the input embedding is the frozen pretrained encoder's,
        and the unembedding has a vocabulary of its own (``vocab_size``).

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "ELFRepresentation does not resize its vocabularies: the input "
            "embedding belongs to the frozen pretrained T5 encoder, and the "
            "unembedding's vocabulary (vocab_size) is set in "
            "ELFRepresentationConfig"
        )

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Normalised encoder states, ``[B, L]`` long -> ``[B, L, D]``, in the
        encoder's dtype.

        ``attention_mask`` (``[B, L]``, true at the tokens to attend to) is
        passed to the encoder.

        Raises:
            RuntimeError: If the encoder still has random weights (built from
                a configuration and not loaded), unless the configuration sets
                ``allow_random_encoder``.

        The guard catches a model built from a configuration (a preset, say)
        and used without loading its referenced encoder. It does not verify
        the provenance of weights already stored in a checkpoint, nor a later
        partial ``load_state_dict(strict=False)``.
        """
        if not (self.encoder_loaded or self.config.allow_random_encoder):
            raise RuntimeError(self._random_encoder_message())
        mask = None if attention_mask is None else attention_mask.long()
        with torch.no_grad():
            hidden = self.encoder(
                input_ids=input_ids, attention_mask=mask
            ).last_hidden_state
        return (hidden - self.latent_mean) / self.latent_std

    def _random_encoder_message(self) -> str:
        source = self.config.encoder_source
        if source is None:
            how = (
                "its weights are part of the model and were not loaded; load the "
                "model with from_pretrained, or its state dict with load_state_dict"
            )
        else:
            revision = self.config.encoder_revision or "the default branch"
            how = (
                f"its weights are referenced ({source!r} at {revision}) and not "
                "read yet; call model.load_referenced_weights() (from_pretrained "
                "does it)"
            )
        return (
            f"the frozen T5 encoder of {type(self).__name__} has random weights: "
            f"{how}. Set allow_random_encoder=True in ELFRepresentationConfig to "
            "use random weights on purpose (tests)"
        )

    def unembed_logits(self, y: Tensor) -> Tensor:
        """Logits ``y U^T + c``, ``[B, L, D]`` -> ``[B, L, V]``, in float32 with
        autocast off.

        Raises:
            ValueError: If the last dimension of ``y`` is not ``embedding_dim``.
        """
        if y.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"y has width {y.shape[-1]}, but the unembedding takes width "
                f"{self.embedding_dim}"
            )
        with torch.autocast(device_type=y.device.type, enabled=False):
            return linear_float32(self.unembedding, y)

    def unembed(self, y: Tensor) -> Tensor:
        """The most likely tokens, ``[B, L, D]`` -> ``[B, L]`` long.

        The positions go through :meth:`unembed_logits` in chunks, so that the
        peak memory is one chunk's logits; a position whose largest logits are
        nearly tied may resolve differently than one product would.
        """
        if y.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"y has width {y.shape[-1]}, but the unembedding takes width "
                f"{self.embedding_dim}"
            )
        rows = y.reshape(-1, y.shape[-1])
        tokens = torch.empty(rows.shape[0], dtype=torch.int64, device=y.device)
        for start in range(0, rows.shape[0], _UNEMBED_CHUNK):
            chunk = rows[start : start + _UNEMBED_CHUNK]
            logits = self.unembed_logits(chunk)
            tokens[start : start + chunk.shape[0]] = logits.argmax(dim=-1)
        return tokens.reshape(y.shape[:-1])

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None
    ) -> NetworkOutput:
        """``encode`` as a model call: the normalised states as ``logits``."""
        return NetworkOutput(logits=self.encode(input_ids, attention_mask))
