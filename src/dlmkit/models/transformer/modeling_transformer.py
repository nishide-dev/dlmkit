"""DLMKit's own Transformer network: time-conditioned and bidirectional.

Design, implemented from the papers:

- Positions: rotary position embedding (RoPE; Su et al., 2021), computed for
  the actual sequence length on every call (positions ``0 .. L - 1``, or the
  caller's ``position_ids``), the rotation in float32.
- Attention: keys are hidden by the validity mask ``[B, L]``, or by a
  structured mask ``[B, 1, L, L]`` (True where the query may attend to the
  key) applied as given.
- Time conditioning: sinusoidal features of ``1000 t`` (Vaswani et al., 2017;
  as used for diffusion timesteps by Ho et al., 2020) through an MLP, then
  adaLN-Zero (Peebles & Xie, 2023): every block regresses the shift and scale
  of its layer norms and a gate on each residual branch from the time
  embedding. The regressions start at zero, so a fresh block is the identity.
- Normalization: pre-norm LayerNorm without learned affine parameters.
- Around the backbone: a token embedding drawn from ``U(-1/sqrt(H),
  1/sqrt(H))`` and a zero-initialised projection to the vocabulary, or linear
  projections from and to the width of a continuous state.

The network computes in the dtype of its parameters; the time features and
the rotation are computed in float32 and rounded to it.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dlmkit.models._backbone_ends import BackboneEnds
from dlmkit.models._layers import (
    ZeroLinear,
    checked_position_ids,
    input_dtype,
    network_mask,
    rotary_angles,
)
from dlmkit.models._network import (
    DiffusionModelOutput,
    DiffusionPreTrainedModel,
    SDPAAttention,
    check_inputs,
)
from dlmkit.models.transformer.configuration_transformer import TransformerConfig

ROPE_BASE = 10_000.0
# t in [0, 1] is scaled to the range of discrete diffusion timesteps (0..1000),
# for which the sinusoidal frequencies below were designed.
TIME_SCALE = 1000.0
TIME_MAX_PERIOD = 10_000.0
MLP_RATIO = 4
NORM_EPS = 1e-6


def _time_features(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal features of time, ``[B]`` -> ``[B, dim]`` float32."""
    half = dim // 2
    exponents = torch.arange(half, device=t.device, dtype=torch.float32) / half
    freqs = torch.exp(-math.log(TIME_MAX_PERIOD) * exponents)
    angles = TIME_SCALE * t.float().unsqueeze(-1) * freqs
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def _inv_freq(head_dim: int, device: torch.device) -> Tensor:
    """``theta_i = ROPE_BASE^(-2i / head_dim)``, ``[head_dim / 2]`` float32."""
    half = head_dim // 2
    exponents = torch.arange(half, device=device, dtype=torch.float32) / half
    return ROPE_BASE**-exponents


def _rotary_angles(length: int, head_dim: int, device: torch.device) -> Tensor:
    """Rotation angles ``position * theta_i``, ``[L, head_dim / 2]`` float32."""
    inv_freq = _inv_freq(head_dim, device)
    positions = torch.arange(length, device=device, dtype=torch.float32)
    return positions.unsqueeze(-1) * inv_freq


def _apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the pairs ``(x[..., i], x[..., i + d/2])`` by the given angles,
    in float32, and cast back."""
    x1, x2 = x.float().chunk(2, dim=-1)
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.to(x.dtype)


def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift


class TransformerBlock(nn.Module):
    """A pre-norm Transformer block with adaLN-Zero time conditioning."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.attn_norm = nn.LayerNorm(
            hidden_size, eps=NORM_EPS, elementwise_affine=False
        )
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.attn_out = nn.Linear(hidden_size, hidden_size)
        self.mlp_norm = nn.LayerNorm(
            hidden_size, eps=NORM_EPS, elementwise_affine=False
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, MLP_RATIO * hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(MLP_RATIO * hidden_size, hidden_size),
        )
        self.residual_dropout = nn.Dropout(dropout)
        self.modulation = ZeroLinear(hidden_size, 6 * hidden_size)

    def forward(
        self, h: Tensor, cond: Tensor, angles: Tensor, key_mask: Tensor | None
    ) -> Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            self.modulation(cond).unsqueeze(1).chunk(6, dim=-1)
        )
        x = _modulate(self.attn_norm(h), shift1, scale1)
        h = h + gate1 * self.residual_dropout(self._attention(x, angles, key_mask))
        x = _modulate(self.mlp_norm(h), shift2, scale2)
        return h + gate2 * self.residual_dropout(self.mlp(x))

    def _attention(self, x: Tensor, angles: Tensor, key_mask: Tensor | None) -> Tensor:
        batch, length, hidden = x.shape
        head_dim = hidden // self.num_heads
        qkv = self.qkv(x).view(batch, length, 3, self.num_heads, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each [B, heads, L, head_dim]
        cos, sin = angles.cos(), angles.sin()
        q, k = _apply_rotary(q, cos, sin), _apply_rotary(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=key_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.attn_out(out.transpose(1, 2).reshape(batch, length, hidden))


class TransformerBackbone(nn.Module):
    """The Transformer over hidden states: ``h`` ``[B, L, H]`` and the time
    ``[B]`` (and a ``[B, L]`` bool validity mask) to ``[B, L, H]``.

    Invalid positions are never attended to; their own outputs are
    unspecified. Each sequence must have at least one valid position. In
    place of the validity mask, a ``[B, 1, L, L]`` bool structured mask is
    applied as given (every query must allow at least one key), and
    ``position_ids`` ``[B, L]`` replace the positions ``0 .. L - 1``.
    """

    def __init__(
        self, hidden_size: int, num_layers: int, num_heads: int, dropout: float
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(hidden_size, num_heads, dropout) for _ in range(num_layers)
        )
        self.out_norm = nn.LayerNorm(
            hidden_size, eps=NORM_EPS, elementwise_affine=False
        )
        self.out_modulation = ZeroLinear(hidden_size, 2 * hidden_size)

    def forward(
        self,
        h: Tensor,
        t: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        features = _time_features(t, self.hidden_size).to(input_dtype(self.time_mlp[0]))
        # SiLU before every adaLN regression, as in DiT; computed once and shared.
        cond = F.silu(self.time_mlp(features))
        if position_ids is None:
            angles = _rotary_angles(h.shape[1], self.head_dim, h.device)
        else:
            angles = rotary_angles(position_ids, _inv_freq(self.head_dim, h.device))
        key_mask = None
        if attention_mask is not None and attention_mask.dim() == 4:
            key_mask = attention_mask  # [B, 1, L, L], as given
        elif attention_mask is not None:
            key_mask = attention_mask[:, None, None, :]  # [B, 1, 1, L]
        for block in self.blocks:
            h = block(h, cond, angles, key_mask)
        shift, scale = self.out_modulation(cond).unsqueeze(1).chunk(2, dim=-1)
        return _modulate(self.out_norm(h), shift, scale)


class TransformerModel(SDPAAttention, BackboneEnds, DiffusionPreTrainedModel):
    """The Transformer network as a standalone ``PreTrainedModel``.

    The same layers around the backbone as :class:`~dlmkit.models.DDiTModel`
    (``embedding`` and ``head``, ``in_proj`` and ``out_proj``, or ``in_proj``
    and ``head``); the call
    is the networks' common one (see
    :class:`~dlmkit.models.DiffusionPreTrainedModel`).
    """

    config_class = TransformerConfig
    config: TransformerConfig
    _no_split_modules = ["TransformerBlock"]  # noqa: RUF012 - transformers reads and replaces it

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Structured masks and position ids (the time conditions each row,
        so there is no time per position); with ``self_condition`` in the
        configuration, also ``"self_condition"``."""
        names = ("attention_structure", "position_ids")
        return (*names, "self_condition") if self.config.self_condition else names

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__(config)
        self.backbone = TransformerBackbone(
            config.hidden_size, config.num_layers, config.num_heads, config.dropout
        )
        self.build_ends(
            config.vocab_size,
            config.embedding_dim,
            config.hidden_size,
            config.output,
            config.self_condition,
        )
        self.post_init()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
        position_ids: Tensor | None = None,
        self_condition: Tensor | None = None,
    ) -> DiffusionModelOutput:
        """Run the network.

        Args:
            input_ids: Tokens ``[B, L]``, for a network that reads tokens.
            timestep: The time input ``[B]``.
            attention_mask: ``[B, L]``, true or 1 at valid positions; or a
                structured mask ``[B, 1, L, L]``, true (or 1) where the query
                may attend to the key, applied as given (every query must
                allow at least one key).
            latents: A continuous state ``[B, L, D]``, for a network that
                reads continuous states.
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers; ``None`` is ``0 .. L - 1``.
            self_condition: With ``self_condition`` in the configuration
                only: a previous estimate of the clean state, the shape of
                ``latents``; ``None`` reads zeros.

        Raises:
            ValueError: If the state the network does not read is given, the
                one it reads is missing, ``timestep`` is missing or is not
                ``[B]``, the mask or the position ids have another shape
                (or the mask other values), or ``self_condition`` is given
                to a network without it or has another shape.
        """
        state = check_inputs(self, input_ids, latents)
        state = self.self_conditioned(state, self_condition)
        if timestep is None:
            raise ValueError("TransformerModel needs timestep")
        if timestep.dim() != 1:
            raise ValueError(
                "TransformerModel reads one time per row, timestep [B]; got "
                f"{tuple(timestep.shape)}"
            )
        mask = network_mask(attention_mask, state.shape)
        positions = checked_position_ids(position_ids, state.shape)
        # The three-argument call of 0.1 without position ids, so that a
        # subclass overriding run_ends(state, time, mask) keeps working.
        if positions is None:
            logits = self.run_ends(state, timestep, mask)
        else:
            logits = self.run_ends(state, timestep, mask, positions)
        return DiffusionModelOutput(logits=logits)
