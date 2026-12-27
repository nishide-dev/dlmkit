"""The DDiT network: the DiT shared by the MDLM and SEDD reference
implementations (Sahoo et al., 2024; Lou et al., 2024).

Its parameter names and shapes are those of the reference DiT ("DDiT"), so that
the published checkpoints line up with it after renaming a few keys; the code is
written from the specification below, not from the reference code.

Specification (H = hidden size, C = condition width, d = H / heads):

- Time: sinusoidal features of the time input, 256 wide (first half cosines,
  second half sines, maximum period 10000, the value unscaled), through
  ``Linear(256, C)``, SiLU, ``Linear(C, C)`` and a final SiLU, shared by every
  block. With time conditioning off, the input is replaced by 0 and the
  layers stay: the modulation becomes a learned constant.
- Norms: layer norm over H with eps 1e-5, computed in float32 with autocast
  off, times a learned weight (initialised to 1), no bias; the result is
  rounded back to the dtype of its input.
- Blocks (adaLN-Zero; Peebles & Xie, 2023): one linear map of the condition,
  initialised to zero, gives two triples (shift, scale, gate). The attention
  branch is ``attn(norm1(h) * (1 + scale) + shift)``, the MLP branch the same
  with ``norm2`` and a tanh GELU MLP of width 4H; each branch output gets
  dropout, is multiplied by its gate and is added to the residual stream.
  Attention weights get no dropout.
- Attention: one bias-free projection to 3H rows laid out ``[3, heads, d]``;
  rotary position embedding (Su et al., 2021) on q and k, pairing element i
  with element i + d/2, base 10000, frequencies computed in float32 on every
  call as ``10000^(-2j / d)`` or, with ``rotary_frequencies="reciprocal"``,
  as ``1 / 10000^(2j / d)`` (the same numbers, rounded differently), the
  rotation in float32; a bias-free output projection. The positions are
  ``0 .. L - 1``, or the caller's ``position_ids``. Keys are hidden by the
  validity mask ``[B, L]``, or by a structured mask ``[B, 1, L, L]`` (True
  where the query may attend to the key) applied as given.
- Output: ``norm_final(h) * (1 + scale) + shift`` with (shift, scale) from a
  zero-initialised linear map of the condition.
- Cache (without time conditioning): with a transformers ``DynamicCache``
  holding the rotated keys and the values of ``p`` earlier positions in
  every layer, the call on the next ``q`` positions appends theirs
  (``cache.update``) and attends to all ``p + q``; the mask is then ``[B, 1,
  q, p + q]`` and the positions default to ``p .. p + q - 1``. Every other
  part of the computation is per position (the condition is the same
  constant for every row when the time is not read), so this gives the
  rows of the call on all ``p + q`` positions.
- Around the backbone: a token embedding drawn from ``U(-1/sqrt(H),
  1/sqrt(H))`` and a zero-initialised projection to the vocabulary (a network
  that reads tokens), or linear projections from and to the width ``D`` of a
  continuous state.

The network computes in the dtype of its parameters; the time features, the
norms and the rotation are computed in float32 and rounded to it. With
float32 parameters this is the computation of the recorded reference
outputs, bit for bit.
"""

import torch
from torch import Tensor, nn
from transformers import Cache

from dlmkit.models._backbone_ends import BackboneEnds
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
)
from dlmkit.models.ddit._network_call import (
    BackboneLayers,
    DDiTBlock,
    _OutputLayer,
    _TimeEmbedding,
    network_capabilities,
    rotary_frequencies,
    run_backbone,
    run_network,
)
from dlmkit.models.ddit.configuration_ddit import ROTARY_FREQUENCIES, DDiTConfig


class DDiTBackbone(nn.Module):
    """The DDiT transformer over hidden states: ``h`` ``[B, L, H]`` and the time
    input ``[B]`` (and a ``[B, L]`` bool validity mask) to ``[B, L, H]``.

    Invalid positions are never attended to; their own outputs are
    unspecified. Each sequence must have at least one valid position. In
    place of the validity mask, a ``[B, 1, L, L]`` bool structured mask is
    applied as given (every query must allow at least one key), and
    ``position_ids`` ``[B, L]`` replace the positions ``0 .. L - 1``. Without
    time conditioning the time input is not read, and may be ``[B, L]``.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        cond_dim: int,
        dropout: float,
        *,
        time_conditioning: bool,
        rotary_frequencies: str = "negative_power",
    ) -> None:
        super().__init__()
        if rotary_frequencies not in ROTARY_FREQUENCIES:
            raise ValueError(
                f"rotary_frequencies must be one of {ROTARY_FREQUENCIES}, "
                f"got {rotary_frequencies!r}"
            )
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.time_conditioning = time_conditioning
        self.rotary_frequencies = rotary_frequencies
        self.sigma_map = _TimeEmbedding(cond_dim)
        self.blocks = nn.ModuleList(
            DDiTBlock(hidden_size, num_heads, cond_dim, dropout)
            for _ in range(num_layers)
        )
        self.output_layer = _OutputLayer(hidden_size, cond_dim)

    def forward(
        self,
        h: Tensor,
        t: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        *,
        cache: Cache | None = None,
    ) -> Tensor:
        return run_backbone(
            BackboneLayers(self.sigma_map, self.blocks, self.output_layer),
            h,
            t,
            attention_mask,
            position_ids,
            cache,
            time_conditioning=self.time_conditioning,
            frequencies=self._inv_freq,
        )

    def _inv_freq(self, device: torch.device) -> Tensor:
        """The rotary frequencies ``[d/2]``, float32, in the backbone's
        expression."""
        return rotary_frequencies(self.head_dim, self.rotary_frequencies, device)


class DDiTModel(SDPAAttention, BackboneEnds, DiffusionNetwork):
    """The DDiT network as a standalone ``PreTrainedModel``.

    A network that reads tokens embeds them (``embedding``), runs the
    backbone (``backbone``) and projects to logits over the vocabulary
    (``head``, zero at initialisation, so a fresh network outputs zeros). One
    that reads continuous states (``config.embedding_dim``) projects them in
    (``in_proj``) and either out to their width (``out_proj``) or, with
    ``config.output = "logits"``, to logits over the vocabulary (``head``).
    The call is the networks' common one (see :class:`~dlmkit.models.DiffusionNetwork`).
    """

    config_class = DDiTConfig
    config: DDiTConfig
    _no_split_modules = ["DDiTBlock"]  # noqa: RUF012 - transformers reads and replaces it

    def __init__(self, config: DDiTConfig) -> None:
        super().__init__(config)
        self.backbone = DDiTBackbone(
            config.hidden_size,
            config.num_layers,
            config.num_heads,
            config.cond_dim,
            config.dropout,
            time_conditioning=config.time_conditioning,
            rotary_frequencies=config.rotary_frequencies,
        )
        self.build_ends(
            config.vocab_size,
            config.embedding_dim,
            config.hidden_size,
            config.output,
            config.self_condition,
        )
        # Without time conditioning the backbone replaces the time with zeros.
        self.reads_time = config.time_conditioning
        self.post_init()

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Structured masks and position ids; also, when the network does not
        read the time (no time conditioning), a time per position and the
        cache of a clean prefix (with time conditioning, the time of the row
        conditions every position and changes from call to call, so cached
        keys and values would not be those of the current call). Defined on
        this class with ``forward``, so a subclass that overrides ``forward``
        has none unless it redeclares them. With ``self_condition`` in the
        configuration, also ``"self_condition"``."""
        names = network_capabilities(time_conditioning=self.config.time_conditioning)
        return (*names, "self_condition") if self.config.self_condition else names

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
    ) -> NetworkOutput:
        """Run the network.

        Args:
            input_ids: Tokens ``[B, L]``, for a network that reads tokens.
            timestep: The time input ``[B]``; may be omitted when time
                conditioning is off (it is replaced by 0 anyway), and may then
                also be ``[B, L]``, one time per position.
            attention_mask: ``[B, L]``, true or 1 at valid positions; or a
                structured mask ``[B, 1, L, L]``, true (or 1) where the query
                may attend to the key, applied as given (every query must
                allow at least one key; :meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` builds it from the
                state's structure and validity mask).
            latents: A continuous state ``[B, L, D]``, for a network that
                reads continuous states.
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers; ``None`` is ``0 .. L - 1`` (``p .. p + L - 1``
                after ``p`` cached positions).
            self_condition: With ``self_condition`` in the configuration
                only: a previous estimate of the clean state, the shape of
                ``latents``; ``None`` reads zeros. With a ``cache``, the
                positions given (after the cached ones).
            cache: Without time conditioning only: a transformers
                ``DynamicCache`` holding the keys and values of ``p`` earlier
                positions in every layer (one per layer when ``p > 0``; an
                empty one to start). Each layer appends those of the ``L``
                positions given and attends to all ``p + L``; the mask is
                then ``[B, p + L]`` or ``[B, 1, L, p + L]``. The cache keeps
                what was appended (:meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` cuts it back).

        Returns:
            ``NetworkOutput`` whose ``logits`` are ``[B, L, V]`` (tokens) or
            ``[B, L, D]`` (continuous).

        Raises:
            ValueError: If the state the network does not read is given, the
                one it reads is missing, ``timestep`` is missing or is not
                ``[B]`` while time conditioning is on, or the mask or the
                position ids have another shape (or the mask other values);
                or, with a ``cache``, time conditioning is on, or the cache
                holds positions in another number of layers than the
                network's, or in layers of different lengths; or
                ``self_condition`` is given to a network without it or has
                another shape.
        """
        state = check_inputs(self, input_ids, latents)
        state = self.self_conditioned(state, self_condition)
        logits = run_network(
            self.run_ends,
            state,
            timestep,
            attention_mask,
            position_ids,
            cache,
            name="DDiTModel",
            num_layers=self.config.num_layers,
            time_conditioning=self.config.time_conditioning,
        )
        return NetworkOutput(logits=logits)
