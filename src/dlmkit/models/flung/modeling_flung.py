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

The computation is in ``dlmkit.models.flung._network_call``, which the network
class under the publisher's parameter names shares.
"""

from typing import Any

import torch
from torch import Tensor, nn
from transformers import initialization as init

from dlmkit.models._layers import (
    SelfConditionProjection,
    ZeroLinear,
)
from dlmkit.models._network import (
    DiffusionNetwork,
    SDPAAttention,
    refuse_output_replacement,
    refuse_resizing,
)
from dlmkit.models.flung._network_call import (
    TIME_FEATURES,
    BlockLayers,
    FLUNGBlockCall,
    FLUNGNetworkCall,
    NetworkEnds,
    TruncatedNormalLinear,
    rms_norm,
    time_embedding,
)
from dlmkit.models.flung.configuration_flung import FLUNGConfig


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
        return time_embedding(self.linear_in, self.linear_out, time)


class _RMSNorm(nn.Module):
    """RMS norm over the last dimension in float32, rounded back to the
    input's dtype, times a learned weight (initialised to 1)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def reset_parameters(self) -> None:
        init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.weight)


class FLUNGBlock(FLUNGBlockCall):
    """One block of the FLUNG network: modulated attention, then a modulated
    gated MLP (see the module's docstring)."""

    def __init__(
        self, hidden_size: int, num_heads: int, intermediate_size: int
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.attention_modulation = ZeroLinear(hidden_size, 3 * hidden_size, bias=False)
        self.qkv = TruncatedNormalLinear(hidden_size, 3 * hidden_size)
        self.query_norm = _RMSNorm(self.head_dim)
        self.key_norm = _RMSNorm(self.head_dim)
        self.attention_out = TruncatedNormalLinear(hidden_size, hidden_size)
        self.mlp_modulation = ZeroLinear(hidden_size, 3 * hidden_size, bias=False)
        self.mlp_in = TruncatedNormalLinear(hidden_size, 2 * intermediate_size)
        self.mlp_out = TruncatedNormalLinear(intermediate_size, hidden_size)

    def _layers(self) -> BlockLayers:
        return BlockLayers(
            attention_modulation=self.attention_modulation,
            qkv=self.qkv,
            query_norm=self.query_norm,
            key_norm=self.key_norm,
            attention_out=self.attention_out,
            mlp_modulation=self.mlp_modulation,
            mlp_in=self.mlp_in,
            mlp_out=self.mlp_out,
        )


class FLUNGModel(FLUNGNetworkCall, SDPAAttention, DiffusionNetwork):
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

    def _ends(self) -> NetworkEnds:
        return NetworkEnds(
            self_condition_proj=self.self_condition_proj,
            time_embedding=self.time_embedding,
            target_time_embedding=self.target_time_embedding,
            blocks=self.blocks,
            head=self.head,
        )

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

    # The call is shared with the network class under the publisher's names; it
    # is stated on this class, which declares the capabilities for its own
    # forward.
    capabilities = FLUNGNetworkCall.capabilities
    forward = FLUNGNetworkCall.forward
