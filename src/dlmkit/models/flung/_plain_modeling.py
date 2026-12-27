"""The FLUNG 8B network under the publisher's parameter names (private).

The computation is in ``dlmkit.models.flung._network_call``, whose module
docstring describes it. The modules are named as in the published checkpoint,
so that the checkpoint is read and written without a renaming: ``embed_table``,
``self_cond_proj``, ``time_embed.mlp.{in_layer, out_layer}``,
``ref_time_embed.mlp.{in_layer, out_layer}``, ``blocks.N.{mod1.lin, attn.qkv,
attn.norm.query_norm.scale, attn.norm.key_norm.scale, attn.proj, mod2.lin,
mlp.0, mlp.2}`` and ``output_head.proj``. Only the names are the publisher's;
the code is DLMKit's own.
"""

import re
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init

from dlmkit.models._layers import SelfConditionProjection, ZeroLinear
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
from dlmkit.models.flung._plain_configuration import _FLUNG_8B_ROW_NORM, FlungConfig

FLUNG_IGNORED_KEYS = ("flow_velocity_head.weight", "flow_velocity_head.bias")
"""The publisher's tensors that are not part of the model: the velocity head,
a linear layer that the publisher's generation computes but whose output it
uses only in an update reached when the next time of the grid is at most
0.001; the grid of the published generation settings ends at 0.01, a fixed
setting (``sampler_fixed``, checked at loading), so its output never enters
the result. The network does not hold it, so a model saved with
``save_pretrained`` has no velocity head."""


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
        return _FLUNG_8B_ROW_NORM

    def _rows(self, device: torch.device) -> Tensor:
        """The learned rows, ``[V, D]``, before any rescaling. The ids are
        made on ``device``, the device of the computation, not read from the
        weight, which an offloading hook may keep on the meta device."""
        return self.embedding(torch.arange(self.vocab_size, device=device))

    def encode(self, input_ids: Tensor) -> Tensor:
        """The clean states of tokens, ``[B, L]`` long -> ``[B, L, D]``."""
        return self._row_scale() * F.normalize(self.embedding(input_ids), dim=-1)


class FlungModel(FLUNGNetworkCall, SDPAAttention, DiffusionNetwork):
    """The FLUNG 8B network with the publisher's parameter names and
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
    :meth:`FlungConfig.check` refuses (one changed after it was built). The
    model does not generate (it has no ``generate``): sampling is a
    sampler's.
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

    # Stated on this class, which declares the capabilities for its own
    # forward.
    capabilities = FLUNGNetworkCall.capabilities
    forward = FLUNGNetworkCall.forward
