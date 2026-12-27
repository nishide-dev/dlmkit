"""The network and the representation of ELF (Embedded Language Flows; Hu et
al., 2026).

The modules here hold the network's layers under the names of its state dict;
the computation, its specification and the layers that do not depend on those
names are in :mod:`dlmkit.models.elf._network_call`.
"""

from typing import Any

import torch
from torch import Tensor, nn
from transformers import initialization as init
from transformers.models.t5.modeling_t5 import T5EncoderModel

from dlmkit.models._layers import (
    INIT_STD,
    NormalLinear,
    XavierLinear,
    ZeroLinear,
    linear_float32,
    reset_module,
)
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    refuse_resizing,
)
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.elf._frozen_encoder import FrozenEncoderModel
from dlmkit.models.elf._network_call import (
    EMBEDDING_FEATURES,
    PREFIX_TOKENS,
    BackboneLayers,
    ELFBlock,
    RMSNorm,
    TextProjection,
    embed_value,
    run_backbone,
    run_network,
)
from dlmkit.models.elf.configuration_elf import ELFConfig, ELFRepresentationConfig
from dlmkit.objectives.elf import ELFState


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


class _FinalLayer(nn.Module):
    """RMSNorm and a linear map that starts at zero: the denoising head."""

    def __init__(self, hidden_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size)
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
        self.text_proj = TextProjection(dim, config.bottleneck_dim, config.hidden_size)
        self.final_layer = _FinalLayer(config.hidden_size, dim)
        self.decode_proj = XavierLinear(config.hidden_size, dim)
        self.post_init()

    @classmethod
    def _can_set_attn_implementation(cls) -> bool:
        """False: transformers finds this out from the source of the class's
        module, where it does not see the attention layer of ``_network_call``."""
        return False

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

    @classmethod
    def _can_set_attn_implementation(cls) -> bool:
        """False, as for :class:`ELFModel`."""
        return False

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
