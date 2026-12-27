"""ELF under the publisher's parameter names (private): the network of
Embedded Language Flows (Hu et al., 2026), its frozen T5 encoder and its
unembedding as one plain ``PreTrainedModel``.

The network's computation and its specification are in
:mod:`dlmkit.models.elf._network_call`, and what the model does with the
encoder in :mod:`dlmkit.models.elf._frozen_encoder`.

165 of the 167 tensors of the publisher's checkpoint keep their names. The
two kernels it stores as ``(in, out)``, ``proj_kernel`` and
``unembed_kernel``, are the weights of the linear layers ``decode_proj`` and
``unembedding``, transposed: a linear layer stores ``(out, in)``, and as
linear layers the two can take adapters. Their biases are parameters of the
model under the publisher's names, ``proj_bias`` and ``unembed_bias``.
"""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init
from transformers.models.t5.modeling_t5 import T5EncoderModel

from dlmkit._devices import accelerate_hooks
from dlmkit.models._layers import (
    INIT_STD,
    NormalLinear,
    XavierLinear,
    ZeroLinear,
    input_dtype,
    linear_float32,
)
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    refuse_resizing,
)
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
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.objectives.elf import ELFState


class Kernel(nn.Linear):
    """``nn.Linear`` whose bias is a parameter of the model that holds it and
    comes with each call, so that the product and the bias are one operation
    (as in a linear layer with its own bias, to the last bit). An adapter that
    wraps the layer passes the argument on."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)

    def forward(self, input: Tensor, bias: Tensor | None = None) -> Tensor:
        return F.linear(input, self.weight, bias)


class XavierKernel(Kernel, XavierLinear):
    """A :class:`Kernel` with a Xavier uniform weight."""


def _apply_float32(kernel: nn.Linear, x: Tensor, bias: Tensor) -> Tensor:
    """:func:`~dlmkit.models._layers.linear_float32` for a :class:`Kernel` and
    its bias."""
    return kernel(x.to(input_dtype(kernel)), bias).float()


class _ValueEmbedding(nn.Module):
    """Sinusoidal features of a scalar per row through a two-layer MLP."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.mlp_0 = NormalLinear(EMBEDDING_FEATURES, hidden_size)
        self.mlp_2 = NormalLinear(hidden_size, hidden_size)

    def forward(self, value: Tensor) -> Tensor:
        return embed_value(self.mlp_0, self.mlp_2, value)


class _FinalLayer(nn.Module):
    """RMSNorm and a linear map that starts at zero: the denoising head."""

    def __init__(self, hidden_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = ZeroLinear(hidden_size, embedding_dim)

    def forward(self, h: Tensor) -> Tensor:
        return linear_float32(self.linear, self.norm_final(h))


class ELFTokenRepresentation(nn.Module):
    """How tokens and the states of an :class:`ELF` relate: what ELF's
    objective and samplers ask of a representation, with its ``embedding_dim``
    and ``vocab_size`` (the unembedding's tokens). The output of the network's
    decoding head, which the unembedding takes, need not lie in the encoder's
    space, so the view satisfies ``HasUnembedding`` and
    ``HasEncodingWithMask``, and neither ``HasTokenEncoding`` nor
    ``HasTokenDecoding``.

    A view: every call is the model's own method, and the view holds no tensor
    of its own."""

    def __init__(self, model: "ELF") -> None:
        super().__init__()
        self.model = model
        self.embedding_dim = model.embedding_dim
        self.vocab_size = model.config.vocab_size

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """:meth:`ELF.encode`."""
        return self.model.encode(input_ids, attention_mask)

    def unembed_logits(self, y: Tensor) -> Tensor:
        """:meth:`ELF.unembed_logits`."""
        return self.model.unembed_logits(y)

    def unembed(self, y: Tensor) -> Tensor:
        """:meth:`ELF.unembed`."""
        return self.model.unembed(y)


class ELF(FrozenEncoderModel, SDPAAttention, DiffusionNetwork):
    """The plain ELF model (``model_type`` ``"elf"``).

    ``forward`` is the network's call: it reads continuous states
    (``latents``, ``[B, L, D]``) and an ``ELFState``'s other inputs
    (``self_condition``, the previous prediction of the clean state;
    ``guidance_scale``, ``[B]``; and ``decode``, ``[B]`` bool, the mode of each
    row), and does not run the encoder. Its output is ``[B, L, D]`` float32:
    the clean state in a denoising row, the input of the unembedding in a
    decoding row.

    The model also holds what the network's method needs of the
    representation. ``encode(input_ids, attention_mask)`` maps tokens to ``(h -
    latent_mean) / latent_std``, ``h`` the last hidden state of the frozen
    encoder, ``[B, L, D]``. ``unembed_logits(y)`` maps the output of the
    decoding head to logits ``y U^T + c`` over ``config.vocab_size`` tokens,
    in float32, and ``unembed`` takes their argmax.
    ``token_representation`` declares them, so a method whose objective
    requires them binds to the model. The number of tokens is declared there
    too, and not as a ``vocab_size`` of the model: the network reads and
    returns states, and it declares no
    vocabulary for a process or a prompt to be checked against.

    The encoder (the child ``encoder``) is frozen: its parameters do not
    require gradients, ``encode`` runs without gradients, and ``train()``
    leaves it in evaluation mode. With ``config.encoder_source`` set, it is
    referenced: ``save_pretrained`` leaves its weights out, and
    ``from_pretrained`` of this class (also through ``AutoModel``) reads them
    from the source. A model built from its configuration has random encoder
    weights, and refuses to encode until ``load_referenced_weights()`` or
    ``load_state_dict`` has read them. transformers' own ``from_pretrained``,
    called around this class's, would leave a referenced encoder random.

    The constructor refuses a configuration that :meth:`ELFConfig.check`
    refuses. Enabling gradient checkpointing is refused by transformers: the
    model does not declare the support.
    """

    config_class = ELFConfig
    config: ELFConfig
    _config_name = "ELFConfig"
    _no_split_modules = ["ELFBlock", "T5Block"]  # noqa: RUF012 - transformers reads and replaces it
    reads_tokens = False
    state_type = ELFState
    # Declared on the class that defines forward, as capabilities are read.
    capabilities: tuple[str, ...] = ("self_condition",)
    state_inputs = {  # noqa: RUF012 - a class constant, never mutated
        "guidance_scale": "guidance_scale",
        "decode": "decode",
    }

    def __init__(self, config: ELFConfig) -> None:
        config.check()
        super().__init__(config)
        width, dim = config.hidden_size, int(config.encoder.d_model)
        self.embedding_dim = dim
        self.latent_mean = config.latent_mean
        self.latent_std = config.latent_std
        self.encoder = T5EncoderModel(config.encoder)
        self.self_cond_proj = XavierLinear(2 * dim, dim)
        self.text_proj = TextProjection(dim, config.bottleneck_dim, width)
        self.t_emb_tokens = nn.Parameter(torch.empty(1, PREFIX_TOKENS, width))
        self.self_cond_cfg_tokens = nn.Parameter(torch.empty(1, PREFIX_TOKENS, width))
        self.mode_tokens = nn.Parameter(torch.empty(1, PREFIX_TOKENS, width))
        self.t_embedder = _ValueEmbedding(width)
        self.self_cond_cfg_embedder = _ValueEmbedding(width)
        self.blocks = nn.ModuleList(
            ELFBlock(width, config.num_heads) for _ in range(config.num_layers)
        )
        self.final_layer = _FinalLayer(width, dim)
        self.decode_proj = XavierKernel(width, dim)
        self.proj_bias = nn.Parameter(torch.empty(dim))
        self.unembedding = Kernel(dim, config.vocab_size)
        self.unembed_bias = nn.Parameter(torch.empty(config.vocab_size))
        self.finish_init()

    def _init_weights(self, module: nn.Module) -> None:
        """The layers' own rules, and for the model's own parameters those of
        ELF's initialisation."""
        super()._init_weights(module)
        if isinstance(module, ELF):
            for tokens in (
                module.t_emb_tokens,
                module.self_cond_cfg_tokens,
                module.mode_tokens,
            ):
                init.normal_(tokens, std=INIT_STD)
            init.zeros_(module.proj_bias)
            # The bias of a new nn.Linear.
            bound = 1 / math.sqrt(module.embedding_dim)
            init.uniform_(module.unembed_bias, -bound, bound)

    @property
    def token_representation(self) -> ELFTokenRepresentation:
        """The declaration of how tokens and the network's states relate,
        which a method bound to the model gives as its ``representation``: a
        view of the model, made at each access and not a child of it, whose
        ``encode`` reads the attention mask and whose ``unembed_logits`` reads
        the decoding head's output."""
        return ELFTokenRepresentation(self)

    def get_input_embeddings(self) -> nn.Module:
        """The first layer the state goes through (``self_cond_proj``)."""
        return self.self_cond_proj

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def _unembedded(self, y: Tensor) -> Tensor:
        return _apply_float32(self.unembedding, y, self._held_unembed_bias(y.device))

    def _held_unembed_bias(self, device: torch.device) -> Tensor:
        """``unembed_bias``, also when Accelerate offloaded it: its hook on
        the model loads the parameter for ``forward``, not for a call of
        ``unembed_logits``."""
        bias = self.unembed_bias
        if bias.is_meta:
            for hook in accelerate_hooks(getattr(self, "_hf_hook", None)):
                weights = getattr(hook, "weights_map", None)
                if weights is not None:
                    return weights["unembed_bias"].to(device)
        return bias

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
        """Run the network. The encoder is not run.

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
            self._run_backbone,
            lambda h: _apply_float32(self.decode_proj, h, self.proj_bias),
            input_ids,
            timestep,
            attention_mask,
            latents=latents,
            self_condition=self_condition,
            guidance_scale=guidance_scale,
            decode=decode,
            name="ELF",
        )

    def _run_backbone(
        self,
        h: Tensor,
        t: Tensor,
        guidance_scale: Tensor,
        decode: Tensor,
        attention_mask: Tensor | None,
    ) -> Tensor:
        return run_backbone(
            BackboneLayers(
                self.t_emb_tokens,
                self.self_cond_cfg_tokens,
                self.mode_tokens,
                self.t_embedder,
                self.self_cond_cfg_embedder,
                self.blocks,
            ),
            h,
            t,
            guidance_scale,
            decode,
            attention_mask,
            head_dim=self.config.hidden_size // self.config.num_heads,
            max_length=self.config.max_position_embeddings,
        )
