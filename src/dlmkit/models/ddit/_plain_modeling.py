"""The published DDiT networks under the publishers' parameter names
(private): the body they share, in its two arrangements, and the classes of
MDLM, BD3-LM and SEDD.

The published names, after an optional leading ``backbone.``, are
``vocab_embed.embedding``, ``rotary_emb.inv_freq``, ``sigma_map.mlp.{0, 2}``,
``blocks.N.{norm1, attn_qkv, attn_out, norm2, mlp.{0, 2},
adaLN_modulation}`` and ``output_layer.{norm_final, adaLN_modulation,
linear}``. The computation is that of :class:`~dlmkit.models.DDiTModel` (one
copy, ``dlmkit.models.ddit._network_call``; the module docstring of
``dlmkit.models.ddit.modeling_ddit`` describes it). Only the names are the
publishers'; the code is DLMKit's own.

- :class:`DDiTBody` holds the modules directly: the layout without the
  prefix.
- :class:`DDiTWithBackbone` holds a :class:`DDiTBody` as ``backbone``: the
  layout with the prefix.

Two classes, because one could not write both layouts back: transformers adds
or strips ``base_model_prefix`` when it reads a file and not when it saves
one. The class of a ``model_type`` (:class:`MDLM`, :class:`BD3LM`,
:class:`SEDD`) is one of the two with its configuration.
"""

import math
from typing import Any

import torch
from torch import Tensor, nn
from transformers import Cache
from transformers import initialization as init

from dlmkit._dtypes import shortest_decimal
from dlmkit.models._layers import ZeroLinear
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
    refuse_output_replacement,
    refuse_resizing,
)
from dlmkit.models.conversion import _check_rotary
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
from dlmkit.models.ddit._plain_configuration import (
    BD3LMConfig,
    MDLMConfig,
    PublishedDDiTConfig,
    SEDDConfig,
)


class VocabEmbedding(nn.Embedding):
    """A token embedding whose only parameter is named ``embedding``, drawn
    from ``U(-1/sqrt(H), 1/sqrt(H))``, ``H`` its width.

    It is an ``nn.Embedding``, which PEFT recognises by its type, and
    ``weight`` reads the parameter. ``weight`` cannot be assigned: torch
    refuses to register a parameter over the property.
    """

    embedding: nn.Parameter

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        # Not nn.Embedding.__init__, which registers a parameter "weight".
        nn.Module.__init__(self)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = None
        self.max_norm = None
        self.norm_type = 2.0
        self.scale_grad_by_freq = False
        self.sparse = False
        self.embedding = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.reset_parameters()

    @property
    # Read-only on purpose: torch would refuse the assignment anyway.
    def weight(self) -> nn.Parameter:  # ty: ignore[incompatible-property-override]
        return self.embedding

    def reset_parameters(self) -> None:
        bound = 1 / math.sqrt(self.embedding_dim)
        init.uniform_(self.embedding, -bound, bound)


class RotaryFrequencies(nn.Module):
    """The rotary frequencies: those a file stores (``inv_freq``, a
    persistent float32 buffer) and those the network computes with
    (:meth:`computed`).

    The buffer is carried from the file to the save and is not read by the
    computation. In a new network it holds the computed values.
    """

    inv_freq: Tensor

    def __init__(self, head_dim: int, expression: str) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.expression = expression
        self.register_buffer("inv_freq", self.computed())

    def computed(self, device: torch.device | None = None) -> Tensor:
        """The frequencies ``[d/2]``, float32, in the network's expression."""
        return rotary_frequencies(self.head_dim, self.expression, device)

    def reset_parameters(self) -> None:
        init.copy_(self.inv_freq, self.computed(self.inv_freq.device))

    def check_stored(self) -> None:
        """Refuse stored values that deviate from the formula.

        Accepted: values within a relative ``2^-20`` of ``1 / 10000^(2j /
        d)``, the tolerance of the conversion of the published checkpoints
        (both float32 expressions are within it); and exactly the computed
        values rounded to bfloat16 or float16, which a model cast with
        ``model.to(dtype)`` saves.

        Raises:
            ValueError: For any other values.
        """
        with torch.device("cpu"):
            values, computed = self._stored().cpu(), self.computed()
            for dtype in (torch.bfloat16, torch.float16):
                if torch.equal(values, computed.to(dtype).to(values.dtype)):
                    return
            _check_rotary("rotary_emb.inv_freq", values, self.head_dim)

    def _stored(self) -> Tensor:
        """The buffer, read from the disk when ``device_map`` put it there."""
        if not self.inv_freq.is_meta:
            return self.inv_freq
        # Only Accelerate offloads a module, so it is installed here.
        from accelerate.utils import align_module_device

        with align_module_device(self):
            return self.inv_freq.clone()


class PublishedOutputLayer(_OutputLayer):
    """The final norm and modulation, and the projection to the vocabulary
    in the same module (``linear``, zero at initialisation)."""

    def __init__(self, hidden_size: int, cond_dim: int, vocab_size: int) -> None:
        super().__init__(hidden_size, cond_dim)
        self.linear = ZeroLinear(hidden_size, vocab_size)

    def forward(self, h: Tensor, cond: Tensor) -> Tensor:
        return self.linear(super().forward(h, cond))


class _PublishedNetwork(SDPAAttention, DiffusionNetwork):
    """What the two arrangements share: the declarations, and the refusals of
    another vocabulary."""

    config_class = PublishedDDiTConfig
    config: PublishedDDiTConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["DDiTBlock"]  # noqa: RUF012 - transformers reads and replaces it
    # The stored values stay float32 whatever dtype the weights are read in.
    _keep_in_fp32_modules_strict = ["inv_freq"]  # noqa: RUF012 - transformers reads and replaces it

    def __init__(self, config: PublishedDDiTConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.reads_time = config.time_conditioning

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
        """``PreTrainedModel.from_pretrained``, then, for a network that reads
        the time, the check of the stored rotary frequencies
        (:meth:`RotaryFrequencies.check_stored`).

        A network that does not read the time (:class:`MDLM`, and
        :class:`BD3LM` as published by its authors) loads whatever values the
        file stores. Neither reads them in its computation.

        Raises:
            ValueError: If the network reads the time and the stored
                frequencies deviate from the formula.
        """
        loaded = super().from_pretrained(*args, **kwargs)
        model: Any = loaded[0] if isinstance(loaded, tuple) else loaded
        if model.reads_time:
            model.base_model.rotary_emb.check_stored()
        return loaded

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_output_replacement`)."""
        refuse_output_replacement(self)

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)


class DDiTBody(_PublishedNetwork):
    """The body of the published DDiT networks, and the published layout
    without the prefix ``backbone.``.

    The call and its options are those of :class:`~dlmkit.models.DDiTModel`
    for a network that reads tokens; whether it reads the time and the
    expression of its rotary frequencies come from the configuration.
    """

    def __init__(self, config: PublishedDDiTConfig) -> None:
        super().__init__(config)
        width, cond = config.hidden_dim, config.cond_dim
        self.vocab_embed = VocabEmbedding(config.vocab_size, width)
        self.rotary_emb = RotaryFrequencies(
            width // config.n_heads, config.rotary_frequencies
        )
        self.sigma_map = _TimeEmbedding(cond)
        self.blocks = nn.ModuleList(
            DDiTBlock(width, config.n_heads, cond, config.dropout)
            for _ in range(config.n_blocks)
        )
        self.output_layer = PublishedOutputLayer(width, cond, config.vocab_size)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        """The token embedding (``vocab_embed``)."""
        return self.vocab_embed

    def get_output_embeddings(self) -> nn.Module:
        """The projection to the vocabulary (``output_layer.linear``)."""
        return self.output_layer.linear

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Those of :class:`~dlmkit.models.DDiTModel`
        (:func:`~dlmkit.models.ddit._network_call.network_capabilities`)."""
        return network_capabilities(time_conditioning=self.reads_time)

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
        """Run the network.

        Args:
            input_ids: Tokens ``[B, L]``.
            timestep: The time input ``[B]``; without time conditioning it is
                not read, and may be omitted or ``[B, L]``.
            attention_mask: ``[B, L]``, true or 1 at valid positions; or a
                structured mask ``[B, 1, L, L]``, true (or 1) where the query
                may attend to the key, applied as given. After ``p`` cached
                positions, ``[B, p + L]`` or ``[B, 1, L, p + L]``.
            latents: Not read (the network reads tokens); must be ``None``.
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers; ``None`` is ``0 .. L - 1`` (``p .. p + L - 1``
                after ``p`` cached positions).
            cache: Without time conditioning only: a transformers
                ``DynamicCache`` holding the keys and values of ``p`` earlier
                positions in every layer. The cache keeps what the call
                appends.

        Returns:
            ``NetworkOutput`` whose ``logits`` are ``[B, L, V]``.

        Raises:
            ValueError: As the ``forward`` of
                :class:`~dlmkit.models.DDiTModel`.
        """
        logits = run_network(
            self._run,
            check_inputs(self, input_ids, latents),
            timestep,
            attention_mask,
            position_ids,
            cache,
            name=type(self).__name__,
            num_layers=self.config.n_blocks,
            time_conditioning=self.reads_time,
        )
        return NetworkOutput(logits=logits)

    def _run(
        self,
        tokens: Tensor,
        time: Tensor,
        mask: Tensor | None,
        position_ids: Tensor | None = None,
        *,
        cache: Cache | None = None,
    ) -> Tensor:
        return run_backbone(
            BackboneLayers(self.sigma_map, self.blocks, self.output_layer),
            self.vocab_embed(tokens),
            time,
            mask,
            position_ids,
            cache,
            time_conditioning=self.reads_time,
            frequencies=self.rotary_emb.computed,
        )


class DDiTWithBackbone(_PublishedNetwork):
    """A network that holds a :class:`DDiTBody` as ``backbone``: the
    published layout with the prefix ``backbone.``. Its call is the
    body's."""

    def __init__(self, config: PublishedDDiTConfig) -> None:
        super().__init__(config)
        self.backbone = DDiTBody(config)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        """The token embedding (``backbone.vocab_embed``)."""
        return self.backbone.get_input_embeddings()

    def get_output_embeddings(self) -> nn.Module:
        """The projection to the vocabulary
        (``backbone.output_layer.linear``)."""
        return self.backbone.get_output_embeddings()

    @property
    def capabilities(self) -> tuple[str, ...]:
        """The body's."""
        return self.backbone.capabilities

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
        """The call of :class:`DDiTBody`, whose messages name that class."""
        return self.backbone(
            input_ids,
            timestep,
            attention_mask,
            latents=latents,
            position_ids=position_ids,
            cache=cache,
        )


class MDLM(DDiTWithBackbone):
    """MDLM's DDiT (Sahoo et al., 2024) with the publisher's parameter names
    and configuration (:class:`MDLMConfig`, ``model_type`` ``"mdlm"``).

    The published checkpoint's layout is read with ``from_pretrained`` as it
    is, and ``save_pretrained`` writes the same names. The network does not
    read the time.

    The file's rotary frequencies (``backbone.rotary_emb.inv_freq``) are
    read into a buffer and saved again; the network computes its own from
    the formula. So a file whose stored values deviate from the formula
    loads without a message, and predicts as one whose values do not. The
    buffer stays float32 when the file is read in another ``dtype``;
    ``model.to(dtype)`` casts it with the weights, and a save after that
    writes the rounded values.

    The model does not generate (it has no ``generate``): sampling is a
    sampler's.
    """

    config_class = MDLMConfig


_RANGE = ("sampling_eps_min", "sampling_eps_max")


class BD3LM(DDiTWithBackbone):
    """BD3-LM's DDiT (Arriola et al., 2025) with the publisher's parameter
    names and configuration (:class:`BD3LMConfig`, ``model_type``
    ``"bd3lm"``).

    The published checkpoints' layout is read with ``from_pretrained`` as it
    is, and ``save_pretrained`` writes the same names. In those files the
    network does not read the time, and the stored rotary frequencies are
    carried as in :class:`MDLM`.

    ``kuleshov-group/sedd-noeos-owt``, a SEDD network, has the same layout and
    ``model_type``, with ``config.time_conditioning`` True and one block: the
    network then reads the time input of the call (the total noise in SEDD),
    ``from_pretrained`` refuses stored rotary frequencies that deviate from
    the formula, and the logits are unscaled, as in :class:`SEDD`.

    What a checkpoint says of its method is read from the model by the
    caller, who passes it to a method or a sampler; the network computes with
    neither value:

    - the block length: ``model.config.block_size``;
    - the range of training times: :meth:`time_range`. The files hold it in
      the scalar tensors ``sampling_eps_min`` and ``sampling_eps_max``, which
      are persistent float32 buffers here when ``config.var_min`` is True.

    Read the range before casting the model. The two scalars stay float32,
    with their bits, when the file is read with
    ``from_pretrained(..., dtype=torch.bfloat16)``, but
    ``model.to(torch.bfloat16)`` casts them with the weights:
    :meth:`time_range` refuses while they are not float32. A cast to a lower
    precision and back to float32 leaves a rounded range that nothing
    detects, and so does a file saved after a cast and read again.

    The model does not generate (it has no ``generate``): sampling is a
    sampler's.
    """

    config_class = BD3LMConfig
    _keep_in_fp32_modules_strict = ["inv_freq", *_RANGE]  # noqa: RUF012 - transformers reads and replaces it
    sampling_eps_min: Tensor
    sampling_eps_max: Tensor

    def __init__(self, config: BD3LMConfig) -> None:
        super().__init__(config)
        if config.var_min:
            for name in _RANGE:
                value = torch.tensor(getattr(config, name), dtype=torch.float32)
                self.register_buffer(name, value)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        # The scalars are registered on the network itself.
        if isinstance(module, BD3LM) and module.config.var_min:
            for name in _RANGE:
                init.constant_(getattr(module, name), getattr(module.config, name))

    def time_range(self) -> tuple[float, float] | None:
        """The smallest and the largest training time the checkpoint stores,
        or ``None`` when it stores none (``config.var_min`` is False).

        Each is the shortest decimal that rounds to the stored float32: 0.45
        for a stored 0.449999988. Rounded to float32 it is the stored value
        exactly, and it is what the composed model's reading of the format
        gives its time sampler.

        A model that was not read from a file, or whose file lacks the
        tensors (which the loading information reports as missing), holds the
        configuration's range.

        Raises:
            ValueError: If a scalar is not float32, as after
                ``model.to(torch.bfloat16)``: it may have been rounded. One
                rounded and cast back to float32 is not detected.
        """
        if not all(name in self._buffers for name in _RANGE):
            return None
        for name in _RANGE:
            dtype = getattr(self, name).dtype
            if dtype != torch.float32:
                raise ValueError(
                    f"{name} is {dtype}, not the torch.float32 the checkpoint "
                    "stores: the range may have been rounded; read it before "
                    "casting the model"
                )
        low, high = float(self.sampling_eps_min), float(self.sampling_eps_max)
        return shortest_decimal(low), shortest_decimal(high)


class SEDD(DDiTBody):
    """SEDD's DDiT (Lou et al., 2024) with the parameter names of
    ``louaaron/sedd-small``, which have no prefix, and DLMKit's configuration
    for it (:class:`SEDDConfig`, ``model_type`` ``"sedd"``).

    The published repository has no ``config.json`` that transformers reads:
    :func:`~dlmkit.models.ddit._plain_conversion.convert_sedd_checkpoint`
    reads it once, and ``save_pretrained`` then writes a model that
    ``from_pretrained`` reads back, under the same parameter names.

    ``timestep`` is the total noise, ``[B]``. The logits are the raw output
    of the last layer. The publisher's network also subtracts
    ``log(expm1(noise)) + log(V - 1)`` and sets the entry of each input token
    to 0; here that belongs to the method
    (``LogScoreParameterization(scale_by_noise=True)``).

    The stored rotary frequencies (``rotary_emb.inv_freq``) are carried as in
    :class:`MDLM`, but values that deviate from the formula are refused by
    ``from_pretrained``.

    The model does not generate (it has no ``generate``): sampling is a
    sampler's.
    """

    config_class = SEDDConfig
