"""transformers' own DiffusionGemma model with DLMKit's network call
(private).

DiffusionGemma is in transformers, so DLMKit has no model class of its own
under the publisher's names, and registers nothing: the checkpoint is loaded
with transformers' ``DiffusionGemmaForBlockDiffusion`` (directly, or through
``AutoModelForImageTextToText`` or ``AutoModelForMultimodalLM``;
``AutoModel`` gives the base model, without the output layer), and
:class:`DiffusionGemmaWrapper` holds the loaded object::

    upstream = DiffusionGemmaForBlockDiffusion.from_pretrained(checkpoint)
    model = diffusion_gemma_method().bind(DiffusionGemmaWrapper(upstream))
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar

import torch
from torch import nn
from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
)
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaDecoderModel,
    DiffusionGemmaEncoderTextModel,
    DiffusionGemmaForBlockDiffusion,
)

from dlmkit.models.diffusion_gemma._network_call import (
    DiffusionGemmaNetworkCall,
    _text,
)
from dlmkit.models.diffusion_gemma.configuration_diffusion_gemma import (
    _refuse_a_non_causal_encoder,
)
from dlmkit.types import DiffusionState


class DiffusionGemmaWrapper(DiffusionGemmaNetworkCall):
    """transformers' ``DiffusionGemmaForBlockDiffusion`` (``upstream``, the
    only child) with the declarations and the network call that DLMKit's
    methods and samplers use, for text and for inference.

    The call is the one of :class:`~dlmkit.models.DiffusionGemmaModel`, run
    on the upstream object's text encoder, decoder and output layer: the same
    one accepted state, cache (``new_cache()``), window, self-conditioning
    input, output and errors (the module docstring of
    ``dlmkit.models.diffusion_gemma.modeling_diffusion_gemma``). It does not
    go through the upstream object's ``forward``.

    The upstream object is not changed: it keeps its ``forward``,
    ``generate``, ``save_pretrained``, names and configuration, and is what
    to load, save, and put adapters on. The wrapper is an ``nn.Module``, not
    a ``PreTrainedModel``: it has no weights and no configuration of its own,
    and a second ``from_pretrained`` and ``save_pretrained`` would read and
    write the same weights under other names. Its ``state_dict`` is the
    upstream object's under ``upstream.``.

    Bind the wrapper, not the upstream object. ``bind`` accepts the bare
    object, and a ``PeftModel`` around it, for a method whose objective
    requires nothing; the network's one state is then refused at
    ``predict``, and the sampler refuses at its start, before the model
    runs. A state of tokens and times alone, which the wrapper refuses, is
    not refused there: it runs the upstream object's own ``forward``.

    What differs from the composed network:

    - The vision tower and its projection stay loaded (transformers' class
      always builds them), and the text call does not use them.
    - ``layer_scalar``, a buffer of every encoder and decoder layer, is
      stored apart for the two. transformers' initialisation sets only the
      decoder's, so when a checkpoint has none for the encoder,
      transformers reports them among the missing keys and their values are
      undefined. The wrapper cannot see that and does not repair it: check
      the missing keys (``from_pretrained(..., output_loading_info=True)``)
      of a checkpoint of unknown origin.

    Args:
        upstream: The loaded model. Not a ``PeftModel`` around it: PEFT puts
            its adapters into the model it is given, so wrap that model.

    Raises:
        TypeError: If ``upstream`` is not a
            ``DiffusionGemmaForBlockDiffusion``.
        ValueError: If its text configuration makes the encoder
            bidirectional, which transformers allows: the clean prefix is
            read causally. A value assigned later is not checked.
    """

    reads_tokens: bool = True
    reads_time: bool = True
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[Mapping[str, str]] = MappingProxyType({})

    upstream: DiffusionGemmaForBlockDiffusion

    def __init__(self, upstream: DiffusionGemmaForBlockDiffusion) -> None:
        super().__init__()
        name = type(self).__name__
        if not isinstance(upstream, DiffusionGemmaForBlockDiffusion):
            raise TypeError(
                f"{name} takes transformers' DiffusionGemmaForBlockDiffusion (the "
                "model with the output layer, without a wrapper around it), got "
                f"{type(upstream).__module__}.{type(upstream).__qualname__}"
            )
        _refuse_a_non_causal_encoder(_text(upstream.config), name)
        self.upstream = upstream
        # The mode of the model inside, on this object alone: a new module
        # starts in training mode, a loaded model in evaluation mode.
        self.training = upstream.training

    # The call is shared with the composed network; it is stated on this
    # class, which declares the capabilities for its own forward.
    cache_layer_types = DiffusionGemmaNetworkCall.cache_layer_types
    capabilities = DiffusionGemmaNetworkCall.capabilities
    new_cache = DiffusionGemmaNetworkCall.new_cache
    forward = DiffusionGemmaNetworkCall.forward

    # What the call reads. Properties, so that the modules keep one name
    # each in the module tree, the upstream object's. The mixin annotates
    # them as attributes, which the composed network assigns; here they are
    # only read, and ty reports a read-only override of each.

    @property
    def encoder(self) -> DiffusionGemmaEncoderTextModel:  # ty: ignore[incompatible-property-override]
        """The upstream object's text encoder."""
        return self.upstream.model.encoder.language_model

    @property
    def decoder(self) -> DiffusionGemmaDecoderModel:  # ty: ignore[incompatible-property-override]
        """The upstream object's decoder."""
        return self.upstream.model.decoder

    @property
    def lm_head(self) -> nn.Linear:  # ty: ignore[incompatible-property-override]
        """The upstream object's output layer."""
        return self.upstream.lm_head

    @property
    def config(self) -> DiffusionGemmaConfig:  # ty: ignore[incompatible-property-override]
        """The upstream object's configuration."""
        return self.upstream.config

    @property
    def dtype(self) -> torch.dtype:  # ty: ignore[incompatible-property-override]
        """The upstream object's dtype."""
        return self.upstream.dtype

    @property
    def vocab_size(self) -> int:
        """The size of the vocabulary, compared with the process's."""
        return _text(self.config).vocab_size

    def get_input_embeddings(self) -> nn.Module:
        """The decoder's token embedding (the encoder's, when tied), in whose
        dtype the sampler feeds back its estimates."""
        return self.decoder.embed_tokens
