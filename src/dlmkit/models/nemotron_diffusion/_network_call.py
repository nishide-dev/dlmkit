"""The network call of the Nemotron-Labs-Diffusion network (private).

The capabilities and ``forward``. The class that takes them gives its
backbone and its output layer through ``_backbone_module`` and
``_output_layer``, so that the modules stay real attributes under one name
each (PEFT's adapters do not train a module reached under a second name).

The published models are Ministral 3 networks whose diffusion mode attends
bidirectionally, so the port runs transformers' own ``Ministral3Model`` with
``config.is_causal = False`` and adds the output layer (untied, as published;
tied to the input embedding when ``config.tie_word_embeddings`` is set, as in
transformers' ``Ministral3ForCausalLM``):

- the output at position ``i`` is the prediction for position ``i`` (no
  shift), as in the publishers' diffusion mode;
- without a mask, attention is bidirectional over the whole sequence: the
  publishers' diffusion-mode call on a sequence without a cache;
- a structured mask ``[B, 1, L, L]`` (True where the query may attend to the
  key) is given to the attention as an additive bias, with the positions
  ``0 .. L - 1`` unless ``position_ids`` are given; it needs the SDPA or
  eager attention. Two structures are given with transformers' own
  mechanisms instead, unless a sliding window or chunked attention is
  configured, under which no mask would let the backbone restrict attention
  by itself, or, for more than one query position, the configuration is
  causal by itself (``config.is_causal`` true; the port defines it as False,
  and its configuration refuses True), under which no mask would attend
  causally (``structured_backbone_arguments``): a structure that allows
  every key in every row is given as no mask (the bidirectional call), and
  a causal one, over more than one position with consecutive positions, as
  no mask with transformers' per-call ``is_causal=True``. A causal prefix
  followed by a block that attends to every position is what the
  publishers' block decoding computes with a cache of the prefix;
- ``position_ids`` from the caller are used as given;
- a padding mask ``[B, L]`` hides the padded keys, and the positions are
  counted from each row's first valid token, so that a left-padded row gives
  the outputs of the sequence alone. The publishers' diffusion mode ignores
  padding masks, so there is no reference for padded inputs;
- with a transformers ``DynamicCache`` holding the keys and values of ``p``
  earlier positions (``cache``), the call on the next ``q`` positions passes
  it to the backbone, whose attention appends theirs and attends to all
  ``p + q``: the mask is then ``[B, 1, q, p + q]`` (given as above: no mask
  when it allows every key, ``is_causal=True`` when its rows are causal,
  otherwise the additive bias) or ``[B, p + q]``, and the positions default
  to ``p .. p + q - 1``. Taken only under the rotary embeddings ``"default"`` and
  ``"yarn"`` (the published models use ``"yarn"``), whose frequencies the
  call does not change; the query scaling of Ministral 3 depends on the
  query's own position only, so it leaves the cached keys alone.

The autoregressive mode of the same weights is this network under a causal
attention structure (a causal ``attention_mask``), as the publishers switch the
attention of their one model. No code of the publishers is copied
(``docs/licensing.md``).
"""

from typing import Any

from torch import Tensor, nn
from transformers import Cache, PreTrainedModel
from transformers.models.ministral3.modeling_ministral3 import Ministral3Model

from dlmkit.models._layers import (
    checked_attention_mask,
    checked_position_ids,
    structured_backbone_arguments,
)
from dlmkit.models._network import NetworkOutput, check_inputs
from dlmkit.models._prefix_cache import (
    call_backbone,
    check_cache_rope,
    network_prefix_length,
    takes_cache_rope,
)


class NemotronDiffusionNetworkCall(PreTrainedModel):
    """The network call of a Nemotron-Labs-Diffusion network (a mixin of the
    network class, before :class:`~dlmkit.models.DiffusionNetwork` in its
    bases).

    The network class gives its backbone and output layer through the two
    methods below, and also states ``capabilities`` and ``forward`` on itself
    (``capabilities = NemotronDiffusionNetworkCall.capabilities``, and the
    same for ``forward``): the capabilities are read from the class that
    declares them for its own ``forward``, and a subclass that overrides
    ``forward`` is told which class declared them.
    """

    def _backbone_module(self) -> Ministral3Model:
        """The network's transformers ``Ministral3Model``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not give its backbone module"
        )

    def _output_layer(self) -> nn.Linear:
        """The network's output layer."""
        raise NotImplementedError(
            f"{type(self).__name__} does not give its output layer"
        )

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Structured masks, position ids and a time per position (accepted
        and ignored: the time is not read); also the cache of a clean prefix
        under the rotary embeddings ``"default"`` and ``"yarn"`` (the module
        docstring). Defined on this class with ``forward``, so a subclass
        that overrides ``forward`` has none unless it redeclares them."""
        names = ("attention_structure", "position_ids", "positionwise_time")
        if takes_cache_rope(self.config):
            return (*names, "prefix_cache")
        return names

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
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``; the
        output at position ``i`` is the prediction for position ``i``.

        Args:
            input_ids: The tokens.
            timestep: Not read (the network has no time input).
            attention_mask: Either a padding mask ``[B, L]``, true at valid
                positions, or a structured mask ``[B, 1, L, L]``, true where
                the query may attend to the key; boolean, or integer or
                floating point with the values 0 and 1 only (a boolean mask
                skips the scan of its values, the form to prefer for a
                structured mask reused across many calls). A structured mask
                needs the SDPA or eager attention, and every query row must
                allow at least one key (itself, for instance): the output of
                a row that allows none is undefined, as with transformers'
                own additive masks.
            latents: Not accepted (the network reads tokens).
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers of at least 0 (the query scaling of Ministral 3 takes
                their log), used as given (also with padding, where they replace
                the count from each row's first valid token). ``None`` keeps
                the network's own positions (``p .. p + L - 1`` after ``p``
                cached positions).
            cache: Under the rotary embeddings ``"default"`` and ``"yarn"``
                only: a transformers ``DynamicCache`` holding the keys and
                values of ``p`` earlier positions in every layer (one per
                layer when ``p > 0``; an empty one to start). Each layer
                appends those of the ``L`` positions given and attends to all
                ``p + L``; the mask is then ``[B, p + L]`` or ``[B, 1, L, p +
                L]``. The cache keeps what was appended
                (:meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` cuts it back).

        Raises:
            ValueError: If ``latents`` is given, ``input_ids`` is missing, the
                mask has another shape or other values, a structured mask
                is given to another attention implementation, or the position
                ids have another shape or dtype; or, with a ``cache``, the
                rotary embedding is another, or the cache holds positions in
                another number of layers than the network's, or in layers of
                different lengths.
            TypeError: If ``cache`` is not a ``DynamicCache``.
            IncompatibleComponentsError: If a ``cache`` is given in training
                mode with gradients enabled while gradient checkpointing is
                on: transformers would run the checkpointed layers without
                it.
        """
        del timestep
        tokens = check_inputs(self, input_ids, latents)
        past = 0
        if cache is not None:
            check_cache_rope(self.config, type(self).__name__)
            past = network_prefix_length(
                cache, self.config.num_hidden_layers, type(self).__name__
            )
        mask = checked_attention_mask(attention_mask, tokens.shape, past)
        positions = checked_position_ids(position_ids, tokens.shape)
        if positions is not None and bool((positions < 0).any()):
            # Ministral 3's query scaling takes the log of the position, which
            # is not defined below 0.
            raise ValueError("position_ids must be at least 0 for this network")
        arguments: dict[str, Any] = {"attention_mask": mask}
        if mask is not None and mask.dim() == 4:
            arguments = structured_backbone_arguments(self, mask, positions, past)
        elif mask is not None and bool(mask.all()):
            arguments = {"attention_mask": None}
        elif mask is not None and positions is None and cache is None:
            # Valid tokens count 0, 1, ... from the row's first valid token,
            # as if the padding were absent; padding counts 0.
            positions = (mask.long().cumsum(-1) - 1).clamp(min=0)
        hidden = call_backbone(
            self._backbone_module(),
            cache,
            input_ids=tokens,
            position_ids=positions,
            # The field below is read whatever config.return_dict says.
            return_dict=True,
            **arguments,
        ).last_hidden_state
        return NetworkOutput(logits=self._output_layer()(hidden))
