"""The network call of the Nemotron-Labs-Diffusion networks (private).

The capabilities and ``forward`` of
:class:`~dlmkit.models.NemotronDiffusionModel`, unchanged but for how they
reach the backbone and the output layer, so that network classes that hold
them under other names (``model`` and ``lm_head``, or the publishers'
``encoder`` and ``diffusion_head``) share one copy of the computation. Each
class gives its own modules through ``_backbone_module`` and
``_output_layer``, so that the modules stay real attributes under one name
each (PEFT's adapters do not train a module reached under a second name).
The masks the call takes are listed in the module docstring of
``dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion``.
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
                L]``. The cache keeps what was appended (the model's
                ``predict`` cuts it back).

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
