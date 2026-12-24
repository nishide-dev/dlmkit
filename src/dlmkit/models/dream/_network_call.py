"""The network call of the Dream networks (private).

The capabilities, ``forward`` and the cached call of
:class:`~dlmkit.models.DreamModel`, unchanged, so that the Dream network
classes share one copy of the computation. The class
that takes them holds transformers' ``Qwen2Model`` as ``model`` and the
output layer as ``lm_head``, and a configuration with Dream's fields
(``shift_logits`` among them). The conventions the call follows are listed in
the module docstring of ``dlmkit.models.dream.modeling_dream``. The call reads
the backbone's output by name, so it asks for one (``return_dict=True``)
whatever the configuration's ``return_dict`` says.
"""

from typing import Any

import torch
from torch import Tensor, nn
from transformers import Cache, PreTrainedModel
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

from dlmkit.models._layers import (
    checked_position_ids,
    network_mask,
    structured_attention_bias,
    structured_backbone_arguments,
)
from dlmkit.models._network import NetworkOutput, check_inputs
from dlmkit.models._prefix_cache import (
    call_backbone,
    check_cache_rope,
    network_prefix_length,
    takes_cache_rope,
)


class DreamNetworkCall(PreTrainedModel):
    """The network call of a Dream network (a mixin of the network class,
    before :class:`~dlmkit.models.DiffusionNetwork` in its bases).

    The network class also states ``capabilities`` and ``forward`` on itself
    (``capabilities = DreamNetworkCall.capabilities``, and the same for
    ``forward``): the capabilities are read from the class that declares them
    for its own ``forward``, and a subclass that overrides ``forward`` is told
    which class declared them.
    """

    model: Qwen2Model
    lm_head: nn.Linear

    @property
    def capabilities(self) -> tuple[str, ...]:
        """A time per position (accepted and ignored: the time is not read);
        structured masks and position ids too when ``config.shift_logits`` is
        off, and then also the cache of a clean prefix under the rotary
        embeddings ``"default"`` and ``"yarn"`` (the module docstring).
        Defined on this class with ``forward``, so a subclass that overrides
        ``forward`` has none unless it redeclares them."""
        if self.config.shift_logits:
            return ("positionwise_time",)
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
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``,
        shifted to their positions when ``config.shift_logits``.

        Args:
            input_ids: The tokens.
            timestep: Not read (the network has no time input).
            attention_mask: Either a padding mask ``[B, L]``, true (or 1) at
                valid positions; or, without ``config.shift_logits``, a
                structured mask ``[B, 1, L, L]``, true (or 1) where the query
                may attend to the key, applied as given. Every query must
                allow at least one key: the model's ``predict`` builds the
                mask from the state's structure and validity mask and adds
                each query's own key; in a direct call, the output of a row
                that allows none is unspecified (it is not refused). A
                ``[B, L]`` mask is converted to booleans without a check of
                its shape or values; a mask of another number of dimensions
                is checked as a structured one. A structured
                mask needs the SDPA or eager attention.
            latents: Not accepted (the network reads tokens).
            position_ids: Without ``config.shift_logits``, the positions to
                encode, ``[B, L]`` or ``[1, L]`` integers, used as given (also
                with padding). ``None`` keeps the network's own positions
                (``p .. p + L - 1`` after ``p`` cached positions).
            cache: Without ``config.shift_logits`` and under the rotary
                embeddings ``"default"`` and ``"yarn"`` only: a transformers
                ``DynamicCache`` holding the keys and values of ``p`` earlier
                positions in every layer (one per layer when ``p > 0``; an
                empty one to start). Each layer appends those of the ``L``
                positions given and attends to all ``p + L``; the mask is
                then ``[B, p + L]`` or ``[B, 1, L, p + L]``, checked. The
                cache keeps what was appended (the model's ``predict`` cuts
                it back).

        Raises:
            ValueError: If ``latents`` is given, ``input_ids`` is missing, a
                mask that is not 2-dimensional is not ``[B, 1, L, L]`` or
                holds other values than 0 and 1, the position ids have
                another shape or dtype, a structured mask or position ids are given with
                ``config.shift_logits``, or a structured mask is given to
                another attention implementation than SDPA or eager; or, with
                a ``cache``, ``config.shift_logits`` is set, the rotary
                embedding is another, or the cache holds positions in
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
        shift = self.config.shift_logits
        if cache is not None:
            return self._run_cached(tokens, attention_mask, position_ids, cache)
        mask = network_mask(attention_mask, tokens.shape)
        positions = checked_position_ids(position_ids, tokens.shape)
        structured = mask is not None and mask.dim() == 4
        if shift and (structured or positions is not None):
            raise ValueError(
                "DreamModel with config.shift_logits takes neither a structured "
                "attention_mask nor position_ids: the output at a position is "
                "the network's output at the position before it, which a "
                "structure or positions given for each position do not "
                "describe; set config.shift_logits = False to use them"
            )
        if structured:
            hidden = self.model(
                input_ids=tokens,
                position_ids=positions,
                return_dict=True,
                **structured_backbone_arguments(self, mask, positions),
            ).last_hidden_state
            return NetworkOutput(logits=self.lm_head(hidden))
        valid = mask
        mask = None
        # The positions that keep their own output when shifting: each row's
        # first valid position and the padding before it.
        own = torch.zeros_like(tokens, dtype=torch.bool)
        own[:, 0] = True
        if valid is not None and not bool(valid.all()):
            own = valid.long().cumsum(-1) <= 1
            if positions is None:
                # Valid tokens count 0, 1, ... from the row's first valid
                # token; padding gets position 1 (values fixed by agreement
                # with the published routine, whose padded rows the
                # references cover).
                positions = torch.where(valid, valid.long().cumsum(-1) - 1, 1)
            # A query attends to a key when both are valid.
            mask = (valid.unsqueeze(-1) & valid.unsqueeze(-2)).unsqueeze(1)
            if self.config._attn_implementation == "eager":
                # Eager attention adds a 4-dimensional mask to the scores, so
                # booleans would hide no key: give it the additive bias of a
                # structured mask, with each padded query allowed its own key
                # so that no row is empty (a float64 bias becomes -inf in its
                # float32 softmax, and an empty row would give NaN). SDPA keeps
                # the booleans, which the publishers' routine passes.
                diagonal = torch.eye(
                    mask.shape[-1], dtype=torch.bool, device=mask.device
                )
                mask = structured_attention_bias(self, mask | diagonal)
        hidden = self.model(
            input_ids=tokens,
            attention_mask=mask,
            position_ids=positions,
            return_dict=True,
        ).last_hidden_state
        logits = self.lm_head(hidden)
        if shift:
            # Position i takes the output at i - 1, but for ``own``.
            logits = torch.where(own.unsqueeze(-1), logits, logits.roll(1, dims=1))
        return NetworkOutput(logits=logits)

    def _run_cached(
        self,
        tokens: Tensor,
        attention_mask: Tensor | None,
        position_ids: Tensor | None,
        cache: Cache,
    ) -> NetworkOutput:
        """The call after the positions ``cache`` holds (see ``forward``)."""
        if self.config.shift_logits:
            raise ValueError(
                "DreamModel with config.shift_logits does not take a cache: the "
                "output at the first position after the cache would be the "
                "network's output at the cached position before it; set "
                "config.shift_logits = False to use one"
            )
        check_cache_rope(self.config, type(self).__name__)
        past = network_prefix_length(
            cache, self.config.num_hidden_layers, type(self).__name__
        )
        mask = network_mask(attention_mask, tokens.shape, past)
        positions = checked_position_ids(position_ids, tokens.shape)
        arguments: dict[str, Any] = {"attention_mask": mask}
        if mask is not None and mask.dim() == 4:
            arguments = structured_backbone_arguments(self, mask, positions, past)
        elif mask is not None and bool(mask.all()):
            arguments = {"attention_mask": None}
        hidden = call_backbone(
            self.model,
            cache,
            input_ids=tokens,
            position_ids=positions,
            return_dict=True,
            **arguments,
        ).last_hidden_state
        return NetworkOutput(logits=self.lm_head(hidden))
