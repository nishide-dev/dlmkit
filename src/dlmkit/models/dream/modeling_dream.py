"""The Dream network under the publishers' configuration (private).

The network call (the capabilities, ``forward`` and the cached call) is
:class:`DreamNetworkCall`. The class that takes it holds transformers'
``Qwen2Model`` as ``model`` and the output layer as
``lm_head``, and a configuration with Dream's fields (``shift_logits`` among
them). The call reads the backbone's output by name, so it asks for one
(``return_dict=True``) whatever the configuration's ``return_dict`` says.

Dream keeps the architecture of Qwen2.5 and attends bidirectionally, so the
port runs transformers' own ``Qwen2Model`` with ``config.is_causal = False``
and adds the output layer and the conventions of the published network:

- the published network's output at position ``i`` is its prediction for
  position ``i + 1``; with ``config.shift_logits`` the port shifts it so that
  position ``i`` holds the prediction for ``i``. Each row's first valid
  position keeps the network's own output there: position 0 without
  padding, as in the publishers' generation routine, and the first token
  after left padding, whose shifted output would otherwise come from a
  padded query that attends to nothing. The publishers' routine shifts
  every row by one physical position; the two agree wherever their routine
  reads the output (positions after the prompt), and the exactness tests
  compare the unshifted output. The padding the shift is meant for is
  contiguous: left padding (a prefix of invalid positions) or right padding
  (a suffix). After at least one valid position, if an invalid position
  is followed by a valid position, that valid position takes its output
  from the invalid position's hidden state. In small random models, this
  output changed when only the invalid token changed under both SDPA and
  eager attention; it is not a meaningful prediction and may differ between
  the two implementations. The first valid position after left padding
  instead keeps its own output;
- for a batch with padding, the attention mask is the ``[B, 1, L, L]``
  boolean mask of pairs of valid positions and the positions are counted
  from each row's first valid token (padded positions get position 1),
  which is what the publishers' generation routine passes to their network.
  Under eager attention, which adds a 4-dimensional mask to the scores, the
  same pairs are given as an additive bias, each padded query allowed its
  own key; at the valid positions of rows padded at either end the outputs
  then agree with SDPA's. Without padding, no mask and the default
  positions ``0 .. L - 1``.

Beyond the published network's call, the port takes a structured attention
mask and position ids (the capabilities ``"attention_structure"`` and
``"position_ids"``) when ``config.shift_logits`` is off, and declares them
only then. With the shift, the output at position ``i`` is the network's
output at the position before it in the sequence, which attends as row
``i - 1`` of a structure allows and encodes the position of ``i - 1``: a
structure or positions given for each position would not describe the
inputs the output at that position depends on (under the two-stream layout
of block diffusion, the first position of each block would be predicted by
the last query of the block before, without the clean tokens of that
block), so the shifting call refuses them. The published weights were not
trained with structured masks or explicit position ids. Their behaviour and
output quality under these inputs have not been validated; training may be
needed for a particular use (and these inputs need the shift off). Without the
shift:

- a structured mask ``[B, 1, L, L]`` (True where the query may attend to the
  key) is given to transformers' attention as an additive bias (0 where
  allowed, the most negative value of the parameters' dtype elsewhere), as by
  the Nemotron-Labs-Diffusion port, with the same two exceptions, unless
  sliding-window layers are configured or, for more than one query
  position, the configuration is causal by itself (``config.is_causal``
  true; the port defines it as False, and its configuration refuses True):
  no mask for a structure that allows
  every key in every row, and no mask with transformers' per-call
  ``is_causal=True`` for a causal one over more than one position with
  consecutive positions (``structured_backbone_arguments``); it needs the
  SDPA or eager attention. The positions are ``0 .. L - 1`` unless ``position_ids``
  are given;
- ``position_ids`` are used as given, also with a padding mask, where they
  replace the count from each row's first valid token;
- with a transformers ``DynamicCache`` holding the keys and values of ``p``
  earlier positions (``cache``), the call on the next ``q`` positions passes
  it to the backbone, whose attention appends theirs and attends to all
  ``p + q``: the mask is then ``[B, 1, q, p + q]`` (given as above) or
  ``[B, p + q]``, and the positions default to ``p .. p +
  q - 1``. Taken only under the rotary embeddings ``"default"`` (the
  published one) and ``"yarn"``, whose frequencies the call does not change.
  With the shift the cache is refused: the output at the first position
  after the cache would come from the cached position before it.

The published checkpoint has transformers' Qwen2 names (``model.layers.N...``,
``lm_head``), which are the port's: nothing is renamed. No code of the
publishers is copied (``docs/licensing.md``).
"""

from typing import Any

import torch
from torch import Tensor, nn
from transformers import Cache, PreTrainedModel
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel

from dlmkit.models._layers import (
    checked_position_ids,
    network_mask,
    structured_attention_bias,
    structured_backbone_arguments,
)
from dlmkit.models._network import DiffusionNetwork, NetworkOutput, check_inputs
from dlmkit.models._prefix_cache import (
    call_backbone,
    check_cache_rope,
    network_prefix_length,
    takes_cache_rope,
)
from dlmkit.models.dream.configuration_dream import DreamConfig


class DreamBackbone(Qwen2Model):
    """transformers' ``Qwen2Model`` that creates no cache of its own.

    The published ``config.json`` has ``use_cache: true``, which the
    configuration keeps. ``Qwen2Model`` would read it as its default and fill
    a new cache in every call without one, which nothing reads. A cache given
    by the caller is used as in ``Qwen2Model``."""

    def forward(self, *args: Any, use_cache: bool = False, **kwargs: Any) -> Any:
        return super().forward(*args, use_cache=use_cache, **kwargs)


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
                allow at least one key: :meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` builds the mask from
                the state's structure and validity mask and adds each
                query's own key; in a direct call, the output of a row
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
                cache keeps what was appended (:meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` cuts it back).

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


class DreamModel(DreamNetworkCall, DiffusionNetwork, Qwen2PreTrainedModel):
    """The Dream network with the publishers' parameter names and
    configuration (:class:`DreamConfig`, ``model_type`` ``"Dream"``).

    The published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The network is not
    conditioned on time (``timestep`` is accepted and not read); with
    ``config.shift_logits`` (the default) the output at a position is the
    prediction for that position; without it, the network takes a structured
    attention mask, position ids and the cache of a clean prefix. A causal
    structure sets the configuration's ``is_causal`` for the duration of the
    call, so the network and its configuration object must not be used by
    another call meanwhile.

    The network refuses, when it is built, a configuration that
    :meth:`DreamConfig.check` refuses (one changed after it was built). The
    model does not generate (it has no ``generate``): sampling is a
    sampler's.
    """

    config_class = DreamConfig
    # Tied only with config.tie_word_embeddings, which the configuration
    # refuses (False in every published checkpoint).
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}  # noqa: RUF012 - transformers reads and replaces it

    # The initialisation of the published network's family, not
    # DiffusionNetwork's rule of the layers' reset_parameters.
    _init_weights = Qwen2PreTrainedModel._init_weights

    reads_time = False

    def __init__(self, config: DreamConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        config._restore_derived()
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = DreamBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    # The call is shared with the other Dream network class; it is stated on
    # this class, which declares the capabilities for its own forward.
    capabilities = DreamNetworkCall.capabilities
    forward = DreamNetworkCall.forward
