"""The Nemotron-Labs-Diffusion network under the publishers' parameter names
(private).

The modules are named as in the published checkpoint, so that
the checkpoint is read and written without a renaming: the backbone ``encoder``
(transformers' ``Ministral3Model``, whose inner names are the publishers'
already) and the output layer ``diffusion_head``. Only the names are the
publishers'; the code is DLMKit's own.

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

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor, nn
from transformers import Cache
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit.functional._stopping import eos_ids
from dlmkit.models._generate import DiffusionGenerateOutput, generate_with_defaults
from dlmkit.models._layers import (
    checked_attention_mask,
    checked_position_ids,
    structured_backbone_arguments,
)
from dlmkit.models._network import (
    DiffusionModelOutput,
    DiffusionPreTrainedModel,
    check_inputs,
)
from dlmkit.models._prefix_cache import (
    call_backbone,
    check_cache_rope,
    network_prefix_length,
    takes_cache_rope,
)
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronLabsDiffusionConfig,
)

if TYPE_CHECKING:
    from dlmkit.methods import DiffusionMethod
    from dlmkit.samplers import NemotronDiffusionSampler


class NemotronLabsDiffusionModel(
    DiffusionPreTrainedModel,
    Ministral3PreTrainedModel,
):
    """The Nemotron-Labs-Diffusion network with the publishers' parameter
    names and configuration (:class:`NemotronLabsDiffusionConfig`,
    ``model_type`` ``"nemotron_labs_diffusion"``).

    The published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The network is
    not conditioned on time (``timestep`` is accepted and not read); it takes
    a structured attention mask, position ids and, under the rotary
    embeddings ``"default"`` and ``"yarn"``, the cache of a clean prefix. A
    causal structure sets the configuration's ``is_causal`` for the
    duration of the call, so the network and its configuration object must
    not be used by another call meanwhile.

    With ``config.tie_word_embeddings`` (False by default),
    ``diffusion_head`` and ``encoder.embed_tokens`` are built with one
    tensor. Loading follows transformers: a checkpoint that holds
    both tensors with different values keeps them separate, with a warning,
    although the flag is set.

    The network refuses, when it is built, a configuration that
    :meth:`NemotronLabsDiffusionConfig.check` refuses (one changed after it
    was built).

    The class declares its default method and sampler
    (:meth:`default_method`, :meth:`default_sampler`), which
    :meth:`generate`, the samplers and the evaluation use. ``generate`` is not
    transformers': ``can_generate()`` is false, and no generation configuration
    is read or saved.
    """

    config_class = NemotronLabsDiffusionConfig
    base_model_prefix = "encoder"
    _tied_weights_keys = {  # noqa: RUF012 - transformers reads and replaces it
        "diffusion_head.weight": "encoder.embed_tokens.weight"
    }

    # The initialisation of the published network's family, not
    # DiffusionPreTrainedModel's rule of the layers' reset_parameters.
    _init_weights = Ministral3PreTrainedModel._init_weights

    reads_time = False

    def __init__(self, config: NemotronLabsDiffusionConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.encoder = Ministral3Model(config)
        self.diffusion_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        self.post_init()

    # transformers looks for the embeddings under its own names (``model``
    # and ``lm_head``), so they are given here.
    def get_input_embeddings(self) -> nn.Module:
        return self.encoder.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.encoder.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.diffusion_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.diffusion_head = new_embeddings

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

    def default_method(self) -> "DiffusionMethod":
        """:func:`~dlmkit.methods.nemotron_diffusion_method` with the mask token
        of this model's configuration: what :meth:`generate`, DLMKit's samplers
        and evaluation use without ``method=``. The class gives it; the
        checkpoint is not asked how it was trained."""
        from dlmkit.methods import nemotron_diffusion_method

        return nemotron_diffusion_method(mask_token_id=self.config.mask_token_id)

    def default_sampler(
        self,
        *,
        block_length: int | None = None,
        threshold: float | Literal[False] | None = None,
        temperature: float | None = None,
        eos_token_id: int | Sequence[int] | None = None,
        pad_token_id: int | None = None,
        use_cache: bool | None = None,
    ) -> "NemotronDiffusionSampler":
        """:func:`~dlmkit.methods.nemotron_diffusion_sampler` with the
        end-of-sequence id of this model's configuration, and with the settings
        of :meth:`generate` that are given in the place of its own: what
        ``generate`` uses, and what evaluation uses without ``sampler=``. A
        configuration without an end-of-sequence id gives a sampler without the
        rule."""
        from dlmkit.methods import nemotron_diffusion_sampler
        from dlmkit.samplers import NemotronDiffusionSampler

        preset = nemotron_diffusion_sampler()
        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id
        if pad_token_id is None and eos_token_id is not None:
            pad_token_id = eos_ids(eos_token_id)[0]
        if threshold is None:
            threshold = preset.threshold
        elif threshold is False:
            threshold = None  # the sampler's value for revealing by count
        return NemotronDiffusionSampler(
            preset.block_length if block_length is None else block_length,
            threshold=threshold,
            temperature=preset.temperature if temperature is None else temperature,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            use_cache=preset.use_cache if use_cache is None else use_cache,
        )

    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        max_new_tokens: int,
        generator: torch.Generator | None = None,
        return_dict_in_generate: bool = False,
        block_length: int | None = None,
        threshold: float | Literal[False] | None = None,
        temperature: float | None = None,
        eos_token_id: int | Sequence[int] | None = None,
        pad_token_id: int | None = None,
        use_cache: bool | None = None,
    ) -> Tensor | DiffusionGenerateOutput:
        """Generate at most ``max_new_tokens`` tokens after each prompt, with
        :meth:`default_method` and :meth:`default_sampler`: the result is that
        of ``sampler.sample(model, ...)`` with these two, cut where the longest
        row ends. For another method or sampler, call the sampler.

        A setting left at ``None`` has the value of
        :func:`~dlmkit.methods.nemotron_diffusion_sampler`, which is that of the
        publishers' example call (blocks of 32, a threshold of 0.9), not the
        default of their routine; the end-of-sequence id is the configuration's.
        A row ends one past its first generated end-of-sequence token, unless a
        mask token is left before it: such a row has the full length.

        This is neither the publishers' ``generate`` nor transformers': their
        other arguments (``causal_context``, ``max_thinking_tokens``;
        ``generation_config``, ``logits_processor``, ``streamer``, ...) are a
        ``TypeError``.

        Args:
            input_ids: The prompts, ``[B, P]``, all of one length.
            attention_mask: ``[B, P]``. Accepted when it marks no padding, which
                the sampler does not take.
            max_new_tokens: The most positions to generate in every row, a whole
                number of blocks.
            generator: The generator every random number is drawn from, on the
                model's device; ``None`` draws from torch's default one. At
                temperature 0 nothing is drawn.
            return_dict_in_generate: Return the counts beside the tokens.
            block_length: Positions per block, and the most calls on a block.
            threshold: The confidence below which a call's reveals after its
                first are dropped. ``False`` is without: a call then reveals by
                count. ``None`` is the default, 0.9, not the ``None`` of
                :class:`~dlmkit.samplers.NemotronDiffusionSampler`, which is
                without.
            temperature: The temperature of the draws; 0, the default, takes the
                argmax.
            eos_token_id: The end-of-sequence id, or several, any of which ends
                a row. ``None`` is the configuration's (2 in the published Base
                models, 11 in the Instruct ones); without one there either, no
                row ends early. For no rule with a configuration that has one,
                call the sampler.
            pad_token_id: The id written after the end of a row that is shorter
                than the longest one; by default the first end-of-sequence id.
            use_cache: Cache the clean prefix between the calls, as by default.
                It needs the rotary embedding ``"default"`` or ``"yarn"``.

        Returns:
            The prompts and the generated tokens, as wide as the longest row
            (at most ``P + max_new_tokens``); with ``return_dict_in_generate``,
            a ``ModelOutput`` with them as ``sequences``, the number of model
            calls ``nfe`` (the call on the prompt included), ``lengths``, where
            each row ends (the prompt included; ``None`` without an
            end-of-sequence id), and ``num_masked`` per row.

        Raises:
            TypeError: If the class of the model overrides ``forward`` without
                declaring the defaults again, or declares none.
            TypeError, ValueError, IncompatibleComponentsError: For invalid
                arguments, padding, or a cache that the network does not take,
                as :class:`~dlmkit.samplers.NemotronDiffusionSampler` and its
                ``sample``; all before any random draw or model call.
        """
        return generate_with_defaults(
            self,
            input_ids,
            attention_mask,
            max_new_tokens=max_new_tokens,
            generator=generator,
            return_dict_in_generate=return_dict_in_generate,
            settings={
                "block_length": block_length,
                "threshold": threshold,
                "temperature": temperature,
                "eos_token_id": eos_token_id,
                "pad_token_id": pad_token_id,
                "use_cache": use_cache,
            },
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
    ) -> DiffusionModelOutput:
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
            self.encoder,
            cache,
            input_ids=tokens,
            position_ids=positions,
            # The field below is read whatever config.return_dict says.
            return_dict=True,
            **arguments,
        ).last_hidden_state
        return DiffusionModelOutput(logits=self.diffusion_head(hidden))
