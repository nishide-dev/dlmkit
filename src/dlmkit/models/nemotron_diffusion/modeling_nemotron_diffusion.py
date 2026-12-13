"""DLMKit's port of the Nemotron-Labs-Diffusion network.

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
  causal by itself (``config.is_causal`` true; the port defines it as False
  and does not support another value), under which no mask would attend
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

The autoregressive mode of the same weights is transformers'
``Ministral3ForCausalLM`` (:func:`dlmkit.models.load_published_causal_lm`).
The published checkpoint names the backbone ``encoder`` and the output layer
``diffusion_head``; they are renamed on loading (``NEMOTRON_DIFFUSION_KEY_MAPPING``
of the published format, ``dlmkit.models.nemotron_diffusion.published``). No
code of the publishers is copied (``docs/licensing.md``).
"""

from typing import Any, ClassVar

from torch import Tensor, nn
from transformers import Cache
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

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
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronDiffusionConfig,
)
from dlmkit.types import DiffusionState


class NemotronDiffusionModel(OwnNamesOnSave, Ministral3PreTrainedModel):
    """DLMKit's port of the Nemotron-Labs-Diffusion network, a
    ``PreTrainedModel`` with the network call of
    :class:`~dlmkit.models.DiffusionNetwork`.

    It holds transformers' ``Ministral3Model`` (``model``) and an output
    layer (``lm_head``, untied unless ``config.tie_word_embeddings``): the
    names of transformers'
    ``Ministral3ForCausalLM``, which reads the same weights as the
    autoregressive mode. The network is not conditioned on time:
    ``timestep`` is accepted, as by every network, and not read. Attention is
    computed by transformers' implementation chosen at loading
    (``attn_implementation``, SDPA by default); the agreement with the
    published network was established with SDPA. The module docstring lists
    the masks the network takes.

    A structure given as transformers' per-call ``is_causal`` sets the
    configuration's ``is_causal`` for the duration of the call: do not call
    the network again, from another thread or from inside the call (a hook,
    a callback), while it runs, and do not share its configuration object
    with another network that is called meanwhile.
    """

    config_class = NemotronDiffusionConfig
    main_input_name = "input_ids"
    # Tied when config.tie_word_embeddings is set (False by default and in
    # every published checkpoint), as in transformers' causal language models.
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}  # noqa: RUF012 - transformers reads and replaces it

    reads_tokens = True
    reads_time = False
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[dict[str, str]] = {}

    def __init__(self, config: NemotronDiffusionConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = Ministral3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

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

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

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
            self.model, cache, input_ids=tokens, position_ids=positions, **arguments
        ).last_hidden_state
        return NetworkOutput(logits=self.lm_head(hidden))
