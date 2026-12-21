"""DLMKit's port of the DiffusionGemma network (text only).

DiffusionGemma is an encoder and a decoder that share their weights: the
encoder reads the clean tokens causally and leaves only their keys and
values, in a cache, to the decoder, which reads that cache and the canvas
(the tokens being denoised) bidirectionally. The port holds transformers'
own ``DiffusionGemmaEncoderTextModel`` (``encoder``) and
``DiffusionGemmaDecoderModel`` (``decoder``) and the output layer
(``lm_head``), and calls them as transformers' generation does, on
transformers' own cache and with the masks of transformers' own builders.
It adds only the routing of the positions and the checks of the state and
of the cache; the numerical details are those of transformers' classes,
unmodified. There is no vision tower.

The one accepted state. A call computes only a state of this form, and
raises ``ValueError`` before computing anything for any other (after ``p``
cached positions, the checks apply to the new positions ``p .. L - 1``
and the rows of the mask after the cache):

1. one time per position, ``timestep`` ``[B, L]``;
2. the positions with the time 0, the clean prefix, come first: they are
   ``0 .. P - 1``, the same in every row, with ``P >= 1`` counting the
   cached positions (the decoder reads keys from every layer);
3. at least one position after them has a positive time: the canvas;
4. the attention structure lets each clean row ``i < P`` attend to exactly
   the keys ``0 .. i`` (causal per token) and each canvas row to every key
   ``0 .. L - 1``;
5. no padding (no mask, or a ``[B, L]`` mask that is all true), and the
   positions are ``0 .. L - 1`` (``p .. L - 1`` after the cache).

The checks enforce the form, not that the prefix is clean: the time 0 is
this network's mark of a clean token, and a prefix of noise given the time
0 with a structure to match is read as clean. What they catch is a time and
a structure that disagree: a noisy position given the time 0 in the middle
or at the end of the canvas breaks 2; at the canvas's start it breaks 4
(its row sees the canvas) or, for a canvas of one position, 3; a clean
position given a positive time breaks 4 (its row is causal).

The cache. The network's cache is transformers' own, :meth:`new_cache`:
the ``DynamicCache`` built from the text configuration, as transformers'
generation builds it, with a ``DynamicSlidingWindowLayer`` per sliding
layer (it keeps the last ``W - 1`` positions, ``W`` being
``sliding_window``, and reports every position written) and a
``DynamicLayer`` per full layer. A cache of another form (a plain
``DynamicCache()``, which has no layers until it is written and then plain
ones; another order or number of layers; another window; a layer that
records its past) would make transformers' classes compute along another
path than its generation, so it is refused with ``ValueError`` before
anything is computed. The class declares both layer classes in
``cache_layer_types``, which the model's ``predict`` checks each layer
against; the order is checked here.

The call. The new clean positions go through the encoder, which appends
their keys and values to the cache; the canvas goes through the decoder,
which reads the cache and appends nothing. Both get the masks of
transformers' own builders over an all-true padding mask, and int32
positions, as in transformers' generation; for a cache without padding the
decoder gets no mask. So, unlike the other networks that take the cache of
a clean prefix, this one appends only the clean positions it is given, not
every new position: the model's ``predict`` checks that the positions it
commits were written, so committing the canvas raises ``ValueError``.
After writing, the network checks that the cache has one layer per
attention layer and that each reports the length of the clean prefix.
Without a cache, the same two calls run on a new cache of the call's own.

Every check of the state, the self-conditioning input, the rotary
embeddings and the cache comes before the encoder writes. What can still
fail after the write: the check of what was written, the decoder and the
output layer. As with the other networks that take the cache, a direct
call does not restore the cache when it fails. ``predict`` cuts it back,
as far as transformers' layers allow: a sliding layer that reports ``W``
positions or more has dropped the earlier ones, and its ``crop`` raises
``RuntimeError``; ``predict`` then raises with the note that the cache must
be discarded.

The window. In the sliding layers every canvas row sees the last ``W - 1``
clean positions, the ones the sliding layer keeps, and the whole canvas;
in the full layers every position. The clean rows get their window from
the encoder itself. So in the sliding layers the canvas rows do not use
every key the structure allows: this network's definition, which the
accepted form makes the only case. A clean position's keys and values
depend only on the clean positions before it. The uncached call writes the
clean prefix in one encoder call and the cached calls in chunks, as
transformers' generation does; in exact arithmetic they agree, in floating
point they may differ by rounding once the prefix is beyond the window.

The attention implementation is transformers' own choice of the
configuration, with no restriction of the network's; the tests compare
SDPA and eager attention with transformers' model, and no other.

Self-conditioning. ``self_condition`` holds logits ``[B, L, V]``, the
previous estimate as transformers' generation feeds it back to the decoder
(divided by the temperature). A canvas position whose values are all
``-inf`` has no estimate; in each row every canvas position has one or none
(``ValueError`` otherwise). The decoder gets what transformers' generation
gives it: when no row has an estimate, no logits and no mask (it then uses
zero embeddings, as at a canvas's first step); when every row has one, the
canvas's logits and no mask. A batch that mixes rows with and without an
estimate, which generation never makes, is this network's own form: the
logits with the rows without an estimate set to 0 (the softmax of ``-inf``
would be NaN, which the mask's zero does not remove), and transformers'
per-row ``self_conditioning_mask`` false for them; it is compared with
transformers' model called with the same mask. The clean positions'
values are not read.

The output. Logits ``[B, L, V]`` (``[B, L - p, V]`` after the cache) at
every position, through transformers' output path: the final norm, the
output layer, float32 and the soft cap ``final_logit_softcapping``. At a
canvas position they are transformers' logits; at a clean position, which
transformers' model does not output, the encoder's last hidden state
through the same path (the prediction of the next token).

The cache is taken only when the rotary embedding of every layer type is
``"default"`` or ``"proportional"`` (the published ones), whose frequencies
the call does not change; the configuration sets one rotary embedding per
layer type, which this network checks itself.

Loading. The class tells transformers to ignore the publisher's vision
tensors (the vision tower and its embedding projection, stored under the
encoder) on every load, whatever format or renaming reads the checkpoint:
the network is text only, so vision weights in a checkpoint are ignored,
not loaded. Any other tensor the network does not hold is still reported
in transformers' unexpected keys: a publisher's checkpoint read through
its published format is then refused (``ValueError``), while an ordinary
load, of a DLMKit checkpoint for instance, follows transformers' usual
reporting.

No code of the publisher is copied (``docs/licensing.md``): the classes are
transformers' (Apache-2.0), called as they are.
"""

from collections.abc import Mapping
from typing import cast

import torch
from torch import Tensor, nn
from transformers import Cache, DynamicCache
from transformers import initialization as init
from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer
from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaTextConfig,
)
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaDecoderModel,
    DiffusionGemmaEncoderModel,
    DiffusionGemmaEncoderTextLayer,
    DiffusionGemmaEncoderTextModel,
    DiffusionGemmaPreTrainedModel,
)

from dlmkit.models._layers import checked_attention_mask, checked_position_ids
from dlmkit.models._network import DiffusionNetwork, NetworkOutput, check_inputs
from dlmkit.models._prefix_cache import layer_lengths, network_prefix_length
from dlmkit.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
    _refuse_a_non_causal_encoder,
)

_CACHE_ROPE_TYPES = ("default", "proportional")
"""The rotary embeddings under which this network takes the cache, one of
which every layer type must use: the published ones, whose frequencies the
configuration fixes, tested with the cache on this network."""


# A layer parameter of the encoder or decoder, as transformers' regular
# expressions of tied names write it, and the names that end the tied ones.
_LAYER_PATTERN = r"{}.layers\.(?:[^.]+\.)*{}"
_TIED_LAYER_PARAMETERS = (
    "weight",
    "scale",
    "per_expert_scale",
    "gate_up_proj",
    "down_proj",
)


def _text(config: object) -> DiffusionGemmaTextConfig:
    return cast(
        DiffusionGemmaTextConfig, cast(DiffusionGemmaConfig, config).text_config
    )


def _rope_types(config: object) -> dict[str, object]:
    """The kind of rotary embedding of each layer type of the configuration
    (``None`` for a layer type that names none)."""
    text = _text(config)
    parameters = getattr(text, "rope_parameters", None)
    kinds: dict[str, object] = {}
    for layer_type in sorted(set(text.layer_types or ())):
        entry = parameters.get(layer_type) if isinstance(parameters, Mapping) else None
        kinds[layer_type] = (
            entry.get("rope_type") if isinstance(entry, Mapping) else None
        )
    return kinds


def _takes_cache_rope(config: object) -> bool:
    """Whether every layer type's rotary embedding is in
    ``_CACHE_ROPE_TYPES``."""
    return all(kind in _CACHE_ROPE_TYPES for kind in _rope_types(config).values())


def _check_cache_rope(config: object, network: str) -> None:
    """Refuse a cache when a layer type's rotary embedding is not in
    ``_CACHE_ROPE_TYPES``.

    Raises:
        ValueError: If one is another.
    """
    if not _takes_cache_rope(config):
        raise ValueError(
            f"{network} with the rotary embeddings {_rope_types(config)} (one per "
            "layer type) does not take a cache; only "
            f"{' and '.join(map(repr, _CACHE_ROPE_TYPES))} have been tested with "
            "it on this network"
        )


class _EncoderTextModel(DiffusionGemmaEncoderTextModel):
    """transformers' encoder, with its layers' ``layer_scalar`` buffer
    initialised.

    The family's rule sets that buffer to 1 (its value at construction) in
    the decoder layers only. transformers initialises the encoder, a model
    nested in the network, with the encoder's own rule, so a buffer left
    out of a checkpoint, or a network built on the meta device, would keep
    uninitialised memory there. Everything else is transformers' class.
    """

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, DiffusionGemmaEncoderTextLayer):
            init.ones_(module.layer_scalar)

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        # transformers lets a class choose its experts implementation only
        # when its module's source holds transformers' experts decorator.
        # This class is defined here, but its experts modules are
        # transformers' decorated ones; without this, transformers falls back
        # to the eager experts and refuses the other implementations.
        return True


class DiffusionGemmaModel(DiffusionNetwork, DiffusionGemmaPreTrainedModel):
    """DLMKit's port of the DiffusionGemma network (text only), a
    ``PreTrainedModel`` with the network call of
    :class:`~dlmkit.models.DiffusionNetwork`.

    It holds transformers' ``DiffusionGemmaEncoderTextModel`` (``encoder``;
    a subclass that also initialises its layers' ``layer_scalar`` buffer),
    ``DiffusionGemmaDecoderModel`` (``decoder``) and an output layer
    (``lm_head``). With ``config.tie_word_embeddings`` (True by default, as
    published) the encoder's weights are the decoder's and the output layer
    is the decoder's input embedding, the ties of transformers' own model.
    The network reads the time: the time 0 marks the clean positions, which
    go through the encoder, and a positive time the canvas, which goes
    through the decoder. It takes one form of state only; the module
    docstring gives it, the window, the self-conditioning input and the
    output. Attention is computed by transformers' implementation chosen at
    loading (SDPA by default); the tests compare SDPA and eager attention
    with transformers' model.
    """

    config_class = DiffusionGemmaConfig
    input_modalities = "text"
    # The layers of transformers' cache built from the configuration
    # (``new_cache``), which the composed model's cache check accepts; the
    # network checks their order itself.
    cache_layer_types = (DynamicLayer, DynamicSlidingWindowLayer)
    # transformers' ties between its encoder and decoder and of its output
    # layer, on this network's names: parameters only, not buffers.
    _tied_weights_keys = {  # noqa: RUF012 - transformers reads and replaces it
        "encoder.norm.weight": "decoder.norm.weight",
        **{
            _LAYER_PATTERN.format("encoder", name): _LAYER_PATTERN.format(
                "decoder", name
            )
            for name in _TIED_LAYER_PARAMETERS
        },
        "encoder.embed_tokens.weight": "decoder.embed_tokens.weight",
        "lm_head.weight": "decoder.embed_tokens.weight",
    }

    # The publisher's vision tensors, in its checkpoint under the encoder
    # (the vision tower and its embedding projection), as transformers
    # matches them: the checkpoint's names, or under the composed model's
    # network after the published format's renaming. The port is text only,
    # so they are dropped on every load of this class, not loaded.
    _keys_to_ignore_on_load_unexpected = [  # noqa: RUF012 - transformers reads it
        r"^(?:network\.)?model\.encoder\.(?:vision_tower|embed_vision)\."
    ]

    # The initialisation of the published network's family, not
    # DiffusionNetwork's rule of the layers' reset_parameters.
    _init_weights = DiffusionGemmaPreTrainedModel._init_weights

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        # As for the encoder above: the experts modules are transformers'
        # own, so the network runs, and takes, the implementations
        # transformers' DiffusionGemma classes do.
        return True

    def __init__(self, config: DiffusionGemmaConfig) -> None:
        super().__init__(config)
        text = _text(config)
        _refuse_a_non_causal_encoder(text, type(self).__name__)
        self.vocab_size = text.vocab_size
        self.encoder = _EncoderTextModel(text)
        self.decoder = DiffusionGemmaDecoderModel(config)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.post_init()

    def new_cache(self) -> DynamicCache:
        """An empty cache of the clean prefix for this network: transformers'
        ``DynamicCache`` built from the text configuration, as transformers'
        generation builds it, with a ``DynamicSlidingWindowLayer`` per
        sliding-attention layer (it keeps the last ``sliding_window - 1``
        keys and values and reports every position written) and a
        ``DynamicLayer`` per full-attention layer. The network takes no
        cache of another form."""
        return DynamicCache(config=self.config.get_text_config(decoder=True))

    def get_input_embeddings(self) -> nn.Module:
        """The decoder's token embedding (the encoder's, when tied)."""
        return self.decoder.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        """The output layer."""
        return self.lm_head

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Structured masks, position ids, a time per position and the
        self-conditioning input, which the accepted form needs; also the
        cache of a clean prefix when every layer type's rotary embedding is
        ``"default"`` or ``"proportional"`` (the module docstring). Defined
        on this class with ``forward``, so a subclass that overrides
        ``forward`` has none unless it redeclares them."""
        names = (
            "attention_structure",
            "position_ids",
            "positionwise_time",
            "self_condition",
        )
        if _takes_cache_rope(self.config):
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
        self_condition: Tensor | None = None,
    ) -> NetworkOutput:
        """Logits ``[B, L, V]`` for a state of the accepted form (the module
        docstring): the clean prefix through the encoder, the canvas through
        the decoder.

        Args:
            input_ids: The tokens, ``[B, L]``.
            timestep: One time per position, ``[B, L]``: 0 on the clean
                prefix, positive on the canvas.
            attention_mask: The structure ``[B, 1, L, L]`` (``[B, 1, L, p +
                L]`` after ``p`` cached positions), true (or 1) where the
                query may attend to the key, of the accepted form; or a
                padding mask ``[B, L]`` (``[B, p + L]``) that is all true,
                or ``None``, both of which let every query see every key
                and so fit only a call whose rows are all canvas rows.
            latents: Not accepted (the network reads tokens).
            position_ids: ``[B, L]`` or ``[1, L]`` integers, ``0 .. L - 1``
                (``p .. p + L - 1`` after the cache); ``None`` for these.
            cache: Under the rotary embeddings ``"default"`` and
                ``"proportional"`` only: the cache :meth:`new_cache` builds,
                empty or holding the keys and values of ``p`` clean
                positions (every layer reporting ``p``). The new clean
                positions are appended to it; the canvas is not. It is not
                restored when the call fails after writing (``predict``
                does that, as far as transformers' layers allow; the module
                docstring).
            self_condition: Logits ``[B, L, V]``, the previous estimate at
                each position; all ``-inf`` at a canvas position for none,
                in every canvas position of a row or in none. ``None`` for
                no estimate anywhere.

        Raises:
            ValueError: If ``latents`` is given, ``input_ids`` is missing,
                the state is not of the accepted form, the mask or the
                position ids have another shape or dtype, or
                ``self_condition`` has another shape or a row with an
                estimate at some canvas positions and none at others; with
                a ``cache``, if a layer type's rotary embedding is another,
                the cache holds positions in another number of layers than
                the network's or in layers of different lengths, or it is
                of another form than :meth:`new_cache` builds; after
                writing, if the cache does not have one layer per attention
                layer, each reporting the clean prefix's length.
            TypeError: If ``cache`` is not a ``DynamicCache``.
        """
        tokens = check_inputs(self, input_ids, latents)
        name = type(self).__name__
        text = _text(self.config)
        batch, length = int(tokens.shape[0]), int(tokens.shape[1])
        past = 0
        if cache is not None:
            _check_cache_rope(self.config, name)
            past = network_prefix_length(cache, text.num_hidden_layers, name)
            self._check_cache_form(cast(DynamicCache, cache))
        clean = _clean_length(timestep, batch, length, past)
        _check_structure(
            checked_attention_mask(attention_mask, tokens.shape, past),
            length,
            past,
            clean,
        )
        _check_positions(position_ids, tokens.shape, past)
        written = clean - past
        estimate, has_estimate = _self_conditioning(
            self_condition, batch, length, text.vocab_size, written
        )

        if cache is None:
            cache = self.new_cache()
        cache = cast(DynamicCache, cache)
        device = tokens.device
        outputs: list[Tensor] = []
        # transformers' generation: the encoder's masks from its own builder
        # over an all-true padding mask of the clean prefix, the positions
        # as int32 tensors; then the decoder's mask mapping from its own
        # builder over the prefix and the canvas.
        padding = torch.ones(batch, clean, dtype=torch.bool, device=device)
        if written > 0:
            positions = torch.arange(past, clean, dtype=torch.int32, device=device)
            masks = DiffusionGemmaEncoderModel.create_masks_for_generate(
                config=self.config,
                inputs_embeds=torch.empty(
                    batch, written, 0, dtype=self.dtype, device=device
                ),
                attention_mask=padding,
                cache=cache,
                position_ids=positions[None],
            )
            hidden = self.encoder(
                input_ids=tokens[:, :written],
                attention_mask=masks,
                cache=cache,
                position_ids=positions[None],
            ).last_hidden_state
            _check_written(cache, text.num_hidden_layers, clean)
            outputs.append(self._logits(hidden))
        canvas = tokens[:, written:]
        mapping = self.decoder.create_diffusion_decoder_attention_mask(
            config=self.config,
            inputs_embeds=canvas.unsqueeze(-1),
            cache=cache,
            decoder_attention_mask=nn.functional.pad(
                padding, (0, canvas.shape[1]), value=True
            ),
        )
        hidden = self.decoder(
            decoder_input_ids=canvas,
            cache=cache,
            self_conditioning_logits=estimate,
            self_conditioning_mask=has_estimate,
            decoder_attention_mask=mapping,
            decoder_position_ids=torch.arange(
                clean, past + length, dtype=torch.int32, device=device
            )[None],
        ).last_hidden_state
        outputs.append(self._logits(hidden))
        return NetworkOutput(logits=torch.cat(outputs, dim=1))

    def _check_cache_form(self, cache: DynamicCache) -> None:
        """Refuse a cache that is not of the form :meth:`new_cache` builds:
        the same number of layers, each of the same class, each sliding
        layer with the configuration's window, and no layer recording its
        past (which keeps every position until it is cropped). Another form
        would make transformers' encoder and decoder compute along another
        path than its generation (a plain ``DynamicCache()`` has no layers
        until it is written, and then plain ones only).

        Raises:
            ValueError: If the cache is of another form.
        """
        name = type(self).__name__
        expected = self.new_cache().layers
        problem = None
        if len(cache.layers) != len(expected):
            problem = (
                f"it has {len(cache.layers)} layers and the network {len(expected)}"
            )
        else:
            for index, (layer, built) in enumerate(
                zip(cache.layers, expected, strict=True)
            ):
                window = getattr(layer, "sliding_window", None)
                if type(layer) is not type(built):
                    problem = (
                        f"layer {index} is a {type(layer).__name__}, not a "
                        f"{type(built).__name__}"
                    )
                elif window != getattr(built, "sliding_window", None):
                    problem = f"layer {index} has the window {window}"
                elif getattr(layer, "record_past", False):
                    problem = f"layer {index} records its past"
                if problem is not None:
                    break
        if problem is not None:
            raise ValueError(
                f"{name} takes only the cache that {name}.new_cache() builds "
                "(transformers' cache built from the configuration, as its "
                f"generation builds it); {problem}"
            )

    def _logits(self, hidden: Tensor) -> Tensor:
        """transformers' output path after the final norm: the output layer,
        float32 and the soft cap."""
        cap = _text(self.config).final_logit_softcapping
        logits = self.lm_head(hidden).to(torch.float32)
        return torch.tanh(logits / cap) * cap


def _clean_length(timestep: Tensor | None, batch: int, length: int, past: int) -> int:
    """The length ``P`` of the clean prefix, cached positions included, after
    checking the rules 1 to 3 of the accepted form."""
    if timestep is None or tuple(timestep.shape) != (batch, length):
        shape = None if timestep is None else tuple(timestep.shape)
        raise ValueError(
            f"DiffusionGemmaModel needs one time per position, [B, L] = [{batch}, "
            f"{length}] (0 on the clean prefix, positive on the canvas); got {shape}"
        )
    zero = timestep == 0
    if not bool((zero | (timestep > 0)).all()):
        raise ValueError(
            "the times must be 0 (the clean prefix) or positive (the canvas); "
            "a negative or NaN time was given"
        )
    counts = zero.sum(dim=-1)
    leading = torch.arange(length, device=zero.device)[None] < counts[:, None]
    if not torch.equal(zero, leading):
        raise ValueError(
            "the positions with the times 0 (the clean prefix) must come first, "
            "before every position with a positive time (the canvas)"
        )
    if not bool((counts == counts[0]).all()):
        raise ValueError(
            "every row must have the same number of clean positions (times 0); "
            f"got {counts.tolist()}"
        )
    clean = past + int(counts[0])
    if clean < 1:
        raise ValueError(
            "the state needs at least one clean position (time 0), counting the "
            "cached ones: the decoder reads the keys the encoder wrote"
        )
    if clean >= past + length:
        raise ValueError(
            "the state needs at least one canvas position (a positive time) "
            "after the clean prefix"
        )
    return clean


def _check_structure(mask: Tensor | None, length: int, past: int, clean: int) -> None:
    """The rules 4 (the structure) and 5 (no padding) of the accepted form,
    for the rows ``past .. past + length - 1``."""
    if mask is not None and mask.dim() == 2:
        if not bool(mask.all()):
            raise ValueError(
                "DiffusionGemmaModel takes no padding: a [B, L] attention_mask "
                "must be all true"
            )
        mask = None
    keys = past + length
    device = None if mask is None else mask.device
    rows = torch.arange(past, keys, device=device)[:, None]
    columns = torch.arange(keys, device=device)[None, :]
    expected = (columns <= rows) | (rows >= clean)
    differs = ~expected if mask is None else mask[:, 0] != expected
    if bool(differs.any()):
        where = differs.nonzero()[0].tolist()
        row, column = past + where[-2], where[-1]
        raise ValueError(
            f"row {row} of the attention structure differs from the accepted form "
            f"at column {column}: the clean prefix 0 .. {clean - 1} (times 0) "
            f"attends causally per token, and every canvas row attends to every "
            f"position 0 .. {keys - 1}"
        )


def _check_positions(position_ids: Tensor | None, shape: torch.Size, past: int) -> None:
    """The rule 5 of the accepted form for the positions."""
    positions = checked_position_ids(position_ids, shape)
    if positions is None:
        return
    expected = torch.arange(past, past + int(shape[1]), device=positions.device)
    if not bool((positions == expected).all()):
        raise ValueError(
            f"position_ids must be the consecutive positions {past} .. "
            f"{past + int(shape[1]) - 1} of the state"
        )


def _self_conditioning(
    self_condition: Tensor | None, batch: int, length: int, vocab: int, written: int
) -> tuple[Tensor | None, Tensor | None]:
    """The decoder's ``self_conditioning_logits`` and per-row
    ``self_conditioning_mask``, in the forms transformers' generation passes
    them: no logits and no mask when no row has an estimate (all ``-inf``),
    the canvas's logits (contiguous) and no mask when every row has one. A
    batch that mixes rows with and without an estimate, which generation
    never makes, is this network's own form: the logits with the rows
    without an estimate set to 0, and transformers' per-row mask."""
    if self_condition is None:
        return None, None
    if tuple(self_condition.shape) != (batch, length, vocab):
        raise ValueError(
            f"self_condition holds logits [B, L, V] = [{batch}, {length}, {vocab}]; "
            f"got {tuple(self_condition.shape)}"
        )
    if not self_condition.is_floating_point():
        raise ValueError(
            f"self_condition holds floating-point logits; got {self_condition.dtype}"
        )
    canvas = self_condition[:, written:]
    none = torch.isneginf(canvas).all(dim=-1)
    empty = none.all(dim=-1)
    if bool((none.any(dim=-1) & ~empty).any()):
        raise ValueError(
            "self_condition must have an estimate at every canvas position of a "
            "row or at none (all -inf); a row mixes them"
        )
    if bool(empty.all()):
        return None, None
    if not bool(empty.any()):
        return canvas.contiguous(), None
    return canvas.masked_fill(empty[:, None, None], 0.0), ~empty


def _check_written(cache: DynamicCache, layers: int, clean: int) -> None:
    """After writing: one layer per attention layer, each reporting the
    length of the clean prefix (the length a layer reports, not the
    positions it kept)."""
    lengths = layer_lengths(cache)
    if len(lengths) != layers or any(length != clean for length in lengths):
        raise ValueError(
            f"after writing, the cache must report the {clean} clean positions in "
            f"each of the network's {layers} attention layers; it reports "
            f"{lengths}"
        )
