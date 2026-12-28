"""DiffusionGemma: transformers' ``DiffusionGemmaForBlockDiffusion`` with the
declarations and the call that DLMKit's methods and samplers use, for text and
for inference.

:class:`DiffusionGemmaForBlockDiffusion` is a subclass of transformers' class of
the same name. It adds no weight and changes nothing of the configuration, the
names of the tensors, ``generate`` and saving. Its ``forward`` holds two calls:
without ``timestep`` it is transformers' own, and with it DLMKit's, which the
rest of this text describes.

DiffusionGemma is an encoder and a decoder that share their weights: the
encoder reads the clean tokens causally and leaves only their keys and values,
in a cache, to the decoder, which reads that cache and the canvas (the tokens
being denoised) bidirectionally. The call runs transformers' text encoder, its
decoder and the output layer as transformers' generation does, on transformers'
own cache and with the masks of transformers' own builders. It adds only the
routing of the positions and the checks of the state and of the cache; the
numerical details are those of transformers' classes, unmodified. Images are not
read.

No code of the publisher is copied (``docs/licensing.md``): the classes are
transformers' (Apache-2.0), called as they are.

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
``cache_layer_types``, which ``predict`` of a method bound to the network
(:meth:`BoundMethod.predict <dlmkit.methods.BoundMethod.predict>`) checks
each layer against; the order is checked here.

The call. The new clean positions go through the encoder, which appends
their keys and values to the cache; the canvas goes through the decoder,
which reads the cache and appends nothing. Both get the masks of
transformers' own builders over an all-true padding mask, and int32
positions, as in transformers' generation; for a cache without padding the
decoder gets no mask. So, unlike the other networks that take the cache of
a clean prefix, this one appends only the clean positions it is given, not
every new position: the bound method's ``predict`` checks that the positions it
commits were written, so committing the canvas raises ``ValueError``.
After writing, the network checks that the cache has one layer per
attention layer, that each reports the length of the clean prefix, and that
each holds the keys and values of the positions it keeps (the last ``W - 1``
in a sliding layer, all in a full one); when only the last fails, the error
notes that the cache must be discarded. Without a cache, the same two calls
run on a new cache of the call's own.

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
transformers' decoder reads the token embedding's weight outside the
embedding's own call to embed an estimate, so an estimate is refused
(``IncompatibleComponentsError``) while Accelerate keeps that embedding
offloaded.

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
"""

from collections.abc import Callable, Mapping
from functools import wraps
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Concatenate, ParamSpec, TypeVar, cast

import torch
from torch import Tensor, nn
from transformers import Cache, DynamicCache
from transformers import (
    DiffusionGemmaForBlockDiffusion as TransformersDiffusionGemma,
)
from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer
from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
    DiffusionGemmaTextConfig,
)
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaBlockDiffusionOutputWithPast,
    DiffusionGemmaEncoderModel,
)

from dlmkit._optional import import_optional
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models._layers import checked_attention_mask, checked_position_ids
from dlmkit.models._network import DiffusionModelOutput, check_inputs
from dlmkit.models._prefix_cache import (
    layer_lengths,
    network_prefix_length,
    refuse_checkpointed_cache,
)
from dlmkit.types import DiffusionState

if TYPE_CHECKING:
    from dlmkit.methods import DiffusionMethod
    from dlmkit.samplers import DiffusionGemmaSampler

_P = ParamSpec("_P")
_R = TypeVar("_R")

_CACHE_ROPE_TYPES = ("default", "proportional")
"""The rotary embeddings under which this network takes the cache, one of
which every layer type must use: the published ones, whose frequencies the
configuration fixes, tested with the cache on this network."""


def _text(config: object) -> DiffusionGemmaTextConfig:
    return cast(Any, config).text_config


def _refuse_a_non_causal_encoder(text: object, name: str) -> None:
    """Raise ``ValueError`` when the text configuration ``text`` makes the
    encoder bidirectional (``DiffusionGemmaConfig``)."""
    bidirectional = getattr(text, "use_bidirectional_attention", None)
    if bidirectional == "all" or not getattr(text, "is_causal", True):
        raise ValueError(
            f"{name} needs a causal encoder: the clean prefix is read causally "
            "per token, and its cached keys and values must not depend on later "
            "positions; use_bidirectional_attention='all' and is_causal=False in "
            "text_config are not supported (got use_bidirectional_attention="
            f"{bidirectional!r}, is_causal={getattr(text, 'is_causal', True)!r})"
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


def _transformers_call_without_a_timestep(
    forward: Callable[Concatenate[Any, _P], _R],
) -> Callable[Concatenate[Any, _P], _R]:
    """``forward`` for a call with ``timestep``; transformers' ``forward`` for
    one without, given the positional and the keyword arguments of the call as
    they are.

    A wrapper, because the body of ``forward`` cannot tell an argument left out
    from an explicit ``None``, and transformers does: it takes the earlier name
    of ``cache`` only when the call has no ``cache``. ``inspect.signature``
    gives the signature of ``forward``.
    """

    @wraps(forward)
    def call(self: Any, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        if kwargs.get("timestep") is not None:
            return forward(self, *args, **kwargs)
        given = dict(kwargs)
        given.pop("timestep", None)
        for extra in ("latents", "self_condition"):
            if given.pop(extra, None) is not None:
                raise ValueError(
                    f"{extra} belongs to the DLMKit call of {type(self).__name__}, "
                    "which needs a timestep, one time per position; without it the "
                    "call is transformers' own"
                )
        upstream: Any = super(DiffusionGemmaForBlockDiffusion, self).forward
        return upstream(*args, **given)

    return call


class DiffusionGemmaForBlockDiffusion(TransformersDiffusionGemma):
    """transformers' ``DiffusionGemmaForBlockDiffusion`` that DLMKit's methods
    and samplers take, for text and for inference::

        model = DiffusionGemmaForBlockDiffusion.from_pretrained(checkpoint)
        output = model.generate(input_ids)  # transformers' generation
        output = sampler.sample(model, prompt_ids=input_ids, seq_len=...)

    A subclass of transformers' class, with its configuration, tensor names,
    ``generate`` and saving. Import it from ``dlmkit.models``: the two classes
    have one name and differ by where they are imported from. It is not
    registered with the Auto classes: ``AutoModelForImageTextToText`` and
    ``AutoModelForMultimodalLM`` give transformers' class, also for a
    checkpoint this class saved, and ``AutoModel`` the model without the output
    layer. DLMKit's samplers refuse both.

    ``forward`` holds two calls. Without ``timestep`` it passes its arguments, as
    they were given, to transformers' ``forward``. With ``timestep`` it is
    DLMKit's call: the time 0
    marks the clean positions, which go through the encoder, and a positive
    time the canvas, which goes through the decoder. The module docstring of
    ``dlmkit.models.diffusion_gemma.modeling_diffusion_gemma`` gives the one
    accepted state, the cache (:meth:`new_cache`), the window, the
    self-conditioning input, the output and the errors.

    What the model holds beside the text network:

    - The vision tower and its projection stay loaded (transformers' class
      always builds them), and DLMKit's call does not use them.
    - ``layer_scalar``, a buffer of every encoder and decoder layer, is
      stored apart for the two. transformers' initialisation sets only the
      decoder's, so when a checkpoint has none for the encoder,
      transformers reports them among the missing keys and their values are
      undefined. This class does not repair it: check the missing keys
      (``from_pretrained(..., output_loading_info=True)``) of a checkpoint
      of unknown origin.

    Raises:
        ValueError: If the text configuration makes the encoder
            bidirectional, which transformers allows: the clean prefix is
            read causally. A value assigned later is not checked.
    """

    reads_tokens: bool = True
    reads_time: bool = True
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[Mapping[str, str]] = MappingProxyType({})
    # The layers of transformers' cache built from the configuration
    # (``new_cache``), which the cache check of ``predict`` accepts; the
    # network checks their order itself.
    cache_layer_types = (DynamicLayer, DynamicSlidingWindowLayer)

    def __init__(self, config: DiffusionGemmaConfig) -> None:
        # Before the layers are built. transformers' class refuses, just below,
        # what is not a configuration.
        text = getattr(config, "text_config", None)
        _refuse_a_non_causal_encoder(text, type(self).__name__)
        super().__init__(config)
        # Compared with the process's; ``resize_token_embeddings`` sets it.
        self.vocab_size = _text(config).vocab_size

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        """transformers' answer for its own class. It reads the source of the
        module that defines the class for its experts decorator; the experts
        are in transformers' module, not in this one."""
        return TransformersDiffusionGemma._can_set_experts_implementation()

    def default_method(self) -> "DiffusionMethod":
        """:func:`~dlmkit.methods.diffusion_gemma_method` for this model's
        vocabulary: what DLMKit's samplers and evaluation use without
        ``method=``. The class gives it; the checkpoint is not asked how it
        was trained."""
        from dlmkit.methods import diffusion_gemma_method

        return diffusion_gemma_method(vocab_size=self.vocab_size)

    def default_sampler(self) -> "DiffusionGemmaSampler":
        """:func:`~dlmkit.methods.diffusion_gemma_sampler` with the
        ``canvas_length`` of this model's configuration: what evaluation uses
        without ``sampler=``. The other settings are the published model's;
        ``generation_config`` is not read. ``generate`` is transformers' and
        does not use it."""
        from dlmkit.methods import diffusion_gemma_sampler

        # transformers annotates the field as optional; the sampler refuses None.
        canvas_length = cast(int, self.config.canvas_length)
        return diffusion_gemma_sampler(canvas_length=canvas_length)

    def new_cache(self) -> DynamicCache:
        """An empty cache of the clean prefix for this network: transformers'
        ``DynamicCache`` built from the text configuration, as transformers'
        generation builds it, with a ``DynamicSlidingWindowLayer`` per
        sliding-attention layer (it keeps the last ``sliding_window - 1``
        keys and values and reports every position written) and a
        ``DynamicLayer`` per full-attention layer. The network takes no
        cache of another form."""
        return DynamicCache(config=self.config.get_text_config(decoder=True))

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

    @_transformers_call_without_a_timestep
    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | dict | None = None,
        cache: Cache | None = None,
        position_ids: Tensor | None = None,
        decoder_input_ids: Tensor | None = None,
        self_conditioning_logits: Tensor | None = None,
        self_conditioning_mask: Tensor | None = None,
        decoder_attention_mask: Tensor | dict | None = None,
        decoder_position_ids: Tensor | None = None,
        mm_encoder_outputs: dict | None = None,
        *,
        timestep: Tensor | None = None,
        latents: Tensor | None = None,
        self_condition: Tensor | None = None,
        **kwargs: Any,
    ) -> DiffusionModelOutput | DiffusionGemmaBlockDiffusionOutputWithPast | tuple:
        """Without ``timestep``, transformers' ``forward`` of the arguments as
        given, and its output; a ``timestep`` left out by mistake is not
        noticed. With ``timestep``, DLMKit's call: logits ``[B, L, V]`` for a
        state of the accepted form (the module docstring), the clean prefix
        through the encoder, the canvas through the decoder.

        The arguments of DLMKit's call, which takes no other:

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
            ValueError: If ``latents`` or ``self_condition`` is given without
                ``timestep``. With ``timestep``: if ``latents`` is given,
                ``input_ids`` is missing, the state is not of the accepted
                form, the mask or the position ids have another shape or
                dtype, or ``self_condition`` has another shape or a row with
                an estimate at some canvas positions and none at others; with
                a ``cache``, if a layer type's rotary embedding is another,
                the cache holds positions in another number of layers than
                the network's or in layers of different lengths, or it is
                of another form than :meth:`new_cache` builds; after
                writing, if the cache does not have one layer per attention
                layer, each reporting the clean prefix's length and holding
                the keys and values transformers' layer keeps of it.
            TypeError: With ``timestep``, if ``cache`` is not a
                ``DynamicCache``, or an argument that only transformers' call
                takes is given.
            IncompatibleComponentsError: With ``timestep``, if a ``cache`` is
                given in training mode with gradients enabled while gradient
                checkpointing is on: the checkpointed decoder layers would
                read it again in the backward pass, when it may hold other
                positions.
            IncompatibleComponentsError: With ``timestep``, if a row has an
                estimate and Accelerate loads the decoder's token embedding
                for its own call only (a ``device_map`` that offloads it).
        """
        others = {
            "decoder_input_ids": decoder_input_ids,
            "self_conditioning_logits": self_conditioning_logits,
            "self_conditioning_mask": self_conditioning_mask,
            "decoder_attention_mask": decoder_attention_mask,
            "decoder_position_ids": decoder_position_ids,
            "mm_encoder_outputs": mm_encoder_outputs,
        }
        name = type(self).__name__
        unread = [key for key, value in others.items() if value is not None]
        unread += list(kwargs)
        if unread:
            raise TypeError(
                f"{name} with a timestep is called as DLMKit calls it, which does "
                f"not take {', '.join(unread)}; without a timestep the call is "
                "transformers' own"
            )
        return self._diffusion_call(
            input_ids,
            cast(Tensor, timestep),
            cast(Tensor | None, attention_mask),
            latents=latents,
            position_ids=position_ids,
            cache=cache,
            self_condition=self_condition,
        )

    def _diffusion_call(
        self,
        input_ids: Tensor | None,
        timestep: Tensor,
        attention_mask: Tensor | None,
        *,
        latents: Tensor | None,
        position_ids: Tensor | None,
        cache: Cache | None,
        self_condition: Tensor | None,
    ) -> DiffusionModelOutput:
        """DLMKit's call (:meth:`forward` with ``timestep``)."""
        tokens = check_inputs(self, input_ids, latents)
        name = type(self).__name__
        text = _text(self.config)
        batch, length = int(tokens.shape[0]), int(tokens.shape[1])
        past = 0
        if cache is not None:
            _check_cache_rope(self.config, name)
            past = network_prefix_length(cache, text.num_hidden_layers, name)
            self._check_cache_form(cast(DynamicCache, cache))
            # The decoder's layers read the cache and would read it again in
            # the backward pass; the cache this call builds itself (without
            # one given) is not changed afterwards.
            refuse_checkpointed_cache(self.model.decoder, readers=True)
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
        if estimate is not None:
            _check_embedding_in_place(self.model.decoder.embed_tokens, name)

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
            hidden = self.model.encoder.language_model(
                input_ids=tokens[:, :written],
                attention_mask=masks,
                cache=cache,
                position_ids=positions[None],
                # The field below is read whatever config.return_dict says.
                return_dict=True,
            ).last_hidden_state
            _check_written(cache, text.num_hidden_layers, clean)
            outputs.append(self._logits(hidden))
        canvas = tokens[:, written:]
        mapping = self.model.decoder.create_diffusion_decoder_attention_mask(
            config=self.config,
            inputs_embeds=canvas.unsqueeze(-1),
            cache=cache,
            decoder_attention_mask=nn.functional.pad(
                padding, (0, canvas.shape[1]), value=True
            ),
        )
        hidden = self.model.decoder(
            decoder_input_ids=canvas,
            cache=cache,
            self_conditioning_logits=estimate,
            self_conditioning_mask=has_estimate,
            decoder_attention_mask=mapping,
            decoder_position_ids=torch.arange(
                clean, past + length, dtype=torch.int32, device=device
            )[None],
            return_dict=True,
        ).last_hidden_state
        outputs.append(self._logits(hidden))
        return DiffusionModelOutput(logits=torch.cat(outputs, dim=1))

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
        float32 and the soft cap, written as transformers' ``forward`` writes
        it (each result replaces the one before, which is then free)."""
        logits = self.lm_head(hidden)
        logits = logits.to(torch.float32)
        logits = logits / self.final_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * self.final_logit_softcapping
        return logits


def _clean_length(timestep: Tensor | None, batch: int, length: int, past: int) -> int:
    """The length ``P`` of the clean prefix, cached positions included, after
    checking the rules 1 to 3 of the accepted form."""
    if timestep is None or tuple(timestep.shape) != (batch, length):
        shape = None if timestep is None else tuple(timestep.shape)
        raise ValueError(
            f"the DiffusionGemma call needs one time per position, [B, L] = [{batch}, "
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
                "the DiffusionGemma call takes no padding: a [B, L] "
                "attention_mask must be all true"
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


def _offloads(hook: object) -> bool:
    """Whether a module's Accelerate hook offloads the module's weights after
    its call. Accelerate's ``has_offloaded_params`` asks this of a hook that
    stands alone; ``add_hook_to_module(..., append=True)`` puts it in a
    ``SequentialHook``, which may hold another."""
    hooks = import_optional("accelerate.hooks")
    if isinstance(hook, hooks.SequentialHook):
        return any(_offloads(one) for one in hook.hooks)
    return isinstance(hook, hooks.AlignDevicesHook) and bool(hook.offload)


def _check_embedding_in_place(embedding: nn.Module, network: str) -> None:
    """Refuse an estimate while the decoder's token embedding is offloaded.

    transformers' decoder embeds the estimate with the embedding's weight,
    which it reads outside the embedding's own call. A hook of the embedding
    that loads the weight for that call has by then put a placeholder on the
    meta device back, and torch's product of a CPU tensor with it is
    uninitialised memory, without an error. The hook decides, not the
    weight's device: a hook of the whole decoder (Accelerate's
    ``preload_module_classes``) also leaves a placeholder outside the
    decoder's call, and loads the weight before the decoder reads it.

    Raises:
        IncompatibleComponentsError: If the embedding has such a hook, alone
            or in a chain.
    """
    hook = getattr(embedding, "_hf_hook", None)
    # Accelerate keeps a module's hook in this attribute; without one there is
    # nothing to look at, and Accelerate need not be installed.
    if hook is not None and _offloads(hook):
        raise IncompatibleComponentsError(
            f"{network} takes no self-conditioning estimate while the decoder's "
            "token embedding is offloaded: transformers' decoder reads the "
            "embedding's weight outside the embedding's own call, where "
            "Accelerate has not loaded it, and the prediction would be wrong. "
            "Load the model with a device_map that puts the token embeddings and "
            "lm_head, which share one weight, on the device the model runs on "
            "(not on 'disk', nor on 'cpu' when other modules are on a GPU)"
        )


def _check_written(cache: DynamicCache, layers: int, clean: int) -> None:
    """After writing: one layer per attention layer, each reporting the
    length of the clean prefix, and each holding the keys and values of the
    positions transformers' layer keeps of it: the last ``sliding_window -
    1`` in a sliding layer, every one in a full layer.

    A layer that holds another number of positions than it reports cannot be
    trusted after a cut-back either, which counts from the length it
    reports, so that error carries the note to discard the cache."""
    lengths = layer_lengths(cache)
    if len(lengths) != layers or any(length != clean for length in lengths):
        raise ValueError(
            f"after writing, the cache must report the {clean} clean positions in "
            f"each of the network's {layers} attention layers; it reports "
            f"{lengths}"
        )
    for index, layer in enumerate(cast(list[DynamicLayer], cache.layers)):
        window = getattr(layer, "sliding_window", None)
        # The slice transformers' sliding layer takes, so that a window of 1
        # (of which it keeps every position) counts as it does there.
        positions = range(clean) if window is None else range(clean)[1 - window :]
        held = tuple(
            0 if tensor is None else int(tensor.shape[-2])
            for tensor in (layer.keys, layer.values)
        )
        if held != (len(positions), len(positions)):
            error = ValueError(
                f"after writing, layer {index} of the cache must hold the keys and "
                f"values of the last {len(positions)} of the {clean} clean "
                f"positions; it holds {held[0]} keys and {held[1]} values"
            )
            error.add_note(
                "the cache does not hold the positions it reports, so cutting it "
                "back does not restore it; discard it"
            )
            raise error
