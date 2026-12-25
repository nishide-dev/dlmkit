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

from torch import nn
from transformers import initialization as init
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaDecoderModel,
    DiffusionGemmaEncoderTextLayer,
    DiffusionGemmaEncoderTextModel,
    DiffusionGemmaPreTrainedModel,
)

from dlmkit.models._network import DiffusionNetwork
from dlmkit.models.diffusion_gemma._network_call import (
    DiffusionGemmaNetworkCall,
    _text,
)
from dlmkit.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
    _refuse_a_non_causal_encoder,
)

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


class DiffusionGemmaModel(
    DiffusionGemmaNetworkCall, DiffusionNetwork, DiffusionGemmaPreTrainedModel
):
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

    # The call is shared with the wrapper of transformers' own model; it is
    # stated on this class, which declares the capabilities for its own
    # forward.
    cache_layer_types = DiffusionGemmaNetworkCall.cache_layer_types
    capabilities = DiffusionGemmaNetworkCall.capabilities
    new_cache = DiffusionGemmaNetworkCall.new_cache
    forward = DiffusionGemmaNetworkCall.forward

    def get_input_embeddings(self) -> nn.Module:
        """The decoder's token embedding (the encoder's, when tied)."""
        return self.decoder.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        """The output layer."""
        return self.lm_head
