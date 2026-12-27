"""The configuration of FLUNG 8B under the publisher's ``model_type`` and
field names (private)."""

from collections.abc import Mapping
from typing import Any

from transformers import PreTrainedConfig

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._config import check_heads, check_published
from dlmkit.models.llada._plain_configuration import (
    _ATTACHED_WHILE_LOADING,
    _LOADING_ARGUMENTS,
)

_FLUNG_8B_ROW_NORM = 1.2
"""The norm of the embedding rows of the published FLUNG 8B checkpoint (its
``config.json``'s ``embed_scale``)."""

_SAMPLER_FIXED: dict[str, object] = {
    "block_size": 128,
    "eos_token_id": 151643,
    "eps_min": 0.001,
    "flow_residual_scale": 1.0,
    "noise": "fresh",
    "pad_token_id": 151643,
    "sde_gamma": 5.0,
    "self_cond_guidance": 1.0,
    "t_min": 0.01,
    "time_grid": "linear",
}
_GENERATION_DEFAULTS: dict[str, object] = {
    "max_new_tokens": 2048,
    "seed": 1973,
    "stable_stop": 4,
    "steps": 64,
    "temperature": 0.3,
    "top_p": 0.9,
}

_READ = frozenset({"vocab_size", "d_model", "depth", "n_heads", "swiglu_mult"})
_REFUSED: dict[str, object] = {
    # The representation, the input and the blocks the network implements: an
    # embedding table read as the state (no one-hot simplex), no input norm,
    # gated (SwiGLU) MLPs, linear layers without biases in the blocks.
    "rep_mode": "embedding",
    "input_norm": "none",
    "mlp_type": "swiglu",
    "linear_bias": False,
    # The self-conditioning input and the target time's embedding are part
    # of the network.
    "self_conditioning": True,
    "flow_map": True,
    "attn_backend": "sdpa",
    "dropout": 0.0,
    "tie_word_embeddings": False,
    # Constants of the network: 256 time features, the rotary base.
    "time_embed_dim": 256,
    "rope_theta": 10000.0,
    # The norm of the embedding rows, the preset's representation's.
    "embed_scale": 1.2,
    # The end-of-text and padding token of the publisher's generation.
    "eos_token_id": 151643,
    "pad_token_id": 151643,
    # The publisher's fixed generation settings, and its defaults of the
    # settings a caller may change.
    "sampler_fixed": _SAMPLER_FIXED,
    "generation_defaults": _GENERATION_DEFAULTS,
}
_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # The distributed precision; the dtype is chosen at loading.
        "dtype",
        "torch_dtype",
        # transformers' common fields, which the publisher's network does not
        # read.
        "chunk_size_feed_forward",
        "id2label",
        "label2id",
        "is_encoder_decoder",
        "output_attentions",
        "output_hidden_states",
        "problem_type",
        "return_dict",
        # The initialisation of new weights, which loaded weights replace.
        "embed_init",
        "trunk_init",
        "zero_init_head",
        # Training only.
        "freeze_embed",
        "gradient_checkpointing",
        # Read only with options refused above: the width of the MLP that is
        # not gated (mlp_type "gelu"), the scale of the one-hot simplex
        # (rep_mode "simplex").
        "mlp_ratio",
        "onehot_scale",
    }
)

_PUBLISHER_FIELDS = _READ | {"embed_rep_dim"} | set(_REFUSED) | _IGNORED

# Every field that transformers handles itself. The publisher's file has
# several of them (dtype, id2label, return_dict and others).
_HANDLED_BY_TRANSFORMERS = (
    frozenset(PreTrainedConfig().to_dict())
    | _LOADING_ARGUMENTS
    | _ATTACHED_WHILE_LOADING
    | {"architectures", "transformers_version", "auto_map"}
)

TRANSFORMERS_FIELDS = _HANDLED_BY_TRANSFORMERS - _PUBLISHER_FIELDS
"""The fields of transformers' base configuration plus the loading fields, as
the plain LLaDA configuration lists them, but for the publisher's fields among
them, which are left to their rules. They are handed to ``PreTrainedConfig``
(and not checked further)."""

# Not stored: model_type is the class's, _name_or_path is set at loading.
_NOT_STORED = frozenset({"model_type", "_name_or_path"})

# The values a field that is absent takes: the published ones.
_DEFAULTS: dict[str, Any] = {
    "vocab_size": 151936,
    "d_model": 3584,
    "depth": 34,
    "n_heads": 56,
    "swiglu_mult": 8.0 / 3.0,
    "embed_rep_dim": 3584,
    "tie_word_embeddings": False,
}


def _intermediate_size(multiple: float, hidden_size: int) -> int:
    """The width of the gated MLP: ``multiple`` times the hidden size, rounded
    up to a multiple of 64 as ``((multiple * hidden_size + 63) // 64) * 64`` in
    floating point (9600 for 8/3 and 3584)."""
    return int((multiple * hidden_size + 63) // 64) * 64


def network_sizes(config: Mapping[str, Any]) -> dict[str, int]:
    """The sizes of the network of a published FLUNG 8B ``config.json`` (read
    as a dict), checked: ``vocab_size``, ``hidden_size``, ``num_layers``,
    ``num_heads`` and ``intermediate_size``.

    Every field is accounted for:

    - read (an absent field takes the publisher's default, the published
      value): ``vocab_size``, ``d_model`` (``hidden_size``), ``depth``
      (``num_layers``), ``n_heads`` (``num_heads``), ``swiglu_mult`` (the
      MLP width ``intermediate_size``: ``swiglu_mult`` times ``d_model``,
      rounded up to a multiple of 64 as ``((swiglu_mult * d_model + 63) //
      64) * 64`` in floating point), and ``embed_rep_dim`` (3584 when
      absent, the publisher's default whatever ``d_model`` is), which must
      equal ``d_model`` (the state is not projected);
    - checked, and refused unless at the published value: ``rep_mode``
      ("embedding"), ``input_norm`` ("none"), ``mlp_type`` ("swiglu"),
      ``linear_bias`` (False), ``self_conditioning`` and ``flow_map``
      (True), ``attn_backend`` ("sdpa"), ``dropout`` (0),
      ``tie_word_embeddings`` (False), ``time_embed_dim`` (256),
      ``rope_theta`` (10000), ``embed_scale`` (1.2, the row norm of the
      preset's representation), ``eos_token_id`` and ``pad_token_id``
      (151643), ``sampler_fixed`` (the publisher's fixed generation
      settings: blocks of 128, gamma 5, fresh noise, a linear grid ending at
      0.01, the cut-off 0.001, no self-conditioning guidance, the velocity
      residual's weight 1, the end-of-text and padding token 151643) and
      ``generation_defaults`` (64 steps, an early stop after 4 unchanged
      steps, temperature 0.3, top-p 0.9, 2048 new tokens, seed 1973); a
      field that is absent takes its published value, as do
      ``sampler_fixed`` and ``generation_defaults`` when null;
    - ignored: ``_name_or_path``, ``architectures``, ``auto_map``,
      ``model_type``, ``transformers_version`` (not part of the network),
      ``dtype``, ``torch_dtype`` (the dtype is chosen at loading),
      transformers' common fields that the publisher's network does not
      read (``chunk_size_feed_forward``, ``id2label``, ``label2id``,
      ``is_encoder_decoder``, ``output_attentions``,
      ``output_hidden_states``, ``problem_type``, ``return_dict``), the
      initialisation of new weights (``embed_init``, ``trunk_init``,
      ``zero_init_head``), training settings (``freeze_embed``,
      ``gradient_checkpointing``), and ``mlp_ratio`` and ``onehot_scale``,
      read by the publisher's network only with a ``mlp_type`` or
      ``rep_mode`` refused above.

    Any other field is refused, since it may change the network.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a checked field has another value, a field is
            unknown, ``embed_rep_dim`` differs from ``d_model``, a size is
            out of range, or ``d_model`` is not ``n_heads`` times an even
            per-head dimension.
    """
    # The publisher's configuration takes null for these two as their
    # published values.
    config = {
        key: value
        for key, value in config.items()
        if not (key in ("sampler_fixed", "generation_defaults") and value is None)
    }
    check_published(config, _READ | {"embed_rep_dim"}, _REFUSED, _IGNORED)
    hidden = config.get("d_model", _DEFAULTS["d_model"])
    # The publisher's configuration defaults the embedding width to 3584 on
    # its own, not to d_model.
    width = config.get("embed_rep_dim", _DEFAULTS["embed_rep_dim"])
    if width != hidden:
        raise ValueError(
            f"the published configuration has embed_rep_dim = {width!r} and "
            f"d_model = {hidden!r}; the port implements only a state as wide as "
            "the hidden states (no input projection)"
        )
    intermediate = _intermediate_size(
        config.get("swiglu_mult", _DEFAULTS["swiglu_mult"]), hidden
    )
    sizes = {
        "vocab_size": check_vocab_size(
            config.get("vocab_size", _DEFAULTS["vocab_size"])
        ),
        "hidden_size": positive_int("hidden_size", hidden),
        "num_layers": positive_int(
            "num_layers", config.get("depth", _DEFAULTS["depth"])
        ),
        "num_heads": positive_int(
            "num_heads", config.get("n_heads", _DEFAULTS["n_heads"])
        ),
    }
    check_heads(sizes["hidden_size"], sizes["num_heads"])
    sizes["intermediate_size"] = positive_int("intermediate_size", intermediate)
    return sizes


class FlungConfig(PreTrainedConfig):
    """The configuration of the FLUNG 8B network under the publisher's field
    names (``model_type`` ``"flung"``), as in the ``config.json`` of
    ``black-forest-labs/flung-8b``.

    The fields that give the network are stored under the publisher's names,
    so the saved ``config.json`` has them: ``vocab_size``, ``d_model``,
    ``depth``, ``n_heads``, ``swiglu_mult`` (the MLP width is this times
    ``d_model``, rounded up to a multiple of 64) and ``embed_rep_dim`` (only
    ``d_model``: the state is not projected). transformers' standard names
    read and write them through ``attribute_map`` (``hidden_size``,
    ``num_hidden_layers``, ``num_attention_heads``); a standard name and its
    field given together with different values are refused.
    ``intermediate_size`` is a property that is not saved.

    A field that is absent takes the published value, as :func:`network_sizes`
    takes it in a published configuration, with one exception: built in code (no
    ``model_type`` among the arguments), ``embed_rep_dim`` takes the value of
    ``d_model``. In a serialised form (a ``config.json`` or a ``to_dict()``,
    which have a ``model_type``) it is 3584 whatever ``d_model`` is, the
    publisher's default.

    The arguments are accounted for as that function accounts for the fields
    of a published ``config.json``:

    - the publisher's fields are read, checked (and refused unless at the
      published value, which the network implements), or ignored as irrelevant
      to the network, by that function itself, with its errors; the
      checked and ignored ones are kept as given, but for those transformers
      handles itself (``torch_dtype`` is read as ``dtype`` and saved under
      that name);
    - the fields of transformers' own configuration
      (:data:`TRANSFORMERS_FIELDS`) go to ``PreTrainedConfig``;
    - any other argument is refused, since it may change the network.

    An ignored field has no effect here: ``gradient_checkpointing`` true is
    kept and does not enable checkpointing, and ``embed_init``,
    ``trunk_init`` and ``zero_init_head`` do not choose the initialisation of
    new weights.

    The checks run when a configuration is built and when a network is built
    from it (:meth:`check`, which the network calls first), since a
    configuration can be changed in between (an attribute set directly,
    ``update``, or the keyword arguments of ``from_pretrained``, which
    transformers sets on the built configuration). Nothing is checked for a
    configuration changed on a network already built, nor for a changed
    configuration saved without building a network; such a save is refused
    when it is read if its fields are. Fields that transformers removes from
    ``to_dict()`` are outside the check.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a checked field has another value, an argument is
            unknown, a size is out of range, ``d_model`` is not ``n_heads``
            times an even per-head dimension, ``embed_rep_dim`` differs from
            ``d_model``, or a standard name and its field are both given with
            different values.
    """

    model_type = "flung"
    attribute_map = {  # noqa: RUF012 - transformers reads it as a class attribute
        "hidden_size": "d_model",
        "num_hidden_layers": "depth",
        "num_attention_heads": "n_heads",
    }

    def __init__(self, **kwargs: Any) -> None:
        arguments = dict(kwargs)
        for standard, field in self.attribute_map.items():
            if standard in arguments:
                value = arguments.pop(standard)
                if field in arguments and arguments[field] != value:
                    raise ValueError(
                        f"{standard} ({value!r}) and {field} "
                        f"({arguments[field]!r}) name the same field with "
                        "different values"
                    )
                arguments[field] = value
        values = dict(_DEFAULTS)
        if "model_type" not in arguments and "d_model" in arguments:
            values["embed_rep_dim"] = arguments["d_model"]
        values.update(arguments)
        passed = {
            key: values.pop(key) for key in _HANDLED_BY_TRANSFORMERS & set(values)
        }
        network_sizes(
            {**values, **{k: v for k, v in passed.items() if k in _PUBLISHER_FIELDS}}
        )
        for key, value in values.items():
            if key not in _NOT_STORED:
                setattr(self, key, value)
        super().__init__(**passed)

    def check(self) -> None:
        """Refuse the fields ``to_dict()`` exposes as the configuration's
        arguments would be refused: a checked field at another value, an
        unknown field, or a size out of range or inconsistent with the
        others.

        Raises:
            TypeError: If a size is not an integer.
            ValueError: As the configuration's arguments.
        """
        network_sizes(
            {
                key: value
                for key, value in self.to_dict().items()
                if key not in TRANSFORMERS_FIELDS
            }
        )

    @property
    def intermediate_size(self) -> int:
        """The width of the gated MLP: ``swiglu_mult`` times ``d_model``,
        rounded up to a multiple of 64."""
        return _intermediate_size(self.swiglu_mult, self.d_model)
