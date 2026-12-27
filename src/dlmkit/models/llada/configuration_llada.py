"""The configuration of LLaDA under the publishers' field names (private)."""

import math
import operator
from collections.abc import Mapping
from typing import Any, SupportsFloat, SupportsIndex

from transformers import PreTrainedConfig

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._config import check_published

_LLADA_READ = frozenset(
    {
        "d_model",
        "embedding_size",
        "vocab_size",
        "mlp_hidden_size",
        "mlp_ratio",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "rms_norm_eps",
        "rope_theta",
        "max_sequence_length",
        "mask_token_id",
        "rope_full_precision",
        "init_std",
        "pad_token_id",
        "eos_token_id",
    }
)
_LLADA_REFUSED: dict[str, object] = {
    "activation_type": "silu",
    "alibi": False,
    "attention_layer_norm": False,
    "block_type": "llama",
    "block_group_size": 1,
    "include_bias": False,
    "include_qkv_bias": False,
    "input_emb_norm": False,
    "layer_norm_type": "rms",
    "layer_norm_with_affine": True,
    "bias_for_layer_norm": False,
    "multi_query_attention": None,
    "rope": True,
    "scale_logits": False,
    "weight_tying": False,
    "attention_dropout": 0.0,
    "residual_dropout": 0.0,
    "embedding_dropout": 0.0,
    "clip_qkv": None,
    # Also where the publishers' network builds its rotary table: on the
    # CPU for "meta", which the port reproduces.
    "init_device": "meta",
}
_LLADA_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # Without effect when ALiBi or the attention normalisation is off,
        # which the refused fields require.
        "alibi_bias_max",
        "attention_layer_norm_with_affine",
        # Initialisation of fresh weights, irrelevant to loaded ones
        # (init_std is read as initializer_range).
        "init_cutoff_factor",
        "init_fn",
        # The publishers' training precision; the dtype is chosen at loading.
        "precision",
        # A kernel library of the publishers' network, not its function.
        "flash_attention",
        # The publishers' network has no cache either.
        "use_cache",
    }
)

_PUBLISHER_FIELDS = _LLADA_READ | set(_LLADA_REFUSED) | _LLADA_IGNORED

# The arguments that PreTrainedConfig.from_dict moves from from_pretrained's
# keyword arguments into the configuration's.
_LOADING_ARGUMENTS = frozenset(
    {
        "attn_implementation",
        "experts_implementation",
        "name_or_path",
        "num_labels",
        "torch_dtype",
    }
)
# The fields PreTrainedModel.from_pretrained sets on the configuration
# between building it and building the model, and which to_dict() keeps.
_ATTACHED_WHILE_LOADING = frozenset({"quantization_config", "fusion_config"})

TRANSFORMERS_FIELDS = (
    frozenset(PreTrainedConfig().to_dict())
    | _LOADING_ARGUMENTS
    | _ATTACHED_WHILE_LOADING
) - _PUBLISHER_FIELDS
"""The fields of transformers' base configuration plus the loading fields
listed: those ``PreTrainedConfig().to_dict()`` has; the arguments that
``PreTrainedConfig.from_dict`` moves from ``from_pretrained``'s keyword
arguments into the configuration's (``attn_implementation``,
``experts_implementation``, ``name_or_path``, ``num_labels``,
``torch_dtype``); and the fields ``from_pretrained`` sets on the
configuration before it builds the model (``quantization_config``,
``fusion_config``). The publishers' fields among them are left to their
rules. They are handed to ``PreTrainedConfig`` (and not checked further)."""

DLMKIT_FIELDS = frozenset({"exact_attention_kernel", "tie_word_embeddings"})
"""DLMKit's own fields, which its save writes and a publisher's file lacks."""

# The publishers' fields that transformers keeps itself, and those that are
# not stored (model_type is the class's, _name_or_path is set at loading).
_KEPT_BY_TRANSFORMERS = frozenset({"architectures", "transformers_version", "auto_map"})
_NOT_STORED = frozenset({"model_type", "_name_or_path"})

# The values of a configuration built in code: the published 8B models'.
_DEFAULTS: dict[str, Any] = {
    "d_model": 4096,
    "n_layers": 32,
    "n_heads": 32,
    "n_kv_heads": None,
    "mlp_hidden_size": 12288,
    "mlp_ratio": 4,
    "embedding_size": 126464,
    "vocab_size": 126464,
    "max_sequence_length": 4096,
    "rms_norm_eps": 1e-5,
    "rope_theta": 500000.0,
    "rope_full_precision": True,
    "mask_token_id": 126336,
    "pad_token_id": 126081,
    "eos_token_id": 126081,
    "init_std": 0.02,
    "exact_attention_kernel": True,
    "tie_word_embeddings": False,
}

# A serialised configuration (one with a model_type: a file or to_dict()) is
# read as the conversion of a published configuration reads one: these
# fields are required, a missing optional field takes the conversion's
# value, and of each pair of alternatives one must be set.
_REQUIRED = (
    "d_model",
    "n_layers",
    "n_heads",
    "rms_norm_eps",
    "rope_theta",
    "max_sequence_length",
    "mask_token_id",
)
_ALTERNATIVES = (("mlp_hidden_size", "mlp_ratio"), ("embedding_size", "vocab_size"))
_SERIALISED_FALLBACKS: dict[str, Any] = {
    "n_kv_heads": None,
    "mlp_hidden_size": None,
    "mlp_ratio": None,
    "embedding_size": None,
    "vocab_size": None,
    "rope_full_precision": True,
    "pad_token_id": None,
    "eos_token_id": None,
    "init_std": 0.02,
    "exact_attention_kernel": True,
    "tie_word_embeddings": False,
}


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be finite and above 0, got {value!r}")
    return number


def _token_id(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return operator.index(value)


def _flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {value!r}")
    return value


def _validated(fields: Mapping[str, Any]) -> dict[str, Any]:
    """The checked values of the network's fields (``n_kv_heads`` None
    becomes ``n_heads``).

    Raises:
        TypeError: If a size is not an integer or a real number, or a flag
            is not a bool.
        ValueError: If a size is out of range (of each pair of
            alternatives, the first set one, or the value the conversion
            computes from the second), the heads do not divide the widths,
            the mask token is outside the embedding, or
            ``tie_word_embeddings`` is not False.
    """
    d_model = positive_int("d_model", fields["d_model"])
    heads = positive_int("n_heads", fields["n_heads"])
    kv = fields["n_kv_heads"]
    kv_heads = heads if kv is None else positive_int("n_kv_heads", kv)
    if d_model % heads != 0 or (d_model // heads) % 2 != 0:
        raise ValueError(
            f"d_model ({d_model}) must be n_heads ({heads}) times an even "
            "per-head dimension"
        )
    if heads % kv_heads != 0:
        raise ValueError(f"n_kv_heads ({kv_heads}) must divide n_heads ({heads})")
    # Of each pair of alternatives, the first set (truthy) one is read, and
    # the other is kept as given: the same expressions and checks as the
    # conversion of a published configuration.
    positive_int(
        "intermediate_size",
        fields["mlp_hidden_size"] or fields["mlp_ratio"] * fields["d_model"],
    )
    network_vocab = check_vocab_size(fields["embedding_size"] or fields["vocab_size"])
    mask = _token_id("mask_token_id", fields["mask_token_id"])
    if not 0 <= mask < network_vocab:
        raise ValueError(
            f"mask_token_id ({mask}) must be in [0, {network_vocab}) (the "
            "embedding size)"
        )
    tie = fields["tie_word_embeddings"]
    if tie is not False:
        raise ValueError(
            "tie_word_embeddings must be False (the LLaDA network's output layer "
            f"is not tied to its input embedding), got {tie!r}"
        )
    return {
        "d_model": d_model,
        "n_layers": positive_int("n_layers", fields["n_layers"]),
        "n_heads": heads,
        "n_kv_heads": kv_heads,
        "mlp_hidden_size": fields["mlp_hidden_size"],
        "mlp_ratio": fields["mlp_ratio"],
        "embedding_size": fields["embedding_size"],
        "vocab_size": fields["vocab_size"],
        "max_sequence_length": positive_int(
            "max_sequence_length", fields["max_sequence_length"]
        ),
        "rms_norm_eps": _positive_float("rms_norm_eps", fields["rms_norm_eps"]),
        "rope_theta": _positive_float("rope_theta", fields["rope_theta"]),
        "rope_full_precision": _flag(
            "rope_full_precision", fields["rope_full_precision"]
        ),
        "mask_token_id": mask,
        # Passed through unchanged, as the conversion passes them to
        # transformers (which allows, for example, a list of ids).
        "pad_token_id": fields["pad_token_id"],
        "eos_token_id": fields["eos_token_id"],
        "init_std": _positive_float("init_std", fields["init_std"]),
        "exact_attention_kernel": _flag(
            "exact_attention_kernel", fields["exact_attention_kernel"]
        ),
        "tie_word_embeddings": False,
    }


class LLaDAConfig(PreTrainedConfig):
    """The configuration of the LLaDA network under the publishers' field
    names (``model_type`` ``"llada"``), as in the ``config.json`` of the
    published LLaDA-8B models.

    The fields are stored under the publishers' names, so the saved
    ``config.json`` has them: ``d_model``, ``n_layers``, ``n_heads``,
    ``n_kv_heads`` (None: ``n_heads``), ``mlp_hidden_size`` (else
    ``mlp_ratio`` times ``d_model``), ``mlp_ratio``, ``embedding_size`` (the
    network's vocabulary; else ``vocab_size``), ``vocab_size``,
    ``max_sequence_length``, ``rms_norm_eps``, ``rope_theta``,
    ``rope_full_precision``, ``mask_token_id``, ``pad_token_id``,
    ``eos_token_id``, ``init_std``; and DLMKit's ``exact_attention_kernel``
    (below) and ``tie_word_embeddings`` (only False). transformers' standard names read
    and write them through ``attribute_map`` (``hidden_size``,
    ``num_hidden_layers``, ``num_attention_heads``, ``num_key_value_heads``,
    ``max_position_embeddings``, ``initializer_range``); a standard name and
    its field given together with different values are refused.
    ``intermediate_size`` is a property that is not saved.

    ``exact_attention_kernel`` (True by default) excludes torch's
    memory-efficient attention backend from the network's attention calls, as
    the publishers' network does (it disables that backend for the whole
    process when it is built). With padding, another backend is otherwise
    chosen and the bfloat16 logits differ from the publishers' in the last
    bits. The network sets torch's process-wide backend flags with
    ``torch.nn.attention.sdpa_kernel`` for the duration of each attention call
    and restores them afterwards; meanwhile other threads of the process see
    the restricted setting, so with this option the model must not run
    concurrently with other attention calls in the same process. False: the
    attention calls leave the flags alone (results may differ from the
    publishers' in the last bits).

    Built in code (no ``model_type`` among the arguments, as transformers
    builds it with ``cls()``), the fields take the published 8B values by
    default, except that the first member of a pair of alternatives
    (``mlp_hidden_size`` or ``mlp_ratio``, ``embedding_size`` or
    ``vocab_size``) is unset when only the second is given, so that the
    given one is selected. Read from a serialised form (a ``config.json`` or a
    ``to_dict()``, which have a ``model_type``), the fields that the
    conversion of a published configuration requires must be there, and a
    missing optional field takes the conversion's value.

    The arguments are accounted for as that conversion accounts for the
    fields of a published ``config.json``:

    - the publishers' fields are read, checked (and refused unless at the
      value of the published models, which the network implements), or
      ignored as irrelevant to the network, by the same rules and with the
      same errors; the checked and ignored ones are kept as given;
    - the fields of transformers' own configuration
      (:data:`TRANSFORMERS_FIELDS`) go to ``PreTrainedConfig``;
    - DLMKit's own fields (:data:`DLMKIT_FIELDS`);
    - any other argument is refused, since it may change the network.

    The configuration cannot tell whether a serialised form comes from a
    publisher or from its own save: a publisher's file with a field of the
    last two groups is accepted.

    The checks run when a configuration is built and when a network is
    built from it (:meth:`check`, which the network calls first). A
    configuration object can be changed after it is built (an attribute set
    directly, ``update``, or the keyword arguments of ``from_pretrained``,
    which transformers sets on the built configuration, so
    ``LLaDAConfig.from_pretrained(path, weight_tying=True)`` returns the
    changed configuration) into a state its arguments would be refused in;
    the network refuses to be built from it. Nothing is checked for a
    configuration changed or replaced on a network already built, nor for
    a changed configuration saved without building a network: such a save
    may describe other weights, and is refused when it is read if its
    fields are. :meth:`check` examines what ``to_dict()`` exposes, so the
    fields transformers removes from it are outside the check: its
    transient fields (``_commit_hash``, ``_attn_implementation_internal``,
    ``_experts_implementation_internal``, ``_is_quantized``,
    ``distributed_config``, ``_auto_class``, ``_post_init_done`` and the
    others its ``_remove_keys_not_serialized`` lists), allowed on purpose,
    and any field set under one of those names.

    Raises:
        TypeError: If a size is not an integer or a real number, or a flag
            is not a bool.
        ValueError: If a checked field has another value, an argument is
            unknown, a serialised form lacks a required field, a size is out
            of range, the heads do not divide the widths, the mask token is
            outside the embedding, a standard name and its field are both
            given with different values, or ``tie_word_embeddings`` is not
            False.
    """

    model_type = "llada"
    attribute_map = {  # noqa: RUF012 - transformers reads it as a class attribute
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "num_key_value_heads": "n_kv_heads",
        "max_position_embeddings": "max_sequence_length",
        "initializer_range": "init_std",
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
        serialised = "model_type" in arguments
        passed = {
            key: arguments.pop(key)
            for key in (TRANSFORMERS_FIELDS | _KEPT_BY_TRANSFORMERS) & set(arguments)
        }
        own = {key: arguments.pop(key) for key in DLMKIT_FIELDS & set(arguments)}
        check_published(arguments, _LLADA_READ, _LLADA_REFUSED, _LLADA_IGNORED)
        if serialised:
            missing = [key for key in _REQUIRED if key not in arguments]
            missing += [
                " or ".join(pair)
                for pair in _ALTERNATIVES
                if not arguments.get(pair[0]) and pair[1] not in arguments
            ]
            if missing:
                raise ValueError(f"the configuration lacks required fields: {missing}")
            values = {**_DEFAULTS, **_SERIALISED_FALLBACKS}
        else:
            values = dict(_DEFAULTS)
            for first, second in _ALTERNATIVES:
                # The default of a pair's first member stands only when
                # neither member is given; a given second member is then
                # selected as the conversion selects it.
                if first not in arguments and second in arguments:
                    values[first] = None
        values.update(
            {key: arguments.pop(key) for key in _DEFAULTS if key in arguments}
        )
        values.update(own)
        for key, value in _validated(values).items():
            setattr(self, key, value)
        for key, value in arguments.items():
            if key not in _NOT_STORED:
                # A checked or an ignored field of the publishers, kept under
                # its name and value so that the saved file has it.
                setattr(self, key, value)
        super().__init__(**passed)
        self.check()

    def check(self) -> None:
        """Refuse the fields ``to_dict()`` exposes as the configuration's
        arguments would be refused: a checked field at another value, an
        unknown field, or a value out of range or inconsistent with the
        others. Fields transformers removes from ``to_dict()`` are not seen
        (the class docstring lists them).

        Raises:
            TypeError: If a size is not an integer or a real number, or a
                flag is not a bool.
            ValueError: As the configuration's arguments.
        """
        fields = self.to_dict()
        check_published(
            {
                key: value
                for key, value in fields.items()
                if key not in TRANSFORMERS_FIELDS | DLMKIT_FIELDS
            },
            _LLADA_READ,
            _LLADA_REFUSED,
            _LLADA_IGNORED,
        )
        values = {key: getattr(self, key) for key in _DEFAULTS}
        if values["n_kv_heads"] is None:
            raise ValueError("n_kv_heads must be set (None is read only when built)")
        _validated(values)

    @property
    def network_vocab_size(self) -> int:
        """The size of the network's embedding and output layer:
        ``embedding_size``, else ``vocab_size``."""
        return self.embedding_size or self.vocab_size

    @property
    def intermediate_size(self) -> int:
        """The width of the feed-forward layer: ``mlp_hidden_size``, else
        ``mlp_ratio`` times ``d_model``."""
        return self.mlp_hidden_size or self.mlp_ratio * self.d_model
