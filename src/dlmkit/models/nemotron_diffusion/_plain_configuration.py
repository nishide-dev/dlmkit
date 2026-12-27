"""The configuration of Nemotron-Labs-Diffusion under the publishers'
``model_type`` and field names (private)."""

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from transformers import PreTrainedConfig
from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

from dlmkit.models._config import check_published, refuse_causal
from dlmkit.models.llada._plain_configuration import (
    _ATTACHED_WHILE_LOADING,
    _LOADING_ARGUMENTS,
)

_NEMOTRON_DIFFUSION_READ = frozenset(
    {
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "max_position_embeddings",
        "rms_norm_eps",
        "rope_parameters",
        "attention_dropout",
        "initializer_range",
        "mask_token_id",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    }
)
_NEMOTRON_DIFFUSION_REFUSED: dict[str, object] = {
    # The other paradigms change the network call: "block_diff" attends with
    # the two-stream block mask of training, "autoregressive" causally.
    "dlm_paradigm": "bidirectional",
    "attention_bias": False,
    "mlp_bias": False,
    "sliding_window": None,
    "tie_word_embeddings": False,
}
_NEMOTRON_DIFFUSION_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # The distributed precision; the dtype is chosen at loading.
        "torch_dtype",
        # The attention implementation is chosen at loading.
        "attn_implementation",
        # The port runs without a cache (a training and denoising network).
        "use_cache",
        # The publishers' training (loss weights, the block length of the
        # block-diffusion training, per-rank mask ratios); the block length
        # of their decoding is an argument of their routine.
        "ar_loss_weight",
        "dlm_loss_weight",
        "block_size",
        "dp_varying_mask_ratio",
    }
)

# The conversion's rules, but for tie_word_embeddings: the conversion refuses
# True, and this network takes it as transformers' models do.
_READ = _NEMOTRON_DIFFUSION_READ | {"tie_word_embeddings"}
_REFUSED = {
    key: value
    for key, value in _NEMOTRON_DIFFUSION_REFUSED.items()
    if key != "tie_word_embeddings"
}
_IGNORED = _NEMOTRON_DIFFUSION_IGNORED

_PUBLISHER_FIELDS = _READ | set(_REFUSED) | _IGNORED

TRANSFORMERS_FIELDS = (
    frozenset(PreTrainedConfig().to_dict())
    | _LOADING_ARGUMENTS
    | _ATTACHED_WHILE_LOADING
) - _PUBLISHER_FIELDS
"""The fields of transformers' base configuration plus the loading fields, as
the plain LLaDA configuration lists them, but for the publishers' fields among
them (``torch_dtype`` and ``attn_implementation`` are two here). They are
handed to ``PreTrainedConfig`` (and not checked further)."""

DLMKIT_FIELDS = frozenset({"is_causal"})
"""DLMKit's own field, which its save writes and a publisher's file lacks."""

# Not stored: model_type is the class's, _name_or_path is set at loading.
_NOT_STORED = frozenset({"model_type", "_name_or_path"})

# A serialised configuration (one with a model_type: a file or to_dict()) is
# read as the conversion of a published configuration reads one: these fields
# are required, and a missing optional field takes the conversion's value.
_REQUIRED = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "max_position_embeddings",
    "rms_norm_eps",
    "rope_parameters",
    "mask_token_id",
)
_SERIALISED_FALLBACKS: dict[str, Any] = {
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "pad_token_id": None,
    "bos_token_id": None,
    "eos_token_id": None,
}

# The rotary embedding of a configuration built in code without one: the
# published 8B Instruct model's.
_DEFAULT_ROPE: dict[str, Any] = {
    "rope_type": "yarn",
    "rope_theta": 1_000_000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 16384,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1,
}


def _check_required(given: Mapping[str, Any]) -> None:
    missing = [key for key in _REQUIRED if key not in given]
    if missing:
        raise ValueError(f"the configuration lacks required fields: {missing}")


def _check_is_causal(value: object) -> None:
    if not isinstance(value, bool):
        # A None would leave transformers' masks causal.
        raise TypeError(f"is_causal must be a bool, got {value!r}")
    refuse_causal("NemotronLabsDiffusionConfig", value)


class NemotronLabsDiffusionConfig(Ministral3Config):
    """The configuration of the Nemotron-Labs-Diffusion network under the
    publishers' field names (``model_type`` ``"nemotron_labs_diffusion"``),
    as in the ``config.json`` of the published models.

    A ``Ministral3Config``, whose field names are the publishers', with
    ``mask_token_id`` and DLMKit's ``is_causal`` (only False: attention is
    bidirectional, and causal attention is asked for per call, through the
    attention structure).

    Built in code (no ``model_type`` among the arguments, as transformers
    builds it with ``cls()``), the fields take the values of the published 8B
    Instruct model by default. Read from a serialised form (a ``config.json``
    or a ``to_dict()``, which have a ``model_type``), the fields that the
    conversion of a published configuration requires must be there, and a
    missing optional field takes the conversion's value.

    The arguments are accounted for as that conversion accounts for the
    fields of a published ``config.json``:

    - the publishers' fields are read, checked (and refused unless at the
      value of the published models, which the network implements), or
      ignored as irrelevant to the network, by the same rules and with the
      same errors; the checked and ignored ones are kept as given, but for
      the two transformers handles itself: ``torch_dtype`` is read as
      ``dtype`` and saved under that name, and ``attn_implementation`` is the
      implementation the model is built with (the conversion ignores both; a
      loading argument of the same name reaches the configuration as the
      file's field does, so the two cannot be told apart) and is not saved;
    - the fields of transformers' own configuration
      (:data:`TRANSFORMERS_FIELDS`) go to ``PreTrainedConfig``;
    - DLMKit's own field (:data:`DLMKIT_FIELDS`);
    - any other argument is refused, since it may change the network.

    ``tie_word_embeddings`` is the one field with another rule than the
    conversion's, which refuses True: it is accepted from every source (code,
    a file, a keyword of ``from_pretrained``) with transformers' meaning. The
    network is built with one tensor for the input embedding and the output
    layer, and a save of it reads back so. The flag does not say that a loaded
    network is tied: when a checkpoint holds both tensors with different
    values, transformers warns and keeps them separate, and the flag stays
    True.

    The configuration cannot tell whether a serialised form comes from a
    publisher or from its own save: a publisher's file with a field of
    transformers' or DLMKit's own is accepted.

    The checks run when a configuration is built and when a network is built
    from it (:meth:`check`, which the network calls first), since a
    configuration can be changed in between (an attribute set directly,
    ``update``, or the keyword arguments of ``from_pretrained``, which
    transformers sets on the built configuration). Nothing is checked for a
    configuration changed on a network already built, nor for a changed
    configuration saved without building a network; such a save is refused
    when it is read if its fields are. Fields that transformers removes from
    ``to_dict()`` are outside the check, which is not a proof that the network
    can be built and run. The sizes, the rotary settings and
    the token ids are checked by transformers only: the types of the fields, as
    in the conversion, and transformers' own checks of the whole configuration,
    which the conversion does not run (it reads an odd ``head_dim`` or
    incomplete ``rope_parameters``, refused here).

    Raises:
        TypeError: If ``is_causal`` is not a bool.
        ValueError: If a checked field has another value, an argument is
            unknown, a serialised form lacks a required field, or
            ``is_causal`` is true. transformers' checks raise errors of their
            own.
    """

    model_type = "nemotron_labs_diffusion"

    # The values of a configuration built in code: the published 8B Instruct
    # model's.
    vocab_size: int = 131072
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 34
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-5
    use_cache: bool = False
    pad_token_id: int | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 11
    mask_token_id: int = 100
    is_causal: bool = False

    def __init__(self, **kwargs: Any) -> None:
        arguments = dict(kwargs)
        passed = {
            key: arguments.pop(key) for key in TRANSFORMERS_FIELDS & set(arguments)
        }
        own = {key: arguments.pop(key) for key in DLMKIT_FIELDS & set(arguments)}
        serialised = "model_type" in arguments
        check_published(arguments, _READ, _REFUSED, _IGNORED)
        values: dict[str, Any] = {
            field.name: field.default
            for field in fields(NemotronLabsDiffusionConfig)
            if field.name in _PUBLISHER_FIELDS | DLMKIT_FIELDS
        }
        if serialised:
            _check_required(arguments)
            values.update(_SERIALISED_FALLBACKS)
        values.update(own)
        _check_is_causal(values["is_causal"])
        values.update(
            {key: value for key, value in arguments.items() if key not in _NOT_STORED}
        )
        rope = values["rope_parameters"]
        # Copied, since transformers completes the dictionary in place. A
        # serialised None is refused, as by the conversion.
        values["rope_parameters"] = dict(
            _DEFAULT_ROPE if rope is None and not serialised else rope
        )
        super().__init__(**values, **passed)

    def check(self) -> None:
        """Refuse a changed configuration that the constructor would refuse or
        complete, as far as its serialised view shows it.

        It checks the fields ``to_dict()`` exposes (a checked field at another
        value, an unknown field, a required field that is gone, a causal
        configuration, rotary settings without a type or a base) and runs
        transformers' checks of the whole configuration (``validate``). It
        does not see the fields transformers removes from ``to_dict()``, and
        passes values that the constructor also accepts and the network cannot
        use (a number of heads that does not fit the key-value heads, an
        unknown ``rope_type``).

        Raises:
            TypeError: If ``is_causal`` is not a bool.
            ValueError: As the configuration's arguments. transformers' checks
                raise errors of their own.
        """
        published = {
            key: value
            for key, value in self.to_dict().items()
            if key not in TRANSFORMERS_FIELDS | DLMKIT_FIELDS
        }
        check_published(published, _READ, _REFUSED, _IGNORED)
        _check_required(published)
        _check_is_causal(self.is_causal)
        # The constructor completes these; the network reads them.
        rope: Mapping[str, Any] = self.rope_parameters or {}
        absent = [key for key in ("rope_type", "rope_theta") if rope.get(key) is None]
        if absent:
            raise ValueError(f"rope_parameters lacks required keys: {absent}")
        self.validate()
