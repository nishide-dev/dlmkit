"""The configuration of Dream under the publishers' ``model_type`` and field
names (private)."""

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from transformers import PreTrainedConfig
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

from dlmkit.models._config import check_published, refuse_causal
from dlmkit.models.llada._plain_configuration import (
    _ATTACHED_WHILE_LOADING,
    _LOADING_ARGUMENTS,
)

_DREAM_READ = frozenset(
    {
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "hidden_act",
        "max_position_embeddings",
        "max_window_layers",
        "rms_norm_eps",
        "rope_theta",
        "attention_dropout",
        "initializer_range",
        "mask_token_id",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    }
)
_DREAM_REFUSED: dict[str, object] = {
    "use_sliding_window": False,
    "rope_scaling": None,
    "use_mrope": False,
    "tie_word_embeddings": False,
}
_DREAM_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # The distributed precision; the dtype is chosen at loading.
        "torch_dtype",
        # The port runs without a cache (a training and denoising network).
        "use_cache",
        # Without effect when use_sliding_window is off, which is required.
        "sliding_window",
    }
)

_PUBLISHER_FIELDS = _DREAM_READ | set(_DREAM_REFUSED) | _DREAM_IGNORED

TRANSFORMERS_FIELDS = (
    frozenset(PreTrainedConfig().to_dict())
    | _LOADING_ARGUMENTS
    | _ATTACHED_WHILE_LOADING
) - _PUBLISHER_FIELDS
"""The fields of transformers' base configuration plus the loading fields, as
the plain LLaDA configuration lists them, but for the publishers' fields among
them (``torch_dtype`` is one here). They are handed to ``PreTrainedConfig``
(and not checked further)."""

DLMKIT_FIELDS = frozenset({"shift_logits", "is_causal"})
"""DLMKit's own fields, which its save writes and a publisher's file lacks."""

# Not stored: model_type is the class's, _name_or_path is set at loading, and
# rope_scaling, which transformers deprecates, is None (checked).
_NOT_STORED = frozenset({"model_type", "_name_or_path", "rope_scaling"})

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
    "hidden_act",
    "max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "mask_token_id",
)
_SERIALISED_FALLBACKS: dict[str, Any] = {
    "max_window_layers": 28,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "pad_token_id": None,
    "bos_token_id": None,
    "eos_token_id": None,
}


def _check_own(shift_logits: object, is_causal: object) -> None:
    """The checks of DLMKit's own fields.

    Raises:
        TypeError: If one is not a bool (a None ``is_causal`` would leave
            transformers' masks causal).
        ValueError: If ``is_causal`` is true.
    """
    for name, value in (("shift_logits", shift_logits), ("is_causal", is_causal)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a bool, got {value!r}")
    refuse_causal("DreamConfig", is_causal)


def _missing(fields_given: Mapping[str, Any]) -> None:
    missing = [key for key in _REQUIRED if key not in fields_given]
    if missing:
        raise ValueError(f"the configuration lacks required fields: {missing}")


class DreamConfig(Qwen2Config):
    """The configuration of the Dream network under the publishers' field
    names (``model_type`` ``"Dream"``), as in the ``config.json`` of the
    published Dream-7B and DiffuCoder-7B models.

    A ``Qwen2Config``, whose field names are the publishers', with
    ``mask_token_id`` and DLMKit's ``shift_logits`` and ``is_causal`` (only
    False: attention is bidirectional).

    The published network's output at position ``i`` is its prediction for
    position ``i + 1`` (the convention it inherits from autoregressive
    initialisation). With ``shift_logits`` every row is moved one position to
    the right, so that the output at ``i`` is the prediction for ``i`` as
    every DLMKit network's is. Each row's first valid position receives the
    network's own output there (position 0 without padding, as in the
    publishers' generation routine; the first token after left padding,
    rather than the output of a padded query).

    transformers keeps the rotary embedding in ``rope_parameters`` and a type
    per layer in ``layer_types``, and its network reads them there. The
    publishers' files have neither, so ``to_dict()`` and the saved
    ``config.json`` hold ``rope_theta`` instead, and no ``layer_types``, which
    follow from the other fields. The publishers' ``rope_scaling`` (None) is
    read and not written: transformers deprecates the field, and a file
    without it means the same. ``rope_theta`` reads and writes the value in
    ``rope_parameters``; ``rope_scaling`` as an attribute is transformers'
    alias of ``rope_parameters``. Two more fields
    are transformers' to handle: ``torch_dtype`` is read as ``dtype``, saved
    under that name, and is the precision ``from_pretrained`` loads in unless
    its ``dtype`` argument gives another (the published files say
    ``bfloat16``); ``sliding_window`` is None whatever is given, since
    ``use_sliding_window`` is off.

    Built in code (no ``model_type`` among the arguments, as transformers
    builds it with ``cls()``), the fields take the published 7B values by
    default. Read from a serialised form (a ``config.json`` or a
    ``to_dict()``, which have a ``model_type``), the fields that the
    conversion of a published configuration requires must be there, and a
    missing optional field takes the conversion's value.

    The arguments are accounted for as that conversion accounts for the
    fields of a published ``config.json``:

    - the publishers' fields are read, checked (and refused unless at the
      value of the published models, which the network implements), or
      ignored as irrelevant to the network, by the conversion's lists of
      fields. A checked field at another value and an unknown field give the
      conversion's error. The values also go through transformers' typed
      fields, so some that the conversion accepts are refused here (an
      ignored ``use_cache`` that is not a bool, for example), and a missing
      required field is a ``ValueError``, where the conversion raises
      ``KeyError``. ``use_cache`` is kept as given, and the network runs its
      backbone without a cache of its own whatever it says;
    - the fields of transformers' own configuration
      (:data:`TRANSFORMERS_FIELDS`) go to ``PreTrainedConfig``;
    - DLMKit's own fields (:data:`DLMKIT_FIELDS`);
    - any other argument is refused, since it may change the network. That
      includes ``rope_parameters`` and ``layer_types``.

    The configuration cannot tell whether a serialised form comes from a
    publisher or from its own save: a publisher's file with a field of
    transformers' or of DLMKit's own is accepted.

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
        TypeError: If ``shift_logits`` or ``is_causal`` is not a bool.
        ValueError: If a checked field has another value, an argument is
            unknown, a serialised form lacks a required field, or
            ``is_causal`` is true.
        huggingface_hub.errors.StrictDataclassError: If a value does not have
            the type of transformers' field, as in every ``Qwen2Config``.
    """

    model_type = "Dream"
    # Read by transformers when the configuration gives no rope_theta.
    default_theta = 1_000_000.0

    # The values of a configuration built in code: the published 7B models'.
    vocab_size: int = 152064
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int | None = 4
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    use_cache: bool = False
    pad_token_id: int | None = 151643
    bos_token_id: int | None = 151643
    eos_token_id: int | list[int] | None = 151643
    mask_token_id: int = 151666
    shift_logits: bool = True
    is_causal: bool = False

    def __init__(self, **kwargs: Any) -> None:
        arguments = dict(kwargs)
        passed = {
            key: arguments.pop(key) for key in TRANSFORMERS_FIELDS & set(arguments)
        }
        own = {key: arguments.pop(key) for key in DLMKIT_FIELDS & set(arguments)}
        check_published(arguments, _DREAM_READ, _DREAM_REFUSED, _DREAM_IGNORED)
        values: dict[str, Any] = {
            field.name: field.default
            for field in fields(DreamConfig)
            if field.name in _PUBLISHER_FIELDS | DLMKIT_FIELDS
        }
        if "model_type" in arguments:
            _missing(arguments)
            values.update(_SERIALISED_FALLBACKS)
        values.update(own)
        _check_own(values["shift_logits"], values["is_causal"])
        # transformers builds rope_parameters from rope_theta.
        values.update(
            {key: value for key, value in arguments.items() if key not in _NOT_STORED}
        )
        super().__init__(**values, **passed)

    @property
    def rope_theta(self) -> Any:
        """The base of the rotary embedding, held in ``rope_parameters``."""
        parameters = self.rope_parameters
        if not parameters or "rope_theta" not in parameters:
            # As for an attribute that is not set, which is how transformers
            # asks whether a configuration has a value of its own.
            raise AttributeError("rope_parameters holds no rope_theta")
        return parameters["rope_theta"]

    @rope_theta.setter
    def rope_theta(self, value: Any) -> None:
        self.rope_parameters = {**(self.rope_parameters or {}), "rope_theta": value}

    def to_dict(self) -> dict[str, Any]:
        """The fields under the publishers' names: ``rope_theta`` for
        transformers' ``rope_parameters``, and ``layer_types`` only when a
        layer has another type than full attention. A state that
        the publishers' fields cannot describe is kept visible (another rotary
        embedding in ``rope_scaling``), so that it is refused when it is read
        or checked."""
        output = super().to_dict()
        rope = dict(output.pop("rope_parameters", None) or {})
        if "rope_theta" in rope:
            output["rope_theta"] = rope.pop("rope_theta")
        if rope not in ({}, {"rope_type": "default"}):
            output["rope_scaling"] = rope
        if all(kind == "full_attention" for kind in output.get("layer_types") or ()):
            output.pop("layer_types", None)
        return output

    def check(self) -> None:
        """Refuse the fields ``to_dict()`` exposes as the configuration's
        arguments would be refused: a checked field at another value, an
        unknown field, a required field that is gone, or a causal
        configuration. Fields transformers removes from ``to_dict()`` are not
        seen.

        Raises:
            TypeError: If ``shift_logits`` or ``is_causal`` is not a bool.
            ValueError: As the configuration's arguments.
        """
        published = {
            key: value
            for key, value in self.to_dict().items()
            if key not in TRANSFORMERS_FIELDS | DLMKIT_FIELDS
        }
        check_published(published, _DREAM_READ, _DREAM_REFUSED, _DREAM_IGNORED)
        _missing(published)
        _check_own(self.shift_logits, self.is_causal)

    def _restore_derived(self) -> None:
        """Set again what transformers' network reads and ``to_dict()``
        leaves out, from the fields it follows from: full attention for each
        of ``num_hidden_layers`` layers, and the default rotary type. A field
        changed after the configuration was built leaves them behind. For a
        configuration that :meth:`check` accepts, whose layer types and
        rotary type are then those or absent, the result is what its save
        reads back as."""
        self.layer_types = ["full_attention"] * self.num_hidden_layers
        self.rope_parameters = {"rope_type": "default", "rope_theta": self.rope_theta}
