"""The configuration of FLUNG 8B under the publisher's ``model_type`` and
field names (private)."""

from typing import Any

from transformers import PreTrainedConfig

from dlmkit.models.flung.published import (
    _IGNORED,
    _READ,
    _REFUSED,
    _intermediate_size,
    flung_config_from_published,
)
from dlmkit.models.llada._plain_configuration import (
    _ATTACHED_WHILE_LOADING,
    _LOADING_ARGUMENTS,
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

    A field that is absent takes the published value, as in the conversion of
    a published configuration (``flung_config_from_published``), with one
    exception: built in code (no
    ``model_type`` among the arguments), ``embed_rep_dim`` takes the value of
    ``d_model``. In a serialised form (a ``config.json`` or a ``to_dict()``,
    which have a ``model_type``) it is 3584 whatever ``d_model`` is, the
    publisher's default.

    The arguments are accounted for as that conversion accounts for the
    fields of a published ``config.json``:

    - the publisher's fields are read, checked (and refused unless at the
      published value, which the network implements), or ignored as irrelevant
      to the network, by that conversion itself, with its errors; the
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
        flung_config_from_published(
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
        flung_config_from_published(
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
