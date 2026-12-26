"""The configuration of Nemotron-Labs-Sigma under the publisher's
``model_type`` and field names (private)."""

import copy
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from transformers import PreTrainedConfig

from dlmkit.models.llada._plain_configuration import (
    _ATTACHED_WHILE_LOADING,
    _LOADING_ARGUMENTS,
)
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronSigmaConfig,
)
from dlmkit.models.nemotron_sigma.published import (
    _IGNORED,
    _READ,
    _REFUSED,
    nemotron_sigma_config_from_published,
)

_PUBLISHER_FIELDS = _READ | set(_REFUSED) | _IGNORED

# Every field that transformers handles itself. The publisher's files have
# several of them (torch_dtype, architectures, auto_map).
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

# Not stored: model_type is the class's, _name_or_path is set at loading, and
# the two older names of the rotary settings, checked to be the same values,
# are in rope_parameters.
_NOT_STORED = frozenset({"model_type", "_name_or_path", "rope_scaling", "rope_theta"})

# The values a field that is absent takes: the conversion's.
_DEFAULTS: dict[str, Any] = {
    **{
        field.name: field.default
        for field in fields(NemotronSigmaConfig)
        if field.name in _READ
    },
    **{key: value for key, value in _REFUSED.items() if key not in _NOT_STORED},
}
_PARAMETERIZATION = "projected_bernstein"

# None in the configuration of a checkpoint that is not distilled, whose
# published file lacks them; the conversion takes them absent, not null.
_ABSENT_WHEN_NONE = ("native_family", "native_nfe")


def _converted(values: Mapping[str, Any]) -> NemotronSigmaConfig:
    """The conversion of a published configuration, on ``values`` without
    transformers' own fields."""
    return nemotron_sigma_config_from_published(
        {
            key: value
            for key, value in values.items()
            if key not in TRANSFORMERS_FIELDS
            and not (key in _ABSENT_WHEN_NONE and value is None)
        }
    )


class NemotronLabsSigmaConfig(PreTrainedConfig):
    """The configuration of the Nemotron-Labs-Sigma network under the
    publisher's field names (``model_type`` ``"nemotron_labs_sigma"``), as in
    the ``config.json`` of ``nvidia/Nemotron-Labs-Sigma-*``.

    The fields are stored under the publisher's names, so the saved
    ``config.json`` has them. The rotary settings are the publisher's too:
    ``rope_parameters`` holds the nominal ``factor`` 16, in whose place the
    network computes with ``max_position_embeddings /
    original_max_position_embeddings``. The configuration of that computation
    is a separate object (:meth:`network_config`), so a save keeps the file's
    value. ``rope_scaling`` and ``rope_theta``, which the published files give
    beside ``rope_parameters`` with the same values, are checked and saved
    once, in ``rope_parameters``.

    A field that is absent takes the published 8B Base model's value, as in
    the conversion of a published configuration
    (``nemotron_sigma_config_from_published``). ``schedule_parameterization``
    must be present in a serialised form (a ``config.json`` or a
    ``to_dict()``, which have a ``model_type``), as for that conversion; built
    in code, it takes the published value.

    The arguments are accounted for as that conversion accounts for the
    fields of a published ``config.json``:

    - the publisher's fields are read, checked (and refused unless at the
      published values), or ignored as irrelevant to the network, by that
      conversion itself, with its errors; the checked and ignored ones are
      kept as given, but for those transformers handles itself
      (``torch_dtype`` is read as ``dtype`` and saved under that name);
    - ``native_family`` and ``native_nfe`` may be None, the values of a
      checkpoint that is not distilled: the published files lack the fields
      then, and a save of this class writes them as null;
    - the fields of transformers' own configuration
      (:data:`TRANSFORMERS_FIELDS`) go to ``PreTrainedConfig``;
    - any other argument is refused, since it may change the network.

    An ignored field has no effect here: ``initializer_range`` does not choose
    the initialisation of new weights, and ``include_ar_head`` true is kept
    although the model does not hold that head.

    The checks run when a configuration is built and when a network is built
    from it (which calls :meth:`network_config` first), since a configuration
    can be changed in between (an attribute set directly, ``update``, or the
    keyword arguments of ``from_pretrained``, which transformers sets on the
    built configuration). Nothing is checked for a configuration changed on a
    network already built (nor does the change reach the computation's
    configuration), nor for a changed configuration saved without building a
    network; such a save is refused when it is read if its fields are.

    transformers' logger may say that the nominal factor 16 "does not match
    the ratio implicitly set by other parameters" and is the one used, and
    that the computation's factor is below 1. Both are expected; the network
    uses the ratio.

    Raises:
        TypeError: If ``embed_dim`` or ``native_nfe`` is not an integer.
        ValueError: If a checked field has another value, an argument is
            unknown, ``schedule_parameterization`` is absent from a serialised
            form, or ``max_position_embeddings`` exceeds 16384. transformers'
            checks of the sizes raise errors of their own.
    """

    model_type = "nemotron_labs_sigma"
    ignore_keys_at_rope_validation = {"llama_4_scaling_beta"}  # noqa: RUF012 - transformers reads it as a class attribute

    def __init__(self, **kwargs: Any) -> None:
        values = copy.deepcopy(_DEFAULTS)
        if "model_type" not in kwargs:
            values["schedule_parameterization"] = _PARAMETERIZATION
        # Copied, since transformers completes the rotary settings in place.
        values.update(copy.deepcopy(kwargs))
        _converted(values)
        passed = {
            key: values.pop(key) for key in _HANDLED_BY_TRANSFORMERS & set(values)
        }
        for key, value in values.items():
            if key not in _NOT_STORED:
                setattr(self, key, value)
        super().__init__(**passed)

    def network_config(self) -> NemotronSigmaConfig:
        """The configuration of the computation, a new object: the sizes, with
        the rotary factor the network computes with.

        It refuses the fields ``to_dict()`` exposes as the configuration's
        arguments would be refused: a checked field at another value, an
        unknown field, or a size out of range.

        Raises:
            TypeError: As the configuration's arguments.
            ValueError: As the configuration's arguments.
        """
        return _converted(self.to_dict())
