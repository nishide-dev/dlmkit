"""Give each side of a comparison its own copy of the inputs, so that a call
that changes them in place cannot change what the other side reads."""

import copy
import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

from torch import Tensor

from tests.support.bits import same_values


def _contents(value: Any) -> Any:
    """``value`` with every object in it (a state, for example) as its type
    and its attributes, for :func:`same_values`, which compares tensors by
    their bits: the declared fields of a dataclass, and everything in the
    object's ``__dict__``, so attributes attached to it later too. Tensors,
    and what can be called (types, functions, modules), stay as they are."""
    if isinstance(value, Mapping):
        return {key: _contents(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_contents(item) for item in value)
    if isinstance(value, Tensor) or callable(value):
        return value
    attributes = dict(getattr(value, "__dict__", {}))
    if dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            attributes[field.name] = getattr(value, field.name)
    elif not hasattr(value, "__dict__"):
        return value
    return type(value), _contents(attributes)


def on_copies(value: Any, *calls: Callable[[Any], Any]) -> list[Any]:
    """What each call returns for a copy of ``value`` of its own. Fails when a
    call changes its copy, an attribute added to an object included."""
    results = []
    for index, call in enumerate(calls):
        own = copy.deepcopy(value)
        results.append(call(own))
        assert same_values(_contents(own), _contents(value)), (
            f"call {index} changed its inputs in place"
        )
    return results
