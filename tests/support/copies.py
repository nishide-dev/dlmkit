"""Give each side of a comparison its own copy of the inputs, so that a call
that changes them in place cannot change what the other side reads."""

import copy
import dataclasses
from collections.abc import Callable
from typing import Any

from tests.support.bits import same_values


def _fields(value: Any) -> Any:
    """A state (a dataclass) as a mapping of its fields, which are then
    compared by their bits."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    return value


def on_copies(value: Any, *calls: Callable[[Any], Any]) -> list[Any]:
    """What each call returns for a copy of ``value`` of its own. Fails when a
    call changes its copy."""
    results = []
    for index, call in enumerate(calls):
        own = copy.deepcopy(value)
        results.append(call(own))
        assert same_values(_fields(own), _fields(value)), (
            f"call {index} changed its inputs in place"
        )
    return results
