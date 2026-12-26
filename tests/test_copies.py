"""The helper that gives each side of a comparison its own inputs."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.types import DiffusionState
from tests.support.copies import on_copies


def test_every_call_gets_the_same_values_in_its_own_tensors() -> None:
    given = {"x": torch.arange(4.0)}
    seen: list[dict[str, Tensor]] = []
    assert on_copies(given, seen.append, seen.append) == [None, None]
    pointers = {own["x"].data_ptr() for own in (given, *seen)}
    assert len(pointers) == 3
    assert all(torch.equal(own["x"], given["x"]) for own in seen)


@pytest.mark.parametrize("index", [0, 1])
def test_a_call_that_changes_its_inputs_is_reported(index: int) -> None:
    state = DiffusionState(x=torch.zeros(1, 3), t=torch.tensor([0.5]))

    def change(own: DiffusionState) -> None:
        own.x[0, 0] = 1.0

    calls = [lambda own: None, lambda own: None]
    calls[index] = change
    with pytest.raises(AssertionError, match=f"call {index} changed its inputs"):
        on_copies(state, *calls)
    assert not state.x.any()


def _noted_state() -> Any:
    """A state with attributes that its class does not declare."""
    state: Any = DiffusionState(x=torch.zeros(1, 3), t=torch.tensor([0.5]))
    state.note = "given"
    state.extra = torch.zeros(2)
    return state


def _add(own: Any) -> None:
    own.added = 1


def _remove(own: Any) -> None:
    del own.note


def _replace(own: Any) -> None:
    own.note = "changed"


def _flip_a_zeros_sign(own: Any) -> None:
    own.extra.neg_()


@pytest.mark.parametrize("change", [_add, _remove, _replace, _flip_a_zeros_sign])
@pytest.mark.parametrize("nested", [False, True], ids=["state", "in_a_dict"])
def test_a_change_of_an_undeclared_attribute_is_reported(
    change: Callable[[Any], None], nested: bool
) -> None:
    given: Any = {"states": [_noted_state()]} if nested else _noted_state()

    def call(own: Any) -> None:
        change(own["states"][0] if nested else own)

    on_copies(given, lambda own: None)
    with pytest.raises(AssertionError, match="call 0 changed its inputs"):
        on_copies(given, call)
