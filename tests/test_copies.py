"""The helper that gives each side of a comparison its own inputs."""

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
