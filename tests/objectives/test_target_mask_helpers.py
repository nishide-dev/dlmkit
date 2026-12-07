"""The helpers a user objective uses to honour a target mask, or to refuse
one."""

import dataclasses

import pytest
import torch

from dlmkit.objectives import keep_context, reject_target_mask
from dlmkit.types import DiffusionState


def _state() -> DiffusionState:
    return DiffusionState(x=torch.tensor([[9, 9, 9, 9]]), t=torch.tensor([0.5]))


def test_keep_context_restores_the_clean_tokens_at_the_context() -> None:
    state = _state()
    x0 = torch.tensor([[1, 2, 3, 4]])
    targets = torch.tensor([[False, True, False, True]])

    kept = keep_context(state, x0, targets)

    assert torch.equal(kept.x, torch.tensor([[1, 9, 3, 9]]))
    # Only the tokens change; the state's other fields are carried over.
    assert kept.t is state.t
    assert dataclasses.replace(kept, x=state.x) == dataclasses.replace(state)
    # The state given is not modified.
    assert torch.equal(state.x, torch.tensor([[9, 9, 9, 9]]))


def test_keep_context_without_a_target_mask_returns_the_state() -> None:
    state = _state()
    assert keep_context(state, torch.zeros_like(state.x), None) is state


class _CannotKeepContext:
    """Stands for an objective whose corruption cannot keep a position clean."""


def test_reject_target_mask_refuses_a_mask_and_names_the_reason() -> None:
    reject_target_mask(_CannotKeepContext(), None, "unused")
    with pytest.raises(
        ValueError,
        match=r"^_CannotKeepContext does not support a target mask .*: every "
        r"position is resampled\. Train it",
    ):
        reject_target_mask(
            _CannotKeepContext(),
            torch.ones(1, 4, dtype=torch.bool),
            "every position is resampled",
        )
