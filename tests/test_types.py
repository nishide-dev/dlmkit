"""Tests for the core data types."""

import dataclasses

import pytest
import torch

import dlmkit.types
from dlmkit.objectives import ELFState
from dlmkit.types import CorruptionOutput, DiffusionState, LossOutput


def test_optional_fields_default_to_none() -> None:
    state = DiffusionState(x=torch.zeros(2, 4, dtype=torch.long), t=torch.zeros(2))

    assert state.attention_mask is None
    assert CorruptionOutput(state=state).noise is None


def test_dict_defaults_are_not_shared() -> None:
    first, second = (
        LossOutput(loss=torch.tensor(0.0)),
        LossOutput(loss=torch.tensor(0.0)),
    )
    first.metrics["a"] = torch.tensor(1.0)

    assert second.metrics == {}


def test_outputs_have_only_fields_a_method_uses() -> None:
    # No field that no method uses.
    assert [f.name for f in dataclasses.fields(CorruptionOutput)] == ["state", "noise"]


def test_total_noise_is_an_optional_last_field_of_the_state() -> None:
    # Added last with a default, so positional construction is unchanged.
    x, t, mask = torch.zeros(1, 2, dtype=torch.long), torch.zeros(1), None
    assert [f.name for f in dataclasses.fields(DiffusionState)] == [
        "x",
        "t",
        "attention_mask",
        "total_noise",
    ]
    state = DiffusionState(x, t, mask)
    assert state.total_noise is None


def test_elf_state_adds_keyword_only_fields_without_defaults() -> None:
    x, t = torch.zeros(2, 3, 4), torch.zeros(2)
    extra = {
        "decode": torch.zeros(2, dtype=torch.bool),
        "self_condition": torch.zeros_like(x),
        "guidance_scale": torch.ones(2),
    }
    state = ELFState(x=x, t=t, **extra)

    assert isinstance(state, DiffusionState)
    assert state.attention_mask is None and state.total_noise is None
    # Deliberately wrong calls: the added fields are required and keyword-only.
    with pytest.raises(TypeError):
        ELFState(x=x, t=t)  # ty: ignore[missing-argument]
    with pytest.raises(TypeError):
        ELFState(x, t, None, None, *extra.values())  # ty: ignore[missing-argument]


def test_the_types_module_holds_only_the_types_every_component_shares() -> None:
    # A type that one method alone uses lives with that method: ELFState is
    # defined beside the ELF objective, and is not reachable here.
    assert not hasattr(dlmkit.types, "ELFState")
    assert ELFState.__module__ == "dlmkit.objectives.elf"
