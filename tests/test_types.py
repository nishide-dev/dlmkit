"""Tests for the core data types."""

import dataclasses
from collections.abc import Callable

import numpy as np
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


def test_the_optional_fields_come_last_so_positional_construction_is_unchanged() -> (
    None
):
    # Added last with defaults, so positional construction is unchanged.
    x, t, mask = torch.zeros(1, 2, dtype=torch.long), torch.zeros(1), None
    assert [f.name for f in dataclasses.fields(DiffusionState)] == [
        "x",
        "t",
        "attention_mask",
        "total_noise",
        "attention_structure",
        "position_ids",
        "self_condition",
        "target_time",
        "clean_tokens",
        "log_snr",
    ]
    state = DiffusionState(x, t, mask)
    assert state.total_noise is None
    assert state.attention_structure is None and state.position_ids is None
    assert state.self_condition is None and state.target_time is None
    assert state.clean_tokens is None and state.log_snr is None
    keyword_only = {f.name for f in dataclasses.fields(DiffusionState) if f.kw_only}
    assert keyword_only == {
        "attention_structure",
        "position_ids",
        "self_condition",
        "target_time",
        "clean_tokens",
        "log_snr",
    }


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


# --- the attention structure, the position ids and a per-position time --------


def _tokens(batch: int = 2, length: int = 5) -> torch.Tensor:
    return torch.zeros(batch, length, dtype=torch.long)


@pytest.mark.parametrize("rows", [1, 2])
def test_a_structure_of_one_row_or_of_every_row_is_accepted(rows: int) -> None:
    structure = torch.ones(rows, 1, 5, 5, dtype=torch.bool)
    state = DiffusionState(x=_tokens(), t=torch.zeros(2), attention_structure=structure)

    assert state.attention_structure is structure


@pytest.mark.parametrize(
    "shape",
    [(2, 5, 5), (2, 2, 5, 5), (3, 1, 5, 5), (2, 1, 5, 4), (2, 1, 4, 5)],
)
def test_a_structure_of_another_shape_is_refused(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="attention_structure"):
        DiffusionState(
            x=_tokens(),
            t=torch.zeros(2),
            attention_structure=torch.ones(shape, dtype=torch.bool),
        )


def test_a_structure_that_is_not_boolean_is_refused() -> None:
    with pytest.raises(TypeError, match="attention_structure"):
        DiffusionState(
            x=_tokens(), t=torch.zeros(2), attention_structure=torch.ones(2, 1, 5, 5)
        )


def test_the_structure_of_a_continuous_state_counts_its_positions() -> None:
    x = torch.zeros(2, 5, 3)
    structure = torch.ones(1, 1, 5, 5, dtype=torch.bool)

    DiffusionState(x=x, t=torch.zeros(2), attention_structure=structure)
    with pytest.raises(ValueError, match="attention_structure"):
        DiffusionState(
            x=x, t=torch.zeros(2), attention_structure=torch.ones(1, 1, 3, 3).bool()
        )


@pytest.mark.parametrize("rows", [1, 2])
def test_position_ids_of_one_row_or_of_every_row_are_accepted(rows: int) -> None:
    positions = torch.arange(5).repeat(rows, 1)
    state = DiffusionState(x=_tokens(), t=torch.zeros(2), position_ids=positions)

    assert state.position_ids is positions


@pytest.mark.parametrize("shape", [(5,), (3, 5), (2, 4), (2, 5, 1)])
def test_position_ids_of_another_shape_are_refused(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="position_ids"):
        DiffusionState(
            x=_tokens(),
            t=torch.zeros(2),
            position_ids=torch.zeros(shape, dtype=torch.long),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_position_ids_that_are_not_integers_are_refused(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match="position_ids"):
        DiffusionState(
            x=_tokens(), t=torch.zeros(2), position_ids=torch.zeros(2, 5, dtype=dtype)
        )


def test_a_time_per_position_has_the_batch_and_length_of_the_state() -> None:
    state = DiffusionState(x=torch.zeros(2, 5, 3), t=torch.zeros(2, 5))
    assert state.t.shape == (2, 5)

    for shape in [(2, 4), (1, 5), (2, 5, 1)]:
        with pytest.raises(ValueError, match="t "):
            DiffusionState(x=_tokens(), t=torch.zeros(shape))


NON_TENSOR_TIMES = {
    "float": 0.5,
    "int": 1,
    "none": None,
    "tuple": (0.3, 0.7),
    "numpy_scalar": np.float64(0.5),
}


def _refused_time(make: Callable[[], object]) -> None:
    with pytest.raises(TypeError) as caught:
        make()
    message = str(caught.value)
    assert "t must be a torch.Tensor" in message
    assert "torch.tensor(t)" in message
    assert "[B]" in message and "[B, L]" in message


@pytest.mark.parametrize("time", NON_TENSOR_TIMES.values(), ids=NON_TENSOR_TIMES)
def test_a_time_that_is_not_a_tensor_is_refused_when_the_state_is_built(
    time: object,
) -> None:
    _refused_time(lambda: DiffusionState(x=_tokens(), t=time))  # ty: ignore[invalid-argument-type] - the value the test refuses
    _refused_time(lambda: DiffusionState(_tokens(), time))  # ty: ignore[invalid-argument-type] - the value the test refuses


@pytest.mark.parametrize("time", NON_TENSOR_TIMES.values(), ids=NON_TENSOR_TIMES)
def test_replace_refuses_a_time_that_is_not_a_tensor(time: object) -> None:
    state = DiffusionState(x=_tokens(), t=torch.zeros(2))

    _refused_time(lambda: dataclasses.replace(state, t=time))


@pytest.mark.parametrize("time", NON_TENSOR_TIMES.values(), ids=NON_TENSOR_TIMES)
def test_the_elf_state_refuses_a_time_that_is_not_a_tensor(time: object) -> None:
    x = torch.zeros(2, 3, 4)
    _refused_time(
        lambda: ELFState(
            x=x,
            t=time,  # ty: ignore[invalid-argument-type] - the value the test refuses
            decode=torch.zeros(2, dtype=torch.bool),
            self_condition=torch.zeros_like(x),
            guidance_scale=torch.ones(2),
        )
    )


@pytest.mark.parametrize(
    "shape", [(), (1,), (1, 1), (2,), (2, 1), (2, 1, 1), (2, 5)], ids=str
)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.bfloat16, torch.int64, torch.bool]
)
def test_tensor_times_of_the_accepted_shapes_are_kept_whatever_their_dtype(
    shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    time = torch.zeros(shape, dtype=dtype)
    state = DiffusionState(x=_tokens(), t=time)

    assert state.t is time


def test_replace_checks_the_new_fields_again() -> None:
    state = DiffusionState(x=_tokens(), t=torch.zeros(2))

    with pytest.raises(ValueError, match="position_ids"):
        dataclasses.replace(state, position_ids=torch.zeros(2, 4, dtype=torch.long))


def test_the_elf_state_keeps_the_new_fields() -> None:
    x = torch.zeros(2, 3, 4)
    state = ELFState(
        x=x,
        t=torch.zeros(2),
        decode=torch.zeros(2, dtype=torch.bool),
        self_condition=torch.zeros_like(x),
        guidance_scale=torch.ones(2),
    )

    assert state.attention_structure is None and state.position_ids is None


@dataclasses.dataclass
class _StateWithPositionalField(DiffusionState):
    """A subclass written before 0.2.0, with a positional field of its own."""

    custom: torch.Tensor | None = None


def test_the_new_fields_are_keyword_only_so_subclass_positions_are_kept() -> None:
    x, t, custom = _tokens(), torch.zeros(2), torch.ones(2)
    state = _StateWithPositionalField(x, t, None, None, custom)

    assert state.custom is custom
    assert state.attention_structure is None and state.position_ids is None
    with pytest.raises(TypeError):
        DiffusionState(x, t, None, None, torch.ones(2, 1, 5, 5, dtype=torch.bool))  # ty: ignore[too-many-positional-arguments] - the call the test refuses
