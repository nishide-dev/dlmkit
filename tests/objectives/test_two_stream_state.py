"""The two-stream state: the noisy and the clean copy of a sequence in one
input, under a given two-stream structure."""

import pytest
import torch

from dlmkit.functional.block import (
    block_diffusion_structure,
    block_ids,
    two_stream_position_ids,
    two_stream_structure,
)
from dlmkit.objectives import two_stream_state
from dlmkit.types import DiffusionState

B, L = 2, 6


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    x0 = torch.randint(0, 9, (B, L), generator=g)
    xt = x0.masked_fill(torch.rand(B, L, generator=g) < 0.5, 9)
    t = torch.rand(B, L, generator=g, dtype=torch.float64)
    return xt, x0, t


@pytest.mark.parametrize("padded", [False, True])
def test_the_fields_of_the_two_stream_state(padded: bool) -> None:
    xt, x0, t = _inputs()
    mask = None
    if padded:
        mask = torch.ones(B, L, dtype=torch.bool)
        mask[1, -2:] = False
    structure = two_stream_structure(block_ids(L, 3)[None], torch.arange(L)[None])
    state = two_stream_state(xt, x0, t, mask, structure)
    assert type(state) is DiffusionState
    assert torch.equal(state.x, torch.cat([xt, x0], dim=1))
    assert torch.equal(state.t, torch.cat([t, torch.zeros_like(t)], dim=1))
    assert state.t.dtype == t.dtype
    if mask is None:
        assert state.attention_mask is None
    else:
        assert state.attention_mask is not None
        assert torch.equal(state.attention_mask, torch.cat([mask, mask], dim=1))
    assert state.attention_structure is structure
    assert state.position_ids is not None
    assert torch.equal(state.position_ids, two_stream_position_ids(L))
    assert state.total_noise is None and state.self_condition is None


def test_the_block_diffusion_state() -> None:
    xt, x0, t = _inputs()
    structure = block_diffusion_structure(L, 2)
    state = two_stream_state(xt, x0, t, None, structure)
    assert state.attention_structure is not None
    assert torch.equal(
        state.attention_structure, two_stream_structure(block_ids(L, 2)[None])
    )


@pytest.mark.parametrize(
    ("xt_shape", "x0_shape", "t_shape"),
    [
        ((B, L - 1), (B, L), (B, L)),
        ((B, L), (B, L), (B,)),
        ((B, L), (B, L), (B, L + 1)),
    ],
)
def test_inputs_of_different_shapes_are_refused(
    xt_shape: tuple[int, ...], x0_shape: tuple[int, ...], t_shape: tuple[int, ...]
) -> None:
    structure = block_diffusion_structure(L, 2)
    with pytest.raises(ValueError, match=r"xt|t "):
        two_stream_state(
            torch.zeros(xt_shape, dtype=torch.long),
            torch.zeros(x0_shape, dtype=torch.long),
            torch.zeros(t_shape),
            None,
            structure,
        )


def test_a_structure_of_another_length_is_refused() -> None:
    xt, x0, t = _inputs()
    with pytest.raises(ValueError, match="attention_structure"):
        two_stream_state(xt, x0, t, None, block_diffusion_structure(L - 2, 2))


@pytest.mark.parametrize("mask_shape", [(1, L), (B, L - 1), (B, L, 1)])
def test_a_mask_of_another_shape_is_refused(mask_shape: tuple[int, ...]) -> None:
    xt, x0, t = _inputs()
    with pytest.raises(ValueError, match="attention_mask"):
        two_stream_state(
            xt,
            x0,
            t,
            torch.ones(mask_shape, dtype=torch.bool),
            block_diffusion_structure(L, 2),
        )
