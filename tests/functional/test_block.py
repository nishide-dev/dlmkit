"""The attention structures and the two-stream input of block diffusion
(Arriola et al., 2025, Suppl. B.6), against their definitions."""

import pytest
import torch

from dlmkit.functional.block import (
    block_causal_structure,
    block_diffusion_structure,
    block_ids,
    block_masked_nll,
    two_stream_position_ids,
)


def test_block_ids_number_the_blocks() -> None:
    assert block_ids(6, 2).tolist() == [0, 0, 1, 1, 2, 2]
    assert block_ids(4, 4).tolist() == [0, 0, 0, 0]
    assert block_ids(3, 1).tolist() == [0, 1, 2]


@pytest.mark.parametrize(("length", "block_size"), [(5, 2), (4, 0), (4, -1)])
def test_a_length_that_is_not_a_whole_number_of_blocks_is_refused(
    length: int, block_size: int
) -> None:
    with pytest.raises(ValueError, match="block"):
        block_ids(length, block_size)


@pytest.mark.parametrize(("length", "block_size"), [(6, 2), (8, 4), (4, 1), (4, 4)])
def test_the_block_causal_structure(length: int, block_size: int) -> None:
    structure = block_causal_structure(length, block_size)
    assert structure.shape == (1, 1, length, length) and structure.dtype == torch.bool
    for i in range(length):
        for j in range(length):
            assert bool(structure[0, 0, i, j]) == (j // block_size <= i // block_size)


def test_the_block_diffusion_structure_of_the_paper_figure() -> None:
    # L = 6, L' = 2: rows and columns x_t^1, x_t^2, x_t^3, x^1, x^2, x^3
    # (Suppl. B.6, Fig. 3).
    expected = [
        "##..........",
        "##..........",
        "..##..##....",
        "..##..##....",
        "....######..",
        "....######..",
        "......##....",
        "......##....",
        "......####..",
        "......####..",
        "......######",
        "......######",
    ]
    structure = block_diffusion_structure(6, 2)
    assert structure.shape == (1, 1, 12, 12)
    drawn = [
        "".join("#" if v else "." for v in row) for row in structure[0, 0].tolist()
    ]
    assert drawn == expected


@pytest.mark.parametrize(("length", "block_size"), [(8, 2), (6, 3), (5, 1), (4, 4)])
def test_the_block_diffusion_structure_by_its_definition(
    length: int, block_size: int
) -> None:
    structure = block_diffusion_structure(length, block_size)[0, 0]
    for i in range(2 * length):
        for j in range(2 * length):
            clean_q, clean_k = i >= length, j >= length
            bq, bk = (i % length) // block_size, (j % length) // block_size
            if not clean_q and not clean_k:
                allowed = bq == bk  # M_BD
            elif not clean_q:
                allowed = bk < bq  # M_OBC
            elif clean_k:
                allowed = bk <= bq  # M_BC
            else:
                allowed = False  # a clean query never sees a noisy key
            assert bool(structure[i, j]) == allowed
    assert bool(structure.diagonal().all())


def test_one_block_lets_the_noisy_stream_see_only_itself() -> None:
    structure = block_diffusion_structure(4, 4)[0, 0]
    assert bool(structure[:4, :4].all()) and not bool(structure[:4, 4:].any())


def test_blocks_of_one_are_causal_on_the_clean_prefix() -> None:
    structure = block_diffusion_structure(4, 1)[0, 0]
    for i in range(4):
        assert structure[i, :4].tolist() == [j == i for j in range(4)]
        assert structure[i, 4:].tolist() == [j < i for j in range(4)]


def test_both_streams_take_the_positions_zero_to_l() -> None:
    assert two_stream_position_ids(3).tolist() == [[0, 1, 2, 0, 1, 2]]


def test_the_masked_nll_of_each_block() -> None:
    g = torch.Generator().manual_seed(0)
    log_probs = torch.randn(2, 6, 5, generator=g).log_softmax(-1)
    x0 = torch.randint(0, 4, (2, 6), generator=g)
    xt = x0.masked_fill(torch.rand(2, 6, generator=g) < 0.5, 4)
    scored = torch.ones(2, 6, dtype=torch.bool)
    scored[1, 5] = False
    per_block = block_masked_nll(log_probs, x0, xt, 4, 3, scored)
    assert per_block.shape == (2, 2)
    nll = -log_probs.gather(-1, x0[..., None])[..., 0]
    counted = (xt == 4) & scored
    expected = torch.where(counted, nll, 0.0).view(2, 2, 3).sum(-1)
    assert torch.equal(per_block, expected)
