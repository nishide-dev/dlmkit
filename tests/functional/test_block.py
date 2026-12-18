"""The attention structures and the two-stream input of block diffusion
(Arriola et al., 2025, Suppl. B.6), and the general two-stream structure,
against their definitions."""

import pytest
import torch

from dlmkit.functional.block import (
    block_causal_structure,
    block_diffusion_structure,
    block_ids,
    block_masked_nll,
    two_stream_position_ids,
    two_stream_structure,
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


def _allowed_by_definition(
    groups: list[int], clean_ranks: list[int], i: int, j: int
) -> bool:
    """Whether query ``i`` may attend to key ``j`` in the two-stream input
    (noisy positions ``0 .. L - 1``, clean ``L .. 2L - 1``)."""
    length = len(groups)
    clean_q, clean_k = i >= length, j >= length
    qi, kj = i % length, j % length
    if not clean_q and not clean_k:
        return groups[kj] == groups[qi]
    if not clean_q:
        return groups[kj] < groups[qi]
    if clean_k:
        return clean_ranks[kj] <= clean_ranks[qi]
    return False


@pytest.mark.parametrize(
    ("groups", "clean_ranks"),
    [
        ([0, 0, 1, 1, 2, 2], None),
        ([0, 0, 1, 1, 2, 2], [0, 1, 2, 3, 4, 5]),
        ([0, 2, 1, 2, 0, 3], None),
        ([0, 2, 1, 2, 0, 3], [3, 0, 5, 1, 2, 4]),
        ([5, 5, 5], [0, 1, 2]),
        ([1], None),
    ],
)
def test_the_two_stream_structure_by_its_definition(
    groups: list[int], clean_ranks: list[int] | None
) -> None:
    ranks = groups if clean_ranks is None else clean_ranks
    structure = two_stream_structure(
        torch.tensor([groups]),
        None if clean_ranks is None else torch.tensor([clean_ranks]),
    )
    length = len(groups)
    assert structure.shape == (1, 1, 2 * length, 2 * length)
    assert structure.dtype == torch.bool
    for i in range(2 * length):
        for j in range(2 * length):
            assert bool(structure[0, 0, i, j]) == _allowed_by_definition(
                groups, ranks, i, j
            )


@pytest.mark.parametrize(("length", "block_size"), [(1, 1), (6, 2), (8, 4), (6, 3)])
def test_blocks_as_groups_give_the_block_diffusion_structure(
    length: int, block_size: int
) -> None:
    groups = block_ids(length, block_size)[None]
    assert torch.equal(
        two_stream_structure(groups), block_diffusion_structure(length, block_size)
    )
    assert torch.equal(
        two_stream_structure(groups, groups),
        block_diffusion_structure(length, block_size),
    )


def test_ranks_by_position_make_the_clean_stream_causal() -> None:
    # Blocks of 2 with the clean stream causal token by token: the clean half is
    # lower triangular, the noisy half is that of block diffusion.
    groups = block_ids(6, 2)[None]
    structure = two_stream_structure(groups, torch.arange(6)[None])[0, 0]
    block = block_diffusion_structure(6, 2)[0, 0]
    assert torch.equal(structure[6:, 6:], torch.ones(6, 6, dtype=torch.bool).tril())
    assert torch.equal(structure[:6], block[:6])
    assert not bool(structure[6:, :6].any())


@pytest.mark.parametrize("clean", [False, True])
def test_no_clean_query_attends_to_a_noisy_key(clean: bool) -> None:
    g = torch.Generator().manual_seed(0)
    groups = torch.randint(0, 4, (3, 7), generator=g)
    ranks = torch.randint(0, 7, (3, 7), generator=g) if clean else None
    structure = two_stream_structure(groups, ranks)
    assert structure.shape == (3, 1, 14, 14)
    assert not bool(structure[:, :, 7:, :7].any())
    # Every query may attend to its own key.
    assert bool(structure.diagonal(dim1=-2, dim2=-1).all())


def test_groups_and_ranks_per_row_or_shared() -> None:
    groups = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 2]])
    shared = torch.arange(4)[None]
    structure = two_stream_structure(groups, shared)
    assert structure.shape == (2, 1, 8, 8)
    for row in range(2):
        assert torch.equal(
            structure[row : row + 1],
            two_stream_structure(groups[row : row + 1], shared),
        )
    one = two_stream_structure(shared, groups)
    assert one.shape == (2, 1, 8, 8)
    assert torch.equal(one[1:], two_stream_structure(shared, groups[1:]))


def test_the_structure_is_on_the_device_of_the_groups() -> None:
    groups = block_ids(4, 2, device=torch.device("meta"))[None]
    assert two_stream_structure(groups).device.type == "meta"


@pytest.mark.parametrize(
    ("groups", "clean_ranks"),
    [
        (torch.zeros(4, dtype=torch.long), None),
        (torch.zeros(1, 1, 4, dtype=torch.long), None),
        (torch.zeros(1, 0, dtype=torch.long), None),
        (torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long)),
        (torch.zeros(2, 4, dtype=torch.long), torch.zeros(3, 4, dtype=torch.long)),
    ],
)
def test_a_shape_that_is_not_rows_of_positions_is_refused(
    groups: torch.Tensor, clean_ranks: torch.Tensor | None
) -> None:
    with pytest.raises(ValueError, match=r"groups|clean_ranks"):
        two_stream_structure(groups, clean_ranks)


@pytest.mark.parametrize(
    ("groups", "clean_ranks"),
    [
        (torch.zeros(1, 4), None),
        (torch.zeros(1, 4, dtype=torch.bool), None),
        (torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4)),
    ],
)
def test_groups_and_ranks_must_be_integers(
    groups: torch.Tensor, clean_ranks: torch.Tensor | None
) -> None:
    with pytest.raises(TypeError, match=r"groups|clean_ranks"):
        two_stream_structure(groups, clean_ranks)
