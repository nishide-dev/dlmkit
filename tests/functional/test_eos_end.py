"""The end-of-sequence rule: a row ends after its first committed EOS at a
generated position when every generated position before it is committed.
Each case is worked out by hand."""

import pytest
import torch

from dlmkit.functional import eos_end

EOS = 9
M = 7  # a mask token: never committed in these cases


def _rows(*rows: list[int]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long)


def _bools(*rows: list[int]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.bool)


def _committed(tokens: torch.Tensor, free: torch.Tensor) -> torch.Tensor:
    # The built-in absorbing samplers' committed positions: generated and not
    # a mask.
    return free & (tokens != M)


def test_a_row_ends_after_its_first_eos() -> None:
    tokens = _rows([3, 4, EOS, 5, EOS, 6])
    free = torch.ones_like(tokens, dtype=torch.bool)
    ended, lengths = eos_end(tokens, _committed(tokens, free), free, EOS)
    assert ended.tolist() == [True]
    assert lengths.tolist() == [3]  # the EOS is part of the output
    assert ended.dtype == torch.bool and lengths.dtype == torch.long


def test_an_eos_in_the_prompt_is_not_counted() -> None:
    tokens = _rows([EOS, 1, EOS, 2, 3, EOS])
    free = _bools([0, 0, 0, 1, 1, 1])
    ended, lengths = eos_end(tokens, _committed(tokens, free), free, EOS)
    assert ended.tolist() == [True]
    assert lengths.tolist() == [6]


def test_an_eos_after_an_uncommitted_position_does_not_end_the_row() -> None:
    # Position 1 holds a token but its sampler has not committed it (a token
    # that may still change): the EOS after it does not count yet.
    tokens = _rows([3, 4, EOS, 5])
    free = torch.ones_like(tokens, dtype=torch.bool)
    committed = _bools([1, 0, 1, 1])
    ended, lengths = eos_end(tokens, committed, free, EOS)
    assert ended.tolist() == [False]
    assert lengths.tolist() == [4]


def test_an_eos_after_a_mask_does_not_end_the_row() -> None:
    tokens = _rows([3, M, EOS, 5], [3, 4, EOS, M])
    free = torch.ones_like(tokens, dtype=torch.bool)
    ended, lengths = eos_end(tokens, _committed(tokens, free), free, EOS)
    # Row 0 waits for its mask; row 1 ends although a mask is left after the
    # EOS.
    assert ended.tolist() == [False, True]
    assert lengths.tolist() == [4, 3]


def test_an_uncommitted_eos_does_not_end_the_row() -> None:
    tokens = _rows([3, EOS, 4, EOS])
    free = torch.ones_like(tokens, dtype=torch.bool)
    committed = _bools([1, 0, 1, 1])
    ended, lengths = eos_end(tokens, committed, free, EOS)
    assert ended.tolist() == [False]
    assert lengths.tolist() == [4]


def test_a_row_without_eos_does_not_end() -> None:
    tokens = _rows([3, 4, 5], [EOS, 4, 5])
    free = _bools([1, 1, 1], [0, 1, 1])
    ended, lengths = eos_end(tokens, _committed(tokens, free), free, EOS)
    assert ended.tolist() == [False, False]
    assert lengths.tolist() == [3, 3]


def test_several_eos_ids() -> None:
    tokens = _rows([3, 8, 9, 5], [3, 4, 9, 8], [1, 2, 3, 4])
    free = torch.ones_like(tokens, dtype=torch.bool)
    ended, lengths = eos_end(tokens, _committed(tokens, free), free, [9, 8])
    assert ended.tolist() == [True, True, False]
    assert lengths.tolist() == [2, 3, 4]
    again = eos_end(tokens, _committed(tokens, free), free, (8, 9))
    assert torch.equal(again[0], ended) and torch.equal(again[1], lengths)


def test_fixed_positions_after_the_generated_ones_do_not_stop_the_rule() -> None:
    # Only generated positions are read: a fixed position between them is
    # neither an end nor a gap.
    tokens = _rows([3, 1, EOS, 2])
    free = _bools([1, 0, 1, 0])
    ended, lengths = eos_end(tokens, _committed(tokens, free), free, EOS)
    assert ended.tolist() == [True]
    assert lengths.tolist() == [3]


def test_left_padding_and_a_prompt_before_the_generated_positions() -> None:
    pad = 0
    tokens = _rows([pad, pad, 5, 6, 3, EOS, 4], [5, 6, 7, 1, 3, 4, EOS])
    free = _bools([0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1])
    ended, lengths = eos_end(tokens, _committed(tokens, free), free, EOS)
    assert ended.tolist() == [True, True]
    assert lengths.tolist() == [6, 7]


def test_the_device_and_batch_shape_follow_the_tokens() -> None:
    tokens = torch.full((5, 4), 3, dtype=torch.long)
    tokens[2, 1] = EOS
    free = torch.ones_like(tokens, dtype=torch.bool)
    ended, lengths = eos_end(tokens, free, free, EOS)
    assert ended.shape == (5,) and lengths.shape == (5,)
    assert lengths.tolist() == [4, 4, 2, 4, 4]


@pytest.mark.parametrize(
    ("tokens", "committed", "free", "eos", "error"),
    [
        (torch.ones(2, 3), None, None, EOS, TypeError),  # float tokens
        (torch.ones(3, dtype=torch.long), None, None, EOS, ValueError),  # not [B, L]
        (None, torch.ones(2, 3, dtype=torch.long), None, EOS, TypeError),
        (None, None, torch.ones(2, 3), EOS, TypeError),
        (None, torch.ones(2, 4, dtype=torch.bool), None, EOS, ValueError),
        (None, None, torch.ones(1, 3, dtype=torch.bool), EOS, ValueError),
        (None, None, None, [], ValueError),
        (None, None, None, 1.5, TypeError),
        (None, None, None, [9, "x"], TypeError),
        (None, None, None, True, TypeError),
        (None, None, None, -1, ValueError),
    ],
)
def test_wrong_shapes_and_types_are_refused(
    tokens, committed, free, eos, error
) -> None:
    default = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(error):
        eos_end(
            torch.ones(2, 3, dtype=torch.long) if tokens is None else tokens,
            default if committed is None else committed,
            default if free is None else free,
            eos,
        )


def test_rows_without_positions() -> None:
    tokens = torch.zeros(3, 0, dtype=torch.long)
    free = torch.zeros(3, 0, dtype=torch.bool)
    ended, lengths = eos_end(tokens, free, free, EOS)
    assert ended.tolist() == [False, False, False]
    assert lengths.tolist() == [0, 0, 0]
    assert ended.dtype == torch.bool and lengths.dtype == torch.long
    assert ended.device == tokens.device and lengths.device == tokens.device
