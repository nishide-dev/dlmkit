"""Tests for the per-sequence unigram entropy."""

import math
from collections import Counter

import pytest
import torch

from dlmkit.evaluation import sequence_unigram_entropy, unigram_entropy


def _entropy(probs: list[float]) -> float:
    return -sum(p * math.log(p) for p in probs)


def test_hand_computed_rows() -> None:
    tokens = torch.tensor(
        [
            [0, 0, 0, 2],  # (3/4, 1/4)
            [5, 5, 5, 5],  # one id
            [1, 2, 3, 4],  # four ids, uniform
            [7, 9, 7, 8],  # (1/2, 1/4, 1/4)
        ]
    )

    entropy = sequence_unigram_entropy(tokens)

    expected = [
        _entropy([0.75, 0.25]),
        0.0,
        math.log(4),
        _entropy([0.5, 0.25, 0.25]),
    ]
    assert entropy.shape == (4,)
    assert entropy.dtype == torch.float64
    assert entropy.tolist() == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_rows_are_separate_distributions() -> None:
    # Each row holds one id, so every row has entropy 0, while the pooled
    # distribution of all positions is uniform over two ids.
    tokens = torch.tensor([[3, 3, 3], [4, 4, 4]])

    assert sequence_unigram_entropy(tokens).tolist() == [0.0, 0.0]
    assert unigram_entropy(tokens, vocab_size=5).item() == pytest.approx(math.log(2))


def test_single_token_rows_have_zero_entropy() -> None:
    entropy = sequence_unigram_entropy(torch.tensor([[11], [0]]))

    assert entropy.tolist() == [0.0, 0.0]


def test_ids_outside_any_vocabulary_are_counted_as_given() -> None:
    # The caller decides which ids to count; the function does not know a
    # vocabulary, so large and negative ids are ordinary values.
    tokens = torch.tensor([[-1, 50_000, -1, 50_000]])

    assert sequence_unigram_entropy(tokens).item() == pytest.approx(math.log(2))


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_accepts_the_signed_integer_dtypes(dtype: torch.dtype) -> None:
    tokens = torch.tensor([[0, 0, 0, 2]], dtype=dtype)

    assert sequence_unigram_entropy(tokens).item() == pytest.approx(
        _entropy([0.75, 0.25]), rel=1e-15
    )


def test_properties_on_random_rows() -> None:
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 6, (32, 40), generator=generator)

    entropy = sequence_unigram_entropy(tokens)

    # Bounded by ln of the number of distinct ids in the row.
    distinct = torch.tensor([len(set(row.tolist())) for row in tokens])
    assert bool((entropy >= 0).all())
    assert bool((entropy <= torch.log(distinct.double()) + 1e-12).all())
    # Invariant to the order of positions and to relabelling the ids.
    permuted = tokens[:, torch.randperm(40, generator=generator)]
    relabelled = (tokens * 7 + 100) % 1_000
    assert torch.allclose(
        sequence_unigram_entropy(permuted), entropy, rtol=1e-14, atol=0.0
    )
    assert torch.allclose(
        sequence_unigram_entropy(relabelled), entropy, rtol=1e-14, atol=0.0
    )
    # Each row's entropy does not depend on the other rows.
    for i in range(3):
        alone = sequence_unigram_entropy(tokens[i : i + 1])
        assert torch.allclose(alone, entropy[i : i + 1], rtol=1e-14, atol=0.0)


def _entropy_by_counting(row: list[int]) -> float:
    # An independent computation: count with a dictionary, sum in Python.
    counts = Counter(row)
    return -sum(c / len(row) * math.log(c / len(row)) for c in counts.values())


def test_random_rows_match_a_frequency_count() -> None:
    generator = torch.Generator().manual_seed(1)
    for vocab in (2, 7, 50):
        tokens = torch.randint(0, vocab, (16, 33), generator=generator)

        entropy = sequence_unigram_entropy(tokens)

        expected = [_entropy_by_counting(row) for row in tokens.tolist()]
        assert entropy.tolist() == pytest.approx(expected, rel=1e-13, abs=1e-15)


def test_long_rows_with_large_ids() -> None:
    generator = torch.Generator().manual_seed(2)
    ids = torch.randint(0, 5_000, (2, 100_000), generator=generator)
    tokens = ids * 2**40 - 2**50  # large and negative ids, distinct as before

    entropy = sequence_unigram_entropy(tokens)

    expected = [_entropy_by_counting(row) for row in ids.tolist()]
    assert entropy.tolist() == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16, torch.uint32])
def test_rejects_unsigned_dtypes(dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match="signed integer"):
        sequence_unigram_entropy(torch.zeros(2, 3, dtype=dtype))


@pytest.mark.parametrize(
    "tokens",
    [
        torch.tensor([0, 1, 2]),  # one dimension
        torch.zeros(2, 3, 4, dtype=torch.long),  # three dimensions
        torch.zeros(0, 4, dtype=torch.long),  # no rows
        torch.zeros(3, 0, dtype=torch.long),  # empty rows
        torch.zeros(2, 3),  # floating point
        torch.zeros(2, 3, dtype=torch.bool),  # boolean
        torch.zeros(2, 3, dtype=torch.complex64),  # complex
    ],
)
def test_rejects_wrong_shape_or_dtype(tokens: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        sequence_unigram_entropy(tokens)
