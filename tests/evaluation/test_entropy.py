"""Tests for sample metrics."""

import math

import pytest
import torch

from dlmkit.evaluation import unigram_entropy


def test_unigram_entropy_uniform_and_constant() -> None:
    vocab_size = 8
    uniform = torch.arange(vocab_size).repeat(3, 2)
    constant = torch.full((3, 16), 5)

    assert unigram_entropy(uniform, vocab_size).item() == pytest.approx(
        math.log(vocab_size)
    )
    assert unigram_entropy(constant, vocab_size).item() == 0.0


def test_unigram_entropy_of_skewed_distribution() -> None:
    # Empirical distribution (3/4, 1/4) over two of four tokens.
    tokens = torch.tensor([[0, 0, 0, 2]])

    entropy = unigram_entropy(tokens, vocab_size=4)

    expected = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    assert entropy.shape == ()
    assert entropy.item() == pytest.approx(expected)


@pytest.mark.parametrize(
    "tokens", [torch.zeros(2, 0, dtype=torch.long), torch.tensor([[0, 4]])]
)
def test_unigram_entropy_rejects_invalid_tokens(tokens: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        unigram_entropy(tokens, vocab_size=4)
