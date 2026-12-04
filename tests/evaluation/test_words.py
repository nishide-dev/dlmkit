"""Tests for the word-level sample metric."""

import math
from collections import Counter

import pytest
import torch

from dlmkit.evaluation import (
    frequent_word_share,
    reference_word_counts,
    text_words,
    token_words,
)


def test_text_words_split_on_whitespace() -> None:
    assert text_words("  the cat\tsat \n on  ") == ["the", "cat", "sat", "on"]
    assert text_words("") == []


def test_token_words_are_runs_between_separators() -> None:
    tokens = torch.tensor([0, 3, 4, 0, 0, 5, 0, 6, 6])

    assert token_words(tokens, separator_id=0) == [(3, 4), (5,), (6, 6)]
    assert token_words([0, 0], separator_id=0) == []


def test_reference_word_counts() -> None:
    counts = reference_word_counts("a b a  c a\nb")

    assert counts == Counter({"a": 3, "b": 2, "c": 1})


def test_share_counts_frequent_interior_words() -> None:
    counts = {"the": 9, "cat": 5, "sat": 4}
    # Edge words ("xx", "yy", "zz") are dropped whether or not they are cut off.
    samples = [
        ["xx", "the", "cat", "sat", "dog", "yy"],
        ["zz", "the", "zz"],
    ]

    # Interior words: the, cat, sat, dog, the; frequent (>= 5): the, cat, the.
    assert frequent_word_share(samples, counts) == pytest.approx(3 / 5)
    assert frequent_word_share(samples, counts, min_count=4) == pytest.approx(4 / 5)
    assert frequent_word_share(samples, counts, drop_edge_words=False) == pytest.approx(
        3 / 9
    )


def test_share_on_tokens_matches_share_on_text() -> None:
    alphabet = " abc"
    generator = torch.Generator().manual_seed(0)
    samples = torch.randint(len(alphabet), (8, 40), generator=generator)
    corpus = torch.randint(len(alphabet), (4000,), generator=generator)

    def decode(tokens: torch.Tensor) -> str:
        return "".join(alphabet[int(i)] for i in tokens)

    from_text = frequent_word_share(
        [text_words(decode(row)) for row in samples],
        reference_word_counts(decode(corpus)),
    )
    from_tokens = frequent_word_share(
        [token_words(row, separator_id=0) for row in samples],
        Counter(token_words(corpus, separator_id=0)),
    )

    assert from_text == from_tokens
    assert 0.0 < from_text < 1.0


def test_share_matches_the_recorded_hand_computation() -> None:
    # The earlier implementation's text8 results computed the share by hand as
    #   words = [w for row in rows for w in row.split()[1:-1]]
    #   sum(known[w] >= 5 for w in words) / len(words)
    # with known = Counter(reference.split()); the metric must agree with it.
    generator = torch.Generator().manual_seed(1)
    alphabet = " ab"

    def text(length: int) -> str:
        indices = torch.randint(len(alphabet), (length,), generator=generator)
        return "".join(alphabet[int(i)] for i in indices)

    reference = text(3000)
    rows = [text(64) for _ in range(16)]
    known = Counter(reference.split())
    words = [w for row in rows for w in row.split()[1:-1]]
    by_hand = sum(known[w] >= 5 for w in words) / len(words)

    share = frequent_word_share(
        [text_words(row) for row in rows], reference_word_counts(reference)
    )

    assert share == by_hand


def test_share_without_words_is_nan() -> None:
    # Two words per sample leave no interior word.
    assert math.isnan(frequent_word_share([["a", "b"], []], {"a": 10}))


def test_share_rejects_a_non_positive_threshold() -> None:
    with pytest.raises(ValueError, match="min_count"):
        frequent_word_share([["a", "b", "c"]], {"b": 1}, min_count=0)
