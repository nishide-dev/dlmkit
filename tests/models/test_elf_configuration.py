"""The order in which ``ELFConfig`` checks its arguments: with
several of them wrong, the error reported is the first one's."""

import re
from typing import Any

import pytest

from dlmkit.models import ELFConfig

IN_ORDER: list[tuple[str, Any, type[Exception], str]] = [
    (
        "tie_word_embeddings",
        True,
        ValueError,
        "the published configuration has tie_word_embeddings = True",
    ),
    ("hidden_size", 0, ValueError, "hidden_size must be"),
    ("num_heads", 7, ValueError, "must be divisible by num_heads (7)"),
    ("latent_mean", float("nan"), ValueError, "latent_mean must be finite, got nan"),
    ("latent_std", -1.0, ValueError, "latent_std must be positive, got -1.0"),
    ("allow_random_encoder", 1, TypeError, "allow_random_encoder must be a bool"),
    (
        "encoder",
        {"model_type": "bert"},
        ValueError,
        "the encoder must be a T5 configuration, got 'bert'",
    ),
    (
        "encoder_revision",
        "abc",
        ValueError,
        "encoder_revision was given without encoder_source",
    ),
    ("vocab_size", 1, ValueError, "vocab_size must be at least 2, got 1"),
]


@pytest.mark.parametrize("first", range(len(IN_ORDER)), ids=[r[0] for r in IN_ORDER])
def test_the_first_wrong_argument_is_reported(first: int) -> None:
    wrong = {name: value for name, value, _, _ in IN_ORDER[first:]}
    _, _, error, reason = IN_ORDER[first]
    with pytest.raises(error, match=re.escape(reason)):
        ELFConfig(**wrong)


def test_a_scalar_that_is_not_finite_is_reported_before_its_sign() -> None:
    with pytest.raises(ValueError, match="latent_std must be finite, got -inf"):
        ELFConfig(latent_std=float("-inf"))
