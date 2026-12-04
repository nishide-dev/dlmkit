"""Tests for the math that only uniform diffusion uses."""

import pytest
import torch

from dlmkit.functional.uniform import resample_tokens

VOCAB_SIZE = 8
# resample_tokens with seed 0, recorded when the drawing order was fixed.
PINNED = [[0, 1, 2, 3, 4, 5], [2, 1, 6, 7, 7, 6]]


def _tokens(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB_SIZE, shape, generator=generator)


def test_keep_probability_one_keeps_every_token() -> None:
    x0 = _tokens((3, 500))

    xt = resample_tokens(x0, torch.ones(3), VOCAB_SIZE)

    assert torch.equal(xt, x0)


def test_keep_probability_zero_draws_every_token_uniformly() -> None:
    # Each token is redrawn from all V tokens, its own included: the fraction
    # left equal to x0 is 1 / V, with standard error sqrt((1/V)(1 - 1/V) / n).
    n = 100_000
    x0 = _tokens((1, n))

    xt = resample_tokens(
        x0, torch.zeros(1), VOCAB_SIZE, generator=torch.Generator().manual_seed(1)
    )

    same = (xt == x0).double().mean().item()
    p = 1 / VOCAB_SIZE
    assert abs(same - p) <= 5 * (p * (1 - p) / n) ** 0.5
    assert xt.dtype == torch.long
    assert bool(((xt >= 0) & (xt < VOCAB_SIZE)).all())


def test_is_reproducible_with_generator() -> None:
    x0 = _tokens((2, 64))
    keep = torch.tensor([0.3, 0.7])

    first = resample_tokens(
        x0, keep, VOCAB_SIZE, generator=torch.Generator().manual_seed(2)
    )
    second = resample_tokens(
        x0, keep, VOCAB_SIZE, generator=torch.Generator().manual_seed(2)
    )

    assert torch.equal(first, second)


def test_drawing_order_is_pinned() -> None:
    # One uniform number per position decides whether it is kept, then one
    # token per position is drawn from [0, V); kept positions ignore theirs.
    x0 = torch.arange(12).reshape(2, 6) % VOCAB_SIZE
    keep = torch.tensor([1.0, 0.3])
    generator = torch.Generator().manual_seed(0)

    xt = resample_tokens(x0, keep, VOCAB_SIZE, generator=generator)

    reference = torch.Generator().manual_seed(0)
    u = torch.rand(x0.shape, generator=reference)
    noise = torch.randint(0, VOCAB_SIZE, x0.shape, generator=reference)
    assert torch.equal(xt, torch.where(u < keep.unsqueeze(-1), x0, noise))
    assert xt.tolist() == PINNED
    # Both draws are made whatever keep_prob is.
    assert torch.equal(
        torch.rand(4, generator=generator), torch.rand(4, generator=reference)
    )


def test_follows_the_device_of_x0() -> None:
    # The meta device stands in for an accelerator.
    x0 = torch.zeros(2, 5, dtype=torch.long, device="meta")

    xt = resample_tokens(x0, torch.full((2,), 0.5, device="meta"), VOCAB_SIZE)

    assert xt.device.type == "meta"
    assert xt.shape == (2, 5)


@pytest.mark.parametrize("vocab_size", [True, 8.0, None], ids=repr)
def test_rejects_vocab_size_that_is_not_an_integer(vocab_size: object) -> None:
    with pytest.raises(TypeError, match="vocab_size must be an integer"):
        resample_tokens(
            _tokens((1, 4)),
            torch.ones(1),
            vocab_size,  # ty: ignore[invalid-argument-type]  # wrong type on purpose
        )


def test_rejects_vocab_size_below_two() -> None:
    with pytest.raises(ValueError, match="vocab_size must be at least 2, got 1"):
        resample_tokens(torch.zeros(1, 4, dtype=torch.long), torch.ones(1), 1)
