"""Tests for the perplexity of scored negative log-likelihoods."""

import math

import pytest
import torch

from dlmkit.evaluation import perplexity_from_nll

# Two rows with different numbers of scored targets: the token-weighted and
# the sample-mean perplexity differ on them.
NLL = torch.tensor([[1.0, 1.0, 0.0], [3.0, 0.0, 0.0]])
MASK = torch.tensor([[True, True, False], [True, False, False]])
TOKENS_PPL = math.exp((1.0 + 1.0 + 3.0) / 3)
SAMPLES_PPL = (math.exp(1.0) + math.exp(3.0)) / 2


def test_token_weighted_perplexity_by_hand() -> None:
    ppl = perplexity_from_nll(NLL, MASK, "tokens")

    assert ppl.shape == ()
    assert ppl.dtype == torch.float64
    assert ppl.item() == pytest.approx(TOKENS_PPL, rel=1e-15)


def test_sample_mean_perplexity_by_hand() -> None:
    ppl = perplexity_from_nll(NLL, MASK, "samples")

    assert ppl.shape == ()
    assert ppl.dtype == torch.float64
    assert ppl.item() == pytest.approx(SAMPLES_PPL, rel=1e-15)


def test_the_two_reductions_differ() -> None:
    tokens = perplexity_from_nll(NLL, MASK, "tokens").item()
    samples = perplexity_from_nll(NLL, MASK, "samples").item()

    assert abs(tokens - samples) > 1.0


def test_row_means_use_each_rows_count() -> None:
    # Row 0 averages 2 and 4 (mean 3); row 1 has one target, 1.
    nll = torch.tensor([[2.0, 4.0], [1.0, 9.0]])
    mask = torch.tensor([[True, True], [True, False]])

    ppl = perplexity_from_nll(nll, mask, "samples")

    assert ppl.item() == pytest.approx((math.exp(3.0) + math.exp(1.0)) / 2, rel=1e-15)


def test_unscored_positions_are_not_used() -> None:
    nll = NLL.clone()
    nll[~MASK] = torch.tensor([math.nan, math.inf, -math.inf])

    for reduction, expected in (("tokens", TOKENS_PPL), ("samples", SAMPLES_PPL)):
        ppl = perplexity_from_nll(nll, MASK, reduction)
        assert ppl.item() == pytest.approx(expected, rel=1e-15)


def test_computed_in_float64() -> None:
    # The float32 input is promoted before the exponential: the result is
    # exp of the float32 value computed in float64, not a float32 exp.
    nll = torch.tensor([[0.1]], dtype=torch.float32)
    mask = torch.tensor([[True]])
    expected = math.exp(float(nll.item()))

    for reduction in ("tokens", "samples"):
        ppl = perplexity_from_nll(nll, mask, reduction)
        assert ppl.dtype == torch.float64
        assert ppl.item() == pytest.approx(expected, rel=1e-15)
    assert torch.exp(nll).item() != pytest.approx(expected, rel=1e-15)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_accepts_floating_dtypes(dtype: torch.dtype) -> None:
    ppl = perplexity_from_nll(NLL.to(dtype), MASK, "tokens")

    assert ppl.dtype == torch.float64
    assert ppl.item() == pytest.approx(TOKENS_PPL, rel=1e-15)


def test_one_row_gives_the_same_value_for_both_reductions() -> None:
    nll = torch.tensor([[0.5, 1.5, 2.5]])
    mask = torch.tensor([[True, False, True]])

    tokens = perplexity_from_nll(nll, mask, "tokens").item()
    samples = perplexity_from_nll(nll, mask, "samples").item()

    assert tokens == pytest.approx(math.exp(1.5), rel=1e-15)
    assert samples == pytest.approx(math.exp(1.5), rel=1e-15)


def test_sample_mean_is_at_least_token_weighted_with_equal_counts() -> None:
    # With the same number of scored targets in every row, the token-weighted
    # value is exp of the mean of the row means, so by Jensen's inequality it
    # is at most the mean of their exponentials.
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        nll = 4.0 * torch.rand(6, 10, generator=generator, dtype=torch.float64)
        keep = torch.rand(6, 10, generator=generator).argsort(dim=1) < 4
        tokens = perplexity_from_nll(nll, keep, "tokens").item()
        samples = perplexity_from_nll(nll, keep, "samples").item()
        assert samples >= tokens * (1 - 1e-14)


def test_unknown_reduction_raises() -> None:
    with pytest.raises(ValueError, match="reduction"):
        perplexity_from_nll(NLL, MASK, "mean")


@pytest.mark.parametrize("reduction", ["tokens", "samples"])
def test_no_scored_token_raises(reduction: str) -> None:
    with pytest.raises(ValueError, match="no scored"):
        perplexity_from_nll(NLL, torch.zeros_like(MASK), reduction)


@pytest.mark.parametrize("reduction", ["tokens", "samples"])
@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (0, 0)])
def test_empty_input_raises(reduction: str, shape: tuple[int, int]) -> None:
    nll = torch.zeros(shape)
    mask = torch.zeros(shape, dtype=torch.bool)

    with pytest.raises(ValueError, match="no scored"):
        perplexity_from_nll(nll, mask, reduction)


def test_a_row_without_scored_tokens_raises_only_for_samples() -> None:
    mask = MASK.clone()
    mask[1] = False

    assert perplexity_from_nll(NLL, mask, "tokens").item() == pytest.approx(
        math.e, rel=1e-15
    )
    with pytest.raises(ValueError, match="row"):
        perplexity_from_nll(NLL, mask, "samples")


@pytest.mark.parametrize("reduction", ["tokens", "samples"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_scored_nll_raises(reduction: str, value: float) -> None:
    nll = NLL.clone()
    nll[1, 0] = value

    with pytest.raises(ValueError, match="finite"):
        perplexity_from_nll(nll, MASK, reduction)


@pytest.mark.parametrize("reduction", ["tokens", "samples"])
def test_overflow_raises(reduction: str) -> None:
    # exp(710) exceeds the largest float64 (about exp(709.78)).
    nll = torch.tensor([[710.0, 710.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True]])

    with pytest.raises(ValueError, match="overflow"):
        perplexity_from_nll(nll, mask, reduction)


def test_sample_mean_does_not_overflow_before_its_result() -> None:
    # Each row's perplexity is finite and so is their mean, though the sum of
    # the two exceeds the largest float64.
    nll = torch.tensor([[709.5], [709.5], [700.0]], dtype=torch.float64)
    mask = torch.ones(3, 1, dtype=torch.bool)

    ppl = perplexity_from_nll(nll, mask, "samples")

    expected = math.exp(709.5) * ((2 + math.exp(700.0 - 709.5)) / 3)
    assert ppl.item() == pytest.approx(expected, rel=1e-14)


def test_sample_mean_finite_although_one_row_overflows() -> None:
    # exp(710) alone overflows, but its mean with a small value is finite.
    nll = torch.tensor([[710.0], [0.0]], dtype=torch.float64)
    mask = torch.ones(2, 1, dtype=torch.bool)

    ppl = perplexity_from_nll(nll, mask, "samples")

    assert ppl.item() == pytest.approx(math.exp(710.0 - math.log(2)), rel=1e-13)


@pytest.mark.parametrize("reduction", ["tokens", "samples"])
def test_sums_are_taken_in_float64(reduction: str) -> None:
    # In float32, 1e8 + 1 rounds to 1e8, so a float32 sum of the row gives 0;
    # in float64 it is 1. The values are exact in float32.
    nll = torch.tensor([[1e8, 1.0, -1e8]], dtype=torch.float32)
    mask = torch.ones(1, 3, dtype=torch.bool)

    ppl = perplexity_from_nll(nll, mask, reduction)

    assert ppl.item() == pytest.approx(math.exp(1 / 3), rel=1e-15)


def test_negative_scored_values_are_accepted() -> None:
    nll = torch.tensor([[-0.5, 1.5]])
    mask = torch.ones(1, 2, dtype=torch.bool)

    assert perplexity_from_nll(nll, mask, "tokens").item() == pytest.approx(
        math.exp(0.5), rel=1e-15
    )


def test_nll_and_mask_on_different_devices_raise() -> None:
    nll = torch.zeros(2, 3)
    mask = torch.ones(2, 3, dtype=torch.bool, device="meta")

    with pytest.raises(ValueError, match="device"):
        perplexity_from_nll(nll, mask, "tokens")


def test_largest_finite_result_is_returned() -> None:
    nll = torch.tensor([[709.0]], dtype=torch.float64)
    mask = torch.tensor([[True]])

    ppl = perplexity_from_nll(nll, mask, "samples")

    assert ppl.item() == pytest.approx(math.exp(709.0), rel=1e-15)


@pytest.mark.parametrize(
    ("nll", "mask"),
    [
        (torch.zeros(3), torch.ones(3, dtype=torch.bool)),  # one dimension
        (torch.zeros(1, 2, 3), torch.ones(1, 2, 3, dtype=torch.bool)),  # three
        (torch.zeros(2, 3), torch.ones(2, 2, dtype=torch.bool)),  # shapes differ
        (torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool)),
        (torch.zeros(2, 3), torch.ones(2, 3, dtype=torch.long)),  # mask not bool
        (torch.zeros(2, 3), torch.ones(2, 3)),  # mask floating point
    ],
)
def test_rejects_wrong_shape_or_dtype(nll: torch.Tensor, mask: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        perplexity_from_nll(nll, mask, "tokens")
