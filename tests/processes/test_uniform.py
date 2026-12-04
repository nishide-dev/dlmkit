"""Tests for the uniform-state diffusion process.

The statistical tests use fixed seeds and a chi-square test: the p-value of
Pearson's statistic with ``k - 1`` degrees of freedom is
``Q((k - 1) / 2, X^2 / 2)``, the regularized upper incomplete gamma function.
A test passes when the p-value is above ``SIGNIFICANCE``, divided by the number
of tests in the same function (Bonferroni). The negative controls check that
the same samples reject a wrong distribution at that level, so that the sample
size has the power to tell the two apart.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.interpolating import marginal_log_probs
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.protocols import (
    HasInterpolatingMarginal,
    HasMaskingSchedule,
    satisfies,
    unsatisfied,
)
from dlmkit.schedules.gaussian import CosineGaussianSchedule
from dlmkit.schedules.interpolating import (
    InterpolatingSchedule,
    LogLinearInterpolatingSchedule,
)

VOCAB_SIZE = 8
SIGNIFICANCE = 1e-3
CPU = torch.device("cpu")


def _p_value(counts: Tensor, probs: Tensor) -> float:
    """Pearson's chi-square test of ``counts`` against ``probs``, ``[k]`` each."""
    counts = counts.double()
    expected = counts.sum() * probs.double()
    statistic = ((counts - expected) ** 2 / expected).sum()
    dof = torch.tensor(counts.numel() - 1, dtype=torch.float64)
    return torch.special.gammaincc(dof / 2, statistic / 2).item()


def _tokens(shape: tuple[int, ...], seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB_SIZE, shape, generator=generator)


def _offsets(xt: Tensor, x0: Tensor) -> Tensor:
    """``(x_t - x_0) mod V``: 0 where the token is unchanged."""
    return (xt - x0) % VOCAB_SIZE


def _process(eps: float = 1e-3) -> UniformDiffusion:
    return UniformDiffusion(LogLinearInterpolatingSchedule(eps=eps), VOCAB_SIZE)


# --- The marginal ---------------------------------------------------------------------


def test_corrupt_marginal_matches_the_family_marginal() -> None:
    # (M) with pi uniform: x_t = x_0 with probability alpha + (1 - alpha) / V
    # and each other token with (1 - alpha) / V. The expected distribution is
    # computed by the family's marginal_log_probs with the process's own pi.
    process = _process()
    t = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9])
    x0 = _tokens((5, 20_000))

    out = process.corrupt(x0, t, generator=torch.Generator().manual_seed(0))

    t64 = t.double()
    log_q = marginal_log_probs(
        x0,
        process.schedule.alpha(t64),
        process.schedule.one_minus_alpha(t64),
        process.prior_log_probs(VOCAB_SIZE, dtype=torch.float64, device=CPU),
    )
    shifted = (x0[..., None] + torch.arange(VOCAB_SIZE)) % VOCAB_SIZE
    # Probability of each offset; the same at every position of a row.
    offset_probs = log_q.exp().gather(-1, shifted)
    assert torch.allclose(offset_probs, offset_probs[:, :1], atol=1e-15, rtol=0)
    offsets = _offsets(out.state.x, x0)
    level = SIGNIFICANCE / t.shape[0]
    for row in range(t.shape[0]):
        counts = torch.bincount(offsets[row], minlength=VOCAB_SIZE)
        probs = offset_probs[row, 0]
        assert _p_value(counts, probs) > level, row
        # Negative control: alpha read as the probability that the token is
        # unchanged (a redraw never giving the same token back) is rejected.
        alpha = process.schedule.alpha(t64[row])
        wrong = torch.full((VOCAB_SIZE,), (1 - alpha.item()) / (VOCAB_SIZE - 1))
        wrong[0] = alpha
        assert _p_value(counts, wrong) < level, row
    assert torch.equal(out.state.t, t)


def test_corrupt_at_t0_is_the_data() -> None:
    process = _process()
    x0 = _tokens((4, 1000))

    out = process.corrupt(
        x0, torch.zeros(4), generator=torch.Generator().manual_seed(0)
    )

    assert torch.equal(out.state.x, x0)


def test_corrupt_at_t1_without_eps_is_uniform_and_forgets_the_data() -> None:
    # alpha(1) = 0: x_1 is drawn from pi whatever x_0 is.
    process = _process(eps=0.0)
    n = 50_000
    x0 = _tokens((1, n))

    xt = process.corrupt(
        x0, torch.ones(1), generator=torch.Generator().manual_seed(1)
    ).state.x

    uniform = torch.full((VOCAB_SIZE,), 1 / VOCAB_SIZE)
    tokens = torch.bincount(xt[0], minlength=VOCAB_SIZE)
    offsets = torch.bincount(_offsets(xt, x0)[0], minlength=VOCAB_SIZE)
    assert _p_value(tokens, uniform) > SIGNIFICANCE / 2
    assert _p_value(offsets, uniform) > SIGNIFICANCE / 2


def test_corrupt_at_t1_with_eps_is_nearly_uniform() -> None:
    # alpha(1) = eps: the fraction left equal to x_0 is eps + (1 - eps) / V.
    eps = 1e-3
    process = _process(eps=eps)
    n = 200_000
    x0 = _tokens((1, n))

    xt = process.corrupt(
        x0, torch.ones(1), generator=torch.Generator().manual_seed(2)
    ).state.x

    p = eps + (1 - eps) / VOCAB_SIZE
    same = (xt == x0).double().mean().item()
    assert abs(same - p) <= 5 * math.sqrt(p * (1 - p) / n)


def test_corrupt_is_reproducible_with_generator() -> None:
    process = _process()
    x0 = _tokens((2, 64))
    t = torch.full((2,), 0.5)

    first = process.corrupt(x0, t, generator=torch.Generator().manual_seed(1))
    second = process.corrupt(x0, t, generator=torch.Generator().manual_seed(1))

    assert torch.equal(first.state.x, second.state.x)


# --- attention_mask -------------------------------------------------------------------


def test_corrupt_leaves_invalid_positions_unchanged() -> None:
    process = _process(eps=0.0)
    x0 = _tokens((2, 6))
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()

    out = process.corrupt(
        x0,
        torch.ones(2),
        attention_mask=attention_mask,
        generator=torch.Generator().manual_seed(0),
    )

    assert torch.equal(out.state.x[~attention_mask], x0[~attention_mask])
    assert out.state.attention_mask is attention_mask


def test_corrupt_with_bool_attention_mask_draws_as_without_it() -> None:
    # Valid positions get the same draws as without a mask.
    process = _process()
    x0, t = _tokens((2, 6)), torch.tensor([0.4, 0.8])
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()

    masked = process.corrupt(
        x0, t, attention_mask=attention_mask, generator=torch.Generator().manual_seed(3)
    ).state.x
    unmasked = process.corrupt(
        x0, t, generator=torch.Generator().manual_seed(3)
    ).state.x

    assert torch.equal(masked, torch.where(attention_mask, unmasked, x0))


@pytest.mark.parametrize("dtype", [torch.long, torch.uint8, torch.float32])
def test_corrupt_rejects_attention_mask_that_is_not_bool(dtype: torch.dtype) -> None:
    process = _process()
    generator = torch.Generator().manual_seed(5)

    with pytest.raises(
        TypeError, match=rf"attention_mask must be torch.bool, got {dtype}"
    ):
        process.corrupt(
            _tokens((2, 6)),
            torch.full((2,), 0.5),
            attention_mask=torch.ones(2, 6, dtype=dtype),
            generator=generator,
        )

    # The mask is checked before any draw.
    expected = torch.rand(8, generator=torch.Generator().manual_seed(5))
    assert torch.equal(torch.rand(8, generator=generator), expected)


# --- sample_prior ---------------------------------------------------------------------


def test_sample_prior_is_uniform() -> None:
    process = _process()

    prior = process.sample_prior(
        (4, 25_000), device=CPU, generator=torch.Generator().manual_seed(0)
    )

    assert prior.shape == (4, 25_000)
    assert prior.dtype == torch.long
    counts = torch.bincount(prior.flatten(), minlength=VOCAB_SIZE)
    assert counts.numel() == VOCAB_SIZE  # every token in [0, V)
    uniform = torch.full((VOCAB_SIZE,), 1 / VOCAB_SIZE)
    assert _p_value(counts, uniform) > SIGNIFICANCE
    # Negative control: a prior that draws the last token half as often is rejected.
    skewed = torch.full((VOCAB_SIZE,), 1.0)
    skewed[-1] = 0.5
    assert _p_value(counts, skewed / skewed.sum()) < SIGNIFICANCE


def test_sample_prior_is_reproducible_with_generator() -> None:
    process = _process()

    first = process.sample_prior(
        (2, 32), device=CPU, generator=torch.Generator().manual_seed(7)
    )
    second = process.sample_prior(
        (2, 32), device=CPU, generator=torch.Generator().manual_seed(7)
    )
    other = process.sample_prior(
        (2, 32), device=CPU, generator=torch.Generator().manual_seed(8)
    )

    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_sample_prior_follows_the_device() -> None:
    # The meta device stands in for an accelerator.
    prior = _process().sample_prior((2, 5), device=torch.device("meta"))

    assert prior.device.type == "meta"
    assert prior.dtype == torch.long


# --- prior_log_probs ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("vocab_size", [2, VOCAB_SIZE, 27])
def test_prior_log_probs_is_uniform(dtype: torch.dtype, vocab_size: int) -> None:
    process = UniformDiffusion(LogLinearInterpolatingSchedule(), vocab_size)

    log_pi = process.prior_log_probs(vocab_size, dtype=dtype, device=CPU)

    assert log_pi.shape == (vocab_size,)
    assert log_pi.dtype == dtype
    # math.log(V) in Python floats, rounded once to dtype, as documented.
    expected = torch.tensor(-math.log(vocab_size), dtype=dtype)
    assert torch.equal(log_pi, expected.expand(vocab_size))


def test_prior_log_probs_follows_the_device() -> None:
    log_pi = _process().prior_log_probs(
        VOCAB_SIZE, dtype=torch.float32, device=torch.device("meta")
    )

    assert log_pi.device.type == "meta"


class _Index:
    """An integer-like value, as a NumPy integer is (NumPy is not a dependency)."""

    def __index__(self) -> int:
        return VOCAB_SIZE


@pytest.mark.parametrize(
    "vocab_size", [_Index(), torch.tensor(VOCAB_SIZE)], ids=["index", "tensor"]
)
def test_prior_log_probs_reads_vocab_size_with_index(vocab_size: object) -> None:
    log_pi = _process().prior_log_probs(
        vocab_size,  # ty: ignore[invalid-argument-type]  # integer-like on purpose
        dtype=torch.float32,
        device=CPU,
    )

    assert log_pi.shape == (VOCAB_SIZE,)


@pytest.mark.parametrize(
    "vocab_size", [True, 8.0, "8", None, torch.tensor(True)], ids=repr
)
def test_prior_log_probs_rejects_vocab_size_that_is_not_an_integer(
    vocab_size: object,
) -> None:
    with pytest.raises(TypeError, match="vocab_size must be an integer"):
        _process().prior_log_probs(
            vocab_size,  # ty: ignore[invalid-argument-type]  # wrong type on purpose
            dtype=torch.float32,
            device=CPU,
        )


@pytest.mark.parametrize(
    ("vocab_size", "dtype", "message"),
    [
        (1, torch.float32, "vocab_size must be at least 2, got 1"),
        (
            VOCAB_SIZE + 1,
            torch.float32,
            f"vocab_size {VOCAB_SIZE + 1} differs from the vocab_size "
            f"{VOCAB_SIZE} of UniformDiffusion",
        ),
        (VOCAB_SIZE, torch.bfloat16, "dtype must be torch.float32 or torch.float64"),
        (VOCAB_SIZE, torch.long, "dtype must be torch.float32 or torch.float64"),
    ],
)
def test_prior_log_probs_rejects_values(
    vocab_size: int, dtype: torch.dtype, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _process().prior_log_probs(vocab_size, dtype=dtype, device=CPU)


def test_prior_log_probs_is_not_state_and_draws_nothing() -> None:
    # Neither a buffer nor a parameter: the state dict stays empty.
    process = _process()
    state = torch.random.get_rng_state()

    process.prior_log_probs(VOCAB_SIZE, dtype=torch.float32, device=CPU)

    assert torch.equal(torch.random.get_rng_state(), state)
    assert list(process.state_dict()) == []
    assert list(process.buffers()) == []
    assert list(process.parameters()) == []


# --- The constructor ------------------------------------------------------------------


def test_stores_vocab_size_as_int() -> None:
    process = UniformDiffusion(LogLinearInterpolatingSchedule(), _Index())  # ty: ignore[invalid-argument-type]  # integer-like on purpose

    assert process.vocab_size == VOCAB_SIZE
    assert type(process.vocab_size) is int


@pytest.mark.parametrize("vocab_size", [True, 8.0, None], ids=repr)
def test_rejects_vocab_size_that_is_not_an_integer(vocab_size: object) -> None:
    with pytest.raises(TypeError, match="vocab_size must be an integer"):
        UniformDiffusion(LogLinearInterpolatingSchedule(), vocab_size)  # ty: ignore[invalid-argument-type]  # wrong type on purpose


@pytest.mark.parametrize("vocab_size", [1, 0, -3])
def test_rejects_vocab_size_below_two(vocab_size: int) -> None:
    with pytest.raises(ValueError, match="vocab_size must be at least 2"):
        UniformDiffusion(LogLinearInterpolatingSchedule(), vocab_size)


@pytest.mark.parametrize(
    "schedule", [CosineGaussianSchedule(), None, 0.5], ids=["gaussian", "none", "float"]
)
def test_rejects_a_schedule_that_is_not_a_masking_schedule(schedule: object) -> None:
    with pytest.raises(TypeError, match="schedule must be an InterpolatingSchedule"):
        UniformDiffusion(schedule, VOCAB_SIZE)  # ty: ignore[invalid-argument-type]  # wrong type on purpose


# --- Protocols ------------------------------------------------------------------------


class _LinearMaskingSchedule(InterpolatingSchedule):
    """A masking schedule that is not ``LogLinearInterpolatingSchedule``."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t

    def alpha_prime(self, t: Tensor) -> Tensor:
        return torch.full_like(t, -1.0)


def test_satisfies_the_interpolating_protocol_but_not_the_masking_one() -> None:
    process = _process()

    assert satisfies(process, HasInterpolatingMarginal)
    assert not satisfies(process, HasMaskingSchedule)
    assert not hasattr(process, "mask_token_id")
    assert unsatisfied(process, HasMaskingSchedule) == [
        "attribute 'mask_token_id' is missing"
    ]


def test_another_masking_schedule_is_accepted_but_not_interpolating() -> None:
    # The process is correct with any masking schedule; the family's
    # components accept the log-linear one only.
    process = UniformDiffusion(_LinearMaskingSchedule(), VOCAB_SIZE)
    x0 = _tokens((2, 4))

    process.corrupt(x0, torch.tensor([0.0, 1.0]))

    assert not satisfies(process, HasInterpolatingMarginal)
    assert unsatisfied(process, HasInterpolatingMarginal) == [
        "attribute 'schedule' has type _LinearMaskingSchedule, expected "
        "LogLinearInterpolatingSchedule"
    ]
