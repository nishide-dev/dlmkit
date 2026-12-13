"""The remasking posterior of masked diffusion (ReMDM; Wang et al., 2025).

The step draws exactly as ``ancestral_step``, so with no remasking it is that
step bit for bit; a decoded token is only kept or remasked; with a remasking
probability that is the same across a row, the expected masked fraction
after a step from ``t`` to ``s`` is ``1 - alpha_s`` whatever the prediction
(eqs. 6 and 12-13 of the paper); the remasking probabilities obey the bound
of eq. 7; and the loop's alpha is continuous and holds ``alpha_on`` inside
the loop. Frequencies are compared within ``Z`` binomial standard errors,
``Z`` the two-sided normal quantile at a family-wise level of ``1e-4`` with a
Bonferroni correction over the quantities tested.
"""

import math
from fractions import Fraction

import pytest
import torch

from dlmkit.functional.masked import (
    ancestral_step,
    loop_alpha,
    mask_tokens,
    remask_probability,
    remasking_step,
    remasking_unmask_probability,
    subs_log_probs,
    unmask_probability,
)
from dlmkit.samplers._options import nucleus

VOCAB_SIZE = 6
MASK_ID = VOCAB_SIZE - 1
F32 = torch.float32
F64 = torch.float64
FAMILY_WISE = 1e-4
SCHEDULES = ("max_capped", "rescaled")


def _z(tests: int) -> float:
    quantile = torch.tensor(1 - FAMILY_WISE / (2 * tests), dtype=F64)
    return float(torch.special.ndtri(quantile))


def _logits(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 2 * torch.randn(*shape, VOCAB_SIZE, generator=generator)


def _half_masked(rows: int, length: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    x0 = torch.randint(0, MASK_ID, (rows, length), generator=generator)
    return mask_tokens(x0, torch.full((rows,), 0.5), MASK_ID, generator=generator)


def _sigma_max(alpha_s: float, alpha_t: float) -> float:
    return 1.0 if alpha_t == 0 else min(1.0, (1 - alpha_s) / alpha_t)


# --- The remasking probability and its bound ----------------------------------------


GRID = [(a_s, a_t) for a_t in (0.0, 0.1, 0.45, 0.9, 0.999) for a_s in (a_t, 0.5, 1.0)]


@pytest.mark.parametrize(("alpha_s", "alpha_t"), [p for p in GRID if p[0] >= p[1]])
@pytest.mark.parametrize("eta", [0.0, 0.02, 0.5, 1.0])
def test_the_schedules_closed_forms(alpha_s: float, alpha_t: float, eta: float) -> None:
    a_s = torch.tensor([alpha_s], dtype=F64)
    a_t = torch.tensor([alpha_t], dtype=F64)
    capped = remask_probability(a_s, a_t, eta, "max_capped")
    rescaled = remask_probability(a_s, a_t, eta, "rescaled")
    ratio = math.inf if alpha_t == 0 else (1 - alpha_s) / alpha_t
    assert capped.item() == pytest.approx(min(eta, ratio), abs=1e-15)
    assert rescaled.item() == pytest.approx(
        eta * _sigma_max(alpha_s, alpha_t), abs=1e-15
    )


@pytest.mark.parametrize(("alpha_s", "alpha_t"), [p for p in GRID if p[0] >= p[1]])
def test_the_bound_is_the_rescaled_schedule_at_one(
    alpha_s: float, alpha_t: float
) -> None:
    a_s = torch.tensor(alpha_s, dtype=F64)
    a_t = torch.tensor(alpha_t, dtype=F64)
    sigma_max = remask_probability(a_s, a_t, 1.0, "rescaled")
    assert sigma_max.item() == pytest.approx(_sigma_max(alpha_s, alpha_t), abs=1e-15)
    # Both schedules stay within [0, sigma_max] for every eta in [0, 1].
    for eta in torch.linspace(0, 1, 21).tolist():
        for schedule in SCHEDULES:
            sigma = remask_probability(a_s, a_t, eta, schedule)
            assert 0 <= sigma.item() <= sigma_max.item()


@pytest.mark.parametrize("eta", [-0.1, 1.5, math.nan, math.inf])
def test_an_eta_outside_the_unit_interval_is_refused(eta: float) -> None:
    with pytest.raises(ValueError, match="eta"):
        remask_probability(torch.tensor(0.5), torch.tensor(0.4), eta, "max_capped")


def test_an_unknown_schedule_is_refused() -> None:
    with pytest.raises(ValueError, match="schedule"):
        remask_probability(torch.tensor(0.5), torch.tensor(0.4), 0.1, "confidence")  # ty: ignore[invalid-argument-type] - on purpose


def test_the_schedules_take_a_value_per_row() -> None:
    a_s = torch.tensor([0.5, 0.9, 1.0])
    a_t = torch.tensor([0.4, 0.8, 0.0])
    sigma = remask_probability(a_s, a_t, 1.0, "rescaled")
    assert sigma.shape == (3,)
    torch.testing.assert_close(sigma, torch.tensor([1.0, 0.125, 1.0]))


# --- The reveal probability under remasking -----------------------------------------


@pytest.mark.parametrize("dtype", [F32, F64])
def test_without_remasking_the_reveal_probability_is_the_ancestral_one(
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator().manual_seed(0)
    a_t = torch.rand(64, generator=generator, dtype=dtype) * 0.99
    a_s = a_t + (1 - a_t) * torch.rand(64, generator=generator, dtype=dtype)
    zero = torch.zeros(64, dtype=dtype)
    assert torch.equal(
        remasking_unmask_probability(a_s, a_t, zero), unmask_probability(a_s, a_t)
    )


def test_the_posterior_coefficients_are_probabilities_and_keep_the_marginal() -> None:
    # Exact rational arithmetic over a grid (eqs. 6, 7, 12, 13): for every
    # sigma in [0, sigma_max] the reveal probability is in [0, 1], and a
    # masked fraction 1 - alpha_t becomes 1 - alpha_s.
    values = [Fraction(k, 10) for k in range(11)]
    for alpha_t in values[:-1]:
        for alpha_s in (v for v in values if v >= alpha_t):
            bound = Fraction(1) if alpha_t == 0 else min(1, (1 - alpha_s) / alpha_t)
            for sigma in (bound * Fraction(k, 4) for k in range(5)):
                reveal = (alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t)
                assert 0 <= reveal <= 1
                masked = (1 - alpha_t) * (1 - reveal) + alpha_t * sigma
                assert masked == 1 - alpha_s


@pytest.mark.parametrize(
    ("alpha_s", "alpha_t", "expected"),
    [(0.6, 0.0, 0.6), (1.0, 0.7, 1.0), (0.9, 0.7, 1.0)],
)
def test_the_reveal_probability_at_the_ends_and_at_the_bound(
    alpha_s: float, alpha_t: float, expected: float
) -> None:
    a_s = torch.tensor(alpha_s, dtype=F64)
    a_t = torch.tensor(alpha_t, dtype=F64)
    sigma = remask_probability(a_s, a_t, 1.0, "rescaled")
    # At alpha_t = 0 nothing is decoded and the reveal probability is
    # alpha_s; at sigma = sigma_max <= 1 every masked position is revealed.
    reveal = remasking_unmask_probability(a_s, a_t, sigma)
    assert reveal.item() == pytest.approx(expected, abs=1e-15)
    assert 0 <= reveal.item() <= 1


@pytest.mark.parametrize("sigma", [-0.01, 0.5])
def test_a_remasking_probability_outside_the_bound_is_refused(sigma: float) -> None:
    # sigma_max = (1 - 0.9) / 0.5 = 0.2 here.
    with pytest.raises(ValueError, match="sigma"):
        remasking_unmask_probability(
            torch.tensor(0.9, dtype=F64),
            torch.tensor(0.5, dtype=F64),
            torch.tensor(sigma, dtype=F64),
        )


# --- The step -----------------------------------------------------------------------


@pytest.mark.parametrize("top_p", [None, 0.6])
@pytest.mark.parametrize("dtype", [None, F32, F64])
def test_without_remasking_the_step_is_the_ancestral_step_bit_for_bit(
    dtype: torch.dtype | None, top_p: float | None
) -> None:
    xt = _half_masked(4, 64, seed=1)
    log_probs = subs_log_probs(_logits((4, 64), seed=2), xt, MASK_ID)
    if top_p is not None:
        log_probs = nucleus(log_probs, top_p)
    unmask_prob = torch.tensor([0.0, 0.3, 0.7, 1.0])
    first = torch.Generator().manual_seed(3)
    second = torch.Generator().manual_seed(3)
    ancestral = ancestral_step(
        log_probs, xt, unmask_prob, MASK_ID, generator=first, dtype=dtype
    )
    remasking = remasking_step(
        log_probs,
        xt,
        unmask_prob,
        torch.zeros(4),
        MASK_ID,
        generator=second,
        dtype=dtype,
    )
    assert torch.equal(ancestral, remasking)
    assert torch.equal(first.get_state(), second.get_state())


@pytest.mark.parametrize("dtype", [None, F64])
def test_a_decoded_token_is_only_kept_or_remasked(dtype: torch.dtype | None) -> None:
    xt = _half_masked(2, 4000, seed=4)
    # A prediction that never agrees with the decoded tokens, at every position.
    log_probs = _logits((2, 4000), seed=5).log_softmax(-1)
    log_probs[..., MASK_ID] = -math.inf
    xs = remasking_step(
        log_probs,
        xt,
        torch.tensor([0.5, 0.5]),
        torch.tensor([0.3, 1.0]),
        MASK_ID,
        generator=torch.Generator().manual_seed(6),
        dtype=dtype,
    )
    decoded = xt != MASK_ID
    assert bool(((xs[decoded] == xt[decoded]) | (xs[decoded] == MASK_ID)).all())
    # At remasking probability 1 every decoded token of the row is remasked.
    assert bool((xs[1][decoded[1]] == MASK_ID).all())


def test_only_the_marked_decoded_positions_are_remasked() -> None:
    xt = _half_masked(2, 50, seed=7)
    remaskable = torch.ones_like(xt, dtype=torch.bool)
    remaskable[:, :10] = False
    xt[:, :5] = 1  # decoded and not remaskable
    xt[:, 5] = MASK_ID  # masked and not remaskable
    log_probs = subs_log_probs(_logits((2, 50), seed=8), xt, MASK_ID)
    xs = remasking_step(
        log_probs,
        xt,
        torch.ones(2),
        torch.ones(2),
        MASK_ID,
        remaskable=remaskable,
        generator=torch.Generator().manual_seed(9),
    )
    masked = xt == MASK_ID
    # Decoded positions not marked keep their tokens.
    kept = ~remaskable & ~masked
    assert bool(kept[:, :5].all())
    assert torch.equal(xs[kept], xt[kept])
    # Marked decoded positions are remasked (probability 1 here).
    assert bool((xs[remaskable & ~masked] == MASK_ID).all())
    # Every masked position is revealed (probability 1), marked or not:
    # the mark does not restrict revealing.
    assert bool((xs[masked] != MASK_ID).all())
    assert bool((xs[:, 5] != MASK_ID).all())


def test_a_masked_position_that_is_not_remaskable_is_revealed() -> None:
    xt = torch.tensor([[MASK_ID]])
    log_probs = subs_log_probs(_logits((1, 1), seed=20), xt, MASK_ID)
    xs = remasking_step(
        log_probs,
        xt,
        torch.ones(1),
        torch.zeros(1),
        MASK_ID,
        remaskable=torch.tensor([[False]]),
        generator=torch.Generator().manual_seed(21),
    )
    assert xs.item() != MASK_ID


@pytest.mark.parametrize("dtype", [F32, F64])
def test_with_a_dtype_a_decoded_positions_prediction_is_not_read(
    dtype: torch.dtype,
) -> None:
    xt = torch.tensor([[2, MASK_ID]])
    log_probs = subs_log_probs(_logits((1, 2), seed=22), xt, MASK_ID)
    log_probs[0, 0] = -math.inf  # an invalid row at the decoded position
    xs = remasking_step(
        log_probs,
        xt,
        torch.ones(1),
        torch.zeros(1),
        MASK_ID,
        generator=torch.Generator().manual_seed(23),
        dtype=dtype,
    )
    assert xs[0, 0] == 2 and xs[0, 1] != MASK_ID


def test_without_a_dtype_a_decoded_positions_prediction_is_drawn_from() -> None:
    xt = torch.tensor([[2, MASK_ID]])
    log_probs = subs_log_probs(_logits((1, 2), seed=22), xt, MASK_ID)
    log_probs[0, 0] = -math.inf
    with pytest.raises(RuntimeError):
        remasking_step(log_probs, xt, torch.ones(1), torch.zeros(1), MASK_ID)
    with pytest.raises(RuntimeError):
        ancestral_step(log_probs, xt, torch.ones(1), MASK_ID)


def test_a_fully_masked_and_a_fully_decoded_row() -> None:
    xt = torch.full((2, 3000), MASK_ID)
    xt[1] = 2
    log_probs = subs_log_probs(_logits((2, 3000), seed=10), xt, MASK_ID)
    xs = remasking_step(
        log_probs,
        xt,
        torch.tensor([0.4, 0.4]),
        torch.tensor([0.25, 0.25]),
        MASK_ID,
        generator=torch.Generator().manual_seed(11),
    )
    n = xt.shape[1]
    bound = _z(2) * math.sqrt(0.24 / n)  # p (1 - p) <= 0.24 for p in {0.4, 0.25}
    # A fully masked row has nothing to remask: it reveals at the reveal rate.
    assert abs(float((xs[0] != MASK_ID).double().mean()) - 0.4) <= bound
    # A fully decoded row has nothing to reveal: it remasks at the remasking rate.
    assert abs(float((xs[1] == MASK_ID).double().mean()) - 0.25) <= bound
    assert bool(((xs[1] == 2) | (xs[1] == MASK_ID)).all())


@pytest.mark.parametrize("dtype", [None, F64])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_the_expected_masked_fraction_after_a_step_is_one_minus_alpha_s(
    schedule: str, dtype: torch.dtype | None
) -> None:
    # Rows at (alpha_s, alpha_t) with eta = 1, the bound itself among them.
    pairs = [(0.2, 0.1), (0.55, 0.45), (0.9, 0.9), (0.95, 0.9), (1.0, 0.6)]
    a_s = torch.tensor([p[0] for p in pairs], dtype=F64)
    a_t = torch.tensor([p[1] for p in pairs], dtype=F64)
    n = 40_000
    generator = torch.Generator().manual_seed(12)
    x0 = torch.randint(0, MASK_ID, (len(pairs), n), generator=generator)
    xt = mask_tokens(x0, a_t.float(), MASK_ID, generator=generator)
    # Any prediction with zero mask probability: the fraction does not
    # depend on the tokens drawn.
    log_probs = subs_log_probs(_logits((len(pairs), n), seed=13), xt, MASK_ID)
    sigma = remask_probability(a_s, a_t, 1.0, schedule)  # ty: ignore[invalid-argument-type] - one of the two
    reveal = remasking_unmask_probability(a_s, a_t, sigma)
    xs = remasking_step(
        log_probs, xt, reveal, sigma, MASK_ID, generator=generator, dtype=dtype
    )
    fraction = (xs == MASK_ID).double().mean(-1)
    p = 1 - a_s
    bound = _z(len(pairs)) * (p * (1 - p) / n).sqrt()
    assert bool(((fraction - p).abs() <= bound).all()), fraction
    assert not bool((xs == MASK_ID).any(-1)[-1])  # alpha_s = 1: nothing masked


def test_the_loop_holds_the_masked_fraction() -> None:
    # Remasking at alpha_s = alpha_t = alpha_on: a position's state stays
    # masked with probability 1 - alpha_on after every step.
    alpha_on, sigma, n, steps = 0.9, 0.02, 50_000, 20
    a = torch.tensor([alpha_on], dtype=F64)
    reveal = remasking_unmask_probability(a, a, torch.tensor([sigma], dtype=F64))
    assert reveal.item() == pytest.approx(sigma * alpha_on / (1 - alpha_on))
    generator = torch.Generator().manual_seed(14)
    x0 = torch.randint(0, MASK_ID, (1, n), generator=generator)
    x = mask_tokens(x0, a.float(), MASK_ID, generator=generator)
    p = 1 - alpha_on
    bound = _z(steps) * math.sqrt(p * (1 - p) / n)
    for _ in range(steps):
        log_probs = subs_log_probs(_logits((1, n), seed=15), x, MASK_ID)
        x = remasking_step(
            log_probs, x, reveal, torch.tensor([sigma]), MASK_ID, generator=generator
        )
        assert abs(float((x == MASK_ID).double().mean()) - p) <= bound


def test_the_step_refuses_a_probability_per_position() -> None:
    xt = _half_masked(2, 8, seed=16)
    log_probs = subs_log_probs(_logits((2, 8), seed=17), xt, MASK_ID)
    with pytest.raises(ValueError, match="remask_prob"):
        remasking_step(
            log_probs, xt, torch.full((2,), 0.5), torch.full((2, 8), 0.1), MASK_ID
        )


# --- The loop's alpha ---------------------------------------------------------------


def test_the_loop_alpha_closed_form() -> None:
    times = torch.tensor([1.0, 0.8, 0.55, 0.3, 0.05, 0.025, 0.0], dtype=F64)
    alpha = loop_alpha(times, t_on=0.55, t_off=0.05, alpha_on=0.9, alpha_one=1e-3)
    expected = [
        1e-3,
        1e-3 + (0.9 - 1e-3) * 0.2 / 0.45,
        0.9,
        0.9,
        0.9,
        1 - 0.1 * 0.5,
        1.0,
    ]
    torch.testing.assert_close(alpha, torch.tensor(expected, dtype=F64))


def test_the_loop_alpha_is_continuous_non_increasing_and_holds_alpha_on() -> None:
    times = torch.linspace(1, 0, 100_001, dtype=F64)
    alpha = loop_alpha(times, t_on=0.55, t_off=0.05, alpha_on=0.9, alpha_one=0.0)
    steps = alpha[1:] - alpha[:-1]
    assert bool((steps >= 0).all())  # non-increasing in time
    # The largest jump between neighbouring times is that of the steepest
    # segment, (alpha_on - alpha_one) / (1 - t_on) per unit of time.
    assert float(steps.max()) <= 0.9 / 0.45 * 1e-5 * (1 + 1e-9)
    inside = (times <= 0.55) & (times >= 0.05)
    assert bool((alpha[inside] == 0.9).all())
    assert alpha[0] == 0.0 and alpha[-1] == 1.0


@pytest.mark.parametrize("dtype", [torch.float16, F32, F64])
@pytest.mark.parametrize("alpha_one", [0.0, 1e-3])
def test_the_loop_alpha_ends_and_level_are_exact_and_in_range(
    dtype: torch.dtype, alpha_one: float
) -> None:
    # The times are made in the dtype, where they are compared with the
    # settings rounded to it.
    times = torch.cat(
        [
            torch.tensor([1.0, 0.55, 0.3, 0.05, 0.0], dtype=dtype),
            torch.linspace(1, 0, 4097, dtype=dtype),
        ]
    )
    alpha = loop_alpha(times, t_on=0.55, t_off=0.05, alpha_on=0.9, alpha_one=alpha_one)
    assert alpha.dtype == dtype
    one = torch.tensor(alpha_one, dtype=dtype)
    assert alpha[0] == one and alpha[-1] == 1
    assert bool((alpha[1:4] == torch.tensor(0.9, dtype=dtype)).all())
    assert bool(((alpha >= one) & (alpha <= 1)).all())


LOOP_SETTINGS = [
    {"t_on": 0.55, "t_off": 0.05, "alpha_on": 0.9, "alpha_one": 0.0},
    {"t_on": 0.95, "t_off": 0.01, "alpha_on": 0.15, "alpha_one": 0.0},
    {"t_on": 0.7, "t_off": 0.3, "alpha_on": 0.5, "alpha_one": 1e-3},
]


@pytest.mark.parametrize("settings", LOOP_SETTINGS)
@pytest.mark.parametrize("dtype", [torch.float16, F32, F64])
def test_the_loop_alpha_does_not_increase_across_the_boundaries(
    dtype: torch.dtype, settings: dict[str, float]
) -> None:
    # The representable times next to each boundary, and a dense grid.
    neighbours = []
    for boundary in (settings["t_on"], settings["t_off"]):
        b = torch.tensor([boundary], dtype=dtype)
        below = torch.nextafter(b, torch.zeros_like(b))
        above = torch.nextafter(b, torch.ones_like(b))
        neighbours += [
            torch.nextafter(below, torch.zeros_like(b)),
            below,
            b,
            above,
            torch.nextafter(above, torch.ones_like(b)),
        ]
    grid = torch.linspace(0, 1, 20_001, dtype=dtype)
    times = torch.cat([grid, *neighbours]).unique().sort(descending=True).values
    alpha = loop_alpha(times, **settings)
    # Times decrease along the tensor, so alpha must not decrease.
    assert bool((alpha[1:] >= alpha[:-1]).all())
    level = torch.tensor(settings["alpha_on"], dtype=dtype)
    assert bool((alpha[times > settings["t_on"]] <= level).all())
    assert bool((alpha[times < settings["t_off"]] >= level).all())


@pytest.mark.parametrize("times", [torch.tensor([0, 1]), torch.tensor([True]), [0.5]])
def test_the_loop_alpha_refuses_times_that_are_not_floating_point(
    times: object,
) -> None:
    with pytest.raises(TypeError, match="times"):
        loop_alpha(
            times,  # ty: ignore[invalid-argument-type] - on purpose
            t_on=0.55,
            t_off=0.05,
            alpha_on=0.9,
            alpha_one=1e-3,
        )


@pytest.mark.parametrize(
    ("t_on", "t_off", "alpha_on", "alpha_one", "match"),
    [
        (0.05, 0.55, 0.9, 0.0, "t_off"),
        (1.0, 0.05, 0.9, 0.0, "t_on"),
        (0.55, 0.0, 0.9, 0.0, "t_off"),
        (0.55, 0.05, 1.0, 0.0, "alpha_on"),
        (0.55, 0.05, 0.9, 0.9, "alpha_one"),
        (0.55, 0.05, 0.9, -0.1, "alpha_one"),
    ],
)
def test_the_loop_alpha_refuses_invalid_settings(
    t_on: float, t_off: float, alpha_on: float, alpha_one: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        loop_alpha(
            torch.tensor([0.5]),
            t_on=t_on,
            t_off=t_off,
            alpha_on=alpha_on,
            alpha_one=alpha_one,
        )
