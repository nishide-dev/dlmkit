"""Tests for the analytic (Tweedie) step of a score, ``analytic_score_log_probs``.

At a position with ``j = x_t`` and the diagonal ``s_j = 1`` the step is
(``docs/discrete-diffusion.md``, 7.1)

    hat_s_y = s_y / rho - ((alpha_s - alpha_t) / alpha_t) pi_y S,   S = sum_z s_z
    p(x_s = y | x_t = j) ∝ max(0, hat_s_y) (rho delta(j, y) + (1 - rho) pi_j)

with ``rho = alpha_t / alpha_s``; under absorbing diffusion the mask is left
out at ``s = 0``. The oracles are independent of the function:

- with the score derived from a prediction of ``x_0``, the posterior mixture
  ``reverse_log_probs`` (the note, 7; ``1e-14``, as check 5 of appendix A);
- the formula transcribed directly here in float64 (``_reference_step``),
  for scores that make the clipping act;
- exact rational arithmetic (``fractions.Fraction``) for ``hat_s_y`` near
  the clipping. ``hat_s_y`` is not an output of the function: it is
  reconstructed here from the returned probabilities (see
  ``_reconstructed``);
- the data distribution, for repeated steps with the exact scores from the
  exact start: with data that factorize over positions the output follows the
  data (statistical, with fixed seeds).
"""

import math
from fractions import Fraction

import pytest
import torch
from torch import Tensor

from dlmkit.functional import sample_categorical
from dlmkit.functional.interpolating import (
    analytic_score_log_probs,
    log_score_from_x0,
    reverse_log_probs,
)
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

F64 = torch.float64
F32 = torch.float32
EPS64 = 2.0**-52
VOCAB_SIZE = 5
MASK_ID = VOCAB_SIZE - 1
LENGTH = 6


def _absorbing(dtype: torch.dtype = F64, size: int = VOCAB_SIZE) -> Tensor:
    log_pi = torch.full((size,), -torch.inf, dtype=dtype)
    log_pi[size - 1] = 0.0
    return log_pi


def _uniform(dtype: torch.dtype = F64, size: int = VOCAB_SIZE) -> Tensor:
    return torch.full((size,), -math.log(size), dtype=dtype)


PRIORS = {"absorbing": _absorbing, "uniform": _uniform}


def _pi(prior: str, size: int = VOCAB_SIZE) -> Tensor:
    if prior == "absorbing":
        pi = torch.zeros(size, dtype=F64)
        pi[size - 1] = 1.0
        return pi
    return torch.full((size,), 1 / size, dtype=F64)


def _sched(eps: float, s: list[float], t: list[float]) -> tuple[Tensor, ...]:
    """The five quantities of two times, as the sampler forms them: float64
    times, ``1 - alpha`` from the schedule and ``alpha_drop`` as the
    difference of ``one_minus_alpha``; ``s = 0`` gives exactly 1 and 0."""
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    s64, t64 = torch.tensor(s, dtype=F64), torch.tensor(t, dtype=F64)
    one_minus_s = schedule.one_minus_alpha(s64)
    one_minus_t = schedule.one_minus_alpha(t64)
    return (
        schedule.alpha(s64),
        one_minus_s,
        schedule.alpha(t64),
        one_minus_t,
        one_minus_t - one_minus_s,
    )


STEPS = {
    "first step": ([0.9], [1.0]),
    "middle": ([0.3], [0.5]),
    "last step": ([0.0], [0.01]),
    "small t": ([0.0], [1e-3]),
}


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _states(prior: str, batch: int, seed: int) -> Tensor:
    generator = _generator(seed)
    if prior == "absorbing":
        x0 = torch.randint(0, MASK_ID, (batch, LENGTH), generator=generator)
        masked = torch.rand(batch, LENGTH, generator=generator) < 0.6
        return torch.where(masked, MASK_ID, x0)
    return torch.randint(0, VOCAB_SIZE, (batch, LENGTH), generator=generator)


def _prediction(prior: str, batch: int, seed: int) -> Tensor:
    logits = 2 * torch.randn(batch, LENGTH, VOCAB_SIZE, generator=_generator(seed))
    logits = logits.double()
    if prior == "absorbing":
        logits[..., MASK_ID] = -torch.inf
    log_probs = logits.log_softmax(-1)
    return log_probs - log_probs.logsumexp(-1, keepdim=True)


# --- The derived score: the posterior mixture ------------------------------------


@pytest.mark.parametrize("step", list(STEPS))
@pytest.mark.parametrize("eps", [1e-3, 0.25])
@pytest.mark.parametrize("prior", list(PRIORS))
def test_the_derived_score_gives_the_posterior_mixture(
    prior: str, eps: float, step: str
) -> None:
    # With the score derived from a prediction, the
    # step is the posterior mixture (the note, 7), within 1e-14.
    batch = 4
    xt = _states(prior, batch, seed=1)
    log_probs = _prediction(prior, batch, seed=2)
    sched = tuple(q.expand(batch) for q in _sched(eps, *STEPS[step]))
    log_pi = PRIORS[prior]()
    log_score = log_score_from_x0(log_probs, xt, sched[2], sched[3], log_pi)

    analytic = analytic_score_log_probs(log_score, xt, *sched, log_pi)
    mixture = reverse_log_probs(log_probs, xt, *sched, log_pi)

    assert analytic.dtype == F64
    assert torch.allclose(analytic.exp(), mixture.exp(), rtol=0.0, atol=1e-14)


def test_the_posterior_mixture_comparison_detects_a_wrong_step() -> None:
    # Negative control: the same comparison fails for the step of the next
    # time pair.
    xt = _states("uniform", 4, seed=1)
    log_probs = _prediction("uniform", 4, seed=2)
    log_pi = _uniform()
    sched = tuple(q.expand(4) for q in _sched(0.25, [0.3], [0.5]))
    other = tuple(q.expand(4) for q in _sched(0.25, [0.29], [0.5]))
    log_score = log_score_from_x0(log_probs, xt, sched[2], sched[3], log_pi)
    analytic = analytic_score_log_probs(log_score, xt, *other, log_pi)
    mixture = reverse_log_probs(log_probs, xt, *sched, log_pi)
    assert not torch.allclose(analytic.exp(), mixture.exp(), rtol=0.0, atol=1e-14)


# --- Any score: the formula transcribed here --------------------------------------


def _reference_step(
    scores: Tensor,
    j: Tensor,
    sched: tuple[Tensor, ...],
    pi: Tensor,
    *,
    final_absorbing: bool = False,
    swap: bool = False,
) -> Tensor:
    """The step's probabilities ``[N, V]`` from scores ``[N, V]`` in float64.

    ``scores`` is ``s`` itself (not its log); the diagonal is set to 1 here.
    ``swap`` exchanges ``rho`` and ``1 / rho`` in ``hat_s`` (a negative
    control).
    """
    a_s, _, a_t, _, drop = (float(q.reshape(-1)[0]) for q in sched)
    size = scores.shape[-1]
    s = scores.clone()
    s[torch.arange(len(j)), j] = 1.0
    total = s.sum(-1, keepdim=True)
    inverse = a_t / a_s if swap else a_s / a_t
    hat = s * inverse - (drop / a_t) * pi * total
    diagonal = torch.nn.functional.one_hot(j, size).to(F64)
    factor = (a_t / a_s) * diagonal + (drop / a_s) * pi[j][:, None]
    weight = hat.clamp_min(0.0) * factor
    if final_absorbing:
        weight[:, size - 1] = 0.0
    return weight / weight.sum(-1, keepdim=True)


def _magnitude(scores: Tensor, j: Tensor, sched: tuple[Tensor, ...], pi: Tensor):
    """``|s_y / rho| + |c pi_y S|`` per entry, with the diagonal 1."""
    a_s, _, a_t, _, drop = (float(q.reshape(-1)[0]) for q in sched)
    s = scores.clone()
    s[torch.arange(len(j)), j] = 1.0
    total = s.sum(-1, keepdim=True)
    return s * (a_s / a_t) + (drop / a_t) * pi * total


@pytest.mark.parametrize("step", list(STEPS))
@pytest.mark.parametrize("prior", list(PRIORS))
def test_clipping_scores_match_the_formula(prior: str, step: str) -> None:
    # Scores far from a derived one: hat_s is negative for some states, and
    # the clipping acts. Tolerance: the error of each hat_s_y is of the order
    # of eps times |s_y / rho| + |c pi_y S| (a few roundings each, and the
    # exp of logsumexp for S: (8 + |log S|) eps); a probability then moves by
    # that times its factor over the normalizing sum, for each entry and for
    # the sum.
    batch = 6
    xt = _states(prior, batch, seed=3)
    log_score = 3 * torch.randn(batch, LENGTH, VOCAB_SIZE, generator=_generator(4))
    log_score = log_score.double()
    sched = tuple(q.expand(batch) for q in _sched(0.25, *STEPS[step]))
    log_pi = PRIORS[prior]()
    final = prior == "absorbing" and STEPS[step][0] == [0.0]

    probs = analytic_score_log_probs(log_score, xt, *sched, log_pi).exp()

    pi = _pi(prior)
    used = (pi[xt] > 0).reshape(-1)
    j = xt.reshape(-1)[used]
    scores = log_score.exp().reshape(-1, VOCAB_SIZE)[used]
    expected = _reference_step(scores, j, sched, pi, final_absorbing=final)
    got = probs.reshape(-1, VOCAB_SIZE)[used]
    magnitude = _magnitude(scores, j, sched, pi)
    a_s, a_t, drop = float(sched[0][0]), float(sched[2][0]), float(sched[4][0])
    diagonal = torch.nn.functional.one_hot(j, VOCAB_SIZE).to(F64)
    factor = (a_t / a_s) * diagonal + (drop / a_s) * pi[j][:, None]
    log_total = magnitude.sum(-1).log().abs().amax()
    unit = (16 + float(log_total)) * EPS64
    weight_error = unit * magnitude * factor
    norm = (_unnormalized(scores, j, sched, pi, final)).sum(-1, keepdim=True)
    tolerance = (weight_error + expected * weight_error.sum(-1, keepdim=True)) / norm
    clipped = _unnormalized(scores, j, sched, pi, final, clip=False) < 0

    assert bool(clipped.any()), "the case must make the clipping act"
    assert bool(((got - expected).abs() <= tolerance + 1e-300).all())
    # Unused positions are carried over.
    carried = probs.reshape(-1, VOCAB_SIZE)[~used]
    assert torch.equal(
        carried, torch.nn.functional.one_hot(xt.reshape(-1)[~used], VOCAB_SIZE).to(F64)
    )


def _unnormalized(
    scores: Tensor,
    j: Tensor,
    sched: tuple[Tensor, ...],
    pi: Tensor,
    final: bool,
    *,
    clip: bool = True,
) -> Tensor:
    """The weights before normalization, or ``hat_s`` itself (``clip=False``)."""
    a_s, _, a_t, _, drop = (float(q.reshape(-1)[0]) for q in sched)
    s = scores.clone()
    s[torch.arange(len(j)), j] = 1.0
    hat = s * (a_s / a_t) - (drop / a_t) * pi * s.sum(-1, keepdim=True)
    if not clip:
        return hat
    diagonal = torch.nn.functional.one_hot(j, scores.shape[-1]).to(F64)
    weight = hat.clamp_min(0.0) * (
        (a_t / a_s) * diagonal + (drop / a_s) * pi[j][:, None]
    )
    if final:
        weight[:, -1] = 0.0
    return weight


# --- hat_s near the clipping, against exact arithmetic ----------------------------


def _reconstructed(
    log_p: Tensor,
    j: int,
    size: int,
    sched: tuple[Tensor, ...],
    pi: list[Fraction],
    hat_j: Fraction,
) -> list[float]:
    """``hat_s_y`` from the returned probabilities: ``p_y / factor_y`` is
    ``hat_s_y`` up to the common normalizing constant, fixed by the exact
    ``hat_s_j`` of the diagonal (positive here)."""
    a_s, _, a_t, _, drop = (float(q[0]) for q in sched)
    factors = [
        (a_t / a_s if y == j else 0.0) + (drop / a_s) * float(pi[j])
        for y in range(size)
    ]
    reference = math.exp(float(log_p[j])) / factors[j]
    return [
        math.exp(float(log_p[y])) / factors[y] / reference * float(hat_j)
        for y in range(size)
    ]


def test_hat_s_near_the_cancellation_matches_exact_arithmetic() -> None:
    # Near the cancellation, against exact arithmetic. Uniform, V = 4: hat_s_y
    # = (alpha_s s_y - alpha_drop S / V) / alpha_t is near 0 where alpha_s s_y
    # ≈ alpha_drop S / V. The score s_y that cancels exactly is solved for, and
    # then moved by relative steps of 1e-9 to 1e-15, on both sides. The stated
    # error bound: |error of hat_s_y| is of the order of eps times |s_y / rho|
    # + |c pi_y S|; below that neither the sign nor the value is promised. The
    # reconstruction adds the error of the two returned log-probabilities.
    size, j, y = 4, 0, 1
    sched = _sched(1e-3, [0.4], [0.5])
    a_s, _, a_t, _, drop = (Fraction(float(q[0])) for q in sched)
    pi = [Fraction(1, size)] * size
    others = [Fraction(0), Fraction(0), Fraction(3, 10), Fraction(7, 20)]
    rest = sum(others)
    cancelling = drop * (1 + rest) / (size * a_s - drop)  # alpha_s s = drop S / V
    checked = 0
    for shift in (1e-9, 1e-11, 1e-13, 1e-15, -1e-15, -1e-13, -1e-11, -1e-9):
        log_s_y = math.log(float(cancelling)) + shift
        entries = [0.0, log_s_y, math.log(0.3), math.log(0.35)]
        log_score = torch.tensor([[entries]], dtype=F64)
        log_p = analytic_score_log_probs(
            log_score, torch.tensor([[j]]), *sched, _uniform(F64, size)
        )[0, 0]
        # Exact hat_s from the float inputs (each s_z = exp of its entry, the
        # float64 value, which is itself within an ulp of the library's exp).
        s = [Fraction(1)] + [Fraction(math.exp(e)) for e in entries[1:]]
        total = sum(s)
        hat = [s[z] * a_s / a_t - drop / a_t * pi[z] * total for z in range(size)]
        first = [float(s[z] * a_s / a_t) for z in range(size)]
        second = [float(drop / a_t * pi[z] * total) for z in range(size)]
        recon = _reconstructed(log_p, j, size, sched, pi, hat[j])
        bound = 32 * EPS64 * (first[y] + second[y])
        exact = float(hat[y])
        if abs(exact) > bound:
            checked += 1
            if exact < 0:
                assert float(log_p[y]) == -math.inf
            else:
                spread = 32 * EPS64 * (first[j] + second[j]) / float(hat[j])
                margin = bound + abs(exact) * (spread + 64 * EPS64)
                assert abs(recon[y] - exact) <= margin, (shift, recon[y], exact)
    assert checked >= 4


def test_adjacent_times_of_a_float32_grid() -> None:
    # t and s one float32 ulp apart: alpha_s -
    # alpha_t from the difference of one_minus_alpha in float64 is not 0, and
    # the step matches the formula. With alpha_drop exactly 0 (rho = 1) only
    # the diagonal remains: the position is carried over.
    t32 = torch.tensor([0.5], dtype=F32)
    s32 = torch.nextafter(t32, torch.zeros(1, dtype=F32))
    sched = _sched(1e-3, [float(s32)], [float(t32)])
    assert float(sched[4][0]) > 0
    xt = torch.tensor([[2, 0]])
    log_score = torch.tensor(
        [[[0.1, -0.3, 0.0, 0.7], [0.0, 0.5, -0.2, 1.0]]], dtype=F64
    )
    probs = analytic_score_log_probs(log_score, xt, *sched, _uniform(F64, 4)).exp()
    pi = _pi("uniform", 4)
    expected = _reference_step(log_score.exp()[0], xt[0], sched, pi)
    assert torch.allclose(probs[0], expected, rtol=0, atol=1e-15)
    assert bool((probs[0].gather(-1, xt[0][:, None]) < 1).all())

    same = _sched(1e-3, [0.5], [0.5])
    assert float(same[4][0]) == 0.0
    carried = analytic_score_log_probs(log_score, xt, *same, _uniform(F64, 4))
    assert torch.equal(carried.exp()[0], torch.nn.functional.one_hot(xt[0], 4).to(F64))


def test_overflowing_sums_and_products_are_rejected() -> None:
    # Each exp is finite, but S overflows, or s_y /
    # rho does.
    sched = _sched(1e-3, [0.25], [0.5])
    xt = torch.tensor([[0]])
    log_score = torch.tensor([[[0.0, 709.0, 709.0, 709.0]]], dtype=F64)
    with pytest.raises(ValueError, match=r"not finite in float64 at position \[0, 0\]"):
        analytic_score_log_probs(log_score, xt, *sched, _uniform(F64, 4))
    product = torch.tensor([[[0.0, 709.5, -1.0, -1.0]]], dtype=F64)
    with pytest.raises(ValueError, match=r"s_y / rho is not finite"):
        analytic_score_log_probs(product, xt, *sched, _uniform(F64, 4))


def test_underflowing_scores_count_as_zero() -> None:
    # exp(-800) underflows: the score counts as 0,
    # and the step differs from the exact one (with exp(-800) kept) by far
    # less than the stated error bound.
    sched = _sched(1e-3, [0.3], [0.5])
    xt = torch.tensor([[1]])
    entries = [-800.0, 0.0, 0.4, -800.0]
    log_p = analytic_score_log_probs(
        torch.tensor([[entries]], dtype=F64), xt, *sched, _uniform(F64, 4)
    )[0, 0]
    a_s, _, a_t, _, drop = (Fraction(float(q[0])) for q in sched)
    exact_s = [Fraction(math.exp(-400)) ** 2, Fraction(1), Fraction(math.exp(0.4))]
    exact_s.append(exact_s[0])
    total = sum(exact_s)
    hat = [z * a_s / a_t - drop / a_t * Fraction(1, 4) * total for z in exact_s]
    factor = [(a_t / a_s if y == 1 else 0) + drop / a_s / 4 for y in range(4)]
    weight = [max(h, Fraction(0)) * f for h, f in zip(hat, factor, strict=True)]
    norm = sum(weight)
    for y in range(4):
        exact = float(weight[y] / norm)
        assert abs(math.exp(float(log_p[y])) - exact) <= 64 * EPS64 * max(exact, 1.0)


@pytest.mark.parametrize("dtype", [F64, F32])
def test_the_dtype_of_the_score_is_kept_under_autocast(dtype: torch.dtype) -> None:
    # The returned dtype is the score's, also under autocast.
    sched = tuple(q.expand(2) for q in _sched(1e-3, [0.3], [0.5]))
    xt = _states("uniform", 2, seed=5)
    log_score = torch.randn(2, LENGTH, VOCAB_SIZE, generator=_generator(6)).to(dtype)
    plain = analytic_score_log_probs(log_score, xt, *sched, _uniform(dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = analytic_score_log_probs(log_score, xt, *sched, _uniform(dtype))
    assert plain.dtype == dtype and cast.dtype == dtype
    assert torch.equal(plain, cast)


# --- The end contract ---------------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_nan_and_plus_infinity_where_read_are_rejected(bad: float) -> None:
    sched = _sched(1e-3, [0.3], [0.5])
    log_score = torch.zeros(1, 2, 4, dtype=F64)
    log_score[0, 1, 2] = bad
    with pytest.raises(ValueError, match=r"log_score .* \[0, 1, 2\]"):
        analytic_score_log_probs(
            log_score, torch.tensor([[0, 1]]), *sched, _uniform(F64, 4)
        )


def test_entries_that_are_not_read_may_hold_anything() -> None:
    # The diagonal, the unmasked positions of absorbing diffusion and the
    # ignored positions are not read: NaN there is carried over.
    sched = _sched(1e-3, [0.3], [0.5])
    xt = torch.tensor([[3, 1, 3]])
    log_score = torch.zeros(1, 3, 4, dtype=F64)
    log_score[0, 0, 3] = math.nan  # the diagonal of a masked position
    log_score[0, 1] = math.nan  # an unmasked position
    log_score[0, 2] = math.nan  # an ignored position
    mask = torch.tensor([[True, True, False]])
    probs = analytic_score_log_probs(
        log_score, xt, *sched, _absorbing(F64, 4), mask
    ).exp()
    assert torch.isfinite(probs).all()
    assert torch.equal(probs[0, 1:], torch.nn.functional.one_hot(xt[0, 1:], 4).to(F64))
    assert float(probs[0, 0].sum()) == pytest.approx(1.0, abs=1e-15)


def test_the_last_absorbing_step_leaves_the_mask_out() -> None:
    sched = _sched(1e-3, [0.0], [0.01])
    xt = torch.tensor([[3]])
    log_score = torch.tensor([[[0.2, -1.0, 0.5, 0.0]]], dtype=F64)
    probs = analytic_score_log_probs(log_score, xt, *sched, _absorbing(F64, 4)).exp()
    assert float(probs[0, 0, 3]) == 0.0
    expected = log_score[0, 0, :3].softmax(-1)
    assert torch.allclose(probs[0, 0, :3], expected, rtol=0, atol=1e-15)
    # Every s_v of the clean states 0: nothing is left.
    zero = torch.tensor([[[-math.inf, -math.inf, -math.inf, 0.0]]], dtype=F64)
    with pytest.raises(ValueError, match=LAST_STEP_MESSAGE):
        analytic_score_log_probs(zero, xt, *sched, _absorbing(F64, 4))
    # Before the last step the same scores keep the position masked.
    middle = _sched(1e-3, [0.005], [0.01])
    kept = analytic_score_log_probs(zero, xt, *middle, _absorbing(F64, 4)).exp()
    assert float(kept[0, 0, 3]) == 1.0


# The error at the last absorbing step states what was computed (the weights
# of the clean states are 0 in float64) and lists possible causes.
LAST_STEP_MESSAGE = (
    r"at the last step \(s = 0\) every clean-state weight computed in float64 "
    r"is 0; possible causes include clean-state scores of 0 \(log s_v = -inf\), "
    r"finite log s_v so negative that s_v or its weight underflows to 0, and a "
    r"zero transition factor from the schedule quantities passed in "
    r"\(alpha_drop = 0\)"
)


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize(
    "clean",
    [
        (-math.inf, -math.inf, -math.inf),  # true zeros
        (-800.0, -800.0, -800.0),  # finite; exp underflows in float64
        (-800.0, -800.0, -math.inf),  # both kinds
    ],
)
def test_the_last_absorbing_step_message_is_accurate(
    dtype: torch.dtype, clean: tuple[float, float, float]
) -> None:
    sched = _sched(1e-3, [0.0], [0.01])
    xt = torch.tensor([[3]])
    log_score = torch.tensor([[[*clean, 0.0]]], dtype=dtype)
    with pytest.raises(ValueError, match=LAST_STEP_MESSAGE) as info:
        analytic_score_log_probs(log_score, xt, *sched, _absorbing(dtype, 4))
    # The old wording claimed every s_v is 0, which is false for -800.
    assert "every s_v of the clean states is 0" not in str(info.value)
    # The behaviour is unchanged: a log-score whose exp is representable in
    # float64 still gives a distribution over the clean states.
    near = torch.tensor([[[-700.0, -700.0, -math.inf, 0.0]]], dtype=dtype)
    probs = analytic_score_log_probs(near, xt, *sched, _absorbing(dtype, 4)).exp()
    assert torch.allclose(
        probs[0, 0], torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=dtype), atol=1e-6
    )


def _final(alpha_t: float, alpha_drop: float) -> tuple[Tensor, ...]:
    """Schedule quantities of a step to s = 0, given one by one."""
    return tuple(
        torch.tensor([v], dtype=F64)
        for v in (1.0, 0.0, alpha_t, 1.0 - alpha_t, alpha_drop)
    )


def test_the_last_absorbing_step_message_covers_weight_underflow() -> None:
    # exp(-744) is a positive subnormal in float64, but the weight
    # s_v (alpha_s / alpha_t) alpha_drop rounds to 0.
    assert math.exp(-744.0) > 0.0
    xt = torch.tensor([[3]])
    log_score = torch.tensor([[[-744.0, -744.0, -744.0, 0.0]]], dtype=F64)
    with pytest.raises(ValueError, match=LAST_STEP_MESSAGE):
        analytic_score_log_probs(log_score, xt, *_final(0.99, 0.01), _absorbing(F64, 4))


def test_the_last_absorbing_step_message_covers_a_zero_factor() -> None:
    # The quantities are accepted one by one: alpha_drop = 0 at s = 0 gives
    # every clean state a zero transition factor, with scores of 1.
    xt = torch.tensor([[3]])
    log_score = torch.zeros(1, 1, 4, dtype=F64)
    with pytest.raises(ValueError, match=LAST_STEP_MESSAGE):
        analytic_score_log_probs(log_score, xt, *_final(0.5, 0.0), _absorbing(F64, 4))


def test_checks_the_times() -> None:
    log_score = torch.zeros(1, 1, 4, dtype=F64)
    xt = torch.tensor([[0]])
    # t = 0 (alpha_t = 1) and alpha_t = 0 are outside the step.
    for bad in (_sched(1e-3, [0.0], [0.0]), _sched(0.0, [0.5], [1.0])):
        with pytest.raises(ValueError, match="must be in \\(0, 1\\)"):
            analytic_score_log_probs(log_score, xt, *bad, _uniform(F64, 4))
    reversed_times = _sched(1e-3, [0.5], [0.3])
    with pytest.raises(ValueError, match="alpha_drop must be finite and in"):
        analytic_score_log_probs(log_score, xt, *reversed_times, _uniform(F64, 4))
    with pytest.raises(ValueError, match="same dtype"):
        analytic_score_log_probs(
            log_score.float(), xt, *_sched(1e-3, [0.3], [0.5]), _uniform(F64, 4)
        )


# --- Repeated steps with the exact scores ------------------------------------------

DATA = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]], dtype=F64)  # p_0 per position
SAMPLES = 40_000
FAMILY_WISE = 1e-4


def _z(cells: int) -> float:
    """The two-sided normal quantile for a Bonferroni correction over ``cells``."""
    return float(
        torch.special.ndtri(torch.tensor(1 - FAMILY_WISE / (2 * cells), dtype=F64))
    )


def _run(
    prior: str, eps: float, steps: int, seed: int, *, swap: bool = False
) -> Tensor:
    """Draw ``SAMPLES`` sequences from the exact ``p_1`` and take ``steps``
    analytic steps with the exact per-position scores."""
    data_vocab = DATA.shape[1]
    size = data_vocab + (prior == "absorbing")
    pi = _pi(prior, size)
    log_pi = PRIORS[prior](F64, size)
    p0 = torch.zeros(DATA.shape[0], size, dtype=F64)
    p0[:, :data_vocab] = DATA
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    generator = _generator(seed)
    times = torch.linspace(1.0, 0.0, steps + 1, dtype=F64)
    alpha_1 = float(schedule.alpha(times[:1]))
    p_1 = alpha_1 * p0 + (1 - alpha_1) * pi
    x = torch.multinomial(p_1, SAMPLES, replacement=True, generator=generator).T
    for i in range(steps):
        t, s = times[i : i + 1], times[i + 1 : i + 2]
        a_t, b_t = schedule.alpha(t), schedule.one_minus_alpha(t)
        marginal = a_t * p0 + b_t * pi  # p_t per position, [L, V]
        log_marginal = marginal.log()
        current = log_marginal.gather(-1, x.T).T  # [N, L]
        log_score = log_marginal[None] - current[..., None]
        last = i == steps - 1
        b_s = torch.zeros(1, dtype=F64) if last else schedule.one_minus_alpha(s)
        a_s = torch.ones(1, dtype=F64) if last else schedule.alpha(s)
        sched = (a_s, b_s, a_t, b_t, b_t - b_s)
        if swap:
            j = x.reshape(-1)
            scores = log_score.reshape(-1, size).exp()
            probs = _reference_step(
                scores,
                j,
                sched,
                pi,
                final_absorbing=last and prior == "absorbing",
                swap=True,
            )
            log_probs = probs.log().reshape(SAMPLES, -1, size)
        else:
            log_probs = analytic_score_log_probs(
                log_score, x, *(q.expand(SAMPLES) for q in sched), log_pi
            )
        x = sample_categorical(log_probs, generator=generator)
    return x


def _frequencies_match_the_data(x: Tensor) -> bool:
    """Whether every joint cell's frequency is within the corrected binomial
    error of the data's probability."""
    data_vocab = DATA.shape[1]
    if bool((x >= data_vocab).any()):
        return False
    cells = data_vocab ** DATA.shape[0]
    index = x[:, 0] * data_vocab + x[:, 1]
    counts = torch.bincount(index, minlength=cells).double()
    expected = (DATA[0][:, None] * DATA[1][None, :]).reshape(-1)
    error = (expected * (1 - expected) / SAMPLES).sqrt()
    return bool(((counts / SAMPLES - expected).abs() <= _z(cells) * error).all())


@pytest.mark.parametrize(("prior", "eps"), [("uniform", 0.25), ("absorbing", 0.25)])
def test_repeated_steps_with_the_exact_scores_follow_the_data(
    prior: str, eps: float
) -> None:
    # From the exact p_1, the exact scores and the
    # analytic step draw the data (the positions are independent, so each
    # step's per-position distribution is the exact reverse one).
    x = _run(prior, eps, steps=6, seed=0)
    assert _frequencies_match_the_data(x)


def test_the_frequency_comparison_detects_rho_and_its_inverse_exchanged() -> None:
    # The negative control of test 6: rho in place of 1 / rho in hat_s fails
    # the same comparison at the same tolerance.
    assert _frequencies_match_the_data(_run("uniform", 0.25, steps=6, seed=0))
    assert not _frequencies_match_the_data(
        _run("uniform", 0.25, steps=6, seed=0, swap=True)
    )


@pytest.mark.parametrize("eps", [1e-3, 0.25])
def test_an_absorbing_intermediate_step_unmasks_at_the_exact_rate(eps: float) -> None:
    # With the exact score of position-dependent data, s_v = a_t p^i(v), an
    # intermediate step (s > 0) of absorbing diffusion keeps the mask with
    # probability (1 - alpha_s) / (1 - alpha_t) and reveals v with
    # (alpha_s - alpha_t) / (1 - alpha_t) p^i(v) (the note, 7). The same
    # comparison fails with rho in place of 1 / rho in hat_s.
    size = 4
    data = torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]], dtype=F64)
    sched = _sched(eps, [0.4], [0.7])
    _, b_s, a_t, b_t, drop = (float(q[0]) for q in sched)
    xt = torch.full((1, 2), size - 1)
    log_score = torch.zeros(1, 2, size, dtype=F64)
    log_score[0, :, :3] = data.log() + math.log(a_t / b_t)
    probs = analytic_score_log_probs(log_score, xt, *sched, _absorbing(F64, size))
    stay = torch.full((2, 1), b_s / b_t, dtype=F64)
    expected = torch.cat([drop / b_t * data, stay], -1)
    # The log-scores are rounded logs (|log| < 6) and the output is a log:
    # a relative error of a few tens of eps.
    assert torch.allclose(probs[0].exp(), expected, rtol=64 * EPS64, atol=0)
    swapped = _reference_step(
        log_score[0].exp(), xt[0], sched, _pi("absorbing", size), swap=True
    )
    assert not torch.allclose(swapped, expected, rtol=0, atol=1e-3)
