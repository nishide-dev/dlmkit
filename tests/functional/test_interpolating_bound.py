"""Tests for the terms of D3PM's bound in the discrete family.

``posterior_kl`` is the per-sequence sum of ``KL(q(x_s | x_t, x_0) || p(x_s |
x_t))`` with ``p`` the posterior mixture (A), and ``prior_kl`` the sum of
``KL(q(x_1 | x_0) || pi)`` (``docs/discrete-diffusion.md``, 5.1). The
reference values are computed by enumeration with plain float64 arithmetic,
independently of the module's functions, from the definitions (M), (T), (P)
and (A) of the note, 3.1-3.4.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.interpolating import (
    posterior_kl,
    posterior_log_probs,
    prior_kl,
    reverse_log_probs,
)
from dlmkit.functional.masked import subs_log_probs
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

F64 = torch.float64
F32 = torch.float32
VOCAB_SIZE = 5
MASK_ID = VOCAB_SIZE - 1
GRID = 1000  # D3PM's T
U32 = 2.0**-24  # float32 unit roundoff


def _absorbing(dtype: torch.dtype = F64) -> Tensor:
    log_pi = torch.full((VOCAB_SIZE,), -torch.inf, dtype=dtype)
    log_pi[MASK_ID] = 0.0
    return log_pi


def _uniform(dtype: torch.dtype = F64) -> Tensor:
    return torch.full((VOCAB_SIZE,), -math.log(VOCAB_SIZE), dtype=dtype)


PRIORS = {"absorbing": _absorbing, "uniform": _uniform}


def _sched(
    schedule: LogLinearInterpolatingSchedule,
    s: list[float],
    t: list[float],
    dtype: torch.dtype = F64,
) -> tuple[Tensor, ...]:
    """The five quantities of two times, from float64 times, as the components
    form them."""
    s64 = torch.tensor(s, dtype=F64)
    t64 = torch.tensor(t, dtype=F64)
    one_minus_s = schedule.one_minus_alpha(s64)
    one_minus_t = schedule.one_minus_alpha(t64)
    values = (
        schedule.alpha(s64),
        one_minus_s,
        schedule.alpha(t64),
        one_minus_t,
        one_minus_t - one_minus_s,
    )
    return tuple(value.to(dtype) for value in values)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _pairs(
    prior: str, schedule: LogLinearInterpolatingSchedule, t: list[float], seed: int
):
    """``x0`` from the data tokens, and ``x_t`` drawn from (M) at each ``t``."""
    batch, length = len(t), 6
    x0 = torch.randint(0, MASK_ID, (batch, length), generator=_generator(seed))
    alpha = schedule.alpha(torch.tensor(t, dtype=F64))[:, None]
    keep = torch.rand(batch, length, generator=_generator(seed + 1), dtype=F64) < alpha
    if prior == "absorbing":
        noise = torch.full_like(x0, MASK_ID)
    else:
        noise = torch.randint(0, VOCAB_SIZE, x0.shape, generator=_generator(seed + 2))
    return x0, torch.where(keep, x0, noise)


def _prediction(
    prior: str, xt: Tensor, seed: int = 3, dtype: torch.dtype = F64
) -> Tensor:
    """A normalized prediction that obeys the support rules of the prior."""
    logits = 2 * torch.randn(
        *xt.shape, VOCAB_SIZE, generator=_generator(seed), dtype=F64
    )
    if prior == "absorbing":
        log_probs = subs_log_probs(logits, xt, MASK_ID).to(F64)
    else:
        log_probs = logits.log_softmax(-1)
    log_probs = log_probs.to(dtype)
    return log_probs - log_probs.logsumexp(-1, keepdim=True)


# --- References by enumeration --------------------------------------------------------


def _reference_kl(
    p: list[float], x0: int, xt: int, a_s: float, a_t: float, pi: list[float]
) -> float:
    """``KL(q(x_s | x_t, x_0) || p(x_s | x_t))`` at one position, by definition."""
    size = len(pi)

    def marginal(k: int, v: int, alpha: float) -> float:  # (M)
        return alpha * (k == v) + (1 - alpha) * pi[k]

    def transition(k: int) -> float:  # (T): q(x_t = xt | x_s = k)
        keep = a_t / a_s
        return keep * (xt == k) + (1 - keep) * pi[xt]

    def posterior(k: int, v: int) -> float:  # (P)
        return transition(k) * marginal(k, v, a_s) / marginal(xt, v, a_t)

    compatible = [v for v in range(size) if marginal(xt, v, a_t) > 0]
    total = 0.0
    for k in range(size):
        q = posterior(k, x0)
        if q == 0:
            continue
        mixture = sum(p[v] * posterior(k, v) for v in compatible)  # (A)
        total += math.inf if mixture == 0 else q * math.log(q / mixture)
    return total


def _reference_posterior_kl(
    log_probs: Tensor, x0: Tensor, xt: Tensor, a_s: Tensor, a_t: Tensor, log_pi: Tensor
) -> Tensor:
    pi = log_pi.double().exp().tolist()
    out = torch.zeros(x0.shape[0], dtype=F64)
    for b in range(x0.shape[0]):
        for i in range(x0.shape[1]):
            p = log_probs[b, i].double().exp().tolist()
            out[b] += _reference_kl(
                p, int(x0[b, i]), int(xt[b, i]), float(a_s[b]), float(a_t[b]), pi
            )
    return out


def _uniform_prior_kl(alpha: float) -> float:
    """The closed form of the note, 5.1, for one position of uniform diffusion."""
    size = VOCAB_SIZE
    value = (alpha + (1 - alpha) / size) * math.log(size * alpha + 1 - alpha)
    if alpha < 1:
        value += (size - 1) * (1 - alpha) / size * math.log(1 - alpha)
    return value


# --- posterior_kl: values ----------------------------------------------------------

# Pairs (s, t), including s = 0 (the reconstruction step) and t = 1.
TIMES = ([0.0, 0.2, 0.5, 0.0, 0.6], [0.3, 0.5, 0.9, 1.0, 1.0])


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("eps", [0.0, 0.1])
def test_posterior_kl_matches_enumeration(prior: str, eps: float) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    s, t = TIMES
    sched = _sched(schedule, s, t)
    log_pi = PRIORS[prior]()
    x0, xt = _pairs(prior, schedule, t, seed=0)
    log_probs = _prediction(prior, xt)

    kl = posterior_kl(log_probs, x0, xt, *sched, log_pi)

    expected = _reference_posterior_kl(log_probs, x0, xt, sched[0], sched[2], log_pi)
    torch.testing.assert_close(kl, expected, rtol=1e-12, atol=1e-13)
    assert kl.dtype == F64


@pytest.mark.parametrize("prior", PRIORS)
def test_posterior_kl_is_the_kl_to_reverse_log_probs(prior: str) -> None:
    # p is the posterior mixture (A) that the sampler draws from.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    s, t = TIMES
    sched = _sched(schedule, s, t)
    log_pi = PRIORS[prior]()
    x0, xt = _pairs(prior, schedule, t, seed=4)
    log_probs = _prediction(prior, xt, seed=5)

    log_q = posterior_log_probs(x0, xt, *sched, log_pi)
    log_p = reverse_log_probs(log_probs, xt, *sched, log_pi)
    support = ~torch.isneginf(log_q)
    terms = torch.where(support, log_q.exp() * (log_q - log_p), 0.0)

    kl = posterior_kl(log_probs, x0, xt, *sched, log_pi)

    torch.testing.assert_close(kl, terms.sum((-1, -2)), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("prior", PRIORS)
def test_posterior_kl_is_nonnegative_and_zero_at_the_truth(prior: str) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    s, t = TIMES
    sched = _sched(schedule, s, t)
    log_pi = PRIORS[prior]()
    x0, xt = _pairs(prior, schedule, t, seed=6)

    for seed in range(20):
        kl = posterior_kl(_prediction(prior, xt, seed=seed), x0, xt, *sched, log_pi)
        assert bool((kl >= 0).all())
        assert bool((kl > 1e-3).any())  # the random predictions are wrong

    # p = q: a prediction that puts all its mass on x_0 makes the mixture (A)
    # the true posterior.
    truth = torch.nn.functional.one_hot(x0, VOCAB_SIZE).to(F64).log()
    kl = posterior_kl(truth, x0, xt, *sched, log_pi)
    torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=1e-14)


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("dtype", [F64, F32])
def test_reconstruction_step_is_the_cross_entropy(
    prior: str, dtype: torch.dtype
) -> None:
    # s = 0: alpha_s = 1, so q(x_0 | x_t, x_0) is the point mass on x_0 and
    # the KL is -log p(x_0) at each position that uses the prediction (the
    # note, 5.1, l_1).
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    t = [0.001, 0.3, 1.0]
    sched = _sched(schedule, [0.0] * 3, t, dtype)
    log_pi = PRIORS[prior](dtype)
    x0, xt = _pairs(prior, schedule, t, seed=7)
    log_probs = _prediction(prior, xt, dtype=dtype)

    kl = posterior_kl(log_probs, x0, xt, *sched, log_pi)

    used = (
        xt == MASK_ID if prior == "absorbing" else torch.ones_like(xt, dtype=torch.bool)
    )
    nll = -log_probs.gather(-1, x0[..., None])[..., 0]
    expected = torch.where(used, nll, 0.0).sum(-1)
    tolerance = 1e-14 if dtype == F64 else 8 * U32
    torch.testing.assert_close(kl, expected, rtol=tolerance, atol=tolerance)


def _absorbing_closed_form(
    log_probs: Tensor, x0: Tensor, xt: Tensor, a_s: float, a_t: float
) -> Tensor:
    """The exact KL for these inputs, in float64 (the note, 5.1).

    At a masked position ``q(x_s = x_0) = (a_s - a_t) / (1 - a_t)`` and
    ``q(x_s = m) = (1 - a_s) / (1 - a_t)``; with zero mask probability ``p(x_s
    = x_0) = q(x_s = x_0) p(x_0)`` and ``p(x_s = m) = q(x_s = m) sum_v p(v)``.
    So the KL is ``q(x_s = x_0) (-log p(x_0)) - q(x_s = m) log sum_v p(v)``:
    the first term of the note for a normalized ``p``, plus what a float32
    normalization residual contributes exactly.
    """
    lp = log_probs.double()
    unmask = (a_s - a_t) / (1 - a_t)
    stay = (1 - a_s) / (1 - a_t)
    nll = -lp.gather(-1, x0[..., None])[..., 0]
    residual = lp.logsumexp(-1)
    per_position = unmask * nll - stay * residual
    return torch.where(xt == MASK_ID, per_position, 0.0).sum(-1)


# Adjacent times of the T = 1000 grid: i = 1 (to s = 0), 2, 368, 500 and T.
GRID_STEPS = [1, 2, 368, 500, GRID]


@pytest.mark.parametrize("dtype", [F64, F32])
def test_absorbing_kl_on_adjacent_grid_times(dtype: torch.dtype) -> None:
    # The KL of a step is about nll / i, small for late steps; the float32
    # value must keep its relative precision there, which is why alpha_s -
    # alpha_t is formed from float64 times.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    s = [(i - 1) / GRID for i in GRID_STEPS]
    t = [i / GRID for i in GRID_STEPS]
    sched = _sched(schedule, s, t, dtype)
    batch = len(GRID_STEPS)
    x0 = torch.randint(0, MASK_ID, (batch, 64), generator=_generator(8))
    masked = torch.rand(batch, 64, generator=_generator(9)) < 0.5
    masked[-1] = True  # at t = 1 and eps = 0 every position is masked
    xt = torch.where(masked, MASK_ID, x0)
    log_probs = _prediction("absorbing", xt, seed=10, dtype=dtype)

    kl = posterior_kl(log_probs, x0, xt, *sched, _absorbing(dtype))

    sched64 = _sched(schedule, s, t)
    expected = torch.stack(
        [
            _absorbing_closed_form(
                log_probs[b : b + 1],
                x0[b : b + 1],
                xt[b : b + 1],
                float(sched64[0][b]),
                float(sched64[2][b]),
            )[0]
            for b in range(batch)
        ]
    )
    if dtype == F64:
        torch.testing.assert_close(kl, expected, rtol=1e-13, atol=0)
        return
    # float32: the KL is q(x_s = x_0) times the sum of -log p(x_0) over the
    # masked positions, with log q(x_s = x_0) a sum of the logs of alpha_s - alpha_t,
    # alpha_s and 1 - alpha_t, each rounded once, and the sums rounded too: a
    # relative error of about 2 u per unit of those logs, here bounded by
    # twice that, plus the rounding of the sum over positions.
    assert bool((_relative_error(kl, expected) <= _relative_bound(sched64)).all())


def _relative_error(value: Tensor, expected: Tensor) -> Tensor:
    return (value.double() - expected).abs() / expected


def _relative_bound(sched: tuple[Tensor, ...]) -> Tensor:
    alpha_s, _, _, one_minus_alpha_t, alpha_drop = sched
    logs = (
        alpha_drop.log().abs() + 2 * alpha_s.log().abs() + one_minus_alpha_t.log().abs()
    )
    return 4 * U32 * (logs + 1)


@pytest.mark.recorded_cpu
def test_adjacent_grid_check_rejects_the_kl_from_two_logs() -> None:
    # Negative control: sum_k q_k (log q_k - log p_k), from posterior_log_probs
    # and reverse_log_probs, subtracts two nearly equal logs at x_s = m and
    # fails the same bound on the steps of the middle of the grid.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    s = [(i - 1) / GRID for i in GRID_STEPS]
    t = [i / GRID for i in GRID_STEPS]
    sched = _sched(schedule, s, t, F32)
    batch = len(GRID_STEPS)
    x0 = torch.randint(0, MASK_ID, (batch, 64), generator=_generator(8))
    masked = torch.rand(batch, 64, generator=_generator(9)) < 0.5
    masked[-1] = True
    xt = torch.where(masked, MASK_ID, x0)
    log_probs = _prediction("absorbing", xt, seed=10, dtype=F32)
    log_q = posterior_log_probs(x0, xt, *sched, _absorbing(F32))
    log_p = reverse_log_probs(log_probs, xt, *sched, _absorbing(F32))
    support = ~torch.isneginf(log_q)
    two_logs = torch.where(
        support, log_q.exp() * (log_q - torch.where(support, log_p, 0.0)), 0.0
    ).sum((-1, -2))

    sched64 = _sched(schedule, s, t)
    expected = torch.stack(
        [
            _absorbing_closed_form(
                log_probs[b : b + 1],
                x0[b : b + 1],
                xt[b : b + 1],
                float(sched64[0][b]),
                float(sched64[2][b]),
            )[0]
            for b in range(batch)
        ]
    )
    within = _relative_error(two_logs, expected) <= _relative_bound(sched64)
    assert not bool(within[2:4].any())  # i = 368 and 500


def test_uniform_float32_on_adjacent_grid_times_matches_float64() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    s = [(i - 1) / GRID for i in GRID_STEPS]
    t = [i / GRID for i in GRID_STEPS]
    x0, xt = _pairs("uniform", schedule, t, seed=11)
    log_probs32 = _prediction("uniform", xt, seed=12, dtype=F32)
    # The float64 input is the same distribution, renormalized in float64.
    log_probs64 = log_probs32.double()
    log_probs64 = log_probs64 - log_probs64.logsumexp(-1, keepdim=True)

    kl32 = posterior_kl(
        log_probs32, x0, xt, *_sched(schedule, s, t, F32), _uniform(F32)
    )
    kl64 = posterior_kl(log_probs64, x0, xt, *_sched(schedule, s, t), _uniform())

    # Per position: a normalization residual of at most (V + 8) 2^-23 and a
    # few roundings of logs of size at most log(T V) ~ 8.5.
    length = x0.shape[1]
    bound = length * ((VOCAB_SIZE + 8) * 2 * U32 + 32 * U32 * (1 + math.log(GRID * 5)))
    assert bool(((kl32.double() - kl64).abs() <= bound).all())
    assert bool((kl64 > 0).all())


# --- posterior_kl: ends, zeros, ignored positions, gradients --------------------------


@pytest.mark.parametrize("prior", PRIORS)
def test_alpha_t_zero_is_computed_without_singularity(prior: str) -> None:
    # eps = 0 and t = 1: alpha_t = 0, the last step of D3PM's chain.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    s, t = [0.0, 0.5, 1 - 1 / GRID], [1.0, 1.0, 1.0]
    sched = _sched(schedule, s, t)
    x0, xt = _pairs(prior, schedule, t, seed=13)
    if prior == "absorbing":
        assert bool((xt == MASK_ID).all())
    log_probs = _prediction(prior, xt, seed=14).requires_grad_()
    log_pi = PRIORS[prior]()

    kl = posterior_kl(log_probs, x0, xt, *sched, log_pi)
    kl.sum().backward()

    expected = _reference_posterior_kl(
        log_probs.detach(), x0, xt, sched[0], sched[2], log_pi
    )
    torch.testing.assert_close(kl.detach(), expected, rtol=1e-12, atol=1e-13)
    assert log_probs.grad is not None
    assert bool(torch.isfinite(log_probs.grad).all())


def test_posterior_kl_rejects_impossible_pairs() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    x0 = torch.tensor([[0, 1]])
    log_pi = _absorbing()
    # An unmasked x_t that differs from x_0.
    xt = torch.tensor([[2, 1]])
    log_probs = _prediction("absorbing", xt)
    with pytest.raises(ValueError, match="q\\(x_t \\| x_0\\) = 0"):
        posterior_kl(log_probs, x0, xt, *_sched(schedule, [0.2], [0.5]), log_pi)
    # An unmasked x_t at alpha_t = 0 (t = 1, eps = 0), even if it equals x_0.
    xt = torch.tensor([[0, MASK_ID]])
    with pytest.raises(ValueError, match="q\\(x_t \\| x_0\\) = 0"):
        posterior_kl(log_probs, x0, xt, *_sched(schedule, [0.5], [1.0]), log_pi)


def test_unmasked_positions_contribute_zero_without_reading_the_prediction() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    sched = _sched(schedule, [0.2], [0.5])
    x0 = torch.tensor([[0, 1, 2, 3]])
    xt = torch.tensor([[0, 1, MASK_ID, MASK_ID]])
    log_probs = _prediction("absorbing", xt)
    garbage = log_probs.clone()
    garbage[0, :2] = torch.nan  # unmasked positions are not read

    kl = posterior_kl(garbage, x0, xt, *sched, _absorbing())

    only_masked = posterior_kl(
        log_probs[:, 2:], x0[:, 2:], xt[:, 2:], *sched, _absorbing()
    )
    torch.testing.assert_close(kl, only_masked, rtol=0, atol=0)


@pytest.mark.parametrize("prior", PRIORS)
def test_zero_probabilities_give_infinity_only_where_q_is_positive(prior: str) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    log_pi = PRIORS[prior]()
    x0 = torch.tensor([[0, 1], [0, 1]])
    xt = torch.tensor([[MASK_ID, MASK_ID], [MASK_ID, MASK_ID]])
    if prior == "uniform":
        xt = torch.tensor([[2, 1], [2, 1]])
    # Row 0 puts no mass on its true tokens; row 1 none on token 3 only.
    log_probs = torch.full((2, 2, VOCAB_SIZE), 0.0, dtype=F64)
    log_probs[..., MASK_ID] = -torch.inf if prior == "absorbing" else 0.0
    log_probs[0, 0, 0] = -torch.inf
    log_probs[0, 1, 1] = -torch.inf
    log_probs[1, :, 3] = -torch.inf
    log_probs = log_probs - log_probs.logsumexp(-1, keepdim=True)

    for s in [0.0, 0.3]:
        leaf = log_probs.clone().requires_grad_()
        kl = posterior_kl(leaf, x0, xt, *_sched(schedule, [s] * 2, [0.6] * 2), log_pi)
        # Row 1 is finite with a finite gradient.
        assert bool(torch.isfinite(kl[1]))
        kl[1].backward()
        assert leaf.grad is not None
        assert bool(torch.isfinite(leaf.grad).all())
        # Row 0: q(x_s = x_0) > 0 and p(x_s = x_0) = 0 under absorbing
        # diffusion at any s, and under uniform diffusion at s = 0 only (for
        # s > 0 every state keeps a positive probability under (A)).
        if prior == "absorbing" or s == 0.0:
            assert kl[0].item() == math.inf
        else:
            assert bool(torch.isfinite(kl[0]))


@pytest.mark.parametrize("prior", PRIORS)
def test_ignored_positions_are_not_read_or_counted(prior: str) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    sched = _sched(schedule, [0.2, 0.0], [0.5, 1.0])
    log_pi = PRIORS[prior]()
    x0, xt = _pairs(prior, schedule, [0.5, 1.0], seed=15)
    log_probs = _prediction(prior, xt, seed=16)
    attention_mask = torch.ones_like(x0, dtype=torch.bool)
    attention_mask[:, -2:] = False
    x0_ignored = x0.clone()
    x0_ignored[:, -2:] = -100
    log_probs_ignored = log_probs.clone()
    log_probs_ignored[:, -2:] = torch.nan
    leaf = log_probs_ignored.requires_grad_()

    kl = posterior_kl(leaf, x0_ignored, xt, *sched, log_pi, attention_mask)
    kl.sum().backward()

    expected = posterior_kl(log_probs[:, :-2], x0[:, :-2], xt[:, :-2], *sched, log_pi)
    torch.testing.assert_close(kl.detach(), expected, rtol=0, atol=0)
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    assert bool((leaf.grad[:, -2:] == 0).all())


def test_a_sequence_without_valid_positions_gives_zero() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    x0, xt = _pairs("uniform", schedule, [0.5, 0.5], seed=17)
    attention_mask = torch.ones_like(x0, dtype=torch.bool)
    attention_mask[1] = False

    kl = posterior_kl(
        _prediction("uniform", xt),
        x0,
        xt,
        *_sched(schedule, [0.2] * 2, [0.5] * 2),
        _uniform(),
        attention_mask,
    )

    assert kl[1].item() == 0.0
    assert kl[0].item() > 0.0


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_gradient_is_finite_and_bounded_on_the_grid(prior: str, eps: float) -> None:
    # The gradient of each position's KL in log_probs[v] is a sum of posterior
    # weights in [0, 1] times q, so at most 1 in absolute value.
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    s = [0.0, 0.0, (GRID - 1) / GRID, 0.499, 0.2]
    t = [1 / GRID, 1.0, 1.0, 0.5, 0.9]
    sched = _sched(schedule, s, t, F32)
    x0, xt = _pairs(prior, schedule, t, seed=18)
    leaf = _prediction(prior, xt, seed=19, dtype=F32).requires_grad_()

    kl = posterior_kl(leaf, x0, xt, *sched, PRIORS[prior](F32))
    kl.sum().backward()

    assert bool(torch.isfinite(kl).all())
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    assert leaf.grad.abs().max().item() <= 1 + 1e-5


def test_posterior_kl_checks_its_arguments() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    sched = _sched(schedule, [0.2], [0.5])
    x0 = torch.tensor([[0, 1]])
    xt = torch.tensor([[MASK_ID, 1]])
    log_probs = _prediction("absorbing", xt)
    log_pi = _absorbing()

    with pytest.raises(ValueError, match="bfloat16"):
        posterior_kl(log_probs.bfloat16(), x0, xt, *sched, log_pi)
    with pytest.raises(ValueError, match="same dtype"):
        posterior_kl(log_probs.float(), x0, xt, *sched, log_pi)
    on_mask = log_probs.clone()
    on_mask[0, 0] = torch.tensor([0.0, -1, -1, -1, -2]).log_softmax(-1)
    with pytest.raises(ValueError, match="mask token"):
        posterior_kl(on_mask, x0, xt, *sched, log_pi)
    with pytest.raises(ValueError, match="normalized"):
        posterior_kl(log_probs - 0.1, x0, xt, *sched, log_pi)
    with pytest.raises(ValueError, match="one_minus_alpha_t must be positive"):
        posterior_kl(log_probs, x0, xt, *_sched(schedule, [0.0], [0.0]), log_pi)
    with pytest.raises(ValueError, match="x0 must be in"):
        posterior_kl(log_probs, torch.tensor([[7, 1]]), xt, *sched, log_pi)
    with pytest.raises(ValueError, match="log_pi"):
        posterior_kl(log_probs, x0, xt, *sched, torch.zeros(VOCAB_SIZE, dtype=F64))
    with pytest.raises(TypeError, match="xt"):
        posterior_kl(log_probs, x0, xt.float(), *sched, log_pi)


def test_posterior_kl_ignores_autocast() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    sched = _sched(schedule, [0.2, 0.0], [0.5, 1.0], F32)
    x0, xt = _pairs("uniform", schedule, [0.5, 1.0], seed=20)
    log_probs = _prediction("uniform", xt, dtype=F32)

    plain = posterior_kl(log_probs, x0, xt, *sched, _uniform(F32))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        autocast = posterior_kl(log_probs, x0, xt, *sched, _uniform(F32))

    assert autocast.dtype == F32
    assert torch.equal(plain, autocast)


# --- prior_kl ------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.0, 1e-3, 0.1, 0.5, 0.9])
@pytest.mark.parametrize("dtype", [F64, F32])
def test_uniform_prior_kl_is_the_closed_form(alpha: float, dtype: torch.dtype) -> None:
    x0 = torch.randint(0, VOCAB_SIZE, (2, 7), generator=_generator(21))
    attention_mask = torch.ones_like(x0, dtype=torch.bool)
    attention_mask[1, 4:] = False
    alphas = torch.tensor([alpha] * 2, dtype=F64)

    kl = prior_kl(
        x0, alphas.to(dtype), (1 - alphas).to(dtype), _uniform(dtype), attention_mask
    )

    expected = torch.tensor([7, 4], dtype=F64) * _uniform_prior_kl(alpha)
    assert kl.dtype == dtype
    if dtype == F64:
        torch.testing.assert_close(kl, expected, rtol=1e-13, atol=1e-15)
    else:
        # A few float32 roundings of terms of size at most log V per position.
        bound = 7 * 16 * U32 * math.log(VOCAB_SIZE)
        assert bool(((kl.double() - expected).abs() <= bound).all())
    if alpha == 0.0:
        assert bool((kl == 0).all())


def test_absorbing_prior_kl_is_zero_at_alpha_zero_and_infinite_otherwise() -> None:
    log_pi = _absorbing()
    x0 = torch.tensor([[0, 1], [2, 3], [1, MASK_ID]])
    attention_mask = torch.tensor([[True, True], [False, False], [False, True]])

    zero = prior_kl(
        x0, torch.zeros(3, dtype=F64), torch.ones(3, dtype=F64), log_pi, attention_mask
    )
    alpha = torch.full((3,), 1e-3, dtype=F64)
    positive = prior_kl(x0, alpha, 1 - alpha, log_pi, attention_mask)

    assert torch.equal(zero, torch.zeros(3, dtype=F64))
    # Row 0: x_0 survives with probability alpha, which pi does not allow.
    # Row 1: no valid position. Row 2: the only valid token is the mask, for
    # which q(x_1 | x_0) = pi.
    assert positive.tolist() == [math.inf, 0.0, 0.0]


@pytest.mark.parametrize("prior", PRIORS)
def test_prior_kl_matches_enumeration(prior: str) -> None:
    log_pi = PRIORS[prior]()
    pi = log_pi.exp().tolist()
    x0 = torch.randint(0, MASK_ID, (3, 4), generator=_generator(22))
    alpha = torch.tensor([0.0, 0.2, 0.7], dtype=F64)

    kl = prior_kl(x0, alpha, 1 - alpha, log_pi)

    for b in range(3):
        a = float(alpha[b])
        expected = 0.0
        for i in range(4):
            for k in range(VOCAB_SIZE):
                q = a * (k == int(x0[b, i])) + (1 - a) * pi[k]
                if q > 0:
                    expected += math.inf if pi[k] == 0 else q * math.log(q / pi[k])
        if math.isinf(expected):
            assert kl[b].item() == math.inf
        else:
            assert kl[b].item() == pytest.approx(expected, rel=1e-13, abs=1e-15)


def test_prior_kl_checks_x0_at_valid_positions_only() -> None:
    alpha = torch.tensor([0.1], dtype=F64)
    x0 = torch.tensor([[0, -100]])

    with pytest.raises(ValueError, match="x0 must be in"):
        prior_kl(x0, alpha, 1 - alpha, _uniform())
    kl = prior_kl(x0, alpha, 1 - alpha, _uniform(), torch.tensor([[True, False]]))
    assert kl.item() == pytest.approx(_uniform_prior_kl(0.1), rel=1e-13)


def test_prior_kl_checks_its_arguments() -> None:
    x0 = torch.tensor([[0, 1]])
    alpha = torch.tensor([0.1], dtype=F64)
    with pytest.raises(ValueError, match="alpha must be finite"):
        prior_kl(x0, alpha + 1, -alpha, _uniform())
    with pytest.raises(ValueError, match="log_pi"):
        prior_kl(x0, alpha, 1 - alpha, torch.zeros(VOCAB_SIZE, dtype=F64))
    with pytest.raises(ValueError, match="\\[B\\]"):
        prior_kl(x0, alpha.expand(2), (1 - alpha).expand(2), _uniform())
