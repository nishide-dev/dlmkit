"""Tests for the plug-in reading of a prediction under uniform diffusion.

UDLM (Schiff et al., arXiv:2412.10193v3) and Duo (Sahoo et al.,
arXiv:2506.10892v3) read the network's output as a distribution ``x_theta``
over the ``V`` tokens and substitute it for the clean data in the posterior
(UDLM eq. 15, Duo eq. 5). The note (``docs/discrete-diffusion.md``, 3.7 and
6.12) derives that this reverse step is the posterior mixture (A) of the
reweighted prediction ``p^B(v) ∝ x_theta(v) q(x_t | v)``, and that UDLM's
continuous-time bound (UDLM eq. 18) is the score entropy of the score
``xbar_theta_y / xbar_theta_{x_t}`` with ``xbar_theta = V alpha x_theta + (1 -
alpha)``.

The references are written here from the papers' equations and evaluated with
Python's ``decimal`` at 60 digits, independently of the library:

- ``p^B`` from its definition;
- UDLM eq. 15 (the plug-in reverse step) and eq. 14 (the true posterior);
- UDLM eq. 18 (the integrand of the continuous-time bound), and the limit of
  ``KL(q(z_s | z_t, x) || p_theta(z_s | z_t)) / (t - s)`` as ``s -> t``
  (UDLM eqs. 16 and 17) from eqs. 14 and 15;
- Duo eq. 17 (its rewritten integrand), with its printed sign and with the
  opposite sign.

Tolerances. The references are exact to far below float64; the comparisons
bound the error of the float64 computation. The budgets rest on an
assumption, not a proven property of torch: that each operation, the
elementary functions (``log``, ``exp``, ``logaddexp``, ``log_softmax``)
included, rounds once with an error of at most ``2 u`` times the magnitude
``M`` of its operands (``u = 2^-53``). Under it, a result formed by a chain
of at most ``n`` operations has an absolute error of at most ``2 n u (1 +
M)``. ``n`` is ``V + 8`` for the functions of this
module (a log-sum-exp over the ``V`` tokens and at most eight operations
before and after it), and ``M`` is the largest magnitude of a logarithm that
enters: of the prediction, of ``alpha``, of ``1 - alpha`` and of ``V``. The
score entropy sums at most ``V L`` terms, each formed by at most eight
operations from the score; its budget is ``2 (V L + 8) u E`` with ``E`` the sum
of the terms' magnitudes, plus the error of the score passed in times the
derivative of each term with respect to the log-score, ``|s - r|``. The
float32 cases use the same budgets with ``u = 2^-24``.

Margin. On the CPU with torch 2.15, every comparison of this file still
passed with all budgets multiplied by 0.15, and one failed at 0.1: the
observed errors use at most about 15% of the budgets, a factor of about six
below them for platforms whose elementary functions are less accurate.
"""

import math
from decimal import Decimal, localcontext

import pytest
import torch
from torch import Tensor

from dlmkit.functional.interpolating import (
    log_score_from_x0,
    reverse_log_probs,
    score_entropy,
    score_entropy_from_log_score,
)
from dlmkit.functional.uniform import plug_in_log_probs, plug_in_log_score

F64 = torch.float64
U = 2.0**-53
PRECISION = 60
V = 6
L = 5
B = 4

# (alpha_t, 1 - alpha_t), each pair a row: alpha at 0, near 0, in the middle
# and near 1. Every value is a dyadic fraction, so each pair sums to exactly 1
# in float64 and the references read the same alpha and 1 - alpha as the
# function.
TIMES = [
    (0.0, 1.0),
    (2.0**-40, 1.0 - 2.0**-40),
    (2.0**-10, 1.0 - 2.0**-10),
    (0.25, 0.75),
    (0.75, 0.25),
    (1.0 - 2.0**-30, 2.0**-30),
    (1.0 - 2.0**-40, 2.0**-40),
]


# --- inputs ---------------------------------------------------------------------------


def _log_probs(seed: int, rows: int, tiny: bool) -> Tensor:
    """Normalized log-probabilities ``[rows, L, V]``; with ``tiny``, some
    entries far below the smallest float64 (their ``exp`` is 0) but finite."""
    g = torch.Generator().manual_seed(seed)
    logits = 3 * torch.randn(rows, L, V, generator=g, dtype=F64)
    if tiny:
        logits[:, ::2, 1] = -1000.0
        logits[:, 1::2, 4] = -800.0
    return logits.log_softmax(-1)


def _tokens(log_probs: Tensor) -> Tensor:
    """``x_t``: the argmax of the prediction at even positions, another token
    (the argmin) at odd positions, so both cases occur in every row."""
    best = log_probs.argmax(-1)
    worst = log_probs.argmin(-1)
    positions = torch.arange(L)
    return torch.where(positions % 2 == 0, best, worst)


def _x0(seed: int, xt: Tensor) -> Tensor:
    """Clean tokens: equal to ``x_t`` at some positions, different at others."""
    g = torch.Generator().manual_seed(seed)
    other = (xt + torch.randint(1, V, xt.shape, generator=g)) % V
    keep = torch.rand(xt.shape, generator=g) < 0.5
    return torch.where(keep, xt, other)


def _times(pairs: list[tuple[float, float]]) -> tuple[Tensor, Tensor]:
    alpha = torch.tensor([a for a, _ in pairs], dtype=F64)
    rest = torch.tensor([b for _, b in pairs], dtype=F64)
    return alpha, rest


# --- references, from the papers ------------------------------------------------------


def _d(value: float) -> Decimal:
    return Decimal(value)


def _row(log_probs: Tensor, b: int, i: int) -> list[Decimal]:
    return [_d(float(v)).exp() for v in log_probs[b, i]]


def _marginal(alpha: Decimal, rest: Decimal, size: int, j: int, v: int) -> Decimal:
    """``q(x_t = j | x_0 = v) = alpha delta(j, v) + (1 - alpha) / V`` (UDLM eq. 1)."""
    return (alpha if j == v else Decimal(0)) + rest / size


def _ref_plug_in(p: list[Decimal], j: int, alpha: Decimal, rest: Decimal) -> list:
    """``p^B(v) = p(v) q(x_t | v) / sum_u p(u) q(x_t | u)``."""
    size = len(p)
    weights = [p[v] * _marginal(alpha, rest, size, j, v) for v in range(size)]
    total = sum(weights)
    return [w / total for w in weights]


def _xbar(x: list[Decimal], alpha: Decimal, rest: Decimal) -> list[Decimal]:
    """``xbar = N alpha x + (1 - alpha) 1`` (UDLM below eq. 17)."""
    size = len(x)
    return [size * alpha * xv + rest for xv in x]


def _udlm_eq15(
    x: list[Decimal],
    j: int,
    alpha_s: Decimal,
    rest_s: Decimal,
    alpha_t: Decimal,
    rest_t: Decimal,
) -> list[Decimal]:
    """UDLM eq. 15 (eq. 14 when ``x`` is one-hot): the distribution of ``z_s``.

    ``[N alpha_t z_t ⊙ x + (alpha_{t|s} - alpha_t) z_t + (alpha_s - alpha_t) x
    + (alpha_s - alpha_t)(1 - alpha_s) / (N alpha_s) 1] / [N alpha_t <z_t, x>
    + 1 - alpha_t]``, with ``alpha_{t|s} = alpha_t / alpha_s``.
    """
    size = len(x)
    ratio = alpha_t / alpha_s
    drop = alpha_s - alpha_t
    denominator = size * alpha_t * x[j] + rest_t
    out = []
    for k in range(size):
        z = Decimal(1) if k == j else Decimal(0)
        numerator = (
            size * alpha_t * z * x[k]
            + (ratio - alpha_t) * z
            + drop * x[k]
            + drop * rest_s / (size * alpha_s)
        )
        out.append(numerator / denominator)
    return out


def _udlm_eq18(
    x_theta: list[Decimal],
    x0: int,
    j: int,
    alpha: Decimal,
    rest: Decimal,
    alpha_prime: Decimal,
) -> Decimal:
    """The integrand of UDLM eq. 18 at one position, sign as printed:

    ``alpha'_t / (N alpha_t) [N / xbar_i - N / xbar_theta_i - sum_{j: (z_t)_j
    = 0} xbar_j / xbar_i log(xbar_theta_i xbar_j / (xbar_theta_j xbar_i))]``.
    """
    size = len(x_theta)
    one_hot = [Decimal(1) if v == x0 else Decimal(0) for v in range(size)]
    xbar = _xbar(one_hot, alpha, rest)
    xbar_theta = _xbar(x_theta, alpha, rest)
    bracket = size / xbar[j] - size / xbar_theta[j]
    for k in range(size):
        if k == j:
            continue
        bracket -= (
            xbar[k]
            / xbar[j]
            * (xbar_theta[j] * xbar[k] / (xbar_theta[k] * xbar[j])).ln()
        )
    return alpha_prime / (size * alpha) * bracket


def _duo_eq17_printed(
    x_theta: list[Decimal],
    x0: int,
    j: int,
    alpha: Decimal,
    rest: Decimal,
    alpha_prime: Decimal,
) -> Decimal:
    """Duo eq. 17 as printed (with ``kappa_t = (1 - alpha_t) / (K alpha_t + 1 -
    alpha_t)`` from its Appendix A.6):

    ``-alpha'_t / (K alpha_t) [K / xbar_i - K / xbar_theta_i - (kappa_t
    1[z_t = x] + 1[z_t != x]) sum_j log(xbar_theta_i / xbar_theta_j) - K
    alpha_t / (1 - alpha_t) log(xbar_theta_i / xbar_theta_m) 1[z_t != x] -
    ((K - 1) kappa_t 1[z_t = x] - 1[z_t != x] / kappa_t) log kappa_t]``
    """
    size = len(x_theta)
    one_hot = [Decimal(1) if v == x0 else Decimal(0) for v in range(size)]
    xbar = _xbar(one_hot, alpha, rest)
    xbar_theta = _xbar(x_theta, alpha, rest)
    kappa = rest / (size * alpha + rest)
    same = j == x0
    logs = sum((xbar_theta[j] / xbar_theta[k]).ln() for k in range(size))
    bracket = size / xbar[j] - size / xbar_theta[j]
    bracket -= (kappa if same else Decimal(1)) * logs
    if not same:
        bracket -= size * alpha / rest * (xbar_theta[j] / xbar_theta[x0]).ln()
    bracket -= ((size - 1) * kappa if same else -1 / kappa) * kappa.ln()
    return -alpha_prime / (size * alpha) * bracket


def _kl_rate(
    x_theta: list[Decimal],
    x0: int,
    j: int,
    alpha: Decimal,
    rest: Decimal,
    alpha_prime: Decimal,
    h: Decimal,
) -> Decimal:
    """``KL(q(z_s | z_t, x) || p_theta(z_s | z_t)) / h`` with ``s = t - h``
    (UDLM eqs. 14, 15, 16), ``alpha_s = alpha_t - alpha' h``."""
    size = len(x_theta)
    alpha_s = alpha - alpha_prime * h
    rest_s = rest + alpha_prime * h
    one_hot = [Decimal(1) if v == x0 else Decimal(0) for v in range(size)]
    q = _udlm_eq15(one_hot, j, alpha_s, rest_s, alpha, rest)
    p = _udlm_eq15(x_theta, j, alpha_s, rest_s, alpha, rest)
    return sum(qk * (qk / pk).ln() for qk, pk in zip(q, p, strict=True)) / h


# --- budgets --------------------------------------------------------------------------


def _log_magnitude(log_probs: Tensor, *times: float) -> float:
    """``M``: the largest magnitude of a logarithm entering the computation
    (of the prediction, of the vocabulary size and of each positive time
    quantity; a zero one enters as an exact ``-inf`` that is never rounded)."""
    finite = log_probs[torch.isfinite(log_probs)]
    logs = [finite.abs().max().item(), math.log(log_probs.shape[-1])]
    logs += [abs(math.log(x)) for x in times if x > 0]
    return max(logs)


def _budget(log_probs: Tensor, *times: float, unit: float = U) -> float:
    """``2 (V + 8) u (1 + M)``, the bound of the module docstring."""
    size = log_probs.shape[-1]
    return 2 * (size + 8) * unit * (1 + _log_magnitude(log_probs, *times))


# --- p^B ------------------------------------------------------------------------------


@pytest.mark.parametrize("tiny", [False, True], ids=["plain", "tiny"])
def test_plug_in_log_probs_is_the_reweighted_prediction(tiny: bool) -> None:
    log_probs = _log_probs(0, len(TIMES), tiny)
    xt = _tokens(log_probs)
    alpha, rest = _times(TIMES)

    out = plug_in_log_probs(log_probs, xt, alpha, rest)

    assert out.dtype == F64 and out.shape == log_probs.shape
    with localcontext() as ctx:
        ctx.prec = PRECISION
        for b, (a, r) in enumerate(TIMES):
            tolerance = _budget(log_probs[b], a, r)
            for i in range(L):
                want = _ref_plug_in(_row(log_probs, b, i), int(xt[b, i]), _d(a), _d(r))
                for v in range(V):
                    got = float(out[b, i, v])
                    assert abs(got - float(want[v].ln())) <= tolerance, (b, i, v)


def test_plug_in_log_probs_at_alpha_zero_is_the_prediction() -> None:
    # q(x_t | v) = 1 / V for every v: the reweighting changes nothing.
    log_probs = _log_probs(1, 3, tiny=True)
    xt = _tokens(log_probs)
    zero, one = torch.zeros(3, dtype=F64), torch.ones(3, dtype=F64)

    out = plug_in_log_probs(log_probs, xt, zero, one)

    assert (out - log_probs).abs().max().item() <= _budget(log_probs, 0.0, 1.0)


def test_plug_in_log_probs_concentrates_on_the_current_token_as_alpha_nears_one() -> (
    None
):
    # With p(x_t) > 0 (here every entry is positive) the other tokens keep
    # sum_{v != x_t} p(v) (rest / V) / (p(x_t)(alpha + rest / V) + (1 -
    # p(x_t)) rest / V) <= rest / (V alpha p(x_t)); one minus a probability
    # near 1 is formed with an error of a few units of u.
    log_probs = _log_probs(2, 1, tiny=False)
    xt = _tokens(log_probs)
    a, r = TIMES[-1]
    alpha, rest = _times([(a, r)])

    out = plug_in_log_probs(log_probs, xt, alpha, rest).exp()

    on_xt = out.gather(-1, xt[..., None]).squeeze(-1)
    p_xt = log_probs.exp().gather(-1, xt[..., None]).squeeze(-1)
    assert bool((1 - on_xt <= r / (V * a * p_xt) + 2 * (V + 8) * U).all())


# --- the reverse step -----------------------------------------------------------------

# (alpha_s, 1 - alpha_s, alpha_t, 1 - alpha_t), s < t, dyadic as TIMES:
# including s = 0 (alpha_s = 1), t = 1 with eps = 0 (alpha_t = 0) and both
# times near 0 or near 1.
STEPS = [
    (0.5, 0.5, 0.0, 1.0),
    (2.0**-10 + 2.0**-20, 1.0 - 2.0**-10 - 2.0**-20, 2.0**-10, 1.0 - 2.0**-10),
    (0.75, 0.25, 0.25, 0.75),
    (1.0 - 2.0**-40, 2.0**-40, 1.0 - 2.0**-39, 2.0**-39),
    (1.0, 0.0, 0.625, 0.375),
]


@pytest.mark.parametrize("tiny", [False, True], ids=["plain", "tiny"])
def test_the_posterior_mixture_of_the_plug_in_prediction_is_udlm_eq_15(
    tiny: bool,
) -> None:
    log_probs = _log_probs(3, len(STEPS), tiny)
    xt = _tokens(log_probs)
    alpha_s, rest_s, alpha_t, rest_t = (
        torch.tensor([step[k] for step in STEPS], dtype=F64) for k in range(4)
    )
    log_pi = torch.full((V,), -math.log(V), dtype=F64)

    plug_in = plug_in_log_probs(log_probs, xt, alpha_t, rest_t)
    out = reverse_log_probs(
        plug_in, xt, alpha_s, rest_s, alpha_t, rest_t, rest_t - rest_s, log_pi
    )

    with localcontext() as ctx:
        ctx.prec = PRECISION
        for b, (a_s, r_s, a_t, r_t) in enumerate(STEPS):
            # The error of p^B, then that of the mixture of it, a convex
            # combination whose logarithm moves by at most the input's error.
            tolerance = _budget(log_probs[b], a_t, r_t) + _budget(
                plug_in[b].detach(), a_s, r_s, a_t, r_t, r_t - r_s
            )
            for i in range(L):
                want = _udlm_eq15(
                    _row(log_probs, b, i),
                    int(xt[b, i]),
                    _d(a_s),
                    _d(r_s),
                    _d(a_t),
                    _d(r_t),
                )
                for k in range(V):
                    got = float(out[b, i, k])
                    assert abs(got - float(want[k].ln())) <= tolerance, (b, i, k)


def test_the_posterior_mixture_of_the_raw_prediction_is_not_udlm_eq_15() -> None:
    # The negative control: without the reweighting the two steps differ.
    log_probs = _log_probs(4, 1, tiny=False)
    xt = _tokens(log_probs)
    alpha_s, rest_s, alpha_t, rest_t = (torch.tensor([x], dtype=F64) for x in STEPS[2])
    log_pi = torch.full((V,), -math.log(V), dtype=F64)

    raw = reverse_log_probs(
        log_probs, xt, alpha_s, rest_s, alpha_t, rest_t, rest_t - rest_s, log_pi
    )
    plug_in = reverse_log_probs(
        plug_in_log_probs(log_probs, xt, alpha_t, rest_t),
        xt,
        alpha_s,
        rest_s,
        alpha_t,
        rest_t,
        rest_t - rest_s,
        log_pi,
    )

    assert (raw.exp() - plug_in.exp()).abs().max().item() > 1e-2


# --- the score ------------------------------------------------------------------------


@pytest.mark.parametrize("tiny", [False, True], ids=["plain", "tiny"])
def test_plug_in_log_score_is_the_ratio_of_xbar_theta(tiny: bool) -> None:
    log_probs = _log_probs(5, len(TIMES), tiny)
    xt = _tokens(log_probs)
    alpha, rest = _times(TIMES)

    out = plug_in_log_score(log_probs, xt, alpha, rest)

    assert out.dtype == F64 and out.shape == log_probs.shape
    with localcontext() as ctx:
        ctx.prec = PRECISION
        for b, (a, r) in enumerate(TIMES):
            tolerance = _budget(log_probs[b], a, r)
            for i in range(L):
                j = int(xt[b, i])
                xbar = _xbar(_row(log_probs, b, i), _d(a), _d(r))
                for y in range(V):
                    want = (xbar[y] / xbar[j]).ln()
                    assert abs(float(out[b, i, y]) - float(want)) <= tolerance, (
                        b,
                        i,
                        y,
                    )
                assert float(out[b, i, j]) == 0.0


def test_plug_in_log_score_is_the_score_derived_from_the_plug_in_prediction() -> None:
    # The score derived from p^B by the identity (S) of the note, 6.4.
    log_probs = _log_probs(6, len(TIMES) - 1, tiny=True)
    xt = _tokens(log_probs)
    alpha, rest = _times(TIMES[1:])
    log_pi = torch.full((V,), -math.log(V), dtype=F64)

    derived = log_score_from_x0(
        plug_in_log_probs(log_probs, xt, alpha, rest), xt, alpha, rest, log_pi
    )
    direct = plug_in_log_score(log_probs, xt, alpha, rest)

    for b, (a, r) in enumerate(TIMES[1:]):
        assert (derived[b] - direct[b]).abs().max().item() <= 3 * _budget(
            log_probs[b], a, r
        )


# --- the continuous-time bound --------------------------------------------------------

# Times of the bound: alpha in (0, 1), including both ends of the support of
# the log-linear schedule with eps = 1e-3 and points near alpha = 1.
BOUND_TIMES = [
    (2.0**-10, 1.0 - 2.0**-10),
    (0.25, 0.75),
    (0.75, 0.25),
    (1.0 - 2.0**-20, 2.0**-20),
]
ALPHA_PRIME = -(1.0 - 2.0**-10)


def _bound_inputs(
    seed: int, tiny: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    log_probs = _log_probs(seed, len(BOUND_TIMES), tiny)
    xt = _tokens(log_probs)
    x0 = _x0(seed, xt)
    alpha, rest = _times(BOUND_TIMES)
    return log_probs, xt, x0, alpha, rest


def _eq18_rows(log_probs: Tensor, xt: Tensor, x0: Tensor) -> list[Decimal]:
    rows: list[Decimal] = []
    for b, (a, r) in enumerate(BOUND_TIMES):
        total = Decimal(0)
        for i in range(L):
            total += _udlm_eq18(
                _row(log_probs, b, i),
                int(x0[b, i]),
                int(xt[b, i]),
                _d(a),
                _d(r),
                _d(ALPHA_PRIME),
            )
        rows.append(total)
    return rows


def _entropy_budget(
    log_probs: Tensor, xt: Tensor, x0: Tensor, b: int, score_error: float
) -> float:
    """``2 (V L + 8) u E + score_error sum |s - r|`` for row ``b``, with the
    weight ``sigma pi_{x_t} = -alpha' / (V alpha)`` of the note, 6.3."""
    a, r = BOUND_TIMES[b]
    weight = -ALPHA_PRIME / (V * a)
    magnitude = Decimal(0)
    slope = Decimal(0)
    for i in range(L):
        j, v = int(xt[b, i]), int(x0[b, i])
        xbar = _xbar(_row(log_probs, b, i), _d(a), _d(r))
        clean = [_marginal(_d(a), _d(r), V, k, v) for k in range(V)]
        for y in range(V):
            if y == j:
                continue
            s = xbar[y] / xbar[j]
            ratio = clean[y] / clean[j]
            magnitude += s + ratio * (1 + abs(s.ln()) + abs(ratio.ln()))
            slope += abs(s - ratio)
    return weight * (
        2 * (V * L + 8) * U * float(magnitude) + score_error * float(slope)
    )


@pytest.mark.parametrize("tiny", [False, True], ids=["plain", "tiny"])
def test_udlm_eq_18_is_the_score_entropy_of_the_plug_in_score(tiny: bool) -> None:
    log_probs, xt, x0, alpha, rest = _bound_inputs(7, tiny)
    log_pi = torch.full((V,), -math.log(V), dtype=F64)
    alpha_prime = torch.full_like(alpha, ALPHA_PRIME)

    from_score = score_entropy_from_log_score(
        plug_in_log_score(log_probs, xt, alpha, rest),
        x0,
        xt,
        alpha,
        rest,
        alpha_prime,
        log_pi,
    )
    from_probs = score_entropy(
        plug_in_log_probs(log_probs, xt, alpha, rest),
        x0,
        xt,
        alpha,
        rest,
        alpha_prime,
        log_pi,
    )

    with localcontext() as ctx:
        ctx.prec = PRECISION
        want = _eq18_rows(log_probs, xt, x0)
        for b, (a, r) in enumerate(BOUND_TIMES):
            score_error = _budget(log_probs[b], a, r)
            tolerance = _entropy_budget(log_probs, xt, x0, b, score_error)
            assert abs(float(from_score[b]) - float(want[b])) <= tolerance, b
            # score_entropy derives the score again from p^B (the error of
            # p^B, then that of the derivation).
            assert abs(float(from_probs[b]) - float(want[b])) <= 3 * tolerance, b


def test_the_score_entropy_of_the_raw_prediction_is_not_udlm_eq_18() -> None:
    # The negative control: the score derived from x_theta itself (what a
    # model whose log_probs is x_theta gets) gives another value.
    log_probs, xt, x0, alpha, rest = _bound_inputs(8, tiny=False)
    log_pi = torch.full((V,), -math.log(V), dtype=F64)

    raw = score_entropy(
        log_probs, x0, xt, alpha, rest, torch.full_like(alpha, ALPHA_PRIME), log_pi
    )

    with localcontext() as ctx:
        ctx.prec = PRECISION
        want = _eq18_rows(log_probs, xt, x0)
    gaps = [abs(float(raw[b]) / float(want[b]) - 1) for b in range(len(BOUND_TIMES))]
    assert max(gaps) > 1e-2


def test_udlm_eq_18_is_the_limit_of_the_discrete_time_kl() -> None:
    # T KL(q(z_s | z_t, x) || p_theta(z_s | z_t)) with s = t - 1/T tends to
    # the integrand of eq. 18 (UDLM eqs. 16 and 17). The remainder is O(h)
    # with a constant bounded for these inputs (xbar_theta >= 1 - alpha >=
    # 2^-20 and every probability at least of that order), so at
    # h = 1e-30 it is far below the tolerance 1e-15 of a quantity of order 1
    # to 1e6.
    log_probs, xt, x0, _, _ = _bound_inputs(9, tiny=False)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        h = Decimal("1e-30")
        for b, (a, r) in enumerate(BOUND_TIMES):
            for i in range(L):
                args = (_row(log_probs, b, i), int(x0[b, i]), int(xt[b, i]))
                limit = _kl_rate(*args, _d(a), _d(r), _d(ALPHA_PRIME), h)
                eq18 = _udlm_eq18(*args, _d(a), _d(r), _d(ALPHA_PRIME))
                assert limit >= 0
                assert abs(limit - eq18) <= Decimal("1e-15") * (1 + abs(eq18))


def test_duo_eq_17_as_printed_is_the_negative_of_udlm_eq_18() -> None:
    # Duo eq. 17 rewrites eq. 18 without materializing xbar; the identity
    # holds term by term, but the leading sign as printed in v3 is the
    # opposite of UDLM's, so the printed expression is the negative of the
    # non-negative integrand.
    log_probs, xt, x0, _, _ = _bound_inputs(10, tiny=True)
    with localcontext() as ctx:
        ctx.prec = PRECISION
        for b, (a, r) in enumerate(BOUND_TIMES):
            for i in range(L):
                args = (_row(log_probs, b, i), int(x0[b, i]), int(xt[b, i]))
                times = (_d(a), _d(r), _d(ALPHA_PRIME))
                printed = _duo_eq17_printed(*args, *times)
                eq18 = _udlm_eq18(*args, *times)
                assert abs(printed + eq18) <= Decimal("1e-50") * (1 + abs(eq18))


# --- the plug-in prediction is exact at the optimum (enumeration) ---------------------


def test_the_plug_in_step_with_the_leave_one_out_posterior_is_exact() -> None:
    # Two positions, three tokens, correlated data. UDLM's x_theta at the
    # optimum of eq. 18 is q(x_0^i | x_t^{-i}) (the posterior given the other
    # positions); its p^B is the posterior given every position, and the
    # plug-in step from it is the exact one-step marginal of the reverse
    # process (the note, 3.4).
    data = torch.tensor(
        [[0.30, 0.05, 0.02], [0.03, 0.25, 0.05], [0.04, 0.06, 0.20]], dtype=F64
    )
    data = data / data.sum()
    size = 3
    for a_s, a_t in [(0.7, 0.3), (0.4, 0.05), (0.95, 0.8)]:
        q_t = a_t * torch.eye(size, dtype=F64) + (1 - a_t) / size  # [v, j]
        q_s = a_s * torch.eye(size, dtype=F64) + (1 - a_s) / size
        a_ts = a_t / a_s
        q_ts = a_ts * torch.eye(size, dtype=F64) + (1 - a_ts) / size  # [k, j]
        for z0 in range(size):
            for z1 in range(size):
                zt = (z0, z1)
                for pos in range(2):
                    other = 1 - pos
                    joint = data if pos == 0 else data.T  # [x0^pos, x0^other]
                    leave_one_out = joint @ q_t[:, zt[other]]
                    leave_one_out = leave_one_out / leave_one_out.sum()
                    posterior = leave_one_out * q_t[:, zt[pos]]
                    posterior = posterior / posterior.sum()
                    # q(x_s = k | z_t) from the joint of x_0, x_s^pos and z_t:
                    # q(z^other | x0^other) q(x_s = k | x0^pos) q(z^pos | x_s).
                    exact = (leave_one_out[:, None] * q_s).sum(0) * q_ts[:, zt[pos]]
                    exact = exact / exact.sum()

                    xt = torch.tensor([[zt[pos]]])
                    plug_in = plug_in_log_probs(
                        leave_one_out.log()[None, None],
                        xt,
                        torch.tensor([a_t], dtype=F64),
                        torch.tensor([1 - a_t], dtype=F64),
                    )
                    step = reverse_log_probs(
                        plug_in,
                        xt,
                        torch.tensor([a_s], dtype=F64),
                        torch.tensor([1 - a_s], dtype=F64),
                        torch.tensor([a_t], dtype=F64),
                        torch.tensor([1 - a_t], dtype=F64),
                        torch.tensor([a_s - a_t], dtype=F64),
                        torch.full((size,), -math.log(size), dtype=F64),
                    )
                    tolerance = _budget(leave_one_out.log()[None], a_s, a_t, 1 - a_t)
                    assert (plug_in[0, 0].exp() - posterior).abs().max() <= tolerance
                    assert (step[0, 0].exp() - exact).abs().max() <= tolerance


# --- ignored positions, gradients and checks ------------------------------------------


def test_ignored_positions_get_the_point_mass_on_x_t() -> None:
    log_probs = _log_probs(11, 2, tiny=False)
    xt = _tokens(log_probs)
    mask = torch.ones(2, L, dtype=torch.bool)
    mask[0, 1] = mask[1, 3] = False
    alpha, rest = _times(TIMES[2:4])

    for function in (plug_in_log_probs, plug_in_log_score):
        out = function(log_probs, xt, alpha, rest, attention_mask=mask)
        for b, i in [(0, 1), (1, 3)]:
            want = torch.full((V,), -torch.inf, dtype=F64)
            want[xt[b, i]] = 0.0
            assert torch.equal(out[b, i], want), function.__name__
        unmasked = function(log_probs, xt, alpha, rest)
        assert torch.equal(out[mask], unmasked[mask]), function.__name__


@pytest.mark.parametrize("function", [plug_in_log_probs, plug_in_log_score])
def test_gradients_are_finite_at_the_edges(function) -> None:
    log_probs = _log_probs(12, len(TIMES), tiny=True).requires_grad_()
    xt = _tokens(log_probs.detach())
    alpha, rest = _times(TIMES)

    out = function(log_probs, xt, alpha, rest)
    out.masked_fill(torch.isinf(out), 0.0).sum().backward()

    assert log_probs.grad is not None
    assert bool(torch.isfinite(log_probs.grad).all())


@pytest.mark.parametrize("function", [plug_in_log_probs, plug_in_log_score])
def test_float32_is_computed_in_float32(function) -> None:
    log_probs = _log_probs(13, 2, tiny=False)
    xt = _tokens(log_probs)
    alpha, rest = _times(TIMES[2:4])

    single = function(log_probs.float(), xt, alpha.float(), rest.float())
    double = function(log_probs, xt, alpha, rest)

    assert single.dtype == torch.float32
    finite = torch.isfinite(double)
    error = (single.double() - double)[finite].abs().max().item()
    # The float32 inputs are the float64 ones rounded once (2^-24 relative),
    # then the computation rounds in float32.
    assert error <= 2 * _budget(log_probs, 0.25, 0.75, unit=2.0**-24)


@pytest.mark.parametrize("function", [plug_in_log_probs, plug_in_log_score])
@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ("rest_zero", ValueError, "one_minus_alpha must be positive"),
        ("alpha_above_one", ValueError, "alpha must be finite and in"),
        ("unnormalized", ValueError, "must be normalized"),
        ("xt_outside", ValueError, "xt must be in"),
        ("int_prediction", ValueError, "float32 or torch.float64"),
        ("per_position_time", ValueError, "must be"),
        ("python_number", TypeError, "alpha must be a tensor"),
    ],
)
def test_inputs_outside_the_contract_are_refused(
    function, change: str, error: type[Exception], match: str
) -> None:
    log_probs = _log_probs(14, 2, tiny=False)
    xt = _tokens(log_probs)
    alpha, rest = _times(TIMES[2:4])
    args: list = [log_probs, xt, alpha, rest]
    if change == "rest_zero":
        args[3] = torch.tensor([0.7, 0.0], dtype=F64)
    elif change == "alpha_above_one":
        args[2] = torch.tensor([0.3, 1.5], dtype=F64)
    elif change == "unnormalized":
        args[0] = log_probs + 0.1
    elif change == "xt_outside":
        args[1] = xt.clone().index_fill_(1, torch.tensor([0]), V)
    elif change == "int_prediction":
        args[0] = log_probs.long()
    elif change == "per_position_time":
        args[2] = torch.full((2, L), 0.3, dtype=F64)
    elif change == "python_number":
        args[2] = 0.3

    with pytest.raises(error, match=match):
        function(*args)


def test_a_prediction_without_mass_on_the_current_token_is_left_unchanged() -> None:
    # With p(x_t) = 0 the reweighting is the same, (1 - alpha) / V, on every
    # token that has mass, so p^B = p for every alpha < 1: nothing
    # concentrates on x_t, however close alpha is to 1.
    log_probs = torch.tensor([[[-torch.inf, 0.0]]], dtype=F64)
    xt = torch.tensor([[0]])
    for a, r in [(0.0, 1.0), (0.5, 0.5), (1.0 - 2.0**-40, 2.0**-40)]:
        alpha, rest = _times([(a, r)])

        out = plug_in_log_probs(log_probs, xt, alpha, rest)

        assert torch.equal(out, log_probs), a


# --- schedule values below the range of the prediction's dtype ------------------------

# Positive values of 1 - alpha that float32 cannot hold as normal numbers: one
# subnormal, one that rounds to zero.
SMALL_RESTS = [1e-40, 1e-50]


def _float32_reference(
    p: list[Decimal], j: int, rest: Decimal
) -> tuple[list[Decimal], list[Decimal]]:
    """``log p^B`` and the plug-in log-score at ``alpha = 1``, ``1 - alpha =
    rest`` (the function takes both as given), at 60 digits."""
    plug_in = _ref_plug_in(p, j, Decimal(1), rest)
    xbar = _xbar(p, Decimal(1), rest)
    log_plug_in = [w.ln() if w > 0 else Decimal("-Infinity") for w in plug_in]
    return log_plug_in, [(xbar[y] / xbar[j]).ln() for y in range(len(p))]


@pytest.mark.parametrize("rest", SMALL_RESTS)
@pytest.mark.parametrize(
    "probs", [(0.0, 1.0), (0.3, 0.7)], ids=["zero_at_xt", "positive"]
)
def test_float64_schedule_values_below_float32_are_not_flushed_to_zero(
    rest: float, probs: tuple[float, float]
) -> None:
    # The logarithm of a schedule value is taken before it is converted to
    # the prediction's dtype: log(1e-50) is representable in float32, 1e-50
    # is not.
    log_probs = torch.tensor([[list(probs)]], dtype=F64).log().float()
    xt = torch.tensor([[0]])
    alpha = torch.tensor([1.0], dtype=F64)
    one_minus_alpha = torch.tensor([rest], dtype=F64)

    plug_in = plug_in_log_probs(log_probs, xt, alpha, one_minus_alpha)
    score = plug_in_log_score(log_probs, xt, alpha, one_minus_alpha)

    assert plug_in.dtype == score.dtype == torch.float32
    with localcontext() as ctx:
        ctx.prec = PRECISION
        p = [Decimal(x) for x in probs]
        want_plug_in, want_score = _float32_reference(p, 0, _d(rest))
    # The prediction is float32 (its rounding included), the logarithms of
    # the schedule enter with magnitude |log rest|.
    tolerance = _budget(log_probs.double(), rest, unit=2.0**-24)
    for v in range(2):
        if want_plug_in[v].is_infinite():
            assert plug_in[0, 0, v].item() == -math.inf, v
        else:
            assert abs(plug_in[0, 0, v].item() - float(want_plug_in[v])) <= tolerance
        assert math.isfinite(score[0, 0, v].item()), v
        assert abs(score[0, 0, v].item() - float(want_score[v])) <= tolerance, v


def test_float32_schedule_values_with_a_float64_prediction() -> None:
    # The other direction: the logarithm is taken in float64 of the float32
    # value (exactly representable there), so only the input's own rounding
    # remains.
    log_probs = _log_probs(15, 2, tiny=False)
    xt = _tokens(log_probs)
    alpha = torch.tensor([0.25, 2.0**-100], dtype=torch.float32)
    one_minus_alpha = torch.tensor([0.75, 1.0 - 2.0**-100], dtype=torch.float32)

    out = plug_in_log_probs(log_probs, xt, alpha, one_minus_alpha)
    want = plug_in_log_probs(log_probs, xt, alpha.double(), one_minus_alpha.double())

    assert out.dtype == F64
    assert torch.equal(out, want)


# --- ignored positions with invalid predictions --------------------------------------


@pytest.mark.parametrize("function", [plug_in_log_probs, plug_in_log_score])
def test_ignored_positions_with_invalid_predictions_do_not_reach_the_gradient(
    function,
) -> None:
    # A row of all -inf and a row of NaN at ignored positions, next to valid
    # ones: the values at valid positions are those of the valid rows alone,
    # and the gradient is finite everywhere and zero at the ignored rows.
    log_probs = _log_probs(16, 2, tiny=False)
    xt = _tokens(log_probs)
    alpha, rest = _times(TIMES[2:4])
    mask = torch.ones(2, L, dtype=torch.bool)
    mask[0, 1] = mask[1, 2] = False
    corrupted = log_probs.clone()
    corrupted[0, 1] = -torch.inf
    corrupted[1, 2] = torch.nan
    corrupted.requires_grad_()

    out = function(corrupted, xt, alpha, rest, attention_mask=mask)
    out.masked_fill(torch.isinf(out), 0.0).sum().backward()

    clean = function(log_probs, xt, alpha, rest, attention_mask=mask)
    assert torch.equal(out.detach(), clean)
    assert corrupted.grad is not None
    assert bool(torch.isfinite(corrupted.grad).all())
    assert bool((corrupted.grad[0, 1] == 0).all())
    assert bool((corrupted.grad[1, 2] == 0).all())
