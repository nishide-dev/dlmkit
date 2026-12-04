"""Tests for the score entropy of the discrete family.

``log_score_from_x0`` is the score (S) derived from the prediction
(``docs/discrete-diffusion.md``, 6.4) and ``score_entropy`` the per-sequence
sum of the diffusion-weighted denoising score entropy ``l_SE`` (6.2, 6.3),
with the simplified form of 6.5 under absorbing diffusion.

The oracles are independent of the module's functions:

- the score is compared with the ratio ``p_t(y) / p_t(x)`` of a small data
  distribution, enumerated, at the pairs that the support condition of 6.4
  allows;
- the score entropy is compared with its definition evaluated literally with
  Python's ``decimal`` at 60 digits (the reference below), whose rounding is
  negligible here; it renormalizes the prediction in decimal, so it is the
  score entropy of an exactly normalized distribution, which is what the
  function computes (the note, 8);
- under absorbing diffusion it is also compared with MDLM's
  ``mdlm_weight * masked_nll`` (the note, 6.5 and 8).

Tolerances. Float64 against MDLM: ``atol = rtol = 1e-12``, the choice of the
note, 8, based on observed errors, not a derived bound. Every other comparison
uses an error budget: ``k (V + L) u E`` with ``u`` the unit roundoff of the
dtype and ``E`` a magnitude of the terms the computation rounds (below, per
process). ``V + L`` counts the terms of the sums over states and positions,
and ``k = K_ERROR = 2`` was measured: the largest error observed over these
inputs and four more seeds, divided by ``(V + L) u E``, was 0.16 (uniform,
float64), 0.16 (uniform, float32), 0.13 (absorbing, float64) and 0.15
(absorbing, float32), on the CPU with torch 2.15. It is a choice from
observations, not a proven bound. The negative controls fail the same
comparison at the same tolerance, among them the literal formula evaluated
naively in float64, which loses the bracket ``O(alpha^2)`` to cancellation
near ``alpha_t = 0`` (the note, 8).
"""

import itertools
import math
from decimal import Decimal, localcontext

import pytest
import torch
from torch import Tensor

from dlmkit.functional.interpolating import log_score_from_x0, score_entropy
from dlmkit.functional.masked import masked_nll, mdlm_weight, subs_log_probs
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

F64 = torch.float64
F32 = torch.float32
VOCAB_SIZE = 5
MASK_ID = VOCAB_SIZE - 1
LENGTH = 6
UNIT = {F64: 2.0**-53, F32: 2.0**-24}
K_ERROR = 2
PRECISION = 60


def _absorbing(dtype: torch.dtype = F64) -> Tensor:
    log_pi = torch.full((VOCAB_SIZE,), -torch.inf, dtype=dtype)
    log_pi[MASK_ID] = 0.0
    return log_pi


def _uniform(dtype: torch.dtype = F64) -> Tensor:
    return torch.full((VOCAB_SIZE,), -math.log(VOCAB_SIZE), dtype=dtype)


PRIORS = {"absorbing": _absorbing, "uniform": _uniform}

# Times over the support of UniformTimeSampler, [1e-3, 1], with both ends.
TIMES = [1e-3, 1.001e-3, 0.01, 0.3, 0.5, 0.9, 1 - 1e-6, 1.0]


def _times(
    schedule: LogLinearInterpolatingSchedule, t: list[float], dtype: torch.dtype = F64
) -> tuple[Tensor, Tensor, Tensor]:
    """``alpha``, ``1 - alpha`` and ``alpha'`` from float64 times, as the
    components form them."""
    t64 = torch.tensor(t, dtype=F64)
    return (
        schedule.alpha(t64).to(dtype),
        schedule.one_minus_alpha(t64).to(dtype),
        schedule.alpha_prime(t64).to(dtype),
    )


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _pairs(
    prior: str, schedule: LogLinearInterpolatingSchedule, t: list[float], seed: int
) -> tuple[Tensor, Tensor]:
    """``x0`` from the data tokens, and ``x_t`` drawn from (M) at each ``t``."""
    batch = len(t)
    x0 = torch.randint(0, MASK_ID, (batch, LENGTH), generator=_generator(seed))
    alpha = schedule.alpha(torch.tensor(t, dtype=F64))[:, None]
    keep = torch.rand(batch, LENGTH, generator=_generator(seed + 1), dtype=F64) < alpha
    if prior == "absorbing":
        noise = torch.full_like(x0, MASK_ID)
    else:
        noise = torch.randint(0, VOCAB_SIZE, x0.shape, generator=_generator(seed + 2))
    return x0, torch.where(keep, x0, noise)


def _prediction(
    prior: str, xt: Tensor, seed: int = 3, dtype: torch.dtype = F64, scale: float = 2.0
) -> Tensor:
    """A prediction that obeys the support rules, normalized in ``dtype``."""
    logits = scale * torch.randn(
        *xt.shape, VOCAB_SIZE, generator=_generator(seed), dtype=F64
    )
    if prior == "absorbing":
        log_probs = subs_log_probs(logits, xt, MASK_ID).to(F64)
    else:
        log_probs = logits.log_softmax(-1)
    log_probs = log_probs.to(dtype)
    return log_probs - log_probs.logsumexp(-1, keepdim=True)


# --- The reference: the definition, in decimal ----------------------------------------


def _dec(value: float) -> Decimal:
    return Decimal(value)


def _reference_position(
    p: list[Decimal],
    x0: int,
    xt: int,
    alpha: Decimal,
    one_minus_alpha: Decimal,
    alpha_prime: Decimal,
    pi: list[Decimal],
    variant: str = "exact",
) -> tuple[Decimal, Decimal]:
    """``l_SE`` at one position, and the error budget ``E`` of the function there.

    The definition of the note, 6.3 and 6.4: ``sigma pi_{x_t} sum_{y != x_t}
    [s_y - r_y log s_y + K(r_y)]`` with ``sigma = -alpha' / alpha``, ``r_y =
    q(y | x_0) / q(x_t | x_0)`` and ``s_y = sum_v p(v) q(y | v) / q(x_t | v)``
    over the ``v`` with ``q(x_t | v) > 0``. At ``alpha = 0`` the limit of the
    note, 8: the weight ``-alpha' / (1 - alpha)`` times ``-log p(x_0)``
    (absorbing), 0 (uniform).

    ``variant`` gives the negative controls: ``"rate"`` drops ``pi_{x_t}``
    from the weight, ``"backward"`` uses the rate from ``x_t`` to ``y``
    instead of from ``y`` to ``x_t``, ``"inverted"`` inverts the ratio ``r``,
    ``"no_k"`` drops ``K(r)``, ``"sign"`` adds ``r log s`` instead of
    subtracting it.
    """
    size = len(pi)

    def q(y: int, v: int) -> Decimal:  # (M)
        return alpha * (y == v) + one_minus_alpha * pi[y]

    absorbing = pi.count(Decimal(0)) == size - 1
    rate_into = pi[xt]
    if variant == "rate":
        rate_into = Decimal(1)
    if rate_into == 0 and variant != "backward":
        return Decimal(0), Decimal(0)
    weight = -alpha_prime / one_minus_alpha
    if alpha == 0:
        if absorbing and variant != "backward":
            nll = -p[x0].ln() if p[x0] > 0 else Decimal("Infinity")
            return weight * nll, weight * (abs(nll) + 1)
        return Decimal(0), Decimal(0)
    sigma = -alpha_prime / alpha
    compatible = [v for v in range(size) if q(xt, v) > 0]
    total = budget = Decimal(0)
    for y in range(size):
        if y == xt:
            continue
        rate = sigma * (pi[y] if variant == "backward" else rate_into)
        if rate == 0:
            continue
        s = sum((p[v] * q(y, v) / q(xt, v) for v in compatible), Decimal(0))
        if variant == "inverted":
            r = q(xt, x0) / q(y, x0) if q(y, x0) > 0 else Decimal(0)
        else:
            r = q(y, x0) / q(xt, x0)
        if r > 0 and s == 0:
            return Decimal("Infinity"), Decimal(0)
        log_s = s.ln() if s > 0 else Decimal(0)
        k = r * r.ln() - r if r > 0 else Decimal(0)
        if variant == "no_k":
            k = Decimal(0)
        sign = 1 if variant == "sign" else -1
        total += rate * (s + sign * r * log_s + k)
        # E: the size of the terms the function rounds. Absorbing: w (|log
        # p(x_0)| + 1) at a masked position (the note, 8). Uniform: r_y
        # (phi(u_y) + |1 - 1 / u_y| M_y) with u = s / r: the value, and the
        # error of u - 1 times the slope of phi, where M_y is the size of the
        # terms u - 1 is formed from: |u - 1| itself where they have one sign
        # (x_t = x_0, or y = x_0), else A p_y + c p(x_t), with A = V alpha /
        # (1 - alpha) and c = V alpha / (V alpha + 1 - alpha).
        if not absorbing and r > 0 and s > 0:
            u = s / r
            phi = u - 1 - u.ln()
            if x0 == xt or y == x0:
                size_of_delta = abs(u - 1)
            else:
                scale = Decimal(size) * alpha / one_minus_alpha
                c = Decimal(size) * alpha / (Decimal(size) * alpha + one_minus_alpha)
                size_of_delta = scale * p[y] + c * p[xt]
            budget += rate * r * (phi + abs(1 - 1 / u) * size_of_delta)
    if absorbing and p[x0] > 0:
        budget = weight * (abs(p[x0].ln()) + 1)
    return total, budget


def _reference(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    alpha_prime: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
    variant: str = "exact",
) -> tuple[Tensor, Tensor]:
    """Per-sequence reference values and error budgets, as float64.

    The bracket is ``O(alpha^2)`` while its terms are ``O(1)``, so the digits
    grow with ``-log10 alpha`` (and ``-log10 (1 - alpha)``, for the ratios)
    and with ``-log10`` of the smallest positive probability: ``PRECISION``
    plus twice each, per position.
    """
    values, budgets = [], []
    with localcontext() as context:
        context.prec = PRECISION
        pi = [
            _dec(math.exp(v)) if v > -math.inf else Decimal(0) for v in log_pi.tolist()
        ]
        if pi.count(Decimal(0)) == 0:
            pi = [Decimal(1) / len(pi)] * len(pi)
        for b in range(x0.shape[0]):
            ends = [v for v in (float(alpha[b]), float(one_minus_alpha[b])) if v > 0]
            smallest = min(ends, default=1.0)
            end_digits = 2 * math.ceil(-math.log10(smallest))
            value = budget = Decimal(0)
            for i in range(x0.shape[1]):
                if attention_mask is not None and not bool(attention_mask[b, i]):
                    continue
                # Small probabilities make the terms of u - 1 small too, and
                # the bracket is their square: twice their digits as well.
                finite = log_probs[b, i].double()
                finite = finite[torch.isfinite(finite)]
                low = max(0.0, -float(finite.min()) / math.log(10))
                context.prec = PRECISION + end_digits + 2 * math.ceil(low)
                raw = [
                    _dec(v).exp() if v > -math.inf else Decimal(0)
                    for v in log_probs[b, i].double().tolist()
                ]
                total = sum(raw, Decimal(0))
                p = [v / total for v in raw]
                term, size = _reference_position(
                    p,
                    int(x0[b, i]),
                    int(xt[b, i]),
                    _dec(float(alpha[b])),
                    _dec(float(one_minus_alpha[b])),
                    _dec(float(alpha_prime[b])),
                    pi,
                    variant,
                )
                value += term
                budget += size
            values.append(float(value))
            budgets.append(float(budget))
    return torch.tensor(values, dtype=F64), torch.tensor(budgets, dtype=F64)


def _tolerance(budget: Tensor, dtype: torch.dtype) -> Tensor:
    return K_ERROR * (VOCAB_SIZE + LENGTH) * UNIT[dtype] * budget


def _within(value: Tensor, expected: Tensor, tolerance: Tensor) -> bool:
    return bool(((value.double() - expected).abs() <= tolerance).all())


# --- score_entropy against its definition ---------------------------------------------


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("eps", [0.0, 1e-3])
@pytest.mark.parametrize("dtype", [F64, F32])
def test_score_entropy_matches_the_definition(
    prior: str, eps: float, dtype: torch.dtype
) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    x0, xt = _pairs(prior, schedule, TIMES, seed=1)
    log_probs = _prediction(prior, xt, seed=2, dtype=dtype)
    times = _times(schedule, TIMES, dtype)
    log_pi = PRIORS[prior](dtype)

    value = score_entropy(log_probs, x0, xt, *times, log_pi)

    # From the same inputs (in float32, their float32 values).
    expected, budget = _reference(log_probs, x0, xt, *times, log_pi)
    assert value.dtype == dtype
    assert bool(torch.isfinite(value).all())
    assert _within(value, expected, _tolerance(budget, dtype))


@pytest.mark.parametrize(
    ("prior", "variant"),
    [
        ("absorbing", "backward"),
        ("absorbing", "inverted"),
        ("absorbing", "no_k"),
        ("absorbing", "sign"),
        ("uniform", "rate"),
        ("uniform", "inverted"),
        ("uniform", "no_k"),
        ("uniform", "sign"),
    ],
)
def test_comparison_with_the_definition_detects_wrong_formulas(
    prior: str, variant: str
) -> None:
    # Negative controls: each wrong formula fails the comparison above, at
    # the same tolerance. ("backward" equals the right weight under uniform
    # diffusion, where pi is the same for every state; "rate" is the same as
    # the right one under absorbing diffusion at the masked positions.)
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    x0, xt = _pairs(prior, schedule, TIMES, seed=1)
    log_probs = _prediction(prior, xt, seed=2)
    times = _times(schedule, TIMES)
    log_pi = PRIORS[prior]()

    value = score_entropy(log_probs, x0, xt, *times, log_pi)

    _, budget = _reference(log_probs, x0, xt, *times, log_pi)
    wrong, _ = _reference(log_probs, x0, xt, *times, log_pi, variant=variant)
    assert not _within(value, wrong, _tolerance(budget, F64))


def _naive_uniform(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    alpha_prime: Tensor,
) -> Tensor:
    """The literal formula of the note, 6.3, term by term, under uniform ``pi``."""
    p = log_probs.exp()
    eye = torch.eye(VOCAB_SIZE, dtype=log_probs.dtype)
    q = alpha[:, None, None] * eye + one_minus_alpha[:, None, None] / VOCAB_SIZE
    index = xt[..., None].expand(-1, -1, VOCAB_SIZE)
    q_xt = q.transpose(1, 2).gather(1, index)  # q(x_t | v), [B, L, v]
    s = torch.einsum("blv,bvy->bly", p / q_xt, q)
    rows = q[torch.arange(len(x0))[:, None], x0]  # q(y | x_0)
    r = rows / rows.gather(-1, xt[..., None])
    terms = s - r * s.log() + r * r.log() - r
    off = xt[..., None] != torch.arange(VOCAB_SIZE)
    rate = -alpha_prime / alpha / VOCAB_SIZE
    return (rate[:, None] * torch.where(off, terms, 0.0).sum(-1)).sum(-1)


def test_comparison_with_the_definition_detects_a_naive_computation() -> None:
    # The right formula, but with the bracket formed from terms of size 1 that
    # cancel to O(alpha^2) near alpha_t = 0: the tolerance is fine enough to
    # see the lost precision. (The two ends are left out, where it divides 0
    # by 0 or matches within the budget.)
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = [0.5, 1 - 1e-6]
    x0, xt = _pairs("uniform", schedule, t, seed=1)
    log_probs = _prediction("uniform", xt, seed=2)
    times = _times(schedule, t)

    expected, budget = _reference(log_probs, x0, xt, *times, _uniform())

    tolerance = _tolerance(budget, F64)
    assert _within(
        score_entropy(log_probs, x0, xt, *times, _uniform()), expected, tolerance
    )
    naive = _naive_uniform(log_probs, x0, xt, *times)
    assert not _within(naive, expected, tolerance)


# --- Absorbing: the identity with MDLM's loss -----------------------------------------


def _mdlm(
    log_probs: Tensor, x0: Tensor, xt: Tensor, alpha: Tensor, alpha_prime: Tensor
) -> Tensor:
    return mdlm_weight(alpha, alpha_prime) * masked_nll(log_probs, x0, xt, MASK_ID)


def _close(value: Tensor, expected: Tensor, atol: float, rtol: float) -> bool:
    return bool(((value - expected).abs() <= atol + rtol * expected.abs()).all())


@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_absorbing_equals_mdlm_in_float64(eps: float) -> None:
    # The note, 6.5 and 8: the same t, the same x_t, the same prediction; the
    # pairs are drawn from (M), so q(x_t | x_0) > 0 (at t = 1 with eps = 0
    # every position is masked). The prediction is renormalized in float64.
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    t = TIMES * 8
    x0, xt = _pairs("absorbing", schedule, t, seed=4)
    log_probs = _prediction("absorbing", xt, seed=5)
    alpha, one_minus_alpha, alpha_prime = _times(schedule, t)

    value = score_entropy(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing()
    )

    expected = _mdlm(log_probs, x0, xt, alpha, alpha_prime)
    assert _close(value, expected, atol=1e-12, rtol=1e-12)
    if eps == 0:
        assert bool((xt[torch.tensor(t) == 1] == MASK_ID).all())


def test_absorbing_equals_mdlm_with_small_losses() -> None:
    # p(x_0) close to 1 and few masked positions: the absolute part matters.
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = [1e-3, 1e-3, 0.5, 1.0]
    x0 = torch.randint(0, MASK_ID, (4, LENGTH), generator=_generator(6))
    xt = x0.clone()
    xt[:, 0] = MASK_ID
    logits = torch.full((4, LENGTH, VOCAB_SIZE), -30.0, dtype=F64)
    logits.scatter_(-1, x0[..., None], 30.0)
    log_probs = subs_log_probs(logits, xt, MASK_ID).to(F64)
    log_probs = log_probs - log_probs.logsumexp(-1, keepdim=True)
    alpha, one_minus_alpha, alpha_prime = _times(schedule, t)

    value = score_entropy(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing()
    )

    expected = _mdlm(log_probs, x0, xt, alpha, alpha_prime)
    assert bool((expected < 1e-20).all())
    assert _close(value, expected, atol=1e-12, rtol=1e-12)


def _literal_absorbing(
    log_probs: Tensor, x0: Tensor, xt: Tensor, alpha: Tensor, alpha_prime: Tensor
) -> Tensor:
    """The literal form at masked positions: ``sigma a (sum_v p(v) - 1)`` included.

    The proof of the note, 6.5, before the second term is dropped:
    ``w (-log p(x_0)) + w (sum_v p(v) - 1)`` with ``w = sigma a``.
    """
    w = mdlm_weight(alpha, alpha_prime)[:, None]
    residual = log_probs.exp().sum(-1) - 1
    nll = -log_probs.gather(-1, x0[..., None])[..., 0]
    return torch.where(xt == MASK_ID, w * (nll + residual), 0.0).sum(-1)


def test_float64_comparison_with_mdlm_detects_the_literal_form() -> None:
    # Negative controls at atol = rtol = 1e-12: the literal form on SUBS's
    # float32 normalization (the note, 6.6: 5.6e-5), a weight a_t = alpha /
    # (1 - alpha) in place of sigma a_t, and the rate sigma alone.
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = TIMES * 8
    x0, xt = _pairs("absorbing", schedule, t, seed=4)
    logits = 2 * torch.randn(*xt.shape, VOCAB_SIZE, generator=_generator(5))
    log_probs32 = subs_log_probs(logits, xt, MASK_ID).double()
    alpha, one_minus_alpha, alpha_prime = _times(schedule, t)
    expected = _mdlm(log_probs32, x0, xt, alpha, alpha_prime)
    nll = masked_nll(log_probs32, x0, xt, MASK_ID)

    wrong = {
        "literal": _literal_absorbing(log_probs32, x0, xt, alpha, alpha_prime),
        "a_t": alpha / one_minus_alpha * nll,
        "sigma": -alpha_prime / alpha * nll,
    }
    for name, value in wrong.items():
        assert not _close(value, expected, atol=1e-12, rtol=1e-12), name
    # The function does not compute on this input: normalized in float32, it
    # fails the float64 check of normalization.
    with pytest.raises(ValueError, match="normalized"):
        score_entropy(
            log_probs32, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing()
        )


@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_absorbing_float32_matches_a_float64_reference(eps: float) -> None:
    # The note, 8, step 2: the float32 function against the float64 value of
    # MDLM's form from the same float32 inputs. The simplified form needs no
    # term for the normalization residual; the rounding budget is k (V + L)
    # u32 sum_masked w (|log p(x_0)| + 1).
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    t = TIMES * 8
    x0, xt = _pairs("absorbing", schedule, t, seed=7)
    logits = 2 * torch.randn(*xt.shape, VOCAB_SIZE, generator=_generator(8))
    log_probs = subs_log_probs(logits, xt, MASK_ID)  # float32, as SUBS returns
    alpha, one_minus_alpha, alpha_prime = _times(schedule, t, F32)

    value = score_entropy(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing(F32)
    )

    expected, budget = _absorbing_reference(
        log_probs, x0, xt, one_minus_alpha, alpha_prime
    )
    assert value.dtype == F32
    assert _within(value, expected, _tolerance(budget, F32))


def _absorbing_reference(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    one_minus_alpha: Tensor,
    alpha_prime: Tensor,
) -> tuple[Tensor, Tensor]:
    """MDLM's form in float64 from the given inputs, and its rounding budget."""
    weight = (-alpha_prime.double() / one_minus_alpha.double())[:, None]
    nll = -log_probs.double().gather(-1, x0[..., None])[..., 0]
    masked = xt == MASK_ID
    expected = torch.where(masked, weight * nll, 0.0).sum(-1)
    budget = torch.where(masked, weight * (nll.abs() + 1), 0.0).sum(-1)
    return expected, budget


def test_absorbing_float32_matches_a_float64_reference_with_small_losses() -> None:
    # The note, 8, step 3, in float32: one masked position per sequence with
    # p(x_0) close to 1, so the loss is small but not zero, at both ends of
    # [1e-3, 1] and inside; the same reference and budget as above.
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = [1e-3, 1e-3, 0.5, 1.0]
    x0 = torch.randint(0, MASK_ID, (4, LENGTH), generator=_generator(26))
    xt = x0.clone()
    xt[:, 0] = MASK_ID
    logits = torch.full((4, LENGTH, VOCAB_SIZE), -12.0)
    logits.scatter_(-1, x0[..., None], 0.0)
    log_probs = subs_log_probs(logits, xt, MASK_ID)  # float32
    alpha, one_minus_alpha, alpha_prime = _times(schedule, t, F32)

    value = score_entropy(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing(F32)
    )

    expected, budget = _absorbing_reference(
        log_probs, x0, xt, one_minus_alpha, alpha_prime
    )
    # -log p(x_0) is about 3 e^-12 = 1.8e-5 at the masked position.
    nll = -log_probs[:, 0].double().gather(-1, x0[:, :1])[:, 0]
    assert bool(((nll > 1e-5) & (nll < 1e-4)).all())
    assert bool(((expected > 0) & (expected < 0.1)).all())
    assert bool((value > 0).all())
    assert _within(value, expected, _tolerance(budget, F32))


# --- K: nonnegative, and zero at the true ratio --------------------------------------


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("dtype", [F64, F32])
def test_each_position_is_nonnegative(prior: str, dtype: torch.dtype) -> None:
    # One position per sequence: the value is that position's l_SE.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    t = TIMES * 16
    x0, xt = _pairs(prior, schedule, t, seed=9)
    log_probs = _prediction(prior, xt, seed=10, dtype=dtype, scale=4.0)
    times = _times(schedule, t, dtype)
    for i in range(LENGTH):
        value = score_entropy(
            log_probs[:, i : i + 1],
            x0[:, i : i + 1],
            xt[:, i : i + 1],
            *times,
            PRIORS[prior](dtype),
        )
        assert bool((value >= 0).all())


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_zero_when_the_score_is_the_true_ratio(prior: str, eps: float) -> None:
    # With x_0 given, the true ratio is r_y = q(y | x_0) / q(x_t | x_0), the
    # score (S) of the prediction that is the point mass on x_0.
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    x0, xt = _pairs(prior, schedule, TIMES, seed=11)
    log_probs = torch.full((*x0.shape, VOCAB_SIZE), -torch.inf, dtype=F64)
    log_probs.scatter_(-1, x0[..., None], 0.0)
    leaf = log_probs.requires_grad_()
    times = _times(schedule, TIMES)

    value = score_entropy(leaf, x0, xt, *times, PRIORS[prior]())
    value.sum().backward()

    assert torch.equal(value.detach(), torch.zeros_like(value))
    assert leaf.grad is not None
    if prior == "uniform":
        # A minimum: the gradient vanishes too (phi'(1) = 0).
        assert torch.equal(leaf.grad, torch.zeros_like(leaf.grad))
    else:
        # The simplified form w (-log p(x_0)) is minimal on the simplex, not
        # in log_probs: its gradient is -w on x_0 at the masked positions.
        assert bool((leaf.grad.sum(-1) <= 0).all())
    # The derived score is the true ratio there (off x_t).
    alpha, one_minus_alpha, _ = times
    log_score = log_score_from_x0(
        log_probs.detach(), xt, alpha, one_minus_alpha, PRIORS[prior]()
    )
    pi = PRIORS[prior]().exp()
    q = alpha[:, None, None] * (x0[..., None] == torch.arange(VOCAB_SIZE))
    q = q + one_minus_alpha[:, None, None] * pi  # q(y | x_0), [B, L, V]
    ratio = q / q.gather(-1, xt[..., None])
    used = (pi[xt] > 0)[..., None] & (xt[..., None] != torch.arange(VOCAB_SIZE))
    torch.testing.assert_close(
        log_score.exp()[used.expand_as(q)], ratio[used.expand_as(q)], rtol=1e-12, atol=0
    )


# --- The score against enumeration ---------------------------------------------------


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("alpha_t", [0.3, 0.9, 1e-3])
def test_score_is_the_ratio_of_the_noisy_distribution(
    prior: str, alpha_t: float
) -> None:
    # (S) with the exact posterior of x_0^i given x is p_t(y) / p_t(x), for y
    # differing from x at position i only, wherever the support condition of
    # the note, 6.4, holds: every pair under uniform diffusion, the masked
    # positions under absorbing diffusion.
    length, data = 3, MASK_ID if prior == "absorbing" else VOCAB_SIZE
    log_pi = PRIORS[prior]()
    pi = log_pi.exp()
    sequences = list(itertools.product(range(data), repeat=length))
    p0 = torch.rand(len(sequences), generator=_generator(12), dtype=F64)
    p0 = p0 / p0.sum()
    alpha = torch.tensor(alpha_t, dtype=F64)
    q = alpha * torch.eye(VOCAB_SIZE, dtype=F64) + (1 - alpha) * pi  # [v, y]
    states = list(itertools.product(range(VOCAB_SIZE), repeat=length))
    seq = torch.tensor(sequences)  # [S, L]
    state = torch.tensor(states)  # [X, L]
    # likelihood[x, s] = prod_i q(x^i | s^i)
    lik = q[seq[None, :, :], state[:, None, :]].prod(-1)
    joint = lik * p0  # [X, S]
    p_t = joint.sum(-1)
    keep = p_t > 0
    state, joint, p_t = state[keep], joint[keep], p_t[keep]
    # The exact posterior of x_0^i given x, per position.
    posterior = torch.zeros(len(state), length, VOCAB_SIZE, dtype=F64)
    for i in range(length):
        posterior[:, i].index_add_(1, seq[:, i], joint / p_t[:, None])
    log_probs = posterior.log()
    log_probs = log_probs - log_probs.logsumexp(-1, keepdim=True)
    batch = len(state)

    log_score = log_score_from_x0(
        log_probs,
        state,
        alpha.expand(batch),
        (1 - alpha).expand(batch),
        log_pi,
    )

    index = {tuple(s): k for k, s in enumerate(state.tolist())}
    checked = 0
    for k, x in enumerate(state.tolist()):
        for i in range(length):
            if pi[x[i]] == 0:
                # Unmasked under absorbing diffusion: the carry-over filler,
                # the point mass on x_t; no ratio is claimed.
                expected = torch.full((VOCAB_SIZE,), -torch.inf, dtype=F64)
                expected[x[i]] = 0
                assert torch.equal(log_score[k, i], expected)
                continue
            for y in range(VOCAB_SIZE):
                other = list(x)
                other[i] = y
                target = index.get(tuple(other))
                ratio = 0.0 if target is None else (p_t[target] / p_t[k]).item()
                got = log_score[k, i, y].exp().item()
                assert got == pytest.approx(ratio, rel=1e-12, abs=1e-300)
                checked += 1
    assert checked > 0


def test_score_carries_unmasked_positions_over_at_alpha_zero() -> None:
    # The predictive function does not reject an unmasked x_t at alpha_t = 0
    # (probability zero under the forward process); it returns the filler,
    # an extension this implementation chooses (the note, 3.6).
    xt = torch.tensor([[0, MASK_ID]])
    log_probs = _prediction("absorbing", xt)
    zero, one = torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64)

    log_score = log_score_from_x0(log_probs, xt, zero, one, _absorbing())

    filler = torch.full((VOCAB_SIZE,), -torch.inf, dtype=F64)
    filler[0] = 0
    assert torch.equal(log_score[0, 0], filler)
    # At the masked position: a_t = 0, so every s_v is 0, and s_m = 1.
    expected = torch.full((VOCAB_SIZE,), -torch.inf, dtype=F64)
    expected[MASK_ID] = 0
    torch.testing.assert_close(log_score[0, 1], expected, rtol=0, atol=1e-15)


def test_uniform_score_is_the_closed_form() -> None:
    # The note, 6.4: s_y = 1 + V a p(y) - V alpha / (V alpha + 1 - alpha) p(x_t).
    alpha = torch.tensor([0.9, 0.3, 1e-3, 0.0], dtype=F64)
    xt = torch.randint(0, VOCAB_SIZE, (4, LENGTH), generator=_generator(13))
    log_probs = _prediction("uniform", xt, seed=14)

    log_score = log_score_from_x0(log_probs, xt, alpha, 1 - alpha, _uniform())

    p = log_probs.exp()
    a = (alpha / (1 - alpha))[:, None, None]
    c = (VOCAB_SIZE * alpha / (VOCAB_SIZE * alpha + 1 - alpha))[:, None, None]
    closed = 1 + VOCAB_SIZE * a * p - c * p.gather(-1, xt[..., None])
    off = xt[..., None] != torch.arange(VOCAB_SIZE)
    torch.testing.assert_close(log_score.exp()[off], closed.expand_as(p)[off])
    # The diagonal is sum_v p(v), 1 within rounding.
    diagonal = log_score.gather(-1, xt[..., None])
    torch.testing.assert_close(diagonal, torch.zeros_like(diagonal), rtol=0, atol=1e-14)


def test_score_gradient_is_finite_with_zero_probabilities() -> None:
    xt = torch.tensor([[MASK_ID, 1, MASK_ID]])
    log_probs = _prediction("absorbing", xt)
    log_probs[0, 0, 2] = -torch.inf  # exactly zero
    log_probs = log_probs - log_probs.logsumexp(-1, keepdim=True)
    leaf = log_probs.clone().requires_grad_()
    alpha = torch.tensor([0.4], dtype=F64)

    log_score = log_score_from_x0(leaf, xt, alpha, 1 - alpha, _absorbing())
    finite = torch.isfinite(log_score)
    log_score[finite].sum().backward()

    assert log_score[0, 0, 2].item() == -math.inf
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())


def test_log_score_checks_its_arguments() -> None:
    xt = torch.tensor([[MASK_ID, 1]])
    log_probs = _prediction("absorbing", xt)
    alpha = torch.tensor([0.4], dtype=F64)
    log_pi = _absorbing()

    with pytest.raises(ValueError, match="one_minus_alpha must be positive"):
        log_score_from_x0(log_probs, xt, alpha + 0.6, alpha * 0, log_pi)
    on_mask = log_probs.clone()
    on_mask[0, 0] = torch.tensor([0.0, -1, -1, -1, -2], dtype=F64).log_softmax(-1)
    with pytest.raises(ValueError, match="mask token"):
        log_score_from_x0(on_mask, xt, alpha, 1 - alpha, log_pi)
    with pytest.raises(ValueError, match="normalized"):
        log_score_from_x0(log_probs - 0.1, xt, alpha, 1 - alpha, log_pi)
    with pytest.raises(ValueError, match="bfloat16"):
        log_score_from_x0(log_probs.bfloat16(), xt, alpha, 1 - alpha, log_pi)
    with pytest.raises(ValueError, match="log_pi"):
        log_score_from_x0(
            log_probs, xt, alpha, 1 - alpha, torch.zeros(VOCAB_SIZE, dtype=F64)
        )
    with pytest.raises(TypeError, match="xt"):
        log_score_from_x0(log_probs, xt.float(), alpha, 1 - alpha, log_pi)


# --- score_entropy: ends, zero rates, infinities, ignored positions ------------------


@pytest.mark.parametrize("prior", PRIORS)
def test_alpha_zero_is_the_limit(prior: str) -> None:
    # eps = 0 and t = 1: the weight of the simplified absorbing form is 1;
    # a uniform position contributes 0 (the note, 8). Approaching t = 1 the
    # values approach the limit.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    t = [1.0, 1 - 1e-6, 1 - 1e-9]
    x0, xt = _pairs(prior, schedule, [1.0] * 3, seed=15)
    log_probs = _prediction(prior, xt, seed=16)
    leaf = log_probs.clone().requires_grad_()

    value = score_entropy(leaf, x0, xt, *_times(schedule, t), PRIORS[prior]())
    value[0].backward()

    assert leaf.grad is not None
    if prior == "absorbing":
        assert bool((xt == MASK_ID).all())
        nll = -log_probs.gather(-1, x0[..., None])[..., 0].sum(-1)
        torch.testing.assert_close(value[0], nll[0], rtol=1e-15, atol=0)
        torch.testing.assert_close(value[1:], nll[1:], rtol=1e-5, atol=0)
        expected = torch.zeros_like(leaf.grad)
        expected[0].scatter_(-1, x0[0, :, None], -1.0)
        assert torch.equal(leaf.grad, expected)
    else:
        assert value[0].item() == 0.0
        assert torch.equal(leaf.grad, torch.zeros_like(leaf.grad))
        assert 0 < value[1].item() < 1e-4
        assert 0 < value[2].item() < value[1].item()


def _smallest(dtype: torch.dtype) -> float:
    """The smallest positive (subnormal) number of ``dtype``."""
    return torch.finfo(dtype).tiny * torch.finfo(dtype).eps


# Down from 1e-9 through the subnormal range to the smallest positive alpha.
TINY_ALPHAS = {
    F32: [1e-9, 1e-15, 1e-23, 1e-30, 1e-38, 1e-40, 1e-43, _smallest(F32)],
    F64: [1e-9, 1e-23, 1e-60, 1e-150, 1e-300, 1e-310, _smallest(F64)],
}


@pytest.mark.parametrize("dtype", [F64, F32])
def test_uniform_near_alpha_zero_stays_representable(dtype: torch.dtype) -> None:
    # Near alpha = 0 the rate sigma = -alpha' / alpha diverges and the
    # bracket vanishes like alpha^2; the value, of the order of alpha, must
    # stay non-zero and finite with a finite gradient, and match the
    # definition. Every row has the same pair and prediction.
    alphas = [*TINY_ALPHAS[dtype], 0.0]
    batch = len(alphas)
    x0 = torch.randint(0, VOCAB_SIZE, (1, LENGTH), generator=_generator(31))
    xt = torch.randint(0, VOCAB_SIZE, (1, LENGTH), generator=_generator(32))
    x0, xt = x0.expand(batch, -1), xt.expand(batch, -1)
    log_probs = _prediction("uniform", xt[:1], seed=33, dtype=dtype).expand(
        batch, -1, -1
    )
    alpha = torch.tensor(alphas, dtype=dtype)
    one_minus_alpha = 1 - alpha
    alpha_prime = -torch.ones(batch, dtype=dtype)
    leaf = log_probs.clone().requires_grad_()

    value = score_entropy(
        leaf, x0, xt, alpha, one_minus_alpha, alpha_prime, _uniform(dtype)
    )
    value.sum().backward()

    expected, budget = _reference(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, _uniform(dtype)
    )
    # Below the normal range each product is rounded to a multiple of the
    # smallest subnormal: a floor of k (V + L) V of them.
    floor = K_ERROR * (VOCAB_SIZE + LENGTH) * VOCAB_SIZE * _smallest(dtype)
    assert _within(value, expected, _tolerance(budget, dtype) + floor)
    assert bool((value[:-1] > 0).all())
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    # Continuity with alpha = 0: the value is 0 there, with no gradient, and
    # value / alpha = C + O(alpha) has a finite limit (rows in the normal
    # range, compared with the smallest of them).
    assert value[-1].item() == 0.0
    assert bool((leaf.grad[-1] == 0).all())
    normal = alpha[:-1] >= torch.finfo(dtype).tiny
    tiny = alpha[:-1][normal].double()
    slope = value[:-1][normal].double() / tiny
    limit = slope[-1]
    assert bool(((slope - limit).abs() <= (64 * UNIT[dtype] + 16 * tiny) * limit).all())


def _weight_floor(
    alpha_prime: Tensor, one_minus_alpha: Tensor, dtype: torch.dtype
) -> Tensor:
    """Rounding to the subnormal grid, scaled by the weight ``w``.

    Bounded intermediates (such as ``rho = (1 - alpha) / (V alpha + 1 -
    alpha)`` for a tiny ``1 - alpha``) may be subnormal and are then multiplied
    by ``w``: an absolute floor of ``k (V + L) V`` smallest subnormals times
    ``max(1, w)``.
    """
    weight = (-alpha_prime.double() / one_minus_alpha.double()).clamp_min(1)
    return K_ERROR * (VOCAB_SIZE + LENGTH) * VOCAB_SIZE * _smallest(dtype) * weight


def _ends(dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
    """Rows of (alpha, 1 - alpha, alpha') at both ends of alpha.

    1 - alpha from 1e-3 down to the smallest positive number with alpha' =
    -(1 - alpha) (w = 1) and, where 1 / (1 - alpha) leaves room, alpha' = -1
    (w = 1 / (1 - alpha)); then alpha from 1e-9 down likewise with alpha' =
    -1.
    """
    big = torch.finfo(dtype).max / 1e3
    rows = []
    for small in [1e-3, *TINY_ALPHAS[dtype]]:
        rows.append((1 - small, small, -small))
        if 1 / small < big:
            rows.append((1 - small, small, -1.0))
    rows += [(small, 1 - small, -1.0) for small in TINY_ALPHAS[dtype]]
    alpha, one_minus_alpha, alpha_prime = zip(*rows, strict=True)
    return (
        torch.tensor(alpha, dtype=dtype),
        torch.tensor(one_minus_alpha, dtype=dtype),
        torch.tensor(alpha_prime, dtype=dtype),
    )


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("dtype", [F64, F32])
def test_both_ends_of_alpha_match_the_definition(
    prior: str, dtype: torch.dtype
) -> None:
    # Wherever the weight and the loss are representable: the value within
    # the budget (plus the floor above), a finite gradient. Pairs: under
    # masked diffusion half the positions masked, the rest x_t = x_0 (each
    # possible for alpha in (0, 1)); under uniform diffusion any pair.
    alpha, one_minus_alpha, alpha_prime = _ends(dtype)
    batch = len(alpha)
    x0 = torch.randint(0, MASK_ID, (batch, LENGTH), generator=_generator(37))
    if prior == "absorbing":
        xt = x0.clone()
        xt[:, ::2] = MASK_ID
    else:
        xt = torch.randint(0, VOCAB_SIZE, (batch, LENGTH), generator=_generator(38))
    log_probs = _prediction(prior, xt, seed=39, dtype=dtype)
    leaf = log_probs.clone().requires_grad_()

    value = score_entropy(
        leaf, x0, xt, alpha, one_minus_alpha, alpha_prime, PRIORS[prior](dtype)
    )
    value.sum().backward()

    expected, budget = _reference(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, PRIORS[prior](dtype)
    )
    floor = _weight_floor(alpha_prime, one_minus_alpha, dtype)
    assert bool(torch.isfinite(value).all())
    assert bool((value > 0).all())
    assert _within(value, expected, _tolerance(budget, dtype) + floor)
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())


# Inside the guaranteed domain: alpha and 1 - alpha as the log-linear
# schedule returns them, -1 <= alpha' <= 0; the weight w = -alpha' / (1 -
# alpha) a finite normal number.
SMALL_RATES = {F32: -1e-30, F64: -1e-200}
SMALLEST_PROBABILITY = {F32: 1e-20, F64: 1e-150}
# Fewer float64 points than TINY_ALPHAS: its decimal reference needs about a
# thousand digits here.
DOMAIN_ENDS = {
    F32: [1e-3, *TINY_ALPHAS[F32]],
    F64: [1e-3, 1e-23, 1e-150, 1e-310, _smallest(F64)],
}


def _domain(dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
    """Rows of (alpha, 1 - alpha, alpha') at both ends, within the domain."""
    info = torch.finfo(dtype)
    rows = []
    for small in DOMAIN_ENDS[dtype]:
        for alpha, one_minus_alpha in [(1 - small, small), (small, 1 - small)]:
            for rate in [-1.0, -small, SMALL_RATES[dtype]]:
                pair = torch.tensor([alpha, one_minus_alpha], dtype=dtype)
                weight = -rate / float(pair[1])
                if info.tiny <= weight <= info.max / 1e3:
                    rows.append((float(pair[0]), float(pair[1]), rate))
    alpha, one_minus_alpha, alpha_prime = zip(*rows, strict=True)
    return (
        torch.tensor(alpha, dtype=dtype),
        torch.tensor(one_minus_alpha, dtype=dtype),
        torch.tensor(alpha_prime, dtype=dtype),
    )


def _near_one_hot(x0: Tensor, dtype: torch.dtype, seed: int) -> Tensor:
    """Predictions with p(x_0) close to 1: the other states between the
    smallest probability of the dtype's sweep and 1e-2, one exactly 0."""
    low = math.log(SMALLEST_PROBABILITY[dtype])
    u = torch.rand(*x0.shape, VOCAB_SIZE, generator=_generator(seed), dtype=F64)
    log_others = low + (math.log(1e-2) - low) * u
    log_others[..., MASK_ID] = -torch.inf  # an exact zero (the mask's state)
    log_others.scatter_(-1, x0[..., None], -torch.inf)
    log_true = torch.log1p(-log_others.exp().sum(-1, keepdim=True))
    log_probs = log_others.scatter(-1, x0[..., None], log_true).to(dtype)
    return log_probs - log_probs.logsumexp(-1, keepdim=True)


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("dtype", [F64, F32])
def test_near_one_hot_predictions_inside_the_domain(
    prior: str, dtype: torch.dtype
) -> None:
    # Near-one-hot predictions (others down to 1e-20 in float32, 1e-150 in
    # float64, and exact zeros) at both ends of alpha, with -1 <= alpha' <= 0:
    # the log-probabilities of the other tokens are near the smallest normal
    # number, where a naive form loses them or produces log(0). The value
    # matches the definition within the budget and the subnormal floor, and
    # the gradient is finite.
    alpha, one_minus_alpha, alpha_prime = _domain(dtype)
    batch = len(alpha)
    x0 = torch.randint(0, MASK_ID, (batch, LENGTH), generator=_generator(40))
    xt = x0.clone()
    if prior == "absorbing":
        xt[:, ::2] = MASK_ID
    else:
        noise = torch.randint(0, VOCAB_SIZE, (batch, LENGTH), generator=_generator(41))
        xt[:, ::2] = noise[:, ::2]
    log_probs = _near_one_hot(x0, dtype, seed=42)
    leaf = log_probs.clone().requires_grad_()

    value = score_entropy(
        leaf, x0, xt, alpha, one_minus_alpha, alpha_prime, PRIORS[prior](dtype)
    )
    value.sum().backward()

    expected, budget = _reference(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, PRIORS[prior](dtype)
    )
    floor = _weight_floor(alpha_prime, one_minus_alpha, dtype)
    tolerance = _tolerance(budget, dtype) + floor
    assert bool(torch.isfinite(value).all())
    assert _within(value, expected, tolerance)
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    # Not vacuous: a share of the rows have a reference far above the
    # tolerance. Measured 0.50 / 0.31 (absorbing, float32 / float64) and
    # 0.70 / 0.81 (uniform); the others are true underflows or rows whose
    # value is within rounding of 0. At least 0.2 is required.
    sharp = (expected > 100 * tolerance).double().mean().item()
    assert sharp >= 0.2


F32_INF = float("inf")


@pytest.mark.parametrize(
    ("prior", "probs", "x0", "xt", "one_minus_alpha", "alpha_prime"),
    [
        # Absorbing, w = 1: rate * nll underflowed when divided last.
        ("absorbing", [1 - 1e-20, 1e-20, 0.0], 0, 2, 1e-30, -1e-30),
        # Uniform, w = 1, A = 3e39 overflows: clamping A gave 3.486.
        ("uniform", [0.2, 0.3, 0.5], 0, 1, 1e-39, -1e-39),
        # Uniform, w = 1, an exact prediction: the loss is exactly 0.
        ("uniform", [1.0, 0.0, 0.0], 0, 1, 1e-39, -1e-39),
    ],
    ids=["absorbing-underflow", "uniform-overflow", "uniform-exact"],
)
def test_inputs_at_one_minus_alpha_near_zero(
    prior: str,
    probs: list[float],
    x0: int,
    xt: int,
    one_minus_alpha: float,
    alpha_prime: float,
) -> None:
    # float32, V = 3, alpha = 1 with 1 - alpha given separately (a float32
    # alpha = 1 - 1e-30 rounds to 1): the weight -alpha' / (1 - alpha) and
    # the ratios near 1 - alpha = 0 overflow or underflow in float32 unless
    # the terms are combined in the right order.
    size = 3
    if prior == "absorbing":
        log_pi = torch.tensor([-torch.inf, -torch.inf, 0.0])
    else:
        log_pi = torch.full((size,), -math.log(size))
    log_probs = torch.tensor(probs).log()[None, None]
    if prior == "absorbing":
        log_probs[0, 0, 0] = -1e-20  # log(1 - 1e-20), not rounded to 0
    leaf = log_probs.clone().requires_grad_()
    times = (
        torch.ones(1),
        torch.tensor([one_minus_alpha]),
        torch.tensor([alpha_prime]),
    )
    tokens = torch.tensor([[x0]]), torch.tensor([[xt]])

    value = score_entropy(leaf, *tokens, *times, log_pi)
    value.sum().backward()

    expected, budget = _reference(log_probs, *tokens, *times, log_pi)
    tolerance = K_ERROR * (size + 1) * UNIT[F32] * budget
    assert bool(((value.double() - expected).abs() <= tolerance).all())
    if probs == [1.0, 0.0, 0.0]:
        assert value.item() == 0.0
    else:
        assert value.item() > 0
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())


def test_an_overflowing_weight_gives_zero_for_a_zero_loss() -> None:
    # alpha' = -1 and 1 - alpha = 1e-39 in float32, so w = 1e39 is not
    # representable (above the float32 maximum, about 3.4e38). The loss of an
    # exact prediction is 0, and the function returns 0 (not NaN); the
    # gradient is not specified there.
    log_probs = torch.tensor([0.0, -torch.inf, -torch.inf])[None, None]
    value = score_entropy(
        log_probs,
        torch.tensor([[0]]),
        torch.tensor([[1]]),
        torch.ones(1),
        torch.tensor([1e-39]),
        -torch.ones(1),
        torch.full((3,), -math.log(3)),
    )
    assert value.item() == 0.0
    # A non-zero loss with that weight overflows to +inf, the rounded value.
    value = score_entropy(
        torch.tensor([0.2, 0.3, 0.5]).log()[None, None],
        torch.tensor([[0]]),
        torch.tensor([[1]]),
        torch.ones(1),
        torch.tensor([1e-39]),
        -torch.ones(1),
        torch.full((3,), -math.log(3)),
    )
    assert value.item() == F32_INF


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("dtype", [F64, F32])
def test_log_score_at_the_ends_of_alpha(prior: str, dtype: torch.dtype) -> None:
    # The sweep of _ends: alpha and 1 - alpha down to the smallest positive
    # value:
    # the score is formed in the log domain, so it stays finite and matches
    # (S) evaluated in float64 from the same inputs, s_y = alpha p(y) / q(x_t
    # | y) + (1 - alpha) pi_y sum_v p(v) / q(x_t | v).
    alpha, one_minus_alpha, _ = _ends(dtype)
    _, xt = _pairs(
        prior, LogLinearInterpolatingSchedule(eps=0.0), [1.0] * len(alpha), 34
    )
    log_probs = _prediction(prior, xt, seed=35, dtype=dtype)
    log_pi = PRIORS[prior](dtype)

    log_score = log_score_from_x0(log_probs, xt, alpha, one_minus_alpha, log_pi)

    # In the log domain, so that alpha p(y) does not underflow in float64.
    a = alpha.double()[:, None, None, None]
    b = one_minus_alpha.double()[:, None, None, None]
    pi = log_pi.double().exp()
    eye = torch.eye(VOCAB_SIZE, dtype=F64)
    log_q = torch.logaddexp(a.log() + eye.log(), b.log() + pi.log())  # q(y | v)
    log_q = log_q.expand(-1, LENGTH, -1, -1)
    index = xt[..., None, None].expand(-1, -1, VOCAB_SIZE, 1)
    log_q_xt = log_q.gather(-1, index)  # [B, L, v, 1]
    log_c = torch.where(
        torch.isneginf(log_q_xt), -torch.inf, log_probs.double()[..., None] - log_q_xt
    )
    expected = (log_c + log_q).logsumexp(-2)  # [B, L, y]
    used = pi[xt] > 0
    got = log_score.double()[used]
    expected = expected[used]
    finite = torch.isfinite(expected)
    assert torch.equal(torch.isfinite(got), finite)
    # Errors in the log domain are absolute and grow with the size of the
    # logarithms that are added: the budget scales with the largest of them.
    size = 1 + max(
        log_probs[torch.isfinite(log_probs)].abs().max().item(),
        a.log().abs().max().item(),
        b.log().abs().max().item(),
    )
    tolerance = K_ERROR * (VOCAB_SIZE + LENGTH) * UNIT[dtype] * size
    torch.testing.assert_close(got[finite], expected[finite], rtol=0, atol=tolerance)


def test_absorbing_value_is_representable_where_the_weight_alone_is_not() -> None:
    # float32, 1 - alpha = 1e-39 (subnormal): w = 1e39 overflows, but w (-log
    # p(x_0)) with -log p(x_0) of about 2.5e-6 is about 2.5e33.
    x0 = torch.tensor([[0, 1]])
    xt = torch.tensor([[MASK_ID, MASK_ID]])
    logits = torch.full((1, 2, VOCAB_SIZE), -14.0)
    logits.scatter_(-1, x0[..., None], 0.0)
    log_probs = subs_log_probs(logits, xt, MASK_ID)
    one_minus_alpha = torch.tensor([1e-39])
    alpha, alpha_prime = 1 - one_minus_alpha, -torch.ones(1)

    value = score_entropy(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing(F32)
    )

    expected, _ = _absorbing_reference(log_probs, x0, xt, one_minus_alpha, alpha_prime)
    assert bool(torch.isinf(-alpha_prime / one_minus_alpha).all())
    torch.testing.assert_close(
        value.double(),
        expected,
        rtol=K_ERROR * (VOCAB_SIZE + LENGTH) * UNIT[F32],
        atol=0,
    )


def test_zero_rate_positions_contribute_zero_and_are_not_read() -> None:
    # Unmasked positions of absorbing diffusion (pi_{x_t} = 0), and every
    # position where alpha' = 0: no 0 * inf is formed.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    alpha, one_minus_alpha, alpha_prime = _times(schedule, [0.5, 0.5])
    x0 = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    xt = torch.tensor([[0, 1, MASK_ID, MASK_ID], [0, 1, MASK_ID, MASK_ID]])
    log_probs = _prediction("absorbing", xt)
    garbage = log_probs.clone()
    garbage[:, :2] = torch.nan  # unmasked positions are not read
    garbage[1, 2:, :MASK_ID] = -torch.inf  # p(x_0) = 0 where the rate is 0
    garbage[1, 2:, 0] = 0.0
    leaf = garbage.requires_grad_()
    alpha_prime = torch.tensor([alpha_prime[0].item(), 0.0], dtype=F64)

    value = score_entropy(
        leaf, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing()
    )
    value.sum().backward()

    only_masked = score_entropy(
        log_probs[:1, 2:],
        x0[:1, 2:],
        xt[:1, 2:],
        alpha[:1],
        one_minus_alpha[:1],
        alpha_prime[:1],
        _absorbing(),
    )
    torch.testing.assert_close(value[:1], only_masked, rtol=0, atol=0)
    assert value[1].item() == 0.0
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    assert bool((leaf.grad[:, :2] == 0).all())
    assert bool((leaf.grad[1] == 0).all())


@pytest.mark.parametrize("prior", PRIORS)
def test_zero_rate_positions_with_pi_positive_are_still_checked(prior: str) -> None:
    # alpha' = 0: the rate is 0 at every position, but a position with
    # pi_{x_t} > 0 uses the prediction, so the support rules are
    # checked there; a valid prediction contributes 0, even one that is
    # exactly zero on x_0.
    x0 = torch.tensor([[0, 1]])
    xt = torch.full_like(x0, MASK_ID) if prior == "absorbing" else x0.flip(-1)
    alpha = torch.tensor([0.5], dtype=F64)
    zero_rate = torch.zeros(1, dtype=F64)
    log_probs = _prediction(prior, xt, seed=36)
    log_probs[0, 0] = torch.full((VOCAB_SIZE,), -torch.inf, dtype=F64)
    log_probs[0, 0, 2] = 0.0  # exactly zero on x_0 = 0

    value = score_entropy(
        log_probs, x0, xt, alpha, 1 - alpha, zero_rate, PRIORS[prior]()
    )

    assert value.item() == 0.0
    invalid = log_probs.clone()
    invalid[0, 1] = torch.nan
    with pytest.raises(ValueError, match="NaN"):
        score_entropy(invalid, x0, xt, alpha, 1 - alpha, zero_rate, PRIORS[prior]())


@pytest.mark.parametrize("prior", PRIORS)
def test_infinity_only_for_a_true_zero_where_the_rate_is_positive(prior: str) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    x0 = torch.tensor([[0, 1], [0, 1], [0, 1]])
    xt = torch.full_like(x0, MASK_ID) if prior == "absorbing" else x0.flip(-1)
    log_probs = torch.zeros(3, 2, VOCAB_SIZE, dtype=F64)
    if prior == "absorbing":
        log_probs[..., MASK_ID] = -torch.inf
    # Row 0: exactly zero on its clean tokens. Row 1: exactly zero on token 3
    # only. Row 2: a finite log-probability whose exp underflows.
    log_probs[0, 0, 0] = -torch.inf
    log_probs[0, 1, 1] = -torch.inf
    log_probs[1, :, 3] = -torch.inf
    log_probs[2, :, 0] = -800.0
    log_probs = log_probs - log_probs.logsumexp(-1, keepdim=True)
    leaf = log_probs.clone().requires_grad_()

    value = score_entropy(leaf, x0, xt, *_times(schedule, [0.5] * 3), PRIORS[prior]())
    value[1:].sum().backward()

    assert bool(torch.isfinite(value[1:]).all())
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    if prior == "absorbing":
        # The rate into the mask is positive: -log p(x_0) = +inf, as for MDLM.
        assert value[0].item() == math.inf
        # The underflow is not a zero: w * 800 at position 0 (t = 0.5).
        assert value[2].item() > 800
    else:
        # Under uniform diffusion s_y >= rho > 0, so the value stays finite.
        assert bool(torch.isfinite(value[0]))


@pytest.mark.parametrize("prior", PRIORS)
def test_ignored_positions_are_not_read_or_counted(prior: str) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    times = _times(schedule, [0.5, 1.0])
    log_pi = PRIORS[prior]()
    x0, xt = _pairs(prior, schedule, [0.5, 1.0], seed=17)
    log_probs = _prediction(prior, xt, seed=18)
    attention_mask = torch.ones_like(x0, dtype=torch.bool)
    attention_mask[:, -2:] = False
    x0_ignored = x0.clone()
    x0_ignored[:, -2:] = -100
    garbage = log_probs.clone()
    garbage[:, -2:] = torch.nan
    leaf = garbage.requires_grad_()

    value = score_entropy(leaf, x0_ignored, xt, *times, log_pi, attention_mask)
    value.sum().backward()

    expected = score_entropy(log_probs[:, :-2], x0[:, :-2], xt[:, :-2], *times, log_pi)
    torch.testing.assert_close(value.detach(), expected, rtol=0, atol=0)
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    assert bool((leaf.grad[:, -2:] == 0).all())
    # A sequence without a valid position gives 0.
    attention_mask[1] = False
    assert score_entropy(log_probs, x0, xt, *times, log_pi, attention_mask)[1] == 0


def test_rejects_impossible_pairs() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    x0 = torch.tensor([[0, 1]])
    log_pi = _absorbing()
    # An unmasked x_t that differs from x_0.
    xt = torch.tensor([[2, 1]])
    log_probs = _prediction("absorbing", xt)
    with pytest.raises(ValueError, match="q\\(x_t \\| x_0\\) = 0"):
        score_entropy(log_probs, x0, xt, *_times(schedule, [0.5]), log_pi)
    # An unmasked x_t at alpha_t = 0 (t = 1, eps = 0), even if it equals x_0.
    xt = torch.tensor([[0, MASK_ID]])
    with pytest.raises(ValueError, match="q\\(x_t \\| x_0\\) = 0"):
        score_entropy(log_probs, x0, xt, *_times(schedule, [1.0]), log_pi)
    # Not at an ignored position.
    attention_mask = torch.tensor([[False, True]])
    score_entropy(log_probs, x0, xt, *_times(schedule, [1.0]), log_pi, attention_mask)


# --- Gradients ------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [F64, F32])
def test_absorbing_gradient_is_minus_the_weight_on_the_clean_token(
    dtype: torch.dtype,
) -> None:
    # t in [1e-3, 1] with both ends: the gradient of the simplified form is
    # -w_t = -1 / t on log_probs[x_0] at each masked position, 0 elsewhere.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    t = [1e-3, 0.01, 0.5, 1.0]
    x0, xt = _pairs("absorbing", schedule, t, seed=19)
    leaf = _prediction("absorbing", xt, seed=20, dtype=dtype).requires_grad_()
    alpha, one_minus_alpha, alpha_prime = _times(schedule, t, dtype)

    value = score_entropy(
        leaf, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing(dtype)
    )
    value.sum().backward()

    weight = -alpha_prime / one_minus_alpha
    expected = torch.zeros_like(leaf)
    masked = (xt == MASK_ID)[..., None]
    expected.scatter_(-1, x0[..., None], -weight[:, None, None].expand(-1, LENGTH, 1))
    expected = torch.where(masked, expected, 0.0)
    assert leaf.grad is not None
    assert torch.equal(leaf.grad, expected)
    assert leaf.grad.abs().max().item() <= 1e3 * (1 + 1e-6)


@pytest.mark.parametrize("eps", [0.0, 1e-3])
@pytest.mark.parametrize("dtype", [F64, F32])
def test_uniform_gradient_is_finite_on_the_support_of_the_time(
    eps: float, dtype: torch.dtype
) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    x0, xt = _pairs("uniform", schedule, TIMES, seed=21)
    leaf = _prediction("uniform", xt, seed=22, dtype=dtype, scale=4.0).requires_grad_()

    value = score_entropy(
        leaf, x0, xt, *_times(schedule, TIMES, dtype), _uniform(dtype)
    )
    value.sum().backward()

    assert bool(torch.isfinite(value).all())
    assert leaf.grad is not None
    assert bool(torch.isfinite(leaf.grad).all())
    if eps == 0:  # t = 1: alpha_t = 0, no contribution and no gradient
        assert value[-1].item() == 0.0
        assert bool((leaf.grad[-1] == 0).all())


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("dtype", [F64, F32])
def test_no_nan_below_the_support_of_the_time(prior: str, dtype: torch.dtype) -> None:
    # t < 1e-3: the weight 1 / t is unbounded and nothing is promised about
    # the gradient's size; the function's own operations make no NaN.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    t = [1e-4, 1e-6, 1e-7]
    x0, xt = _pairs(prior, schedule, t, seed=23)
    leaf = _prediction(prior, xt, seed=24, dtype=dtype).requires_grad_()

    value = score_entropy(
        leaf, x0, xt, *_times(schedule, t, dtype), PRIORS[prior](dtype)
    )
    value.sum().backward()

    assert not bool(torch.isnan(value).any())
    assert leaf.grad is not None
    assert not bool(torch.isnan(leaf.grad).any())


# --- Arguments ------------------------------------------------------------------------


def test_score_entropy_checks_its_arguments() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    times = _times(schedule, [0.5])
    x0 = torch.tensor([[0, 1]])
    xt = torch.tensor([[MASK_ID, 1]])
    log_probs = _prediction("absorbing", xt)
    log_pi = _absorbing()
    alpha, one_minus_alpha, alpha_prime = times

    with pytest.raises(ValueError, match="alpha_prime must be finite and at most 0"):
        score_entropy(log_probs, x0, xt, alpha, one_minus_alpha, -alpha_prime, log_pi)
    with pytest.raises(ValueError, match="alpha_prime must be finite and at most 0"):
        score_entropy(
            log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime * math.inf, log_pi
        )
    with pytest.raises(TypeError, match="alpha_prime must be floating point"):
        score_entropy(log_probs, x0, xt, alpha, one_minus_alpha, x0[:, 0], log_pi)
    with pytest.raises(ValueError, match="one_minus_alpha must be positive"):
        score_entropy(log_probs, x0, xt, *_times(schedule, [0.0]), log_pi)
    with pytest.raises(ValueError, match="mask token"):
        on_mask = log_probs.clone()
        on_mask[0, 0] = torch.tensor([0.0, -1, -1, -1, -2], dtype=F64).log_softmax(-1)
        score_entropy(on_mask, x0, xt, *times, log_pi)
    with pytest.raises(ValueError, match="normalized"):
        score_entropy(log_probs - 0.1, x0, xt, *times, log_pi)
    with pytest.raises(ValueError, match="same dtype"):
        score_entropy(log_probs.float(), x0, xt, *times, log_pi)
    with pytest.raises(ValueError, match="x0 must be in"):
        score_entropy(log_probs, torch.tensor([[7, 1]]), xt, *times, log_pi)
    with pytest.raises(ValueError, match="x0 and xt must have the same shape"):
        score_entropy(log_probs, x0[:, :1], xt, *times, log_pi)
    with pytest.raises(ValueError, match="log_pi"):
        score_entropy(log_probs, x0, xt, *times, torch.zeros(VOCAB_SIZE, dtype=F64))


def test_score_entropy_ignores_autocast() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    times = _times(schedule, [0.5, 1e-3], F32)
    x0, xt = _pairs("uniform", schedule, [0.5, 1e-3], seed=25)
    log_probs = _prediction("uniform", xt, dtype=F32)

    plain = score_entropy(log_probs, x0, xt, *times, _uniform(F32))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        autocast = score_entropy(log_probs, x0, xt, *times, _uniform(F32))

    assert autocast.dtype == F32
    assert torch.equal(plain, autocast)
