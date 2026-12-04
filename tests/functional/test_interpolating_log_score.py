"""Tests for ``score_entropy_from_log_score``, the score entropy of a given score.

The function evaluates the integrand of the note (``docs/discrete-diffusion.md``,
6.3) literally, for an unnormalized score: at a position whose forward rate
``sigma(t) pi_{x_t}`` is positive,

    sigma(t) pi_{x_t} sum_{y != x_t} [s_y - r_y log s_y + K(r_y)],

each bracket ``r_y phi(s_y / r_y)`` for ``r_y > 0`` and ``s_y`` for ``r_y = 0``.

The oracles are independent of the function:

- the definition evaluated with Python's ``decimal`` at 60 digits (the
  reference below), from the same inputs;
- for scores derived from a normalized prediction, the library's
  ``score_entropy`` (the closed forms of the note, 6.4 and 6.5);
- under absorbing diffusion with the output scaled by the noise level
  (``log s_v = raw_v + log a_t - log(V - 1)``), the closed form ``w_t
  [sum_{v != m} e_v - log e_{x_0} - 1]`` with ``e_v = exp(raw_v) / (V - 1)``,
  and MDLM's ``mdlm_weight * masked_nll`` when ``e`` is normalized;
- with the exact ratios of an enumerated data distribution as the score, the
  continuous-time bound of the note, 6.7.

Tolerances. Each comparison with the definition uses an error budget ``k (V +
L) u E``: ``u`` the unit roundoff of the dtype, ``E`` the sum over the
positions of ``sigma pi_{x_t} sum_{y != x_t} (s_y + r_y (1 + |log s_y| + |log
r_y|))``, the magnitudes of the terms the computation rounds, plus, where the
input itself was rounded, ``|s_y - r_y|`` times the error of ``log s_y``.
``V + L`` counts the terms of the sums over states and positions, and ``k =
K_ERROR = 4`` was chosen from measurements: the largest error observed over
these inputs and four more seeds, divided by ``(V + L) u E``, was 0.71
(absorbing, float64), 0.48 (absorbing, float32), 0.57 (uniform, float64) and
1.04 (uniform, float32) against the definition, and 0.33 (absorbing) and 0.59
(uniform) between the derived score and ``score_entropy``, on the CPU with
torch 2.15. It is a choice from observations, not a proven bound.
"""

import functools
import math
from decimal import Decimal, localcontext

import pytest
import torch
from torch import Tensor

from dlmkit.functional.interpolating import (
    log_score_from_x0,
    prior_kl,
    score_entropy,
    score_entropy_from_log_score,
)
from dlmkit.functional.masked import masked_nll, mdlm_weight
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

F64 = torch.float64
F32 = torch.float32
VOCAB_SIZE = 5
MASK_ID = VOCAB_SIZE - 1
LENGTH = 6
UNIT = {F64: 2.0**-53, F32: 2.0**-24}
K_ERROR = 4
PRECISION = 60


def _absorbing(dtype: torch.dtype = F64, size: int = VOCAB_SIZE) -> Tensor:
    log_pi = torch.full((size,), -torch.inf, dtype=dtype)
    log_pi[size - 1] = 0.0
    return log_pi


def _uniform(dtype: torch.dtype = F64, size: int = VOCAB_SIZE) -> Tensor:
    return torch.full((size,), -math.log(size), dtype=dtype)


PRIORS = {"absorbing": _absorbing, "uniform": _uniform}

# Times over the support of UniformTimeSampler, [1e-3, 1], with both ends.
TIMES = [1e-3, 1.001e-3, 0.01, 0.3, 0.5, 0.9, 1 - 1e-6, 1.0]


def _times(
    eps: float, t: list[float], dtype: torch.dtype = F64
) -> tuple[Tensor, Tensor, Tensor]:
    """``alpha``, ``1 - alpha`` and ``alpha'`` from float64 times, as the
    components form them."""
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    t64 = torch.tensor(t, dtype=F64)
    return (
        schedule.alpha(t64).to(dtype),
        schedule.one_minus_alpha(t64).to(dtype),
        schedule.alpha_prime(t64).to(dtype),
    )


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _pairs(prior: str, batch: int, seed: int) -> tuple[Tensor, Tensor]:
    """Clean tokens and states at ``t`` that the forward process can give."""
    generator = _generator(seed)
    if prior == "absorbing":
        x0 = torch.randint(0, MASK_ID, (batch, LENGTH), generator=generator)
        masked = torch.rand(batch, LENGTH, generator=generator) < 0.6
        return x0, torch.where(masked, MASK_ID, x0)
    x0 = torch.randint(0, VOCAB_SIZE, (batch, LENGTH), generator=generator)
    changed = torch.rand(batch, LENGTH, generator=generator) < 0.5
    other = torch.randint(0, VOCAB_SIZE, (batch, LENGTH), generator=generator)
    return x0, torch.where(changed, other, x0)


def _log_score(batch: int, seed: int, dtype: torch.dtype = F64, scale: float = 3.0):
    """An unnormalized log-score ``[B, L, V]``."""
    generator = _generator(seed)
    return (scale * torch.randn(batch, LENGTH, VOCAB_SIZE, generator=generator)).to(
        dtype
    )


# --- The reference: the definition in decimal -------------------------------------


def _dec(value: float | Tensor) -> Decimal:
    return Decimal(float(value))


def _reference(
    log_score: Tensor,
    x0: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    alpha_prime: Tensor,
    prior: str,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """The value per sequence and its budget ``E``, from the definition.

    Evaluated at ``PRECISION`` digits from the given float values: ``q(y |
    x_0) = alpha delta(y, x_0) + (1 - alpha) pi_y``, ``r_y = q(y | x_0) /
    q(x_t | x_0)``, ``s_y = exp(log_score)``, ``sigma = -alpha' / alpha``.
    """
    size = log_score.shape[-1]
    values, budgets = [], []
    with localcontext() as context:
        context.prec = PRECISION
        for b in range(x0.shape[0]):
            a, rest = _dec(alpha[b]), _dec(one_minus_alpha[b])
            sigma = -_dec(alpha_prime[b]) / a
            total, budget = Decimal(0), Decimal(0)
            for i in range(x0.shape[1]):
                if attention_mask is not None and not bool(attention_mask[b, i]):
                    continue
                j, v = int(xt[b, i]), int(x0[b, i])
                if prior == "absorbing":
                    pi = [Decimal(0)] * (size - 1) + [Decimal(1)]
                else:
                    pi = [Decimal(1) / size] * size
                if pi[j] == 0 or sigma == 0:
                    continue
                q = [(a if y == v else Decimal(0)) + rest * pi[y] for y in range(size)]
                bracket, magnitude = Decimal(0), Decimal(0)
                for y in range(size):
                    if y == j:
                        continue
                    entry = float(log_score[b, i, y])
                    s = Decimal(0) if entry == -math.inf else _dec(entry).exp()
                    r = q[y] / q[j]
                    if r == 0:
                        bracket += s
                        magnitude += s
                        continue
                    log_s = _dec(entry)
                    log_r = r.ln()
                    bracket += s - r * log_s + r * log_r - r
                    magnitude += s + r * (1 + abs(log_s) + abs(log_r))
                total += sigma * pi[j] * bracket
                budget += sigma * pi[j] * magnitude
            values.append(float(total))
            budgets.append(float(budget))
    return torch.tensor(values, dtype=F64), torch.tensor(budgets, dtype=F64)


def _tolerance(budget: Tensor, dtype: torch.dtype) -> Tensor:
    return K_ERROR * (VOCAB_SIZE + LENGTH) * UNIT[dtype] * budget


def _within(value: Tensor, expected: Tensor, tolerance: Tensor) -> bool:
    return bool(((value.double() - expected).abs() <= tolerance).all())


# --- Against the definition -------------------------------------------------------


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("eps", [1e-3, 0.25])
@pytest.mark.parametrize("prior", list(PRIORS))
def test_matches_the_definition_for_unnormalized_scores(
    prior: str, eps: float, dtype: torch.dtype
) -> None:
    batch = len(TIMES)
    x0, xt = _pairs(prior, batch, seed=1)
    log_score = _log_score(batch, seed=2, dtype=dtype)
    alpha, one_minus_alpha, alpha_prime = _times(eps, TIMES, dtype)

    value = score_entropy_from_log_score(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, PRIORS[prior](dtype)
    )
    expected, budget = _reference(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, prior
    )

    assert value.dtype == dtype
    assert _within(value, expected, _tolerance(budget, dtype)), (
        value - expected
    ).abs() / budget


def test_the_comparison_with_the_definition_detects_wrong_formulas() -> None:
    # Negative controls at the same tolerance: the reverse rate instead of the
    # forward one (no pi_{x_t}), a missing K(r) and a missing r log s.
    batch = len(TIMES)
    x0, xt = _pairs("uniform", batch, seed=1)
    log_score = _log_score(batch, seed=2)
    alpha, one_minus_alpha, alpha_prime = _times(0.25, TIMES)
    log_pi = _uniform()
    value = score_entropy_from_log_score(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, log_pi
    )
    expected, budget = _reference(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, "uniform"
    )
    tolerance = _tolerance(budget, F64)
    assert _within(value, expected, tolerance)
    assert not _within(value * VOCAB_SIZE, expected, tolerance)
    # Doubling the score changes every bracket that is not at its minimum.
    doubled = score_entropy_from_log_score(
        log_score + math.log(2), x0, xt, alpha, one_minus_alpha, alpha_prime, log_pi
    )
    assert not _within(doubled, expected, tolerance)


# --- The derived score -------------------------------------------------------------


def _normalized_prediction(prior: str, batch: int, seed: int) -> Tensor:
    """A valid prediction, normalized again in float64."""
    logits = 3 * torch.randn(batch, LENGTH, VOCAB_SIZE, generator=_generator(seed))
    logits = logits.double()
    if prior == "absorbing":
        logits[..., MASK_ID] = -torch.inf
    log_probs = logits.log_softmax(-1)
    return log_probs - log_probs.logsumexp(-1, keepdim=True)


@pytest.mark.parametrize("eps", [1e-3, 0.25])
@pytest.mark.parametrize("prior", list(PRIORS))
def test_the_derived_score_gives_the_score_entropy_of_the_prediction(
    prior: str, eps: float
) -> None:
    # The score derived from a normalized prediction
    # gives score_entropy's value; the two compute it by different formulas
    # (the literal bracket here, closed forms there), so the comparison is
    # within the budget of the literal one.
    batch = len(TIMES)
    x0, xt = _pairs(prior, batch, seed=3)
    log_probs = _normalized_prediction(prior, batch, seed=4)
    alpha, one_minus_alpha, alpha_prime = _times(eps, TIMES)
    log_pi = PRIORS[prior]()
    log_score = log_score_from_x0(log_probs, xt, alpha, one_minus_alpha, log_pi)

    value = score_entropy_from_log_score(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, log_pi
    )
    expected = score_entropy(
        log_probs, x0, xt, alpha, one_minus_alpha, alpha_prime, log_pi
    )
    _, budget = _reference(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, prior
    )

    assert _within(value, expected, _tolerance(budget, F64)), (
        value - expected
    ).abs() / budget


# --- The output scaled by the noise level ------------------------------------------


def _scaled(raw: Tensor, alpha: Tensor) -> Tensor:
    """``raw + c_t`` with ``c_t = -log(expm1(sigma_bar)) - log(V - 1)``, the
    reference's form of the scaling, in float64."""
    sigma_bar = -alpha.log()
    c = -torch.expm1(sigma_bar).log() - math.log(VOCAB_SIZE - 1)
    return raw + c[:, None, None]


@pytest.mark.parametrize("normalized", [False, True])
def test_the_scaled_absorbing_score_has_the_closed_form(normalized: bool) -> None:
    # With s_v = a_t e_v, e_v = exp(raw_v) / (V - 1),
    # the integrand at a masked position is w_t [sum_{v != m} e_v - log
    # e_{x_0} - 1] (the proof of the note, 6.5, with this score); with e
    # normalized it is MDLM's integrand.
    batch = len(TIMES)
    x0, xt = _pairs("absorbing", batch, seed=5)
    raw = 2 * torch.randn(batch, LENGTH, VOCAB_SIZE, generator=_generator(6)).double()
    if normalized:
        clean = raw[..., :MASK_ID].log_softmax(-1) + math.log(VOCAB_SIZE - 1)
        raw = torch.cat([clean, raw[..., MASK_ID:]], -1)
    alpha, one_minus_alpha, alpha_prime = _times(1e-3, TIMES)
    log_score = _scaled(raw, alpha)

    value = score_entropy_from_log_score(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing()
    )

    log_e = raw[..., :MASK_ID] - math.log(VOCAB_SIZE - 1)
    weight = (-alpha_prime / one_minus_alpha)[:, None]
    log_e_x0 = log_e.gather(-1, x0[..., None])[..., 0]
    closed = weight * (log_e.exp().sum(-1) - log_e_x0 - 1)
    closed = torch.where(xt == MASK_ID, closed, 0.0).sum(-1)
    _, budget = _reference(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, "absorbing"
    )
    # The rounding of raw + c_t is an error of about u (|raw| + |c_t|) in log s.
    c = (log_score - raw)[:, 0, 0].abs()
    input_error = weight * (raw[..., :MASK_ID].abs().amax(-1) + c[:, None])
    input_error = torch.where(xt == MASK_ID, input_error, 0.0).sum(-1)
    tolerance = _tolerance(budget + VOCAB_SIZE * input_error, F64)
    assert _within(value, closed, tolerance), (value - closed).abs() / budget
    if normalized:
        log_probs = torch.cat([log_e, torch.full_like(raw[..., :1], -torch.inf)], -1)
        mdlm = mdlm_weight(alpha, alpha_prime) * masked_nll(log_probs, x0, xt, MASK_ID)
        assert _within(value, mdlm, tolerance)


# --- The bound with the exact ratios -----------------------------------------------

BOUND_LENGTH = 3
DATA_VOCAB = 3
NODES = 64
POWER = 4
PER_TERM_ROUNDINGS = 64
MAX_TOLERANCE = 1e-9


def _gauss_legendre(n: int) -> tuple[Tensor, Tensor]:
    """Nodes and weights of the ``n``-point Gauss-Legendre rule on ``[0, 1]``."""
    index = torch.arange(1, n + 1, dtype=F64)
    x = torch.cos(math.pi * (index - 0.25) / (n + 0.5))

    def legendre(x: Tensor) -> tuple[Tensor, Tensor]:
        previous, current = torch.ones_like(x), x
        for k in range(2, n + 1):
            previous, current = (
                current,
                ((2 * k - 1) * x * current - (k - 1) * previous) / k,
            )
        return current, n * (x * current - previous) / (x * x - 1)

    for _ in range(100):
        value, derivative = legendre(x)
        step = value / derivative
        x = x - step
        if float(step.abs().max()) < 1e-17:
            break
    _, derivative = legendre(x)
    weights = 2 / ((1 - x * x) * derivative * derivative)
    return (x + 1) / 2, weights / 2


class _Enumeration:
    """All clean sequences and states of length 3, with the exact ratios."""

    def __init__(self, process: str, eps: float) -> None:
        self.eps = eps
        self.schedule = LogLinearInterpolatingSchedule(eps=eps)
        if process == "absorbing":
            size = DATA_VOCAB + 1
            component = MaskedDiffusion(self.schedule, DATA_VOCAB)
        else:
            size = DATA_VOCAB
            component = UniformDiffusion(self.schedule, DATA_VOCAB)
        self.log_pi = component.prior_log_probs(
            size, dtype=F64, device=torch.device("cpu")
        )
        self.pi = self.log_pi.exp()
        self.size = size
        generator = _generator(0)
        probs = torch.rand(DATA_VOCAB**BOUND_LENGTH, generator=generator, dtype=F64)
        probs[[3, 11, 20]] = 0.0
        self.probs = probs / probs.sum()
        self.clean = torch.cartesian_prod(*[torch.arange(DATA_VOCAB)] * BOUND_LENGTH)
        self.noisy = torch.cartesian_prod(*[torch.arange(size)] * BOUND_LENGTH)
        per_position = torch.eye(DATA_VOCAB, size, dtype=torch.bool) | (self.pi > 0)
        possible = per_position[self.clean[:, None, :], self.noisy[None, :, :]].all(-1)
        self.pairs = (possible & (self.probs > 0)[:, None]).nonzero()  # [P, 2]
        # The index of the state with position i replaced by y: [N, L, V].
        powers = size ** torch.arange(BOUND_LENGTH - 1, -1, -1)
        index = (self.noisy * powers).sum(-1)
        states = torch.arange(size)
        self.neighbour = (
            index[:, None, None]
            + (states[None, None, :] - self.noisy[:, :, None]) * powers[None, :, None]
        )

    def joint(self, t: Tensor) -> Tensor:
        """``p_0(x_0) q(x_t | x_0)``, ``[K, S, N]``, from (M)."""
        one_minus_alpha = (1 - self.eps) * t
        alpha = 1 - one_minus_alpha
        eye = torch.eye(DATA_VOCAB, self.size, dtype=F64)
        per_position = (
            alpha[:, None, None] * eye + one_minus_alpha[:, None, None] * self.pi
        )
        factors = per_position[:, self.clean[:, None, :], self.noisy[None, :, :]]
        return self.probs[:, None] * factors.prod(-1)

    def log_ratios(self, t: Tensor) -> Tensor:
        """``log p_t(y) / p_t(x_t)`` at each state, ``[K, N, L, V]``.

        ``-inf`` where the neighbour has probability 0; any value where the
        state itself has probability 0 (no pair reads it).
        """
        marginal = self.joint(t).sum(1)  # [K, N]
        neighbours = marginal[:, self.neighbour]  # [K, N, L, V]
        return neighbours.log() - marginal.log()[:, :, None, None]

    def conditional_entropy(self, t: Tensor) -> Tensor:
        """``H(x_0 | x_t)``, ``[K]``."""
        joint = self.joint(t)
        source, target = self.pairs[:, 0], self.pairs[:, 1]
        values = joint[:, source, target]
        marginal = joint.sum(1)[:, target]
        positive = values > 0
        ratio = torch.where(positive, values, 1.0) / torch.where(
            positive, marginal, 1.0
        )
        return -torch.where(positive, values * ratio.log(), 0.0).sum(-1)

    def entropy(self) -> float:
        positive = self.probs[self.probs > 0]
        return float(-(positive * positive.log()).sum())

    def gap(self) -> float:
        """``KL(p_1 || pi^L)``."""
        p_1 = self.joint(torch.ones(1, dtype=F64))[0].sum(0)
        pi_l = self.pi[self.noisy].prod(-1)
        positive = p_1 > 0
        return float((p_1[positive] * (p_1[positive] / pi_l[positive]).log()).sum())


@functools.cache
def _enumeration(process: str, eps: float) -> _Enumeration:
    return _Enumeration(process, eps)


def _expected_integrand(
    problem: _Enumeration, t: Tensor, log_score: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """The library's integrand averaged over ``x_0`` and ``x_t``, at times ``[K]``.

    Returns ``f``, the sum of the magnitudes of its terms and the first-order
    effect of the rounding of the ratios (each a ratio of sums of at most
    ``S`` products, so ``log s`` is within ``(2 S + 16) u`` of its value).
    """
    count = t.shape[0]
    pairs = problem.pairs
    x0 = problem.clean[pairs[:, 0]].repeat(count, 1)
    xt = problem.noisy[pairs[:, 1]].repeat(count, 1)
    if log_score is None:
        log_score = problem.log_ratios(t)
    scores = log_score[:, pairs[:, 1]].reshape(-1, BOUND_LENGTH, problem.size)
    scores = scores.detach().requires_grad_(True)
    times = t.repeat_interleave(len(pairs))
    schedule = problem.schedule
    values = score_entropy_from_log_score(
        scores,
        x0,
        xt,
        schedule.alpha(times),
        schedule.one_minus_alpha(times),
        schedule.alpha_prime(times),
        problem.log_pi,
    )
    (gradient,) = torch.autograd.grad(values.sum(), scores)
    weights = problem.joint(t)[:, pairs[:, 0], pairs[:, 1]].reshape(-1)
    values = values.detach()
    finite = torch.isfinite(scores.detach())
    error = (2 * len(problem.clean) + 16) * UNIT[F64]
    propagated = torch.where(finite, gradient.abs() * error, 0.0).sum((-1, -2))
    f = (weights * values).reshape(count, -1).sum(-1)
    magnitude = (weights * values.abs()).reshape(count, -1).sum(-1)
    effect = (weights * propagated).reshape(count, -1).sum(-1)
    return f, magnitude, effect


@pytest.mark.parametrize("process", ["uniform", "absorbing"])
def test_the_exact_ratios_give_the_bound(process: str) -> None:
    # The bound with the exact ratios (the note, 6.7), in the range of the function
    # (0 < alpha_t < 1) over all of (0, 1). Uniform, eps = 0.25: the full
    # bound averages to H(p_0) + KL(p_1 || pi^L). Absorbing, eps = 0.25: the
    # prior term is infinite, and the diffusion term averages to H(x_0 | x_1).
    problem = _enumeration(process, 0.25)
    nodes, node_weights = _gauss_legendre(NODES)
    t = nodes**POWER
    weights = node_weights * POWER * nodes ** (POWER - 1)

    f, magnitude, effect = _expected_integrand(problem, t)
    diffusion = float((weights * f).sum())
    one = torch.ones(len(problem.clean), dtype=F64)
    exact_integral = float(problem.conditional_entropy(torch.ones(1, dtype=F64))[0])
    if process == "uniform":
        prior_terms = prior_kl(
            problem.clean,
            problem.schedule.alpha(one),
            problem.schedule.one_minus_alpha(one),
            problem.log_pi,
        )
        prior = float((problem.probs * prior_terms).sum())
        computed = diffusion + prior
        expected = problem.entropy() + problem.gap()
        assert problem.gap() > 1e-3 and prior > 0.1
    else:
        prior = 0.0
        computed = diffusion
        expected = exact_integral

    times = t.clone().requires_grad_(True)
    (exact_f,) = torch.autograd.grad(problem.conditional_entropy(times).sum(), times)
    quadrature_error = exact_integral - float((weights * exact_f).sum())
    terms = NODES * len(problem.pairs) + len(problem.clean)
    library_side = float((weights * magnitude).sum()) + prior
    reference_side = float((weights * exact_f.abs()).sum()) + exact_integral
    reference_side += abs(expected)
    rounding = (
        (terms + PER_TERM_ROUNDINGS) * UNIT[F64] * (library_side + reference_side)
    )
    rounding += float((weights * effect).sum())
    tolerance = abs(quadrature_error) + rounding

    assert tolerance < MAX_TOLERANCE
    assert abs(computed - expected) <= tolerance, (
        f"{computed!r} != {expected!r}, difference {computed - expected:.3e}, "
        f"tolerance {tolerance:.3e}"
    )


@pytest.mark.parametrize("process", ["uniform", "absorbing"])
def test_the_bound_detects_a_score_off_by_a_factor(process: str) -> None:
    # Negative control of the comparison above: a score 1% too large raises
    # the average above the bound by far more than the tolerance.
    problem = _enumeration(process, 0.25)
    nodes, node_weights = _gauss_legendre(NODES)
    t = nodes**POWER
    weights = node_weights * POWER * nodes ** (POWER - 1)
    exact, _, _ = _expected_integrand(problem, t)
    off, _, _ = _expected_integrand(problem, t, problem.log_ratios(t) + 0.01)
    assert float((weights * (off - exact)).sum()) > 1e-6


@pytest.mark.parametrize("process", ["uniform", "absorbing"])
def test_the_expected_gradient_vanishes_at_the_exact_ratios(process: str) -> None:
    # The gradient at the exact ratios: the expectation over x_0 and x_t of
    # the integrand has, in log s_y at a state x_t, the derivative sigma
    # pi_{x_t} p_t(x_t) (s_y - E[r_y | x_t]), and E[r_y | x_t] is the ratio by
    # (S); so it is 0 at the exact ratios. The tolerance is the rounding of
    # the sum of the terms sigma pi (s + r) over x_0 and of the inputs.
    problem = _enumeration(process, 0.25)
    t = torch.tensor([1e-3, 0.2, 0.5, 0.9, 1.0], dtype=F64)
    log_score = problem.log_ratios(t).detach().requires_grad_(True)  # [K, N, L, V]
    pairs = problem.pairs
    count = t.shape[0]
    x0 = problem.clean[pairs[:, 0]].repeat(count, 1)
    xt = problem.noisy[pairs[:, 1]].repeat(count, 1)
    scores = log_score[:, pairs[:, 1]].reshape(-1, BOUND_LENGTH, problem.size)
    times = t.repeat_interleave(len(pairs))
    schedule = problem.schedule
    alpha, one_minus_alpha = schedule.alpha(times), schedule.one_minus_alpha(times)
    alpha_prime = schedule.alpha_prime(times)
    values = score_entropy_from_log_score(
        scores, x0, xt, alpha, one_minus_alpha, alpha_prime, problem.log_pi
    )
    weights = problem.joint(t)[:, pairs[:, 0], pairs[:, 1]].reshape(-1)
    (gradient,) = torch.autograd.grad((weights * values).sum(), log_score)

    # The magnitude of each derivative's terms: weight sigma pi_{x_t} (s + r).
    states = torch.arange(problem.size)
    q = (
        alpha[:, None, None] * (x0[..., None] == states)
        + one_minus_alpha[:, None, None] * problem.pi
    )
    r = q / q.gather(-1, xt[..., None])
    sigma = -alpha_prime / alpha
    rate = sigma[:, None] * problem.pi[xt]
    s = scores.detach().exp()
    read = (rate > 0)[..., None] & (xt[..., None] != states)
    terms = torch.where(read, (weights[:, None] * rate)[..., None] * (s + r), 0.0)
    magnitude = torch.zeros_like(log_score).reshape(-1, BOUND_LENGTH, problem.size)
    index = (torch.arange(count)[:, None] * len(problem.noisy) + pairs[:, 1]).reshape(
        -1
    )
    magnitude.index_add_(0, index, terms)
    magnitude = magnitude.reshape(log_score.shape)
    per_entry = len(problem.clean) + 2 * len(problem.clean) + 16
    tolerance = per_entry * UNIT[F64] * magnitude

    assert bool((magnitude > 0).any())
    assert bool((gradient.abs() <= tolerance).all())
    # The control: the gradient of a score 1% too large is far from 0.
    shifted_scores = log_score[:, pairs[:, 1]].reshape(scores.shape) + 0.01
    shifted_values = score_entropy_from_log_score(
        shifted_scores, x0, xt, alpha, one_minus_alpha, alpha_prime, problem.log_pi
    )
    (shifted,) = torch.autograd.grad((weights * shifted_values).sum(), log_score)
    assert not bool((shifted.abs() <= tolerance).all())


# --- The numerics of the loss -------------------------------------------------------


def _single(
    log_score_entries: list[float],
    *,
    prior: str = "uniform",
    x0: int = 0,
    xt: int = 0,
    t: float = 0.3,
    eps: float = 1e-3,
    dtype: torch.dtype = F64,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """One position: the arguments of the function, ``log_score`` a leaf."""
    log_score = torch.tensor([[log_score_entries]], dtype=dtype, requires_grad=True)
    alpha, one_minus_alpha, alpha_prime = _times(eps, [t], dtype)
    return (
        log_score,
        torch.tensor([[x0]]),
        torch.tensor([[xt]]),
        alpha,
        one_minus_alpha,
        alpha_prime,
        PRIORS[prior](dtype, len(log_score_entries)),
    )


def _ratios(
    prior: str,
    x0: int,
    xt: int,
    t: float,
    eps: float,
    size: int,
    dtype: torch.dtype = F64,
) -> tuple[list[Decimal], Decimal]:
    """``r_y`` in decimal, and ``sigma pi_{x_t}``, from the time quantities
    rounded to ``dtype`` as the function receives them."""
    with localcontext() as context:
        context.prec = PRECISION
        a, rest, slope = (_dec(float(q[0])) for q in _times(eps, [t], dtype))
        pi = (
            [Decimal(0)] * (size - 1) + [Decimal(1)]
            if prior == "absorbing"
            else [Decimal(1) / size] * size
        )
        q = [(a if y == x0 else Decimal(0)) + rest * pi[y] for y in range(size)]
        return [q[y] / q[xt] for y in range(size)], -slope / a * pi[xt]


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("u_minus_one", [1e-6, -1e-6, 0.049, -0.049, 0.051, -0.051])
def test_values_and_gradients_near_the_minimum(
    u_minus_one: float, dtype: torch.dtype
) -> None:
    # On both sides of the series threshold |u - 1| = 0.05 of phi. Uniform,
    # x_0 != x_t, so that r_y = 1 exactly for the states other than x_0 (their
    # log r_y is computed as a difference of equal logs, exactly 0): there the
    # error is the function's own, relative to the value r (u - 1)^2 / 2, and
    # a cancellation of u - 1 against log u would show.
    size, x0, xt, t, eps = 4, 1, 0, 0.3, 1e-3
    ratios, rate = _ratios("uniform", x0, xt, t, eps, size, dtype)
    assert ratios[2] == 1 and ratios[3] == 1
    entries = [0.0] + [
        float(ratio.ln()) + math.log1p(u_minus_one) for ratio in ratios[1:]
    ]
    args = _single(entries, x0=x0, xt=xt, t=t, eps=eps, dtype=dtype)
    value = score_entropy_from_log_score(*args)
    (gradient,) = torch.autograd.grad(value.sum(), args[0])
    value = value.detach()

    unit = UNIT[dtype]
    tolerance = 0.0
    with localcontext() as context:
        context.prec = PRECISION
        expected = Decimal(0)
        expected_gradient, gradient_tolerance = [Decimal(0)], [0.0]
        for y in range(1, size):
            log_s = _dec(float(args[0][0, 0, y].detach()))
            u = (log_s - ratios[y].ln()).exp()
            term = rate * ratios[y] * (u - 1 - u.ln())
            expected += term
            expected_gradient.append(rate * ratios[y] * (u - 1))
            # Where r_y != 1, the rounding of log r_y in the dtype is an error
            # of about (4 + |log r_y|) u in log u, which moves the term by
            # |s_y - r_y| and the gradient r (u - 1) by s_y = r u.
            log_r = 0.0 if ratios[y] == 1 else 4 + abs(float(ratios[y].ln()))
            tolerance += 16 * unit * float(term)
            tolerance += 4 * unit * log_r * float(rate * ratios[y] * abs(u - 1))
            gradient_tolerance.append(
                64 * unit * float(abs(expected_gradient[-1]))
                + 4 * unit * log_r * float(rate * ratios[y] * u)
            )
    assert abs(float(value[0]) - float(expected)) <= tolerance
    for y in range(size):
        assert (
            abs(float(gradient[0, 0, y]) - float(expected_gradient[y]))
            <= (gradient_tolerance[y])
        )


def test_the_comparison_near_the_minimum_detects_the_naive_phi() -> None:
    # Negative control: u - 1 - log u evaluated directly in float64 at u - 1 =
    # 1e-6, r = 1, loses about 2 eps / (u - 1) of relative precision, far more
    # than the tolerance above.
    d = 1e-6
    log_u = math.log1p(d)
    naive = math.expm1(log_u) - log_u
    with localcontext() as context:
        context.prec = PRECISION
        exact = float(Decimal(log_u).exp() - 1 - Decimal(log_u))
    assert abs(naive - exact) > 16 * UNIT[F64] * exact


@pytest.mark.parametrize("dtype", [F64, F32])
def test_very_negative_finite_scores_are_not_zero(dtype: torch.dtype) -> None:
    # A finite log-score whose exp underflows: with r > 0 the term is r phi(u)
    # with log u finite, about r (-1 - log u); it is not the +inf of a true 0.
    very_negative = -800.0 if dtype == F64 else -200.0
    size, x0, xt = 3, 1, 0
    args = _single([0.0, very_negative, 0.5], x0=x0, xt=xt, dtype=dtype)
    value = score_entropy_from_log_score(*args)
    (gradient,) = torch.autograd.grad(value.sum(), args[0])
    value = value.detach()
    ratios, rate = _ratios("uniform", x0, xt, 0.3, 1e-3, size)
    with localcontext() as context:
        context.prec = PRECISION
        expected = Decimal(0)
        for y in (1, 2):
            log_s = _dec(float(args[0][0, 0, y].detach()))
            log_u = log_s - ratios[y].ln()
            expected += rate * ratios[y] * (log_u.exp() - 1 - log_u)
    assert torch.isfinite(value).all()
    assert float(value[0]) == pytest.approx(float(expected), rel=64 * UNIT[dtype])
    assert torch.isfinite(gradient).all()
    assert float(gradient[0, 0, 1]) == pytest.approx(
        -float(rate * ratios[1]), rel=64 * UNIT[dtype]
    )


@pytest.mark.parametrize("dtype", [F64, F32])
def test_large_finite_scores_overflow_to_infinity(dtype: torch.dtype) -> None:
    # exp(log s - log r) above the dtype's range: +inf, the overflow of a
    # finite value, which the contract allows.
    big = 800.0 if dtype == F64 else 100.0
    args = _single([0.0, big, 0.0], dtype=dtype)
    value = score_entropy_from_log_score(*args)
    assert torch.isposinf(value).all()


@pytest.mark.parametrize("dtype", [F64, F32])
def test_minus_infinity_is_infinite_where_the_ratio_is_positive(
    dtype: torch.dtype,
) -> None:
    # Uniform: every r_y > 0, so a score of exactly 0 gives +inf.
    args = _single([0.0, -math.inf, 0.0], dtype=dtype)
    assert torch.isposinf(score_entropy_from_log_score(*args)).all()
    # Absorbing at a masked position: r_y = 0 for y != x_0, so a score of
    # exactly 0 there contributes s_y = 0, with a zero gradient; at y = x_0 it
    # is +inf.
    finite = _single(
        [0.3, -math.inf, 0.1, 0.0], prior="absorbing", x0=0, xt=3, dtype=dtype
    )
    value = score_entropy_from_log_score(*finite)
    (gradient,) = torch.autograd.grad(value.sum(), finite[0])
    value = value.detach()
    assert torch.isfinite(value).all()
    assert float(gradient[0, 0, 1]) == 0.0
    assert torch.isfinite(gradient).all()
    infinite = _single(
        [-math.inf, 0.2, 0.1, 0.0], prior="absorbing", x0=0, xt=3, dtype=dtype
    )
    assert torch.isposinf(score_entropy_from_log_score(*infinite)).all()


def test_zero_rate_positions_contribute_zero_and_are_not_read() -> None:
    # Absorbing, unmasked position (pi_{x_t} = 0): value and gradient 0, and
    # its log-score (here NaN) is not read; nor is the diagonal entry.
    log_score = torch.tensor(
        [[[math.nan, math.nan, math.nan, math.nan], [0.2, -0.4, 1.1, math.nan]]],
        dtype=F64,
        requires_grad=True,
    )
    alpha, one_minus_alpha, alpha_prime = _times(1e-3, [0.4])
    x0, xt = torch.tensor([[1, 2]]), torch.tensor([[1, 3]])
    value = score_entropy_from_log_score(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing(F64, 4)
    )
    (gradient,) = torch.autograd.grad(value.sum(), log_score)
    value = value.detach()
    expected, _ = _reference(
        log_score.detach().nan_to_num(0.0),
        x0,
        xt,
        alpha,
        one_minus_alpha,
        alpha_prime,
        "absorbing",
    )
    assert float(value[0]) == pytest.approx(float(expected[0]), rel=1e-13)
    assert bool((gradient[0, 0] == 0).all()) and float(gradient[0, 1, 3]) == 0.0
    assert torch.isfinite(gradient).all()
    # A zero slope alpha' = 0 gives a zero rate everywhere: 0, nothing read.
    zero = score_entropy_from_log_score(
        log_score,
        x0,
        xt,
        alpha,
        one_minus_alpha,
        torch.zeros(1, dtype=F64),
        _absorbing(F64, 4),
    )
    assert float(zero[0].detach()) == 0.0


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_nan_and_plus_infinity_where_read_are_rejected(bad: float) -> None:
    args = _single([0.0, bad, 0.0])
    with pytest.raises(ValueError, match=r"log_score .* \[0, 0, 1\]"):
        score_entropy_from_log_score(*args)


def test_ignored_positions_are_not_read_or_counted() -> None:
    batch = 2
    x0, xt = _pairs("uniform", batch, seed=7)
    log_score = _log_score(batch, seed=8)
    mask = torch.ones(batch, LENGTH, dtype=torch.bool)
    mask[0, 2:] = False
    poisoned = log_score.clone()
    poisoned[0, 2:] = math.nan
    x0_poisoned = x0.clone()
    x0_poisoned[0, 2:] = 99
    alpha, one_minus_alpha, alpha_prime = _times(1e-3, [0.2, 0.7])
    value = score_entropy_from_log_score(
        poisoned,
        x0_poisoned,
        xt,
        alpha,
        one_minus_alpha,
        alpha_prime,
        _uniform(),
        mask,
    )
    expected, budget = _reference(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, "uniform", mask
    )
    assert _within(value, expected, _tolerance(budget, F64))


def test_rejects_impossible_pairs() -> None:
    # Absorbing: x_t neither the mask nor x_0 at a valid position.
    args = list(_single([0.0, 0.1, 0.2, 0.0], prior="absorbing", x0=0, xt=1))
    with pytest.raises(ValueError, match="cannot occur"):
        score_entropy_from_log_score(*args)


def test_checks_the_times_and_the_inputs() -> None:
    log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, log_pi = _single(
        [0.0, 0.1, 0.2]
    )
    one, zero = torch.ones(1, dtype=F64), torch.zeros(1, dtype=F64)
    for a, b in ((one, zero), (zero, one)):
        with pytest.raises(ValueError, match="must be in \\(0, 1\\)"):
            score_entropy_from_log_score(log_score, x0, xt, a, b, alpha_prime, log_pi)
    with pytest.raises(ValueError, match="alpha_prime"):
        score_entropy_from_log_score(
            log_score, x0, xt, alpha, one_minus_alpha, one, log_pi
        )
    with pytest.raises(ValueError, match="same dtype"):
        score_entropy_from_log_score(
            log_score.detach().float(),
            x0,
            xt,
            alpha,
            one_minus_alpha,
            alpha_prime,
            log_pi,
        )
    with pytest.raises(ValueError, match=r"float32 or torch\.float64"):
        score_entropy_from_log_score(
            log_score.detach().half(),
            x0,
            xt,
            alpha,
            one_minus_alpha,
            alpha_prime,
            log_pi.half(),
        )
    with pytest.raises(ValueError, match=r"\[B, L, V\]"):
        score_entropy_from_log_score(
            log_score[..., :2], x0, xt, alpha, one_minus_alpha, alpha_prime, log_pi
        )
    with pytest.raises(TypeError, match=r"torch\.long"):
        score_entropy_from_log_score(
            log_score, x0.float(), xt, alpha, one_minus_alpha, alpha_prime, log_pi
        )
    with pytest.raises(ValueError, match="log_pi"):
        score_entropy_from_log_score(
            log_score,
            x0,
            xt,
            alpha,
            one_minus_alpha,
            alpha_prime,
            torch.tensor([0.0, -1.0, -2.0], dtype=F64),
        )


def test_a_sequence_without_contributing_positions_gives_zero() -> None:
    x0, xt = torch.tensor([[0, 1], [2, 0]]), torch.tensor([[0, 1], [3, 0]])
    log_score = torch.zeros(2, 2, 4, dtype=F64)
    alpha, one_minus_alpha, alpha_prime = _times(1e-3, [0.5, 0.5])
    value = score_entropy_from_log_score(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, _absorbing(F64, 4)
    )
    assert float(value[0]) == 0.0 and float(value[1]) > 0


@pytest.mark.parametrize("dtype", [F64, F32])
def test_the_dtype_is_kept_under_autocast(dtype: torch.dtype) -> None:
    batch = 3
    x0, xt = _pairs("uniform", batch, seed=9)
    log_score = _log_score(batch, seed=10, dtype=dtype)
    alpha, one_minus_alpha, alpha_prime = _times(1e-3, [0.1, 0.5, 1.0], dtype)
    plain = score_entropy_from_log_score(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, _uniform(dtype)
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = score_entropy_from_log_score(
            log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, _uniform(dtype)
        )
    assert cast.dtype == dtype
    assert torch.equal(plain, cast)


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("prior", list(PRIORS))
def test_gradients_are_finite_on_the_support_of_the_time(
    prior: str, dtype: torch.dtype
) -> None:
    batch = len(TIMES)
    x0, xt = _pairs(prior, batch, seed=11)
    log_score = _log_score(batch, seed=12, dtype=dtype).requires_grad_(True)
    alpha, one_minus_alpha, alpha_prime = _times(1e-3, TIMES, dtype)
    value = score_entropy_from_log_score(
        log_score, x0, xt, alpha, one_minus_alpha, alpha_prime, PRIORS[prior](dtype)
    )
    (gradient,) = torch.autograd.grad(value.sum(), log_score)
    assert torch.isfinite(value).all()
    assert torch.isfinite(gradient).all()
