"""The full continuous-time bound of score entropy under the exact posterior.

The bound (``docs/discrete-diffusion.md``, 6.1) of a clean sequence ``x_0`` is
the diffusion term plus the prior term,

    B(x_0) = int_0^1 E_{x_t ~ q(. | x_0)} [sum over positions l_SE] dt
             + KL(q(x_1 | x_0) || pi^L).

Relation tested (derived in the note, 6.7). If the prediction is the exact
per-position posterior ``q(x_0^i | x_t)`` of the data distribution ``p_0``,
the score (S) of the note, 6.4, is the exact ratio, the model's reverse
process is the exact time reversal, and the bound is the KL between the
forward path measure given ``x_0`` and the model's path measure. Averaged over
``p_0`` it is

    E_{p_0}[B(x_0)] = H(p_0) + KL(p_1 || pi^L),

``H(p_0)`` the entropy of the data and ``p_1`` the marginal at ``t = 1``. The
gap ``KL(p_1 || pi^L)`` is 0 when ``alpha_1 = 0`` (``eps = 0``); under
uniform diffusion with ``eps > 0`` it is positive unless ``p_0`` is uniform
(then ``p_1 = pi^L`` and it is 0). In terms of the diffusion term
alone: ``E_{p_0}[int_0^1 ...] = H(x_0 | x_1)`` and, for any ``t``, ``int_t^1
f = H(x_0 | x_1) - H(x_0 | x_t)`` with ``f(t)`` the expected integrand, so
``f(t) = d/dt H(x_0 | x_t)``. Absorbing diffusion needs ``eps = 0``: with
``eps > 0`` the prior term of the all-mask prior is infinite.

Taken from the library: the integrand, ``score_entropy`` (the score derived
from the prediction, the weight, the bracket with ``K``) with the schedule's
``alpha``, ``one_minus_alpha`` and ``alpha_prime``; the prior term,
``prior_kl``; and the prior ``pi`` from the process's ``prior_log_probs``.
Computed independently here, by enumeration over all ``x_0`` and ``x_t`` in
float64 from the marginal (M) with ``alpha_t = 1 - (1 - eps) t`` and ``1 -
alpha_t = (1 - eps) t``: the exact posterior used as the prediction, the
weights ``p_0(x_0) q(x_t | x_0)`` of the expectation, ``H(p_0)``,
``KL(p_1 || pi^L)`` and ``H(x_0 | x_t)``.

Quadrature. The time integral is taken by Gauss-Legendre with ``NODES`` nodes
in ``u`` after the substitution ``t = u^POWER``; no time is random. Endpoint
behaviour (the note, 6.7): ``f(t) = a(t) + b(t) log t`` with ``a`` and ``b``
analytic on a neighbourhood of ``[0, 1]``. Under absorbing diffusion ``b = 0``
and ``f`` is a polynomial of degree ``L - 1``, so the rule is exact (the
integrand in ``u`` has degree ``POWER L - 1 <= 2 NODES - 1``). Under uniform
diffusion ``b(0) != 0`` in general (a pair of data sequences one substitution
apart makes the posterior entropy ``~ t log(1/t)``), so ``f ~ log(1/t)`` at
``t = 0``: integrable, but Gauss-Legendre on ``t`` converges only like
``NODES^-2``. In ``u`` the singular part is ``u^(POWER - 1) log u``, for which
the error falls like ``NODES^(-2 POWER)``. ``t = 1`` is not singular (``f`` is
analytic there; ``alpha_1 = 0`` with ``eps = 0`` is handled by the library's
limit, and no node is at ``t = 1``).

Tolerance. ``|computed - expected| <= |E_N| + R``, where ``E_N`` is the
quadrature error of the same rule on the exact integrand, computed rather
than bounded: ``E_N = H(x_0 | x_1) - Q[f]`` with ``f = d/dt H(x_0 | x_t)``
obtained from the enumerated entropy by automatic differentiation (exact to
rounding, independent of the library). ``R`` is a rounding budget for float64
with unit roundoff ``u``: ``(N + C) u`` times the sum of the magnitudes of the
summed terms on each side (``N`` terms summed, worst-case recursive summation,
plus ``C = 64`` roundings for each term), plus the first-order effect of the
rounding of the prediction, ``sum |d l_SE / d log p| (2 S + 16 + |log p|) u``
with ``S`` the number of data sequences (each posterior entry is a ratio of
sums of at most ``S`` products of ``L`` factors). The test also requires the
tolerance to be small (``MAX_TOLERANCE``), so that a rule that does not
resolve the integrand cannot pass by inflating ``E_N``.
"""

import functools
import math

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from dlmkit.functional.interpolating import prior_kl, score_entropy
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

F64 = torch.float64
UNIT = 2.0**-53
LENGTH = 3
DATA_VOCAB = 3  # clean tokens 0, 1, 2; under absorbing diffusion the mask is 3
NODES = 64
POWER = 4
PER_TERM_ROUNDINGS = 64
# The guard keeps the tolerance below this, so that the comparison detects
# any error that moves the quadrature sum at these nodes, plus the prior
# term, by more than 1e-9. It does not cover errors confined between the
# nodes or errors that cancel in the sum. The budget is between 2e-11 and
# 6e-11 here.
MAX_TOLERANCE = 1e-9

CASES = {
    "absorbing, eps = 0": ("absorbing", 0.0),
    "uniform, eps = 0": ("uniform", 0.0),
    "uniform, eps = 0.25": ("uniform", 0.25),
}


def _data() -> Tensor:
    """``p_0`` over the ``3^3`` clean sequences: dependent positions, some zeros."""
    generator = torch.Generator().manual_seed(0)
    probs = torch.rand(DATA_VOCAB**LENGTH, generator=generator, dtype=F64)
    probs[[3, 11, 20]] = 0.0
    return probs / probs.sum()


def _gauss_legendre(n: int) -> tuple[Tensor, Tensor]:
    """Nodes and weights of the ``n``-point Gauss-Legendre rule on ``[0, 1]``.

    Newton's method on the Legendre recurrence, from the usual initial guess.
    """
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


class _Problem:
    """Enumeration of one case: the data, the states and the exact quantities."""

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
        self.probs = _data()
        self.clean = torch.cartesian_prod(*[torch.arange(DATA_VOCAB)] * LENGTH)
        self.noisy = torch.cartesian_prod(*[torch.arange(size)] * LENGTH)
        # The pairs (x_0, x_t) with p_0(x_0) q(x_t | x_0) > 0; the same for
        # every 0 < t < 1 (q > 0 everywhere under uniform diffusion; x_t^i in
        # {x_0^i, mask} under absorbing diffusion).
        per_position = torch.eye(DATA_VOCAB, size, dtype=torch.bool) | (self.pi > 0)
        possible = per_position[self.clean[:, None, :], self.noisy[None, :, :]].all(-1)
        self.pairs = (possible & (self.probs > 0)[:, None]).nonzero()  # [P, 2]

    def likelihood(self, t: Tensor) -> Tensor:
        """``q(x_t = n | x_0 = s)``, ``[K, S, N]`` for times ``[K]``, from (M)."""
        one_minus_alpha = (1 - self.eps) * t
        alpha = 1 - one_minus_alpha
        eye = torch.eye(DATA_VOCAB, self.size, dtype=F64)
        per_position = (
            alpha[:, None, None] * eye + one_minus_alpha[:, None, None] * self.pi
        )  # [K, V_clean, V]
        factors = per_position[:, self.clean[:, None, :], self.noisy[None, :, :]]
        return factors.prod(-1)

    def joint(self, t: Tensor) -> Tensor:
        """``p_0(x_0) q(x_t | x_0)``, ``[K, S, N]``."""
        return self.probs[:, None] * self.likelihood(t)

    def conditional_entropy(self, t: Tensor) -> Tensor:
        """``H(x_0 | x_t)``, ``[K]``."""
        joint = self.joint(t)
        source, target = self.pairs[:, 0], self.pairs[:, 1]
        values = joint[:, source, target]  # [K, P], positive for 0 < t < 1
        marginal = joint.sum(1)[:, target]  # [K, P]
        # At t = 1 with alpha_1 = 0 the pairs with an unmasked x_t have
        # probability 0 under absorbing diffusion and contribute 0.
        positive = values > 0
        ratio = torch.where(positive, values, 1.0) / torch.where(
            positive, marginal, 1.0
        )
        return -torch.where(positive, values * ratio.log(), 0.0).sum(-1)

    def posterior_log_probs(self, t: Tensor) -> Tensor:
        """``log q(x_0^i = v | x_t)`` at each pair's ``x_t``, ``[K, P, L, V]``."""
        joint = self.joint(t)
        one_hot = F.one_hot(self.clean, self.size).to(F64)  # [S, L, V]
        target = self.pairs[:, 1]
        numerator = torch.einsum("ksn,slv->knlv", joint[:, :, target], one_hot)
        return (numerator / joint.sum(1)[:, target][:, :, None, None]).log()

    def entropy(self) -> float:
        positive = self.probs[self.probs > 0]
        return float(-(positive * positive.log()).sum())

    def gap(self) -> float:
        """``KL(p_1 || pi^L)``."""
        p_1 = self.joint(torch.ones(1, dtype=F64))[0].sum(0)  # [N]
        pi_l = self.pi[self.noisy].prod(-1)
        positive = p_1 > 0
        return float((p_1[positive] * (p_1[positive] / pi_l[positive]).log()).sum())


@functools.cache
def _problem(case: str) -> _Problem:
    return _Problem(*CASES[case])


def _integrand(problem: _Problem, t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The library's expected integrand at times ``[K]``, with rounding terms.

    Returns ``f``, the sum of the magnitudes of its terms (``f`` itself up to
    rounding, since every term is at least 0) and the first-order effect of
    the rounding of the prediction, each ``[K]``.
    """
    count = t.shape[0]
    pairs = problem.pairs
    x0 = problem.clean[pairs[:, 0]].repeat(count, 1)
    xt = problem.noisy[pairs[:, 1]].repeat(count, 1)
    log_probs = problem.posterior_log_probs(t).reshape(-1, LENGTH, problem.size)
    log_probs.requires_grad_(True)
    times = t.repeat_interleave(len(pairs))
    schedule = problem.schedule
    values = score_entropy(
        log_probs,
        x0,
        xt,
        schedule.alpha(times),
        schedule.one_minus_alpha(times),
        schedule.alpha_prime(times),
        problem.log_pi,
    )
    (gradient,) = torch.autograd.grad(values.sum(), log_probs)
    weights = problem.joint(t)[:, pairs[:, 0], pairs[:, 1]].reshape(-1)
    values = values.detach()
    finite = torch.isfinite(log_probs.detach())
    size_log = torch.where(finite, log_probs.detach().abs(), 0.0)
    input_error = (2 * len(problem.clean) + 16 + size_log) * UNIT
    propagated = torch.where(finite, gradient.abs() * input_error, 0.0).sum((-1, -2))
    f = (weights * values).reshape(count, -1).sum(-1)
    magnitude = (weights * values.abs()).reshape(count, -1).sum(-1)
    effect = (weights * propagated).reshape(count, -1).sum(-1)
    return f, magnitude, effect


@pytest.mark.parametrize("case", list(CASES))
def test_full_bound_under_the_exact_posterior_is_entropy_plus_prior_gap(
    case: str,
) -> None:
    problem = _problem(case)
    nodes, node_weights = _gauss_legendre(NODES)
    t = nodes**POWER
    weights = node_weights * POWER * nodes ** (POWER - 1)  # dt = POWER u^(POWER-1) du

    f, magnitude, effect = _integrand(problem, t)
    diffusion = float((weights * f).sum())
    one = torch.ones(len(problem.clean), dtype=F64)
    prior_terms = prior_kl(
        problem.clean,
        problem.schedule.alpha(one),
        problem.schedule.one_minus_alpha(one),
        problem.log_pi,
    )
    prior = float((problem.probs * prior_terms).sum())
    entropy, gap = problem.entropy(), problem.gap()
    computed = diffusion + prior
    expected = entropy + gap

    # The quadrature error of the same rule on the exact integrand d/dt H(x_0 | x_t).
    times = t.clone().requires_grad_(True)
    (exact_f,) = torch.autograd.grad(problem.conditional_entropy(times).sum(), times)
    exact_integral = float(problem.conditional_entropy(torch.ones(1, dtype=F64))[0])
    quadrature_error = exact_integral - float((weights * exact_f).sum())

    terms = NODES * len(problem.pairs) + len(problem.clean)
    library_side = float((weights * magnitude).sum()) + prior
    reference_side = float((weights * exact_f.abs()).sum()) + exact_integral
    reference_side += entropy + gap
    rounding = (terms + PER_TERM_ROUNDINGS) * UNIT * (library_side + reference_side)
    rounding += float((weights * effect).sum())
    tolerance = abs(quadrature_error) + rounding

    assert tolerance < MAX_TOLERANCE
    assert abs(computed - expected) <= tolerance, (
        f"bound {computed!r}, H(p_0) + KL(p_1 || pi^L) = {expected!r}, "
        f"difference {computed - expected:.3e}, tolerance {tolerance:.3e}"
    )


def test_the_cases_cover_a_positive_prior_term_and_gap() -> None:
    # Under uniform diffusion with eps > 0 the prior term and the gap are not
    # 0, so the comparison above covers both; with eps = 0 both are 0.
    uniform = _problem("uniform, eps = 0.25")
    assert uniform.gap() > 1e-3
    one = torch.ones(len(uniform.clean), dtype=F64)
    prior = prior_kl(
        uniform.clean,
        uniform.schedule.alpha(one),
        uniform.schedule.one_minus_alpha(one),
        uniform.log_pi,
    )
    assert float((uniform.probs * prior).sum()) > 0.1
    for case in ("absorbing, eps = 0", "uniform, eps = 0"):
        assert _problem(case).gap() == pytest.approx(0.0, abs=1e-15)
