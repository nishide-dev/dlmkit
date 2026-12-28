"""The masked-diffusion likelihood bound when ``alpha(1) > 0``: the bound
conditioned on the all-mask end, checked by exact enumeration of finite-grid
chains, its continuous limit, the estimator's draws and convergence, the
unchanged ``alpha(1) = 0`` path, and the numerical edge cases.

The model the bound is for starts from all masks at ``t = 1`` and reveals
positions with the ancestral step of its schedule, the network reading the
model's own time. For a grid ``1 = s_T > ... > s_0 = 0`` that is the chain
of ``MaskedAncestralSampler`` (without an argmax final step); its continuous
limit is the target of the estimator."""

import itertools
import json
import math
from collections.abc import Callable
from typing import Any, Literal

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import MaskedLikelihoodBound, evaluate_bound
from dlmkit.evaluation.metrics.likelihood import (
    _check_masked_bound,
    _masked_diffusion_nelbo,
    stratified_times,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.masked import unmask_probability
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    bd3lm_method,
    mdlm_method,
    sedd_method,
    sedd_uniform_method,
)
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import MDLMObjective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.schedules import InterpolatingSchedule, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

MASK = 2  # clean tokens 0 and 1


class _Provides(Parameterization):
    """Declares the log-probabilities that the stand-in models predict
    themselves (they never call it)."""

    provides = ("log_probs",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        raise AssertionError("the stand-in model predicts without it")


@register("test_conditioned_likelihood_shifted_sine")
class ShiftedSine(InterpolatingSchedule):
    """``alpha(t) = a1 + (1 - a1)(1 - sin(pi t / 2))``: ``alpha(0) = 1``,
    ``alpha(1) = a1``, with ``1 - alpha(t) = (1 - a1) sin(pi t / 2)`` in
    closed form."""

    def __init__(self, alpha_one: float) -> None:
        super().__init__()
        self.alpha_one = alpha_one

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - self.one_minus_alpha(t)

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -(1 - self.alpha_one) * math.pi / 2 * torch.cos(math.pi / 2 * t)

    def one_minus_alpha(self, t: Tensor) -> Tensor:
        return (1 - self.alpha_one) * torch.sin(math.pi / 2 * t)


class Quadratic(InterpolatingSchedule):
    """``alpha(t) = 1 - t + a1 t^2`` (decreasing for ``a1 <= 1/2``), with
    ``1 - alpha(t) = t (1 - a1 t)``: unlike the two above, its conditioned
    schedule ``(alpha - a1) / (1 - a1)`` depends on ``a1``."""

    def __init__(self, alpha_one: float) -> None:
        super().__init__()
        self.alpha_one = alpha_one

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - self.one_minus_alpha(t)

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -(1 - 2 * self.alpha_one * t)

    def one_minus_alpha(self, t: Tensor) -> Tensor:
        return t * (1 - self.alpha_one * t)


class Plateau(InterpolatingSchedule):
    """``alpha = 1`` on ``[0, t0]``, then linear down to ``alpha(1) = a1``:
    nothing is masked near ``t = 0``, where ``alpha' = 0``."""

    def __init__(self, alpha_one: float, t0: float = 0.25) -> None:
        super().__init__()
        self.alpha_one = alpha_one
        self.t0 = t0

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - self.one_minus_alpha(t)

    def alpha_prime(self, t: Tensor) -> Tensor:
        slope = -(1 - self.alpha_one) / (1 - self.t0)
        return torch.where(t > self.t0, slope, 0.0).to(t.dtype)

    def one_minus_alpha(self, t: Tensor) -> Tensor:
        return (1 - self.alpha_one) * ((t - self.t0) / (1 - self.t0)).clamp(min=0)


class TimedPosterior:
    """A float64 predictor over the clean tokens 0 and 1 that reads the time
    and the visible tokens: the logit of token ``v`` at position ``i`` is
    ``theta[i][v] + gamma * (visible positions holding v) + beta * t * [v = 1]``.
    The mask gets probability 0 unless ``mask_logit`` is set."""

    THETA = ((0.3, -0.2), (-0.5, 0.4), (0.1, 0.0), (0.2, -0.3))

    def __init__(
        self,
        schedule: InterpolatingSchedule | None = None,
        *,
        beta: float = 1.7,
        gamma: float = 0.9,
        mask_logit: float | None = None,
    ) -> None:
        self.process = MaskedDiffusion(
            LogLinearInterpolatingSchedule(eps=0.0) if schedule is None else schedule,
            MASK,
        )
        self.parameterization = _Provides()
        self.representation = None
        self.beta = beta
        self.gamma = gamma
        self.mask_logit = mask_logit

    def predict(self, state: DiffusionState) -> Prediction:
        x = state.x
        t = state.t.to(torch.float64).reshape(-1)
        batch, length = x.shape
        theta = torch.tensor(self.THETA, dtype=torch.float64)[:length]
        visible = torch.stack([(x == v) for v in (0, 1)], dim=-1).to(torch.float64)
        counts = visible.sum(dim=1, keepdim=True) - visible
        logits = torch.full((batch, length, 3), -math.inf, dtype=torch.float64)
        logits[..., :2] = theta[None] + self.gamma * counts
        logits[..., 1] += self.beta * t[:, None]
        if self.mask_logit is not None:
            logits[..., MASK] = self.mask_logit
        return Prediction(log_probs=logits.log_softmax(dim=-1))


class PairsInTime:
    """Data ``(0, 0)`` and ``(1, 1)``: a token is known once the other one is
    visible, and with both masked each is 1 with probability
    ``sigmoid(a + b t)``. A single masked token then costs nothing, which
    keeps the second moment of the estimator finite."""

    def __init__(
        self, schedule: InterpolatingSchedule, a: float = -0.4, b: float = 2.0
    ):
        self.process = MaskedDiffusion(schedule, MASK)
        self.parameterization = _Provides()
        self.representation = None
        self.a = a
        self.b = b

    def p_one(self, t: Tensor) -> Tensor:
        return torch.sigmoid(self.a + self.b * t.to(torch.float64))

    def predict(self, state: DiffusionState) -> Prediction:
        x = state.x
        t = state.t.reshape(-1)
        out = torch.full((*x.shape, 3), -math.inf, dtype=torch.float64)
        p1 = self.p_one(t)
        for i in range(2):
            other = x[:, 1 - i]
            seen = other != MASK
            rows = torch.nonzero(seen).flatten()
            out[rows, i, other[seen]] = 0.0
            out[~seen, i, 0] = torch.log1p(-p1[~seen])
            out[~seen, i, 1] = torch.log(p1[~seen])
        return Prediction(log_probs=out)


def _log_linear(alpha_one: float) -> InterpolatingSchedule:
    return LogLinearInterpolatingSchedule(eps=alpha_one)


SCHEDULES: dict[str, Callable[[float], InterpolatingSchedule]] = {
    "log_linear": _log_linear,
    "quadratic": Quadratic,
    "shifted_sine": ShiftedSine,
}


def _f64(schedule: InterpolatingSchedule, name: str, s: float) -> float:
    return float(getattr(schedule, name)(torch.tensor([s], dtype=torch.float64))[0])


# --- exact enumeration of the finite-grid chains --------------------------------------


def _chain(
    model: Any,
    x0: tuple[int, int],
    grid: list[float],
    alpha_one: float,
) -> dict[str, float]:
    """Exact quantities of the ``T``-step chain on ``grid`` (ascending,
    ``s_0 = 0 < ... < s_T = 1``), for two positions, by enumerating the step
    ``r_i`` at which each position is revealed (step ``j`` goes from ``s_j``
    to ``s_{j-1}``; ``r_i = T + 1`` means already clean at ``s_T``):

    - ``nll``: ``-log p(x0)`` of the model's chain, which starts from all
      masks at ``s_T = 1``; at step ``j`` each masked position is revealed
      with ``u_j = (alpha(s_{j-1}) - alpha(s_j)) / (1 - alpha(s_j))`` and takes
      a token from the network's prediction at ``(x_{s_j}, s_j)``.
    - ``conditioned``: ``-E_q~[log p(path) - log q~(path)]`` with ``q~`` the
      forward process conditioned on all masks at ``t = 1`` (each position
      masked at ``s`` with probability ``m(s) = (1 - alpha(s)) / (1 -
      alpha(1))``, absorbing): the discrete NELBO, with no prior term since
      both start from all masks.
    - ``no_prior``: ``-E_q[log p(path | x_T) - log q(path | x_T)]`` under the
      unconditioned forward process (``r_i = T + 1`` with probability
      ``alpha(1)``): the diffusion terms of the standard bound without its
      prior term ``KL(q(x_1 | x_0) || all masks)``, which is infinite for
      ``alpha(1) > 0``.

    Each path's probability under the model and under ``q``, ``q~`` is
    computed from these definitions, step by step, in float64."""
    schedule = model.process.schedule
    steps = len(grid) - 1
    alpha = [_f64(schedule, "alpha", s) for s in grid]
    rest = [_f64(schedule, "one_minus_alpha", s) for s in grid]
    rest_one = rest[-1]
    # The network's log-probabilities of x0 at each step j and set of masked
    # positions (the others show x0).
    log_p: dict[tuple[int, frozenset], list[float]] = {}
    for j in range(1, steps + 1):
        for masked in (frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1})):
            x = torch.tensor([[MASK if i in masked else x0[i] for i in range(2)]])
            state = DiffusionState(x=x, t=torch.tensor([grid[j]], dtype=torch.float64))
            log_probs = model.predict(state).log_probs
            log_p[j, masked] = [float(log_probs[0, i, x0[i]]) for i in range(2)]
    u = [
        math.nan
        if j == 0
        else float(
            unmask_probability(
                torch.tensor(alpha[j - 1], dtype=torch.float64),
                torch.tensor(alpha[j], dtype=torch.float64),
            )
        )
        for j in range(steps + 1)
    ]

    def log_model(r: tuple[int, ...]) -> float:
        total = 0.0
        for j in range(steps, 0, -1):
            masked = frozenset(i for i in range(2) if r[i] <= j)
            for i in masked:
                if r[i] == j:
                    total += math.log(u[j]) + log_p[j, masked][i]
                else:
                    total += math.log1p(-u[j])
        return total

    def q_reveal(j: int, conditioned: bool) -> float:
        """Probability that a position is revealed at step j (masked at s_j,
        clean at s_{j-1}); j = T + 1: clean at s_T."""
        scale = rest_one if conditioned else 1.0
        if j == steps + 1:
            return 0.0 if conditioned else 1.0 - rest_one
        return (rest[j] - rest[j - 1]) / scale

    nll_terms, conditioned, no_prior = [], 0.0, 0.0
    for r in itertools.product(range(1, steps + 2), repeat=2):
        q_tilde = q_reveal(r[0], True) * q_reveal(r[1], True)
        q = q_reveal(r[0], False) * q_reveal(r[1], False)
        if q_tilde == 0.0 and q == 0.0:
            continue
        log_p_path = log_model(r)
        if max(r) <= steps:
            nll_terms.append(log_p_path)
        if q_tilde > 0.0:
            conditioned -= q_tilde * (log_p_path - math.log(q_tilde))
        if q > 0.0:
            # log q(path | x_T): the path's probability over that of its x_T.
            log_q_end = sum(
                math.log(1.0 - rest_one if r[i] == steps + 1 else rest_one)
                for i in range(2)
            )
            no_prior -= q * (log_p_path - (math.log(q) - log_q_end))
    nll = -float(torch.tensor(nll_terms, dtype=torch.float64).logsumexp(0))
    return {"nll": nll, "conditioned": conditioned, "no_prior": no_prior}


def _uniform(steps: int) -> list[float]:
    return [j / steps for j in range(steps + 1)]


GRIDS = {
    "one_step": _uniform(1),
    "four_steps": _uniform(4),
    "sixty_four_steps": _uniform(64),
    "uneven": [0.0, 0.01, 0.05, 0.2, 0.5, 0.9, 1.0],
}
SEQUENCES = [(0, 0), (0, 1), (1, 0), (1, 1)]


@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
@pytest.mark.parametrize("grid", sorted(GRIDS))
@pytest.mark.parametrize("alpha_one", [0.0, 1e-3, 0.3])
def test_the_conditioned_discrete_bound_is_above_the_grids_own_likelihood(
    schedule: str, grid: str, alpha_one: float
) -> None:
    model = TimedPosterior(SCHEDULES[schedule](alpha_one))
    for x0 in SEQUENCES:
        chain = _chain(model, x0, GRIDS[grid], alpha_one)
        assert math.isfinite(chain["conditioned"])
        assert chain["conditioned"] >= chain["nll"] - 1e-12


@pytest.mark.parametrize("grid", sorted(GRIDS))
def test_the_log_linear_chain_and_its_bound_do_not_depend_on_eps(grid: str) -> None:
    # alpha~(t) = 1 - t whatever eps: the chain from all masks and the
    # conditioned process are those of eps = 0.
    for x0 in SEQUENCES:
        reference = _chain(TimedPosterior(_log_linear(0.0)), x0, GRIDS[grid], 0.0)
        for eps in (1e-3, 0.3):
            chain = _chain(TimedPosterior(_log_linear(eps)), x0, GRIDS[grid], eps)
            assert chain["nll"] == pytest.approx(reference["nll"], rel=1e-12)
            assert chain["conditioned"] == pytest.approx(
                reference["conditioned"], rel=1e-12
            )


def test_dropping_the_prior_term_leaves_a_sum_below_the_likelihood() -> None:
    # Why the estimator does not just drop the infinite prior term: the
    # remaining sum under q is not a bound. With alpha(1) = 0.3, 64 steps
    # and x0 = (0, 1) it is below the chain's exact negative log-likelihood;
    # the conditioned bound is above it.
    model = TimedPosterior(_log_linear(0.3))
    chain = _chain(model, (0, 1), _uniform(64), 0.3)
    assert chain["no_prior"] < chain["nll"] - 0.2
    assert chain["conditioned"] > chain["nll"]
    # With alpha(1) = 0 the two sums are the same quantity.
    zero = _chain(TimedPosterior(_log_linear(0.0)), (0, 1), _uniform(64), 0.0)
    assert zero["no_prior"] == pytest.approx(zero["conditioned"], rel=1e-12)


def _continuous(model: Any, x0: tuple[int, ...], points: int = 4096) -> float:
    """The continuous-time conditioned bound of ``x0`` (every position a
    target) by composite Simpson quadrature in float64:

        int_0^1 sum_{M non-empty} (-alpha'(t) / (1 - alpha(1)))
            m(t)^(|M| - 1) (1 - m(t))^(n - |M|) c_M(t) dt,

    where ``m = (1 - alpha) / (1 - alpha(1))`` and ``c_M(t)`` is the sum over
    ``M`` of ``-log p(x0^i | x0 with M masked, t)``: the weight
    ``-alpha' / (1 - alpha)`` times ``P(M masked) = m^|M| (1 - m)^(n - |M|)``,
    with one factor ``m`` cancelled, so the integrand is finite at 0."""
    schedule = model.process.schedule
    t = torch.linspace(0.0, 1.0, points + 1, dtype=torch.float64)
    rest_one = _f64(schedule, "one_minus_alpha", 1.0)
    m = schedule.one_minus_alpha(t) / rest_one
    rate = -schedule.alpha_prime(t) / rest_one
    n = len(x0)
    integrand = torch.zeros_like(t)
    for size in range(1, n + 1):
        for masked in itertools.combinations(range(n), size):
            x = torch.tensor([[MASK if i in masked else v for i, v in enumerate(x0)]])
            log_probs = model.predict(
                DiffusionState(x=x.expand(len(t), n), t=t)
            ).log_probs
            cost = -sum(log_probs[:, i, x0[i]] for i in masked)
            integrand += rate * m ** (size - 1) * (1 - m) ** (n - size) * cost
    weights = torch.ones_like(t)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    return float((integrand * weights).sum() / (3 * points))


@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
@pytest.mark.parametrize("alpha_one", [0.0, 0.3])
def test_the_discrete_bound_converges_to_the_continuous_integral(
    schedule: str, alpha_one: float
) -> None:
    # The estimator's target is the limit of the grids' conditioned bounds.
    # The network is read at the start of each step, a first-order rule: the
    # error halves (measured: by a factor 1.85 to 2.02) with each doubling of
    # the steps from 16 to 64, and is below 1.5% of the bound at 64 steps
    # (measured: 0.04% to 1.23%).
    model = TimedPosterior(SCHEDULES[schedule](alpha_one))
    for x0 in ((0, 1), (0, 0)):
        exact = _continuous(model, x0)
        assert _continuous(model, x0, points=2048) == pytest.approx(exact, rel=1e-10)
        errors = [
            abs(_chain(model, x0, _uniform(steps), alpha_one)["conditioned"] - exact)
            for steps in (16, 32, 64)
        ]
        for coarse, fine in itertools.pairwise(errors):
            assert 1.7 < coarse / fine < 2.3
        assert errors[-1] < 0.015 * exact


# --- the estimator --------------------------------------------------------------------


def _replay_conditioned(
    model: Any,
    x0: Tensor,
    *,
    num_time_samples: int,
    num_replicates: int,
    seed: int,
) -> Tensor:
    """The estimator's draws replayed by hand with the conditioned masking:
    the same generator calls in the documented order (the ``[K, B]``
    float64 offsets, then one float32 uniform per position and stratum), a
    position masked unless its uniform is below ``1 - m(t)``, with ``m(t) =
    (1 - alpha(t)) / (1 - alpha(1))`` from the definition in float64, and
    each draw's integrand ``w(t) sum_{masked} -log p`` read from a fresh
    prediction of the masked row alone."""
    schedule = model.process.schedule
    rest_one = _f64(schedule, "one_minus_alpha", 1.0)
    generator = torch.Generator().manual_seed(seed)
    values = torch.zeros(num_replicates, len(x0), dtype=torch.float64)
    for r in range(num_replicates):
        offsets = torch.rand(
            num_time_samples, len(x0), dtype=torch.float64, generator=generator
        )
        for k in range(num_time_samples):
            t = stratified_times(offsets[k], k, num_time_samples, 0.0)
            t64 = t.to(torch.float64)
            m = (schedule.one_minus_alpha(t64) / rest_one).to(torch.float32)
            u = torch.rand(x0.shape, generator=generator)
            xt = torch.where(u < (1 - m)[:, None], x0, MASK)
            weight = -schedule.alpha_prime(t64) / schedule.one_minus_alpha(t64)
            for b in range(len(x0)):
                state = DiffusionState(x=xt[b : b + 1], t=t[b : b + 1])
                log_probs = model.predict(state).log_probs[0]
                cost = sum(
                    -float(log_probs[i, x0[b, i]])
                    for i in range(x0.shape[1])
                    if int(xt[b, i]) == MASK
                )
                if cost:
                    values[r, b] += float(weight[b].float()) * cost / num_time_samples
    return values


@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
def test_the_estimators_draws_are_the_conditioned_integrand(schedule: str) -> None:
    model = TimedPosterior(SCHEDULES[schedule](0.3))
    x0 = torch.tensor([[0, 1, 1, 0], [1, 1, 0, 1], [0, 0, 1, 1]])
    bound = _masked_diffusion_nelbo(
        model,
        x0,
        num_time_samples=5,
        num_replicates=3,
        generator=torch.Generator().manual_seed(21),
    )
    expected = _replay_conditioned(
        model, x0, num_time_samples=5, num_replicates=3, seed=21
    )
    torch.testing.assert_close(bound.sequence_nll, expected, rtol=1e-12, atol=0.0)
    assert bound.alpha_one == pytest.approx(0.3, rel=1e-15)


def _pairs_exact_and_second_moment(model: PairsInTime) -> tuple[float, float]:
    """The bound per token over ``(0, 0)`` and ``(1, 1)`` in equal numbers,
    and the larger of the two sequences' second moments of one draw, by
    Simpson quadrature. A draw of sequence ``(v, v)`` at time ``t`` is
    ``w(t) c_v(t)`` when both are masked (probability ``m(t)^2``) and 0
    otherwise, ``c_v = -2 log p(v | t)``, so its mean is ``int (-alpha' / (1 -
    alpha(1))) m c_v dt`` and its second moment ``int (alpha' / (1 -
    alpha(1)))^2 c_v^2 dt``, finite."""
    schedule = model.process.schedule
    points = 4096
    t = torch.linspace(0.0, 1.0, points + 1, dtype=torch.float64)
    rest_one = _f64(schedule, "one_minus_alpha", 1.0)
    m = schedule.one_minus_alpha(t) / rest_one
    rate = -schedule.alpha_prime(t) / rest_one
    p1 = model.p_one(t)
    weights = torch.ones_like(t)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0

    def simpson(values: Tensor) -> float:
        return float((values * weights).sum() / (3 * points))

    costs = [-2 * torch.log1p(-p1), -2 * torch.log(p1)]
    means = [simpson(rate * m * c) for c in costs]
    moments = [simpson(rate**2 * c**2) for c in costs]
    return sum(means) / 4, max(moments)


@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
@pytest.mark.parametrize("alpha_one", [1e-3, 0.3])
def test_the_estimator_converges_to_the_continuous_integral(
    schedule: str, alpha_one: float
) -> None:
    # One draw per stratum: the variance of a sequence's stratified mean is at
    # most E[v^2] / K; the per-token estimate averages B sequences of two
    # tokens and R replicates, Var <= E[v^2] / (4 K B R), and by Chebyshev's
    # inequality the error exceeds sqrt(Var / delta) with probability at most
    # delta = 1e-3.
    model = PairsInTime(SCHEDULES[schedule](alpha_one))
    exact, moment = _pairs_exact_and_second_moment(model)
    k, batch, replicates = 128, 32768, 4
    tolerance = math.sqrt(moment / (4 * k * batch * replicates) / 1e-3)
    x0 = torch.tensor([[0, 0], [1, 1]]).repeat(batch // 2, 1)
    bound = _masked_diffusion_nelbo(
        model,
        x0,
        num_time_samples=k,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(0),
    )
    assert abs(bound.nelbo - exact) < tolerance
    assert tolerance < 0.025 * exact


def test_a_plateau_at_one_near_t_0_is_finite_and_converges() -> None:
    # Nothing is masked on the plateau (alpha' = 0 and 1 - alpha = 0 there):
    # the integrand is 0, not 0 / 0. For a network that does not read the
    # time, substituting m = (1 - alpha) / (1 - alpha(1)) gives the Beta
    # integral of the bound under any schedule: log 2 per sequence for
    # PairsInTime with b = 0 and p(1) = 1/2 (c = 2 log 2, int_0^1 m dm = 1/2),
    # log 2 / 2 per token. Its draws have E[v^2] = c^2 / (1 - t0).
    model = PairsInTime(Plateau(0.3), a=0.0, b=0.0)
    k, batch, replicates = 64, 8192, 4
    c = 2 * math.log(2)
    tolerance = math.sqrt(c**2 / 0.75 / (4 * k * batch * replicates) / 1e-3)
    x0 = torch.tensor([[0, 0], [1, 1]]).repeat(batch // 2, 1)
    bound = _masked_diffusion_nelbo(
        model,
        x0,
        num_time_samples=k,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(1),
    )
    assert bool(torch.isfinite(bound.sequence_nll).all())
    assert abs(bound.nelbo - math.log(2) / 2) < tolerance
    # The plateau with alpha(1) = 0 goes through the unconditioned path.
    zero = _masked_diffusion_nelbo(
        PairsInTime(Plateau(0.0), a=0.0, b=0.0),
        x0[:512],
        num_time_samples=16,
        generator=torch.Generator().manual_seed(1),
    )
    assert bool(torch.isfinite(zero.sequence_nll).all())


# --- the path with alpha(1) = 0 is unchanged ------------------------------------

# Produced by the estimator before it accepted alpha(1) > 0, with these
# models, tokens and generators: each replicate's sequence_nll (as float.hex)
# and the generator's next float64 draw after the call.
RECORDED: dict[str, dict[str, Any]] = {
    "log_linear": {
        "sequence_nll": [
            ["0x1.777bd0620f8fbp+2", "0x1.d306bf12845dap+2", "0x1.1b1e0e4899422p+0"],
            ["0x1.16fe4abb973e5p+1", "0x1.bf3f77a57cd4cp+0", "0x1.7b3c278cd91b8p-1"],
            ["0x1.7e7c04cd00b10p+1", "0x1.5aac5dbf7e460p+1", "0x1.60fb21f979aa8p+0"],
        ],
        "next": "0x1.a8df080410fb2p-2",
    },
    "sine": {
        "sequence_nll": [
            ["0x1.1f74d2867573ap+2", "0x1.2cf60d9983074p+1", "0x1.2a8853be40e99p+2"],
            ["0x1.771eb1893bc7cp+1", "0x1.0a58fead18290p+1", "0x1.33339dc262772p+1"],
        ],
        "next": "0x1.1626e5e0c3870p-3",
    },
    "cutoff": {
        "sequence_nll": [
            ["0x1.cd54508553f95p+1", "0x1.74c81e6519d06p+0", "0x1.fdb624fb1c5f8p+1"],
            ["0x1.141102c678f49p+0", "0x1.04139de5b35bep+0", "0x1.f6bd97cbf682ap+0"],
        ],
        "next": "0x1.cf63b34d5d7f4p-1",
    },
}


def _recorded_case(name: str) -> tuple[Any, Tensor, int, dict[str, Any]]:
    ids = torch.tensor([[0, 1, 1, 0], [1, 1, 0, 1], [0, 0, 1, 1]])
    if name == "log_linear":
        valid = torch.tensor([[True] * 4, [True] * 4, [True, True, True, False]])
        target = torch.tensor(
            [[True] * 4, [False, True, True, True], [True, False, True, True]]
        )
        options = {
            "attention_mask": valid,
            "target_mask": target,
            "num_time_samples": 5,
            "num_replicates": 3,
        }
        return TimedPosterior(), ids, 11, options
    if name == "sine":
        return (
            TimedPosterior(ShiftedSine(0.0)),
            ids,
            12,
            {
                "num_time_samples": 4,
                "num_replicates": 2,
            },
        )
    return (
        TimedPosterior(),
        ids,
        13,
        {
            "num_time_samples": 3,
            "num_replicates": 2,
            "t_min": 0.25,
        },
    )


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_the_path_without_a_clean_end_is_unchanged_bit_for_bit(name: str) -> None:
    model, ids, seed, options = _recorded_case(name)
    generator = torch.Generator().manual_seed(seed)
    bound = _masked_diffusion_nelbo(model, ids, generator=generator, **options)
    got = [[v.hex() for v in row] for row in bound.sequence_nll.tolist()]
    assert got == RECORDED[name]["sequence_nll"]
    # The same random numbers were drawn: the generator is where it was.
    following = float(torch.rand(1, dtype=torch.float64, generator=generator))
    assert following.hex() == RECORDED[name]["next"]
    assert bound.alpha_one == 0.0


@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
def test_a_tiny_clean_end_takes_the_conditioned_route_and_agrees(schedule: str) -> None:
    # The route is chosen on the float64 alpha(1) being exactly 0. A tiny
    # positive alpha(1) takes the conditioned route, whose arithmetic differs
    # (float64 mask probability and weight, rounded to float32); on these
    # draws the masks coincide and the values agree within float32 rounding
    # (measured: at most 1.1e-7 relative; equal for two of the schedules).
    ids = torch.randint(0, 2, (64, 4), generator=torch.Generator().manual_seed(0))
    options: dict[str, Any] = {"num_time_samples": 16, "num_replicates": 4}
    tiny = _masked_diffusion_nelbo(
        TimedPosterior(SCHEDULES[schedule](1e-12)),
        ids,
        generator=torch.Generator().manual_seed(5),
        **options,
    )
    zero = _masked_diffusion_nelbo(
        TimedPosterior(SCHEDULES[schedule](0.0)),
        ids,
        generator=torch.Generator().manual_seed(5),
        **options,
    )
    assert tiny.alpha_one > 0.0 and zero.alpha_one == 0.0
    torch.testing.assert_close(
        tiny.sequence_nll, zero.sequence_nll, rtol=1e-6, atol=0.0
    )


# --- a network that reads the time: the log-linear schedule ---------------------------


def _network(*, time_conditioning: bool = True) -> DDiTModel:
    return DDiTModel(
        DDiTConfig(
            vocab_size=9,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            time_conditioning=time_conditioning,
        )
    )


def _ddit(eps: float, *, time_conditioning: bool = True) -> BoundMethod:
    torch.manual_seed(0)
    method = mdlm_method(
        mask_token_id=8, schedule=LogLinearInterpolatingSchedule(eps=eps)
    )
    return method.bind(_network(time_conditioning=time_conditioning)).eval()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("eps", [1e-3, 0.3])
def test_the_log_linear_estimate_is_the_estimate_under_eps_0_bit_for_bit(
    seed: int, eps: float
) -> None:
    # alpha~(t) = 1 - t whatever eps, and this network reads the time (not
    # the total noise), so it is fed the same input: the model as trained and
    # the model after swapping in eps = 0 are one model. In floating point the
    # conditioned mask probability (computed in float64, rounded to the
    # float32 of t) is t, and the weight, computed in float64 and rounded, is
    # the float32 1 / t, so on these draws the estimates are equal bit for
    # bit; a draw on a float32 rounding boundary could break this.
    model = _ddit(eps)
    ids = torch.randint(0, 8, (4, 12), generator=torch.Generator().manual_seed(seed))
    options: dict[str, Any] = {"num_time_samples": 6, "num_replicates": 3}
    trained = _masked_diffusion_nelbo(
        model, ids, generator=torch.Generator().manual_seed(seed), **options
    )
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 8)
    swapped = _masked_diffusion_nelbo(
        model.method.swap(process=process).bind(model.model),
        ids,
        generator=torch.Generator().manual_seed(seed),
        **options,
    )
    assert torch.equal(trained.sequence_nll, swapped.sequence_nll)
    assert trained.alpha_one == pytest.approx(eps, rel=1e-15)
    assert swapped.alpha_one == 0.0


def test_the_mdlm_preset_is_evaluated_as_trained() -> None:
    network = _network(time_conditioning=False)
    model = mdlm_method(mask_token_id=8).bind(network)
    assert _check_masked_bound(model) is model.process
    task = MaskedLikelihoodBound([[0, 1, 2, 3], [4, 5, 6, 7]], num_time_samples=4)
    result = evaluate_bound(model, task, generator=torch.Generator().manual_seed(0))
    assert math.isfinite(result.metrics["nelbo"])
    assert result.metrics["alpha_one"] == pytest.approx(1e-3, rel=1e-15)


# --- what is refused ------------------------------------------------------------------


class _Constant(InterpolatingSchedule):
    """``alpha(t) = value`` everywhere after ``alpha(0) = 1``."""

    def __init__(self, end: float) -> None:
        super().__init__()
        self.end = end

    def alpha(self, t: Tensor) -> Tensor:
        return torch.where(t > 0, self.end, 1.0).to(t.dtype)

    def alpha_prime(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)


@pytest.mark.parametrize(
    ("end", "message"),
    [(1.0, r"alpha\(1\) = 1\.0"), (-1e-3, r"alpha\(1\) = -0\.001")],
)
def test_an_end_outside_the_unit_interval_is_refused(end: float, message: str) -> None:
    model = TimedPosterior(_Constant(end))
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with pytest.raises(IncompatibleComponentsError, match=message):
        _masked_diffusion_nelbo(
            model, torch.tensor([[0, 1]]), num_time_samples=1, generator=generator
        )
    assert torch.equal(generator.get_state(), state)


class _DuckProcess:
    """Satisfies HasMaskingSchedule and has an all-mask prior, but is not the
    library's masked process: nothing says how it masks."""

    def __init__(self) -> None:
        self.schedule = LogLinearInterpolatingSchedule(eps=0.0)
        self.mask_token_id = MASK

    def sample_prior(
        self, shape: tuple[int, ...], *, device: torch.device, generator: Any = None
    ) -> Tensor:
        return torch.full(shape, MASK, dtype=torch.long, device=device)


def test_a_process_other_than_the_librarys_masked_process_is_refused() -> None:
    model = TimedPosterior()
    model.process = _DuckProcess()  # ty: ignore[invalid-assignment]  # the refused case
    with pytest.raises(IncompatibleComponentsError, match="Derive the process from"):
        _check_masked_bound(model)


@pytest.mark.parametrize("graph", ["absorbing", "uniform"])
def test_score_entropy_models_stay_refused_for_their_parameterization(
    graph: Literal["absorbing", "uniform"],
) -> None:
    # SEDD reads the total noise and its schedule has alpha(1) = 1e-3; it is
    # refused because it predicts a log-score, not log-probabilities.
    method = (
        sedd_method(mask_token_id=8, time_range=None)
        if graph == "absorbing"
        else sedd_uniform_method(vocab_size=9)
    )
    model = method.bind(_network())
    message = "log_probs" if graph == "absorbing" else "HasMaskingSchedule"
    with pytest.raises(IncompatibleComponentsError, match=message):
        _check_masked_bound(model)


def test_a_log_probs_network_reading_the_total_noise_is_bounded_as_it_samples() -> None:
    # The estimator keeps the model's own process, so the network reads the
    # total noise -log alpha(t) of the trained schedule, as when it samples;
    # only the masks are drawn from the conditioned process. Swapping in
    # eps = 0 is not possible for such a network (infinite total noise at 1).
    preset = mdlm_method(mask_token_id=8)
    torch.manual_seed(0)
    method = DiffusionMethod(
        preset.process,
        preset.parameterization,
        MDLMObjective(),
        time_input="total_noise",
    )
    model = method.bind(_network()).eval()
    seen: list[Tensor] = []
    predict = model.predict

    def recording(state: DiffusionState, **options: Any) -> Prediction:
        seen.append(state.t)
        return predict(state, **options)

    model.predict = recording  # records the times it is given
    bound = _masked_diffusion_nelbo(
        model,
        torch.tensor([[0, 1, 2, 3]]),
        num_time_samples=3,
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
    )
    assert math.isfinite(bound.nelbo)
    offsets = torch.rand(
        3, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    for k, t in enumerate(seen):
        assert torch.equal(t, stratified_times(offsets[k], k, 3, 0.0))
    with pytest.raises(IncompatibleComponentsError, match="total_noise"):
        method.swap(process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 8))


# --- numerical edge cases -------------------------------------------------------------


def test_a_zero_probability_gives_an_infinite_bound_not_nan() -> None:
    # This network gives token 1 probability 0 in every state and at every
    # time, so the bound of (1, 1) is infinite (here the chain cannot produce
    # it either; in general one infinite draw does not show that): the
    # value, the row's estimate and the record say inf, not nan.
    model = TimedPosterior(_log_linear(0.3), beta=-math.inf)  # p(1) = 0
    bound = _masked_diffusion_nelbo(
        model,
        torch.tensor([[0, 0], [1, 1]]),
        num_time_samples=8,
        num_replicates=2,
        generator=torch.Generator().manual_seed(0),
    )
    assert bound.value == math.inf and bound.nelbo == math.inf
    assert bound.per_sequence.tolist()[1] == math.inf
    assert math.isfinite(bound.per_sequence.tolist()[0])
    assert bound.perplexity_bound == math.inf
    assert not bool(torch.isnan(bound.sequence_nll).any())
    record = MaskedLikelihoodBound([[0, 0], [1, 1]], num_time_samples=8)
    result = evaluate_bound(model, record, generator=torch.Generator().manual_seed(0))
    assert result.metrics["nelbo"] == math.inf
    assert json.loads(result.to_json())["metrics"]["nelbo"] == "inf"


def test_probability_on_the_mask_token_gives_a_larger_bound() -> None:
    # The same draws: each masked target's -log p only grows when part of the
    # prediction goes to the mask token.
    ids = torch.tensor([[0, 1, 1, 0], [1, 0, 0, 1]])
    options: dict[str, Any] = {"num_time_samples": 6, "num_replicates": 2}
    clean = _masked_diffusion_nelbo(
        TimedPosterior(_log_linear(0.3)),
        ids,
        generator=torch.Generator().manual_seed(3),
        **options,
    )
    leaky = _masked_diffusion_nelbo(
        TimedPosterior(_log_linear(0.3), mask_logit=0.5),
        ids,
        generator=torch.Generator().manual_seed(3),
        **options,
    )
    assert bool((leaky.sequence_nll >= clean.sequence_nll).all())
    assert leaky.value > clean.value


@pytest.mark.parametrize("alpha_one", [1 - 1e-6, 1 - 1e-12])
def test_an_end_close_to_one_is_accepted_and_finite(alpha_one: float) -> None:
    # The mask probability is a quotient of the schedule's 1 - alpha values,
    # whose closed form keeps their precision; the log-linear one is t.
    model = TimedPosterior(_log_linear(alpha_one))
    bound = _masked_diffusion_nelbo(
        model,
        torch.tensor([[0, 1, 1, 0]]),
        num_time_samples=4,
        num_replicates=2,
        generator=torch.Generator().manual_seed(0),
    )
    reference = _masked_diffusion_nelbo(
        TimedPosterior(_log_linear(0.0)),
        torch.tensor([[0, 1, 1, 0]]),
        num_time_samples=4,
        num_replicates=2,
        generator=torch.Generator().manual_seed(0),
    )
    assert math.isfinite(bound.nelbo)
    torch.testing.assert_close(
        bound.sequence_nll, reference.sequence_nll, rtol=1e-6, atol=0.0
    )


# --- block diffusion ------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(2))
def test_one_block_is_the_conditioned_whole_sequence_estimate_bit_for_bit(
    seed: int,
) -> None:
    config = DDiTConfig(
        vocab_size=32,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
    )
    torch.manual_seed(seed)
    network = DDiTModel(config).eval()
    method = bd3lm_method(mask_token_id=31, block_size=16, time_range=None).swap(
        process=MaskedDiffusion(ShiftedSine(0.2), 31)
    )
    ids = torch.randint(0, 31, (3, 16), generator=torch.Generator().manual_seed(seed))
    options: dict[str, Any] = {"num_time_samples": 3, "num_replicates": 2}
    block = _masked_diffusion_nelbo(
        method.bind(network),
        ids,
        generator=torch.Generator().manual_seed(seed),
        block_size=16,
        **options,
    )
    plain = _masked_diffusion_nelbo(
        method.swap(objective=MDLMObjective()).bind(network),
        ids,
        generator=torch.Generator().manual_seed(seed),
        **options,
    )
    assert torch.equal(block.sequence_nll, plain.sequence_nll)
    assert block.alpha_one == plain.alpha_one == pytest.approx(0.2, rel=1e-15)


# --- the record -----------------------------------------------------------------------


def test_the_record_says_what_was_estimated() -> None:
    model = TimedPosterior(_log_linear(0.3))
    bound = _masked_diffusion_nelbo(
        model,
        torch.tensor([[0, 1]]),
        num_time_samples=2,
        num_replicates=2,
        generator=torch.Generator().manual_seed(0),
    )
    record = bound.to_dict()
    assert record["alpha_one"] == pytest.approx(0.3, rel=1e-15)
    assert record["num_time_samples"] == 2 and record["num_replicates"] == 2
    assert record["t_min"] == 0.0
    task = MaskedLikelihoodBound([[0, 1], [1, 0], [1, 1]], num_time_samples=2)
    result = evaluate_bound(model, task, generator=torch.Generator(), batch_size=2)
    assert result.metrics["alpha_one"] == pytest.approx(0.3, rel=1e-15)
    estimand = result.conditions["task"]["arguments"]["estimand"]
    assert estimand == {
        "generative_model": "all-mask start at t = 1, continuous-time ancestral "
        "reverse process of the model's schedule",
        "variational_process": "the forward process conditioned on every "
        "position masked at t = 1",
        "time": "continuous",
        "network_time": "the model's own time t",
    }
    truncated = MaskedLikelihoodBound([[0, 1]], num_time_samples=2, t_min=0.1)
    result = evaluate_bound(model, truncated, generator=torch.Generator())
    assert result.metrics["alpha_one"] == pytest.approx(0.3, rel=1e-15)
    assert result.conditions["task"]["arguments"]["t_min"] == 0.1
