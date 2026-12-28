"""The continuous-time likelihood bound of a model that outputs a log-score:
the continuous-time chain of its score, which
``AnalyticScoreSampler(final_step="to_zero")`` discretises to first order
(the convergence of the sampler's chain to it is assumed, not proven, and
observed below on a tiny state space), exact
references on a tiny state space, the estimator's draws, its convergence, the
pointwise identity of the integrand under the all-mask conditioning, its
relation to ``ScoreEntropyObjective``'s loss and to the masked bound, its
refusals and the task.

The generative model is the continuous-time Markov chain that starts from the
process's prior at ``t = 1`` and in which position ``i`` jumps from ``j`` to
``y != j`` at rate ``sigma(t) pi_j s(x, t)^i_y`` (``sigma = -alpha' /
alpha``, ``s`` the model's score). The references below are written from the
definitions (the rates of that chain and of the variational process, the
path KL of two chains, the analytic step of the sampler) in float64 Python
arithmetic, independently of the library's functions; the chain's
likelihood is computed by integrating its forward equation."""

import itertools
import json
import math
from collections.abc import Callable
from typing import Any, Literal

import pytest
import torch
from torch import Tensor

import dlmkit.evaluation.metrics.score_entropy as score_entropy_bound
from dlmkit.evaluation import ScoreEntropyLikelihoodBound, evaluate_bound
from dlmkit.evaluation.metrics.likelihood import _masked_diffusion_nelbo
from dlmkit.evaluation.metrics.score_entropy import (
    _check_score_entropy_bound,
    _score_entropy_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import (
    analytic_score_log_probs,
    log_score_from_x0,
    score_entropy_from_log_score,
)
from dlmkit.methods import BoundMethod, sedd_method, sedd_uniform_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import ScoreEntropyObjective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.processes.base import GenerativeProcess
from dlmkit.samplers import AnalyticScoreSampler
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.schedules.time_samplers import UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction

CLEAN = 3  # the clean tokens 0, 1, 2
MASK = 3  # the mask token of absorbing diffusion
Pair = tuple[int, ...]  # a sequence of two tokens
THETA = ((0.3, -0.2, 0.5), (-0.5, 0.4, 0.1))


class _ProvidesScore(Parameterization):
    """Declares the log-score the stand-in computes itself."""

    provides = ("log_score",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        raise AssertionError("the stand-in model predicts without it")


class _ProvidesProbs(_ProvidesScore):
    provides = ("log_probs",)
    guarantees = ("zero_mask_probability",)


class ScoreModel:
    """A float64 stand-in that outputs a log-score over the clean tokens (and
    the mask, under absorbing diffusion) and reads the time and the tokens.

    The logit of clean token ``v`` at position ``i`` is ``theta[i % 2][v] +
    0.9 (other positions showing v) + 0.6 [x^i = v] + 1.7 t [v = 1]``.
    Absorbing: at a masked position ``log s_v = log a_t + log_softmax(logits)_v
    + log c`` with ``a_t = alpha / (1 - alpha)``; ``c = 1`` (``mass=False``)
    makes it the score derived from that prediction, otherwise ``log c = 0.25
    + 0.4 t - 0.3 [the other position is masked]``, an unnormalized score.
    Uniform: ``log s_y = logit_y - logit_{x^i}``, bounded. Entries that are
    not read (the diagonal, unmasked positions) are 0 at ``x^i`` and ``-inf``
    elsewhere."""

    def __init__(self, absorbing: bool, eps: float, *, mass: bool = True) -> None:
        schedule = LogLinearInterpolatingSchedule(eps=eps)
        self.absorbing = absorbing
        self.eps = eps
        self.mass = mass
        self.process: MaskedDiffusion | UniformDiffusion = (
            MaskedDiffusion(schedule, MASK)
            if absorbing
            else UniformDiffusion(schedule, CLEAN)
        )
        self.parameterization: Parameterization = _ProvidesScore()
        self.representation = None
        self.calls: list[Tensor] = []

    @property
    def size(self) -> int:
        return CLEAN + 1 if self.absorbing else CLEAN

    def logits(self, x: Tensor, t: Tensor) -> Tensor:
        length = x.shape[1]
        theta = torch.tensor(THETA, dtype=torch.float64)[torch.arange(length) % 2]
        shown = torch.stack([x == v for v in range(CLEAN)], dim=-1).to(torch.float64)
        others = shown.sum(dim=1, keepdim=True) - shown
        logits = theta[None] + 0.9 * others + 0.6 * shown
        logits[..., 1] += 1.7 * t.reshape(-1, 1)
        return logits

    def log_score(self, x: Tensor, t: Tensor) -> Tensor:
        """``[B, 2, V]`` float64 at the tokens ``x`` and float64 times ``t``."""
        t = t.to(torch.float64).reshape(-1).expand(x.shape[0])
        logits = self.logits(x, t)
        out = torch.full((*x.shape, self.size), -math.inf, dtype=torch.float64)
        out.scatter_(-1, x[..., None], 0.0)
        if self.absorbing:
            alpha = 1 - (1 - self.eps) * t
            log_a = (alpha.log() - ((1 - self.eps) * t).log())[:, None, None]
            value = log_a + logits.log_softmax(dim=-1)
            if self.mass:
                other = (x == MASK).flip(1).to(torch.float64)
                value = value + (0.25 + 0.4 * t[:, None] - 0.3 * other)[..., None]
            masked = (x == MASK)[..., None]
            out[..., :CLEAN] = torch.where(masked, value, out[..., :CLEAN])
        else:
            current = logits.gather(-1, x[..., None])
            out = torch.where(
                torch.arange(CLEAN) == x[..., None], 0.0, logits - current
            )
        return out

    def predict(self, state: DiffusionState) -> Prediction:
        self.calls.append(state.t.detach().clone())
        return Prediction(log_score=self.log_score(state.x, state.t))


# --- the definitions ------------------------------------------------------------------


def _alpha(eps: float, t: float) -> float:
    return 1 - (1 - eps) * t


Alpha = tuple[float, float]  # alpha_t and 1 - alpha_t, each formed directly


def _schedule(eps: float, t: float) -> Alpha:
    return 1 - (1 - eps) * t, (1 - eps) * t


def _marginal(absorbing: bool, j: int, v: int, a: Alpha) -> float:
    """q(x_t = j | x_0 = v) of one position, with (alpha_t, 1 - alpha_t) = a."""
    if absorbing:
        return a[0] * (j == v) + a[1] * (j == MASK)
    return a[0] * (j == v) + a[1] / CLEAN


def _states(model: ScoreModel) -> list[Pair]:
    return list(itertools.product(range(model.size), repeat=2))


def _scores(model: ScoreModel, states: list[Pair], t: float) -> list[list[list]]:
    x = torch.tensor(states)
    return (
        model.log_score(x, torch.full((len(states),), t, dtype=torch.float64))
        .exp()
        .tolist()
    )


def _variational_alpha(model: ScoreModel, t: float, conditioned: bool) -> Alpha:
    """alpha of the variational process at t: the forward process's, or under
    absorbing diffusion conditioned on the all-mask end, (alpha - eps) / (1 -
    eps) = 1 - t for the log-linear schedule."""
    if model.absorbing and conditioned:
        return 1.0 - t, t
    return _schedule(model.eps, t)


def _path_kl_integrand(
    model: ScoreModel,
    x0: Pair,
    xt: Pair,
    t: float,
    score: list[list[float]],
    conditioned: bool = True,
) -> float:
    """The integrand of the KL between the reverse paths of the variational
    process given x0 and of the model's chain, at the state xt and time t:
    sum over positions and y != x_t^i of R_theta - R_q + R_q log(R_q /
    R_theta). R_theta = sigma(t) pi_j s_y with the model's schedule; R_q is
    the reverse rate of the variational process given x0, the forward rate
    of y -> j times q(y | x0) / q(j | x0)."""
    eps = model.eps
    sigma = (1 - eps) / _alpha(eps, t)
    a = _variational_alpha(model, t, conditioned)
    rate = 1.0 if (model.absorbing and conditioned) else 1 - eps  # -alpha'
    total = 0.0
    for i in range(2):
        j = xt[i]
        pi_j = float(j == MASK) if model.absorbing else 1.0 / CLEAN
        if pi_j == 0:
            continue
        q_j = _marginal(model.absorbing, j, x0[i], a)
        for y in range(model.size):
            if y == j:
                continue
            r_theta = sigma * pi_j * score[i][y]
            if model.absorbing:
                # The forward rate into the mask is -alpha' / alpha from a
                # clean y, and q(y | x0) = alpha [y = x0]: no 0 / 0 at t = 1.
                r_q = rate * float(y == x0[i]) / q_j
            else:
                r_q = rate / a[0] * pi_j * _marginal(False, y, x0[i], a) / q_j
            term = r_theta - r_q
            if r_q > 0:
                term += math.inf if r_theta == 0 else r_q * math.log(r_q / r_theta)
            total += term
    return total


def _score_entropy(
    model: ScoreModel, x0: Pair, xt: Pair, t: float, score: list[list[float]]
) -> float:
    """l_SE of section 6.3 of docs/discrete-diffusion.md with the model's schedule (the
    unconditioned ratios r_y = q(y | x0) / q(x_t | x0)), summed over the
    positions."""
    eps = model.eps
    a = _schedule(eps, t)
    sigma = (1 - eps) / a[0]
    total = 0.0
    for i in range(2):
        j = xt[i]
        pi_j = float(j == MASK) if model.absorbing else 1.0 / CLEAN
        if pi_j == 0:
            continue
        q_j = _marginal(model.absorbing, j, x0[i], a)
        for y in range(model.size):
            if y == j:
                continue
            r = _marginal(model.absorbing, y, x0[i], a) / q_j
            s = score[i][y]
            k = r * math.log(r) - r if r > 0 else 0.0
            total += sigma * pi_j * (s - (r * math.log(s) if r > 0 else 0.0) + k)
    return total


def _expected(
    model: ScoreModel, x0: Pair, t: float, power: int = 1, conditioned: bool = True
) -> float:
    """E[g^power] over x_t of the variational process at t, g the integrand."""
    states = _states(model)
    a = _variational_alpha(model, t, conditioned)
    weights = [
        _marginal(model.absorbing, x[0], x0[0], a)
        * _marginal(model.absorbing, x[1], x0[1], a)
        for x in states
    ]
    live = [n for n, w in enumerate(weights) if w > 0]
    scores = _scores(model, [states[n] for n in live], t)
    total = 0.0
    for n, score in zip(live, scores, strict=True):
        g = _path_kl_integrand(model, x0, states[n], t, score, conditioned)
        total += weights[n] * g**power
    return total


def _gauss_legendre(n: int) -> tuple[list[float], list[float]]:
    """Nodes and weights of the ``n``-point Gauss-Legendre rule on ``[0, 1]``
    (Newton's method on the Legendre recurrence)."""
    nodes, weights = [], []
    for k in range(1, n + 1):
        x = math.cos(math.pi * (k - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for m in range(2, n + 1):
                p0, p1 = p1, ((2 * m - 1) * x * p1 - (m - 1) * p0) / m
            dp = n * (x * p1 - p0) / (x * x - 1)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-16:
                break
        nodes.append((1 - x) / 2)
        weights.append(1 / ((1 - x * x) * dp * dp))
    return nodes, weights


def _integral(fn: Callable[[float], float], low: float, high: float, n: int) -> float:
    """``int_low^high fn(t) dt``: from 0 with ``t = u^4`` (the integrand of
    uniform diffusion has a ``log t`` there), otherwise with ``t = exp(v)``."""
    nodes, weights = _gauss_legendre(n)
    if low == 0.0:
        top = high**0.25
        return sum(
            w * top * fn((top * u) ** 4) * 4 * (top * u) ** 3
            for u, w in zip(nodes, weights, strict=True)
        )
    lo, hi = math.log(low), math.log(high)
    return sum(
        w * (hi - lo) * fn(math.exp(lo + (hi - lo) * u)) * math.exp(lo + (hi - lo) * u)
        for u, w in zip(nodes, weights, strict=True)
    )


def _prior(model: ScoreModel, x0: Pair) -> float:
    """KL(q(x_1 | x0) || pi^L): 0 under absorbing diffusion (conditioned)."""
    if model.absorbing:
        return 0.0
    a = _schedule(model.eps, 1.0)
    total = 0.0
    for v in x0:
        for k in range(CLEAN):
            qk = _marginal(False, k, v, a)
            total += qk * math.log(qk * CLEAN)
    return total


def _bound(model: ScoreModel, x0: Pair, n: int = 96) -> float:
    return _prior(model, x0) + _integral(lambda t: _expected(model, x0, t), 0.0, 1.0, n)


def _moves(model: ScoreModel) -> tuple[Tensor, ...]:
    """Every single-position move between joint states: the source and
    target state indices, the position, the new token and pi of the current
    token, as tensors."""
    states = _states(model)
    index = {s: n for n, s in enumerate(states)}
    rows = []
    for n, x in enumerate(states):
        for i in range(2):
            pi_j = float(x[i] == MASK) if model.absorbing else 1.0 / CLEAN
            for y in range(model.size):
                if y != x[i] and pi_j > 0:
                    target = tuple(y if m == i else x[m] for m in range(2))
                    rows.append((n, index[target], i, y, pi_j))
    source, target, position, token, pi = zip(*rows, strict=True)
    return (
        torch.tensor(source),
        torch.tensor(target),
        torch.tensor(position),
        torch.tensor(token),
        torch.tensor(pi, dtype=torch.float64),
    )


def _rates(model: ScoreModel, t: float) -> Tensor:
    """The chain's generator at t over the joint states, [S, S] float64
    (rows the current state): off the diagonal sigma(t) pi_j s(x, t)^i_y
    for the move of position i from j to y, rows summing to 0."""
    states = _states(model)
    source, target, position, token, pi = _moves(model)
    sigma = (1 - model.eps) / _alpha(model.eps, t)
    log_score = model.log_score(
        torch.tensor(states), torch.full((len(states),), t, dtype=torch.float64)
    )
    rate = sigma * pi * log_score[source, position, token].exp()
    out = torch.zeros(len(states), len(states), dtype=torch.float64)
    out.index_put_((source, target), rate, accumulate=True)
    return out - torch.diag(out.sum(dim=1))


def _start(model: ScoreModel) -> Tensor:
    states = _states(model)
    if model.absorbing:
        return torch.tensor([float(s == (MASK, MASK)) for s in states])
    return torch.full((len(states),), 1.0 / len(states), dtype=torch.float64)


def _chain_nll(model: ScoreModel, x0: Pair, step: float = 0.01, end: float = 40.0):
    """-log P(x_0) of the chain at t = 0: its forward equation from t = 1,
    integrated by RK4 in tau = -log t (rates times t) from 0 to ``end``."""
    p = _start(model).to(torch.float64)

    def drift(p: Tensor, tau: float) -> Tensor:
        t = math.exp(-tau)
        return t * (p @ _rates(model, t))

    tau = 0.0
    for _ in range(round(end / step)):
        k1 = drift(p, tau)
        k2 = drift(p + step / 2 * k1, tau + step / 2)
        k3 = drift(p + step / 2 * k2, tau + step / 2)
        k4 = drift(p + step * k3, tau + step)
        p = p + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        tau += step
    return -math.log(float(p[_states(model).index(x0)]))


def _analytic_step(
    model: ScoreModel, j: int, score: list[float], t: float, s: float
) -> list[float]:
    """p(x_s = . | x_t = j) of one position: SEDD's analytic step in the
    closed form of docs/discrete-diffusion.md, 7.1, with the mask left out at s = 0."""
    a_t, a_s = _alpha(model.eps, t), (1.0 if s == 0 else _alpha(model.eps, s))
    drop = (1 - model.eps) * (t - s)  # alpha_s - alpha_t
    pi = (
        [float(y == MASK) for y in range(model.size)]
        if model.absorbing
        else [1.0 / CLEAN] * CLEAN
    )
    if pi[j] == 0:
        return [float(y == j) for y in range(model.size)]
    sc = [1.0 if y == j else score[y] for y in range(model.size)]
    total = sum(sc)
    rho = a_t / a_s
    weights = []
    for y in range(model.size):
        hat = sc[y] / rho - drop / a_t * pi[y] * total
        weight = max(0.0, hat) * (rho * (y == j) + drop / a_s * pi[j])
        if model.absorbing and s == 0 and y == MASK:
            weight = 0.0
        weights.append(weight)
    norm = sum(weights)
    return [w / norm for w in weights]


def _sampler_chain_nll(model: ScoreModel, x0: Pair, steps: int) -> float:
    """-log P(x_0) of the chain of AnalyticScoreSampler(LinearTimeGrid(steps,
    t_end=0), final_step="to_zero") with the ideal probabilities."""
    states = _states(model)
    times = [1 - k / steps for k in range(steps)] + [0.0]
    p = dict(zip(states, _start(model).tolist(), strict=True))
    for t, s in itertools.pairwise(times):
        scores = _scores(model, states, t)
        new = dict.fromkeys(states, 0.0)
        for n, x in enumerate(states):
            if p[x] == 0:
                continue
            per = [_analytic_step(model, x[i], scores[n][i], t, s) for i in range(2)]
            for y in states:
                new[y] += p[x] * per[0][y[0]] * per[1][y[1]]
        p = new
    return -math.log(p[x0])


CASES = [(True, 1e-3), (True, 0.3), (False, 0.25)]


def _case_id(case: tuple[bool, float]) -> str:
    absorbing, eps = case
    return f"{'absorbing' if absorbing else 'uniform'}-{eps}"


# --- the continuous-time chain and the bound ------------------------------------


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_the_samplers_analytic_step_is_the_reference_step(
    case: tuple[bool, float],
) -> None:
    # The library's analytic step (the one AnalyticScoreSampler draws from)
    # is the reference step of the chain below, at every state.
    model = ScoreModel(*case)
    states = _states(model)
    for t, s in [(1.0, 0.75), (0.5, 0.25), (0.1, 0.0)]:
        x = torch.tensor(states)
        log_score = model.log_score(
            x, torch.full((len(states),), t, dtype=torch.float64)
        )
        schedule = model.process.schedule
        times = torch.tensor([t, s], dtype=torch.float64)
        alpha, rest = schedule.alpha(times), schedule.one_minus_alpha(times)
        if s == 0:
            alpha[1], rest[1] = 1.0, 0.0
        values = (alpha[1], rest[1], alpha[0], rest[0], rest[0] - rest[1])
        log_pi = model.process.prior_log_probs(
            model.size, dtype=torch.float64, device=torch.device("cpu")
        )
        got = analytic_score_log_probs(
            log_score,
            x,
            *(v.expand(len(states)) for v in values),
            log_pi,
        ).exp()
        scores = log_score.exp().tolist()
        for n, state in enumerate(states):
            for i in range(2):
                expected = _analytic_step(model, state[i], scores[n][i], t, s)
                assert got[n, i].tolist() == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_an_analytic_step_moves_at_the_chains_rates_to_first_order(
    case: tuple[bool, float],
) -> None:
    # p(x_s = y | x_t = j) = sigma(t) pi_j s_y h + O(h^2) for y != j: the
    # chain the estimator bounds is the one the sampler approximates as its
    # steps shrink.
    model = ScoreModel(*case)
    states = _states(model)
    t = 0.4
    rates = _rates(model, t)
    index = {s: n for n, s in enumerate(states)}
    errors = []
    for h in (1e-3, 1e-4):
        scores = _scores(model, states, t)
        worst = 0.0
        for n, x in enumerate(states):
            for i in range(2):
                step = _analytic_step(model, x[i], scores[n][i], t, t - h)
                for y in range(model.size):
                    if y == x[i]:
                        continue
                    target = tuple(y if m == i else x[m] for m in range(2))
                    rate = float(rates[n, index[target]])
                    worst = max(worst, abs(step[y] / h - rate))
        errors.append(worst)
    # First order: the error shrinks tenfold with the step (under absorbing
    # diffusion the step is exactly linear in h, up to rounding).
    assert errors[1] <= 0.15 * errors[0] + 1e-9
    assert errors[1] < 1e-2


def test_the_bound_is_above_the_continuous_chains_likelihood() -> None:
    # The references: the bound (quadrature of the path-KL integrand under
    # the variational process, plus the prior term), the chain's negative
    # log-likelihood (its forward equation), and the analytic sampler's
    # chain on finer grids, which approaches it.
    table = {}
    for case in CASES:
        model = ScoreModel(*case)
        x0 = (0, 1)
        bound = _bound(model, x0)
        assert bound == pytest.approx(_bound(model, x0, n=192), abs=1e-9)
        nll = _chain_nll(model, x0)
        # RK4: the error at the step 0.01 is about 1/15 of this difference.
        assert nll == pytest.approx(_chain_nll(model, x0, step=0.02), abs=1e-6)
        grids = [_sampler_chain_nll(model, x0, steps) for steps in (16, 64, 256)]
        table[_case_id(case)] = (bound, nll, grids)
        assert bound > nll + 0.01
        gaps = [abs(value - nll) for value in grids]
        assert gaps[0] > gaps[1] > gaps[2]
        assert gaps[2] < 0.01
        assert bound > grids[2]
    # The numbers the documents quote (x0 = (0, 1)): the bound, the chain's
    # negative log-likelihood, and the sampler's chain at T = 16, 64, 256.
    # Under absorbing diffusion the chain's rates sigma s = c p / t do not
    # depend on eps for this score, and neither do the numbers.
    absorbing = (2.155064894660, 2.033237557, (2.022792676, 2.030534436, 2.032555653))
    expected = {
        "absorbing-0.001": absorbing,
        "absorbing-0.3": absorbing,
        "uniform-0.25": (
            2.962862924167,
            2.278307762,
            (2.327651309, 2.288790112, 2.280812424),
        ),
    }
    for name, (bound, nll, grids) in expected.items():
        assert table[name][0] == pytest.approx(bound, abs=1e-11)
        assert table[name][1] == pytest.approx(nll, abs=1e-6)
        assert table[name][2] == pytest.approx(list(grids), abs=1e-8)


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_the_conditioned_integrand_is_the_score_entropy_pointwise(
    case: tuple[bool, float],
) -> None:
    # The path-KL integrand under the variational process (under absorbing
    # diffusion the process conditioned on the all-mask end, with alpha~ =
    # 1 - t and the score s~ = s (alpha - eps) / alpha) equals the score
    # entropy of the model's schedule and score at every state and time,
    # including t = 1.
    model = ScoreModel(*case)
    states = _states(model)
    # (Below t = 1e-3 the references lose relative precision in 1 - alpha.)
    for t in (1.0, 0.7, 0.3, 1e-2, 1e-3):
        scores = _scores(model, states, t)
        for x0 in [(0, 1), (2, 2)]:
            a = _variational_alpha(model, t, True)
            for n, xt in enumerate(states):
                weight = _marginal(model.absorbing, xt[0], x0[0], a) * _marginal(
                    model.absorbing, xt[1], x0[1], a
                )
                if weight == 0:
                    continue
                kl = _path_kl_integrand(model, x0, xt, t, scores[n])
                assert kl == pytest.approx(
                    _score_entropy(model, x0, xt, t, scores[n]), rel=1e-11, abs=1e-12
                )


def test_the_library_integrand_is_the_same_under_the_conditioned_schedule() -> None:
    # score_entropy_from_log_score with (alpha, s) and with (alpha~, s~)
    # agree at the masked positions for 0 < alpha~ < 1.
    model = ScoreModel(True, 0.3)
    states = [s for s in _states(model) if MASK in s]
    x = torch.tensor(states)
    log_pi = model.process.prior_log_probs(
        model.size, dtype=torch.float64, device=torch.device("cpu")
    )
    for x0 in [(0, 1), (2, 2)]:
        ids = torch.tensor([x0] * len(states))
        # Only the pairs q~ can produce: an unmasked position shows x0.
        keep = [
            n
            for n, s in enumerate(states)
            if all(s[i] in (MASK, x0[i]) for i in (0, 1))
        ]
        for t in (0.9, 0.5, 1e-2):
            log_score = model.log_score(
                x, torch.full((len(states),), t, dtype=torch.float64)
            )[keep]
            alpha = 1 - 0.7 * t
            tilde = (alpha - 0.3) / 0.7
            n = len(keep)

            def full(value: float, size: int = n) -> Tensor:
                return torch.full((size,), value, dtype=torch.float64)

            plain = score_entropy_from_log_score(
                log_score,
                ids[keep],
                x[keep],
                full(alpha),
                full(0.7 * t),
                full(-0.7),
                log_pi,
            )
            shift = torch.where(
                (x[keep] == MASK)[..., None],
                torch.tensor(math.log((alpha - 0.3) / alpha), dtype=torch.float64),
                torch.tensor(0.0, dtype=torch.float64),
            )
            conditioned = score_entropy_from_log_score(
                log_score + shift,
                ids[keep],
                x[keep],
                full(tilde),
                full(t),
                full(-1.0),
                log_pi,
            )
            torch.testing.assert_close(conditioned, plain, rtol=1e-13, atol=1e-13)


# --- the estimator --------------------------------------------------------------------


SEQUENCES = list(itertools.product(range(CLEAN), repeat=2))


def _replay(
    model: ScoreModel,
    rows: list[Pair],
    targets: list[tuple[bool, bool]],
    strata: int,
    replicates: int,
    t_min: float,
    generator: torch.Generator,
) -> list[list[float]]:
    """Each replicate's diffusion estimate of each row, drawn in the
    documented order and computed from the definitions (the path-KL
    integrand of the variational process)."""
    batch = len(rows)
    out = []
    for _ in range(replicates):
        offsets = torch.rand(strata, batch, dtype=torch.float64, generator=generator)
        totals = [0.0] * batch
        for k in range(strata):
            unit = 1 - (k + 1) / strata + (1 - offsets[k]) / strata
            times = (t_min + (1 - t_min) * unit).to(torch.float32).clamp(max=1.0)
            u = torch.rand(batch, 2, dtype=torch.float64, generator=generator)
            new = (
                torch.full((batch, 2), MASK)
                if model.absorbing
                else torch.randint(0, CLEAN, (batch, 2), generator=generator)
            )
            for b in range(batch):
                t = float(times[b])
                rest = (1 - model.eps) * t
                change = rest / (1 - model.eps) if model.absorbing else rest
                xt = tuple(
                    int(new[b, i])
                    if float(u[b, i]) < change and targets[b][i]
                    else rows[b][i]
                    for i in range(2)
                )
                score = _scores(model, [xt], t)[0]
                value = _path_kl_integrand(model, rows[b], xt, t, score)
                totals[b] += (1 - t_min) / strata * value
        out.append(totals)
    return out


@pytest.mark.parametrize("case", CASES, ids=_case_id)
@pytest.mark.parametrize(("strata", "t_min"), [(3, 0.0), (2, 0.05), (1, 0.0)])
def test_each_draw_is_replayed_from_the_definitions(
    case: tuple[bool, float], strata: int, t_min: float
) -> None:
    model = ScoreModel(*case)
    rows = SEQUENCES
    targets = [(True, True)] * len(rows)
    target_mask = None
    if model.absorbing:
        # Context at position 0 in every other row.
        targets = [(n % 2 == 0, True) for n in range(len(rows))]
        target_mask = torch.tensor(targets)
    generator = torch.Generator().manual_seed(11)
    replay = torch.Generator().manual_seed(11)
    bound = _score_entropy_nelbo(
        model,
        torch.tensor(rows),
        target_mask=target_mask,
        num_time_samples=strata,
        num_replicates=3,
        generator=generator,
        t_min=t_min,
    )
    expected = _replay(model, rows, targets, strata, 3, t_min, replay)
    assert torch.equal(generator.get_state(), replay.get_state())
    torch.testing.assert_close(
        bound.diffusion,
        torch.tensor(expected, dtype=torch.float64),
        rtol=1e-11,
        atol=1e-13,
    )
    prior = [_prior(model, row) for row in rows]
    assert bound.prior.tolist() == pytest.approx(prior, rel=1e-13, abs=1e-15)
    estimates = bound.prior[None] + bound.diffusion
    assert torch.equal(bound.sequence_estimates, estimates)
    tokens = sum(sum(target) for target in targets)
    assert bound.num_tokens == tokens
    assert torch.equal(bound.replicates, estimates.sum(dim=1) / tokens)
    assert bound.value == pytest.approx(float(bound.replicates.mean()), rel=1e-15)
    assert bound.num_time_samples == strata
    assert bound.t_min == t_min
    assert bound.truncated is (t_min > 0)
    assert bound.absorbing is model.absorbing
    assert bound.alpha_one == _alpha(model.eps, 1.0)
    # Three replicates and K calls each, at float32 times in (t_min, 1].
    assert len(model.calls) == 3 * strata
    times = torch.cat(model.calls)
    assert times.dtype == torch.float32
    assert bool((times > t_min).all()) and bool((times <= 1).all())


def _strata_moments(
    model: ScoreModel, x0: Pair, strata: int, t_min: float, conditioned: bool = True
) -> tuple[float, float]:
    """The mean and the variance of one replicate's diffusion estimate of
    x0 under the stratified estimator, by quadrature of E[g] and E[g^2]."""
    width = (1 - t_min) / strata
    mean = variance = 0.0
    for k in range(strata):
        low = t_min + (1 - t_min) * (1 - (k + 1) / strata)
        high = t_min + (1 - t_min) * (1 - k / strata)
        first = _integral(
            lambda t: _expected(model, x0, t, 1, conditioned), low, high, 48
        )
        second = _integral(
            lambda t: _expected(model, x0, t, 2, conditioned), low, high, 48
        )
        mean += first
        variance += width * second - first**2
    return mean, variance


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_the_truncated_estimate_converges_to_the_exact_integral(
    case: tuple[bool, float],
) -> None:
    # With t_min > 0 the variance is finite; its exact value comes from the
    # quadrature of the first two moments of the integrand in each stratum,
    # and Chebyshev's inequality at delta = 1e-3 gives the tolerance of the
    # mean of N rows. (With t_min = 0 the variance is infinite, and the
    # draws are checked one by one above instead.)
    model = ScoreModel(*case)
    x0, rows, replicates, strata, t_min = (0, 1), 16384, 8, 16, 1e-2
    bound = _score_entropy_nelbo(
        model,
        torch.tensor([x0] * rows),
        num_time_samples=strata,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(3),
        t_min=t_min,
    )
    mean, variance = _strata_moments(model, x0, strata, t_min)
    tolerance = math.sqrt(variance / (rows * replicates * 1e-3))
    exact = _prior(model, x0) + mean
    estimate = float(bound.sequence_estimates.mean())
    assert abs(estimate - exact) <= tolerance
    assert tolerance < 0.1 * exact
    assert bound.value == pytest.approx(estimate / 2, rel=1e-12)
    # The truncated integral is below the bound by int_0^t_min.
    assert exact < _bound(model, x0)


@pytest.mark.parametrize("case", [(True, 0.3), (False, 0.25)], ids=_case_id)
def test_the_objectives_loss_estimates_its_own_truncated_quantity(
    case: tuple[bool, float],
) -> None:
    # ScoreEntropyObjective(score_from="log_score") with t ~ U[e, 1]
    # (independent times) estimates (1 - e)^-1 int_e^1 E_q[l_SE] dt per
    # token, with q the forward process and no prior term: checked against
    # the quadrature with Chebyshev's tolerance (delta = 1e-3). Under uniform
    # diffusion q is the bound's variational process, so (1 - e) L times the
    # loss estimates the integral that the bound's diffusion term restricted
    # to (e, 1] is; the bound adds the prior and int_0^e. Under absorbing
    # diffusion with eps > 0 the bound draws x_t from the process
    # conditioned on the all-mask end, and the loss does not estimate that.
    model = ScoreModel(*case)
    x0, e, rows, calls = (0, 1), 0.05, 65536, 16
    objective = ScoreEntropyObjective(
        UniformTimeSampler(eps=e, low_discrepancy=False), score_from="log_score"
    )
    generator = torch.Generator().manual_seed(5)
    ids = torch.tensor([x0] * rows)
    losses = [
        float(objective(model, ids, generator=generator).loss) for _ in range(calls)
    ]
    loss = 2 * sum(losses) / calls  # per sequence of two tokens
    first = _integral(lambda t: _expected(model, x0, t, 1, False), e, 1.0, 64)
    second = _integral(lambda t: _expected(model, x0, t, 2, False), e, 1.0, 64)
    mean = first / (1 - e)
    variance = second / (1 - e) - mean**2
    tolerance = math.sqrt(variance / (rows * calls * 1e-3))
    assert abs(loss - mean) <= tolerance
    conditioned = _integral(lambda t: _expected(model, x0, t), e, 1.0, 64)
    bound = _bound(model, x0)
    if model.absorbing:
        assert abs(conditioned / (1 - e) - mean) > 5 * tolerance
    else:
        assert conditioned == pytest.approx(first, rel=1e-12)
        missing = _prior(model, x0) + _integral(
            lambda t: _expected(model, x0, t), 0.0, e, 64
        )
        assert bound == pytest.approx(missing + first, rel=1e-12)
        assert _prior(model, x0) > 0


class _ProbsTwin(ScoreModel):
    """The log_probs model whose derived score is ``ScoreModel(mass=False)``:
    the prediction ``log_softmax(logits)`` over the clean tokens."""

    def __init__(self, eps: float) -> None:
        super().__init__(True, eps, mass=False)
        self.parameterization = _ProvidesProbs()

    def predict(self, state: DiffusionState) -> Prediction:
        self.calls.append(state.t.detach().clone())
        t = state.t.to(torch.float64).reshape(-1).expand(state.x.shape[0])
        log_probs = torch.full((*state.x.shape, CLEAN + 1), -math.inf).double()
        log_probs[..., :CLEAN] = self.logits(state.x, t).log_softmax(dim=-1)
        return Prediction(log_probs=log_probs)


def test_the_derived_score_gives_the_masked_bound() -> None:
    # A score derived from a prediction p (s = a_t p) gives the masked
    # integrand pointwise (docs/discrete-diffusion.md, 6.5), so both
    # estimators estimate one truncated integral; each agrees with the
    # reference within its Chebyshev tolerance. The score that
    # log_score_from_x0 derives is the stand-in's, entry by entry.
    eps, x0, rows, replicates, strata, t_min = 0.3, (0, 1), 16384, 8, 16, 1e-2
    score_model, probs_model = ScoreModel(True, eps, mass=False), _ProbsTwin(eps)
    states = torch.tensor(_states(score_model))
    for t in (0.9, 0.2):
        times = torch.full((len(states),), t, dtype=torch.float64)
        log_probs = probs_model.predict(DiffusionState(x=states, t=times)).log_probs
        assert log_probs is not None
        alpha = torch.full((len(states),), 1 - (1 - eps) * t, dtype=torch.float64)
        derived = log_score_from_x0(
            log_probs,
            states,
            alpha,
            1 - alpha,
            score_model.process.prior_log_probs(
                CLEAN + 1, dtype=torch.float64, device=torch.device("cpu")
            ),
        )
        masked = (states == MASK)[..., None] & (torch.arange(CLEAN + 1) < CLEAN)
        own = score_model.log_score(states, times)
        torch.testing.assert_close(derived[masked], own[masked], rtol=1e-12, atol=1e-12)
    mean, variance = _strata_moments(score_model, x0, strata, t_min)
    tolerance = math.sqrt(variance / (rows * replicates * 1e-3))
    ids = torch.tensor([x0] * rows)
    scored = _score_entropy_nelbo(
        score_model,
        ids,
        num_time_samples=strata,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(8),
        t_min=t_min,
    )
    masked_bound = _masked_diffusion_nelbo(
        probs_model,
        ids,
        num_time_samples=strata,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(9),
        t_min=t_min,
    )
    for value in (scored.value, masked_bound.value):
        assert abs(2 * value - mean) <= tolerance
    assert tolerance < 0.05 * mean


class _ZeroAtOne(ScoreModel):
    """Absorbing: the score of token 1 at position 0 is exactly 0 while the
    position is masked."""

    def log_score(self, x: Tensor, t: Tensor) -> Tensor:
        out = super().log_score(x, t).clone()
        out[:, 0, 1] = torch.where(x[:, 0] == MASK, -math.inf, out[:, 0, 1])
        return out


def test_a_zero_score_gives_inf_and_a_nan_standard_error() -> None:
    model = _ZeroAtOne(True, 0.3)
    task = ScoreEntropyLikelihoodBound(
        [[1, 0], [0, 2]], num_time_samples=4, num_replicates=3
    )
    result = evaluate_bound(model, task, generator=torch.Generator().manual_seed(0))
    assert result.metrics["score_entropy_nelbo"] == math.inf
    assert math.isnan(result.metrics["score_entropy_nelbo_standard_error"])
    assert result.metrics["score_entropy_perplexity_bound"] == math.inf
    assert result.per_example[0]["score_entropy_nelbo"] == math.inf
    # A score of 0 where the variational process has no rate is finite.
    assert math.isfinite(result.per_example[1]["score_entropy_nelbo"])
    record = json.loads(result.to_json())
    assert record["metrics"]["score_entropy_nelbo"] == "inf"
    assert record["metrics"]["score_entropy_nelbo_standard_error"] == "nan"


def test_a_nan_score_where_it_is_read_raises() -> None:
    class _NaN(ScoreModel):
        def log_score(self, x: Tensor, t: Tensor) -> Tensor:
            out = super().log_score(x, t).clone()
            out[:, 1, 0] = torch.where(x[:, 1] == MASK, math.nan, out[:, 1, 0])
            return out

    with pytest.raises(ValueError, match="NaN"):
        _score_entropy_nelbo(
            _NaN(True, 0.3),
            torch.tensor([(0, 1)]),
            num_time_samples=2,
            generator=torch.Generator().manual_seed(0),
        )


def test_the_names_of_the_bound_and_of_the_truncated_integral() -> None:
    model = ScoreModel(False, 0.25)
    ids = torch.tensor(SEQUENCES)
    bound = _score_entropy_nelbo(
        model, ids, num_time_samples=2, generator=torch.Generator().manual_seed(1)
    )
    assert not bound.truncated
    assert bound.nelbo == bound.value
    assert bound.perplexity_bound == pytest.approx(math.exp(bound.value))
    assert set(bound.to_dict()) == {
        "score_entropy_nelbo",
        "score_entropy_nelbo_standard_error",
        "score_entropy_bits_per_token",
        "score_entropy_perplexity_bound",
        "score_entropy_nelbo/prior",
        "score_entropy_nelbo/diffusion",
        "score_entropy_nelbo/diffusion_standard_error",
        "alpha_one",
        "num_replicates",
        "num_time_samples",
        "num_tokens",
        "t_min",
    }
    assert bound.to_dict()["score_entropy_nelbo"] == pytest.approx(
        bound.prior_term + bound.diffusion_term, rel=1e-12
    )
    truncated = _score_entropy_nelbo(
        model,
        ids,
        num_time_samples=2,
        generator=torch.Generator().manual_seed(1),
        t_min=0.01,
    )
    assert truncated.truncated
    for name in ("nelbo", "perplexity_bound"):
        with pytest.raises(ValueError, match="not a bound"):
            getattr(truncated, name)
    names = set(truncated.to_dict())
    assert names == {
        "truncated_score_entropy_nelbo",
        "truncated_score_entropy_nelbo_standard_error",
        "truncated_score_entropy_bits_per_token",
        "truncated_score_entropy_nelbo/prior",
        "truncated_score_entropy_nelbo/diffusion",
        "truncated_score_entropy_nelbo/diffusion_standard_error",
        "alpha_one",
        "num_replicates",
        "num_time_samples",
        "num_tokens",
        "t_min",
    }
    assert not any("bound" in name or name.startswith("score") for name in names)


# --- refusals ------------------------------------------------------------------------


class _Overriding(LogLinearInterpolatingSchedule):
    def alpha(self, t: Tensor) -> Tensor:
        return super().alpha(t)


class _NotAllMasks(MaskedDiffusion):
    def sample_prior(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return torch.zeros(shape, dtype=torch.long, device=device)


class _Structured:
    requires_network = ("attention_structure",)


def _with(absorbing: bool = True, eps: float = 0.3, **changes: Any) -> ScoreModel:
    model = ScoreModel(absorbing, eps)
    for name, value in changes.items():
        setattr(model, name, value)
    return model


REFUSALS: dict[str, tuple[Callable[[], Any], str]] = {
    "another process": (lambda: _with(process=object()), "MaskedDiffusion and Uniform"),
    "a representation": (
        lambda: _with(representation=torch.nn.Identity()),
        "representation",
    ),
    "log_probs under absorbing diffusion": (
        lambda: _with(parameterization=_ProvidesProbs()),
        "MaskedLikelihoodBound",
    ),
    "log_probs under uniform diffusion": (
        lambda: _with(False, 0.25, parameterization=_ProvidesProbs()),
        "DiscreteTimeLikelihoodBound",
    ),
    "eps = 0": (lambda: _with(eps=0.0), r"needs alpha\(1\) > 0"),
    "an overriding schedule": (
        lambda: _with(process=MaskedDiffusion(_Overriding(eps=0.3), MASK)),
        "overrides alpha",
    ),
    "an objective with a structure": (
        lambda: _with(objective=_Structured()),
        "attention structure",
    ),
    "a prior that is not all masks": (
        lambda: _with(process=_NotAllMasks(LogLinearInterpolatingSchedule(0.3), MASK)),
        "not all masks",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_refusals_come_before_any_draw(case: str) -> None:
    make_model, message = REFUSALS[case]
    model = make_model()
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with pytest.raises(IncompatibleComponentsError, match=message):
        _score_entropy_nelbo(
            model, torch.tensor([(0, 1)]), num_time_samples=2, generator=generator
        )
    with pytest.raises(IncompatibleComponentsError, match=message):
        _check_score_entropy_bound(model)
    assert torch.equal(generator.get_state(), state)
    assert model.calls == []


ARGUMENT_REFUSALS: dict[str, tuple[dict[str, Any], type[Exception], str]] = {
    "context under uniform diffusion": (
        {"absorbing": False, "target_mask": torch.tensor([[True, False]])},
        IncompatibleComponentsError,
        "absorbing diffusion only",
    ),
    "no stratum": ({"num_time_samples": 0}, ValueError, "at least 1"),
    "a boolean count": ({"num_time_samples": True}, TypeError, "an integer"),
    "no replicate": ({"num_replicates": 0}, ValueError, "at least 1"),
    "t_min of 1": ({"t_min": 1.0}, ValueError, r"t_min must be in \[0, 1\)"),
    "a negative t_min": ({"t_min": -0.1}, ValueError, r"t_min must be in \[0, 1\)"),
    "a row of context only": (
        {"target_mask": torch.tensor([[False, False]])},
        ValueError,
        "no target token",
    ),
    "the mask token": ({"ids": [(MASK, 0)]}, ValueError, "mask token"),
    "a token outside the vocabulary": (
        {"absorbing": False, "ids": [(0, CLEAN)]},
        ValueError,
        "outside the vocabulary",
    ),
    "float tokens": ({"ids": [(0.0, 1.0)]}, TypeError, "torch.long"),
}


@pytest.mark.parametrize("case", sorted(ARGUMENT_REFUSALS))
def test_argument_refusals_come_before_any_draw(case: str) -> None:
    given, error, message = ARGUMENT_REFUSALS[case]
    arguments = dict(given)
    absorbing = arguments.pop("absorbing", True)
    model = ScoreModel(absorbing, 0.3 if absorbing else 0.25)
    ids = torch.tensor(arguments.pop("ids", [(0, 1)]))
    arguments.setdefault("num_time_samples", 2)
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with pytest.raises(error, match=message):
        _score_entropy_nelbo(model, ids, generator=generator, **arguments)
    assert torch.equal(generator.get_state(), state)
    assert model.calls == []


# --- networks and the task ---------------------------------------------------------


def _tiny_sedd(graph: Literal["absorbing", "uniform"]) -> BoundMethod:
    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(
            vocab_size=6,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            time_conditioning=True,
        )
    )
    if graph == "absorbing":
        return sedd_method(mask_token_id=5, time_range=None).bind(network)
    return sedd_uniform_method(vocab_size=6).bind(network)


@pytest.mark.parametrize("graph", ["absorbing", "uniform"])
def test_a_sedd_network_on_the_total_noise_is_bounded(
    graph: Literal["absorbing", "uniform"],
) -> None:
    # The SEDD preset's network reads the total noise, finite at every time
    # with eps > 0; its float32 log-score is read in float64. The modes are
    # restored.
    model = _tiny_sedd(graph)
    model.train()
    ids = torch.tensor([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]])
    bound = _score_entropy_nelbo(
        model,
        ids,
        num_time_samples=4,
        num_replicates=2,
        generator=torch.Generator().manual_seed(0),
    )
    assert math.isfinite(bound.value) and bound.value > 0
    assert bool((bound.diffusion > 0).all())
    assert all(module.training for module in model.modules())
    if graph == "uniform":
        assert float(bound.prior.min()) > 0
    else:
        assert float(bound.prior.abs().max()) == 0.0


def test_the_task_records_the_estimand_and_its_counts() -> None:
    model = ScoreModel(False, 0.25)
    sequences = [[0, 1], [2, 0, 1], [2, 2], [1, 0, 0]]
    task = ScoreEntropyLikelihoodBound(sequences, num_time_samples=3, num_replicates=3)
    result = evaluate_bound(
        model, task, generator=torch.Generator().manual_seed(5), batch_size=4
    )
    arguments = result.conditions["task"]["arguments"]
    assert arguments == {
        "estimand": score_entropy_bound.ESTIMAND,
        "num_time_samples": 3,
        "num_replicates": 3,
        "t_min": 0.0,
        "with_target_masks": False,
    }
    assert "sampler" not in result.conditions
    metrics = result.metrics
    assert set(metrics) == {
        "score_entropy_nelbo",
        "score_entropy_nelbo_standard_error",
        "score_entropy_bits_per_token",
        "score_entropy_perplexity_bound",
        "score_entropy_nelbo/prior",
        "score_entropy_nelbo/diffusion",
        "score_entropy_nelbo/diffusion_standard_error",
        "target_tokens",
        "alpha_one",
    }
    assert metrics["target_tokens"] == 10.0
    assert metrics["alpha_one"] == pytest.approx(0.25, rel=1e-15)
    assert metrics["score_entropy_nelbo"] == pytest.approx(
        metrics["score_entropy_nelbo/prior"] + metrics["score_entropy_nelbo/diffusion"],
        rel=1e-12,
    )
    assert metrics["score_entropy_nelbo/prior"] > 0
    # The lengths are scored apart, without padding, in the order of their
    # first example: the same numbers as the estimator on each group.
    generator = torch.Generator().manual_seed(5)
    expected = {}
    for group in ([0, 2], [1, 3]):
        bound = _score_entropy_nelbo(
            model,
            torch.tensor([sequences[i] for i in group]),
            num_time_samples=3,
            num_replicates=3,
            generator=generator,
        )
        for i, value in zip(group, bound.per_sequence.tolist(), strict=True):
            expected[i] = value
    assert [row["score_entropy_nelbo"] for row in result.per_example] == [
        expected[i] for i in range(4)
    ]
    again = evaluate_bound(
        model, task, generator=torch.Generator().manual_seed(5), batch_size=4
    )
    assert again.to_json() == result.to_json()


def test_the_task_names_a_truncated_integral_as_such() -> None:
    task = ScoreEntropyLikelihoodBound(
        [[0, 1], [2, 0]],
        num_time_samples=2,
        num_replicates=2,
        target_masks=[[True, True], [False, True]],
        t_min=0.01,
    )
    result = evaluate_bound(
        ScoreModel(True, 0.3), task, generator=torch.Generator().manual_seed(0)
    )
    assert set(result.metrics) == {
        "truncated_score_entropy_nelbo",
        "truncated_score_entropy_nelbo_standard_error",
        "truncated_score_entropy_bits_per_token",
        "truncated_score_entropy_nelbo/prior",
        "truncated_score_entropy_nelbo/diffusion",
        "truncated_score_entropy_nelbo/diffusion_standard_error",
        "target_tokens",
        "alpha_one",
    }
    assert result.metrics["target_tokens"] == 3.0
    assert result.metrics["truncated_score_entropy_nelbo/prior"] == 0.0
    assert set(result.per_example[0]) == {
        "truncated_score_entropy_nelbo",
        "target_tokens",
    }
    arguments = result.conditions["task"]["arguments"]
    assert arguments["t_min"] == 0.01
    assert arguments["with_target_masks"] is True


def test_the_task_is_registered_and_takes_no_sampler() -> None:
    from dlmkit.evaluation import make_task, registered_tasks

    assert "score_entropy_likelihood_bound" in registered_tasks()
    task = make_task(
        "score_entropy_likelihood_bound", sequences=[[0, 1]], num_time_samples=2
    )
    assert isinstance(task, ScoreEntropyLikelihoodBound)
    sampler = AnalyticScoreSampler(LinearTimeGrid(4, t_end=0))
    with pytest.raises(ValueError, match="takes no sampler"):
        evaluate_bound(
            ScoreModel(True, 0.3),
            task,
            generator=torch.Generator(),
            sampler=sampler,
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"num_time_samples": 0}, "num_time_samples"),
        ({"num_replicates": 0}, "num_replicates"),
        ({"t_min": 1.0}, "t_min"),
        ({"target_masks": [[False, False]]}, "selects no token"),
        ({"target_masks": [[True]]}, "another length"),
    ],
)
def test_the_task_checks_its_arguments(arguments: dict[str, Any], message: str) -> None:
    values: dict[str, Any] = {"num_time_samples": 2, **arguments}
    with pytest.raises(ValueError, match=message):
        ScoreEntropyLikelihoodBound([[0, 1]], **values)


def test_a_time_whose_alpha_rounds_to_one_raises_with_the_remedy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Such a draw has a probability of the order of 1e-16; it is forced here.
    def tiny(offsets: Tensor, k: int, count: int, t_min: float) -> Tensor:
        return torch.full(offsets.shape, 1e-20, dtype=torch.float32)

    monkeypatch.setattr(score_entropy_bound, "stratified_times", tiny)
    with pytest.raises(ValueError, match=r"rounds to 1 in float64.*another seed"):
        _score_entropy_nelbo(
            ScoreModel(True, 0.3),
            torch.tensor([(0, 1)]),
            num_time_samples=1,
            generator=torch.Generator().manual_seed(0),
        )


def test_near_eps_one_alpha_rounds_to_one_at_small_times_and_t_min_avoids_it() -> None:
    # alpha(t) = 1 - (1 - eps) t rounds to 1 in float64 below about
    # 2^-54 / (1 - eps): 5.6e-5 at eps = 1 - 1e-12. With one stratum over
    # (0, 1], each row's time falls below it with probability about 5.6e-5;
    # among 2^17 rows the seeded draw meets such a time before any model
    # call, and the generator is not restored.
    eps = 1 - 1e-12
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    threshold = 2.0**-54 / (1 - eps)
    below = torch.tensor([0.9 * threshold], dtype=torch.float64)
    above = torch.tensor([1.1 * threshold], dtype=torch.float64)
    assert float(schedule.alpha(below)[0]) == 1.0
    assert float(schedule.alpha(above)[0]) < 1.0
    model = ScoreModel(True, eps)
    ids = torch.tensor([(0, 1)] * 2**17)
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with pytest.raises(
        ValueError, match=r"rounds to 1 in float64.*another seed.*raise t_min"
    ):
        _score_entropy_nelbo(
            model, ids, num_time_samples=1, num_replicates=1, generator=generator
        )
    assert model.calls == []
    assert not torch.equal(generator.get_state(), state)
    # A t_min above the threshold avoids it, and the result is named as a
    # truncated estimate.
    bound = _score_entropy_nelbo(
        model,
        ids[:4],
        num_time_samples=1,
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
        t_min=1e-4,
    )
    assert bound.truncated
    assert "truncated_score_entropy_nelbo" in bound.to_dict()
