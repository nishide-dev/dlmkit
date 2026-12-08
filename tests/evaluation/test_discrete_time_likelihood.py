"""The discrete-time likelihood bound of the chain of
``InterpolatingAncestralSampler``: exact enumeration of the chain and of the
bound on tiny state spaces, the estimator's draws, its convergence, its
refusals, its tie to the sampler's transition, its relation to the
continuous-time masked bound and to D3PM's ``nll_bound``, the task, and the
divergence of the continuous-time bound of uniform diffusion with a score
derived from a prediction that does not concentrate on ``x_t``.

The chain starts from the process's prior at ``t = 1`` and takes, on the
sampler's grid (its last time replaced by 0), the ideal transition
``p(x_s | x_t) = sum_v q(x_s | x_t, x_0 = v) p(v | x_t, t)``. The references
below are written from these definitions in float64 Python arithmetic,
independently of the library's functions."""

import itertools
import json
import math
from collections.abc import Callable
from decimal import Decimal, localcontext
from typing import Any

import pytest
import torch
from torch import Tensor

import dlmkit.evaluation.metrics.discrete_time as discrete_time
import dlmkit.samplers.interpolating as interpolating_sampler
from dlmkit.evaluation import (
    DiscreteTimeLikelihoodBound,
    check_discrete_time_bound,
    discrete_time_nelbo,
    evaluate,
)
from dlmkit.evaluation.metrics.discrete_time import (
    KL_ROUNDING_TOLERANCE,
    chain_schedule,
    chain_times,
    step_kl,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import posterior_kl
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.diffusion_language_model import DiffusionLanguageModelConfig
from dlmkit.objectives import D3PMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.processes.base import GenerativeProcess
from dlmkit.samplers import (
    AnalyticScoreSampler,
    InterpolatingAncestralSampler,
    MaskedAncestralSampler,
)
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.schedules.time_grids import TimeGrid
from dlmkit.types import DiffusionState, Prediction

CLEAN = 3  # the clean tokens 0, 1, 2
MASK = 3  # the mask token of absorbing diffusion
Pair = tuple[int, ...]  # a sequence of two tokens


class _Provides(Parameterization):
    """Declares the log-probabilities the stand-in predicts itself, and the
    zero mask probability the masked samplers require (it never puts
    probability on the mask)."""

    provides = ("log_probs",)
    guarantees = ("zero_mask_probability",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        raise AssertionError("the stand-in model predicts without it")


class _ProvidesUniform(_Provides):
    guarantees = ()


class Predictor:
    """A float64 predictor over the clean tokens that reads the time and the
    tokens: the logit of token ``v`` at position ``i`` is ``theta[i % 2][v] +
    gamma * (other positions showing v) + kappa * [x_t^i = v] + beta * t *
    [v = 1]``; the mask, under absorbing diffusion, gets probability 0. Its
    prediction does not concentrate on ``x_t`` as ``t -> 0``."""

    THETA = ((0.3, -0.2, 0.5), (-0.5, 0.4, 0.1))

    def __init__(
        self,
        absorbing: bool,
        eps: float,
        *,
        beta: float = 1.7,
        gamma: float = 0.9,
        kappa: float = 0.6,
    ) -> None:
        schedule = LogLinearInterpolatingSchedule(eps=eps)
        self.absorbing = absorbing
        self.eps = eps
        self.process: MaskedDiffusion | UniformDiffusion = (
            MaskedDiffusion(schedule, MASK)
            if absorbing
            else UniformDiffusion(schedule, CLEAN)
        )
        self.parameterization = _Provides() if absorbing else _ProvidesUniform()
        self.representation = None
        self.beta, self.gamma, self.kappa = beta, gamma, kappa
        self.calls: list[Tensor] = []

    def logits(self, x: Tensor, t: Tensor) -> Tensor:
        batch, length = x.shape
        size = CLEAN + 1 if self.absorbing else CLEAN
        theta = torch.tensor(self.THETA, dtype=torch.float64)
        theta = theta[torch.arange(length) % 2]
        shown = torch.stack([x == v for v in range(CLEAN)], dim=-1).to(torch.float64)
        others = shown.sum(dim=1, keepdim=True) - shown
        logits = torch.full((batch, length, size), -math.inf, dtype=torch.float64)
        logits[..., :CLEAN] = theta[None] + self.gamma * others + self.kappa * shown
        logits[..., 1] += self.beta * t.to(torch.float64).reshape(-1, 1)
        return logits

    def predict(self, state: DiffusionState) -> Prediction:
        self.calls.append(state.t.detach().clone())
        t = state.t.to(torch.float64).reshape(-1).expand(state.x.shape[0])
        return Prediction(log_probs=self.logits(state.x, t).log_softmax(dim=-1))


class UnevenGrid(TimeGrid):
    """A grid of unequal steps, ending at ``t_end`` (replaced by 0)."""

    def __init__(self, times: tuple[float, ...]) -> None:
        super().__init__()
        self.values = times

    def times(self, *, device: torch.device) -> Tensor:
        return torch.tensor(self.values, dtype=torch.float32, device=device)


UNEVEN = (1.0, 0.9, 0.5, 0.2, 0.05, 0.01, 0.0)


def _sampler(steps: int | tuple[float, ...]) -> InterpolatingAncestralSampler:
    if isinstance(steps, tuple):
        return InterpolatingAncestralSampler(UnevenGrid(steps))
    return InterpolatingAncestralSampler(LinearTimeGrid(steps, t_end=0))


# --- the definitions ------------------------------------------------------------------


class Chain:
    """Exact quantities of the chain of a stand-in on a sampler's grid, for
    one sequence ``x0`` of two positions, from the definitions.

    ``times`` are the chain's times ``t_T = 1 > ... > t_1`` (the float32 grid
    values) and ``t_0 = 0``; step ``i`` of the sampler (``i = 0 .. T - 1``)
    goes from ``times[i]`` to ``times[i + 1]``. ``alpha = 1 - (1 - eps) t``
    in float64. The variational process is ``q`` (uniform) or ``q~``
    (absorbing, ``alpha~ = (alpha - alpha(1)) / (1 - alpha(1))``)."""

    def __init__(self, model: Predictor, sampler: InterpolatingAncestralSampler):
        self.model = model
        grid = sampler.time_grid.times(device=torch.device("cpu"))
        self.times = [float(t) for t in grid[:-1].tolist()] + [0.0]
        self.steps = len(self.times) - 1
        eps = model.eps
        self.eps = eps
        self.alpha = [1.0 - (1.0 - eps) * t for t in self.times]
        self.absorbing = model.absorbing
        size = CLEAN + 1 if self.absorbing else CLEAN
        self.states = list(itertools.product(range(size), repeat=2))

    # Per position.

    def marginal(self, j: int, v: int, a: float) -> float:
        if self.absorbing:
            return a * (j == v) + (1 - a) * (j == MASK)
        return a * (j == v) + (1 - a) / CLEAN

    def variational_alpha(self, a: float) -> float:
        if not self.absorbing:
            return a
        a1 = self.alpha[0]
        return (a - a1) / (1 - a1)

    def posterior(self, k: int, j: int, v: int, a_s: float, a_t: float) -> float:
        """q(x_s = k | x_t = j, x_0 = v) by Bayes, from the marginals."""
        step = self.marginal(j, k, a_t / a_s)
        return step * self.marginal(k, v, a_s) / self.marginal(j, v, a_t)

    def transition(self, probs: list[float], j: int, a_s: float, a_t: float) -> list:
        """The chain's p(x_s = . | x_t = j) at one position, from the
        prediction ``probs`` over the clean tokens (carried over at a
        position whose prior probability is 0, an unmasked one)."""
        size = CLEAN + 1 if self.absorbing else CLEAN
        if self.absorbing and j != MASK:
            return [float(k == j) for k in range(size)]
        out = [0.0] * size
        for v in range(CLEAN):
            if self.marginal(j, v, a_t) > 0:
                for k in range(size):
                    out[k] += probs[v] * self.posterior(k, j, v, a_s, a_t)
        return out

    def predictions(self, i: int) -> dict[Pair, list[list[float]]]:
        x = torch.tensor(self.states)
        t = torch.full((len(self.states),), self.times[i], dtype=torch.float32)
        probs = self.model.logits(x, t).softmax(dim=-1)
        return {s: probs[n].tolist() for n, s in enumerate(self.states)}

    def joint_transition(
        self, i: int, preds: dict[Pair, list[list[float]]]
    ) -> dict[Pair, dict[Pair, float]]:
        """p(x_s | x_t) of step i for every joint state x_t."""
        a_t, a_s = self.alpha[i], self.alpha[i + 1]
        out = {}
        for x in self.states:
            per = [self.transition(preds[x][n], x[n], a_s, a_t) for n in range(2)]
            out[x] = {y: per[0][y[0]] * per[1][y[1]] for y in self.states}
        return out

    def nll(self, x0: Pair) -> float:
        """-log p(x0) of the chain, by the forward recursion over the joint
        states."""
        if self.absorbing:
            dist = {s: float(s == (MASK, MASK)) for s in self.states}
        else:
            dist = {s: 1.0 / len(self.states) for s in self.states}
        for i in range(self.steps):
            move = self.joint_transition(i, self.predictions(i))
            new = dict.fromkeys(self.states, 0.0)
            for x, px in dist.items():
                if px > 0:
                    for y, pxy in move[x].items():
                        new[y] += px * pxy
            dist = new
        return -math.log(dist[x0])

    def q(self, x: Pair, x0: Pair, i: int) -> float:
        a = self.variational_alpha(self.alpha[i])
        return self.marginal(x[0], x0[0], a) * self.marginal(x[1], x0[1], a)

    def step_kls(self, x0: Pair, i: int) -> dict[Pair, float]:
        """KL(q(x_s | x_t, x0) || p(x_s | x_t)) of step i, over the joint
        states (not as a sum over positions), for every x_t with q > 0."""
        move = self.joint_transition(i, self.predictions(i))
        a_t = self.variational_alpha(self.alpha[i])
        a_s = self.variational_alpha(self.alpha[i + 1])
        out = {}
        for x in self.states:
            if self.q(x, x0, i) == 0:
                continue
            kl = 0.0
            for y in self.states:
                qy = self.posterior(y[0], x[0], x0[0], a_s, a_t) * self.posterior(
                    y[1], x[1], x0[1], a_s, a_t
                )
                if qy > 0:
                    py = move[x][y]
                    kl += math.inf if py == 0 else qy * math.log(qy / py)
            out[x] = kl
        return out

    def prior(self, x0: Pair) -> float:
        a = self.variational_alpha(self.alpha[0])
        total = 0.0
        for v in x0:
            for k in range(CLEAN + self.absorbing):
                qk = self.marginal(k, v, a)
                pi = float(k == MASK) if self.absorbing else 1.0 / CLEAN
                if qk > 0:
                    total += qk * math.log(qk / pi)
        return total

    def moments(self, x0: Pair) -> list[tuple[float, float]]:
        """``(E[KL], E[KL^2])`` of each step ``i`` under ``x_t ~ q``."""
        out = []
        for i in range(self.steps):
            kls = self.step_kls(x0, i)
            e1 = sum(self.q(x, x0, i) * kl for x, kl in kls.items())
            e2 = sum(self.q(x, x0, i) * kl * kl for x, kl in kls.items())
            out.append((e1, e2))
        return out

    def bound(self, x0: Pair) -> dict[str, float]:
        moments = self.moments(x0)
        diffusion = sum(e1 for e1, _ in moments[:-1])
        reconstruction = moments[-1][0]
        prior = self.prior(x0)
        return {
            "prior": prior,
            "diffusion": diffusion,
            "reconstruction": reconstruction,
            "bound": prior + diffusion + reconstruction,
        }


SEQUENCES = list(itertools.product(range(CLEAN), repeat=2))
CASES = [(absorbing, eps) for absorbing in (False, True) for eps in (0.0, 0.25)]
GRIDS: list[int | tuple[float, ...]] = [1, 4, 16, UNEVEN]


def _id(value: object) -> str:
    return "uneven" if isinstance(value, tuple) else str(value)


# --- exact enumeration --------------------------------------------------------------


@pytest.mark.parametrize("grid", GRIDS, ids=_id)
@pytest.mark.parametrize(("absorbing", "eps"), CASES)
def test_the_bound_is_above_the_chains_likelihood(
    absorbing: bool, eps: float, grid: int | tuple[float, ...]
) -> None:
    chain = Chain(Predictor(absorbing, eps), _sampler(grid))
    for x0 in SEQUENCES:
        nll = chain.nll(x0)
        bound = chain.bound(x0)
        assert math.isfinite(bound["bound"])
        assert bound["bound"] >= nll - 1e-12
        if chain.steps == 1:
            assert bound["diffusion"] == 0.0
            if absorbing:
                # One step from all masks: the bound is the likelihood.
                assert bound["bound"] == pytest.approx(nll, rel=1e-12)
        if absorbing:
            assert bound["prior"] == 0.0
        elif eps > 0:
            assert bound["prior"] > 0.0
        else:
            assert bound["prior"] == pytest.approx(0.0, abs=1e-15)


def test_the_enumeration_table() -> None:
    # The numbers the documents quote for x0 = (0, 1): for absorbing
    # diffusion the gap is small and the chain and its bound do not depend
    # on eps (a time-conditioned predictor); for uniform diffusion with a
    # prediction that does not concentrate on x_t the diffusion term grows
    # with T while the likelihood does not.
    table = {}
    for absorbing, eps in CASES:
        for steps in (1, 4, 16, 64):
            chain = Chain(Predictor(absorbing, eps), _sampler(steps))
            table[absorbing, eps, steps] = (chain.nll((0, 1)), chain.bound((0, 1)))
    for eps in (0.0, 0.25):
        diffusion = [table[False, eps, s][1]["diffusion"] for s in (4, 16, 64)]
        assert diffusion[0] < diffusion[1] < diffusion[2]
        assert diffusion[2] - diffusion[1] > 0.5
        for steps in (1, 4, 16, 64):
            nll, bound = table[True, eps, steps]
            reference = table[True, 0.0, steps]
            assert nll == pytest.approx(reference[0], rel=1e-12)
            assert bound["bound"] == pytest.approx(reference[1]["bound"], rel=1e-12)
            assert bound["bound"] - nll < 0.05
    expected = {
        (False, 0.0, 1): (1.899713, 2.079011),
        (False, 0.25, 64): (2.038646, 5.913043),
        (True, 0.0, 16): (1.996779, 2.021139),
    }
    for key, (nll, bound) in expected.items():
        assert table[key][0] == pytest.approx(nll, abs=5e-7)
        assert table[key][1]["bound"] == pytest.approx(bound, abs=5e-7)


def _enumerated_states(chain: Chain, x0: Pair, i: int) -> list:
    return [x for x in chain.states if chain.q(x, x0, i) > 0]


@pytest.mark.parametrize("grid", [4, UNEVEN], ids=_id)
@pytest.mark.parametrize(("absorbing", "eps"), CASES)
def test_the_libraries_step_kls_and_prior_are_the_definitions(
    absorbing: bool, eps: float, grid: int | tuple[float, ...]
) -> None:
    # The estimator's per-draw value of each step (its schedule table, the
    # prediction at the grid time, step_kl) at every state x_t of positive
    # probability is the KL of the definitions; the prior term is the
    # definition's.
    model = Predictor(absorbing, eps)
    sampler = _sampler(grid)
    chain = Chain(model, sampler)
    times = chain_times(sampler, torch.device("cpu"))
    table, change = chain_schedule(model.process, times)
    size = CLEAN + absorbing
    log_pi = model.process.prior_log_probs(
        size, dtype=torch.float64, device=torch.device("cpu")
    )
    for x0 in SEQUENCES:
        for i in range(chain.steps):
            states = _enumerated_states(chain, x0, i)
            xt = torch.tensor(states)
            rows = len(states)
            t = times[i].expand(rows)
            log_probs = model.predict(DiffusionState(x=xt, t=t)).log_probs
            assert log_probs is not None
            values = tuple(table[i, n].expand(rows) for n in range(5))
            target = torch.ones(rows, 2, dtype=torch.bool)
            x0s = torch.tensor([x0] * rows)
            got = step_kl(log_probs, x0s, xt, values, log_pi, target)
            expected = chain.step_kls(x0, i)
            for n, x in enumerate(states):
                assert float(got[n]) == pytest.approx(expected[x], rel=1e-11, abs=1e-13)
            # The variational process changes a position with the
            # definition's probability.
            a = chain.variational_alpha(chain.alpha[i])
            assert float(change[i]) == pytest.approx(1 - a, rel=1e-13, abs=1e-16)
        bound = discrete_time_nelbo(
            model,
            torch.tensor([x0]),
            sampler=sampler,
            num_replicates=1,
            generator=torch.Generator().manual_seed(0),
        )
        assert float(bound.prior[0]) == pytest.approx(chain.prior(x0), rel=1e-13, abs=0)


# --- the estimator ------------------------------------------------------------------


def _replay(
    model: Predictor,
    chain: Chain,
    x0: Tensor,
    num_step_samples: int,
    num_replicates: int,
    generator: torch.Generator,
) -> tuple[list[list[float]], list[list[float]]]:
    """Each replicate's diffusion and reconstruction estimate of each row,
    drawn in the documented order and computed from the definitions."""
    steps = chain.steps
    count = steps - 1
    strata = [
        (k * count // num_step_samples, (k + 1) * count // num_step_samples)
        for k in range(num_step_samples)
    ]
    batch = x0.shape[0]
    rows = [tuple(int(v) for v in row) for row in x0.tolist()]
    kls = {(row, i): chain.step_kls(row, i) for row in set(rows) for i in range(steps)}

    def draw(i: int) -> list[Pair]:
        a = chain.variational_alpha(chain.alpha[i])
        u = torch.rand(x0.shape, dtype=torch.float64, generator=generator)
        if model.absorbing:
            new = torch.full_like(x0, MASK)
        else:
            new = torch.randint(0, CLEAN, x0.shape, generator=generator)
        xt = torch.where(u < 1 - a, new, x0)
        return [tuple(int(v) for v in row) for row in xt.tolist()]

    diffusion, reconstruction = [], []
    for _ in range(num_replicates):
        chosen = [
            torch.randint(first, end, (batch,), generator=generator).tolist()
            for first, end in strata
        ]
        totals = [0.0] * batch
        for (first, end), index in zip(strata, chosen, strict=True):
            # One draw of x_t per stratum, each row at its own step.
            u = torch.rand(x0.shape, dtype=torch.float64, generator=generator)
            new = (
                torch.full_like(x0, MASK)
                if model.absorbing
                else torch.randint(0, CLEAN, x0.shape, generator=generator)
            )
            for b in range(batch):
                i = index[b]
                a = chain.variational_alpha(chain.alpha[i])
                row = tuple(
                    int(new[b, n]) if float(u[b, n]) < 1 - a else rows[b][n]
                    for n in range(2)
                )
                totals[b] += (end - first) * kls[rows[b], i][row]
        diffusion.append(totals)
        last = draw(steps - 1)
        reconstruction.append([kls[rows[b], steps - 1][last[b]] for b in range(batch)])
    return diffusion, reconstruction


@pytest.mark.parametrize(("absorbing", "eps"), CASES)
@pytest.mark.parametrize(("grid", "strata"), [(4, 3), (16, 3), (UNEVEN, 2), (1, 0)])
def test_each_draw_is_replayed_from_the_definitions(
    absorbing: bool, eps: float, grid: int | tuple[float, ...], strata: int
) -> None:
    model = Predictor(absorbing, eps)
    sampler = _sampler(grid)
    chain = Chain(model, sampler)
    x0 = torch.tensor(SEQUENCES)
    generator = torch.Generator().manual_seed(7)
    replay = torch.Generator().manual_seed(7)
    bound = discrete_time_nelbo(
        model,
        x0,
        sampler=sampler,
        num_step_samples=strata,
        num_replicates=3,
        generator=generator,
    )
    diffusion, reconstruction = _replay(model, chain, x0, strata, 3, replay)
    assert torch.equal(generator.get_state(), replay.get_state())
    for got, expected in (
        (bound.diffusion, diffusion),
        (bound.reconstruction, reconstruction),
    ):
        torch.testing.assert_close(
            got, torch.tensor(expected, dtype=torch.float64), rtol=1e-11, atol=1e-13
        )
    prior = [chain.prior(row) for row in SEQUENCES]
    assert bound.prior.tolist() == pytest.approx(prior, rel=1e-13, abs=1e-15)
    expected = bound.prior[None] + bound.diffusion + bound.reconstruction
    assert torch.equal(bound.sequence_estimates, expected)
    assert torch.equal(bound.replicates, expected.sum(dim=1) / (2 * len(SEQUENCES)))
    assert bound.value == pytest.approx(float(bound.replicates.mean()), rel=1e-15)
    assert bound.num_steps == chain.steps
    assert bound.num_step_samples == strata
    assert bound.times == tuple(chain.times)
    assert bound.absorbing is absorbing
    assert bound.alpha_one == chain.alpha[0]


@pytest.mark.parametrize(("absorbing", "eps"), CASES)
def test_the_estimate_converges_to_the_exact_bound(absorbing: bool, eps: float) -> None:
    # With every contribution finite the estimator's variance is finite;
    # its exact value comes from the enumeration (each stratum's step and
    # x_t, and the reconstruction's x_t, are independent), and Chebyshev's
    # inequality at delta = 1e-3 gives the tolerance of the mean of N rows.
    model = Predictor(absorbing, eps)
    sampler = _sampler(16)
    chain = Chain(model, sampler)
    x0 = (0, 1)
    rows, replicates, strata = 2048, 10, 3
    bound = discrete_time_nelbo(
        model,
        torch.tensor([x0] * rows),
        sampler=sampler,
        num_step_samples=strata,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(3),
    )
    moments = chain.moments(x0)
    count = chain.steps - 1
    variance = moments[-1][1] - moments[-1][0] ** 2
    for k in range(strata):
        first, end = k * count // strata, (k + 1) * count // strata
        size = end - first
        mean = sum(moments[i][0] for i in range(first, end)) / size
        second = sum(moments[i][1] for i in range(first, end)) / size
        variance += size**2 * (second - mean**2)
    samples = rows * replicates
    tolerance = math.sqrt(variance / (samples * 1e-3))
    exact = chain.bound(x0)
    estimate = float(bound.sequence_estimates.mean())
    assert abs(estimate - exact["bound"]) <= tolerance
    assert tolerance < 0.15 * exact["bound"]
    # Per token, as the result reports it.
    assert bound.value == pytest.approx(estimate / 2, rel=1e-12)


def test_one_step_has_no_diffusion_term_and_is_exact_for_absorbing() -> None:
    sampler = _sampler(1)
    model = Predictor(True, 0.25)
    chain = Chain(model, sampler)
    bound = discrete_time_nelbo(
        model,
        torch.tensor(SEQUENCES),
        sampler=sampler,
        num_replicates=3,
        generator=torch.Generator().manual_seed(0),
    )
    assert bound.num_steps == 1
    assert bound.num_step_samples == 0
    assert torch.equal(
        bound.diffusion, torch.zeros(3, len(SEQUENCES), dtype=torch.float64)
    )
    # Every target is masked at t = 1: each replicate is the likelihood.
    for n, x0 in enumerate(SEQUENCES):
        assert bound.sequence_estimates[:, n].tolist() == pytest.approx(
            [chain.nll(x0)] * 3, rel=1e-12
        )
    assert bound.standard_error == pytest.approx(0.0, abs=1e-15)
    for strata in (1, -1):
        with pytest.raises(ValueError, match=r"num_step_samples must be in \[0, 0\]"):
            discrete_time_nelbo(
                model,
                torch.tensor(SEQUENCES),
                sampler=sampler,
                num_step_samples=strata,
                generator=torch.Generator(),
            )


class _ZeroAt(Predictor):
    """Gives token 1 at position 0 probability exactly 0 while the position
    is masked (absorbing) or always (uniform)."""

    def predict(self, state: DiffusionState) -> Prediction:
        log_probs = super().predict(state).log_probs
        assert log_probs is not None
        log_probs = log_probs.clone()
        log_probs[:, 0, 1] = -math.inf
        return Prediction(log_probs=log_probs.log_softmax(dim=-1))


@pytest.mark.parametrize("absorbing", [False, True])
def test_a_zero_probability_gives_inf_and_a_nan_standard_error(absorbing: bool) -> None:
    model = _ZeroAt(absorbing, 0.0)
    task = DiscreteTimeLikelihoodBound(
        [[1, 0], [0, 2]], sampler=_sampler(4), num_replicates=3
    )
    result = evaluate(model, task, generator=torch.Generator().manual_seed(0))
    assert result.metrics["discrete_time_nelbo"] == math.inf
    assert math.isnan(result.metrics["discrete_time_nelbo_standard_error"])
    assert result.metrics["discrete_time_perplexity_bound"] == math.inf
    assert result.per_example[0]["discrete_time_nelbo"] == math.inf
    assert math.isfinite(result.per_example[1]["discrete_time_nelbo"])
    record = json.loads(result.to_json())
    assert record["metrics"]["discrete_time_nelbo"] == "inf"
    assert record["metrics"]["discrete_time_nelbo_standard_error"] == "nan"


class _GarbageWhenShown(Predictor):
    """Absorbing: at an unmasked position the prediction is not read; this
    one puts probability 0 on the shown token there."""

    def predict(self, state: DiffusionState) -> Prediction:
        log_probs = super().predict(state).log_probs
        assert log_probs is not None
        shown = state.x != MASK
        hit = torch.nn.functional.one_hot(state.x.clamp(max=CLEAN - 1), CLEAN + 1)
        garbage = torch.where(hit.bool(), -math.inf, log_probs)
        garbage[..., MASK] = -math.inf
        garbage = garbage.log_softmax(dim=-1)
        return Prediction(log_probs=torch.where(shown[..., None], garbage, log_probs))


def test_unmasked_positions_contribute_exactly_zero() -> None:
    sampler = _sampler(4)
    ids = torch.tensor(SEQUENCES)
    plain = discrete_time_nelbo(
        Predictor(True, 0.0),
        ids,
        sampler=sampler,
        num_replicates=2,
        generator=torch.Generator().manual_seed(1),
    )
    garbage = discrete_time_nelbo(
        _GarbageWhenShown(True, 0.0),
        ids,
        sampler=sampler,
        num_replicates=2,
        generator=torch.Generator().manual_seed(1),
    )
    assert torch.equal(plain.sequence_estimates, garbage.sequence_estimates)
    assert bool(torch.isfinite(garbage.sequence_estimates).all())


# --- numerics of the step KL ----------------------------------------------------------


def _decimal_step_kl(probs: list[Decimal], xt: int) -> float:
    """KL(q(x_s | x_t, x_0 = 0) || p(x_s | x_t)) of one position of uniform
    diffusion (V = 3) from t = 0.5 to s = 0.25 (eps = 0), in 60-digit
    decimal arithmetic."""
    with localcontext(prec=60):
        a_s, a_t = Decimal(3) / 4, Decimal(1) / 2
        third = Decimal(1) / 3

        def marginal(j: int, v: int, a: Decimal) -> Decimal:
            return a * (j == v) + (1 - a) * third

        def posterior(k: int, j: int, v: int) -> Decimal:
            step = marginal(j, k, a_t / a_s)
            return step * marginal(k, v, a_s) / marginal(j, v, a_t)

        total = Decimal(0)
        for k in range(CLEAN):
            qk = posterior(k, xt, 0)
            pk = sum(probs[v] * posterior(k, xt, v) for v in range(CLEAN))
            if qk > 0:
                total += qk * (qk / pk).ln()
        return float(total)


@pytest.mark.parametrize("gap", [0.0, 1e-12, 1e-8, 1e-4])
def test_near_zero_step_kls_are_accurate_and_not_negative(gap: float) -> None:
    # Uniform diffusion, V = 3, one position, step from t = 0.5 to s = 0.25:
    # a prediction that puts 1 - gap on x0 has a KL of order gap^2 (0 for a
    # one-hot prediction, where p is q). It is compared with the same KL in
    # 60-digit decimal arithmetic: the difference is float64 rounding
    # (observed at most 4.4e-14, at gap = 1e-4), and no value is negative.
    model = Predictor(False, 0.0)
    times = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32)
    table, _ = chain_schedule(model.process, times)
    values = tuple(table[1, n].reshape(1) for n in range(5))
    log_pi = torch.full((CLEAN,), -math.log(CLEAN), dtype=torch.float64)
    x0 = torch.tensor([[0]])
    target = torch.ones(1, 1, dtype=torch.bool)
    with localcontext(prec=60):
        probs = [1 - Decimal(gap), Decimal(gap) / 2, Decimal(gap) / 2]
        logs = [float(p.ln()) if p > 0 else -math.inf for p in probs]
    for xt in range(CLEAN):
        got = float(
            step_kl(
                torch.tensor([[logs]]),
                x0,
                torch.tensor([[xt]]),
                values,
                log_pi,
                target,
            )
        )
        exact = _decimal_step_kl(probs, xt)
        assert got >= 0.0
        assert abs(got - exact) <= 1e-13
        if gap == 0.0:
            assert got == 0.0


def _decimal_reference_kl(
    log_probs: list[float],
    x0: int,
    xt: int,
    values: tuple[float, ...],
    absorbing: bool,
) -> Decimal:
    """KL(q(x_s | x_t, x_0) || p(x_s | x_t)) of one position, with the
    schedule values and log-probabilities as given (the prediction
    renormalized), in 120-digit decimal arithmetic in the log domain (no
    exponent underflows). An unmasked position under absorbing diffusion is
    carried over by both, a KL of 0."""
    size = len(log_probs)
    if absorbing and xt != size - 1:
        return Decimal(0)
    with localcontext(prec=120, Emin=-(10**17), Emax=10**17):
        a_s, b_s, a_t, b_t, drop = (Decimal(v) for v in values)

        def pi(k: int) -> Decimal:
            return Decimal(k == size - 1) if absorbing else Decimal(1) / size

        def marginal(j: int, v: int, a: Decimal, b: Decimal) -> Decimal:
            return a * (j == v) + b * pi(j)

        def posterior(k: int, v: int) -> Decimal:
            step = a_t / a_s * (xt == k) + drop / a_s * pi(xt)
            return step * marginal(k, v, a_s, b_s) / marginal(xt, v, a_t, b_t)

        def logsumexp(terms: list[Decimal]) -> Decimal:
            top = max(terms)
            return top + sum(((x - top).exp() for x in terms), Decimal(0)).ln()

        logs = [Decimal(v) for v in log_probs if math.isfinite(v)]
        total = logsumexp(logs)
        normal = [Decimal(v) - total if math.isfinite(v) else None for v in log_probs]
        kl = Decimal(0)
        for k in range(size):
            qk = posterior(k, x0)
            if qk == 0:
                continue
            terms = [
                lv + posterior(k, v).ln()
                for v, lv in enumerate(normal)
                if lv is not None
                and marginal(xt, v, a_t, b_t) > 0
                and posterior(k, v) > 0
            ]
            kl += qk * (qk.ln() - logsumexp(terms))
        return kl


@pytest.mark.parametrize("absorbing", [False, True])
@pytest.mark.parametrize("eps", [0.0, 1 - 1e-6])
@pytest.mark.parametrize(
    "times",
    [
        (1.0, 0.5),
        (1.0, 1 - 2**-23),
        (0.5, 0.5 - 2**-24),
        (2**-20, 2**-21),
        (1e-30, 0.0),
    ],
)
def test_step_kls_with_extreme_log_probabilities_and_schedules(
    monkeypatch: pytest.MonkeyPatch,
    absorbing: bool,
    eps: float,
    times: tuple[float, float],
) -> None:
    # Log-probabilities as far from 0 as a float32 or float64 prediction can
    # hold (-1000, -1e30, -3.4e38), with x0 the likely token (KLs near 0,
    # where a negative residual could arise) and the unlikely one (KLs of
    # that size), on steps near t = 1, of 2^-24 near t = 0.5, near t = 0 and
    # to 0, with eps up to 1 - 1e-6. The raw per-position values (before the
    # clamp) agree with a 120-digit reference within 1e-13 (relative to
    # values above 1); measured: residuals of at most 3.6e-15 in magnitude.
    seen: list[float] = []

    def spy(*args: Any) -> Tensor:
        out = posterior_kl(*args)
        seen.extend(out.tolist())
        return out

    monkeypatch.setattr(discrete_time, "posterior_kl", spy)
    size = 5 if absorbing else 4
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    t, s = (torch.tensor([v], dtype=torch.float64) for v in times)
    one_minus_t = schedule.one_minus_alpha(t)
    one_minus_s = (
        schedule.one_minus_alpha(s)
        if times[1] > 0
        else torch.zeros(1, dtype=torch.float64)
    )
    alpha_s = schedule.alpha(s) if times[1] > 0 else torch.ones(1, dtype=torch.float64)
    values = (
        alpha_s,
        one_minus_s,
        schedule.alpha(t),
        one_minus_t,
        one_minus_t - one_minus_s,
    )
    log_pi = torch.full((size,), -math.log(size), dtype=torch.float64)
    if absorbing:
        log_pi = torch.full((size,), -math.inf, dtype=torch.float64)
        log_pi[size - 1] = 0.0
    clean = size - 1 if absorbing else size
    for far in (-1000.0, -1e30, -3.4e38):
        for dtype in (torch.float32, torch.float64):
            logits = torch.full((size,), far, dtype=dtype)
            logits[0] = 0.0
            if absorbing:
                logits[size - 1] = -math.inf
            log_probs = logits.log_softmax(dim=-1)
            for x0 in (0, 1):
                for xt in [size - 1] if absorbing else range(clean):
                    seen.clear()
                    got = step_kl(
                        log_probs.reshape(1, 1, size),
                        torch.tensor([[x0]]),
                        torch.tensor([[xt]]),
                        values,
                        log_pi,
                        torch.ones(1, 1, dtype=torch.bool),
                    )
                    exact = _decimal_reference_kl(
                        log_probs.double().tolist(),
                        x0,
                        xt,
                        tuple(float(v) for v in values),
                        absorbing,
                    )
                    (raw,) = seen
                    assert raw > -1e-13
                    assert abs(raw - float(exact)) <= 1e-13 * max(1.0, float(exact))
                    assert float(got[0]) == max(raw, 0.0)


def test_a_meaningfully_negative_kl_raises_and_rounding_is_set_to_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Predictor(False, 0.0)
    sampler = _sampler(4)
    ids = torch.tensor([(0, 1)])

    def returning(value: float) -> Callable[..., Tensor]:
        def fake(log_probs: Tensor, *args: Any) -> Tensor:
            return torch.full((log_probs.shape[0],), value, dtype=torch.float64)

        return fake

    monkeypatch.setattr(
        discrete_time, "posterior_kl", returning(-KL_ROUNDING_TOLERANCE / 2)
    )
    bound = discrete_time_nelbo(
        model, ids, sampler=sampler, num_replicates=1, generator=torch.Generator()
    )
    assert float(bound.diffusion.min()) == 0.0
    assert float(bound.reconstruction.min()) == 0.0
    monkeypatch.setattr(discrete_time, "posterior_kl", returning(-1e-9))
    with pytest.raises(
        RuntimeError, match="the tolerance for its float64 rounding: a numerical failure"
    ):
        discrete_time_nelbo(
            model, ids, sampler=sampler, num_replicates=1, generator=torch.Generator()
        )


def test_the_raw_step_kls_of_the_tests_stay_within_the_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every per-position KL that posterior_kl returned for both families,
    # before the clamp, is above -1e-14, far inside -KL_ROUNDING_TOLERANCE,
    # with a prediction sharply concentrated on x_t (kappa = 40), whose step
    # KLs are near 0 where x_t = x0 under uniform diffusion.
    seen: list[float] = []

    def spy(*args: Any) -> Tensor:
        out = posterior_kl(*args)
        seen.extend(out.tolist())
        return out

    monkeypatch.setattr(discrete_time, "posterior_kl", spy)
    for absorbing, eps in CASES:
        model = Predictor(absorbing, eps, kappa=40.0, gamma=0.0, beta=0.0)
        discrete_time_nelbo(
            model,
            torch.tensor(SEQUENCES),
            sampler=_sampler(16),
            num_replicates=2,
            generator=torch.Generator().manual_seed(0),
        )
    assert min(seen) > -KL_ROUNDING_TOLERANCE
    assert min(seen) > -1e-14


# --- refusals ------------------------------------------------------------------------


class _LogScore(Parameterization):
    provides = ("log_score",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        raise AssertionError


class _NoGuarantee(_Provides):
    guarantees = ()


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


class _SubclassSampler(InterpolatingAncestralSampler):
    pass


def _with(**changes: Any) -> Predictor:
    model = Predictor(changes.pop("absorbing", True), 0.0)
    for name, value in changes.items():
        setattr(model, name, value)
    return model


REFUSALS: dict[str, tuple[Callable[[], Any], Callable[[], Any], str]] = {
    "analytic sampler": (
        lambda: _with(),
        lambda: AnalyticScoreSampler(LinearTimeGrid(4, t_end=0)),
        "InterpolatingAncestralSampler",
    ),
    "masked sampler": (
        lambda: _with(),
        lambda: MaskedAncestralSampler(LinearTimeGrid(4, t_end=0)),
        "InterpolatingAncestralSampler",
    ),
    "a subclass of the sampler": (
        lambda: _with(),
        lambda: _SubclassSampler(LinearTimeGrid(4, t_end=0)),
        "that class itself",
    ),
    "another process": (
        lambda: _with(process=object()),
        lambda: _sampler(4),
        "MaskedDiffusion and UniformDiffusion",
    ),
    "a representation": (
        lambda: _with(representation=torch.nn.Identity()),
        lambda: _sampler(4),
        "representation",
    ),
    "a score parameterization": (
        lambda: _with(parameterization=_LogScore()),
        lambda: _sampler(4),
        "does not provide log_probs",
    ),
    "an overriding schedule": (
        lambda: _with(process=MaskedDiffusion(_Overriding(eps=0.0), MASK)),
        lambda: _sampler(4),
        "overrides alpha",
    ),
    "no zero mask probability": (
        lambda: _with(parameterization=_NoGuarantee()),
        lambda: _sampler(4),
        "zero_mask_probability",
    ),
    "an objective with a structure": (
        lambda: _with(objective=_Structured()),
        lambda: _sampler(4),
        "attention structure",
    ),
    "a prior that is not all masks": (
        lambda: _with(
            process=_NotAllMasks(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        ),
        lambda: _sampler(4),
        "not all masks",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_refusals_come_before_any_draw(case: str) -> None:
    make_model, make_sampler, message = REFUSALS[case]
    model, sampler = make_model(), make_sampler()
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with pytest.raises(IncompatibleComponentsError, match=message):
        discrete_time_nelbo(
            model, torch.tensor([(0, 1)]), sampler=sampler, generator=generator
        )
    with pytest.raises(IncompatibleComponentsError, match=message):
        check_discrete_time_bound(model, sampler)
    assert torch.equal(generator.get_state(), state)
    assert getattr(model, "calls", []) == []


ARGUMENT_REFUSALS: dict[str, tuple[dict[str, Any], type[Exception], str]] = {
    "context under uniform diffusion": (
        {"absorbing": False, "target_mask": torch.tensor([[True, False]])},
        IncompatibleComponentsError,
        "absorbing diffusion only",
    ),
    "too many strata": (
        {"num_step_samples": 4},
        ValueError,
        r"num_step_samples must be in \[1, 3\]",
    ),
    "no stratum": ({"num_step_samples": 0}, ValueError, r"must be in \[1, 3\]"),
    "a boolean count": ({"num_step_samples": True}, TypeError, "an integer"),
    "no replicate": ({"num_replicates": 0}, ValueError, "at least 1"),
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
}


@pytest.mark.parametrize("case", sorted(ARGUMENT_REFUSALS))
def test_argument_refusals_come_before_any_draw(case: str) -> None:
    given, error, message = ARGUMENT_REFUSALS[case]
    arguments = dict(given)
    model = Predictor(arguments.pop("absorbing", True), 0.0)
    ids = torch.tensor(arguments.pop("ids", [(0, 1)]))
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with pytest.raises(error, match=message):
        discrete_time_nelbo(
            model, ids, sampler=_sampler(4), generator=generator, **arguments
        )
    assert torch.equal(generator.get_state(), state)
    assert model.calls == []


def _prompted(chain: Chain, x0: Pair, context: int) -> dict[str, Any]:
    """The chain with position ``context`` fixed to ``x0[context]`` (the
    sampler's prompt) and the other position the target, from the
    definitions: its exact negative log-likelihood of the target, and the
    bound's step moments ``(E[KL], E[KL^2])`` under ``q~`` of the target
    alone (a fixed position has the same point mass under ``q~`` and ``p``,
    and the conditioned process's prior term is 0)."""
    target = 1 - context

    def state(j: int) -> Pair:
        return (j, x0[1]) if target == 0 else (x0[0], j)

    dist = {MASK: 1.0}
    moments = []
    for i in range(chain.steps):
        preds = chain.predictions(i)
        a_t, a_s = chain.alpha[i], chain.alpha[i + 1]
        moves = {
            j: chain.transition(preds[state(j)][target], j, a_s, a_t)
            for j in range(MASK + 1)
        }
        new: dict[int, float] = {}
        for j, pj in dist.items():
            for k, pk in enumerate(moves[j]):
                new[k] = new.get(k, 0.0) + pj * pk
        dist = new
        qa_t = chain.variational_alpha(a_t)
        qa_s = chain.variational_alpha(a_s)
        e1 = e2 = 0.0
        for j in (x0[target], MASK):
            qj = chain.marginal(j, x0[target], qa_t)
            if qj == 0:
                continue
            q = [chain.posterior(k, j, x0[target], qa_s, qa_t) for k in range(MASK + 1)]
            kl = sum(
                qk * math.log(qk / pk)
                for qk, pk in zip(q, moves[j], strict=True)
                if qk > 0
            )
            e1 += qj * kl
            e2 += qj * kl * kl
        moments.append((e1, e2))
    return {
        "nll": -math.log(dist[x0[target]]),
        "bound": sum(e1 for e1, _ in moments),
        "moments": moments,
    }


@pytest.mark.parametrize("grid", GRIDS, ids=_id)
@pytest.mark.parametrize("eps", [0.0, 0.25])
def test_the_prompted_chains_bound_is_above_its_conditional_likelihood(
    eps: float, grid: int | tuple[float, ...]
) -> None:
    # With a target mask under absorbing diffusion the bound is for the
    # targets' likelihood under the prompt-conditioned chain (the context
    # fixed as the sampler's prompt), not under the unconditional chain:
    # enumerated for every sequence and either position as context, it is
    # at or above that conditional likelihood (equal at one step), and the
    # estimator's exact expectation (its step KLs over every state of the
    # target) is that bound.
    model = Predictor(True, eps)
    sampler = _sampler(grid)
    chain = Chain(model, sampler)
    times = chain_times(sampler, torch.device("cpu"))
    table, _ = chain_schedule(model.process, times)
    log_pi = model.process.prior_log_probs(
        CLEAN + 1, dtype=torch.float64, device=torch.device("cpu")
    )
    for x0 in SEQUENCES:
        for context in (0, 1):
            exact = _prompted(chain, x0, context)
            assert exact["bound"] >= exact["nll"] - 1e-12
            if chain.steps == 1:
                assert exact["bound"] == pytest.approx(exact["nll"], rel=1e-12)
            target = torch.tensor([[context != 0, context != 1]] * 2)
            expectation = 0.0
            for i in range(chain.steps):
                a = chain.variational_alpha(chain.alpha[i])
                states = [
                    j
                    for j in (x0[1 - context], MASK)
                    if chain.marginal(j, x0[1 - context], a) > 0
                ]
                rows = len(states)
                xt = torch.tensor(
                    [[j, x0[1]] if context == 1 else [x0[0], j] for j in states]
                )
                log_probs = model.predict(
                    DiffusionState(x=xt, t=times[i].expand(rows))
                ).log_probs
                assert log_probs is not None
                kls = step_kl(
                    log_probs,
                    torch.tensor([x0] * rows),
                    xt,
                    tuple(table[i, n].expand(rows) for n in range(5)),
                    log_pi,
                    target[:rows],
                )
                weights = [chain.marginal(j, x0[1 - context], a) for j in states]
                expectation += sum(
                    w * float(kl) for w, kl in zip(weights, kls, strict=True)
                )
            assert expectation == pytest.approx(exact["bound"], rel=1e-11, abs=1e-13)


def test_the_estimator_converges_to_the_prompted_chains_bound() -> None:
    # Every step evaluated once per replicate (K = T - 1): the variance is
    # the sum of the steps' variances; Chebyshev at delta = 1e-3.
    model = Predictor(True, 0.25)
    sampler = _sampler(4)
    chain = Chain(model, sampler)
    x0, rows, replicates = (2, 1), 8192, 4
    bound = discrete_time_nelbo(
        model,
        torch.tensor([x0] * rows),
        sampler=sampler,
        target_mask=torch.tensor([[True, False]] * rows),
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(0),
    )
    assert bound.num_tokens == rows
    exact = _prompted(chain, x0, context=1)
    variance = sum(e2 - e1 * e1 for e1, e2 in exact["moments"])
    tolerance = math.sqrt(variance / (rows * replicates * 1e-3))
    estimate = float(bound.sequence_estimates.mean())
    assert abs(estimate - exact["bound"]) <= tolerance
    assert tolerance < 0.1 * exact["bound"]


# --- the tie to the sampler ----------------------------------------------------------


def _record_sampler(
    monkeypatch: pytest.MonkeyPatch,
    model: Any,
    sampler: InterpolatingAncestralSampler,
    rows: int,
    length: int,
) -> list[tuple[Tensor, tuple[Tensor, ...], Tensor, Tensor]]:
    """``(x_t, the five schedule values, log p(x_s | x_t), log_probs)`` of
    every step of one ``sample`` call."""
    calls: list[tuple[Tensor, tuple[Tensor, ...], Tensor, Tensor]] = []
    original = interpolating_sampler.reverse_log_probs

    def spy(log_probs: Tensor, xt: Tensor, *rest: Tensor) -> Tensor:
        out = original(log_probs, xt, *rest)
        calls.append((xt.clone(), tuple(r.clone() for r in rest[:5]), out, log_probs))
        return out

    monkeypatch.setattr(interpolating_sampler, "reverse_log_probs", spy)
    sampler.sample(
        model,
        batch_size=rows,
        seq_len=length,
        generator=torch.Generator().manual_seed(0),
    )
    monkeypatch.undo()
    return calls


@pytest.mark.parametrize(("absorbing", "eps"), CASES)
def test_the_estimators_transition_is_the_samplers(
    monkeypatch: pytest.MonkeyPatch, absorbing: bool, eps: float
) -> None:
    # Run the real sampler, record the transition it draws from at each
    # step, and compare its probabilities with the chain of the definitions
    # and the estimator's step KL with the KL to the recorded transition.
    model = Predictor(absorbing, eps)
    sampler = _sampler(UNEVEN)
    chain = Chain(model, sampler)
    calls = _record_sampler(monkeypatch, model, sampler, rows=32, length=2)
    assert len(calls) == chain.steps
    times = chain_times(sampler, torch.device("cpu"))
    table, _ = chain_schedule(model.process, times)
    # The network read the grid times, in order.
    assert [float(t[0]) for t in model.calls] == chain.times[:-1]
    log_pi = model.process.prior_log_probs(
        CLEAN + absorbing, dtype=torch.float64, device=torch.device("cpu")
    )
    for i, (xt, values, log_transition, log_probs) in enumerate(calls):
        # The sampler's schedule values are the estimator's.
        for n in range(5):
            assert torch.equal(values[n], table[i, n].expand(32))
        moves = chain.joint_transition(i, chain.predictions(i))
        probs = log_transition.exp()
        for b, row in enumerate(xt.tolist()):
            for n in range(2):
                per = [
                    sum(p for y, p in moves[tuple(row)].items() if y[n] == k)
                    for k in range(CLEAN + absorbing)
                ]
                assert probs[b, n].tolist() == pytest.approx(per, abs=1e-14)
        for x0 in SEQUENCES:
            rows = [
                b for b, row in enumerate(xt.tolist()) if chain.q(tuple(row), x0, i) > 0
            ]
            if not rows:
                continue
            index = torch.tensor(rows)
            got = step_kl(
                log_probs[index],
                torch.tensor([x0] * len(rows)),
                xt[index],
                tuple(table[i, n].expand(len(rows)) for n in range(5)),
                log_pi,
                torch.ones(len(rows), 2, dtype=torch.bool),
            )
            a_t = chain.variational_alpha(chain.alpha[i])
            a_s = chain.variational_alpha(chain.alpha[i + 1])
            for m, b in enumerate(rows):
                row = xt[b].tolist()
                kl = 0.0
                for n in range(2):
                    for k in range(CLEAN + absorbing):
                        qk = chain.posterior(k, row[n], x0[n], a_s, a_t)
                        if qk > 0:
                            kl += qk * (math.log(qk) - float(log_transition[b, n, k]))
                assert float(got[m]) == pytest.approx(kl, rel=1e-10, abs=1e-12)


def _tiny_masked() -> DiffusionLanguageModel:
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=6,
        schedule=LogLinearInterpolatingSchedule(eps=1e-3),
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        time_conditioning=True,
    )
    return DiffusionLanguageModel(config)


def _tiny_uniform(time_input: str = "t") -> DiffusionLanguageModel:
    torch.manual_seed(0)
    config = DiffusionLanguageModelConfig(
        network=DDiTConfig(
            vocab_size=5,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            dropout=0.1,
            time_conditioning=True,
        ),
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.1), 5),
        parameterization=SoftmaxParameterization(),
        objective=D3PMObjective(num_steps=8, aux_weight=0.0),
        time_input=time_input,
    )
    return DiffusionLanguageModel(config)


@pytest.mark.parametrize("make", [_tiny_masked, _tiny_uniform])
def test_a_float32_networks_transition_matches_the_samplers_within_rounding(
    monkeypatch: pytest.MonkeyPatch, make: Callable[[], DiffusionLanguageModel]
) -> None:
    # A DDiT predicts in float32; the sampler computes its transition in
    # float32, the estimator's ideal one in float64 from the renormalized
    # prediction. They agree within float32 rounding.
    model = make()
    model.train()
    sampler = _sampler(8)
    calls = _record_sampler(monkeypatch, model, sampler, rows=4, length=5)
    times = chain_times(sampler, torch.device("cpu"))
    table, _ = chain_schedule(model.process, times)
    size = calls[0][3].shape[-1]
    process = model.process
    assert isinstance(process, MaskedDiffusion | UniformDiffusion)
    log_pi = process.prior_log_probs(
        size, dtype=torch.float64, device=torch.device("cpu")
    )
    for i, (xt, _, log_transition, log_probs) in enumerate(calls):
        assert log_probs.dtype == torch.float32
        ideal = interpolating_sampler.reverse_log_probs(
            log_probs.double().log_softmax(dim=-1),
            xt,
            *(table[i, n].expand(4) for n in range(5)),
            log_pi,
        )
        assert torch.allclose(log_transition.double().exp(), ideal.exp(), atol=1e-6)
    # The estimator restores the training mode, as the sampler does.
    discrete_time_nelbo(
        model,
        torch.randint(0, size - 1, (2, 5), generator=torch.Generator().manual_seed(0)),
        sampler=sampler,
        num_step_samples=2,
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
    )
    assert all(module.training for module in model.modules())


def test_a_network_reading_the_total_noise_is_accepted() -> None:
    # Its predictions at the grid times are defined (the total noise is
    # finite at t = 1 for a model that assembles, so at every grid time).
    model = _tiny_uniform("total_noise")
    bound = discrete_time_nelbo(
        model,
        torch.randint(0, 5, (2, 4), generator=torch.Generator().manual_seed(0)),
        sampler=_sampler(4),
        num_replicates=2,
        generator=torch.Generator().manual_seed(0),
    )
    assert math.isfinite(bound.value)


# --- relations to the other estimators -----------------------------------------------


def _continuous(model: Predictor, x0: Pair, points: int = 4096) -> float:
    """The continuous-time conditioned bound of absorbing diffusion (the
    target of ``masked_diffusion_nelbo``) for the log-linear schedule, by
    composite Simpson quadrature: ``int_0^1 sum_{M non-empty} t^(|M| - 1)
    (1 - t)^(2 - |M|) c_M(t) dt``, with ``c_M(t)`` the sum over ``M`` of
    ``-log p(x0^i | x0 with M masked, t)`` (weight ``1 / t`` times the
    conditioned probability ``t^|M| (1 - t)^(2 - |M|)`` of masking ``M``)."""
    t = torch.linspace(0.0, 1.0, points + 1, dtype=torch.float64)
    integrand = torch.zeros_like(t)
    for size in (1, 2):
        for masked in itertools.combinations(range(2), size):
            x = torch.tensor([[MASK if i in masked else v for i, v in enumerate(x0)]])
            log_probs = model.logits(x.expand(len(t), 2), t).log_softmax(dim=-1)
            cost = -sum(log_probs[:, i, x0[i]] for i in masked)
            integrand += t ** (size - 1) * (1 - t) ** (2 - size) * cost
    weights = torch.ones_like(t)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    return float((integrand * weights).sum() / (3 * points))


@pytest.mark.parametrize("eps", [0.0, 0.25])
def test_absorbing_bounds_approach_the_continuous_masked_bound(eps: float) -> None:
    # The masked estimator estimates the continuous-time bound of the
    # all-mask chain's limit. The discrete bound of a finite grid bounds
    # another model (the T-step chain); for this smooth predictor it
    # approaches the continuous bound to first order in 1/T (the network is
    # read at the start of each step): the error halves with each doubling
    # of T.
    model = Predictor(True, eps)
    for x0 in ((0, 1), (2, 2)):
        exact = _continuous(model, x0)
        assert _continuous(model, x0, points=2048) == pytest.approx(exact, rel=1e-10)
        errors = [
            abs(Chain(model, _sampler(steps)).bound(x0)["bound"] - exact)
            for steps in (16, 32, 64)
        ]
        for coarse, fine in itertools.pairwise(errors):
            assert 1.7 < coarse / fine < 2.3
        assert errors[-1] < 0.01 * exact


@pytest.mark.parametrize(
    ("absorbing", "eps", "steps"),
    [(False, 0.0, 4), (False, 0.25, 16), (True, 0.0, 4), (True, 0.0, 16)],
)
def test_d3pms_nll_bound_estimates_the_same_bound(
    absorbing: bool, eps: float, steps: int
) -> None:
    # D3PMObjective's nll_bound on the grid i / T is an unbiased estimate of
    # this bound for the same model (T a power of two, so its float64 grid
    # i / T and the float32 grid of LinearTimeGrid(T, t_end=0) are the same
    # numbers; the network reads the same float32 times). Its per-row
    # estimate is prior + T l_I with I uniform; Chebyshev at delta = 1e-3 on
    # the exact variance of independent rows (the time sampler stratifies
    # the batch, which does not increase it). D3PM refuses absorbing
    # diffusion with eps > 0, whose standard prior term is infinite.
    model = Predictor(absorbing, eps)
    chain = Chain(model, _sampler(steps))
    x0 = (0, 1)
    moments = chain.moments(x0)
    exact = chain.bound(x0)["bound"]
    prior = chain.prior(x0)
    second = steps * sum(e2 for _, e2 in moments)
    variance = second - (exact - prior) ** 2
    rows = 65536
    objective = D3PMObjective(num_steps=steps, aux_weight=0.0)
    output = objective(
        model,
        torch.tensor([x0] * rows),
        generator=torch.Generator().manual_seed(0),
    )
    estimate = float(output.metrics["nll_bound"]) * 2  # per sequence of 2 tokens
    tolerance = math.sqrt(variance / (rows * 1e-3))
    assert abs(estimate - exact) <= tolerance
    assert tolerance < 0.2 * exact


# --- the task ------------------------------------------------------------------------


def test_the_task_records_the_estimand_the_sampler_and_the_chain() -> None:
    model = _tiny_uniform()
    sampler = _sampler(8)
    sequences = [[0, 1, 2, 3], [4, 0, 1], [2, 2, 2, 2], [1, 3, 0]]
    task = DiscreteTimeLikelihoodBound(
        sequences, sampler=sampler, num_step_samples=3, num_replicates=3
    )
    result = evaluate(
        model, task, generator=torch.Generator().manual_seed(5), batch_size=4
    )
    arguments = result.conditions["task"]["arguments"]
    assert arguments["estimand"] == discrete_time.ESTIMAND
    assert arguments["sampler"] == {
        "class": "dlmkit.samplers.interpolating.InterpolatingAncestralSampler",
        "config": sampler.to_config(),
    }
    assert arguments["num_steps"] == 8
    assert arguments["times"] == [k / 8 for k in range(8, 0, -1)] + [0.0]
    assert arguments["num_step_samples"] == 3
    assert arguments["num_replicates"] == 3
    assert arguments["with_target_masks"] is False
    assert "sampler" not in result.conditions  # the runner generated nothing
    metrics = result.metrics
    assert set(metrics) == {
        "discrete_time_nelbo",
        "discrete_time_nelbo_standard_error",
        "discrete_time_bits_per_token",
        "discrete_time_perplexity_bound",
        "discrete_time_nelbo/prior",
        "discrete_time_nelbo/diffusion",
        "discrete_time_nelbo/diffusion_standard_error",
        "discrete_time_nelbo/reconstruction",
        "discrete_time_nelbo/reconstruction_standard_error",
        "num_steps",
        "target_tokens",
        "alpha_one",
    }
    assert metrics["target_tokens"] == 14.0
    assert metrics["alpha_one"] == pytest.approx(0.1, rel=1e-15)
    assert metrics["discrete_time_nelbo"] == pytest.approx(
        metrics["discrete_time_nelbo/prior"]
        + metrics["discrete_time_nelbo/diffusion"]
        + metrics["discrete_time_nelbo/reconstruction"],
        rel=1e-12,
    )
    assert metrics["discrete_time_nelbo/prior"] > 0  # uniform, eps > 0
    # The lengths are scored apart, without padding, in the order of their
    # first example: the same numbers as the estimator on each group.
    generator = torch.Generator().manual_seed(5)
    groups = [[0, 2], [1, 3]]
    expected = {}
    for group in groups:
        bound = discrete_time_nelbo(
            model,
            torch.tensor([sequences[i] for i in group]),
            sampler=sampler,
            num_step_samples=3,
            num_replicates=3,
            generator=generator,
        )
        for i, value in zip(group, bound.per_sequence.tolist(), strict=True):
            expected[i] = value
    assert [row["discrete_time_nelbo"] for row in result.per_example] == [
        expected[i] for i in range(4)
    ]
    # Determinism: the same generator gives the same record.
    again = evaluate(
        model, task, generator=torch.Generator().manual_seed(5), batch_size=4
    )
    assert again.to_json() == result.to_json()


def test_the_task_takes_target_masks_under_absorbing_diffusion() -> None:
    model = _tiny_masked()
    task = DiscreteTimeLikelihoodBound(
        [[0, 1, 2, 3], [4, 0, 1, 2]],
        sampler=_sampler(4),
        target_masks=[[False, True, True, True], [True, True, False, False]],
        num_replicates=2,
    )
    result = evaluate(model, task, generator=torch.Generator().manual_seed(0))
    assert result.metrics["target_tokens"] == 5.0
    assert result.metrics["discrete_time_nelbo/prior"] == 0.0
    assert result.conditions["task"]["arguments"]["with_target_masks"] is True


def test_the_runner_refuses_a_sampler_for_the_task() -> None:
    sampler = _sampler(4)
    task = DiscreteTimeLikelihoodBound([[0, 1]], sampler=sampler)
    with pytest.raises(ValueError, match="takes no sampler"):
        evaluate(_tiny_masked(), task, generator=torch.Generator(), sampler=sampler)


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        (
            {"sampler": MaskedAncestralSampler(LinearTimeGrid(4, t_end=0))},
            TypeError,
            "InterpolatingAncestralSampler",
        ),
        ({"num_step_samples": 4}, ValueError, "num_step_samples"),
        ({"num_replicates": 0}, ValueError, "num_replicates"),
        ({"target_masks": [[False, False]]}, ValueError, "selects no token"),
    ],
)
def test_the_task_checks_its_arguments(
    arguments: dict[str, Any], error: type[Exception], message: str
) -> None:
    values: dict[str, Any] = {"sampler": _sampler(4), **arguments}
    with pytest.raises(error, match=message):
        DiscreteTimeLikelihoodBound([[0, 1]], **values)


# --- the continuous-time bound of uniform diffusion with a derived score ------------


def _gauss_legendre(n: int) -> tuple[Tensor, Tensor]:
    """Nodes and weights of the ``n``-point Gauss-Legendre rule on ``[0, 1]``
    (Newton's method on the Legendre recurrence)."""
    index = torch.arange(1, n + 1, dtype=torch.float64)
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


class _Concentrating(Predictor):
    """The predictor mixed with the point mass on ``x_t`` with weight ``1 -
    t``: its probability off ``x_t`` is ``O(t)``, as the true posterior's."""

    def logits(self, x: Tensor, t: Tensor) -> Tensor:
        probs = super().logits(x, t).softmax(dim=-1)
        own = torch.nn.functional.one_hot(x, probs.shape[-1]).to(torch.float64)
        weight = t.to(torch.float64).reshape(-1, 1, 1)
        return (weight * probs + (1 - weight) * own).log()


def _derived_score_integral(model: Predictor, x0: Pair, t_min: float) -> float:
    """``int_{t_min}^1 E_{x_t ~ q(x_t | x0)} [sum_i l_SE] dt`` for uniform
    diffusion with the score derived from the prediction (the library's
    ``score_entropy``), by enumerating ``x_t`` and 48-point Gauss-Legendre on
    each decade of ``u = log t``."""
    from dlmkit.functional.interpolating import score_entropy

    nodes, weights = _gauss_legendre(48)
    decades = round(-math.log10(t_min))
    u = torch.cat([(nodes - 1 - d) * math.log(10) for d in range(decades)])
    w = weights.repeat(decades) * math.log(10)
    t = u.exp()
    eps = model.eps
    alpha, rest = 1 - (1 - eps) * t, (1 - eps) * t
    slope = torch.full_like(t, -(1 - eps))
    log_pi = torch.full((CLEAN,), -math.log(CLEAN), dtype=torch.float64)
    x0s = torch.tensor([x0] * len(t))
    total = torch.zeros_like(t)
    for state in itertools.product(range(CLEAN), repeat=2):
        xt = torch.tensor([state] * len(t))
        log_probs = model.logits(xt, t.float()).log_softmax(dim=-1)
        q = math.prod(
            torch.where(torch.tensor(s == v), alpha, 0) + rest / CLEAN
            for s, v in zip(state, x0, strict=True)
        )
        total += q * score_entropy(log_probs, x0s, xt, alpha, rest, slope, log_pi)
    return float((total * t * w).sum())


def test_the_derived_scores_continuous_bound_of_uniform_diffusion_diverges() -> None:
    # With x_t = x0 the derived score's score entropy is about (1 - p(x0 |
    # x0, t)) / t per position as t -> 0, so for a prediction that does not
    # concentrate on x_t the diffusion integral grows like C log(1 / t_min),
    # C = sum_i (1 - p(x0^i | x0, 0)): a property of that variational bound,
    # not of the finite chains (whose likelihood is finite, above). A
    # prediction whose probability off x_t is O(t) gives a convergent
    # integral. Measured: C = 1.0868, increments of 5.011, 5.005 and 5.005
    # per two decades from t_min = 1e-2 (C ln 100 = 5.005); the
    # concentrating prediction's integral is 2.02048, 2.02164 and 2.02165 at
    # t_min = 1e-4, 1e-6 and 1e-8.
    x0 = (0, 1)
    model = Predictor(False, 0.25)
    at_zero = model.logits(torch.tensor([x0]), torch.zeros(1)).softmax(dim=-1)[0]
    constant = sum(1 - float(at_zero[i, x0[i]]) for i in range(2))
    values = [_derived_score_integral(model, x0, 10.0**-k) for k in (4, 6, 8)]
    for coarse, fine in itertools.pairwise(values):
        assert (fine - coarse) / math.log(100) == pytest.approx(constant, rel=1e-3)
    concentrating = [
        _derived_score_integral(_Concentrating(False, 0.25), x0, 10.0**-k)
        for k in (4, 6, 8)
    ]
    assert abs(concentrating[2] - concentrating[1]) < 1e-4
    assert math.isfinite(concentrating[2])


def test_the_perplexity_bound_is_inf_only_where_exp_overflows() -> None:
    from dlmkit.evaluation.metrics.discrete_time import perplexity

    assert perplexity(709.5) == math.exp(709.5)
    assert math.isfinite(perplexity(709.7))
    assert perplexity(710.0) == math.inf
    assert perplexity(math.inf) == math.inf
    assert math.isnan(perplexity(math.nan))
