"""The D3PM bound with an exact-posterior denoiser, against enumeration.

Tiny problem: sequences of ``L = 2`` tokens from ``{0, 1, 2}`` with dependent
positions, ``T = 3`` steps. The denoiser returns the true per-position
posterior ``q(x_0^i | x_t)``; the generative model is the ``T``-step chain
that starts from ``pi`` and steps with the posterior mixture (A). Everything
below is computed by enumeration in float64, independently of the library:

- ``L_vb(x_0) = L_prior + sum_i E[l_i]`` (``docs/discrete-diffusion.md``, 5.1);
- the model's exact ``-log p(x_0)``, by the forward algorithm over the chain;
- the gap ``KL(q(x_{1:T} | x_0) || p(x_{1:T} | x_0))``, over all paths.

The bound is at least the NLL and exceeds it by exactly the gap. The
objective's ``nll_bound`` on a large batch matches ``L_vb`` per token within
``Z`` standard deviations, the variance of the estimate ``L_prior + T l_i``
being computed exactly too (independent times). At ``Z = 5`` a correct
objective fails with probability below ``1e-6``.

Negative controls: each makes one plausible mistake in the objective and must
fail the same comparison with the same tolerance. They are the plug-in form
(B) of D3PM eq. 4 instead of the mixture (A) (uniform only: under absorbing
diffusion with zero mask probability the two are equal, the note 3.4), a
missing prior term (uniform only: the prior term is 0 under absorbing
diffusion, which requires ``eps = 0``), a missing reconstruction term (the
step to ``s = 0`` left out), and a wrong factor ``T - 1`` instead of ``T``.
"""

import functools
import itertools
import math
from collections.abc import Callable
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from doubles import Batch, ComposedModel, Denoiser
from torch import Tensor

from dlmkit.functional import interpolating
from dlmkit.objectives import d3pm as d3pm_module
from dlmkit.objectives.d3pm import D3PMObjective
from dlmkit.parameterizations.softmax import SoftmaxParameterization
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.schedules.time_samplers import DiscreteTimeSampler
from dlmkit.types import DiffusionState

F64 = torch.float64
Z = 5.0
STEPS = 3
LENGTH = 2
DATA_VOCAB = 3
MASK = 3
# Each sequence of the support is repeated this many times in the batch.
COPIES = 25_000

SUPPORT = torch.tensor([[0, 0], [1, 2], [2, 1], [0, 1]])
PROBS = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=F64)

# Uniform diffusion with eps > 0 has a prior term of about 0.13 nats per
# token; absorbing diffusion needs eps = 0 (its prior term is then 0).
CASES = {"absorbing": 0.0, "uniform": 0.5}


def _log_pi(case: str) -> Tensor:
    if case == "absorbing":
        log_pi = torch.full((MASK + 1,), -torch.inf, dtype=F64)
        log_pi[MASK] = 0.0
        return log_pi
    return torch.full((DATA_VOCAB,), -math.log(DATA_VOCAB), dtype=F64)


class _Oracle(Denoiser):
    """Log of the true posterior ``q(x_0^i | x_t)``, from the data and (M)."""

    def __init__(self, case: str) -> None:
        super().__init__()
        self.pi = _log_pi(case).exp()
        self.schedule = LogLinearInterpolatingSchedule(eps=CASES[case])

    def forward(self, state: DiffusionState) -> Tensor:
        alpha = self.schedule.alpha(state.t.double())[:, None, None]  # [B, 1, 1]
        same = state.x[:, None] == SUPPORT  # [B, S, L]
        noise = (1 - alpha) * self.pi[state.x][:, None]  # [B, 1, L]
        likelihood = torch.where(same, alpha, 0.0) + noise
        weights = PROBS * likelihood.prod(-1)  # [B, S]
        one_hot = F.one_hot(SUPPORT, len(self.pi)).double()
        joint = torch.einsum("bs,slv->blv", weights, one_hot)
        return (joint / weights.sum(-1)[:, None, None]).log().float()


def _model(case: str, aux_weight: float = 0.0) -> ComposedModel:
    schedule = LogLinearInterpolatingSchedule(eps=CASES[case])
    objective = D3PMObjective(
        num_steps=STEPS,
        aux_weight=aux_weight,
        time_sampler=DiscreteTimeSampler(STEPS, low_discrepancy=False),
    )
    if case == "absorbing":
        return ComposedModel(
            process=MaskedDiffusion(schedule, MASK),
            denoiser=_Oracle(case),
            parameterization=SUBSParameterization(),
            objective=objective,
        )
    return ComposedModel(
        process=UniformDiffusion(schedule, DATA_VOCAB),
        denoiser=_Oracle(case),
        parameterization=SoftmaxParameterization(),
        objective=objective,
    )


# --- Enumeration --------------------------------------------------------------------


class _Exact:
    """The exact quantities of one case, by enumeration in float64."""

    def __init__(self, case: str) -> None:
        log_pi = _log_pi(case)
        self.pi = log_pi.exp()
        size = len(self.pi)
        self.states = torch.cartesian_prod(*[torch.arange(size)] * LENGTH)  # [S, L]
        eps = CASES[case]
        # alpha at t_i = i / T in float64, alpha_0 = 1.
        self.alpha = [1 - (1 - eps) * i / STEPS for i in range(STEPS + 1)]
        self.marginals = [self._marginal(a) for a in self.alpha]  # [S, S] each
        # Rows: the clean sequence; restricted to the data's support below.
        self.data = torch.tensor(
            [int((self.states == x).all(-1).nonzero()[0, 0]) for x in SUPPORT]
        )
        self.transitions = [
            self._transition(i) if i > 0 else None for i in range(STEPS + 1)
        ]
        self.reverse = [
            self._reverse(i) if i > 0 else None for i in range(STEPS + 1)
        ]  # reverse[i][b, a] = p(x_{t_{i-1}} = a | x_{t_i} = b)

    def _per_position(self, keep: float) -> Tensor:
        """``keep delta(a, b) + (1 - keep) pi_b`` over tokens ``[V, V]``."""
        size = len(self.pi)
        return keep * torch.eye(size, dtype=F64) + (1 - keep) * self.pi[None, :]

    def _sequences(self, per_position: Tensor) -> Tensor:
        """The product over positions, ``[S, S]``."""
        a, b = self.states[:, None, :], self.states[None, :, :]
        return per_position[a, b].prod(-1)

    def _marginal(self, alpha: float) -> Tensor:
        return self._sequences(self._per_position(alpha))

    def _transition(self, i: int) -> Tensor:
        """``q(x_{t_i} = b | x_{t_{i-1}} = a)``, ``[S, S]``."""
        return self._sequences(self._per_position(self.alpha[i] / self.alpha[i - 1]))

    def _posterior(self, i: int, c: int) -> Tensor:
        """``q(x_{t_{i-1}} = a | x_{t_i} = b, x_0 = c)`` as ``[b, a]`` (P)."""
        joint = self.marginals[i - 1][c][None, :] * self._transition(i).T  # [b, a]
        total = self.marginals[i][c][:, None]
        return torch.where(total > 0, joint / total, 0.0)

    def _oracle(self, i: int) -> Tensor:
        """The true ``q(x_0^l = v | x_{t_i} = b)``, ``[S, L, V]``."""
        weights = PROBS[None, :] * self.marginals[i][self.data].T  # [b, c]
        one_hot = F.one_hot(SUPPORT, len(self.pi)).double()  # [c, L, V]
        joint = torch.einsum("bc,clv->blv", weights, one_hot)
        total = weights.sum(-1)[:, None, None]
        return torch.where(total > 0, joint / total, 0.0)

    def _reverse(self, i: int) -> Tensor:
        """The model's step, the mixture (A) per position, ``[b, a]``."""
        prediction = self._oracle(i)  # [b, L, v]
        step = self._per_position(self.alpha[i] / self.alpha[i - 1])  # [k, j]
        source = self._per_position(self.alpha[i - 1])  # [v, k]
        target = self._per_position(self.alpha[i])  # [v, j]
        out = torch.ones(len(self.states), len(self.states), dtype=F64)
        for position in range(LENGTH):
            j = self.states[:, position]  # x_t of each b
            k = self.states[:, position]  # x_s of each a
            # q(x_s = k | x_t = j, x_0 = v) over compatible v.
            likelihood = target[:, j].T  # [b, v]
            compatible = likelihood > 0
            ratio = torch.where(compatible, 1 / likelihood, 0.0)  # [b, v]
            # sum_v p(v) step(k, j) source(v, k) / likelihood(v, j)
            mixed = torch.einsum(
                "bv,bv,va->ba", prediction[:, position, :], ratio, source[:, k]
            )
            out = out * mixed * step[k][:, j].T
        return out

    def bound(self, c: int) -> tuple[float, list[Tensor]]:
        """``L_prior`` and the per-state KL of each step, for clean ``c``."""
        row = self.data[c]
        prior = self.marginals[STEPS][row]
        support = prior > 0
        log_pi_seq = self._marginal(0.0)[0].log()  # pi over sequences
        l_prior = float(
            (prior[support] * (prior[support].log() - log_pi_seq[support])).sum()
        )
        kls = []
        for i in range(1, STEPS + 1):
            posterior = self._posterior(i, int(row))  # [b, a]
            model = self.reverse[i]
            assert model is not None
            positive = posterior > 0
            terms = torch.where(
                positive,
                posterior * (posterior.log() - model.log()),
                0.0,
            )
            kls.append(terms.sum(-1))  # [b]
        return l_prior, kls

    def l_vb(self, c: int) -> float:
        l_prior, kls = self.bound(c)
        row = self.data[c]
        return l_prior + sum(
            float((self.marginals[i][row] * kls[i - 1]).sum())
            for i in range(1, STEPS + 1)
        )

    def moments(self, c: int) -> tuple[float, float]:
        """Mean and variance of ``L_prior + T l_i(x_{t_i})``, ``i`` uniform."""
        l_prior, kls = self.bound(c)
        row = self.data[c]
        first = second = 0.0
        for i in range(1, STEPS + 1):
            value = l_prior + STEPS * kls[i - 1]
            weight = self.marginals[i][row] / STEPS
            first += float((weight * value).sum())
            second += float((weight * value**2).sum())
        return first, second - first**2

    def nll(self, c: int) -> float:
        """The model's ``-log p(x_0)``: from ``pi`` at ``t_T`` down to ``t_0``."""
        density = self._marginal(0.0)[0]  # pi over sequences
        for i in range(STEPS, 0, -1):
            model = self.reverse[i]
            assert model is not None
            density = density @ model
        return -math.log(float(density[self.data[c]]))

    def gap(self, c: int) -> float:
        """``KL(q(x_{1:T} | x_0) || p(x_{1:T} | x_0))``, over all paths."""
        row = self.data[c]
        p_x0 = math.exp(-self.nll(c))
        total = 0.0
        count = len(self.states)
        for path in itertools.product(range(count), repeat=STEPS):
            # path[i - 1] is x_{t_i}.
            q = float(self.marginals[1][row, path[0]])
            for i in range(2, STEPS + 1):
                transition = self.transitions[i]
                assert transition is not None
                q *= float(transition[path[i - 2], path[i - 1]])
            if q == 0:
                continue
            p = float(self.pi_seq[path[-1]])
            for i in range(STEPS, 1, -1):
                model = self.reverse[i]
                assert model is not None
                p *= float(model[path[i - 1], path[i - 2]])
            first = self.reverse[1]
            assert first is not None
            p *= float(first[path[0], row])
            total += q * (math.log(q) - math.log(p / p_x0))
        return total

    @property
    def pi_seq(self) -> Tensor:
        return self._marginal(0.0)[0]


@functools.cache
def _reference(case: str) -> _Exact:
    return _Exact(case)


@pytest.fixture(params=list(CASES))
def exact(request: pytest.FixtureRequest) -> tuple[str, _Exact]:
    return request.param, _reference(request.param)


def test_bound_exceeds_the_exact_nll_by_the_path_kl(exact: tuple[str, _Exact]) -> None:
    _, reference = exact
    gaps = []
    for c in range(len(SUPPORT)):
        l_vb, nll, gap = reference.l_vb(c), reference.nll(c), reference.gap(c)
        assert l_vb >= nll
        assert gap >= 0
        assert l_vb - nll == pytest.approx(gap, rel=1e-10, abs=1e-12)
        gaps.append(gap)
    # The positions depend on each other and are drawn independently, so the
    # model is not the data and the bound is strict.
    assert max(gaps) > 1e-2


def _batch() -> Batch:
    return Batch(input_ids=SUPPORT.repeat_interleave(COPIES, dim=0))


def _expected(reference: _Exact) -> tuple[float, float]:
    """The expected ``nll_bound`` of the batch and its standard deviation."""
    moments = [reference.moments(c) for c in range(len(SUPPORT))]
    tokens = len(SUPPORT) * COPIES * LENGTH
    mean = sum(m for m, _ in moments) * COPIES / tokens
    variance = sum(v for _, v in moments) * COPIES / tokens**2
    return mean, math.sqrt(variance)


def _estimate(case: str, seed: int = 0, aux_weight: float = 0.0) -> float:
    model = _model(case, aux_weight)
    with torch.no_grad():
        out = model.compute_loss(
            _batch(), generator=torch.Generator().manual_seed(seed)
        )
    return float(out.metrics["nll_bound"])


@pytest.mark.parametrize("aux_weight", [0.0, 0.5])
def test_nll_bound_estimates_the_exact_bound(
    exact: tuple[str, _Exact], aux_weight: float
) -> None:
    # nll_bound leaves out the auxiliary term, whatever its weight.
    case, reference = exact
    mean, std = _expected(reference)
    # Every sequence of the support has COPIES copies in the batch.
    l_vb = sum(reference.l_vb(c) for c in range(len(SUPPORT)))
    l_vb /= len(SUPPORT) * LENGTH
    assert mean == pytest.approx(l_vb, rel=1e-12)

    estimate = _estimate(case, aux_weight=aux_weight)

    assert abs(estimate - mean) <= Z * std


# --- Negative controls --------------------------------------------------------------


def _plug_in_kl(*args: Tensor, **kwargs: Tensor | None) -> Tensor:
    """The KL to the plug-in form (B): the prediction reweighted by q(x_t | v)."""
    log_probs, x0, xt, a_s, b_s, a_t, b_t, drop, log_pi = args[:9]
    likelihood = interpolating.marginal_log_probs(
        torch.arange(log_pi.shape[0]).expand(xt.shape[0], -1), a_t, b_t, log_pi
    )  # [B, v, j]: log q(x_t = j | x_0 = v)
    at_xt = likelihood.gather(
        -1, xt[:, None, :].expand(-1, log_pi.shape[0], -1)
    ).transpose(1, 2)  # [B, L, v]
    reweighted = log_probs + at_xt.to(log_probs.dtype)
    reweighted = reweighted - reweighted.logsumexp(-1, keepdim=True)
    return interpolating.posterior_kl(
        reweighted, x0, xt, a_s, b_s, a_t, b_t, drop, log_pi, *args[9:], **kwargs
    )


def _no_reconstruction_kl(*args: Tensor, **kwargs: Tensor | None) -> Tensor:
    kl = interpolating.posterior_kl(*args, **kwargs)
    return torch.where(args[3] == 1, 0.0, kl)


def _wrong_factor_kl(*args: Tensor, **kwargs: Tensor | None) -> Tensor:
    return interpolating.posterior_kl(*args, **kwargs) * (STEPS - 1) / STEPS


def _no_prior_kl(*args: Tensor, **kwargs: Tensor | None) -> Tensor:
    return torch.zeros_like(interpolating.prior_kl(*args, **kwargs))


WRONG: dict[str, tuple[str, Callable[..., Tensor]]] = {
    "plug-in": ("posterior_kl", _plug_in_kl),
    "no-prior": ("prior_kl", _no_prior_kl),
    "no-reconstruction": ("posterior_kl", _no_reconstruction_kl),
    "factor-T-1": ("posterior_kl", _wrong_factor_kl),
}
# The plug-in form and the prior term change nothing under absorbing
# diffusion (checked below), so they are controls for uniform diffusion only.
CONTROLS = [
    ("uniform", "plug-in"),
    ("uniform", "no-prior"),
    *((case, wrong) for case in CASES for wrong in ["no-reconstruction", "factor-T-1"]),
]


@pytest.mark.parametrize(("case", "wrong"), CONTROLS)
def test_bound_check_rejects_wrong_objectives(case: str, wrong: str) -> None:
    mean, std = _expected(_reference(case))
    name, replacement = WRONG[wrong]

    with mock.patch.object(d3pm_module, name, replacement):
        estimate = _estimate(case)

    assert abs(estimate - mean) > Z * std


@pytest.mark.parametrize("wrong", ["plug-in", "no-prior"])
def test_absorbing_controls_change_nothing(wrong: str) -> None:
    # With zero mask probability the plug-in form equals the mixture (the
    # note, 3.4), and eps = 0 makes the prior term 0 (5.1).
    name, replacement = WRONG[wrong]
    with mock.patch.object(d3pm_module, name, replacement):
        estimate = _estimate("absorbing")

    assert estimate == pytest.approx(_estimate("absorbing"), rel=1e-6)
