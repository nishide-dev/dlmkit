"""The masked-diffusion likelihood bound: exact values by enumeration, the
estimator's pieces against them, its convergence, its randomness, the
assumptions it checks, and the model-scoring task built on it."""

import itertools
import json
import math
from typing import Literal, Protocol

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import (
    LikelihoodBound,
    MaskedLikelihoodBound,
    TaskScores,
    UnconditionalGeneration,
    evaluate_bound,
)
from dlmkit.evaluation.metrics.likelihood import (
    _check_masked_bound,
    _masked_diffusion_nelbo,
    stratified_times,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    BoundMethod,
    mdlm_method,
    sedd_method,
    sedd_uniform_method,
)
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.processes.base import GenerativeProcess
from dlmkit.schedules import InterpolatingSchedule, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

V = 3  # clean tokens 0, 1, 2; the mask is 3
MASK = V


class _Provides(Parameterization):
    """Declares the log-probabilities that the stand-in models predict
    themselves (they never call it)."""

    provides = ("log_probs",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        raise AssertionError("the stand-in model predicts without it")


class ExactPosterior:
    """A model whose prediction is the exact posterior ``q(x_0^i | x_t)`` of a
    distribution ``p0`` over short sequences, found by enumeration. It does
    not read the time, and each row is computed alone in float64."""

    def __init__(
        self,
        p0: dict[tuple[int, ...], float],
        schedule: InterpolatingSchedule | None = None,
    ) -> None:
        self.p0 = p0
        schedule = (
            LogLinearInterpolatingSchedule(eps=0.0) if schedule is None else schedule
        )
        self.process = MaskedDiffusion(schedule, MASK)
        self.parameterization = _Provides()
        self.representation = None

    def predict(self, state: DiffusionState) -> Prediction:
        rows = []
        for xt in state.x.tolist():
            row = []
            for i in range(len(xt)):
                weights = torch.zeros(V + 1, dtype=torch.float64)
                for x0, p in self.p0.items():
                    if all(xt[j] in (x0[j], MASK) for j in range(len(xt))):
                        weights[x0[i]] += p
                row.append((weights / weights.sum()).log())
            rows.append(torch.stack(row))
        return Prediction(log_probs=torch.stack(rows))


P0: dict[tuple[int, ...], float] = {
    (0, 0, 1): 0.4,
    (0, 1, 1): 0.1,
    (1, 1, 2): 0.3,
    (2, 0, 0): 0.2,
}


class _Predicts(Protocol):
    def predict(self, state: DiffusionState) -> Prediction: ...


def costs(
    model: _Predicts, x0: list[int], targets: list[int], mask: int = MASK
) -> dict[frozenset, float]:
    """``c_M = sum_{i in M} -log p(x0_i | x_M masked)`` for every non-empty
    set ``M`` of target positions, from the model's prediction (one state
    at a time)."""
    table = {}
    for size in range(1, len(targets) + 1):
        for masked in itertools.combinations(targets, size):
            xt = [mask if i in masked else v for i, v in enumerate(x0)]
            state = DiffusionState(x=torch.tensor([xt]), t=torch.tensor([0.5]))
            with torch.no_grad():
                log_probs = model.predict(state).log_probs
            assert log_probs is not None
            table[frozenset(masked)] = sum(
                -float(log_probs[0, i, x0[i]]) for i in masked
            )
    return table


def exact_bound(
    model: _Predicts, x0: list[int], targets: list[int], mask: int = MASK
) -> float:
    """The bound of one sequence, in nats, for a model that does not read
    the time, by enumeration: with ``alpha(t) = 1 - t`` each of the ``n``
    targets is masked with probability ``t`` and the weight is ``1 / t``, so

        NELBO = sum_M c_M int_0^1 t^(|M| - 1) (1 - t)^(n - |M|) dt
              = sum_M c_M (|M| - 1)! (n - |M|)! / n!,

    a Beta integral, exact."""
    n = len(targets)
    return sum(
        c * math.factorial(len(m) - 1) * math.factorial(n - len(m)) / math.factorial(n)
        for m, c in costs(model, x0, targets, mask).items()
    )


def test_the_exact_bound_of_the_exact_posterior_is_the_entropy() -> None:
    # docs/discrete-diffusion.md 6.7 (F): with alpha(1) = 0 the expected bound
    # under the exact posterior equals the entropy of the data. Both sides are
    # computed exactly (enumeration and Beta integrals).
    model = ExactPosterior(P0)
    expected = sum(p * exact_bound(model, list(x0), [0, 1, 2]) for x0, p in P0.items())
    entropy = -sum(p * math.log(p) for p in P0.values())
    assert expected == pytest.approx(entropy, rel=1e-12)


def _replay(
    model: _Predicts,
    process: MaskedDiffusion,
    x0: Tensor,
    valid: Tensor,
    target: Tensor,
    *,
    num_time_samples: int,
    num_replicates: int,
    seed: int,
    mask: int = MASK,
) -> Tensor:
    """The estimator's draws replayed by hand: the same generator calls in the
    documented order, and each draw's integrand read from the enumerated
    costs ``c_M`` instead of the estimator's own computation."""
    schedule = process.schedule
    tables = [
        costs(model, row.tolist(), torch.nonzero(t).flatten().tolist(), mask)
        for row, t in zip(x0, target, strict=True)
    ]
    generator = torch.Generator().manual_seed(seed)
    values = torch.zeros(num_replicates, len(x0), dtype=torch.float64)
    for r in range(num_replicates):
        offsets = torch.rand(
            num_time_samples, len(x0), dtype=torch.float64, generator=generator
        )
        for k in range(num_time_samples):
            lower = 1.0 - (k + 1) / num_time_samples
            t = (lower + (1.0 - offsets[k]) / num_time_samples).to(torch.float32)
            corrupted = process.corrupt(
                x0, t, attention_mask=valid, generator=generator
            )
            xt = corrupted.state.x
            weight = -schedule.alpha_prime(t) / schedule.one_minus_alpha(t)
            for b in range(len(x0)):
                masked = frozenset(
                    i
                    for i in range(x0.shape[1])
                    if bool(target[b, i]) and int(xt[b, i]) == mask
                )
                c = tables[b][masked] if masked else 0.0
                values[r, b] += float(weight[b]) * c * (1 / num_time_samples)
    return values


def test_the_estimators_draws_are_the_enumerated_integrand() -> None:
    model = ExactPosterior(P0)
    x0 = torch.tensor([[0, 0, 1], [1, 1, 2], [2, 0, 0]])
    valid = torch.ones_like(x0, dtype=torch.bool)
    target = torch.tensor([[True, True, True], [False, True, True], [True, True, True]])
    bound = _masked_diffusion_nelbo(
        model,
        x0,
        valid,
        target_mask=target,
        num_time_samples=5,
        num_replicates=3,
        generator=torch.Generator().manual_seed(11),
    )
    expected = _replay(
        model,
        model.process,
        x0,
        valid,
        target,
        num_time_samples=5,
        num_replicates=3,
        seed=11,
    )
    torch.testing.assert_close(bound.sequence_nll, expected, rtol=1e-12, atol=0.0)
    assert bound.num_tokens == 8
    assert bound.tokens_per_sequence.tolist() == [3, 2, 3]


def test_the_draws_of_a_tiny_network_are_the_enumerated_integrand() -> None:
    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(vocab_size=5, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8)
    )
    model = mdlm_method(
        mask_token_id=4, schedule=LogLinearInterpolatingSchedule(eps=0.0)
    ).bind(network)
    model.eval()
    mask = 4
    x0 = torch.tensor([[0, 1, 2, 3], [3, 3, 0, 1]])
    valid = torch.ones_like(x0, dtype=torch.bool)
    bound = _masked_diffusion_nelbo(
        model,
        x0,
        num_time_samples=6,
        num_replicates=2,
        generator=torch.Generator().manual_seed(3),
    )
    expected = _replay(
        model,
        MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask),
        x0,
        valid,
        valid,
        num_time_samples=6,
        num_replicates=2,
        seed=3,
        mask=mask,
    )
    # The network computes each row in float32; a batch of other rows may
    # round its sums differently, hence the float32-level tolerance.
    torch.testing.assert_close(bound.sequence_nll, expected, rtol=1e-5, atol=1e-6)


class Pairs:
    """The exact posterior of ``p0 = {(0, 0): 1/2, (1, 1): 1/2}``, vectorised:
    a token is known once the other one is visible, and is 0 or 1 with
    probability 1/2 when both are masked."""

    def __init__(self, schedule: InterpolatingSchedule | None = None) -> None:
        schedule = (
            LogLinearInterpolatingSchedule(eps=0.0) if schedule is None else schedule
        )
        self.process = MaskedDiffusion(schedule, 2)
        self.parameterization = _Provides()
        self.representation = None

    def predict(self, state: DiffusionState) -> Prediction:
        x = state.x
        out = torch.full((*x.shape, 3), -math.inf, dtype=torch.float64)
        for i in range(2):
            other = x[:, 1 - i]
            seen = other != 2
            rows = torch.nonzero(seen).flatten()
            out[rows, i, other[seen]] = 0.0
            out[~seen, i, 0] = math.log(0.5)
            out[~seen, i, 1] = math.log(0.5)
        return Prediction(log_probs=out)


def test_the_stratified_estimator_converges_to_the_exact_bound() -> None:
    # With Pairs, a draw at time t is v = (c / t) 1{both masked} with
    # c = 2 log 2 (a single masked token costs 0), so the exact bound per
    # sequence is int_0^1 (1/t) t^2 c dt = c / 2 = log 2, per token log 2 / 2,
    # and the variance is finite. One draw in stratum [a, b] of width 1/K (t
    # uniform on it) has E_k[v^2] = c^2 and E_k[v] = K c (b^2 - a^2) / 2, so
    # the stratified mean of one sequence has variance
    #   s2 = (1/K^2) sum_k (c^2 - (K c (b^2 - a^2) / 2)^2).
    # The per-token estimate averages B independent sequences (two tokens
    # each) and R independent replicates: Var = s2 / (4 B R). By Chebyshev's
    # inequality the error exceeds sqrt(Var / delta) with probability at
    # most delta; with delta = 1e-3 that is the tolerance.
    k, batch, replicates = 64, 16384, 4
    c = 2 * math.log(2)
    edges = [(i / k, (i + 1) / k) for i in range(k)]
    s2 = sum(c**2 - (k * c * (b * b - a * a) / 2) ** 2 for a, b in edges) / k**2
    tolerance = math.sqrt(s2 / (4 * batch * replicates) / 1e-3)
    x0 = torch.tensor([[0, 0], [1, 1]]).repeat(batch // 2, 1)
    bound = _masked_diffusion_nelbo(
        Pairs(),
        x0,
        num_time_samples=k,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(0),
    )
    assert exact_bound(Pairs(), [0, 0], [0, 1], mask=2) == pytest.approx(math.log(2))
    assert abs(bound.nelbo - math.log(2) / 2) < tolerance
    assert tolerance < 0.01


def test_a_cut_off_estimates_less_than_the_bound() -> None:
    # Pairs: f(t) = c t per sequence, so the cut-off estimate is
    # int_{0.5}^1 c t dt = 3 c / 8 per sequence, 3 c / 16 per token. A draw
    # is (1 - t_min) v with v as above on (0.5, 1], so its second moment is at
    # most (1/2)^2 c^2 / (1/2) = c^2 / 2; with K strata, B sequences of two
    # tokens and R replicates, Var <= c^2 / (2 K 4 B R), and the Chebyshev
    # tolerance at delta = 1e-3 follows.
    k, batch, replicates = 32, 8192, 4
    x0 = torch.tensor([[0, 0], [1, 1]]).repeat(batch // 2, 1)
    bound = _masked_diffusion_nelbo(
        Pairs(),
        x0,
        num_time_samples=k,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(1),
        t_min=0.5,
    )
    c = 2 * math.log(2)
    tolerance = math.sqrt(c**2 / (2 * k * 4 * batch * replicates) / 1e-3)
    assert abs(bound.value - 3 * c / 16) < tolerance
    assert bound.value < math.log(2) / 2 - tolerance
    assert bound.t_min == 0.5 and not bound.is_bound
    # A truncated integral is not a bound: no bound-named number.
    with pytest.raises(ValueError, match="not a bound"):
        _ = bound.nelbo
    with pytest.raises(ValueError, match="not a bound"):
        _ = bound.perplexity_bound
    record = bound.to_dict()
    assert "nelbo" not in record and "perplexity_bound" not in record
    assert record["truncated_nelbo"] == bound.value


def test_replicates_and_their_standard_error() -> None:
    bound = _masked_diffusion_nelbo(
        ExactPosterior(P0),
        torch.tensor([[0, 0, 1], [1, 1, 2]]),
        num_time_samples=4,
        num_replicates=5,
        generator=torch.Generator().manual_seed(2),
    )
    assert isinstance(bound, LikelihoodBound)
    assert bound.replicates.shape == (5,)
    assert bound.replicates.dtype == torch.float64
    assert bound.nelbo == pytest.approx(float(bound.replicates.mean()), rel=1e-12)
    assert bound.standard_error == pytest.approx(
        float(bound.replicates.std()) / math.sqrt(5), rel=1e-12
    )
    assert torch.allclose(bound.replicates, bound.sequence_nll.sum(dim=1) / 6)
    assert bound.bits_per_token == pytest.approx(bound.nelbo / math.log(2))
    assert bound.perplexity_bound == pytest.approx(math.exp(bound.nelbo))
    record = bound.to_dict()
    assert record["num_replicates"] == 5 and record["num_time_samples"] == 4
    one = _masked_diffusion_nelbo(
        ExactPosterior(P0),
        torch.tensor([[0, 0, 1]]),
        num_time_samples=2,
        num_replicates=1,
        generator=torch.Generator(),
    )
    assert math.isnan(one.standard_error)


def test_every_random_number_comes_from_the_generator() -> None:
    model = ExactPosterior(P0)
    ids = torch.tensor([[0, 0, 1], [0, 1, 1]])
    torch.manual_seed(0)
    state = torch.get_rng_state()
    first = _masked_diffusion_nelbo(
        model, ids, num_time_samples=3, generator=torch.Generator().manual_seed(4)
    )
    assert torch.equal(torch.get_rng_state(), state)
    torch.manual_seed(123)
    second = _masked_diffusion_nelbo(
        model, ids, num_time_samples=3, generator=torch.Generator().manual_seed(4)
    )
    other = _masked_diffusion_nelbo(
        model, ids, num_time_samples=3, generator=torch.Generator().manual_seed(5)
    )
    assert torch.equal(first.sequence_nll, second.sequence_nll)
    assert not torch.equal(first.sequence_nll, other.sequence_nll)


def test_rows_without_a_target_are_refused() -> None:
    model = ExactPosterior(P0)
    ids = torch.tensor([[0, 0, 1], [0, 1, 1]])
    with pytest.raises(ValueError, match=r"row\(s\) \[1\] have no target"):
        _masked_diffusion_nelbo(
            model,
            ids,
            torch.tensor([[True, True, True], [False, False, False]]),
            num_time_samples=1,
            generator=torch.Generator(),
        )
    with pytest.raises(ValueError, match=r"row\(s\) \[0\] have no target"):
        _masked_diffusion_nelbo(
            model,
            ids,
            target_mask=torch.tensor([[False, False, False], [True, True, True]]),
            num_time_samples=1,
            generator=torch.Generator(),
        )


def _tiny(
    schedule: LogLinearInterpolatingSchedule | None = None,
) -> BoundMethod:
    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(vocab_size=9, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8)
    )
    return mdlm_method(mask_token_id=8, schedule=schedule).bind(network)


def test_a_bound_model_keeps_its_mode() -> None:
    model = _tiny(LogLinearInterpolatingSchedule(eps=0.0))
    model.train()
    ids = torch.randint(0, 8, (3, 6), generator=torch.Generator().manual_seed(0))
    bound = _masked_diffusion_nelbo(
        model, ids, num_time_samples=4, generator=torch.Generator().manual_seed(0)
    )
    assert math.isfinite(bound.nelbo) and bound.nelbo > 0
    assert all(module.training for module in model.modules())


class Scaled(InterpolatingSchedule):
    """``alpha(t) = s (1 - t)``: alpha(0) = s."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def alpha(self, t: Tensor) -> Tensor:
        return self.scale * (1 - t)

    def alpha_prime(self, t: Tensor) -> Tensor:
        return torch.full_like(t, -self.scale)


class Relabelled(LogLinearInterpolatingSchedule):
    """A subclass with the same values."""


class Sine(InterpolatingSchedule):
    """``alpha(t) = 1 - sin(pi t / 2)``: decreasing, ``alpha(0) = 1`` and
    ``alpha(1) = 1 - 1.0 = 0`` exactly in floating point (``sin(pi / 2)``
    rounds to 1.0). The library has no interpolating schedule with these
    endpoints other than ``LogLinearInterpolatingSchedule(eps=0.0)``, so the
    tests define this one."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - torch.sin(math.pi / 2 * t)

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -math.pi / 2 * torch.cos(math.pi / 2 * t)

    def one_minus_alpha(self, t: Tensor) -> Tensor:
        return torch.sin(math.pi / 2 * t)


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        (Scaled(0.9), r"alpha\(0\) = 0\.9"),
        (Scaled(1.1), r"alpha\(0\) = 1\.1"),
    ],
)
def test_schedules_outside_the_assumptions_are_refused(
    schedule: InterpolatingSchedule, message: str
) -> None:
    model = ExactPosterior(P0)
    model.process = MaskedDiffusion(schedule, MASK)
    with pytest.raises(IncompatibleComponentsError, match=message):
        _check_masked_bound(model)


@pytest.mark.parametrize(
    "schedule",
    [
        Relabelled(eps=0.0),
        Sine(),
        LogLinearInterpolatingSchedule(eps=1e-3),
        LogLinearInterpolatingSchedule(eps=1e-13),
    ],
)
def test_conforming_schedules_of_any_class_are_accepted(
    schedule: InterpolatingSchedule,
) -> None:
    model = ExactPosterior(P0)
    model.process = MaskedDiffusion(schedule, MASK)
    _check_masked_bound(model)


def test_a_process_without_the_all_mask_prior_is_refused() -> None:
    class Leaky(MaskedDiffusion):
        def sample_prior(self, shape, *, device, generator=None):
            return torch.zeros(shape, dtype=torch.long, device=device)

    model = ExactPosterior(P0)
    model.process = Leaky(LogLinearInterpolatingSchedule(eps=0.0), MASK)
    with pytest.raises(IncompatibleComponentsError, match="all masks"):
        _check_masked_bound(model)


def test_the_draws_under_another_schedule_are_the_enumerated_integrand() -> None:
    model = ExactPosterior(P0, Sine())
    x0 = torch.tensor([[0, 0, 1], [1, 1, 2]])
    valid = torch.ones_like(x0, dtype=torch.bool)
    bound = _masked_diffusion_nelbo(
        model,
        x0,
        num_time_samples=5,
        num_replicates=2,
        generator=torch.Generator().manual_seed(5),
    )
    expected = _replay(
        model,
        model.process,
        x0,
        valid,
        valid,
        num_time_samples=5,
        num_replicates=2,
        seed=5,
    )
    torch.testing.assert_close(bound.sequence_nll, expected, rtol=1e-12, atol=0.0)


def test_the_estimator_converges_under_another_schedule() -> None:
    # For a model that does not read the time, substituting a = alpha(t) in
    # int_0^1 -alpha'(t) (1 - alpha)^(|M| - 1) alpha^(n - |M|) dt gives the
    # same Beta integral for any schedule with alpha(0) = 1 and alpha(1) = 0:
    # the exact bound with Pairs is log 2 per sequence under Sine too. A draw
    # is v = w(t) 1{both masked} c with w = -alpha' / (1 - alpha), masked
    # with probability (1 - alpha)^2, so E[v^2] = c^2 int_0^1 alpha'(t)^2 dt
    # = c^2 pi^2 / 8. With one draw per stratum the variance of a sequence's
    # stratified mean is at most E[v^2] / K; over B sequences of two tokens
    # and R replicates, Var <= c^2 pi^2 / (8 K 4 B R), and Chebyshev's
    # inequality at delta = 1e-3 gives the tolerance.
    k, batch, replicates = 64, 16384, 4
    c = 2 * math.log(2)
    tolerance = math.sqrt(c**2 * math.pi**2 / (8 * k * 4 * batch * replicates) / 1e-3)
    x0 = torch.tensor([[0, 0], [1, 1]]).repeat(batch // 2, 1)
    bound = _masked_diffusion_nelbo(
        Pairs(Sine()),
        x0,
        num_time_samples=k,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(0),
    )
    assert abs(bound.nelbo - math.log(2) / 2) < tolerance
    assert tolerance < 0.02


@pytest.mark.parametrize("graph", ["absorbing", "uniform"])
def test_sedd_is_refused(graph: Literal["absorbing", "uniform"]) -> None:
    method = (
        sedd_method(mask_token_id=8, time_range=None)
        if graph == "absorbing"
        else sedd_uniform_method(vocab_size=9)
    )
    network = DDiTModel(
        DDiTConfig(
            vocab_size=9,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            time_conditioning=True,
        )
    )
    model = method.bind(network)
    with pytest.raises(IncompatibleComponentsError):
        _check_masked_bound(model)


def test_uniform_diffusion_is_refused() -> None:
    model = ExactPosterior(P0)
    model.process = UniformDiffusion(LogLinearInterpolatingSchedule(0.0), V)  # ty: ignore[invalid-assignment]  # the refused case
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        _check_masked_bound(model)


@pytest.mark.parametrize(
    ("ids", "kwargs", "error", "message"),
    [
        ([[0, 1, 1]], {"num_time_samples": 0}, ValueError, "at least 1"),
        ([[0, 1, 1]], {"num_time_samples": True}, TypeError, "integer"),
        (
            [[0, 1, 1]],
            {"num_time_samples": 1, "num_replicates": 0},
            ValueError,
            "at least 1",
        ),
        ([[0, 1, 1]], {"num_time_samples": 1, "t_min": 1.0}, ValueError, "t_min"),
        ([[0, MASK, 1]], {"num_time_samples": 1}, ValueError, "mask token"),
    ],
)
def test_invalid_inputs(
    ids: list, kwargs: dict, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _masked_diffusion_nelbo(
            ExactPosterior(P0), torch.tensor(ids), generator=torch.Generator(), **kwargs
        )


# --- the model-scoring task --------------------------------------------------------


def test_the_likelihood_task_through_the_runner() -> None:
    sequences = [[0, 0, 1], [1, 1, 2], [2, 0]]
    masks = [[True, True, True], [False, True, True], [True, True]]
    task = MaskedLikelihoodBound(
        sequences,
        target_masks=masks,
        num_time_samples=4,
        num_replicates=3,
        pad_token_id=0,
    )
    result = evaluate_bound(
        ExactPosterior(P0),
        task,
        generator=torch.Generator().manual_seed(7),
        batch_size=8,
    )
    padded = torch.tensor([[0, 0, 1], [1, 1, 2], [2, 0, 0]])
    valid = torch.tensor([[True] * 3, [True] * 3, [True, True, False]])
    target = torch.tensor([[True] * 3, [False, True, True], [True, True, False]])
    direct = _masked_diffusion_nelbo(
        ExactPosterior(P0),
        padded,
        valid,
        target_mask=target,
        num_time_samples=4,
        num_replicates=3,
        generator=torch.Generator().manual_seed(7),
    )
    assert result.metrics["nelbo"] == pytest.approx(direct.nelbo, rel=1e-12)
    assert result.metrics["nelbo_standard_error"] == pytest.approx(
        direct.standard_error, rel=1e-9
    )
    assert result.metrics["target_tokens"] == 7.0
    assert [row["target_tokens"] for row in result.per_example] == [3.0, 2.0, 2.0]
    conditions = result.conditions
    assert conditions["task"]["kind"] == "model_scoring"
    assert conditions["task"]["name"] == "masked_likelihood_bound"
    assert len(conditions["task"]["data"]["examples_sha256"]) == 64
    assert "sampler" not in conditions and "nfe" not in conditions
    json.loads(result.to_json())


def test_the_likelihood_task_over_several_batches() -> None:
    task = MaskedLikelihoodBound([[0, 0, 1]] * 5, num_time_samples=2, num_replicates=2)
    result = evaluate_bound(
        ExactPosterior(P0),
        task,
        generator=torch.Generator().manual_seed(0),
        batch_size=2,
    )
    assert result.metrics["target_tokens"] == 15.0
    assert len(result.per_example) == 5


def test_one_replicate_has_no_standard_error() -> None:
    # One replicate is accepted; its standard error is unavailable, reported
    # as NaN in the metrics and as the string "nan" in the JSON record.
    task = MaskedLikelihoodBound([[0, 0, 1]], num_time_samples=2, num_replicates=1)
    result = evaluate_bound(
        ExactPosterior(P0), task, generator=torch.Generator().manual_seed(0)
    )
    assert math.isfinite(result.metrics["nelbo"])
    assert math.isnan(result.metrics["nelbo_standard_error"])
    assert json.loads(result.to_json())["metrics"]["nelbo_standard_error"] == "nan"


# math.exp overflows a float above about 709.78: the first two values give a
# finite perplexity, the others do not.
_OVERFLOW_CASES = [
    (709.5, math.exp(709.5)),
    (709.78, math.exp(709.78)),
    (709.79, math.inf),
    (1e6, math.inf),
    (math.inf, math.inf),
    (math.nan, math.nan),
]


def _bound_with_value(value: float) -> LikelihoodBound:
    return LikelihoodBound(
        value=value,
        standard_error=math.nan,
        replicates=torch.tensor([value], dtype=torch.float64),
        sequence_nll=torch.tensor([[value]], dtype=torch.float64),
        per_sequence=torch.tensor([value], dtype=torch.float64),
        tokens_per_sequence=torch.tensor([1]),
        num_tokens=1,
        num_time_samples=1,
        t_min=0.0,
    )


def _same_float(actual: float, expected: float) -> bool:
    return actual == expected or (math.isnan(actual) and math.isnan(expected))


@pytest.mark.parametrize(("value", "expected"), _OVERFLOW_CASES)
def test_the_perplexity_bound_is_inf_where_exp_overflows(
    value: float, expected: float
) -> None:
    bound = _bound_with_value(value)
    assert _same_float(bound.perplexity_bound, expected)
    assert _same_float(bound.to_dict()["perplexity_bound"], expected)


@pytest.mark.parametrize(("value", "expected"), _OVERFLOW_CASES)
def test_the_tasks_perplexity_bound_is_inf_where_exp_overflows(
    value: float, expected: float
) -> None:
    task = MaskedLikelihoodBound([[0, 0, 1]], num_time_samples=1, num_replicates=1)
    scores = TaskScores(
        per_example=[{}],
        totals={"target_tokens": 1.0, "nll_sum/0": value, "alpha_one": 0.0},
    )
    metrics = task.aggregate([scores])
    assert _same_float(metrics["perplexity_bound"], expected)


def test_a_device_other_than_the_generators_is_refused() -> None:
    # One meaning for both kinds of task: the device the evaluation runs on,
    # which the generator must be on.
    task = MaskedLikelihoodBound([[0, 0, 1]], num_time_samples=1)
    with pytest.raises(ValueError, match="generator is on"):
        evaluate_bound(
            ExactPosterior(P0), task, generator=torch.Generator(), device="meta"
        )
    result = evaluate_bound(
        ExactPosterior(P0), task, generator=torch.Generator(), device="cpu"
    )
    assert result.conditions["device"] == "cpu"


def test_the_runner_checks_the_kind_of_task() -> None:
    task = MaskedLikelihoodBound([[0, 0, 1]], num_time_samples=1)
    with pytest.raises(ValueError, match="takes no sampler"):
        evaluate_bound(
            ExactPosterior(P0),
            task,
            sampler=object(),  # ty: ignore[invalid-argument-type]  # refused before use
            generator=torch.Generator(),
        )
    with pytest.raises(ValueError, match="needs a sampler"):
        evaluate_bound(
            ExactPosterior(P0),
            UnconditionalGeneration(1, 4),
            generator=torch.Generator(),
        )


@pytest.mark.parametrize(
    ("args", "kwargs", "error"),
    [
        (([[]],), {"num_time_samples": 1}, ValueError),
        (([[0, 1]],), {"num_time_samples": 1, "target_masks": [[True]]}, ValueError),
        (
            ([[0, 1]],),
            {"num_time_samples": 1, "target_masks": [[False, False]]},
            ValueError,
        ),
        (([[0.5, 1]],), {"num_time_samples": 1}, TypeError),
        (([[0, 1]],), {"num_time_samples": 0}, ValueError),
    ],
)
def test_invalid_likelihood_tasks(
    args: tuple, kwargs: dict, error: type[Exception]
) -> None:
    with pytest.raises(error):
        MaskedLikelihoodBound(*args, **kwargs)


# --- the times of the strata -------------------------------------------------------


@pytest.mark.parametrize("num_time_samples", [1, 7, 64, 4096])
@pytest.mark.parametrize("t_min", [0.0, 0.25])
def test_stratum_times_stay_inside_at_both_ends_of_the_offsets(
    num_time_samples: int, t_min: float
) -> None:
    # The largest float64 below one, the largest float32 below one (for which
    # k + offset rounds to k + 1 in float32 when k is large), and zero.
    offsets = torch.tensor(
        [math.nextafter(1.0, 0.0), 1.0 - 2.0**-24, 0.0], dtype=torch.float64
    )
    for k in (0, num_time_samples - 1):
        t = stratified_times(offsets, k, num_time_samples, t_min)
        assert t.dtype == torch.float32
        assert bool((t > 0).all()) and bool((t <= 1).all())
        assert bool((t >= t_min).all())
        weight = 1 / t
        assert bool(torch.isfinite(weight).all())
    # The rounding that the construction avoids: in float32, 63 + (1 - 2^-24)
    # is 64, so 1 - (k + offset) / K would be exactly 0.
    offset32 = torch.tensor(1.0 - 2.0**-24, dtype=torch.float32)
    assert float(1 - (63 + offset32) / 64) == 0.0


def test_the_estimator_is_finite_with_offsets_at_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every offset forced to the largest float64 below one, so every draw is
    # at the smallest time of its stratum, the last stratum's next to 0.
    real = torch.rand

    def near_one(
        *size: int, dtype: torch.dtype | None = None, **kwargs: object
    ) -> Tensor:
        if dtype == torch.float64:
            return torch.full(size, math.nextafter(1.0, 0.0), dtype=torch.float64)
        return real(*size, dtype=dtype, **kwargs)  # ty: ignore[no-matching-overload]  # passes the caller's arguments through

    monkeypatch.setattr(torch, "rand", near_one)
    bound = _masked_diffusion_nelbo(
        ExactPosterior(P0),
        torch.tensor([[0, 0, 1], [1, 1, 2]]),
        num_time_samples=64,
        num_replicates=2,
        generator=torch.Generator().manual_seed(0),
    )
    assert bool(torch.isfinite(bound.sequence_nll).all())


def test_the_task_names_a_truncated_estimate_apart() -> None:
    task = MaskedLikelihoodBound([[0, 0, 1], [1, 1, 2]], num_time_samples=2, t_min=0.25)
    result = evaluate_bound(
        ExactPosterior(P0), task, generator=torch.Generator().manual_seed(0)
    )
    assert set(result.metrics) == {
        "truncated_nelbo",
        "truncated_nelbo_standard_error",
        "truncated_bits_per_token",
        "target_tokens",
        "alpha_one",
    }
    assert set(result.per_example[0]) == {"truncated_nelbo", "target_tokens"}
