"""The masked-diffusion likelihood bound: its value, its randomness, and the
models it refuses."""

import itertools
import math
from typing import Literal

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import LikelihoodBound, masked_diffusion_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLMModel, mdlm_config, sedd_config
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

V = 3  # clean tokens 0, 1, 2; the mask is 3
MASK = V


class _Provides:
    provides = ("log_probs",)


class ExactPosterior:
    """A model whose prediction is the exact posterior ``q(x_0^i | x_t)``
    of a distribution ``p0`` over sequences of length 2, found by
    enumeration (no network)."""

    def __init__(self, p0: dict[tuple[int, int], float], eps: float = 0.0) -> None:
        self.p0 = p0
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=eps), MASK)
        self.parameterization = _Provides()
        self.representation = None

    def predict(self, state: DiffusionState) -> Prediction:
        rows = []
        for xt in state.x.tolist():
            row = []
            for i in range(2):
                weights = torch.zeros(V + 1, dtype=torch.float64)
                for x0, p in self.p0.items():
                    if all(xt[j] in (x0[j], MASK) for j in range(2)):
                        weights[x0[i]] += p
                row.append((weights / weights.sum()).log())
            rows.append(torch.stack(row))
        return Prediction(log_probs=torch.stack(rows))


class Constant:
    """A model that predicts the same distribution at every position."""

    def __init__(self, log_probs: Tensor) -> None:
        self.log_probs = log_probs
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.parameterization = _Provides()
        self.representation = None

    def predict(self, state: DiffusionState) -> Prediction:
        b, length = state.x.shape
        return Prediction(log_probs=self.log_probs.expand(b, length, -1))


P0 = {(0, 0): 0.4, (0, 1): 0.1, (1, 1): 0.3, (2, 0): 0.2}


def test_the_bound_of_the_exact_posterior_is_the_entropy() -> None:
    # With alpha(1) = 0 the expected bound under the exact posterior equals
    # the entropy of the data (docs/discrete-diffusion.md, 6.7 (F)). Each
    # sequence's bound is estimated with K samples; the tolerance is five
    # standard errors of the weighted mean, from the reported errors.
    model = ExactPosterior(P0)
    generator = torch.Generator().manual_seed(0)
    k = 4000
    total = variance = 0.0
    for x0, p in P0.items():
        bound = masked_diffusion_nelbo(
            model, torch.tensor([x0]), num_samples=k, generator=generator
        )
        total += p * 2 * bound.nelbo  # nats per sequence
        variance += (p * 2 * bound.standard_error) ** 2
    entropy = -sum(p * math.log(p) for p in P0.values())
    assert abs(total - entropy) < 5 * math.sqrt(variance)
    assert math.sqrt(variance) < 0.02


def test_a_wrong_model_has_a_larger_bound_than_the_entropy() -> None:
    uniform = torch.full((V + 1,), -math.log(V), dtype=torch.float64)
    uniform[MASK] = -math.inf
    model = Constant(uniform)
    generator = torch.Generator().manual_seed(1)
    bound = masked_diffusion_nelbo(
        model, torch.tensor([[0, 1, 2, 0]]), num_samples=2000, generator=generator
    )
    # A prediction that ignores the state has the integrand -log q(x0) at
    # every t, so the bound is log 3 per token.
    assert abs(bound.nelbo - math.log(V)) < 5 * bound.standard_error
    assert bound.nelbo > 0


def test_the_estimate_is_the_mean_of_the_samples() -> None:
    model = ExactPosterior(P0)
    ids = torch.tensor([[0, 1], [2, 0], [1, 1]])
    bound = masked_diffusion_nelbo(
        model, ids, num_samples=50, generator=torch.Generator().manual_seed(2)
    )
    assert isinstance(bound, LikelihoodBound)
    assert bound.samples.shape == (50,)
    assert bound.samples.dtype == torch.float64
    assert bound.nelbo == pytest.approx(float(bound.samples.mean()), rel=1e-12)
    assert bound.standard_error == pytest.approx(
        float(bound.samples.std()) / math.sqrt(50), rel=1e-12
    )
    assert bound.num_tokens == 6
    # Every sequence has two tokens: the per-sequence means average to nelbo.
    assert float(bound.per_sequence.mean()) == pytest.approx(bound.nelbo, rel=1e-12)
    assert bound.bits_per_token == pytest.approx(bound.nelbo / math.log(2))
    assert bound.perplexity_bound == pytest.approx(math.exp(bound.nelbo))
    record = bound.to_dict()
    assert record["num_samples"] == 50 and record["num_tokens"] == 6


def test_padding_is_not_counted() -> None:
    model = ExactPosterior(P0)
    ids = torch.tensor([[0, 1], [2, 0]])
    mask = torch.tensor([[True, True], [True, False]])
    bound = masked_diffusion_nelbo(
        model, ids, mask, num_samples=20, generator=torch.Generator().manual_seed(3)
    )
    assert bound.num_tokens == 3


def test_every_random_number_comes_from_the_generator() -> None:
    model = ExactPosterior(P0)
    ids = torch.tensor([[0, 1], [1, 1]])
    torch.manual_seed(0)
    state = torch.get_rng_state()
    first = masked_diffusion_nelbo(
        model, ids, num_samples=30, generator=torch.Generator().manual_seed(4)
    )
    assert torch.equal(torch.get_rng_state(), state)
    torch.manual_seed(123)
    second = masked_diffusion_nelbo(
        model, ids, num_samples=30, generator=torch.Generator().manual_seed(4)
    )
    other = masked_diffusion_nelbo(
        model, ids, num_samples=30, generator=torch.Generator().manual_seed(5)
    )
    assert torch.equal(first.samples, second.samples)
    assert not torch.equal(first.samples, other.samples)


def _tiny(schedule: LogLinearInterpolatingSchedule | None = None) -> DiffusionLMModel:
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=9,
        schedule=schedule,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
    )
    return DiffusionLMModel(config)


def test_a_composed_model_with_alpha_one_zero() -> None:
    model = _tiny(schedule=LogLinearInterpolatingSchedule(eps=0.0))
    model.train()
    ids = torch.randint(0, 8, (3, 6), generator=torch.Generator().manual_seed(0))
    bound = masked_diffusion_nelbo(
        model, ids, num_samples=8, generator=torch.Generator().manual_seed(0)
    )
    assert math.isfinite(bound.nelbo) and bound.nelbo > 0
    assert model.training  # restored
    again = masked_diffusion_nelbo(
        model, ids, num_samples=8, generator=torch.Generator().manual_seed(0)
    )
    assert torch.equal(bound.samples, again.samples)  # eval mode: no dropout


def test_a_schedule_with_alpha_one_above_zero_is_refused() -> None:
    model = _tiny()  # the MDLM preset: alpha(1) = 1e-3
    with pytest.raises(IncompatibleComponentsError, match=r"alpha\(1\)"):
        masked_diffusion_nelbo(
            model,
            torch.zeros(1, 4, dtype=torch.long),
            num_samples=1,
            generator=torch.Generator(),
        )
    # A network that does not read the time can be evaluated after a swap.
    model.swap(process=MaskedDiffusion(LogLinearInterpolatingSchedule(0.0), 8))
    masked_diffusion_nelbo(
        model,
        torch.zeros(1, 4, dtype=torch.long),
        num_samples=1,
        generator=torch.Generator(),
    )


@pytest.mark.parametrize("graph", ["absorbing", "uniform"])
def test_sedd_is_refused(graph: Literal["absorbing", "uniform"]) -> None:
    config = sedd_config(
        graph=graph, vocab_size=9, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
    )
    model = DiffusionLMModel(config)
    with pytest.raises(IncompatibleComponentsError):
        masked_diffusion_nelbo(
            model,
            torch.zeros(1, 4, dtype=torch.long),
            num_samples=1,
            generator=torch.Generator(),
        )


def test_uniform_diffusion_is_refused() -> None:
    model = Constant(torch.zeros(V + 1))
    model.process = UniformDiffusion(LogLinearInterpolatingSchedule(0.0), V)  # ty: ignore[invalid-assignment]  # the refused case
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        masked_diffusion_nelbo(
            model,
            torch.zeros(1, 2, dtype=torch.long),
            num_samples=1,
            generator=torch.Generator(),
        )


@pytest.mark.parametrize(
    ("ids", "samples", "error", "message"),
    [
        ([[0, 1]], 0, ValueError, "at least 1"),
        ([[0, 1]], True, TypeError, "integer"),
        ([[0, MASK]], 1, ValueError, "mask token"),
    ],
)
def test_invalid_inputs(
    ids: list, samples: int, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        masked_diffusion_nelbo(
            ExactPosterior(P0),
            torch.tensor(ids),
            num_samples=samples,
            generator=torch.Generator(),
        )


def test_no_valid_token() -> None:
    with pytest.raises(ValueError, match="no valid token"):
        masked_diffusion_nelbo(
            ExactPosterior(P0),
            torch.tensor([[0, 1]]),
            torch.tensor([[False, False]]),
            num_samples=1,
            generator=torch.Generator(),
        )


def test_every_pair_of_the_data_is_in_the_support() -> None:
    # The exact posterior is finite at the data: a guard on the test model.
    model = ExactPosterior(P0)
    states = torch.tensor(list(itertools.product(range(V + 1), repeat=2)))
    log_probs = model.predict(
        DiffusionState(x=states, t=torch.ones(len(states)))
    ).log_probs
    assert log_probs is not None
    for row, xt in enumerate(states.tolist()):
        for x0 in P0:
            if all(xt[j] in (x0[j], MASK) for j in range(2)):
                assert all(
                    math.isfinite(float(log_probs[row, j, x0[j]])) for j in range(2)
                )
