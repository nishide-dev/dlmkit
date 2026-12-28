"""FLUNGSampler: the backtrack of FLUNG eq. 21, the prediction with the
previous estimate as the self-conditioning input, the estimate under the
tempered nucleus, and the fresh-noise arrival of eq. 22.

Two models: a DDiT network that reads continuous states and returns logits,
with a self-conditioning input, around an ``EmbeddingRepresentation`` (random
float32 weights); and a stand-in with literal weights whose sampling is
repeated by hand in Python floats. The stand-in's states and predictions are
float32 (the prior's dtype and ``SoftmaxParameterization``'s), so the hand
values, computed in float64, agree to a few float32 rounding errors of values
of order 1: the comparisons use ``atol=1e-5``.
"""

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.gaussian import expected_embedding
from dlmkit.methods import BoundMethod, DiffusionMethod
from dlmkit.models import (
    DDiTConfig,
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
)
from dlmkit.objectives import GaussianCrossEntropyObjective
from dlmkit.parameterizations import SoftmaxParameterization, X0Parameterization
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion
from dlmkit.samplers import FLUNGSampler, StepSampler
from dlmkit.samplers.flung import _estimate_probabilities
from dlmkit.schedules import (
    CosineGaussianSchedule,
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
)
from dlmkit.types import DiffusionState, Prediction

VOCAB, DIM = 12, 4
B, L = 2, 5
ATOL = 1e-5


def _model(self_condition: bool = True) -> BoundMethod:
    config = EmbeddingDiffusionConfig(
        network=DDiTConfig(
            vocab_size=VOCAB,
            embedding_dim=DIM,
            output="logits",
            self_condition=self_condition,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            dropout=0.0,
            time_conditioning=True,
        ),
        representation=EmbeddingRepresentationConfig(VOCAB, DIM, row_norm=1.2),
    )
    method = DiffusionMethod(
        GaussianDiffusion(LinearGaussianSchedule()),
        SoftmaxParameterization(),
        GaussianCrossEntropyObjective(
            self_condition_probability=0.5 if self_condition else 0.0
        ),
    )
    model = method.bind(EmbeddingDiffusionModel(config))
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    return model.eval()


def _sample(sample: Callable[..., Any], model: object, seed: int) -> Any:
    return sample(
        model,
        batch_size=B,
        seq_len=L,
        generator=torch.Generator().manual_seed(seed),
    )


def _recording(model: Any) -> tuple[list[DiffusionState], list[Tensor]]:
    """Record the states the model predicts on, and the predictions."""
    states: list[DiffusionState] = []
    predictions: list[Tensor] = []
    predict = model.predict

    def recorded(state: DiffusionState) -> Prediction:
        states.append(state)
        out = predict(state)
        assert out.log_probs is not None
        predictions.append(out.log_probs)
        return out

    model.predict = recorded
    return states, predictions


# The loop and the step form.


@pytest.mark.parametrize(
    "sampler",
    [
        FLUNGSampler(LinearTimeGrid(6, t_end=0.01)),
        FLUNGSampler(
            LinearTimeGrid(4, t_end=0.0), gamma=2.0, temperature=0.3, top_p=0.9
        ),
    ],
)
def test_the_step_form_runs_the_loop_s_computation(sampler: FLUNGSampler) -> None:
    # The same model states, tokens and generator state, also when the step
    # form is run again (set_timesteps resets its run).
    model = _model()
    states, _ = _recording(model)

    def run(sample: Callable[..., Any]) -> tuple[Any, list[DiffusionState], Tensor]:
        states.clear()
        generator = torch.Generator().manual_seed(3)
        out = sample(model, batch_size=B, seq_len=L, generator=generator)
        return out, list(states), generator.get_state()

    loop = run(sampler.sample_bound)
    scheduler = sampler.scheduler_bound(model)
    for _ in range(2):
        steps = run(StepSampler(scheduler).sample_bound)
        assert torch.equal(loop[0].tokens, steps[0].tokens)
        assert loop[0].nfe == steps[0].nfe == len(loop[1]) == len(steps[1])
        assert loop[0].final_state is None and steps[0].final_state is None
        for first, second in zip(loop[1], steps[1], strict=True):
            assert torch.equal(first.x, second.x)
            assert torch.equal(first.t, second.t)
            assert first.self_condition is not None
            assert second.self_condition is not None
            assert torch.equal(first.self_condition, second.self_condition)
        assert torch.equal(loop[2], steps[2])
    assert loop[0].nfe == len(sampler.time_grid.times(device=torch.device("cpu"))) - 1
    assert loop[0].tokens.shape == (B, L) and loop[0].tokens.dtype == torch.long


def test_every_draw_comes_from_the_generator() -> None:
    # The tokens of a small random network vary little, so the states the
    # model is called on are compared too.
    model = _model()
    states, _ = _recording(model)
    sampler = FLUNGSampler(LinearTimeGrid(4, t_end=0.01), temperature=0.5, top_p=0.9)

    def run(seed: int) -> tuple[Tensor, Tensor]:
        states.clear()
        tokens = _sample(sampler.sample_bound, model, seed=seed).tokens
        return tokens, torch.stack([state.x for state in states])

    torch.manual_seed(1)
    before = torch.random.get_rng_state()
    first = run(7)
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.manual_seed(12345)
    second = run(7)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    # Another seed changes the states (the comparison can fail).
    assert not torch.equal(first[1], run(8)[1])


def test_the_model_is_called_at_backtracked_times_above_zero() -> None:
    model = _model()
    states, _ = _recording(model)
    grid = LinearTimeGrid(4, t_end=0.0)
    _sample(FLUNGSampler(grid, gamma=5.0).sample_bound, model, seed=3)
    times = grid.times(device=torch.device("cpu"))
    assert len(states) == 4
    for i, state in enumerate(states):
        t = state.t
        assert t.shape == (B,) and t.dtype == times.dtype
        # t_s = 1 - a (1 - t) with a = clip(1 - 5 (t - t'), 0, 1): here a =
        # 0, so t_s = 1, in every step but the last's (t' = 0, a = 0 too).
        assert bool((t >= times[i]).all()) and bool((t > 0).all())
        assert bool((t <= 1).all())


def test_the_self_conditioning_input_is_zero_then_the_previous_estimate() -> None:
    model = _model()
    states, predictions = _recording(model)
    _sample(FLUNGSampler(LinearTimeGrid(3, t_end=0.01)).sample_bound, model, seed=4)
    first = states[0].self_condition
    assert first is not None and not bool(first.any())
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    table = representation.encode(torch.arange(VOCAB)[None])[0]
    for previous, state in zip(predictions, states[1:], strict=False):
        expected = expected_embedding(previous.exp(), table.to(previous.dtype))
        assert state.self_condition is not None
        assert torch.equal(state.self_condition, expected.to(state.x.dtype))


@pytest.mark.parametrize(("steps", "reads"), [(5, 1), (1, 0)])
def test_the_table_is_read_at_most_once_per_call(steps: int, reads: int) -> None:
    # A one-step run makes no estimate, so it never reads the table.
    model = _model()
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    calls: list[tuple[int, ...]] = []
    encode = representation.encode

    def counted(input_ids: Tensor) -> Tensor:
        calls.append(tuple(input_ids.shape))
        return encode(input_ids)

    representation.encode = counted
    _sample(FLUNGSampler(LinearTimeGrid(steps, t_end=0.01)).sample_bound, model, seed=3)
    assert calls == [(1, VOCAB)] * reads


def test_gamma_zero_is_the_fresh_noise_update() -> None:
    # With gamma = 0 the backtrack keeps the state (a = 1, t_s = t): each
    # call is at the grid time on the previous arrival. The backtrack's draw
    # is still made, so the hand loop draws it too.
    model = _model()
    grid = LinearTimeGrid(3, t_end=0.01)
    states, _ = _recording(model)
    out = _sample(FLUNGSampler(grid, gamma=0.0).sample_bound, model, seed=5)
    model.predict = type(model).predict.__get__(model)  # the original
    times = grid.times(device=torch.device("cpu"))
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    table = representation.encode(torch.arange(VOCAB)[None])[0]
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(B, L, DIM, generator=generator)
    condition = torch.zeros_like(x)
    for i in range(3):
        torch.randn(x.shape, generator=generator)  # the backtrack's z
        assert torch.equal(states[i].x, x)
        assert torch.equal(states[i].t, times[i].expand(B))
        log_probs = model.predict(
            DiffusionState(x=x, t=times[i].expand(B), self_condition=condition)
        ).log_probs
        assert log_probs is not None
        if i == 2:
            assert torch.equal(out.tokens, log_probs.argmax(dim=-1))
            break
        estimate = expected_embedding(log_probs.exp(), table.to(log_probs.dtype))
        condition = estimate
        noise = torch.randn(x.shape, generator=generator)
        t_next = times[i + 1].double()
        x = ((1 - t_next) * estimate.double() + t_next * noise.double()).float()


# The estimate's probabilities.


def test_temperature_one_and_top_p_one_give_the_prediction_exactly() -> None:
    logits = torch.randn(3, 4, 7, generator=torch.Generator().manual_seed(0))
    log_probs = logits.log_softmax(dim=-1)
    assert torch.equal(_estimate_probabilities(log_probs, 1.0, 1.0), log_probs.exp())


def test_the_temperature_sharpens_the_distribution() -> None:
    probs = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    out = _estimate_probabilities(probs.log(), 0.5, 1.0)
    expected = probs**2 / (probs**2).sum()
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("top_p", [1.0, 0.9])
def test_a_tiny_temperature_gives_the_one_hot_argmax(top_p: float) -> None:
    # 1e-40 sends every value but the row's maximum to -inf in float32.
    logits = torch.randn(3, 4, 7, generator=torch.Generator().manual_seed(1))
    log_probs = logits.log_softmax(dim=-1)
    out = _estimate_probabilities(log_probs, 1e-40, top_p)
    assert bool(torch.isfinite(out).all())
    expected = torch.nn.functional.one_hot(log_probs.argmax(dim=-1), 7).float()
    assert torch.equal(out, expected)


def test_a_tiny_temperature_samples_finite_states() -> None:
    model = _model()
    states, _ = _recording(model)
    sampler = FLUNGSampler(LinearTimeGrid(3, t_end=0.01), temperature=1e-40)
    _sample(sampler.sample_bound, model, seed=3)
    for state in states:
        assert bool(torch.isfinite(state.x).all())
        assert state.self_condition is not None
        assert bool(torch.isfinite(state.self_condition).all())


@pytest.mark.parametrize(
    ("top_p", "kept"),
    [(0.3, [0]), (0.6, [0, 1]), (0.79, [0, 1]), (0.85, [0, 1, 2]), (1.0, [0, 1, 2])],
)
def test_the_nucleus_is_the_smallest_set_reaching_top_p(
    top_p: float, kept: list[int]
) -> None:
    # Token 0 (0.5) is always kept; token 1 (0.3) once 0.5 is short of
    # top_p; token 2 (0.2) once 0.8 is.
    probs = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64)[[1, 2, 0]]
    out = _estimate_probabilities(probs.log(), 1.0, top_p)
    assert out.nonzero().flatten().tolist() == kept
    expected = torch.zeros_like(probs)
    expected[kept] = probs[kept] / probs[kept].sum()
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-15)


def test_tied_tokens_at_the_boundary_keep_one_of_them() -> None:
    probs = torch.tensor([0.3, 0.4, 0.3], dtype=torch.float64)
    out = _estimate_probabilities(probs.log(), 1.0, 0.6)
    assert out[1] > 0
    assert int((out > 0).sum()) == 2


# A literal case of one full step and the last, repeated by hand. At this
# seed the first step's nucleus keeps one token at the first position and two
# of three at the second.

TABLE = [[1.0, 0.0], [0.0, 1.0], [-0.6, 0.8]]
TO_LOGITS = [[1.5, -0.5, 0.3], [0.2, 1.0, -0.7]]
FROM_CONDITION = [[0.4, 0.0, -0.3], [-0.2, 0.6, 0.1]]
TIME_BIAS = [0.5, -0.25, 0.0]
NOISE_SCALE, GAMMA, TEMPERATURE, TOP_P = 2.0, 2.0, 2.0, 0.7
GRID = LinearTimeGrid(2, t_end=0.2)  # 1, 0.6, 0.2


class _Network(nn.Module):
    capabilities = ("self_condition",)


class _Representation(nn.Module):
    embedding_dim = 2

    def encode(self, input_ids: Tensor) -> Tensor:
        return torch.tensor(TABLE)[input_ids]

    def decode_logits(self, x: Tensor) -> Tensor:
        raise AssertionError("not used by the sampler")

    def decode(self, x: Tensor) -> Tensor:
        raise AssertionError("not used by the sampler")


class _LiteralModel:
    """``logits = x W + s U + t b`` with ``s`` the self-conditioning input."""

    def __init__(self) -> None:
        self.network = _Network()
        self.process = GaussianDiffusion(
            LinearGaussianSchedule(noise_scale=NOISE_SCALE)
        )
        self.representation = _Representation()
        self.parameterization = SoftmaxParameterization()
        self.states: list[DiffusionState] = []

    def predict(self, state: DiffusionState) -> Prediction:
        self.states.append(state)
        assert state.self_condition is not None
        logits = (
            state.x @ torch.tensor(TO_LOGITS)
            + state.self_condition @ torch.tensor(FROM_CONDITION)
            + state.t.reshape(-1, 1, 1) * torch.tensor(TIME_BIAS)
        )
        return Prediction(log_probs=logits.float().log_softmax(dim=-1))


def _logits(x: list[float], s: list[float], t: float) -> list[float]:
    return [
        sum(x[d] * TO_LOGITS[d][v] for d in range(2))
        + sum(s[d] * FROM_CONDITION[d][v] for d in range(2))
        + t * TIME_BIAS[v]
        for v in range(3)
    ]


def _estimate(logits: list[float]) -> list[float]:
    """The expected row under the tempered nucleus."""
    scaled = [value / TEMPERATURE for value in logits]
    top = max(scaled)
    weights = [math.exp(value - top) for value in scaled]
    probs = [w / sum(weights) for w in weights]
    order = sorted(range(3), key=lambda v: -probs[v])
    kept, before = [], 0.0
    for v in order:
        if before <= TOP_P or not kept:
            kept.append(v)
        before += probs[v]
    mass = sum(probs[v] for v in kept)
    return [sum(probs[v] / mass * TABLE[v][d] for v in kept) for d in range(2)]


def _backtrack(t: float, t_next: float) -> tuple[float, float, float]:
    a = min(1.0, max(0.0, 1 - GAMMA * (t - t_next)))
    s = 1 - a * (1 - t)
    return a, s, NOISE_SCALE * math.sqrt(s * s - a * a * t * t)


def test_the_sampler_on_literal_numbers() -> None:
    model = _LiteralModel()
    sampler = FLUNGSampler(GRID, gamma=GAMMA, temperature=TEMPERATURE, top_p=TOP_P)
    out = sampler.sample_bound(
        model, batch_size=1, seq_len=2, generator=torch.Generator().manual_seed(9)
    )
    generator = torch.Generator().manual_seed(9)
    draws = [torch.randn(1, 2, 2, generator=generator)[0].tolist() for _ in range(4)]
    prior, z0, eps0, z1 = draws
    t0, t1, t2 = 1.0, 0.6, 0.2
    states, tokens = [], []
    a, s, std = _backtrack(t0, t1)
    first = [
        [a * NOISE_SCALE * p + std * z for p, z in zip(prior[k], z0[k], strict=True)]
        for k in range(2)
    ]
    states.append((first, s, [[0.0, 0.0], [0.0, 0.0]]))
    estimates = [_estimate(_logits(row, [0.0, 0.0], s)) for row in first]
    arrival = [
        [
            (1 - t1) * e + NOISE_SCALE * t1 * n
            for e, n in zip(estimates[k], eps0[k], strict=True)
        ]
        for k in range(2)
    ]
    a, s, std = _backtrack(t1, t2)
    second = [
        [a * x + std * z for x, z in zip(arrival[k], z1[k], strict=True)]
        for k in range(2)
    ]
    states.append((second, s, estimates))
    for row, condition in zip(second, estimates, strict=True):
        logits = _logits(row, condition, s)
        tokens.append(max(range(3), key=lambda v: logits[v]))
    assert out.tokens.tolist() == [tokens]
    assert out.nfe == 2
    assert len(model.states) == 2
    for state, (x, t, condition) in zip(model.states, states, strict=True):
        torch.testing.assert_close(
            state.x, torch.tensor([x]), rtol=0, atol=ATOL, check_dtype=False
        )
        torch.testing.assert_close(
            state.t, torch.tensor([t]), rtol=0, atol=ATOL, check_dtype=False
        )
        assert state.self_condition is not None
        torch.testing.assert_close(
            state.self_condition,
            torch.tensor([condition]),
            rtol=0,
            atol=ATOL,
            check_dtype=False,
        )


class _HalfPrecisionModel(_LiteralModel):
    """The literal model with its log-probabilities in bfloat16."""

    def __init__(self) -> None:
        super().__init__()
        self.predictions: list[Tensor] = []

    def predict(self, state: DiffusionState) -> Prediction:
        log_probs = super().predict(state).log_probs
        assert log_probs is not None
        self.predictions.append(log_probs.bfloat16())
        return Prediction(log_probs=self.predictions[-1])


def test_a_lower_precision_prediction_gives_a_float32_estimate() -> None:
    model = _HalfPrecisionModel()
    sampler = FLUNGSampler(GRID, gamma=GAMMA, temperature=TEMPERATURE, top_p=TOP_P)
    out = sampler.sample_bound(
        model, batch_size=1, seq_len=2, generator=torch.Generator().manual_seed(9)
    )
    assert out.tokens.shape == (1, 2)
    first = model.predictions[0].float()
    probs = _estimate_probabilities(first, TEMPERATURE, TOP_P)
    expected = expected_embedding(probs, torch.tensor(TABLE))
    condition = model.states[1].self_condition
    assert condition is not None and condition.dtype == torch.float32
    assert torch.equal(condition, expected)


# Checks.


class _StandIn:
    """A model with the given components and a network declaring the given
    capabilities, for the checks only."""

    def __init__(
        self,
        *,
        process: object = None,
        parameterization: object = None,
        capabilities: tuple[str, ...] = ("self_condition",),
        representation: object = "default",
    ) -> None:
        # Capabilities are class-level declarations.
        self.network = type("_Declared", (nn.Module,), {"capabilities": capabilities})()
        self.process = process or GaussianDiffusion(LinearGaussianSchedule())
        self.parameterization = parameterization or SoftmaxParameterization()
        self.representation = (
            EmbeddingRepresentation(EmbeddingRepresentationConfig(VOCAB, DIM))
            if representation == "default"
            else representation
        )

    def predict(self, state: DiffusionState) -> Prediction:
        raise AssertionError("the checks come before any call")


def test_the_sampler_accepts_the_stand_in() -> None:
    model = _StandIn()
    FLUNGSampler(LinearTimeGrid(2)).check(model)  # ty: ignore[invalid-argument-type] - a stand-in model


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: _StandIn(capabilities=()), "self_condition"),
        (lambda: _StandIn(parameterization=X0Parameterization()), "log_probs"),
        (
            lambda: _StandIn(process=GaussianDiffusion(CosineGaussianSchedule())),
            "LinearGaussianSchedule",
        ),
        (
            lambda: _StandIn(
                process=MaskedDiffusion(LogLinearInterpolatingSchedule(), 0)
            ),
            "HasGaussianSchedule",
        ),
        (lambda: _StandIn(representation=None), "HasTokenEncoding"),
    ],
    ids=["no_self_condition", "x0", "cosine", "masked", "no_representation"],
)
def test_the_sampler_refuses_models_it_cannot_sample(
    build: Callable[[], _StandIn], match: str
) -> None:
    model = build()
    sampler = FLUNGSampler(LinearTimeGrid(2))
    with pytest.raises(IncompatibleComponentsError, match=match):
        sampler.check(model)  # ty: ignore[invalid-argument-type] - a stand-in model
    with pytest.raises(IncompatibleComponentsError, match=match):
        sampler.scheduler_bound(model)  # ty: ignore[invalid-argument-type] - a stand-in model
    with pytest.raises(IncompatibleComponentsError, match=match):
        sampler.sample_bound(model, batch_size=1, seq_len=2)  # ty: ignore[invalid-argument-type] - a stand-in model


@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        ({"gamma": -1.0}, ValueError, "gamma"),
        ({"gamma": math.inf}, ValueError, "gamma"),
        ({"gamma": True}, TypeError, "gamma"),
        ({"temperature": 0.0}, ValueError, "temperature"),
        ({"temperature": math.nan}, ValueError, "temperature"),
        ({"temperature": "1"}, TypeError, "temperature"),
        ({"top_p": 0.0}, ValueError, "top_p"),
        ({"top_p": 1.5}, ValueError, "top_p"),
        ({"top_p": math.nan}, ValueError, "top_p"),
        ({"top_p": None}, TypeError, "top_p"),
    ],
)
def test_the_arguments_are_checked(
    arguments: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        FLUNGSampler(LinearTimeGrid(2), **arguments)


def test_the_grid_must_start_at_one() -> None:
    with pytest.raises(ValueError, match="start at t = 1"):
        FLUNGSampler(LinearTimeGrid(2, t_start=0.9))
    with pytest.raises(TypeError, match="TimeGrid"):
        FLUNGSampler([1.0, 0.0])  # ty: ignore[invalid-argument-type] - the test passes an invalid type on purpose


def test_the_defaults() -> None:
    sampler = FLUNGSampler(LinearTimeGrid(2))
    assert (sampler.gamma, sampler.temperature, sampler.top_p) == (5.0, 1.0, 1.0)
