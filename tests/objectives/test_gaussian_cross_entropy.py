"""GaussianCrossEntropyObjective: the cross-entropy at every time on the Gaussian
path over the representation's embeddings (FLUNG eq. 6), with
self-conditioning on the expected embedding (FLUNG eq. 7).

The model is a DDiT network that reads continuous states and returns logits,
with a self-conditioning input, around an ``EmbeddingRepresentation``, in
float64 with random weights. ``SoftmaxParameterization`` returns float32
log-probabilities, so the losses compared below are sums of float32 terms:
their relative error is a few float32 rounding errors per term (``N eps32``
with ``N`` the number of valid tokens, here below ``1e-5``), and the
comparisons use ``rtol=1e-5``.
"""

import math
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.gaussian import expected_embedding
from dlmkit.models import (
    DDiTConfig,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
)
from dlmkit.objectives import DenoisingModel, GaussianCrossEntropyObjective
from dlmkit.parameterizations import (
    SoftmaxParameterization,
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.schedules import (
    LinearGaussianSchedule,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from dlmkit.schedules.time_samplers import TimeSampler
from dlmkit.types import CorruptionOutput, DiffusionState, Prediction

VOCAB, DIM = 12, 4
B, L = 4, 5
RTOL = 1e-5


def _network(self_condition: bool = True) -> DDiTConfig:
    return DDiTConfig(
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
    )


def _model(
    objective: GaussianCrossEntropyObjective, self_condition: bool = True
) -> DiffusionLanguageModel:
    config = DiffusionLanguageModelConfig(
        network=_network(self_condition),
        representation=EmbeddingRepresentationConfig(VOCAB, DIM, row_norm=1.2),
        process=GaussianDiffusion(LinearGaussianSchedule()),
        parameterization=SoftmaxParameterization(),
        objective=objective,
    )
    model = DiffusionLanguageModel(config)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.5 * torch.randn(parameter.shape, generator=generator))
    return model.to(torch.float64).eval()


def _objective(model: DiffusionLanguageModel) -> GaussianCrossEntropyObjective:
    objective = model.objective
    assert isinstance(objective, GaussianCrossEntropyObjective)
    return objective


def _representation(model: DiffusionLanguageModel) -> EmbeddingRepresentation:
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    return representation


def _table(model: DiffusionLanguageModel) -> Tensor:
    """The learned embedding table (its weight, before normalisation)."""
    return _representation(model).embedding.weight


def _batch() -> tuple[Tensor, Tensor]:
    ids = torch.randint(0, VOCAB, (B, L), generator=torch.Generator().manual_seed(1))
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[1, 3:] = False
    mask[3, 1:] = False
    return ids, mask


def _loss(model: DiffusionLanguageModel, seed: int = 2, **options: Any) -> Tensor:
    ids, mask = _batch()
    out = _objective(model)(
        model, ids, mask, generator=torch.Generator().manual_seed(seed)
    )
    assert set(out.metrics) == {"cross_entropy", "self_conditioned_rows"}
    return out.loss


def _by_hand(
    model: DiffusionLanguageModel,
    probability: float,
    seed: int = 2,
    *,
    detach: bool = True,
) -> tuple[Tensor, Tensor]:
    """The loss from the objective's draws (the times, the noise, then the
    rows to self-condition), repeated from the same seed; and the rows."""
    ids, mask = _batch()
    generator = torch.Generator().manual_seed(seed)
    representation = _representation(model)
    x0 = representation.encode(ids)
    t = UniformTimeSampler().sample(B, device=ids.device, generator=generator)
    state = model.process.corrupt(x0, t, attention_mask=mask, generator=generator).state
    rows = torch.rand(B, generator=generator) < probability
    condition = torch.zeros_like(state.x)
    with torch.set_grad_enabled(not detach):
        first = model.predict(state).log_probs
        assert first is not None
        table = representation.encode(torch.arange(VOCAB)[None])[0]
        estimate = expected_embedding(first.double().exp(), table.double())
    condition = condition.clone()
    condition[rows] = estimate[rows].to(condition.dtype)
    log_probs = model.predict(
        DiffusionState(
            x=state.x, t=state.t, attention_mask=mask, self_condition=condition
        )
    ).log_probs
    assert log_probs is not None
    token = log_probs.double().gather(-1, ids[..., None])[..., 0]
    return -(token[mask]).sum() / mask.sum(), rows


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_the_loss_is_the_cross_entropy_of_the_clean_tokens(probability: float) -> None:
    objective = GaussianCrossEntropyObjective(self_condition_probability=probability)
    model = _model(objective)
    expected, rows = _by_hand(model, probability)
    if probability == 0.5:
        # Both kinds of row in the batch.
        assert 0 < int(rows.sum()) < B
    loss = _loss(model)
    torch.testing.assert_close(loss.double(), expected, rtol=RTOL, atol=0.0)


def test_the_metrics() -> None:
    model = _model(GaussianCrossEntropyObjective(self_condition_probability=0.5))
    ids, mask = _batch()
    out = _objective(model)(
        model, ids, mask, generator=torch.Generator().manual_seed(2)
    )
    _, rows = _by_hand(model, 0.5)
    assert torch.equal(out.metrics["cross_entropy"], out.loss.detach())
    assert float(out.metrics["self_conditioned_rows"]) == float(rows.double().mean())
    assert not out.metrics["cross_entropy"].requires_grad


def test_without_self_conditioning_the_network_gets_no_input() -> None:
    model = _model(GaussianCrossEntropyObjective(self_condition_probability=0.0))
    received: list[object] = []

    def record(module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        received.append(kwargs.get("self_condition"))

    model.network.register_forward_pre_hook(record, with_kwargs=True)
    _loss(model)
    assert received == [None]


def test_a_batch_with_no_row_chosen_equals_the_call_without_the_input() -> None:
    # With p > 0 every row that is not chosen carries zeros, which the
    # network reads as a missing input (its projection reads zeros for one).
    # The row draw comes after the times and the noise; repeat them to read
    # it, and take a positive probability below every row's draw.
    model = _model(GaussianCrossEntropyObjective(self_condition_probability=0.0))
    ids, mask = _batch()
    generator = torch.Generator().manual_seed(2)
    representation = _representation(model)
    t = UniformTimeSampler().sample(B, device=ids.device, generator=generator)
    model.process.corrupt(
        representation.encode(ids), t, attention_mask=mask, generator=generator
    )
    draws = torch.rand(B, generator=generator)
    probability = float(draws.min()) / 2
    assert probability > 0, f"a row drew 0, so no positive p leaves it out: {draws}"
    model.swap(
        objective=GaussianCrossEntropyObjective(self_condition_probability=probability)
    )
    received: list[Tensor | None] = []

    def record(module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        received.append(kwargs.get("self_condition"))

    handle = model.network.register_forward_pre_hook(record, with_kwargs=True)
    with_zeros = _loss(model)
    handle.remove()
    assert len(received) == 1
    condition = received[0]
    assert condition is not None and not condition.any()
    model.swap(objective=GaussianCrossEntropyObjective(self_condition_probability=0.0))
    assert torch.equal(_loss(model), with_zeros)


def test_the_estimate_is_detached_and_is_the_expected_embedding() -> None:
    model = _model(GaussianCrossEntropyObjective(self_condition_probability=1.0))
    received: list[Tensor | None] = []

    def record(module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        received.append(kwargs.get("self_condition"))

    model.network.register_forward_pre_hook(record, with_kwargs=True)
    loss = _loss(model)
    # The first pass on the chosen rows (all of them), then the training pass.
    assert len(received) == 2 and received[0] is None
    condition = received[1]
    assert condition is not None and not condition.requires_grad
    # The estimate is that of the first pass, through the embeddings in use.
    ids, mask = _batch()
    generator = torch.Generator().manual_seed(2)
    representation = _representation(model)
    t = UniformTimeSampler().sample(B, device=ids.device, generator=generator)
    state = model.process.corrupt(
        representation.encode(ids), t, attention_mask=mask, generator=generator
    ).state
    with torch.no_grad():
        first = model.predict(state).log_probs
        assert first is not None
        table = representation.encode(torch.arange(VOCAB)[None])[0]
    expected = expected_embedding(first.exp(), table.to(first.dtype))
    torch.testing.assert_close(
        condition, expected.to(condition.dtype), rtol=RTOL, atol=1e-7
    )
    loss.backward()


def test_the_gradient_reaches_the_table_through_the_noisy_state_only() -> None:
    # With every row self-conditioned, the gradient of the table equals that
    # of the loss in which the estimate is a constant: none flows through it.
    model = _model(GaussianCrossEntropyObjective(self_condition_probability=1.0))
    table = _table(model)
    loss = _loss(model)
    loss.backward()
    grad = table.grad
    assert grad is not None and grad.abs().max() > 0
    grad = grad.clone()
    # Float32 log-probabilities: allow their rounding, relative to the
    # gradient's scale.
    atol = RTOL * float(grad.abs().max())
    model.zero_grad()
    expected, _ = _by_hand(model, 1.0)
    expected.backward()
    assert table.grad is not None
    torch.testing.assert_close(grad, table.grad, rtol=RTOL, atol=atol)
    # Negative control: with the estimate carrying gradient, it differs.
    model.zero_grad()
    attached, _ = _by_hand(model, 1.0, detach=False)
    attached.backward()
    assert table.grad is not None
    assert float((table.grad - grad).abs().max()) > 100 * atol


def test_reproducible_with_a_generator() -> None:
    model = _model(GaussianCrossEntropyObjective())
    assert torch.equal(_loss(model, seed=4), _loss(model, seed=4))
    assert not torch.equal(_loss(model, seed=4), _loss(model, seed=5))


# --- Assembly ----------------------------------------------------------------


def test_self_conditioning_needs_a_network_that_reads_it() -> None:
    with pytest.raises(IncompatibleComponentsError, match="self_condition"):
        _model(GaussianCrossEntropyObjective(), self_condition=False)
    # Without self-conditioning, any network that returns logits will do.
    _model(GaussianCrossEntropyObjective(self_condition_probability=0.0), False)


def test_it_needs_a_gaussian_process() -> None:
    config = DiffusionLanguageModelConfig(
        network=DDiTConfig(
            vocab_size=VOCAB, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
        ),
        process=MaskedDiffusion(LogLinearInterpolatingSchedule(), VOCAB - 1),
        parameterization=SoftmaxParameterization(),
        objective=GaussianCrossEntropyObjective(self_condition_probability=0.0),
    )
    with pytest.raises(IncompatibleComponentsError):
        DiffusionLanguageModel(config)


def test_it_needs_log_probabilities() -> None:
    model = _model(GaussianCrossEntropyObjective(self_condition_probability=0.0))
    with pytest.raises(IncompatibleComponentsError, match="log_probs"):
        model.swap(parameterization=X0Parameterization())


def test_it_needs_a_representation() -> None:
    config = DiffusionLanguageModelConfig(
        network=_network(False),
        process=GaussianDiffusion(LinearGaussianSchedule()),
        parameterization=SoftmaxParameterization(),
        objective=GaussianCrossEntropyObjective(self_condition_probability=0.0),
    )
    with pytest.raises(IncompatibleComponentsError):
        DiffusionLanguageModel(config)


# --- Arguments ---------------------------------------------------------------


def test_the_defaults() -> None:
    objective = GaussianCrossEntropyObjective()
    assert objective.self_condition_probability == 0.5
    assert isinstance(objective.time_sampler, UniformTimeSampler)
    assert objective.requires_network == ("self_condition",)
    assert GaussianCrossEntropyObjective(0.0).requires_network == ()


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_the_probability_is_checked(value: float) -> None:
    with pytest.raises(ValueError, match="self_condition_probability"):
        GaussianCrossEntropyObjective(self_condition_probability=value)


def test_the_probability_must_be_a_real_number() -> None:
    with pytest.raises(TypeError, match="self_condition_probability"):
        GaussianCrossEntropyObjective(self_condition_probability=True)


def test_saved_and_read_back_through_the_registry() -> None:
    objective = GaussianCrossEntropyObjective(
        0.25, UniformTimeSampler(eps=0.01, low_discrepancy=False)
    )
    config = to_config(objective)
    assert config["type"] == "gaussian_cross_entropy"
    back = from_config(config)
    assert isinstance(back, GaussianCrossEntropyObjective)
    assert back.self_condition_probability == 0.25
    assert to_config(back) == config


def test_a_target_mask_is_refused() -> None:
    model = _model(GaussianCrossEntropyObjective())
    ids, mask = _batch()
    with pytest.raises(ValueError, match="target"):
        _objective(model)(model, ids, mask, target_mask=mask)


def test_a_batch_without_a_valid_token_is_refused() -> None:
    model = _model(GaussianCrossEntropyObjective())
    ids, _ = _batch()
    with pytest.raises(ValueError, match="no valid token"):
        _objective(model)(model, ids, torch.zeros(B, L, dtype=torch.bool))


# --- An independent check on literal numbers --------------------------------


TABLE = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]  # V = 3 rows of width 2
TO_LOGITS = [[2.0, 0.0], [0.0, 1.0], [-1.0, 1.0]]  # logits = TO_LOGITS x
FROM_CONDITION = [[1.0, 1.0], [0.0, -1.0], [0.5, 0.0]]  # + FROM_CONDITION c
IDS = [[0, 2], [1, 0]]
VALID = [[True, True], [True, False]]  # rows of different lengths
TIMES = [0.5, 0.25]
NOISE = [[[0.2, -0.4], [0.0, 0.6]], [[-0.2, 0.2], [0.4, 0.4]]]
SCHEDULES = {
    "linear": (lambda t: 1 - t, lambda t: t),
    "cosine": (
        lambda t: math.cos(math.pi * t / 2),
        lambda t: math.sin(math.pi * t / 2),
    ),
}


class _FixedTimes(TimeSampler):
    def sample(self, batch_size, *, device, generator=None):
        return torch.tensor(TIMES, dtype=torch.float64)


class _LiteralModel:
    """A stand-in with literal weights: the table, a linear map to logits and
    a fixed corruption ``alpha(t) x0 + sigma(t) noise``."""

    def __init__(self, schedule: str) -> None:
        alpha, sigma = SCHEDULES[schedule]
        table = torch.tensor(TABLE, dtype=torch.float64)
        noise = torch.tensor(NOISE, dtype=torch.float64)
        self.received: list[Tensor | None] = []

        class Representation:
            def encode(self, ids: Tensor) -> Tensor:
                return table[ids]

        class Process:
            def corrupt(self, x0, t, *, attention_mask=None, generator=None):
                a = torch.tensor([alpha(float(v)) for v in t], dtype=torch.float64)
                s = torch.tensor([sigma(float(v)) for v in t], dtype=torch.float64)
                x = a[:, None, None] * x0 + s[:, None, None] * noise
                return CorruptionOutput(
                    state=DiffusionState(x=x, t=t, attention_mask=attention_mask),
                    noise=noise,
                )

        self.representation = Representation()
        self.process = Process()

    def predict(self, state: DiffusionState) -> Prediction:
        self.received.append(state.self_condition)
        logits = state.x @ torch.tensor(TO_LOGITS, dtype=torch.float64).T
        if state.self_condition is not None:
            condition = torch.tensor(FROM_CONDITION, dtype=torch.float64)
            logits = logits + state.self_condition @ condition.T
        return Prediction(log_probs=torch.log_softmax(logits, dim=-1))


def _matvec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [sum(m * v for m, v in zip(row, vector, strict=True)) for row in matrix]


def _softmax(logits: list[float]) -> list[float]:
    top = max(logits)
    exps = [math.exp(v - top) for v in logits]
    return [e / sum(exps) for e in exps]


def _literal_loss(schedule: str, self_condition: bool) -> float:
    alpha, sigma = SCHEDULES[schedule]
    total, count = 0.0, 0
    for b in range(2):
        a, s = alpha(TIMES[b]), sigma(TIMES[b])
        for position in range(2):
            if not VALID[b][position]:
                continue
            x = [
                a * e + s * n
                for e, n in zip(
                    TABLE[IDS[b][position]], NOISE[b][position], strict=True
                )
            ]
            logits = _matvec(TO_LOGITS, x)
            if self_condition:
                probs = _softmax(logits)
                estimate = [
                    sum(p * row[d] for p, row in zip(probs, TABLE, strict=True))
                    for d in range(2)
                ]
                logits = [
                    v + c
                    for v, c in zip(
                        logits, _matvec(FROM_CONDITION, estimate), strict=True
                    )
                ]
            total -= math.log(_softmax(logits)[IDS[b][position]])
            count += 1
    return total / count


@pytest.mark.parametrize("schedule", list(SCHEDULES))
@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_the_loss_on_literal_numbers(schedule: str, probability: float) -> None:
    model = _LiteralModel(schedule)
    objective = GaussianCrossEntropyObjective(probability, _FixedTimes())
    out = objective(
        cast(DenoisingModel, model),
        torch.tensor(IDS),
        torch.tensor(VALID),
        generator=torch.Generator().manual_seed(0),
    )
    expected = _literal_loss(schedule, self_condition=probability > 0)
    assert abs(float(out.loss) - expected) <= 1e-12
    if probability > 0:
        # The first pass had no input; the second read the estimate.
        assert len(model.received) == 2 and model.received[0] is None
    else:
        assert model.received == [None]
