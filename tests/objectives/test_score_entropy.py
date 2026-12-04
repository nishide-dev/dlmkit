"""Tests for the score entropy objective on both processes of the family.

The math of one position is tested in
``tests/functional/test_interpolating_score.py``; these tests pin down the
estimate (one ``t`` per sequence, no weight, the batch sum over the valid
tokens), its identity with ``MDLMObjective`` under masked diffusion with the
same sampler and draws, the metrics, the checks and training.
"""

import math
from collections.abc import Callable
from typing import cast

import pytest
import torch
from doubles import Backbone, Batch, ComposedModel, TokenDenoiser, create_mdlm
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import score_entropy
from dlmkit.functional.masked import subs_log_probs
from dlmkit.objectives.base import Objective
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.objectives.score_entropy import ScoreEntropyObjective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.parameterizations.softmax import SoftmaxParameterization
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.schedules.gaussian import CosineGaussianSchedule
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.schedules.time_samplers import TimeSampler, UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction

VOCAB_SIZE = 8  # uniform diffusion's V; masked diffusion adds the mask
MASK_ID = VOCAB_SIZE
F64 = torch.float64
U32 = 2.0**-24


def _backbone() -> Backbone:
    torch.manual_seed(0)
    return Backbone(hidden_size=16, num_layers=1, num_heads=2)


def _masked(
    eps: float = 1e-3,
    objective: Objective | None = None,
    parameterization: Parameterization | None = None,
) -> ComposedModel:
    return ComposedModel(
        process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=eps), MASK_ID),
        denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE + 1),
        parameterization=parameterization or SUBSParameterization(),
        objective=objective or ScoreEntropyObjective(),
    )


def _uniform(eps: float = 1e-3, objective: Objective | None = None) -> ComposedModel:
    return ComposedModel(
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=eps), VOCAB_SIZE),
        denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
        parameterization=SoftmaxParameterization(),
        objective=objective or ScoreEntropyObjective(),
    )


MODELS = {"masked": _masked, "uniform": _uniform}


def _tokens(shape: tuple[int, int], seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB_SIZE, shape, generator=generator)


def _randomize(module: nn.Module) -> None:
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(0.2 * torch.randn(param.shape, generator=generator))


class _FixedTimes(TimeSampler):
    """Returns the given times, in the given dtype."""

    def __init__(self, t: list[float], dtype: torch.dtype = torch.float32) -> None:
        self.t = t
        self.dtype = dtype

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return torch.tensor(self.t, dtype=self.dtype, device=device)


class _Float64Uniform(TimeSampler):
    """``UniformTimeSampler`` drawn in float64, so that MDLM's weight is float64."""

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        u = torch.rand(batch_size, generator=generator, device=device, dtype=F64)
        return 1e-3 + (1 - 1e-3) * u


class _Float64SUBS(SUBSParameterization):
    """SUBS renormalized in float64, as the note's float64 test of 6.5 does."""

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        mask_token_id = cast(HasMaskingSchedule, process).mask_token_id
        log_probs = subs_log_probs(raw, state.x, mask_token_id).double()
        return Prediction(log_probs=log_probs - log_probs.logsumexp(-1, keepdim=True))


def _record(model: ComposedModel) -> list[tuple[DiffusionState, Tensor]]:
    """Record each state the objective predicts at and the prediction."""
    seen: list[tuple[DiffusionState, Tensor]] = []
    predict = model.predict

    def recording(state: DiffusionState) -> Prediction:
        prediction = predict(state)
        assert prediction.log_probs is not None
        seen.append((state, prediction.log_probs))
        return prediction

    model.predict = recording
    return seen


def _twins(
    time_sampler: Callable[[], TimeSampler], eps: float
) -> tuple[ComposedModel, ComposedModel]:
    """The same masked model with MDLMObjective and with ScoreEntropyObjective."""
    models = []
    for objective in (MDLMObjective, ScoreEntropyObjective):
        model = _masked(
            eps,
            objective=objective(time_sampler()),
            parameterization=_Float64SUBS(),
        )
        _randomize(model.denoiser)
        models.append(model)
    return models[0], models[1]


# --- Masked diffusion: the same loss as MDLMObjective --------------------------------


def _batch() -> Batch:
    attention_mask = torch.ones(8, 12, dtype=torch.bool)
    attention_mask[2, 7:] = False
    return Batch(input_ids=_tokens((8, 12), seed=3), attention_mask=attention_mask)


@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_masked_loss_equals_mdlm_with_float64_times(eps: float) -> None:
    # Same sampler, same draws: the same t and CorruptionOutput, the same
    # prediction; the loss and metrics agree within the note's float64
    # tolerance atol = rtol = 1e-12 (the note, 8).
    mdlm, score = _twins(_Float64Uniform, eps)
    batch = _batch()

    expected = mdlm.compute_loss(batch, generator=torch.Generator().manual_seed(4))
    out = score.compute_loss(batch, generator=torch.Generator().manual_seed(4))

    for name in ("loss", "diffusion_loss", "diffusion_loss_bits"):
        a = out.loss if name == "loss" else out.metrics[name]
        b = expected.loss if name == "loss" else expected.metrics[name]
        assert a.dtype == F64
        assert abs(a.item() - b.item()) <= 1e-12 + 1e-12 * abs(b.item()), name


@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_masked_loss_equals_mdlm_with_the_default_sampler(eps: float) -> None:
    # The default UniformTimeSampler() draws float32 times. MDLMObjective
    # evaluates its weight from them in float32, alpha = 1 - (1 - eps) t with
    # an absolute error of at most 3 u32 (u32 = 2^-24), so its weight has a
    # relative error of at most 3 u32 / ((1 - eps) t) + 3 u32 (to first
    # order); this objective takes 1 - alpha = (1 - eps) t from the float64
    # time. The tolerance is that bound per sequence, plus the float64 one.
    mdlm, score = _twins(UniformTimeSampler, eps)
    batch = _batch()
    seen = _record(mdlm)

    expected = mdlm.compute_loss(batch, generator=torch.Generator().manual_seed(5))
    out = score.compute_loss(batch, generator=torch.Generator().manual_seed(5))

    ((state, log_probs),) = seen
    assert batch.attention_mask is not None
    t = state.t.double()
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    weight = -schedule.alpha_prime(t) / schedule.one_minus_alpha(t)
    nll = -log_probs.gather(-1, batch.input_ids[..., None])[..., 0]
    counted = (state.x == MASK_ID) & batch.attention_mask
    per_sequence = weight * torch.where(counted, nll, 0.0).sum(-1)
    relative = 4 * U32 / ((1 - eps) * t) + 4 * U32
    num_tokens = int(batch.attention_mask.sum())
    tolerance = (relative * per_sequence).sum().item() / num_tokens
    tolerance += 1e-12 * (1 + expected.loss.abs().item())
    assert abs(out.loss.item() - expected.loss.item()) <= tolerance
    assert abs(out.loss.item() - per_sequence.sum().item() / num_tokens) <= 1e-12
    for name in ("diffusion_loss", "diffusion_loss_bits"):
        assert abs(out.metrics[name].item() - expected.metrics[name].item()) <= (
            tolerance / (math.log(2) if name == "diffusion_loss_bits" else 1)
        )


def test_masked_end_times_equal_mdlm() -> None:
    # t at both ends of [1e-3, 1]; with eps = 0, t = 1 masks every position.
    t = [1e-3, 1.0, 1.0, 0.5]
    mdlm, score = _twins(lambda: _FixedTimes(t, F64), 0.0)
    batch = Batch(input_ids=_tokens((4, 12), seed=6))
    seen = _record(score)

    expected = mdlm.compute_loss(batch, generator=torch.Generator().manual_seed(7))
    out = score.compute_loss(batch, generator=torch.Generator().manual_seed(7))

    ((state, _),) = seen
    assert bool((state.x[1:3] == MASK_ID).all())
    assert abs(out.loss.item() - expected.loss.item()) <= 1e-12 * (
        1 + abs(expected.loss.item())
    )


# --- One estimate --------------------------------------------------------------------


@pytest.mark.parametrize("process", list(MODELS))
def test_loss_is_the_batch_sum_over_the_valid_tokens(process: str) -> None:
    # One t per sequence, no weight: sum_b score_entropy_b / N, with the
    # schedule's values from the float64 time.
    t = [1e-3, 0.3, 1.0]
    objective = ScoreEntropyObjective(_FixedTimes(t))
    model = MODELS[process](objective=objective)
    _randomize(model.denoiser)
    seen = _record(model)
    attention_mask = torch.ones(3, 10, dtype=torch.bool)
    attention_mask[1, 6:] = False
    batch = Batch(input_ids=_tokens((3, 10), seed=8), attention_mask=attention_mask)

    out = model.compute_loss(batch, generator=torch.Generator().manual_seed(9))

    ((state, log_probs),) = seen
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t64 = torch.tensor(t, dtype=torch.float32).double()
    size = log_probs.shape[-1]
    if process == "masked":
        log_pi = torch.full((size,), -torch.inf)
        log_pi[MASK_ID] = 0.0
    else:
        log_pi = torch.full((size,), -math.log(size))
    values = score_entropy(
        log_probs,
        batch.input_ids,
        state.x,
        schedule.alpha(t64).float(),
        schedule.one_minus_alpha(t64).float(),
        schedule.alpha_prime(t64).float(),
        log_pi,
        attention_mask,
    )
    assert torch.equal(out.loss, values.sum() / 26)  # 26 valid tokens
    assert torch.equal(out.metrics["diffusion_loss"], out.loss.detach())


@pytest.mark.parametrize("process", list(MODELS))
def test_metrics_have_the_names_and_meaning_of_mdlm(process: str) -> None:
    model = MODELS[process]()
    batch = Batch(input_ids=_tokens((4, 8)))

    out = model.compute_loss(batch, generator=torch.Generator().manual_seed(0))

    assert set(out.metrics) == {"diffusion_loss", "diffusion_loss_bits"}
    mdlm = create_mdlm(
        backbone=_backbone(), vocab_size=VOCAB_SIZE + 1, mask_token_id=MASK_ID
    )
    assert set(mdlm.compute_loss(batch).metrics) == {
        "diffusion_loss",
        "diffusion_loss_bits",
    }
    torch.testing.assert_close(
        out.metrics["diffusion_loss_bits"], out.metrics["diffusion_loss"] / math.log(2)
    )
    assert not out.metrics["diffusion_loss"].requires_grad


def test_reproducible_with_generator() -> None:
    model = _uniform()
    batch = Batch(input_ids=_tokens((4, 8)))

    first = model.compute_loss(batch, generator=torch.Generator().manual_seed(5))
    second = model.compute_loss(batch, generator=torch.Generator().manual_seed(5))

    assert torch.equal(first.loss, second.loss)


class _Float64Softmax(Parameterization):
    provides = ("log_probs",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return Prediction(log_probs=raw.double().log_softmax(-1))


def test_float64_predictions_give_a_float64_loss() -> None:
    model = _uniform()
    model.parameterization = _Float64Softmax()

    out = model.compute_loss(
        Batch(input_ids=_tokens((4, 8))), generator=torch.Generator().manual_seed(0)
    )

    assert out.loss.dtype == F64


# --- Gradients and training ----------------------------------------------------------


@pytest.mark.parametrize("process", list(MODELS))
@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_backward_gives_finite_gradients_at_the_end_times(
    randomize_parameters: Callable[[nn.Module], nn.Module], process: str, eps: float
) -> None:
    # Both ends of UniformTimeSampler's support; with eps = 0, t = 1 is
    # alpha_t = 0 (every position masked under masked diffusion).
    model = MODELS[process](
        eps, objective=ScoreEntropyObjective(_FixedTimes([1e-3, 1]))
    )
    randomize_parameters(model.denoiser)

    out = model.compute_loss(Batch(input_ids=_tokens((2, 24))))
    out.loss.backward()

    assert torch.isfinite(out.loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(bool(torch.isfinite(g).all()) for g in grads)


@pytest.mark.parametrize("process", list(MODELS))
def test_both_processes_train(
    randomize_parameters: Callable[[nn.Module], nn.Module], process: str
) -> None:
    # Sequences of a repeated pattern: a model that learns it lowers the loss.
    model = MODELS[process]()
    # The embedding and the output projection randomized, so that the starting
    # point does not depend on how a fresh TokenDenoiser initializes them.
    denoiser = model.denoiser
    assert isinstance(denoiser, TokenDenoiser)
    randomize_parameters(denoiser.embedding)
    randomize_parameters(denoiser.head)
    pattern = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]).repeat(2)
    shifts = torch.randint(0, 8, (32,), generator=torch.Generator().manual_seed(1))
    batch = Batch(input_ids=torch.stack([pattern.roll(int(k)) for k in shifts]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(2)
    losses = []
    for _ in range(100):
        optimizer.zero_grad()
        out = model.compute_loss(batch, generator=generator)
        out.loss.backward()
        optimizer.step()
        losses.append(out.metrics["diffusion_loss"].item())

    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    assert last < 0.8 * first


# --- Checks of the batch and the time ------------------------------------------------


def test_rejects_a_batch_without_valid_tokens() -> None:
    model = _uniform()
    batch = Batch(
        input_ids=_tokens((2, 4)), attention_mask=torch.zeros(2, 4, dtype=torch.bool)
    )

    with pytest.raises(ValueError, match="no valid token"):
        model.compute_loss(batch)


def test_rejects_the_mask_token_in_the_data() -> None:
    model = _masked()
    x0 = _tokens((2, 4))
    x0[1, 2] = MASK_ID

    with pytest.raises(ValueError, match="mask token at a valid position"):
        model.compute_loss(Batch(input_ids=x0))
    # At an ignored position it is allowed.
    attention_mask = torch.ones_like(x0, dtype=torch.bool)
    attention_mask[1, 2] = False
    model.compute_loss(Batch(input_ids=x0, attention_mask=attention_mask))


@pytest.mark.parametrize("t", [0.0, -0.5])
def test_rejects_times_that_are_not_positive(t: float) -> None:
    model = _uniform(objective=ScoreEntropyObjective(_FixedTimes([t, 0.5])))

    with pytest.raises(ValueError, match="needs t > 0"):
        model.compute_loss(Batch(input_ids=_tokens((2, 4))))


class _UniformWithPointMass(UniformDiffusion):
    def prior_log_probs(
        self, vocab_size: int, *, dtype: torch.dtype, device: torch.device
    ) -> Tensor:
        log_pi = torch.full((vocab_size,), -torch.inf, dtype=dtype, device=device)
        log_pi[0] = 0
        return log_pi


def test_rejects_a_prior_that_breaks_the_protocol() -> None:
    model = _uniform()
    model.process = _UniformWithPointMass(LogLinearInterpolatingSchedule(), VOCAB_SIZE)

    with pytest.raises(
        ValueError, match="ScoreEntropyObjective: _UniformWithPointMass"
    ):
        model.compute_loss(Batch(input_ids=_tokens((2, 4))))


# --- Arguments and checks of the components ------------------------------------------


def test_defaults() -> None:
    objective = ScoreEntropyObjective()

    assert type(objective.time_sampler) is UniformTimeSampler
    assert objective.time_sampler.eps == 1e-3
    assert objective.time_sampler.low_discrepancy
    sampler = UniformTimeSampler(low_discrepancy=False)
    assert ScoreEntropyObjective(sampler).time_sampler is sampler


@pytest.mark.parametrize("eps", [0.0, 1e-3, 0.5])
def test_accepts_masked_and_uniform_processes_with_any_eps(eps: float) -> None:
    # No prior term, so a masked process with eps > 0 is accepted (unlike
    # D3PMObjective).
    for build in MODELS.values():
        assert isinstance(build(eps).objective, ScoreEntropyObjective)


class _OwnAlpha(LogLinearInterpolatingSchedule):
    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda: ComposedModel(
                process=GaussianDiffusion(CosineGaussianSchedule()),
                denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
                parameterization=SoftmaxParameterization(),
                objective=ScoreEntropyObjective(),
            ),
            "requires a process satisfying HasInterpolatingMarginal, but "
            "GaussianDiffusion does not",
        ),
        (
            lambda: ComposedModel(
                process=UniformDiffusion(_OwnAlpha(eps=0.0), VOCAB_SIZE),
                denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
                parameterization=SoftmaxParameterization(),
                objective=ScoreEntropyObjective(),
            ),
            "handles the log-linear schedule LogLinearInterpolatingSchedule only",
        ),
        (
            lambda: ComposedModel(
                process=MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID),
                denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE + 1),
                parameterization=SoftmaxParameterization(),
                objective=ScoreEntropyObjective(),
            ),
            "requires a parameterization that guarantees zero_mask_probability",
        ),
    ],
    ids=["gaussian", "override", "no-guarantee"],
)
def test_rejects_incompatible_components(
    build: Callable[[], ComposedModel], message: str
) -> None:
    with pytest.raises(IncompatibleComponentsError) as info:
        build()

    assert str(info.value).startswith("ScoreEntropyObjective")
    assert message in str(info.value)


def test_a_rejected_assignment_leaves_the_model_unchanged() -> None:
    model = _masked()
    parameterization = model.parameterization

    with pytest.raises(IncompatibleComponentsError, match="zero_mask_probability"):
        model.parameterization = SoftmaxParameterization()
    assert model.parameterization is parameterization

    # Assigning the objective to an MDLM model checks it too, and passes.
    mdlm = create_mdlm(
        backbone=_backbone(), vocab_size=VOCAB_SIZE + 1, mask_token_id=MASK_ID
    )
    mdlm.objective = ScoreEntropyObjective()
    assert isinstance(mdlm.objective, ScoreEntropyObjective)


def test_mdlm_objective_is_unchanged_next_to_it() -> None:
    # MDLM's objective still rejects a uniform process, and still requires
    # HasMaskingSchedule only.
    assert MDLMObjective.requires == (HasMaskingSchedule,)
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        ComposedModel(
            process=UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB_SIZE),
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
            parameterization=SoftmaxParameterization(),
            objective=MDLMObjective(),
        )
