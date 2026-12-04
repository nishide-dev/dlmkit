"""Tests for the D3PM objective on both processes of the family.

The statistical test of the bound against enumeration is in
``test_d3pm_oracle.py``; these tests pin down the computation of one estimate,
the auxiliary term, the metrics, the checks and training.
"""

import math
from collections.abc import Callable

import pytest
import torch
from doubles import Backbone, Batch, ComposedModel, TokenDenoiser, create_mdlm
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import posterior_kl, prior_kl
from dlmkit.objectives.d3pm import D3PMObjective
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.parameterizations.softmax import SoftmaxParameterization
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.schedules.gaussian import CosineGaussianSchedule
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.schedules.time_samplers import DiscreteTimeSampler, UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction

VOCAB_SIZE = 8  # uniform diffusion's V; masked diffusion adds the mask
MASK_ID = VOCAB_SIZE
F64 = torch.float64


def _backbone() -> Backbone:
    torch.manual_seed(0)
    return Backbone(hidden_size=16, num_layers=1, num_heads=2)


def _masked(eps: float = 0.0, objective: D3PMObjective | None = None) -> ComposedModel:
    return ComposedModel(
        process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=eps), MASK_ID),
        denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE + 1),
        parameterization=SUBSParameterization(),
        objective=objective or D3PMObjective(num_steps=10),
    )


def _uniform(eps: float = 0.0, objective: D3PMObjective | None = None) -> ComposedModel:
    return ComposedModel(
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=eps), VOCAB_SIZE),
        denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
        parameterization=SoftmaxParameterization(),
        objective=objective or D3PMObjective(num_steps=10),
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


def _fix_steps(
    monkeypatch: pytest.MonkeyPatch, objective: D3PMObjective, steps: list[int]
) -> None:
    """Make the objective's sampler return ``t = steps[b] / T`` for sequence ``b``."""
    num_steps = objective.num_steps

    def sample(
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        i = torch.tensor(steps, device=device)
        return (i.double() / num_steps).float()

    monkeypatch.setattr(objective.time_sampler, "sample", sample)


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


# --- One estimate --------------------------------------------------------------------


def test_masked_estimate_is_t_times_the_step_kl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Under masked diffusion with SUBS, step i's KL at a masked position is
    # (alpha_s - alpha_t) / (1 - alpha_t) (-log p(x_0)) = (1 / i) (-log p(x_0))
    # on the grid of eps = 0, and the prior term is 0 (the note, 5.1).
    objective = D3PMObjective(num_steps=10, aux_weight=0.0)
    model = _masked(objective=objective)
    _randomize(model.denoiser)
    steps = [1, 4, 10]
    _fix_steps(monkeypatch, objective, steps)
    seen = _record(model)
    batch = Batch(input_ids=_tokens((3, 16)))

    out = model.compute_loss(batch)

    ((state, log_probs),) = seen
    nll = -log_probs.gather(-1, batch.input_ids[..., None])[..., 0]
    masked = state.x == MASK_ID
    per_sequence = torch.where(masked, nll, 0.0).sum(-1)
    expected = (10 * per_sequence / torch.tensor(steps)).sum() / batch.input_ids.numel()
    torch.testing.assert_close(out.loss, expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(state.t, torch.tensor([0.1, 0.4, 1.0]))


@pytest.mark.parametrize("eps", [0.0, 0.3])
def test_uniform_estimate_is_the_prior_plus_t_times_the_step_kl(
    monkeypatch: pytest.MonkeyPatch, eps: float
) -> None:
    objective = D3PMObjective(num_steps=10, aux_weight=0.0)
    model = _uniform(eps, objective=objective)
    _randomize(model.denoiser)
    steps = [1, 5, 10]
    _fix_steps(monkeypatch, objective, steps)
    seen = _record(model)
    attention_mask = torch.ones(3, 12, dtype=torch.bool)
    attention_mask[1, 8:] = False
    batch = Batch(input_ids=_tokens((3, 12)), attention_mask=attention_mask)

    out = model.compute_loss(batch)

    ((state, log_probs),) = seen
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    t = torch.tensor(steps, dtype=F64) / 10
    s = t - 0.1
    sched = (
        schedule.alpha(s),
        schedule.one_minus_alpha(s),
        schedule.alpha(t),
        schedule.one_minus_alpha(t),
        schedule.one_minus_alpha(t) - schedule.one_minus_alpha(s),
    )
    log_pi = torch.full((VOCAB_SIZE,), -math.log(VOCAB_SIZE))
    kl = posterior_kl(
        log_probs,
        batch.input_ids,
        state.x,
        *(v.float() for v in sched),
        log_pi,
        attention_mask,
    )
    one = torch.ones(3, dtype=F64)
    prior = prior_kl(
        batch.input_ids,
        schedule.alpha(one).float(),
        schedule.one_minus_alpha(one).float(),
        log_pi,
        attention_mask,
    )
    expected = (prior + 10 * kl).sum() / 32  # 32 valid tokens
    torch.testing.assert_close(out.metrics["nll_bound"], expected)
    if eps > 0:
        assert bool((prior > 0).all())
    else:
        assert bool((prior == 0).all())


@pytest.mark.parametrize("process", list(MODELS))
def test_aux_weight_adds_the_cross_entropy_and_nll_bound_excludes_it(
    monkeypatch: pytest.MonkeyPatch, process: str
) -> None:
    losses = {}
    for weight in [0.0, 0.5]:
        objective = D3PMObjective(num_steps=10, aux_weight=weight)
        model = MODELS[process](objective=objective)
        _randomize(model.denoiser)
        _fix_steps(monkeypatch, objective, [2, 7])
        seen = _record(model)
        batch = Batch(input_ids=_tokens((2, 16)))
        out = model.compute_loss(batch, generator=torch.Generator().manual_seed(0))
        losses[weight] = out

        ((state, log_probs),) = seen
        nll = -log_probs.gather(-1, batch.input_ids[..., None])[..., 0]
        # The positions that use the prediction: masked ones, or all.
        used = state.x == MASK_ID if process == "masked" else torch.ones_like(nll) > 0
        aux = torch.where(used, nll, 0.0).sum() / batch.input_ids.numel()
        torch.testing.assert_close(out.metrics["aux_ce"], aux)
        torch.testing.assert_close(
            out.loss, out.metrics["nll_bound"] + weight * out.metrics["aux_ce"]
        )

    # lambda = 0: the loss is the bound; the bound does not depend on lambda.
    assert torch.equal(losses[0.0].loss.detach(), losses[0.0].metrics["nll_bound"])
    assert torch.equal(
        losses[0.0].metrics["nll_bound"], losses[0.5].metrics["nll_bound"]
    )
    assert losses[0.5].loss > losses[0.0].loss


def _zero_on_the_clean_token(model: ComposedModel, x0: Tensor) -> None:
    """Make the prediction put exactly zero probability on ``x0[0, 0]``."""
    predict = model.predict

    def zeroed(state: DiffusionState) -> Prediction:
        log_probs = predict(state).log_probs
        assert log_probs is not None
        hit = torch.zeros_like(log_probs, dtype=torch.bool)
        hit[0, 0, x0[0, 0]] = True
        log_probs = log_probs.masked_fill(hit, -torch.inf)
        return Prediction(log_probs=log_probs - log_probs.logsumexp(-1, keepdim=True))

    model.predict = zeroed


def test_zero_aux_weight_leaves_an_infinite_cross_entropy_out_of_the_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Uniform diffusion at s > 0: every state keeps a positive probability
    # under the posterior mixture, so the bound is finite while -log p(x_0)
    # is +inf; 0 * inf must not turn the loss into NaN.
    objective = D3PMObjective(num_steps=10, aux_weight=0.0)
    model = _uniform(objective=objective)
    _randomize(model.denoiser)
    _fix_steps(monkeypatch, objective, [5, 5])
    batch = Batch(input_ids=_tokens((2, 8)))
    _zero_on_the_clean_token(model, batch.input_ids)

    out = model.compute_loss(batch)
    out.loss.backward()

    assert out.metrics["aux_ce"].item() == math.inf
    assert bool(torch.isfinite(out.metrics["nll_bound"]))
    assert torch.equal(out.loss.detach(), out.metrics["nll_bound"])
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(bool(torch.isfinite(g).all()) for g in grads)


def test_positive_aux_weight_makes_the_loss_infinite_not_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    objective = D3PMObjective(num_steps=10, aux_weight=0.5)
    model = _uniform(objective=objective)
    _randomize(model.denoiser)
    _fix_steps(monkeypatch, objective, [5, 5])
    batch = Batch(input_ids=_tokens((2, 8)))
    _zero_on_the_clean_token(model, batch.input_ids)

    out = model.compute_loss(batch)

    assert bool(torch.isfinite(out.metrics["nll_bound"]))
    assert out.loss.item() == math.inf


@pytest.mark.parametrize("process", list(MODELS))
def test_metrics_are_named_for_the_bound(process: str) -> None:
    model = MODELS[process]()
    batch = Batch(input_ids=_tokens((4, 8)))

    out = model.compute_loss(batch, generator=torch.Generator().manual_seed(0))

    assert set(out.metrics) == {"nll_bound", "bpc", "aux_ce"}
    mdlm = create_mdlm(
        backbone=_backbone(), vocab_size=VOCAB_SIZE + 1, mask_token_id=MASK_ID
    )
    # MDLM's metrics, which are not a bound, have other names.
    assert set(mdlm.compute_loss(batch).metrics) == {
        "diffusion_loss",
        "diffusion_loss_bits",
    }
    torch.testing.assert_close(
        out.metrics["bpc"], out.metrics["nll_bound"] / math.log(2)
    )
    assert not out.metrics["nll_bound"].requires_grad


def test_reproducible_with_generator() -> None:
    model = _uniform(0.1)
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
    model = _uniform(0.1)
    model.parameterization = _Float64Softmax()

    out = model.compute_loss(
        Batch(input_ids=_tokens((4, 8))), generator=torch.Generator().manual_seed(0)
    )

    assert out.loss.dtype == F64


# --- Gradients and training ----------------------------------------------------------


@pytest.mark.parametrize("process", list(MODELS))
@pytest.mark.parametrize(
    ("num_steps", "steps"),
    [(1, [1, 1]), (1000, [1, 1000]), (1000, [999, 2])],
    ids=["T=1", "ends", "inner"],
)
def test_backward_gives_finite_gradients_at_the_end_times(
    monkeypatch: pytest.MonkeyPatch,
    randomize_parameters: Callable[[nn.Module], nn.Module],
    process: str,
    num_steps: int,
    steps: list[int],
) -> None:
    # T = 1 is both ends at once: s = 0 (alpha_s = 1) and t = 1 (alpha_t = 0
    # with eps = 0, every position masked under masked diffusion).
    objective = D3PMObjective(num_steps=num_steps, aux_weight=0.01)
    model = MODELS[process](objective=objective)
    randomize_parameters(model.denoiser)
    _fix_steps(monkeypatch, objective, steps)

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
    # Sequences of a repeated pattern: a model that learns it lowers the bound.
    # The embedding and the output projection randomized, so that the starting
    # point does not depend on how a fresh TokenDenoiser initializes them.
    objective = D3PMObjective(num_steps=100, aux_weight=0.01)
    model = MODELS[process](objective=objective)
    denoiser = model.denoiser
    assert isinstance(denoiser, TokenDenoiser)
    randomize_parameters(denoiser.embedding)
    randomize_parameters(denoiser.head)
    pattern = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]).repeat(2)
    shifts = torch.randint(0, 8, (32,), generator=torch.Generator().manual_seed(1))
    batch = Batch(input_ids=torch.stack([pattern.roll(int(k)) for k in shifts]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(2)
    bounds = []
    for _ in range(100):
        optimizer.zero_grad()
        out = model.compute_loss(batch, generator=generator)
        out.loss.backward()
        optimizer.step()
        bounds.append(out.metrics["nll_bound"].item())

    first, last = sum(bounds[:10]) / 10, sum(bounds[-10:]) / 10
    # Measured: about 2.11 to 1.03 (masked) and 2.98 to 1.80 (uniform).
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


@pytest.mark.parametrize("t", [0.0, 0.55, 1.5, -0.1])
def test_rejects_times_off_the_grid(monkeypatch: pytest.MonkeyPatch, t: float) -> None:
    objective = D3PMObjective(num_steps=10)
    model = _uniform(objective=objective)

    def sample(
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return torch.full((batch_size,), t, device=device)

    monkeypatch.setattr(objective.time_sampler, "sample", sample)

    with pytest.raises(ValueError, match="needs times i / 10"):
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

    with pytest.raises(ValueError, match="D3PMObjective: _UniformWithPointMass"):
        model.compute_loss(Batch(input_ids=_tokens((2, 4))))


# --- Arguments ------------------------------------------------------------------------


def test_defaults() -> None:
    objective = D3PMObjective()

    assert objective.num_steps == 1000
    assert objective.aux_weight == 0.01
    assert isinstance(objective.time_sampler, DiscreteTimeSampler)
    assert objective.time_sampler.num_steps == 1000
    assert objective.time_sampler.low_discrepancy


@pytest.mark.parametrize("num_steps", [1.5, True, "10"])
def test_rejects_num_steps_that_are_not_integers(num_steps: object) -> None:
    with pytest.raises(TypeError, match="num_steps"):
        D3PMObjective(num_steps=num_steps)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("num_steps", [0, 2**23])
def test_rejects_num_steps_out_of_range(num_steps: int) -> None:
    with pytest.raises(ValueError, match="num_steps"):
        D3PMObjective(num_steps=num_steps)


@pytest.mark.parametrize("aux_weight", [-0.1, math.inf, math.nan])
def test_rejects_invalid_aux_weight(aux_weight: float) -> None:
    with pytest.raises(ValueError, match="aux_weight"):
        D3PMObjective(aux_weight=aux_weight)


class _EmptySubclass(DiscreteTimeSampler):
    """Changes nothing, and is still rejected."""


class _ShiftingSteps(DiscreteTimeSampler):
    """Reports 10 steps on the check and draws with 1: a property that
    changes between reads, which a check that reads it twice would miss."""

    reads = 0

    @property
    def num_steps(self) -> int:
        type(self).reads += 1
        return 10 if type(self).reads % 2 else 1

    @num_steps.setter
    def num_steps(self, value: int) -> None:
        pass


def test_time_sampler_must_be_exactly_a_discrete_time_sampler() -> None:
    with pytest.raises(TypeError, match="not a subclass or another sampler"):
        D3PMObjective(
            num_steps=10,
            time_sampler=UniformTimeSampler(),  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="exact uniform distribution over the steps"):
        D3PMObjective(num_steps=10, time_sampler=_EmptySubclass(10))
    with pytest.raises(TypeError, match="got _ShiftingSteps"):
        D3PMObjective(num_steps=10, time_sampler=_ShiftingSteps(10))
    with pytest.raises(ValueError, match="time_sampler has 5 steps"):
        D3PMObjective(num_steps=10, time_sampler=DiscreteTimeSampler(5))
    sampler = DiscreteTimeSampler(10, low_discrepancy=False)
    assert D3PMObjective(num_steps=10, time_sampler=sampler).time_sampler is sampler


# --- Checks of the components --------------------------------------------------------


def test_rejects_a_masked_process_with_positive_eps_at_construction() -> None:
    with pytest.raises(IncompatibleComponentsError) as info:
        _masked(eps=1e-3)

    message = str(info.value)
    assert message.startswith(
        "D3PMObjective with the absorbing process MaskedDiffusion"
    )
    assert "eps = 0.001" in message
    assert "LogLinearInterpolatingSchedule(eps=0)" in message


def test_rejects_a_masked_process_with_positive_eps_on_assignment() -> None:
    model = _masked(eps=0.0)
    process = model.process

    with pytest.raises(IncompatibleComponentsError, match=r"eps = 0\.5"):
        model.process = MaskedDiffusion(
            LogLinearInterpolatingSchedule(eps=0.5), MASK_ID
        )
    assert model.process is process

    # Assigning the objective to a model whose process has eps > 0.
    mdlm = create_mdlm(
        backbone=_backbone(), vocab_size=VOCAB_SIZE + 1, mask_token_id=MASK_ID
    )
    objective = mdlm.objective
    with pytest.raises(IncompatibleComponentsError, match=r"eps = 0\.001"):
        mdlm.objective = D3PMObjective()
    assert mdlm.objective is objective


def test_accepts_a_uniform_process_with_positive_eps() -> None:
    model = _uniform(eps=0.5)

    assert isinstance(model.objective, D3PMObjective)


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
                objective=D3PMObjective(),
            ),
            "requires a process satisfying HasInterpolatingMarginal, but "
            "GaussianDiffusion does not",
        ),
        (
            lambda: ComposedModel(
                process=UniformDiffusion(_OwnAlpha(eps=0.0), VOCAB_SIZE),
                denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
                parameterization=SoftmaxParameterization(),
                objective=D3PMObjective(),
            ),
            "handles the log-linear schedule LogLinearInterpolatingSchedule only",
        ),
        (
            lambda: ComposedModel(
                process=MaskedDiffusion(
                    LogLinearInterpolatingSchedule(eps=0.0), MASK_ID
                ),
                denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE + 1),
                parameterization=SoftmaxParameterization(),
                objective=D3PMObjective(),
            ),
            "requires a parameterization that guarantees zero_mask_probability",
        ),
        (
            # Both (a) and (b) are broken: (a) is reported first.
            lambda: ComposedModel(
                process=MaskedDiffusion(
                    LogLinearInterpolatingSchedule(eps=0.1), MASK_ID
                ),
                denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE + 1),
                parameterization=SoftmaxParameterization(),
                objective=D3PMObjective(),
            ),
            "requires a parameterization that guarantees zero_mask_probability",
        ),
    ],
    ids=["gaussian", "override", "no-guarantee", "guarantee-before-eps"],
)
def test_rejects_incompatible_components(
    build: Callable[[], ComposedModel], message: str
) -> None:
    with pytest.raises(IncompatibleComponentsError) as info:
        build()

    assert str(info.value).startswith("D3PMObjective")
    assert message in str(info.value)


def test_mdlm_objective_is_unchanged_next_to_it() -> None:
    # The D3PM objective is a separate class; MDLM's objective still rejects
    # a uniform process.
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        ComposedModel(
            process=UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB_SIZE),
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
            parameterization=SoftmaxParameterization(),
            objective=MDLMObjective(),
        )
