"""``ScoreEntropyObjective(score_from=...)``: the score read from the prediction.

``score_from="log_probs"`` (the default) derives the score from the
prediction of ``x_0``, as before; its loss, metrics and gradients are pinned
below to the values of the code before the keyword existed. ``"log_score"``
reads ``Prediction.log_score`` and computes the score entropy literally with
``score_entropy_from_log_score``; it checks the family's schedule (a class
that overrides the log-linear methods) but not the zero mask probability, and
rejects schedules whose computed ``alpha_1`` is 0.
"""

import math
from collections.abc import Callable

import pytest
import torch
from doubles import Backbone, Batch, ComposedModel, TokenDenoiser
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import (
    score_entropy,
    score_entropy_from_log_score,
)
from dlmkit.objectives.base import Objective
from dlmkit.objectives.score_entropy import ScoreEntropyObjective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.parameterizations.score import LogScoreParameterization
from dlmkit.parameterizations.softmax import SoftmaxParameterization
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

VOCAB_SIZE = 8
MASK_ID = VOCAB_SIZE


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


def _uniform(
    eps: float = 1e-3,
    objective: Objective | None = None,
    parameterization: Parameterization | None = None,
) -> ComposedModel:
    return ComposedModel(
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=eps), VOCAB_SIZE),
        denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
        parameterization=parameterization or SoftmaxParameterization(),
        objective=objective or ScoreEntropyObjective(),
    )


MODELS = {"masked": _masked, "uniform": _uniform}


def _randomize(module: nn.Module) -> None:
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(0.2 * torch.randn(param.shape, generator=generator))


def _batch() -> Batch:
    generator = torch.Generator().manual_seed(3)
    attention_mask = torch.ones(8, 12, dtype=torch.bool)
    attention_mask[2, 7:] = False
    return Batch(
        input_ids=torch.randint(0, VOCAB_SIZE, (8, 12), generator=generator),
        attention_mask=attention_mask,
    )


# --- The default is unchanged --------------------------------------------------------

# Loss, diffusion_loss_bits and the next uniform draw of the generator, with
# the stand-in network of these tests, the batch and the generator below, on
# the CPU (torch 2.15). They were produced by the earlier implementation of
# the objective (before score_from existed, and again by the version this
# package was moved from) around the same stand-in network, and this code
# gives them bit for bit. The gradients may differ between torch versions in
# the last bits, so they are not pinned. This test compares them, bit for
# bit, with the gradient of score_entropy applied to the recorded prediction
# in the same run: that shows the default path calls that function. The
# baseline independent of the library is
# test_the_default_gradients_match_an_independent_reference.
PINNED = {
    "masked": (
        "0x1.230cdc0000000p+1",
        "0x1.a3e5900000000p+1",
        "0x1.3594c60000000p-1",
    ),
    "uniform": (
        "0x1.7ec03c0000000p+1",
        "0x1.1418b00000000p+2",
        "0x1.0b6ae60000000p-1",
    ),
}


def _gradients(model: ComposedModel) -> list[Tensor]:
    return [
        torch.zeros_like(p) if p.grad is None else p.grad.clone()
        for p in model.parameters()
    ]


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    "process",
    ["masked", pytest.param("uniform", marks=pytest.mark.recorded_cpu)],
)
def test_the_default_path_is_unchanged(process: str, explicit: bool) -> None:
    objective = (
        ScoreEntropyObjective(score_from="log_probs")
        if explicit
        else ScoreEntropyObjective()
    )
    model = MODELS[process](objective=objective)
    _randomize(model.denoiser)
    seen: list[tuple[DiffusionState, Tensor]] = []
    predict = model.predict

    def recording(state: DiffusionState) -> Prediction:
        prediction = predict(state)
        assert prediction.log_probs is not None
        seen.append((state, prediction.log_probs))
        return prediction

    model.predict = recording
    generator = torch.Generator().manual_seed(0)
    batch = _batch()
    out = model.compute_loss(batch, generator=generator)
    got = (
        float(out.loss.detach()).hex(),
        float(out.metrics["diffusion_loss_bits"]).hex(),
        float(torch.rand(1, generator=generator)).hex(),
    )
    assert got == PINNED[process]
    assert sorted(out.metrics) == ["diffusion_loss", "diffusion_loss_bits"]

    out.loss.backward(retain_graph=True)
    gradients = _gradients(model)
    model.zero_grad()
    ((state, log_probs),) = seen
    component = model.process
    assert isinstance(component, MaskedDiffusion | UniformDiffusion)
    t64 = state.t.double()
    schedule = component.schedule
    log_pi = component.prior_log_probs(
        log_probs.shape[-1], dtype=torch.float32, device=log_probs.device
    )
    assert batch.attention_mask is not None
    reference = score_entropy(
        log_probs,
        batch.input_ids,
        state.x,
        schedule.alpha(t64).float(),
        schedule.one_minus_alpha(t64).float(),
        schedule.alpha_prime(t64).float(),
        log_pi,
        batch.attention_mask,
    )
    (reference.sum() / int(batch.attention_mask.sum())).backward()
    for got_gradient, expected in zip(gradients, _gradients(model), strict=True):
        assert torch.equal(got_gradient, expected)


def test_score_from_declarations() -> None:
    default = ScoreEntropyObjective()
    assert default.score_from == "log_probs"
    assert default.requires_prediction == ("log_probs",)
    direct = ScoreEntropyObjective(score_from="log_score")
    assert direct.requires_prediction == ("log_score",)
    assert ScoreEntropyObjective.requires_prediction == ("log_probs",)


def test_score_from_is_checked() -> None:
    with pytest.raises(ValueError, match="score_from must be 'log_probs' or"):
        ScoreEntropyObjective(score_from="score")  # ty: ignore[invalid-argument-type]  # a wrong value on purpose
    with pytest.raises(TypeError, match="score_from must be a str"):
        ScoreEntropyObjective(score_from=None)  # ty: ignore[invalid-argument-type]  # a wrong type on purpose
    with pytest.raises(TypeError):
        ScoreEntropyObjective(None, "log_score")  # ty: ignore[too-many-positional-arguments]  # keyword only


# --- The direct score ----------------------------------------------------------------


def _direct(process: str, eps: float = 1e-3, scale: bool = False) -> ComposedModel:
    return MODELS[process](
        eps,
        objective=ScoreEntropyObjective(score_from="log_score"),
        parameterization=LogScoreParameterization(scale_by_noise=scale),
    )


def _record(model: ComposedModel) -> list[tuple[DiffusionState, Tensor]]:
    seen: list[tuple[DiffusionState, Tensor]] = []
    predict = model.predict

    def recording(state: DiffusionState) -> Prediction:
        prediction = predict(state)
        assert prediction.log_score is not None
        seen.append((state, prediction.log_score))
        return prediction

    model.predict = recording
    return seen


@pytest.mark.parametrize(
    ("process", "scale"), [("masked", False), ("masked", True), ("uniform", False)]
)
def test_the_loss_is_the_score_entropy_of_the_predicted_log_score(
    process: str, scale: bool
) -> None:
    model = _direct(process, scale=scale)
    _randomize(model.denoiser)
    seen = _record(model)
    batch = _batch()
    out = model.compute_loss(batch, generator=torch.Generator().manual_seed(0))
    ((state, log_score),) = seen
    component = model.process
    assert isinstance(component, MaskedDiffusion | UniformDiffusion)
    schedule = component.schedule
    t64 = state.t.double()
    log_pi = component.prior_log_probs(
        log_score.shape[-1], dtype=torch.float32, device=log_score.device
    )
    values = score_entropy_from_log_score(
        log_score,
        batch.input_ids,
        state.x,
        schedule.alpha(t64).float(),
        schedule.one_minus_alpha(t64).float(),
        schedule.alpha_prime(t64).float(),
        log_pi,
        batch.attention_mask,
    )
    assert batch.attention_mask is not None
    tokens = int(batch.attention_mask.sum())
    assert torch.equal(out.loss, values.sum() / tokens)
    assert sorted(out.metrics) == ["diffusion_loss", "diffusion_loss_bits"]
    assert float(out.metrics["diffusion_loss_bits"]) == pytest.approx(
        out.loss.item() / math.log(2), rel=1e-6
    )
    out.loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is None or bool(torch.isfinite(parameter.grad).all())


def test_the_direct_score_trains(
    randomize_parameters: Callable[[nn.Module], nn.Module],
) -> None:
    model = _direct("masked", scale=True)
    # The embedding and the output projection randomized, so that the starting
    # point does not depend on how a fresh TokenDenoiser initializes them.
    denoiser = model.denoiser
    assert isinstance(denoiser, TokenDenoiser)
    randomize_parameters(denoiser.embedding)
    randomize_parameters(denoiser.head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    batch = _batch()
    losses = []
    for step in range(30):
        generator = torch.Generator().manual_seed(step)
        loss = model.compute_loss(batch, generator=generator).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert all(math.isfinite(value) for value in losses)
    assert sum(losses[-5:]) < sum(losses[:5])


def test_the_zero_mask_probability_is_not_required() -> None:
    # An absorbing process with a parameterization without guarantees: the
    # log-score's mask column is the diagonal at a masked position.
    model = _direct("masked")
    assert isinstance(model.parameterization, LogScoreParameterization)


@pytest.mark.parametrize("eps", [0.0, 1e-20])
@pytest.mark.parametrize("process", list(MODELS))
def test_a_schedule_whose_alpha_1_is_zero_is_rejected(process: str, eps: float) -> None:
    # alpha(1) computed in float64 is 0 for eps = 0, and also for eps = 1e-20,
    # which rounds 1 - eps to 1.
    with pytest.raises(IncompatibleComponentsError, match="alpha"):
        _direct(process, eps=eps)


def test_an_alpha_of_zero_at_t_1_alone_is_rejected() -> None:
    # Only alpha(1) is 0 (an override on the instance); one_minus_alpha(1) is
    # 0.5, so only the check of alpha(1) can reject this schedule.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.5), MASK_ID)
    process.schedule.alpha = torch.zeros_like  # ty: ignore[invalid-assignment]  # an override on the instance, on purpose
    with pytest.raises(IncompatibleComponentsError, match=r"alpha\(1\) > 0"):
        ComposedModel(
            process=process,
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE + 1),
            parameterization=LogScoreParameterization(),
            objective=ScoreEntropyObjective(score_from="log_score"),
        )


def test_a_one_minus_alpha_of_one_at_t_1_is_rejected() -> None:
    # alpha(1) is positive but one_minus_alpha(1) is 1: possible only with an
    # override on the instance, which the check of the class does not see.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.5), MASK_ID)
    process.schedule.one_minus_alpha = torch.ones_like  # ty: ignore[invalid-assignment]  # an override on the instance, on purpose
    with pytest.raises(IncompatibleComponentsError, match="one_minus_alpha"):
        ComposedModel(
            process=process,
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE + 1),
            parameterization=LogScoreParameterization(),
            objective=ScoreEntropyObjective(score_from="log_score"),
        )


def test_the_schedule_class_is_checked() -> None:
    class _Shifted(LogLinearInterpolatingSchedule):
        def alpha(self, t: Tensor) -> Tensor:
            return super().alpha(t) * 0.5

    with pytest.raises(IncompatibleComponentsError, match="overrides alpha"):
        ComposedModel(
            process=MaskedDiffusion(_Shifted(), MASK_ID),
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE + 1),
            parameterization=LogScoreParameterization(),
            objective=ScoreEntropyObjective(score_from="log_score"),
        )


def test_the_default_objective_accepts_any_eps() -> None:
    # The new schedule checks are for the direct score only.
    for eps in (0.0, 1e-20):
        _masked(eps)
        _uniform(eps)


def _independent_loss(
    raw: Tensor, x0: Tensor, xt: Tensor, t: Tensor, mask: Tensor, process: str
) -> Tensor:
    """The default objective's loss written here from the definition, float64.

    The prediction is the parameterization's distribution of x_0 computed
    from ``raw`` (SUBS: a softmax over the clean tokens; uniform: a softmax
    over all ``V``), the schedule ``alpha = 1 - (1 - eps) t`` with ``eps =
    1e-3``. Masked: ``w_t (-log p(x_0))``, ``w_t = 1 / t``, at the masked
    positions (the note, 6.5). Uniform: the literal integrand of 6.3 with the
    derived score ``s_y = sum_v p(v) q(y | v) / q(x_t | v)`` of 6.4.
    """
    eps = 1e-3
    rest = ((1 - eps) * t)[:, None, None]
    alpha = 1 - rest
    if process == "masked":
        log_p = raw[..., :MASK_ID].log_softmax(-1)
        nll = -log_p.gather(-1, torch.where(mask, x0, 0)[..., None])[..., 0]
        live = mask & (xt == MASK_ID)
        values = torch.where(live, nll / t[:, None], 0.0)
        return values.sum() / mask.sum()
    size = raw.shape[-1]
    p = raw.softmax(-1)  # [B, L, V]
    eye = torch.eye(size, dtype=raw.dtype)
    q = alpha[..., None] * eye + rest[..., None] / size  # [B, 1, v, y]
    # q(x_t | v), [B, L, v]
    q_xt = q.squeeze(1).gather(-1, xt[:, None, :].expand(-1, size, -1)).transpose(1, 2)
    s = torch.einsum("blv,bvy->bly", p / q_xt, q.squeeze(1))
    rows = q.squeeze(1).gather(
        1, torch.where(mask, x0, 0)[..., None].expand(-1, -1, size)
    )
    r = rows / rows.gather(-1, xt[..., None])
    terms = s - r * s.log() + r * r.log() - r
    off = xt[..., None] != torch.arange(size)
    sigma = (1 - eps) / alpha[:, 0, 0]
    per_position = sigma[:, None] / size * torch.where(off, terms, 0.0).sum(-1)
    return torch.where(mask, per_position, 0.0).sum() / mask.sum()


@pytest.mark.parametrize("process", list(MODELS))
def test_the_default_gradients_match_an_independent_reference(process: str) -> None:
    # A baseline for the gradients that does not use the library's score
    # entropy and does not depend on the torch version: the gradient of the
    # loss in the denoiser's raw output against the gradient of the loss
    # written above, in float64, from the same raw output and draws. The
    # tolerance, per entry, is 64 V u32 times the largest reference gradient
    # of its sequence: the library computes in float32 (V-term sums, a log-
    # softmax and the weight 1 / t), and the largest error observed here was
    # below V u32 of that scale on torch 2.15 (a choice with margin, not a
    # proven bound; observed: 0.24 masked, 0.85 uniform, in units of V u32).
    # The loss is compared first (within 1e-5): a wrong weight fails there.
    # The gradient comparison catches what leaves the loss's value and
    # changes its gradient, such as a term detached from the graph.
    model = MODELS[process]()
    _randomize(model.denoiser)
    outputs: list[Tensor] = []
    states: list[DiffusionState] = []

    def hook(module: nn.Module, inputs: tuple, output: Tensor) -> None:
        states.append(inputs[0])
        outputs.append(output)

    handle = model.denoiser.register_forward_hook(hook)
    batch = _batch()
    out = model.compute_loss(batch, generator=torch.Generator().manual_seed(0))
    handle.remove()
    (raw,) = outputs
    (gradient,) = torch.autograd.grad(out.loss, raw)
    state = states[0]
    assert batch.attention_mask is not None
    raw64 = raw.detach().double().requires_grad_(True)
    reference = _independent_loss(
        raw64,
        batch.input_ids,
        state.x,
        state.t.double(),
        batch.attention_mask,
        process,
    )
    (expected,) = torch.autograd.grad(reference, raw64)
    reference = reference.detach()
    assert abs(float(out.loss.detach()) - float(reference)) <= 1e-5 * float(reference)
    size = raw.shape[-1]
    scale = expected.abs().amax((-1, -2), keepdim=True)
    tolerance = 64 * size * 2.0**-24 * scale
    assert bool((scale > 0).all())
    assert bool(((gradient.double() - expected).abs() <= tolerance).all())
