"""The velocity-weighted Gaussian objective and conditional flow matching.

(i) compares two float64 reference formulas; (ii) and (iii) run the objective's
float32 path against computations written here with the same rounding points
(the schedule's weight in float64 rounded to float32, the squared error in
float32), on non-uniform times and unequal numbers of valid tokens, so that a
wrong sequence weighting or a weight on the rounding term shows.
"""

import math
from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F
from doubles import Batch, ComposedModel, Denoiser, EmbeddingRepresentation
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.objectives.gaussian import GaussianX0Objective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.parameterizations.velocity import VelocityParameterization
from dlmkit.parameterizations.x0 import X0Parameterization
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.schedules.gaussian import (
    CosineGaussianSchedule,
    DifferentiableGaussianSchedule,
    GaussianSchedule,
    LinearGaussianSchedule,
)
from dlmkit.schedules.time_samplers import TimeSampler
from dlmkit.types import DiffusionState

EPS64 = torch.finfo(torch.float64).eps
TIMES = [0.002, 0.03, 0.4, 0.9]
VALID = [16, 9, 3, 12]
VOCAB, LENGTH, DIM = 8, 16, 4
SCHEDULES = {"linear": LinearGaussianSchedule, "cosine": CosineGaussianSchedule}


def _ordered(x: Tensor) -> Tensor:
    bits = x.contiguous().view(torch.int32).to(torch.int64)
    return torch.where(bits < 0, -(bits & 0x7FFFFFFF), bits)


def _ulps(a: Tensor, b: Tensor) -> Tensor:
    return (_ordered(a) - _ordered(b)).abs()


def _schedule64(name: str, t: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    t = t.double()
    if name == "linear":
        return 1 - t, t.clone(), -torch.ones_like(t), torch.ones_like(t)
    angle = 0.5 * math.pi * t
    return (
        torch.cos(angle).clamp_min(0),
        torch.sin(angle),
        -0.5 * math.pi * torch.sin(angle),
        0.5 * math.pi * torch.cos(angle).clamp_min(0),
    )


# --- (i) the algebra in float64 -------------------------------------------------


@pytest.mark.parametrize("form", ["x0", "velocity"])
@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_velocity_loss_algebra(name: str, form: str) -> None:
    # The two residuals: the weighted x0 error -(D/sigma)(x0_hat - x0) and the
    # flow-matching error u_hat - (alpha' x0 + sigma' noise), in float64 from
    # either a prediction of x0 (the X0Parameterization form) or of the velocity
    # (the VelocityParameterization form). Bound: 16 eps64 times the sum of the
    # absolute values of the independently computed terms of both residuals.
    generator = torch.Generator().manual_seed(0)
    t = torch.tensor(TIMES, dtype=torch.float64)
    a, s, ap, sp = (v[:, None, None] for v in _schedule64(name, t))
    d = a * sp - ap * s
    x0 = torch.randn(4, LENGTH, DIM, generator=generator, dtype=torch.float64)
    noise = torch.randn(4, LENGTH, DIM, generator=generator, dtype=torch.float64)
    guess = torch.randn(4, LENGTH, DIM, generator=generator, dtype=torch.float64)
    xt = a * x0 + s * noise
    if form == "x0":
        x0_hat = guess
        u_hat = (sp * xt - d * x0_hat) / s
    else:
        u_hat = guess
        x0_hat = (sp * xt - s * u_hat) / d
    weighted = -(d / s) * x0_hat + (d / s) * x0
    flow = u_hat - ap * x0 - sp * noise
    terms = (
        ((d / s) * x0_hat).abs()
        + ((d / s) * x0).abs()
        + u_hat.abs()
        + (ap * x0).abs()
        + (sp * noise).abs()
        + (sp * xt / s).abs()
        + (d * x0_hat / s).abs()
        + (s * u_hat / d).abs() * (d / s)
    )
    assert bool(((weighted - flow).abs() <= 16 * EPS64 * terms + 1e-300).all())
    assert torch.allclose(weighted**2, flow**2, rtol=1e-9, atol=0)


# --- shared fixtures for (ii) and (iii) -----------------------------------------


class _FixedTimes(TimeSampler):
    def sample(
        self, batch_size: int, *, device: torch.device, generator=None
    ) -> Tensor:
        return torch.tensor(TIMES, dtype=torch.float32, device=device)


class _Raw(Denoiser):
    """No parameters: ``raw = slope * x_t + offset``; records ``x_t``."""

    embedding_dim = DIM

    def __init__(self, offset: Tensor, slope: float) -> None:
        super().__init__()
        self.offset = offset
        self.slope = slope
        self.seen: list[Tensor] = []

    def forward(self, state: DiffusionState) -> Tensor:
        self.seen.append(state.x)
        return self.slope * state.x + self.offset


def _representation() -> EmbeddingRepresentation:
    representation = EmbeddingRepresentation(VOCAB, DIM)
    values = torch.arange(VOCAB * DIM, dtype=torch.float32)
    table = ((values * 5) % 7 - 3).reshape(VOCAB, DIM) * 0.25 + 0.1
    representation.embedding.weight = nn.Parameter(table)
    return representation


def _batch() -> Batch:
    ids = torch.randint(
        0, VOCAB, (4, LENGTH), generator=torch.Generator().manual_seed(1)
    )
    mask = torch.arange(LENGTH)[None, :] < torch.tensor(VALID)[:, None]
    return Batch(input_ids=ids, attention_mask=mask)


def _noise() -> Tensor:
    # The objective's corruption draws this first from the generator.
    return torch.randn(4, LENGTH, DIM, generator=torch.Generator().manual_seed(2))


def _model(
    name: str,
    parameterization: Parameterization,
    offset: Tensor,
    slope: float,
    rounding_weight: float = 1.0,
) -> tuple[ComposedModel, _Raw]:
    denoiser = _Raw(offset, slope)
    model = ComposedModel(
        process=GaussianDiffusion(SCHEDULES[name]()),
        denoiser=denoiser,
        parameterization=parameterization,
        objective=GaussianX0Objective(
            rounding_weight, _FixedTimes(), weighting="velocity"
        ),
        representation=_representation(),
    )
    return model, denoiser


def _x0_hat32(name: str, kind: str, raw: Tensor, xt: Tensor) -> Tensor:
    if kind == "x0":
        return raw
    a, s, ap, sp = _schedule64(name, torch.tensor(TIMES))
    d = a * sp - ap * s
    sp32, s32, d32 = (v.float()[:, None, None] for v in (sp, s, d))
    return (sp32 * xt - s32 * raw) / d32


def _weight32(name: str) -> Tensor:
    a, s, ap, sp = _schedule64(name, torch.tensor(TIMES, dtype=torch.float32))
    return ((a * sp - ap * s) / s).pow(2).float()


def _targets(name: str, kind: str, residual: float) -> tuple[Tensor, Tensor]:
    """Raw outputs near the right answer: ``x_0`` or the velocity, plus ``residual``."""
    batch = _batch()
    target = _representation().encode(batch.input_ids).detach()
    _a, _s, ap, sp = (
        v.float()[:, None, None] for v in _schedule64(name, torch.tensor(TIMES))
    )
    noise = _noise()
    generator = torch.Generator().manual_seed(3)
    jitter = residual * torch.randn(4, LENGTH, DIM, generator=generator)
    if kind == "x0":
        return target + jitter, target
    return ap * target + sp * noise + jitter, target


PARAMETERIZATIONS: dict[str, Callable[[], Parameterization]] = {
    "x0": X0Parameterization,
    "velocity": VelocityParameterization,
}


# --- (ii) the production path ----------------------------------------------------


@pytest.mark.parametrize("residual", [1.0, 1e-4], ids=["large", "small"])
@pytest.mark.parametrize("kind", ["x0", "velocity"])
@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_velocity_objective_production_path(
    name: str, kind: str, residual: float
) -> None:
    raw, target = _targets(name, kind, residual)
    model, denoiser = _model(name, PARAMETERIZATIONS[kind](), raw, 0.0)
    batch = _batch()

    out = model.compute_loss(batch, generator=torch.Generator().manual_seed(2))

    (xt,) = denoiser.seen
    valid = batch.attention_mask
    assert valid is not None
    num = int(valid.sum())
    x0_hat = _x0_hat32(name, kind, raw, xt)
    token_mse = ((x0_hat.float() - target.float()) ** 2).mean(-1)
    weight = _weight32(name)
    summed = torch.where(valid, token_mse, 0.0).sum(-1)
    weighted = (weight * summed).sum() / num
    rep = model.representation
    assert isinstance(rep, EmbeddingRepresentation)
    ce_tokens = F.cross_entropy(
        rep.decode_logits(x0_hat).transpose(1, 2), batch.input_ids, reduction="none"
    )
    ce = torch.where(valid, ce_tokens, 0.0).sum() / num
    mse = torch.where(valid, token_mse, 0.0).sum() / num
    loss = weighted + ce

    def close(value: Tensor, want: Tensor) -> bool:
        return (
            int(_ulps(value.detach().float().reshape(1), want.float().reshape(1))) <= 1
        )

    assert close(out.loss, loss)
    assert close(out.metrics["weighted_mse"], weighted)
    assert close(out.metrics["mse"], mse)
    assert close(out.metrics["rounding_ce"], ce)
    # The variants that this comparison must reject.
    mean_weight = weight.mean() * summed.sum() / num
    per_sequence_mean = (weight * summed / valid.sum(-1)).sum() / 4
    ce_weighted = (
        weighted + (weight * torch.where(valid, ce_tokens, 0.0).sum(-1)).sum() / num
    )
    # The weighting variants are judged on the weighted term (the rounding
    # term can hide them in the loss when the residual is small); the weight
    # on the rounding term on the loss.
    for wrong in (mean_weight, per_sequence_mean):
        assert not close(out.metrics["weighted_mse"], wrong)
    assert not close(out.loss, ce_weighted)


# --- (iii) the gradients -----------------------------------------------------------


@pytest.mark.parametrize("residual", [1.0, 1e-4], ids=["large", "small"])
@pytest.mark.parametrize("kind", ["x0", "velocity"])
@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_raw_output_gradient(name: str, kind: str, residual: float) -> None:
    raw, target = _targets(name, kind, residual)
    raw.requires_grad_(True)
    model, denoiser = _model(
        name, PARAMETERIZATIONS[kind](), raw, 0.0, rounding_weight=0.0
    )
    batch = _batch()
    model.compute_loss(
        batch, generator=torch.Generator().manual_seed(2)
    ).loss.backward()
    assert raw.grad is not None
    (xt,) = denoiser.seen
    valid = batch.attention_mask
    assert valid is not None
    num = int(valid.sum())
    x0_hat = _x0_hat32(name, kind, raw.detach(), xt.detach())
    factor = torch.ones(4, 1, 1, dtype=torch.float64)
    if kind == "velocity":
        a, s, ap, sp = _schedule64(name, torch.tensor(TIMES))
        d = a * sp - ap * s
        factor = (-(s.float() / d.float())).double()[:, None, None]
    expected = (
        2.0
        / (num * DIM)
        * _weight32(name).double()[:, None, None]
        * (x0_hat.double() - target.double())
        * factor
    )
    expected = torch.where(valid[..., None], expected, 0.0).float()
    # Each float32 rounding on the backward chain moves the result by at most
    # half an ulp, and the reference rounds once: X0Parameterization rounds three
    # times (the division by N, the sequence weight, the factor of the
    # residual; the division by D_e = 4 and the doubling are exact), the
    # velocity parameterization twice more (the division by D, exact when D =
    # 1 on the linear schedule, and the factor sigma).
    roundings = {"x0": 3, "velocity": 4 if name == "linear" else 5}[kind]
    bound = math.ceil(0.5 * roundings + 0.5)
    assert int(_ulps(raw.grad, expected).max()) <= bound


def _embedding_gradient64(
    name: str,
    kind: str,
    offset: Tensor,
    slope: float,
    *,
    detach_target: bool,
    detach_xt: bool,
    stats: dict[str, float] | None = None,
) -> Tensor:
    batch = _batch()
    valid = batch.attention_mask
    assert valid is not None
    weight = _representation().embedding.weight.detach().double().requires_grad_(True)
    table = math.sqrt(DIM) * F.normalize(weight, dim=-1)
    x0 = table[batch.input_ids]
    a, s, ap, sp = (v[:, None, None] for v in _schedule64(name, torch.tensor(TIMES)))
    noise = _noise().double()
    xt = torch.where(valid[..., None], a * x0 + s * noise, x0)
    if detach_xt:
        xt = xt.detach()
    raw = slope * xt + offset.double()
    d = a * sp - ap * s
    x0_hat = raw if kind == "x0" else (sp * xt - s * raw) / d
    target = x0.detach() if detach_target else x0
    if stats is not None:
        residual = torch.where(valid[..., None], x0_hat - x0, 0.0).detach()
        rms = (residual.pow(2).sum((1, 2)) / (valid.sum(-1) * DIM)).sqrt()
        stats["max_abs_xt"] = float(xt.detach().abs().max())
        stats["min_rms_residual"] = float(rms.min())
    token_mse = ((x0_hat - target) ** 2).mean(-1)
    lam = (d / s) ** 2
    loss = (lam[:, 0, 0] * torch.where(valid, token_mse, 0.0).sum(-1)).sum() / int(
        valid.sum()
    )
    if not loss.requires_grad:  # nothing reaches the embeddings
        return torch.zeros_like(weight)
    loss.backward()
    assert weight.grad is not None
    return weight.grad


@pytest.mark.parametrize("kind", ["x0", "velocity"])
@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_representation_gradient_follows_the_detach_convention(
    name: str, kind: str
) -> None:
    offset, _ = _targets(name, kind, 0.3)
    model, _ = _model(name, PARAMETERIZATIONS[kind](), offset, 0.5, rounding_weight=0.0)
    model.compute_loss(
        _batch(), generator=torch.Generator().manual_seed(2)
    ).loss.backward()
    rep = model.representation
    assert isinstance(rep, EmbeddingRepresentation)
    got = rep.embedding.weight.grad
    assert got is not None
    stats: dict[str, float] = {}
    reference = _embedding_gradient64(
        name, kind, offset, 0.5, detach_target=True, detach_xt=False, stats=stats
    )
    scale = float(reference.abs().max())
    # The rounding of x_t in float32 (eps32 |x_t|) relative to the smallest
    # residual of a sequence bounds the relative error that the weighted
    # residual carries into the gradient; from the inputs, with c = 2.
    eps32 = torch.finfo(torch.float32).eps
    bound = 2 * eps32 * stats["max_abs_xt"] / stats["min_rms_residual"]
    assert float((got.double() - reference).abs().max()) <= bound * scale
    for detach_target, detach_xt in ((False, False), (True, True)):
        wrong = _embedding_gradient64(
            name, kind, offset, 0.5, detach_target=detach_target, detach_xt=detach_xt
        )
        assert float((got.double() - wrong).abs().max()) > 100 * bound * scale


# --- test 6: the checks of the weighting -------------------------------------------


class _MarginalOnly(GaussianSchedule):
    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t

    def sigma(self, t: Tensor) -> Tensor:
        return t


class _ZeroTime(TimeSampler):
    def sample(
        self, batch_size: int, *, device: torch.device, generator=None
    ) -> Tensor:
        return torch.zeros(batch_size, device=device)


def test_weighting_checks() -> None:
    with pytest.raises(ValueError, match="weighting"):
        GaussianX0Objective(weighting="eps")
    with pytest.raises(TypeError):
        GaussianX0Objective(1.0, None, "velocity")  # ty: ignore[too-many-positional-arguments]
    assert GaussianX0Objective().weighting == "x0"

    def build(
        schedule: GaussianSchedule, objective: GaussianX0Objective
    ) -> ComposedModel:
        return ComposedModel(
            process=GaussianDiffusion(schedule),
            denoiser=_Raw(torch.zeros(1), 1.0),
            parameterization=X0Parameterization(),
            objective=objective,
            representation=_representation(),
        )

    with pytest.raises(IncompatibleComponentsError, match="HasDifferentiable"):
        build(_MarginalOnly(), GaussianX0Objective(weighting="velocity"))
    model = build(_MarginalOnly(), GaussianX0Objective())
    before = model.objective
    with pytest.raises(IncompatibleComponentsError):
        model.objective = GaussianX0Objective(weighting="velocity")
    assert model.objective is before
    zero = build(
        LinearGaussianSchedule(),
        GaussianX0Objective(time_sampler=_ZeroTime(), weighting="velocity"),
    )
    with pytest.raises(ValueError, match="positive"):
        zero.compute_loss(_batch())


def test_small_time_share_metric() -> None:
    # The share of the weighted squared error (not of the sequences) that
    # comes from sequences with t < 0.01, against a float64 computation here.
    raw, target = _targets("linear", "x0", 1.0)
    model, _ = _model("linear", X0Parameterization(), raw, 0.0)
    batch = _batch()
    out = model.compute_loss(batch, generator=torch.Generator().manual_seed(2))
    valid = batch.attention_mask
    assert valid is not None
    t = torch.tensor(TIMES, dtype=torch.float64)
    weight = 1 / t**2
    token = ((raw.double() - target.double()) ** 2).mean(-1)
    per_sequence = weight * torch.where(valid, token, 0.0).sum(-1)
    expected = float(per_sequence[t < 0.01].sum() / per_sequence.sum())
    share = float(out.metrics["weighted_mse_small_t_share"])
    assert 0.0 < share < 1.0
    assert share == pytest.approx(expected, rel=1e-5)
    assert share != pytest.approx(float((t < 0.01).double().mean()), rel=1e-2)


def test_unused_schedule_classes_import() -> None:
    assert issubclass(LinearGaussianSchedule, DifferentiableGaussianSchedule)
