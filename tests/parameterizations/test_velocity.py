"""VelocityParameterization: the velocity read as the x_0 it implies."""

import math

import pytest
import torch
from doubles import ComposedModel, Denoiser, EmbeddingRepresentation
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.objectives.gaussian import GaussianX0Objective
from dlmkit.parameterizations.velocity import VelocityParameterization
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.schedules.gaussian import CosineGaussianSchedule, GaussianSchedule
from dlmkit.types import DiffusionState


def _ordered(x: Tensor) -> Tensor:
    bits = x.contiguous().view(torch.int32).to(torch.int64)
    return torch.where(bits < 0, -(bits & 0x7FFFFFFF), bits)


def _ulps(a: Tensor, b: Tensor) -> Tensor:
    return (_ordered(a) - _ordered(b)).abs()


def _expected(raw: Tensor, xt: Tensor, t: Tensor) -> Tensor:
    """The rule: schedule values in float64, rounded to float32; then float32."""
    t64 = t.double()
    angle = 0.5 * math.pi * t64
    alpha, sigma = torch.cos(angle).clamp_min(0), torch.sin(angle)
    alpha_prime = -0.5 * math.pi * torch.sin(angle)
    sigma_prime = 0.5 * math.pi * torch.cos(angle).clamp_min(0)
    d = alpha * sigma_prime - alpha_prime * sigma
    sp, s, dd = (v.float()[:, None, None] for v in (sigma_prime, sigma, d))
    return (sp * xt.float() - s * raw.float()) / dd


def _wrong_float32_schedule(raw: Tensor, xt: Tensor, t: Tensor) -> Tensor:
    angle = 0.5 * math.pi * t.float()
    alpha, sigma = torch.cos(angle).clamp_min(0), torch.sin(angle)
    alpha_prime = -0.5 * math.pi * torch.sin(angle)
    sigma_prime = 0.5 * math.pi * torch.cos(angle).clamp_min(0)
    d = alpha * sigma_prime - alpha_prime * sigma
    sp, s, dd = (v[:, None, None] for v in (sigma_prime, sigma, d))
    return (sp * xt - s * raw) / dd


def test_declarations() -> None:
    assert VelocityParameterization.provides == ("x0",)


def test_discriminating_value_near_the_end() -> None:
    process = GaussianDiffusion(CosineGaussianSchedule())
    t = torch.tensor([1 - 2**-16], dtype=torch.float32)
    xt = torch.full((1, 1, 1), 1000.0)
    raw = torch.zeros(1, 1, 1)
    out = VelocityParameterization()(raw, DiffusionState(x=xt, t=t), process=process).x0
    assert out is not None
    expected = _expected(raw, xt, t)
    wrong = _wrong_float32_schedule(raw, xt, t)
    assert bool((_ulps(out, expected) <= 1).all())
    # Frozen: the float32 schedule gives 0.023917357, the rule 0.023968449.
    assert int(_ulps(out, wrong).max()) > 1000


def test_values_and_autocast() -> None:
    process = GaussianDiffusion(CosineGaussianSchedule())
    generator = torch.Generator().manual_seed(0)
    t = torch.tensor([2**-10, 0.25, 0.5, 0.75], dtype=torch.float32)
    xt = torch.randn(4, 6, 3, generator=generator)
    raw = torch.randn(4, 6, 3, generator=generator)
    state = DiffusionState(x=xt, t=t)
    out = VelocityParameterization()(raw, state, process=process).x0
    assert out is not None and out.dtype == torch.float32
    assert bool((_ulps(out, _expected(raw, xt, t)) <= 1).all())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = VelocityParameterization()(raw.bfloat16(), state, process=process).x0
    assert mixed is not None and mixed.dtype == torch.float32


class _MarginalOnly(GaussianSchedule):
    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t

    def sigma(self, t: Tensor) -> Tensor:
        return t


class _Half(Denoiser):
    embedding_dim = 2

    def forward(self, state: DiffusionState) -> Tensor:
        return 0.5 * state.x


def test_needs_the_schedule_derivatives() -> None:
    with pytest.raises(IncompatibleComponentsError, match="HasDifferentiable"):
        ComposedModel(
            process=GaussianDiffusion(_MarginalOnly()),
            denoiser=_Half(),
            parameterization=VelocityParameterization(),
            objective=GaussianX0Objective(),
            representation=EmbeddingRepresentation(4, 2),
        )
