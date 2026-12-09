"""Tests for the x0 parameterization."""

import torch

from dlmkit.parameterizations.x0 import X0Parameterization
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.schedules.gaussian import CosineGaussianSchedule
from dlmkit.types import DiffusionState


def test_raw_output_is_the_x0_prediction() -> None:
    raw = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0))
    state = DiffusionState(x=torch.zeros(2, 3, 4), t=torch.full((2,), 0.5))

    process = GaussianDiffusion(CosineGaussianSchedule())

    prediction = X0Parameterization()(raw, state, process=process)

    assert prediction.x0 is raw
    assert prediction.log_probs is None


def test_needs_nothing_of_the_process() -> None:
    assert X0Parameterization.requires == ()
    assert X0Parameterization.provides == ("x0",)
    assert X0Parameterization.guarantees == ("positionwise",)
