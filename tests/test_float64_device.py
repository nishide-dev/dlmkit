"""Where float64 schedule values are computed: on the CPU for a device
without float64 (MPS), on the device otherwise.

No MPS device is used here: the routing is exercised on the CPU by replacing
the device choice with one that records its calls, and the components must
give the same values through it.
"""

import pytest
import torch
from doubles import Batch, ComposedModel, Denoiser, EmbeddingRepresentation
from torch import Tensor

from dlmkit import _devices
from dlmkit.objectives.gaussian import GaussianX0Objective
from dlmkit.parameterizations.velocity import VelocityParameterization
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.schedules.gaussian import LinearGaussianSchedule
from dlmkit.types import DiffusionState


def test_the_device_choice() -> None:
    assert _devices.float64_device(torch.device("mps")) == torch.device("cpu")
    assert _devices.float64_device(torch.device("cpu")) == torch.device("cpu")
    assert _devices.float64_device(torch.device("cuda", 1)) == torch.device("cuda", 1)


class _Half(Denoiser):
    embedding_dim = 4

    def forward(self, state: DiffusionState) -> Tensor:
        return 0.5 * state.x + 0.1


def _model() -> ComposedModel:
    return ComposedModel(
        process=GaussianDiffusion(LinearGaussianSchedule()),
        denoiser=_Half(),
        parameterization=VelocityParameterization(),
        objective=GaussianX0Objective(weighting="velocity"),
        representation=EmbeddingRepresentation(6, 4),
    )


def _run(model: ComposedModel) -> tuple[Tensor, Tensor]:
    batch = Batch(
        input_ids=torch.randint(
            0, 6, (3, 5), generator=torch.Generator().manual_seed(0)
        )
    )
    loss = model.compute_loss(batch, generator=torch.Generator().manual_seed(1)).loss
    state = DiffusionState(
        x=torch.randn(2, 5, 4, generator=torch.Generator().manual_seed(2)),
        t=torch.tensor([0.25, 0.75]),
    )
    x0 = model.predict(state).x0
    assert x0 is not None
    return loss.detach(), x0


def test_the_components_route_float64_through_the_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    model = _model()
    expected = _run(model)
    calls: list[torch.device] = []

    def recording(device: torch.device) -> torch.device:
        calls.append(device)
        return torch.device("cpu")

    monkeypatch.setattr(_devices, "float64_device", recording)
    got = _run(model)
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])
    # The parameterization and the objective each asked.
    assert len(calls) >= 2
