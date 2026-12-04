"""The combinations of a model of the log-score that are rejected, and when.

Each is an ``IncompatibleComponentsError``: the
objective's and the parameterization's checks when the model is built and when
any of its five components is assigned (a rejected assignment leaves the
model unchanged).

1. ``score_from`` of ``ScoreEntropyObjective`` and the parameterization's
   ``provides`` disagree.
2. ``LogScoreParameterization(scale_by_noise=True)`` and a uniform process.
3. The direct-score objective and a schedule whose computed ``alpha_1`` is 0.
4. ``LogScoreParameterization`` and ``MDLMObjective`` or ``D3PMObjective``.
"""

from collections.abc import Callable

import pytest
import torch
from doubles import Batch, ComposedModel, Denoiser
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.objectives.base import DenoisingModel, Objective
from dlmkit.objectives.d3pm import D3PMObjective
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.objectives.score_entropy import ScoreEntropyObjective
from dlmkit.parameterizations.score import LogScoreParameterization
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, LossOutput

VOCAB_SIZE = 6
MASK_ID = VOCAB_SIZE - 1
CPU = torch.device("cpu")


class _Counting(Denoiser):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.vocab_size = VOCAB_SIZE

    def forward(self, state: DiffusionState) -> Tensor:
        self.calls += 1
        return torch.zeros(*state.x.shape, VOCAB_SIZE)


def _masked(eps: float = 1e-3) -> MaskedDiffusion:
    return MaskedDiffusion(LogLinearInterpolatingSchedule(eps=eps), MASK_ID)


def _uniform(eps: float = 1e-3) -> UniformDiffusion:
    return UniformDiffusion(LogLinearInterpolatingSchedule(eps=eps), VOCAB_SIZE)


def _score_model(**overrides: object) -> ComposedModel:
    parts: dict = {
        "process": _masked(),
        "denoiser": _Counting(),
        "parameterization": LogScoreParameterization(),
        "objective": ScoreEntropyObjective(score_from="log_score"),
    }
    parts.update(overrides)
    return ComposedModel(**parts)


def _x0_model() -> ComposedModel:
    return ComposedModel(
        process=_masked(),
        denoiser=_Counting(),
        parameterization=SUBSParameterization(),
        objective=ScoreEntropyObjective(),
    )


def _rejected_assignment(model: ComposedModel, name: str, value: object) -> None:
    before = {
        part: getattr(model, part)
        for part in ("process", "parameterization", "objective")
    }
    with pytest.raises(IncompatibleComponentsError):
        setattr(model, name, value)
    for part, component in before.items():
        assert getattr(model, part) is component


# 1. score_from against provides.


def test_score_from_against_the_parameterization() -> None:
    with pytest.raises(IncompatibleComponentsError, match="log_score"):
        _score_model(parameterization=SUBSParameterization())
    with pytest.raises(IncompatibleComponentsError, match="log_probs"):
        _score_model(objective=ScoreEntropyObjective())
    model = _score_model()
    _rejected_assignment(model, "parameterization", SUBSParameterization())
    _rejected_assignment(model, "objective", ScoreEntropyObjective())
    x0 = _x0_model()
    _rejected_assignment(x0, "parameterization", LogScoreParameterization())
    _rejected_assignment(x0, "objective", ScoreEntropyObjective(score_from="log_score"))


# 2. scale_by_noise with a uniform process.


def test_scale_by_noise_with_a_uniform_process() -> None:
    scaled = LogScoreParameterization(scale_by_noise=True)
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        _score_model(process=_uniform(), parameterization=scaled)
    model = _score_model(parameterization=LogScoreParameterization(scale_by_noise=True))
    _rejected_assignment(model, "process", _uniform())
    uniform = _score_model(process=_uniform())
    _rejected_assignment(uniform, "parameterization", scaled)


# 3. The direct score and a computed alpha_1 of 0.


@pytest.mark.parametrize("eps", [0.0, 1e-20])
def test_the_direct_score_with_alpha_1_zero(eps: float) -> None:
    for process in (_masked(eps), _uniform(eps)):
        with pytest.raises(IncompatibleComponentsError, match="alpha"):
            _score_model(process=process)
    model = _score_model()
    _rejected_assignment(model, "process", _masked(eps))
    x0 = ComposedModel(
        process=_masked(eps),
        denoiser=_Counting(),
        parameterization=LogScoreParameterization(),
        objective=_Placeholder(),
    )
    _rejected_assignment(x0, "objective", ScoreEntropyObjective(score_from="log_score"))


class _Placeholder(Objective):
    """An objective that requires nothing, to build models to assign to."""

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        raise NotImplementedError


# 4. The objectives of log_probs.


@pytest.mark.parametrize(
    "objective", [MDLMObjective, lambda: D3PMObjective(num_steps=10)]
)
def test_the_objectives_of_log_probs(objective: Callable[[], Objective]) -> None:
    with pytest.raises(IncompatibleComponentsError, match="log_probs"):
        _score_model(objective=objective())
    model = _score_model()
    _rejected_assignment(model, "objective", objective())


def test_the_accepted_combinations() -> None:
    # For contrast: the direct score on both processes, and the scale on the
    # absorbing one, each trained for one loss.
    for model in (
        _score_model(),
        _score_model(parameterization=LogScoreParameterization(scale_by_noise=True)),
        _score_model(process=_uniform()),
    ):
        ids = torch.randint(
            0, MASK_ID, (2, 3), generator=torch.Generator().manual_seed(0)
        )
        loss = model.compute_loss(
            Batch(ids), generator=torch.Generator().manual_seed(1)
        )
        assert bool(torch.isfinite(loss.loss))
