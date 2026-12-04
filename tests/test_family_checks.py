"""Tests for the checks of the discrete diffusion family.

The components of the family (the D3PM and score entropy objectives, and the
generic sampler) call one private helper from their ``check``
after ``super().check(...)``. It rejects, in this order, (c) a schedule whose
class overrides a method of ``LogLinearInterpolatingSchedule`` and (a) an absorbing
process with a parameterization that does not guarantee a zero mask
probability. The objective below stands in for those components.
"""

import math

import pytest
import torch
from doubles import Backbone, ComposedModel, TokenDenoiser
from torch import Tensor

from dlmkit._family import check_interpolating_components
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.objectives.base import DenoisingModel, Objective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.parameterizations.softmax import SoftmaxParameterization
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.protocols import HasInterpolatingMarginal
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.types import (
    CorruptionOutput,
    DiffusionState,
    LossOutput,
    Prediction,
)

VOCAB_SIZE = 8
MASK_ID = VOCAB_SIZE - 1


class _Softmax(Parameterization):
    """A plain softmax: may put probability on the mask, guarantees nothing."""

    provides = ("log_probs",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return Prediction(log_probs=raw.float().log_softmax(-1))


class _UniformLike(GenerativeProcess):
    """Satisfies HasInterpolatingMarginal without a mask token (uniform prior)."""

    def __init__(self, schedule: LogLinearInterpolatingSchedule) -> None:
        super().__init__()
        self.schedule = schedule

    def prior_log_probs(
        self, vocab_size: int, *, dtype: torch.dtype, device: torch.device
    ) -> Tensor:
        return torch.full(
            (vocab_size,), -math.log(vocab_size), dtype=dtype, device=device
        )

    def corrupt(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> CorruptionOutput:
        raise NotImplementedError

    def sample_prior(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        raise NotImplementedError


class _OwnAlpha(LogLinearInterpolatingSchedule):
    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t**2


class _OwnAlphaPrime(LogLinearInterpolatingSchedule):
    def alpha_prime(self, t: Tensor) -> Tensor:
        return -2 * t


class _OwnOneMinusAlpha(LogLinearInterpolatingSchedule):
    def one_minus_alpha(self, t: Tensor) -> Tensor:
        return t


class _Renamed(LogLinearInterpolatingSchedule):
    """A subclass that overrides nothing: accepted."""


class _FamilyObjective(Objective):
    requires = (HasInterpolatingMarginal,)
    requires_prediction = ("log_probs",)

    def check(
        self, *, process: object, representation: object, parameterization: object
    ) -> None:
        super().check(
            process=process,
            representation=representation,
            parameterization=parameterization,
        )
        check_interpolating_components(
            self, process=process, parameterization=parameterization
        )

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


def _model(
    process: GenerativeProcess, parameterization: Parameterization, objective: Objective
) -> ComposedModel:
    return ComposedModel(
        process=process,
        denoiser=TokenDenoiser(
            Backbone(hidden_size=16, num_layers=1, num_heads=2), VOCAB_SIZE
        ),
        parameterization=parameterization,
        objective=objective,
    )


class _NoRequirements(Objective):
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


def _masked(schedule: LogLinearInterpolatingSchedule | None = None) -> MaskedDiffusion:
    return MaskedDiffusion(schedule or LogLinearInterpolatingSchedule(), MASK_ID)


# --- The helper ----------------------------------------------------------------------


@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_accepts_the_built_in_absorbing_combination(eps: float) -> None:
    check_interpolating_components(
        _FamilyObjective(),
        process=_masked(LogLinearInterpolatingSchedule(eps=eps)),
        parameterization=SUBSParameterization(),
    )


def test_accepts_a_uniform_process_without_guarantees() -> None:
    # Condition (a) applies to absorbing processes only.
    check_interpolating_components(
        _FamilyObjective(),
        process=_UniformLike(LogLinearInterpolatingSchedule()),
        parameterization=_Softmax(),
    )


def test_a_family_objective_accepts_the_built_in_uniform_combination() -> None:
    # UniformDiffusion and SoftmaxParameterization, checked by a model.
    model = _model(
        UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB_SIZE),
        SoftmaxParameterization(),
        _FamilyObjective(),
    )

    assert isinstance(model.process, UniformDiffusion)


def test_a_family_objective_rejects_softmax_with_an_absorbing_process() -> None:
    # The plain softmax guarantees nothing, so it may put mass on the mask.
    with pytest.raises(IncompatibleComponentsError, match="zero_mask_probability"):
        _model(_masked(), SoftmaxParameterization(), _FamilyObjective())


def test_accepts_a_subclass_that_overrides_nothing() -> None:
    check_interpolating_components(
        _FamilyObjective(),
        process=_masked(_Renamed()),
        parameterization=SUBSParameterization(),
    )


@pytest.mark.parametrize(
    ("schedule", "method"),
    [
        (_OwnAlpha(), "alpha"),
        (_OwnAlphaPrime(), "alpha_prime"),
        (_OwnOneMinusAlpha(), "one_minus_alpha"),
    ],
)
def test_rejects_a_schedule_that_overrides_a_method(
    schedule: LogLinearInterpolatingSchedule, method: str
) -> None:
    with pytest.raises(IncompatibleComponentsError) as info:
        check_interpolating_components(
            _FamilyObjective(),
            process=_masked(schedule),
            parameterization=SUBSParameterization(),
        )

    assert str(info.value) == (
        f"_FamilyObjective handles the log-linear schedule "
        f"LogLinearInterpolatingSchedule only, but the schedule of MaskedDiffusion, "
        f"{type(schedule).__name__}, overrides {method}"
    )


def test_rejects_an_absorbing_process_without_zero_mask_probability() -> None:
    with pytest.raises(IncompatibleComponentsError) as info:
        check_interpolating_components(
            _FamilyObjective(), process=_masked(), parameterization=_Softmax()
        )

    assert str(info.value) == (
        "_FamilyObjective with the absorbing process MaskedDiffusion requires a "
        "parameterization that guarantees zero_mask_probability, but _Softmax "
        "does not declare it in `guarantees`"
    )


def test_schedule_is_checked_before_the_guarantee() -> None:
    # Order (c), then (a).
    with pytest.raises(IncompatibleComponentsError, match="overrides alpha"):
        check_interpolating_components(
            _FamilyObjective(),
            process=_masked(_OwnAlpha()),
            parameterization=_Softmax(),
        )


def test_instance_attribute_override_is_outside_the_check() -> None:
    # The checks trust the components once they pass: only overrides in the
    # class are detected, not an instance attribute.
    schedule = LogLinearInterpolatingSchedule()
    schedule.alpha = lambda t: 1 - t**2

    check_interpolating_components(
        _FamilyObjective(),
        process=_masked(schedule),
        parameterization=SUBSParameterization(),
    )


# --- At the times the components check ------------------------------------------------


def test_objective_rejects_at_construction_and_assignment() -> None:
    with pytest.raises(IncompatibleComponentsError, match="zero_mask_probability"):
        _model(_masked(), _Softmax(), _FamilyObjective())
    with pytest.raises(IncompatibleComponentsError, match="overrides alpha"):
        _model(_masked(_OwnAlpha()), SUBSParameterization(), _FamilyObjective())

    model = _model(_masked(), SUBSParameterization(), _FamilyObjective())
    before = (model.process, model.parameterization, model.objective)
    with pytest.raises(IncompatibleComponentsError, match="zero_mask_probability"):
        model.parameterization = _Softmax()
    with pytest.raises(IncompatibleComponentsError, match="overrides alpha_prime"):
        model.process = _masked(_OwnAlphaPrime())
    assert (model.process, model.parameterization, model.objective) == before

    plain = _model(_masked(), _Softmax(), _NoRequirements())
    with pytest.raises(IncompatibleComponentsError, match="zero_mask_probability"):
        plain.objective = _FamilyObjective()
    assert isinstance(plain.objective, _NoRequirements)


def test_objective_stage_comes_before_the_parameterization_stage() -> None:
    # The family's error (an objective-stage check) is raised before the
    # parameterization's own requirements are checked.
    with pytest.raises(IncompatibleComponentsError) as info:
        _model(_UniformLike(_OwnAlpha()), SUBSParameterization(), _FamilyObjective())

    assert str(info.value).startswith("_FamilyObjective handles the log-linear")
