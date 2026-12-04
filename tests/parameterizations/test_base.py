"""Tests for the Parameterization base class: an nn.Module given the process."""

from collections.abc import Callable
from typing import cast

import pytest
import torch
from doubles import Backbone, Batch, ComposedModel, TokenDenoiser
from torch import Tensor, nn

from dlmkit.functional.masked import subs_log_probs
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.parameterizations.x0 import X0Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

VOCAB_SIZE = 8
MASK_ID = VOCAB_SIZE - 1


class _TemperedSUBS(Parameterization):
    """SUBS with a learned temperature: a parameterization with a parameter."""

    provides = ("log_probs",)
    requires = (HasMaskingSchedule,)

    def __init__(self) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(()))

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        mask_token_id = cast(HasMaskingSchedule, process).mask_token_id
        logits = raw / self.log_temperature.exp()
        return Prediction(log_probs=subs_log_probs(logits, state.x, mask_token_id))


def _model(parameterization: Parameterization) -> ComposedModel:
    return ComposedModel(
        process=MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID),
        denoiser=TokenDenoiser(
            Backbone(hidden_size=16, num_layers=1, num_heads=2), VOCAB_SIZE
        ),
        parameterization=parameterization,
        objective=MDLMObjective(),
    )


def test_parameterization_is_a_module() -> None:
    assert issubclass(Parameterization, nn.Module)
    assert isinstance(X0Parameterization(), nn.Module)


def test_forward_is_the_abstract_method() -> None:
    class _OnlyCall(Parameterization):
        provides = ("x0",)

        def __call__(self, raw: Tensor, state: DiffusionState) -> Prediction:
            return Prediction(x0=raw)

    # A 0.1 parameterization that implements only __call__ fails when built.
    # Abstract on purpose: the test checks that instantiating it fails.
    with pytest.raises(TypeError, match="forward"):
        _OnlyCall()  # ty: ignore[abstract-class-instantiation]


def test_process_is_a_required_keyword_argument() -> None:
    raw = torch.zeros(1, 2, 3)
    state = DiffusionState(x=raw, t=torch.ones(1))
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)

    # The 0.1 call names the missing argument.
    with pytest.raises(TypeError, match="process"):
        X0Parameterization()(raw, state)
    with pytest.raises(TypeError):
        X0Parameterization()(raw, state, process)
    assert X0Parameterization()(raw, state, process=process).x0 is raw


def test_trainable_parameterization_is_registered_saved_and_trained(
    randomize_parameters: Callable[[nn.Module], nn.Module],
) -> None:
    torch.manual_seed(0)
    model = _model(_TemperedSUBS())
    # Randomized, so that the logits are not constant: a temperature has no
    # effect on (and no gradient from) the uniform prediction of a fresh
    # denoiser whose output projection is zero.
    randomize_parameters(model.denoiser)
    parameterization = model.parameterization
    assert isinstance(parameterization, _TemperedSUBS)

    # Registered: a parameter of the model, saved under the component's name.
    assert "parameterization.log_temperature" in dict(model.named_parameters())
    assert "parameterization.log_temperature" in model.state_dict()
    assert parameterization in set(model.modules())

    # Trained: the loss reaches it.
    batch = Batch(input_ids=torch.randint(0, MASK_ID, (2, 6)))
    model.compute_loss(batch).loss.backward()
    assert parameterization.log_temperature.grad is not None
    assert parameterization.log_temperature.grad != 0

    # Saved: a model built the same way loads it strictly.
    with torch.no_grad():
        parameterization.log_temperature.fill_(0.25)
    restored = _model(_TemperedSUBS())
    restored.load_state_dict(model.state_dict(), strict=True)
    restored_parameterization = restored.parameterization
    assert isinstance(restored_parameterization, _TemperedSUBS)
    assert restored_parameterization.log_temperature.item() == 0.25

    # Follows the model's mode and conversions.
    model.eval()
    assert not parameterization.training
    model.double()
    assert parameterization.log_temperature.dtype == torch.float64


def test_hooks_run_when_the_model_predicts() -> None:
    model = _model(_TemperedSUBS())
    calls: list[tuple[str, object]] = []

    def pre_hook(module: nn.Module, args: tuple, kwargs: dict) -> None:
        calls.append(("pre", kwargs["process"]))

    def hook(module: nn.Module, args: tuple, output: Prediction) -> None:
        calls.append(("post", output.log_probs is not None))

    model.parameterization.register_forward_pre_hook(pre_hook, with_kwargs=True)
    model.parameterization.register_forward_hook(hook)
    state = DiffusionState(x=torch.full((1, 4), MASK_ID), t=torch.ones(1))

    model.predict(state)

    assert calls == [("pre", model.process), ("post", True)]


class _RecordingSUBS(SUBSParameterization):
    """SUBS that records the process of each call."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[GenerativeProcess] = []

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        self.seen.append(process)
        return super().forward(raw, state, process=process)


def test_predict_passes_the_reassigned_process(
    randomize_parameters: Callable[[nn.Module], nn.Module],
) -> None:
    parameterization = _RecordingSUBS()
    model = _model(parameterization)
    # Randomized, so that the logits differ between tokens: on the uniform
    # prediction of a fresh denoiser, a permuted output gives the same values.
    randomize_parameters(model.denoiser)
    state = DiffusionState(x=torch.zeros(1, 4, dtype=torch.long), t=torch.ones(1))
    first = model.predict(state).log_probs
    assert first is not None
    assert (first[..., MASK_ID] == -torch.inf).all()

    # Another compatible process, with another mask token: id 0, which is now
    # every position of the state.
    replacement = MaskedDiffusion(LogLinearInterpolatingSchedule(), 0)
    model.process = replacement
    second = model.predict(state).log_probs

    assert parameterization.seen[-1] is replacement
    assert second is not None
    expected = subs_log_probs(model.denoiser(state), state.x, 0)
    assert torch.equal(second, expected)
    assert (second[..., 0] == -torch.inf).all()
