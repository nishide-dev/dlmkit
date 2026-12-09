"""Tests for the SUBS parameterization."""

import pytest
import torch

from dlmkit.functional.masked import subs_log_probs
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState

VOCAB_SIZE = 8
MASK_ID = VOCAB_SIZE - 1


def _raw_and_state() -> tuple[torch.Tensor, DiffusionState]:
    generator = torch.Generator().manual_seed(0)
    raw = torch.randn(2, 5, VOCAB_SIZE, generator=generator)
    xt = torch.tensor([[MASK_ID, 1, 2, MASK_ID, 3], [0, MASK_ID, MASK_ID, 4, 5]])
    return raw, DiffusionState(x=xt, t=torch.full((2,), 0.5))


def test_wraps_subs_log_probs() -> None:
    raw, state = _raw_and_state()
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)

    prediction = SUBSParameterization()(raw, state, process=process)

    assert prediction.x0 is None
    assert prediction.log_probs is not None
    assert torch.equal(prediction.log_probs, subs_log_probs(raw, state.x, MASK_ID))


def test_reads_the_mask_token_from_the_process_on_every_call() -> None:
    raw, state = _raw_and_state()
    parameterization = SUBSParameterization()
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)
    parameterization(raw, state, process=process)

    process.mask_token_id = 0
    prediction = parameterization(raw, state, process=process)

    assert prediction.log_probs is not None
    assert torch.equal(prediction.log_probs, subs_log_probs(raw, state.x, 0))


def test_declares_the_masking_process_it_reads() -> None:
    assert SUBSParameterization.requires == (HasMaskingSchedule,)
    assert SUBSParameterization.provides == ("log_probs",)
    # The mask gets probability exactly zero at masked positions.
    assert SUBSParameterization.guarantees == ("zero_mask_probability", "positionwise")


def test_takes_no_mask_token_id() -> None:
    # A copy of the process's id would be one more value to keep in step.
    with pytest.raises(TypeError, match="mask_token_id"):
        SUBSParameterization(mask_token_id=MASK_ID)
