"""The nucleus of the masked ancestral and remasking samplers is computed only
at the positions a step can reveal.

A grid step draws a token only for the positions that are masked at its start,
so the samplers cast and filter only those rows of the prediction. The output
tokens, the number of model calls and the generator's state after the run are
the same, bit for bit, as when every row is cast and filtered (the reference
below), for both samplers, both forms, both final steps, with and without
fixed positions, in every sampling dtype and for every kind of ``top_p``.
"""

import itertools
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.processes import MaskedDiffusion
from dlmkit.samplers import (
    MaskedAncestralSampler,
    ReMDMSampler,
    StepSampler,
)
from dlmkit.samplers import masked as masked_module
from dlmkit.samplers import remdm as remdm_module
from dlmkit.samplers._options import nucleus
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState, Prediction

LOOP: dict[str, Any] = {"t_on": 0.55, "t_off": 0.05, "alpha_on": 0.9}


def _tiny_model() -> DiffusionLanguageModel:
    config = mdlm_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8,
        dropout=0.0,
    )  # fmt: skip
    torch.manual_seed(3)
    return DiffusionLanguageModel(config).eval()


class CastPrediction:
    """The tiny model's prediction in another dtype; records the number of
    masked positions of every state it is called on."""

    def __init__(self, model: DiffusionLanguageModel, dtype: torch.dtype) -> None:
        self.model = model
        self.process = model.process
        self.representation = model.representation
        self.parameterization = model.parameterization
        self.dtype = dtype
        self.mask = cast(MaskedDiffusion, model.process).mask_token_id
        self.masked: list[int] = []

    def predict(self, state: DiffusionState) -> Prediction:
        self.masked.append(int(state.x.eq(self.mask).sum()))
        log_probs = self.model.predict(state).log_probs
        assert log_probs is not None
        return Prediction(log_probs=log_probs.to(self.dtype))


def _full_filter(
    log_probs: Tensor,
    xt: Tensor,
    mask_token_id: int,
    top_p: float | None,
    dtype: torch.dtype | None,
) -> Tensor:
    """The filter before it was restricted: every row cast to ``dtype`` and
    filtered."""
    if top_p is None or top_p == 1:
        return log_probs
    return nucleus(log_probs if dtype is None else log_probs.to(dtype), top_p)


SAMPLERS: dict[str, Callable[..., Any]] = {
    "masked": lambda **options: MaskedAncestralSampler(LinearTimeGrid(6), **options),
    "remdm": lambda **options: ReMDMSampler(
        LinearTimeGrid(12), eta=0.5, sigma_schedule="rescaled", **options
    ),
    "remdm_loop": lambda **options: ReMDMSampler(
        LinearTimeGrid(20), eta=0.5, **LOOP, **options
    ),
}


def _canvas(kind: str) -> dict[str, Any]:
    if kind == "none":
        return {"batch_size": 3, "seq_len": 8}
    if kind == "prefix":
        return {"prompt_ids": torch.tensor([[3, 4], [5, 6], [7, 8]]), "seq_len": 8}
    ids = torch.zeros(3, 8, dtype=torch.long)
    fixed = torch.zeros(3, 8, dtype=torch.bool)
    ids[:, [1, 5]] = torch.tensor([[7, 9], [11, 13], [2, 1]])
    fixed[:, [1, 5]] = True
    return {"prompt_ids": ids, "prompt_mask": fixed}


def _sample(sampler: Any, model: Any, form: str, canvas: str) -> tuple[Any, Tensor]:
    generator = torch.Generator().manual_seed(11)
    if form == "loop":
        out = sampler.sample(model, generator=generator, **_canvas(canvas))
    else:
        out = StepSampler(sampler.scheduler(model)).sample(
            model, generator=generator, **_canvas(canvas)
        )
    return out, generator.get_state()


GRID = list(
    itertools.product(
        SAMPLERS,
        ["loop", "steps"],
        ["reveal", "argmax"],
        [None, "float32", "float64"],
        [None, 1.0, 0.7, 0.3],
        ["none", "prefix", "mask"],
    )
)


@pytest.mark.parametrize(
    ("kind", "form", "final_step", "sampling_dtype", "top_p", "canvas"), GRID
)
def test_the_output_is_that_of_the_full_filter_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    form: str,
    final_step: str,
    sampling_dtype: str | None,
    top_p: float | None,
    canvas: str,
) -> None:
    sampler = SAMPLERS[kind](
        top_p=top_p, sampling_dtype=sampling_dtype, final_step=final_step
    )
    model = _tiny_model()
    out, state = _sample(sampler, model, form, canvas)
    with monkeypatch.context() as patch:
        patch.setattr(masked_module, "_filtered", _full_filter)
        patch.setattr(remdm_module, "_filtered", _full_filter)
        reference, reference_state = _sample(sampler, model, form, canvas)
    assert torch.equal(out.tokens, reference.tokens)
    assert out.nfe == reference.nfe
    assert torch.equal(state, reference_state)


@pytest.mark.parametrize("kind", list(SAMPLERS))
@pytest.mark.parametrize("prediction_dtype", [torch.bfloat16, torch.float64])
@pytest.mark.parametrize("sampling_dtype", [None, "float32", "float64"])
def test_a_prediction_in_another_dtype_gives_the_same_output(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    prediction_dtype: torch.dtype,
    sampling_dtype: str | None,
) -> None:
    sampler = SAMPLERS[kind](top_p=0.7, sampling_dtype=sampling_dtype)
    model = CastPrediction(_tiny_model(), prediction_dtype)
    out, state = _sample(sampler, model, "loop", "prefix")
    with monkeypatch.context() as patch:
        patch.setattr(masked_module, "_filtered", _full_filter)
        patch.setattr(remdm_module, "_filtered", _full_filter)
        reference, reference_state = _sample(sampler, model, "loop", "prefix")
    assert torch.equal(out.tokens, reference.tokens)
    assert out.nfe == reference.nfe
    assert torch.equal(state, reference_state)


@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("kind", list(SAMPLERS))
@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
def test_only_the_rows_masked_at_the_start_of_a_step_are_filtered(
    monkeypatch: pytest.MonkeyPatch, kind: str, form: str, sampling_dtype: str | None
) -> None:
    filtered: list[tuple[int, torch.dtype]] = []

    def counting_nucleus(log_probs: Tensor, top_p: float) -> Tensor:
        filtered.append((log_probs[..., 0].numel(), log_probs.dtype))
        return nucleus(log_probs, top_p)

    monkeypatch.setattr(masked_module, "nucleus", counting_nucleus)
    sampler = SAMPLERS[kind](
        top_p=0.7, sampling_dtype=sampling_dtype, final_step="argmax"
    )
    model = CastPrediction(_tiny_model(), torch.float32)
    out, _ = _sample(sampler, model, form, "prefix")
    # Every grid step filters the rows masked in the state the model saw; the
    # argmax call filters nothing.
    grid_steps = model.masked[: out.nfe - 1]
    assert [rows for rows, _ in filtered] == grid_steps
    assert sum(grid_steps) < len(grid_steps) * 3 * 8
    expected = torch.float32 if sampling_dtype is None else torch.float64
    assert all(dtype == expected for _, dtype in filtered)
