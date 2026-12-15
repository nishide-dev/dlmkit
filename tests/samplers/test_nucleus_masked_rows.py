"""The nucleus of the masked ancestral and remasking samplers is computed only
at the positions a step can reveal.

A grid step reveals only positions that are masked at its start, so the
samplers cast and filter only those rows of the prediction. With
``sampling_dtype`` None the draw is still made at every position (the draws
at the other positions are discarded); with an explicit dtype it reads the
masked rows only. The output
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
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.samplers import (
    MaskedAncestralSampler,
    ReMDMSampler,
    StepSampler,
)
from dlmkit.samplers import masked as masked_module
from dlmkit.samplers import remdm as remdm_module
from dlmkit.samplers._options import nucleus
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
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


# --- Edge cases against the full filter ---------------------------------------------

V = 7
MASK_ID = V - 1


class Scripted:
    """A prediction that is a fixed function of the state: random
    log-probabilities over the ``V`` tokens at masked positions, the mask token
    included with ``mask_mass`` (SUBS-like when false), and at the other
    positions either the current token (``"one_hot"``) or ``-inf`` everywhere
    (``"neg_inf"``)."""

    def __init__(self, *, mask_mass: bool = False, unmasked: str = "one_hot") -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK_ID)
        self.representation = None
        self.parameterization = (
            SoftmaxParameterization() if mask_mass else SUBSParameterization()
        )
        self.mask_mass = mask_mass
        self.unmasked = unmasked
        table = torch.randn(64, V, generator=torch.Generator().manual_seed(9)) * 2
        if not mask_mass:
            table[:, MASK_ID] = -torch.inf
        self.table = table.log_softmax(-1)

    def predict(self, state: DiffusionState) -> Prediction:
        return Prediction(log_probs=self.log_probs(state.x))

    def log_probs(self, x: Tensor) -> Tensor:
        batch, length = x.shape
        index = (torch.arange(length) + 7 * x.sum(-1, keepdim=True)) % 64
        out = self.table[index]
        unmasked = x != MASK_ID
        if self.unmasked == "one_hot":
            one_hot = torch.nn.functional.one_hot(x, V).bool()
            rows = torch.where(one_hot, 0.0, -torch.inf)
        else:
            rows = torch.full((batch, length, V), -torch.inf)
        return torch.where(unmasked.unsqueeze(-1), rows, out)


def _outcome(run: Callable[[], Any]) -> Any:
    """``run()``'s tokens, nfe and generator state, or the error it raised."""
    try:
        return run()
    except Exception as error:
        return (type(error), str(error))


def _against_full_filter(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[], Any]
) -> tuple[Any, Any]:
    found = _outcome(run)
    with monkeypatch.context() as patch:
        patch.setattr(masked_module, "_filtered", _full_filter)
        patch.setattr(remdm_module, "_filtered", _full_filter)
        reference = _outcome(run)
    return found, reference


def _same(found: Any, reference: Any) -> bool:
    if isinstance(found, tuple) and len(found) == 2 and isinstance(found[0], type):
        return found == reference
    return all(
        torch.equal(a, b) if isinstance(a, Tensor) else a == b
        for a, b in zip(found, reference, strict=True)
    )


def _sampled(sampler: Any, model: Any, form: str, **canvas: Any) -> Callable[[], Any]:
    def run() -> Any:
        generator = torch.Generator().manual_seed(4)
        if form == "loop":
            out = sampler.sample(model, generator=generator, **canvas)
        else:
            out = StepSampler(sampler.scheduler(model)).sample(
                model, generator=generator, **canvas
            )
        return out.tokens, out.nfe, generator.get_state()

    return run


EDGE_SAMPLERS: dict[str, Callable[..., Any]] = {
    "masked": lambda **o: MaskedAncestralSampler(LinearTimeGrid(5), **o),
    "remdm": lambda **o: ReMDMSampler(LinearTimeGrid(8), eta=0.5, **o),
}


@pytest.mark.parametrize("sampling_dtype", [None, "float32", "float64"])
@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("kind", list(EDGE_SAMPLERS))
def test_a_prediction_with_mass_on_the_mask_token(
    monkeypatch: pytest.MonkeyPatch, kind: str, form: str, sampling_dtype: str | None
) -> None:
    model = Scripted(mask_mass=True)
    # The case is real: the mask token has probability at every masked row,
    # and it is inside the nucleus at 0.6 of some of them.
    assert bool((model.table[:, MASK_ID] > -torch.inf).all())
    assert bool(nucleus(model.table, 0.6)[:, MASK_ID].isfinite().any())
    sampler = EDGE_SAMPLERS[kind](top_p=0.6, sampling_dtype=sampling_dtype)
    run = _sampled(sampler, model, form, batch_size=4, seq_len=10)
    found, reference = _against_full_filter(monkeypatch, run)
    assert not isinstance(found[0], type), found
    assert _same(found, reference)


@pytest.mark.parametrize("sampling_dtype", [None, "float32", "float64"])
@pytest.mark.parametrize("kind", list(EDGE_SAMPLERS))
def test_rows_without_a_finite_entry_at_unmasked_positions(
    monkeypatch: pytest.MonkeyPatch, kind: str, sampling_dtype: str | None
) -> None:
    sampler = EDGE_SAMPLERS[kind](top_p=0.6, sampling_dtype=sampling_dtype)
    prompt = torch.tensor([[1, 2], [3, 4]])
    run = _sampled(
        sampler, Scripted(unmasked="neg_inf"), "loop", prompt_ids=prompt, seq_len=8
    )
    found, reference = _against_full_filter(monkeypatch, run)
    assert _same(found, reference)
    if sampling_dtype is None:
        # The default draw is made at every position: such a row is refused
        # by torch.multinomial, with the full filter as without it.
        assert found[0] is RuntimeError, found
    else:
        # A draw in an explicit dtype reads the masked rows only.
        assert not isinstance(found[0], type), found


def _step(kind: str, sampling_dtype: str | None, model: Scripted, x: Tensor) -> Any:
    sampler = EDGE_SAMPLERS[kind](top_p=0.6, sampling_dtype=sampling_dtype)
    scheduler = sampler.scheduler(model)
    scheduler.set_timesteps()
    for _ in range(2):  # a later step, where unmask probabilities are below 1
        generator = torch.Generator().manual_seed(8)
        timestep = scheduler.timesteps[1]
        out = scheduler.step(model.log_probs(x), timestep, x, generator=generator)
    return out.prev_sample, generator.get_state()


@pytest.mark.parametrize("sampling_dtype", [None, "float32", "float64"])
@pytest.mark.parametrize("kind", list(EDGE_SAMPLERS))
@pytest.mark.parametrize("state", ["a row without a mask", "no mask", "all masks"])
def test_a_step_on_rows_without_masks(
    monkeypatch: pytest.MonkeyPatch, kind: str, sampling_dtype: str | None, state: str
) -> None:
    x = torch.randint(0, MASK_ID, (3, 9), generator=torch.Generator().manual_seed(2))
    if state == "a row without a mask":
        x[1:, ::2] = MASK_ID
    elif state == "all masks":
        x[:] = MASK_ID
    model = Scripted()
    found, reference = _against_full_filter(
        monkeypatch, lambda: _step(kind, sampling_dtype, model, x)
    )
    assert not isinstance(found[0], type), found
    assert _same(found, reference)
    if state == "no mask" and kind == "masked":
        # Nothing to reveal; ReMDM may still remask decoded positions.
        assert torch.equal(found[0], x)


@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("kind", list(EDGE_SAMPLERS))
def test_a_fixed_position_holding_the_mask_id(
    monkeypatch: pytest.MonkeyPatch, kind: str, form: str
) -> None:
    sampler = EDGE_SAMPLERS[kind](top_p=0.6)
    ids = torch.zeros(2, 8, dtype=torch.long)
    fixed = torch.zeros(2, 8, dtype=torch.bool)
    ids[:, 3] = MASK_ID
    fixed[:, 3] = True
    run = _sampled(sampler, Scripted(), form, prompt_ids=ids, prompt_mask=fixed)
    found, reference = _against_full_filter(monkeypatch, run)
    # Refused before any draw, with the full filter as without it.
    assert found == reference
    assert found[0] is ValueError and "mask token" in found[1]
