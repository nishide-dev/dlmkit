"""The options ``sampling_dtype`` and ``final_step`` of
``InterpolatingAncestralSampler`` and its step form.

- The defaults (``sampling_dtype=None``, ``final_step="to_zero"``) give the
  tokens, the number of calls and the generator state of the step logic the
  sampler had before the options, written out here (``_previous``), over
  both processes, three parameterizations, grids, batch shapes, and a prompt
  with padding under absorbing diffusion; and so does the step form.
- Each ``final_step``: the calls and their times (literals), and each step's
  distribution against a float64 reference written from the papers'
  equations: UDLM (Schiff et al., arXiv:2412.10193v3) eq. 15 for uniform
  diffusion read by ``PlugInParameterization``; for absorbing diffusion the
  posterior of MDLM (Sahoo et al., 2024) at ``s = 0``, which draws a masked
  position from the prediction and keeps the others. ``"greedy"`` takes the
  argmax of the logits at the last call, the lowest id among ties.
- ``sampling_dtype``: what is computed and drawn in which dtype, and the
  draws of the generator, against a loop written out here.
- The refusals, the configuration, the step form, and the discrete-time
  bound, which is derived for the chain of ``"to_zero"`` only.
"""

import math
import re
from collections.abc import Callable
from typing import Any, Literal

import pytest
import torch
from doubles import Backbone, ComposedModel, Denoiser, TokenDenoiser
from torch import Tensor, nn

import dlmkit.samplers.interpolating as interpolating_samplers
from dlmkit.evaluation.metrics.discrete_time import _discrete_time_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional import sample_categorical, sample_exponential_race
from dlmkit.functional.interpolating import reverse_log_probs
from dlmkit.objectives import D3PMObjective, MDLMObjective, ScoreEntropyObjective
from dlmkit.parameterizations import (
    Parameterization,
    PlugInParameterization,
    SoftmaxParameterization,
    SUBSParameterization,
)
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import InterpolatingAncestralSampler, StepSampler
from dlmkit.samplers.base import Sampler, SamplerOutput
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

F64 = torch.float64
FinalStep = Literal["to_zero", "stop", "denoise", "greedy"]
VOCAB_SIZE = 6
MASK_ID = VOCAB_SIZE - 1
# 1, 0.8125, 0.625, 0.4375, 0.25: every time exact in float32.
DYADIC = LinearTimeGrid(4, t_end=0.25)
MODEL_TIMES = [1.0, 0.8125, 0.625, 0.4375]


def _uniform() -> UniformDiffusion:
    return UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB_SIZE)


def _masked() -> MaskedDiffusion:
    return MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)


def _model(kind: str, seed: int = 1) -> ComposedModel:
    """A tiny model with random weights: ``"softmax"`` and ``"plug_in"`` on
    uniform diffusion, ``"subs"`` on absorbing diffusion."""
    torch.manual_seed(0)
    backbone = Backbone(hidden_size=16, num_layers=1, num_heads=2)
    process: GenerativeProcess
    parameterization: Parameterization
    if kind == "subs":
        process, parameterization = _masked(), SUBSParameterization()
        objective: Any = MDLMObjective()
    elif kind == "softmax":
        process, parameterization = _uniform(), SoftmaxParameterization()
        objective = D3PMObjective()
    else:
        process, parameterization = _uniform(), PlugInParameterization()
        objective = ScoreEntropyObjective(score_from="log_score")
    model = ComposedModel(
        process=process,
        denoiser=TokenDenoiser(backbone, VOCAB_SIZE),
        parameterization=parameterization,
        objective=objective,
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.5 * torch.randn(parameter.shape, generator=generator))
    return model


def _record(model: ComposedModel) -> tuple[list[tuple[Tensor, DiffusionState]], Any]:
    seen: list[tuple[Tensor, DiffusionState]] = []

    def hook(module: nn.Module, inputs: tuple, output: Tensor) -> None:
        seen.append((output.detach().clone(), inputs[0]))

    return seen, model.denoiser.register_forward_hook(hook)


# --- The defaults: the previous step logic, written out ----------------------------


def _previous(
    model: ComposedModel,
    grid: LinearTimeGrid,
    shape: tuple[int, int],
    generator: torch.Generator,
    prompt: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """The sampler's loop before the options: the posterior mixture of the
    prediction in its dtype (schedule values from float64), drawn with
    ``sample_categorical``; the last step to ``s = 0``."""
    process = model.process
    assert isinstance(process, MaskedDiffusion | UniformDiffusion)
    times = grid.times(device=torch.device("cpu"))
    t64 = times.double()
    alpha = torch.cat([process.schedule.alpha(t64)[:-1], t64.new_ones(1)])
    rest = torch.cat([process.schedule.one_minus_alpha(t64)[:-1], t64.new_zeros(1)])
    batch = shape[0]
    model.eval()
    with torch.no_grad():
        x = process.sample_prior(shape, device=torch.device("cpu"), generator=generator)
        attention_mask = None
        if prompt is not None:
            ids, mask, attention_mask = prompt
            x = torch.where(mask, ids, x)
        log_pi = None
        for i in range(len(times) - 1):
            state = DiffusionState(
                x=x, t=times[i].expand(batch), attention_mask=attention_mask
            )
            log_probs = model.predict(state).log_probs
            assert log_probs is not None
            dtype = log_probs.dtype
            if log_pi is None:
                log_pi = process.prior_log_probs(
                    VOCAB_SIZE,
                    dtype=torch.float64 if dtype == torch.float64 else torch.float32,
                    device=x.device,
                )
            values = (
                alpha[i + 1],
                rest[i + 1],
                alpha[i],
                rest[i],
                rest[i] - rest[i + 1],
            )
            reverse = reverse_log_probs(
                log_probs, x, *(v.to(dtype).expand(batch) for v in values), log_pi
            )
            x = sample_categorical(reverse, generator=generator)
    return x


def _runner(
    form: str, sampler: InterpolatingAncestralSampler, model: ComposedModel
) -> Callable[..., SamplerOutput]:
    """``sampler.sample``, or the generic loop over its step form."""
    if form == "sampler":
        return sampler.sample_bound
    return StepSampler(sampler.scheduler_bound(model)).sample_bound


GRIDS = {
    "to-zero-4": LinearTimeGrid(4, t_end=0.0),
    "end-above-zero-3": LinearTimeGrid(3, t_end=0.1),
    "one-step": LinearTimeGrid(1, t_end=0.0),
}


@pytest.mark.parametrize("kind", ["softmax", "plug_in", "subs"])
@pytest.mark.parametrize("grid", sorted(GRIDS))
@pytest.mark.parametrize("shape", [(1, 1), (3, 7)])
@pytest.mark.parametrize("form", ["sampler", "step"])
def test_the_defaults_are_the_previous_step_logic(
    kind: str, grid: str, shape: tuple[int, int], form: str
) -> None:
    model = _model(kind)
    sampler = InterpolatingAncestralSampler(GRIDS[grid])
    expected_generator = torch.Generator().manual_seed(3)
    expected = _previous(model, GRIDS[grid], shape, expected_generator)
    generator = torch.Generator().manual_seed(3)
    run = _runner(form, sampler, model)
    out = run(model, batch_size=shape[0], seq_len=shape[1], generator=generator)
    assert torch.equal(out.tokens, expected)
    assert out.nfe == len(GRIDS[grid].times(device=torch.device("cpu"))) - 1
    assert torch.equal(generator.get_state(), expected_generator.get_state())


@pytest.mark.parametrize("form", ["sampler", "step"])
def test_the_defaults_with_a_prompt_and_padding(form: str) -> None:
    model = _model("subs")
    ids = torch.zeros(2, 6, dtype=torch.long)
    ids[:, :2] = torch.tensor([[1, 2], [3, 4]])
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[:, :2] = True
    mask[1, 5] = True  # padding, fixed with token 0
    attention_mask = torch.ones(2, 6, dtype=torch.bool)
    attention_mask[1, 5] = False
    grid = LinearTimeGrid(4, t_end=0.0)
    expected_generator = torch.Generator().manual_seed(5)
    expected = _previous(
        model, grid, (2, 6), expected_generator, (ids, mask, attention_mask)
    )
    sampler = InterpolatingAncestralSampler(grid)
    run = _runner(form, sampler, model)
    generator = torch.Generator().manual_seed(5)
    out = run(
        model,
        prompt_ids=ids,
        prompt_mask=mask,
        attention_mask=attention_mask,
        generator=generator,
    )
    assert torch.equal(out.tokens, expected)
    assert torch.equal(generator.get_state(), expected_generator.get_state())


# --- final_step: calls, times and the steps ----------------------------------------


# Every valid combination: "greedy" has no step form, and "stop" and
# "greedy" are refused under absorbing diffusion (both tested below).
CALLS = [
    (kind, final_step, form, times)
    for kind, final_step, times in [
        ("plug_in", "to_zero", MODEL_TIMES),
        ("plug_in", "stop", MODEL_TIMES),
        ("plug_in", "denoise", [*MODEL_TIMES, 0.25]),
        ("plug_in", "greedy", [*MODEL_TIMES, 0.25]),
        ("subs", "to_zero", MODEL_TIMES),
        ("subs", "denoise", [*MODEL_TIMES, 0.25]),
    ]
    for form in ("sampler", "step")
    if not (form == "step" and final_step == "greedy")
]


@pytest.mark.parametrize(("kind", "final_step", "form", "times"), CALLS)
def test_the_calls_and_their_times(
    kind: str, final_step: FinalStep, form: str, times: list[float]
) -> None:
    model = _model(kind)
    sampler = InterpolatingAncestralSampler(DYADIC, final_step=final_step)
    run = _runner(form, sampler, model)
    seen, handle = _record(model)
    out = run(
        model, batch_size=2, seq_len=5, generator=torch.Generator().manual_seed(0)
    )
    handle.remove()
    assert out.nfe == len(times)
    assert [state.t.tolist() for _, state in seen] == [[t, t] for t in times]


def _eq15(x: Tensor, xt: Tensor, alpha_t: float, alpha_s: float) -> Tensor:
    """UDLM eq. 15 in float64: ``p(x_s | x_t)`` from ``x`` (``[..., V]``)."""
    size = x.shape[-1]
    onehot = torch.nn.functional.one_hot(xt, size).to(F64)
    x_j = (x * onehot).sum(-1, keepdim=True)
    numerator = (
        size * alpha_t * onehot * x
        + (alpha_t / alpha_s - alpha_t) * onehot
        + (alpha_s - alpha_t) * x
        + (alpha_s - alpha_t) * (1 - alpha_s) / (size * alpha_s)
    )
    return numerator / (size * alpha_t * x_j + 1 - alpha_t)


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[Tensor]:
    """Record the log-probabilities of every draw and draw their argmax."""
    steps: list[Tensor] = []

    def draw(log_probs: Tensor, *, generator: torch.Generator | None = None) -> Tensor:
        steps.append(log_probs.detach().clone())
        return log_probs.argmax(-1)

    monkeypatch.setattr(interpolating_samplers, "sample_categorical", draw)
    monkeypatch.setattr(interpolating_samplers, "sample_exponential_race", draw)
    return steps


@pytest.mark.parametrize(
    ("final_step", "ends"),
    [
        ("to_zero", [0.8125, 0.625, 0.4375, 0.0]),
        ("stop", [0.8125, 0.625, 0.4375, 0.25]),
        ("denoise", [0.8125, 0.625, 0.4375, 0.25, 0.0]),
    ],
)
@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
def test_every_step_of_uniform_diffusion_is_udlm_eq15(
    monkeypatch: pytest.MonkeyPatch,
    final_step: FinalStep,
    ends: list[float],
    sampling_dtype: str | None,
) -> None:
    model = _model("plug_in")
    process = model.process
    assert isinstance(process, UniformDiffusion)
    steps = _capture(monkeypatch)
    seen, handle = _record(model)
    sampler = InterpolatingAncestralSampler(
        DYADIC, final_step=final_step, sampling_dtype=sampling_dtype
    )
    sampler.sample_bound(model, batch_size=2, seq_len=5)
    handle.remove()
    assert len(steps) == len(seen) == len(ends)
    # float32 predictions: the family's normalization tolerance 2 (V + 8) u32;
    # float64 steps of the same float32 prediction keep its rounding.
    tolerance = 2 * (VOCAB_SIZE + 8) * 2.0**-24
    for step, (raw, state), s in zip(steps, seen, ends, strict=True):
        assert step.dtype == (F64 if sampling_dtype == "float64" else torch.float32)
        t = float(state.t[0])
        alpha_t = float(process.schedule.alpha(torch.tensor([t], dtype=F64))[0])
        alpha_s = float(process.schedule.alpha(torch.tensor([s], dtype=F64))[0])
        expected = _eq15(raw.double().softmax(-1), state.x, alpha_t, alpha_s)
        assert float((step.double().exp() - expected).abs().max()) <= tolerance


def test_the_absorbing_denoise_step_draws_masked_positions_from_the_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The posterior of absorbing diffusion at s = 0 (MDLM): a masked position
    # is drawn from the prediction (SUBS: the softmax over the clean tokens),
    # an unmasked one keeps its token.
    model = _model("subs")
    steps = _capture(monkeypatch)
    seen, handle = _record(model)
    InterpolatingAncestralSampler(DYADIC, final_step="denoise").sample_bound(
        model, batch_size=2, seq_len=5
    )
    handle.remove()
    last, (raw, state) = steps[-1], seen[-1]
    assert float(state.t[0]) == 0.25
    clean = raw.double()[..., :MASK_ID].softmax(-1)
    prediction = torch.cat([clean, torch.zeros(*clean.shape[:-1], 1, dtype=F64)], -1)
    keep = torch.nn.functional.one_hot(state.x, VOCAB_SIZE).to(F64)
    masked = (state.x == MASK_ID)[..., None]
    expected = torch.where(masked, prediction, keep)
    assert (
        float((last.double().exp() - expected).abs().max())
        <= 2 * (VOCAB_SIZE + 8) * 2.0**-24
    )


@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
def test_greedy_takes_the_argmax_of_the_logits_at_the_last_call(
    sampling_dtype: str | None,
) -> None:
    model = _model("plug_in")
    seen, handle = _record(model)
    out = InterpolatingAncestralSampler(
        DYADIC, final_step="greedy", sampling_dtype=sampling_dtype
    ).sample_bound(
        model, batch_size=2, seq_len=5, generator=torch.Generator().manual_seed(2)
    )
    handle.remove()
    raw, state = seen[-1]
    assert float(state.t[0]) == 0.25
    assert torch.equal(out.tokens, raw.double().argmax(-1))


class _Ties(Denoiser):
    """Logits with ties: tokens 1 and 3 share the largest logit at every
    position (the argmax of ``x_theta`` with ties)."""

    def __init__(self) -> None:
        super().__init__()
        self.vocab_size = VOCAB_SIZE

    def forward(self, state: DiffusionState) -> Tensor:
        logits = torch.zeros(*state.x.shape, VOCAB_SIZE)
        logits[..., 1] = 2.0
        logits[..., 3] = 2.0
        return logits


def test_greedy_takes_the_lowest_id_among_tied_logits() -> None:
    model = ComposedModel(
        process=_uniform(),
        denoiser=_Ties(),
        parameterization=PlugInParameterization(),
        objective=ScoreEntropyObjective(score_from="log_score"),
    )
    out = InterpolatingAncestralSampler(DYADIC, final_step="greedy").sample_bound(
        model, batch_size=3, seq_len=4, generator=torch.Generator().manual_seed(0)
    )
    assert bool((out.tokens == 1).all())


# --- sampling_dtype ----------------------------------------------------------------


def _with_dtype(
    model: ComposedModel,
    final_step: FinalStep,
    dtype: torch.dtype,
    shape: tuple[int, int],
    generator: torch.Generator,
) -> Tensor:
    """The loop with a sampling dtype, written out: the prediction converted
    to ``dtype`` as the model returns it, the schedule's float64 values
    converted to it, the posterior mixture in it, an exponential race in it
    (one uniform of ``dtype`` per entry); for ``"denoise"`` a last step from
    ``t_end`` to 0, for ``"stop"`` none."""
    process = model.process
    assert isinstance(process, UniformDiffusion | MaskedDiffusion)
    times = DYADIC.times(device=torch.device("cpu"))
    t64 = times.double()
    alpha = process.schedule.alpha(t64)
    rest = process.schedule.one_minus_alpha(t64)
    if final_step != "stop":
        keep = slice(None) if final_step == "denoise" else slice(None, -1)
        alpha = torch.cat([alpha[keep], t64.new_ones(1)])
        rest = torch.cat([rest[keep], t64.new_zeros(1)])
    batch = shape[0]
    model.eval()
    with torch.no_grad():
        x = process.sample_prior(shape, device=torch.device("cpu"), generator=generator)
        log_pi = process.prior_log_probs(VOCAB_SIZE, dtype=dtype, device=x.device)
        for i in range(len(alpha) - 1):
            state = DiffusionState(x=x, t=times[i].expand(batch))
            log_probs = model.predict(state).log_probs
            assert log_probs is not None
            if log_probs.dtype != dtype:
                # Renormalized in the sampling dtype (normalized rows only).
                converted = log_probs.to(dtype)
                log_probs = converted - converted.logsumexp(-1, keepdim=True)
            values = (
                alpha[i + 1],
                rest[i + 1],
                alpha[i],
                rest[i],
                rest[i] - rest[i + 1],
            )
            reverse = reverse_log_probs(
                log_probs, x, *(v.to(dtype).expand(batch) for v in values), log_pi
            )
            x = sample_exponential_race(reverse, generator=generator)
    return x


# "stop" is refused under absorbing diffusion (tested below).
DTYPE_CASES = [
    (kind, final_step)
    for kind in ("plug_in", "subs")
    for final_step in ("to_zero", "stop", "denoise")
    if not (kind == "subs" and final_step == "stop")
]


@pytest.mark.parametrize("dtype", ["float32", "float64", torch.float64])
@pytest.mark.parametrize(("kind", "final_step"), DTYPE_CASES)
@pytest.mark.parametrize("form", ["sampler", "step"])
def test_a_sampling_dtype_computes_and_draws_in_it(
    dtype: str | torch.dtype, kind: str, final_step: FinalStep, form: str
) -> None:
    model = _model(kind)
    sampler = InterpolatingAncestralSampler(
        DYADIC, sampling_dtype=dtype, final_step=final_step
    )
    assert sampler.sampling_dtype == ("float32" if dtype == "float32" else "float64")
    torch_dtype = torch.float32 if dtype == "float32" else F64
    expected_generator = torch.Generator().manual_seed(4)
    expected = _with_dtype(model, final_step, torch_dtype, (2, 5), expected_generator)
    run = _runner(form, sampler, model)
    generator = torch.Generator().manual_seed(4)
    out = run(model, batch_size=2, seq_len=5, generator=generator)
    assert torch.equal(out.tokens, expected)
    assert torch.equal(generator.get_state(), expected_generator.get_state())


class _Off(Parameterization):
    """Log-probabilities of uniform diffusion off by ``shift`` from
    normalized, or NaN with ``shift`` NaN; logits as given."""

    provides = ("log_probs", "logits")

    def __init__(self, shift: float) -> None:
        super().__init__()
        self.shift = shift

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return Prediction(
            log_probs=raw.float().log_softmax(-1) + self.shift, logits=raw + self.shift
        )


def _off_model(shift: float) -> ComposedModel:
    return ComposedModel(
        process=_uniform(),
        denoiser=_Ties(),
        parameterization=_Off(shift),
        objective=D3PMObjective(),
    )


@pytest.mark.parametrize("dtype", [None, "float32", "float64"])
def test_a_prediction_off_its_own_precision_is_refused_in_every_dtype(
    dtype: str | None,
) -> None:
    # 1e-4 is far above the float32 tolerance (V + 8) 2^-23: the row is not
    # renormalized in float64 but refused, as in float32.
    sampler = InterpolatingAncestralSampler(DYADIC, sampling_dtype=dtype)
    with pytest.raises(ValueError, match="normalized"):
        sampler.sample_bound(_off_model(1e-4), batch_size=1, seq_len=3)


class _Float64Off(Parameterization):
    """Float64 log-probabilities of uniform diffusion off by ``shift`` from
    normalized."""

    provides = ("log_probs",)

    def __init__(self, shift: float) -> None:
        super().__init__()
        self.shift = shift

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return Prediction(log_probs=raw.double().log_softmax(-1) + self.shift)


class _SUBSFloat64OffWhereUnmasked(SUBSParameterization):
    """SUBS in float64, off by 1e-7 from normalized at the unmasked
    positions, where the step does not read the prediction."""

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        log_probs = super().forward(raw, state, process=process).log_probs
        assert log_probs is not None
        unmasked = (state.x != MASK_ID)[..., None]
        log_probs = log_probs.double()
        log_probs = log_probs - log_probs.logsumexp(-1, keepdim=True)
        return Prediction(log_probs=torch.where(unmasked, log_probs + 1e-7, log_probs))


class _InDtype(Parameterization):
    """Log-probabilities of uniform diffusion in ``dtype``, off by 0.5 from
    normalized (within bfloat16's ``(V + 8) eps``, far from float32's)."""

    provides = ("log_probs",)

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.dtype = dtype

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return Prediction(log_probs=(raw.float().log_softmax(-1) + 0.5).to(self.dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.long])
@pytest.mark.parametrize("sampling_dtype", ["float32", "float64"])
def test_a_prediction_outside_float32_and_float64_is_refused(
    dtype: torch.dtype, sampling_dtype: str
) -> None:
    # The reverse step's contract: float32 or float64 log-probabilities,
    # whatever the dtype the step is then computed in.
    model = ComposedModel(
        process=_uniform(),
        denoiser=_Ties(),
        parameterization=_InDtype(dtype),
        objective=D3PMObjective(),
    )
    sampler = InterpolatingAncestralSampler(DYADIC, sampling_dtype=sampling_dtype)
    match = (
        "log_probs must be torch.float32 or torch.float64 log-probabilities, "
        f"got {dtype}"
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        sampler.sample_bound(model, batch_size=1, seq_len=3)


def test_a_float64_row_off_its_own_precision_is_refused_in_float32() -> None:
    # 1e-7 lies between the float64 tolerance (V + 8) 2^-52 ~ 3e-15 and the
    # float32 one (V + 8) 2^-23 ~ 1.7e-6: the row is checked in float64,
    # before the conversion could hide the error.
    model = ComposedModel(
        process=_uniform(),
        denoiser=_Ties(),
        parameterization=_Float64Off(1e-7),
        objective=D3PMObjective(),
    )
    assert (VOCAB_SIZE + 8) * 2.0**-52 < 1e-7 < (VOCAB_SIZE + 8) * 2.0**-23
    sampler = InterpolatingAncestralSampler(DYADIC, sampling_dtype="float32")
    with pytest.raises(ValueError, match="normalized"):
        sampler.sample_bound(model, batch_size=1, seq_len=3)
    model.parameterization = _Float64Off(0.0)
    out = sampler.sample_bound(model, batch_size=1, seq_len=3)
    assert out.nfe == 4


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_rows_the_step_does_not_read_are_not_checked(dtype: str) -> None:
    model = _model("subs")
    model.parameterization = _SUBSFloat64OffWhereUnmasked()
    out = InterpolatingAncestralSampler(DYADIC, sampling_dtype=dtype).sample_bound(
        model, batch_size=2, seq_len=5, generator=torch.Generator().manual_seed(0)
    )
    assert not bool((out.tokens == MASK_ID).any())


def test_a_float32_row_within_its_precision_is_renormalized_in_float64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Off by 4 ulp of float32 at 1: accepted in float32, renormalized in
    # float64 (|logsumexp| of every float64 step within float64's tolerance).
    shift = 4 * 2.0**-24
    steps = _capture(monkeypatch)
    InterpolatingAncestralSampler(DYADIC, sampling_dtype="float64").sample_bound(
        _off_model(shift), batch_size=1, seq_len=3
    )
    assert len(steps) == 4
    for step in steps:
        assert step.dtype == F64
        assert float(step.logsumexp(-1).abs().max()) <= (VOCAB_SIZE + 8) * 2.0**-52


class _LastLogits(_Off):
    """Normalized log-probabilities; the logits of the fifth call (the extra
    call of ``"greedy"`` on ``DYADIC``) edited by ``edit``."""

    def __init__(self, edit: Callable[[Tensor], None]) -> None:
        super().__init__(0.0)
        self.edit = edit
        self.calls = 0

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        self.calls += 1
        prediction = super().forward(raw, state, process=process)
        if self.calls < 5:
            return prediction
        logits = raw.clone()
        self.edit(logits)
        return Prediction(log_probs=prediction.log_probs, logits=logits)


def _set(*items: tuple[tuple[int, ...], float]) -> Callable[[Tensor], None]:
    def edit(logits: Tensor) -> None:
        for index, value in items:
            logits[index] = value

    return edit


def _whole_row(value: float) -> Callable[[Tensor], None]:
    def edit(logits: Tensor) -> None:
        logits[0, 1] = value

    return edit


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (_set(((0, 1, 2), math.nan)), r"position \(0, 1\) hold NaN or \+inf"),
        (_set(((0, 1, 2), math.inf)), r"position \(0, 1\) hold NaN or \+inf"),
        (_whole_row(-math.inf), r"position \(0, 1\) have no finite value"),
    ],
)
def test_greedy_refuses_logits_without_a_finite_largest_value(
    edit: Callable[[Tensor], None], match: str
) -> None:
    model = _off_model(0.0)
    model.parameterization = _LastLogits(edit)
    sampler = InterpolatingAncestralSampler(DYADIC, final_step="greedy")
    with pytest.raises(ValueError, match=match):
        sampler.sample_bound(model, batch_size=1, seq_len=3)


def test_greedy_never_takes_a_token_at_minus_infinity() -> None:
    # _Ties gives tokens 1 and 3 the largest logit 2; with token 1 at -inf
    # the argmax is 3, and a row of -inf but one entry takes that entry.
    def edit(logits: Tensor) -> None:
        logits[..., 1] = -math.inf
        logits[0, 2] = -math.inf
        logits[0, 2, 4] = -5.0

    model = _off_model(0.0)
    model.parameterization = _LastLogits(edit)
    out = InterpolatingAncestralSampler(DYADIC, final_step="greedy").sample_bound(
        model, batch_size=2, seq_len=3, generator=torch.Generator().manual_seed(0)
    )
    expected = torch.full((2, 3), 3)
    expected[0, 2] = 4
    assert torch.equal(out.tokens, expected)


def test_greedy_takes_no_prompt_under_uniform_diffusion() -> None:
    # A prompt is taken under absorbing diffusion only, and "greedy" is
    # refused there: "greedy" never runs with a prompt.
    model = _model("plug_in")
    seen, handle = _record(model)
    with pytest.raises(IncompatibleComponentsError):
        InterpolatingAncestralSampler(DYADIC, final_step="greedy").sample_bound(
            model,
            prompt_ids=torch.zeros(1, 4, dtype=torch.long),
            prompt_mask=torch.tensor([[True, False, False, False]]),
        )
    handle.remove()
    assert not seen


# --- The final state ---------------------------------------------------------------


def test_stop_returns_the_last_drawn_state(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model("plug_in")
    steps = _capture(monkeypatch)
    seen, handle = _record(model)
    out = InterpolatingAncestralSampler(DYADIC, final_step="stop").sample_bound(
        model, batch_size=2, seq_len=5
    )
    handle.remove()
    assert len(steps) == len(seen) == 4
    assert torch.equal(out.tokens, steps[-1].argmax(-1))


@pytest.mark.parametrize("final_step", ["denoise", "greedy"])
def test_the_extra_call_sees_the_state_at_t_end(
    monkeypatch: pytest.MonkeyPatch, final_step: FinalStep
) -> None:
    model = _model("plug_in")
    steps = _capture(monkeypatch)
    seen, handle = _record(model)
    InterpolatingAncestralSampler(DYADIC, final_step=final_step).sample_bound(
        model, batch_size=2, seq_len=5
    )
    handle.remove()
    assert len(seen) == 5
    assert len(steps) == (5 if final_step == "denoise" else 4)
    _, last = seen[-1]
    assert last.t.tolist() == [0.25, 0.25]
    assert torch.equal(last.x, steps[3].argmax(-1))


@pytest.mark.parametrize("form", ["sampler", "step"])
def test_denoise_keeps_the_prompt_and_padding_and_the_unmasked_tokens(
    form: str,
) -> None:
    model = _model("subs")
    ids = torch.zeros(2, 6, dtype=torch.long)
    ids[:, :2] = torch.tensor([[1, 2], [3, 4]])
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[:, :2] = True
    mask[1, 5] = True  # padding, fixed with token 0
    attention_mask = torch.ones(2, 6, dtype=torch.bool)
    attention_mask[1, 5] = False
    seen, handle = _record(model)
    sampler = InterpolatingAncestralSampler(DYADIC, final_step="denoise")
    out = _runner(form, sampler, model)(
        model,
        prompt_ids=ids,
        prompt_mask=mask,
        attention_mask=attention_mask,
        generator=torch.Generator().manual_seed(1),
    )
    handle.remove()
    assert len(seen) == 5
    _, last = seen[-1]
    assert last.t.tolist() == [0.25, 0.25]
    assert bool((last.x == MASK_ID).any())  # the extra step has work to do
    assert last.attention_mask is not None
    assert torch.equal(last.attention_mask, attention_mask)
    assert torch.equal(last.x[mask], ids[mask])
    assert torch.equal(out.tokens[mask], ids[mask])
    # Every token unmasked at t_end, the prompt's included, is carried over.
    unmasked = last.x != MASK_ID
    assert bool((unmasked & ~mask).any())  # generated tokens among them
    assert torch.equal(out.tokens[unmasked], last.x[unmasked])
    assert not bool((out.tokens == MASK_ID).any())


# --- Refusals ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (
            lambda: InterpolatingAncestralSampler(
                DYADIC,
                final_step="argmax",  # ty: ignore[invalid-argument-type] - on purpose
            ),
            "final_step",
        ),
        (
            lambda: InterpolatingAncestralSampler(DYADIC, sampling_dtype=torch.float16),
            "sampling_dtype",
        ),
        (
            lambda: InterpolatingAncestralSampler(
                DYADIC,
                sampling_dtype="bfloat16",
            ),
            "sampling_dtype",
        ),
    ]
    + [
        (
            (
                lambda final_step=final_step: InterpolatingAncestralSampler(
                    LinearTimeGrid(4, t_end=0.0), final_step=final_step
                )
            ),
            "above 0",
        )
        for final_step in ("stop", "denoise", "greedy")
    ],
)
def test_the_constructor_refuses(build: Callable[[], Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build()


class _SUBSWithLogits(SUBSParameterization):
    """SUBS that also provides the network's logits, so that ``"greedy"``'s
    declarations hold under absorbing diffusion."""

    provides = ("log_probs", "logits")

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        prediction = super().forward(raw, state, process=process)
        return Prediction(log_probs=prediction.log_probs, logits=raw)


@pytest.mark.parametrize("final_step", ["stop", "greedy"])
@pytest.mark.parametrize("form", ["sampler", "step"])
def test_stop_and_greedy_refuse_an_absorbing_process(
    final_step: FinalStep, form: str
) -> None:
    model = _model("subs")
    model.parameterization = _SUBSWithLogits()
    sampler = InterpolatingAncestralSampler(DYADIC, final_step=final_step)
    seen, handle = _record(model)
    with pytest.raises(IncompatibleComponentsError, match=f"final_step '{final_step}'"):
        if form == "sampler":
            sampler.sample_bound(model, batch_size=1, seq_len=4)
        else:
            sampler.scheduler_bound(model)
    handle.remove()
    assert not seen


class _LogProbsOnly(Parameterization):
    """A parameterization of uniform diffusion without ``logits``."""

    provides = ("log_probs",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return Prediction(log_probs=raw.float().log_softmax(-1))


def test_greedy_refuses_a_parameterization_without_logits() -> None:
    model = ComposedModel(
        process=_uniform(),
        denoiser=_Ties(),
        parameterization=_LogProbsOnly(),
        objective=D3PMObjective(),
    )
    sampler = InterpolatingAncestralSampler(DYADIC, final_step="greedy")
    assert sampler.requires_prediction == ("log_probs", "logits")
    assert InterpolatingAncestralSampler(DYADIC).requires_prediction == ("log_probs",)
    with pytest.raises(IncompatibleComponentsError, match="logits"):
        sampler.sample_bound(model, batch_size=1, seq_len=4)


def test_greedy_has_no_step_form() -> None:
    model = _model("plug_in")
    sampler = InterpolatingAncestralSampler(DYADIC, final_step="greedy")
    with pytest.raises(ValueError, match="greedy"):
        sampler.scheduler_bound(model)


@pytest.mark.parametrize("final_step", ["stop", "denoise", "greedy"])
def test_the_discrete_time_bound_refuses_another_final_step(
    final_step: FinalStep,
) -> None:
    model = _model("plug_in")
    sampler = InterpolatingAncestralSampler(DYADIC, final_step=final_step)
    with pytest.raises(IncompatibleComponentsError, match="to_zero"):
        _discrete_time_nelbo(
            model,
            torch.zeros(1, 4, dtype=torch.long),
            sampler=sampler,
            num_replicates=1,
            generator=torch.Generator().manual_seed(0),
        )


@pytest.mark.parametrize("dtype", [None, "float32", "float64"])
def test_the_discrete_time_bound_takes_every_sampling_dtype(dtype: str | None) -> None:
    # The bound is derived for the chain's exact probabilities; the dtype of
    # the draws does not change that chain.
    model = _model("plug_in")
    x0 = torch.zeros(1, 4, dtype=torch.long)
    values = [
        _discrete_time_nelbo(
            model,
            x0,
            sampler=InterpolatingAncestralSampler(
                LinearTimeGrid(4, t_end=0.0), sampling_dtype=option
            ),
            num_replicates=1,
            generator=torch.Generator().manual_seed(0),
        ).value
        for option in (None, dtype)
    ]
    assert values[0] == values[1]
    assert math.isfinite(values[0])


# --- Configuration -----------------------------------------------------------------


def test_the_default_configuration_keeps_its_form() -> None:
    config = to_config(InterpolatingAncestralSampler(LinearTimeGrid(4, t_end=0.0)))
    assert set(config) == {"type", "time_grid"}
    rebuilt = from_config(config, kind=Sampler)
    assert isinstance(rebuilt, InterpolatingAncestralSampler)
    assert rebuilt.sampling_dtype is None
    assert rebuilt.final_step == "to_zero"


@pytest.mark.parametrize("final_step", ["to_zero", "stop", "denoise", "greedy"])
@pytest.mark.parametrize("dtype", [None, "float32", torch.float64])
def test_the_options_round_trip_through_the_configuration(
    final_step: FinalStep, dtype: str | torch.dtype | None
) -> None:
    sampler = InterpolatingAncestralSampler(
        DYADIC, sampling_dtype=dtype, final_step=final_step
    )
    config = to_config(sampler)
    if final_step != "to_zero":
        assert config["final_step"] == final_step
    if dtype is not None:
        assert config["sampling_dtype"] == (
            "float32" if dtype == "float32" else "float64"
        )
    rebuilt = from_config(config, kind=Sampler)
    assert isinstance(rebuilt, InterpolatingAncestralSampler)
    assert to_config(rebuilt) == config
    assert rebuilt.final_step == final_step
    assert rebuilt.requires_prediction == sampler.requires_prediction
