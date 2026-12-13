"""The remasking sampler (ReMDM).

With ``eta = 0`` and no loop it is ``MaskedAncestralSampler`` bit for bit;
the loop and the step form agree bit for bit; ``alpha`` never decreases along
the grid, across the loop's boundaries included; prompt positions never
change; every step is one call on the current state; the masked fraction
after each step is ``1 - alpha(s)``, held at ``1 - alpha_on`` in the loop;
the output follows a factorising target exactly with exact predictions; and
what cannot be honoured is refused before any draw or call. Frequencies are
compared within ``Z`` binomial standard errors, ``Z`` the two-sided normal
quantile at a family-wise level of ``1e-4`` with a Bonferroni correction
over the quantities tested.
"""

import itertools
import math
from typing import Any, cast

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.masked import argmax_unmask, remask_probability
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import (
    MaskedAncestralSampler,
    ReMDMSampler,
    ReMDMScheduler,
    StepOutput,
    StepSampler,
)
from dlmkit.samplers.remdm import _plan
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from tests.support.golden_models import golden_model
from tests.support.golden_samplers import recording_predict

F64 = torch.float64
FAMILY_WISE = 1e-4
LOOP: dict[str, Any] = {"t_on": 0.55, "t_off": 0.05, "alpha_on": 0.9}


def _z(tests: int) -> float:
    quantile = torch.tensor(1 - FAMILY_WISE / (2 * tests), dtype=F64)
    return float(torch.special.ndtri(quantile))


def _tiny_model() -> DiffusionLanguageModel:
    config = mdlm_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8,
        dropout=0.0,
    )  # fmt: skip
    torch.manual_seed(3)
    return DiffusionLanguageModel(config).eval()


class Marginals:
    """Predicts, at each masked position ``l``, the fixed distribution
    ``probs[l]`` over the clean tokens (the mask gets probability zero), and
    the current token at the other positions: the exact prediction for a
    target that factorizes over positions with those marginals. Records the
    states it is called on."""

    def __init__(self, probs: torch.Tensor, eps: float = 0.0) -> None:
        self.mask = probs.shape[-1]
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps), self.mask)
        self.representation = None
        self.parameterization = SUBSParameterization()
        self.probs = torch.cat([probs, torch.zeros(*probs.shape[:-1], 1)], -1)
        self.states: list[DiffusionState] = []

    def predict(self, state: DiffusionState) -> Prediction:
        self.states.append(state)
        x = state.x
        probs = self.probs.expand(x.shape[0], *self.probs.shape).clone()
        decoded = x != self.mask
        probs[decoded] = torch.nn.functional.one_hot(x[decoded], self.mask + 1).float()
        return Prediction(log_probs=probs.log())


def _uniform_marginals(length: int, vocab: int = 3) -> Marginals:
    return Marginals(torch.full((length, vocab), 1 / vocab))


def _run(sampler: Any, model: Any, form: str, **options: Any) -> Any:
    generator = torch.Generator().manual_seed(options.pop("seed", 0))
    if form == "loop":
        out = sampler.sample(model, generator=generator, **options)
    else:
        out = StepSampler(sampler.scheduler(model)).sample(
            model, generator=generator, **options
        )
    return out, generator


# --- Without remasking it is the masked ancestral sampler ---------------------------


@pytest.mark.parametrize("prompt", [False, True])
@pytest.mark.parametrize("top_p", [None, 0.7])
@pytest.mark.parametrize("final_step", ["reveal", "argmax"])
@pytest.mark.parametrize("sampling_dtype", [None, "float32", "float64"])
@pytest.mark.parametrize("sigma_schedule", ["max_capped", "rescaled"])
def test_eta_zero_is_the_masked_ancestral_sampler_bit_for_bit(
    sigma_schedule: str,
    sampling_dtype: str | None,
    final_step: str,
    top_p: float | None,
    prompt: bool,
) -> None:
    model = _tiny_model()
    grid = LinearTimeGrid(6)
    options: dict[str, Any] = (
        {"prompt_ids": torch.tensor([[3, 4], [5, 6]]), "seq_len": 8}
        if prompt
        else {"batch_size": 2, "seq_len": 8}
    )
    common: dict[str, Any] = {
        "top_p": top_p,
        "sampling_dtype": sampling_dtype,
        "final_step": final_step,
    }
    remdm, g_remdm = _run(
        ReMDMSampler(
            grid,
            eta=0.0,
            sigma_schedule=sigma_schedule,  # ty: ignore[invalid-argument-type] - one of the two
            **common,
        ),
        model,
        "loop",
        seed=4,
        **options,
    )
    masked, g_masked = _run(
        MaskedAncestralSampler(grid, **common), model, "loop", seed=4, **options
    )
    assert torch.equal(remdm.tokens, masked.tokens)
    assert remdm.nfe == masked.nfe
    assert torch.equal(g_remdm.get_state(), g_masked.get_state())


# --- The two forms ------------------------------------------------------------------


@pytest.mark.parametrize("prompt", [False, True])
@pytest.mark.parametrize("final_step", ["reveal", "argmax"])
@pytest.mark.parametrize("loop", [False, True])
def test_the_loop_and_the_step_form_agree_bit_for_bit(
    loop: bool, final_step: str, prompt: bool
) -> None:
    model = _tiny_model()
    sampler = ReMDMSampler(
        LinearTimeGrid(20),
        eta=0.5,
        sigma_schedule="rescaled",
        final_step=final_step,  # ty: ignore[invalid-argument-type] - one of the two
        **(LOOP if loop else {}),
    )
    options: dict[str, Any] = (
        {"prompt_ids": torch.tensor([[3, 4], [5, 6]]), "seq_len": 8}
        if prompt
        else {"batch_size": 2, "seq_len": 8}
    )
    loop_out, loop_generator = _run(sampler, model, "loop", seed=5, **options)
    step_out, step_generator = _run(sampler, model, "steps", seed=5, **options)
    assert torch.equal(loop_out.tokens, step_out.tokens)
    assert loop_out.nfe == step_out.nfe
    assert torch.equal(loop_generator.get_state(), step_generator.get_state())


def test_every_call_sees_the_state_the_previous_step_made() -> None:
    # Drive the step form by hand and compare every state the loop form's
    # model was called on: nothing is reused from an earlier call, also in
    # the loop, where remasking changes the state at constant alpha.
    model = _uniform_marginals(6)
    sampler = ReMDMSampler(
        LinearTimeGrid(30), eta=1.0, sigma_schedule="rescaled", **LOOP
    )
    out = sampler.sample(
        model, batch_size=4, seq_len=6, generator=torch.Generator().manual_seed(1)
    )
    recorded = model.states
    model.states = []
    scheduler = sampler.scheduler(model)
    scheduler.set_timesteps()
    generator = torch.Generator().manual_seed(1)
    x = model.process.sample_prior(
        (4, 6), device=torch.device("cpu"), generator=generator
    )
    manual = []
    for timestep in scheduler.timesteps:
        state = DiffusionState(x=x, t=timestep.expand(4))
        manual.append(state)
        log_probs = model.predict(state).log_probs
        assert log_probs is not None
        result = cast(
            StepOutput, scheduler.step(log_probs, timestep, x, generator=generator)
        )
        assert result.prev_sample is not None
        x = result.prev_sample
    assert len(recorded) == len(manual) == out.nfe == 30
    for loop_state, manual_state in zip(recorded, manual, strict=True):
        assert torch.equal(loop_state.x, manual_state.x)
        assert torch.equal(loop_state.t, manual_state.t)
    assert torch.equal(out.tokens, x)
    # Remasking did change the state inside the loop.
    assert any(
        not torch.equal(a.x, b.x) and bool(((a.x != 3) & (b.x == 3)).any())
        for a, b in itertools.pairwise(recorded)
    )


# --- The end of the run -------------------------------------------------------------


@pytest.mark.parametrize("prompt", [False, True])
@pytest.mark.parametrize("loop", [False, True])
def test_reveal_leaves_no_mask(loop: bool, prompt: bool) -> None:
    model = _tiny_model()
    sampler = ReMDMSampler(
        LinearTimeGrid(12), eta=1.0, sigma_schedule="rescaled", **(LOOP if loop else {})
    )
    options: dict[str, Any] = (
        {"prompt_ids": torch.tensor([[3, 4]] * 8), "seq_len": 16}
        if prompt
        else {"batch_size": 8, "seq_len": 16}
    )
    out, _ = _run(sampler, model, "loop", seed=6, **options)
    assert out.nfe == 12
    assert not bool((out.tokens == model.process.mask_token_id).any())


@pytest.mark.parametrize("loop", [False, True])
def test_argmax_fills_what_the_last_grid_step_left_masked(loop: bool) -> None:
    model = _tiny_model()
    sampler = ReMDMSampler(
        LinearTimeGrid(12),
        eta=1.0,
        sigma_schedule="rescaled",
        final_step="argmax",
        **(LOOP if loop else {}),
    )
    with recording_predict(model) as states:
        out = sampler.sample(
            model, batch_size=8, seq_len=16, generator=torch.Generator().manual_seed(7)
        )
    assert out.nfe == 13 == len(states)
    last = states[-1]
    mask = cast(MaskedDiffusion, model.process).mask_token_id
    log_probs = model.predict(last).log_probs
    assert log_probs is not None
    expected = argmax_unmask(log_probs, last.x, mask)
    assert torch.equal(out.tokens, expected)
    assert not bool(out.tokens.eq(mask).any())


# --- Prompts -------------------------------------------------------------------------


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("form", ["prefix", "middle"])
def test_fixed_positions_are_never_remasked(form: str, loop: bool) -> None:
    model = _uniform_marginals(8)
    sampler = ReMDMSampler(
        LinearTimeGrid(30), eta=1.0, sigma_schedule="rescaled", **(LOOP if loop else {})
    )
    if form == "prefix":
        fixed = torch.zeros(20, 8, dtype=torch.bool)
        fixed[:, :2] = True
        ids = torch.zeros(20, 8, dtype=torch.long)
        ids[:, :2] = torch.tensor([1, 2])
        options: dict[str, Any] = {"prompt_ids": ids[:, :2], "seq_len": 8}
    else:
        fixed = torch.zeros(20, 8, dtype=torch.bool)
        fixed[:, [2, 5]] = True
        ids = torch.zeros(20, 8, dtype=torch.long)
        ids[:, [2, 5]] = torch.tensor([1, 2])
        options = {"prompt_ids": ids, "prompt_mask": fixed}
    for form_ in ("loop", "steps"):
        model.states = []
        out, _ = _run(sampler, model, form_, seed=8, **options)
        for state in model.states:
            assert torch.equal(state.x[fixed], ids[fixed])
        assert torch.equal(out.tokens[fixed], ids[fixed])
        assert not bool((out.tokens == model.mask).any())


# --- The alpha path -----------------------------------------------------------------


@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
@pytest.mark.parametrize(
    "grid",
    [
        LinearTimeGrid(4),  # one coarse step inside the loop
        LinearTimeGrid(20, t_end=0.0),  # grid points at t_on and t_off
        LinearTimeGrid(1000, t_end=1e-5),
        LinearTimeGrid(7),
    ],
)
def test_alpha_never_decreases_along_the_grid_and_the_loop_holds_alpha_on(
    grid: LinearTimeGrid, sampling_dtype: str | None
) -> None:
    sampler = ReMDMSampler(
        grid, eta=0.3, sigma_schedule="rescaled", sampling_dtype=sampling_dtype, **LOOP
    )
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    plan = _plan(sampler, grid, schedule, torch.device("cpu"))
    alphas = plan.alphas
    assert bool((alphas[1:] >= alphas[:-1]).all())
    assert bool((plan.model_times[1:] <= plan.model_times[:-1]).all())
    held = alphas == torch.tensor(0.9, dtype=alphas.dtype)
    loop_steps = held[:-1] & held[1:]
    assert bool(loop_steps.any())
    # Only the loop's steps remask, each at the rescaled bound at alpha_on.
    expected = remask_probability(
        alphas[:-1], alphas[1:].clone().fill_(0.9), 0.3, "rescaled"
    )
    assert bool((plan.remask[~loop_steps] == 0).all())
    torch.testing.assert_close(plan.remask[loop_steps], expected[loop_steps])
    assert bool(((plan.unmask >= 0) & (plan.unmask <= 1)).all())
    assert plan.unmask[-1] == 1 and plan.remask[-1] == 0


def test_without_the_loop_alpha_is_the_schedule_at_the_grid_times() -> None:
    grid = LinearTimeGrid(9)
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    plan = _plan(ReMDMSampler(grid, eta=0.1), grid, schedule, torch.device("cpu"))
    times = grid.times(device=torch.device("cpu"))
    assert torch.equal(plan.alphas, schedule.alpha(times))
    assert torch.equal(plan.model_times, times)


# --- Refusals -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"eta": -0.1}, ValueError, "eta"),
        ({"eta": 1.5}, ValueError, "eta"),
        ({"eta": math.nan}, ValueError, "eta"),
        ({"eta": 0.1, "sigma_schedule": "confidence"}, ValueError, "sigma_schedule"),
        ({"eta": 0.1, "t_on": 0.5}, ValueError, "together"),
        (
            {"eta": 0.1, "t_on": 0.05, "t_off": 0.55, "alpha_on": 0.9},
            ValueError,
            "t_off",
        ),
        ({"eta": 0.1, "t_on": 1.0, "t_off": 0.05, "alpha_on": 0.9}, ValueError, "t_on"),
        (
            {"eta": 0.1, "t_on": 0.55, "t_off": 0.0, "alpha_on": 0.9},
            ValueError,
            "t_off",
        ),
        (
            {"eta": 0.1, "t_on": 0.55, "t_off": 0.05, "alpha_on": 1.0},
            ValueError,
            "alpha_on",
        ),
        ({"eta": 0.1, "top_p": 0.0}, ValueError, "top_p"),
        ({"eta": 0.1, "final_step": "last"}, ValueError, "final_step"),
        ({"eta": 0.1, "sampling_dtype": "float16"}, ValueError, "sampling_dtype"),
    ],
)
def test_invalid_options_are_refused(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        ReMDMSampler(LinearTimeGrid(20), **options)


@pytest.mark.parametrize(
    ("grid", "match"),
    [
        (LinearTimeGrid(2), "no step"),  # one step jumps over the whole loop
        (LinearTimeGrid(3), "no step"),  # no step lies inside [0.05, 0.55]
        (LinearTimeGrid(10, t_start=0.5), "start after t_on"),
        (LinearTimeGrid(10, t_end=0.06), "end before t_off"),
    ],
)
def test_a_grid_that_cannot_hold_the_loop_is_refused(
    grid: LinearTimeGrid, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ReMDMSampler(grid, eta=0.1, **LOOP)


def test_the_grid_rules_of_the_masked_sampler_apply() -> None:
    with pytest.raises(TypeError, match="TimeGrid"):
        ReMDMSampler(object(), eta=0.1)  # ty: ignore[invalid-argument-type] - on purpose
    with pytest.raises(ValueError, match="above 0"):
        ReMDMSampler(LinearTimeGrid(4, t_end=0.0), eta=0.1, final_step="argmax")


def test_a_loop_level_below_the_schedules_end_is_refused_before_any_call() -> None:
    model = Marginals(torch.full((4, 3), 1 / 3), eps=0.95)
    sampler = ReMDMSampler(LinearTimeGrid(20), eta=0.1, **LOOP)
    with pytest.raises(ValueError, match="alpha_on"):
        sampler.sample(model, batch_size=1, seq_len=4)
    with pytest.raises(ValueError, match="alpha_on"):
        sampler.scheduler(model)
    assert not model.states


class _Wavy(LogLinearInterpolatingSchedule):
    """A schedule whose alpha rises between some times."""

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return (1 - t + 0.2 * torch.sin(20 * t)).clamp(0, 0.999)


def test_a_schedule_whose_alpha_falls_along_the_grid_is_refused_before_any_call() -> (
    None
):
    model = _uniform_marginals(4)
    model.process = MaskedDiffusion(_Wavy(), model.mask)
    with pytest.raises(ValueError, match="must not decrease"):
        ReMDMSampler(LinearTimeGrid(10), eta=0.1).sample(model, batch_size=1, seq_len=4)
    with pytest.raises(ValueError, match="non-increasing"):
        ReMDMSampler(LinearTimeGrid(20), eta=0.1, **LOOP).sample(
            model, batch_size=1, seq_len=4
        )
    assert not model.states


def test_an_incompatible_model_is_refused_before_any_call(golden_case) -> None:
    model = golden_model(golden_case("uniform_transformer"))
    with recording_predict(model) as states, pytest.raises(IncompatibleComponentsError):
        ReMDMSampler(LinearTimeGrid(4), eta=0.1).sample(model, batch_size=1, seq_len=4)
    assert not states


# --- Configuration ------------------------------------------------------------------


@pytest.mark.parametrize("loop", [False, True])
def test_the_configuration_round_trips(loop: bool) -> None:
    sampler = ReMDMSampler(
        LinearTimeGrid(20),
        eta=0.02,
        sigma_schedule="rescaled",
        top_p=0.9,
        sampling_dtype=torch.float64,
        final_step="argmax",
        **(LOOP if loop else {}),
    )
    config = to_config(sampler)
    assert config["type"] == "remdm"
    assert config["eta"] == 0.02 and config["sampling_dtype"] == "float64"
    assert config["t_on"] == (0.55 if loop else None)
    rebuilt = from_config(config)
    assert isinstance(rebuilt, ReMDMSampler)
    model = _tiny_model()
    outputs = [
        s.sample(
            model, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(9)
        ).tokens
        for s in (sampler, rebuilt)
    ]
    assert torch.equal(outputs[0], outputs[1])
    assert isinstance(rebuilt.scheduler(model), ReMDMScheduler)


# --- Statistics ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sigma_schedule", "eta"), [("max_capped", 0.5), ("rescaled", 1.0)]
)
def test_the_masked_fraction_after_each_step_is_one_minus_alpha_s(
    sigma_schedule: str, eta: float
) -> None:
    rows, length = 100, 400
    model = Marginals(torch.tensor([[0.5, 0.3, 0.2]] * length))
    grid = LinearTimeGrid(8, t_end=0.0)
    sampler = ReMDMSampler(grid, eta=eta, sigma_schedule=sigma_schedule)  # ty: ignore[invalid-argument-type] - one of the two
    sampler.sample(
        model,
        batch_size=rows,
        seq_len=length,
        generator=torch.Generator().manual_seed(10),
    )
    alphas = model.process.schedule.alpha(grid.times(device=torch.device("cpu")))
    n = rows * length
    # The state at call i + 1 is the state after step i.
    steps = len(model.states) - 1
    z = _z(steps)
    for i in range(steps):
        p = 1 - float(alphas[i + 1])
        fraction = float((model.states[i + 1].x == model.mask).double().mean())
        assert abs(fraction - p) <= z * math.sqrt(p * (1 - p) / n), (i, fraction, p)
    # Remasking did happen: some decoded position was masked again.
    remasked = sum(
        int(((a.x != model.mask) & (b.x == model.mask)).sum())
        for a, b in itertools.pairwise(model.states)
    )
    assert remasked > 0


def test_the_loop_holds_the_masked_fraction() -> None:
    rows, length = 100, 400
    model = Marginals(torch.tensor([[0.5, 0.3, 0.2]] * length))
    grid = LinearTimeGrid(40, t_end=0.0)
    sampler = ReMDMSampler(
        grid, eta=0.5, sigma_schedule="rescaled", t_on=0.55, t_off=0.05, alpha_on=0.7
    )
    sampler.sample(
        model,
        batch_size=rows,
        seq_len=length,
        generator=torch.Generator().manual_seed(11),
    )
    plan = _plan(sampler, grid, model.process.schedule, torch.device("cpu"))
    held = plan.alphas == torch.tensor(0.7)
    # The states after a step that ends in the loop (from the second loop
    # state on, every state in the loop is one after a loop step).
    in_loop = [
        i for i in range(1, len(model.states)) if bool(held[i]) and bool(held[i - 1])
    ]
    assert len(in_loop) >= 10
    n = rows * length
    p = 0.3
    z = _z(len(in_loop))
    for i in in_loop:
        fraction = float((model.states[i].x == model.mask).double().mean())
        assert abs(fraction - p) <= z * math.sqrt(p * (1 - p) / n), (i, fraction)


@pytest.mark.parametrize("loop", [False, True])
def test_the_output_follows_a_factorising_target_exactly(loop: bool) -> None:
    probs = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8]])
    model = Marginals(probs)
    sampler = ReMDMSampler(
        LinearTimeGrid(20), eta=0.5, sigma_schedule="rescaled", **(LOOP if loop else {})
    )
    n = 20_000
    out = sampler.sample(
        model, batch_size=n, seq_len=3, generator=torch.Generator().manual_seed(12)
    )
    for outcome in itertools.product(range(3), repeat=3):
        p = float(probs[0, outcome[0]] * probs[1, outcome[1]] * probs[2, outcome[2]])
        frequency = float((out.tokens == torch.tensor(outcome)).all(-1).double().mean())
        # Five standard deviations of a frequency over n draws.
        assert abs(frequency - p) < 5 * math.sqrt(p * (1 - p) / n), (
            outcome,
            frequency,
            p,
        )


def test_remasked_tokens_are_drawn_again() -> None:
    model = _uniform_marginals(16)
    sampler = ReMDMSampler(
        LinearTimeGrid(40), eta=1.0, sigma_schedule="rescaled", **LOOP
    )
    out = sampler.sample(
        model, batch_size=32, seq_len=16, generator=torch.Generator().manual_seed(13)
    )
    # A position decoded with one token that ends with another one was
    # remasked and drawn again (a decoded token is never replaced directly).
    changed = torch.zeros_like(out.tokens, dtype=torch.bool)
    for state in model.states:
        decoded = state.x != model.mask
        changed |= decoded & (state.x != out.tokens)
    assert int(changed.sum()) > 0


# --- Review fixes -------------------------------------------------------------------


def test_a_loop_level_that_rounds_to_one_is_refused_before_any_call() -> None:
    # 0.99999999 rounds to 1 in float32: the loop's steps would start from
    # alpha = 1, where the reveal probability is 0 / 0.
    model = _uniform_marginals(4)
    sampler = ReMDMSampler(
        LinearTimeGrid(20), eta=0.5, t_on=0.55, t_off=0.05, alpha_on=0.99999999
    )
    with pytest.raises(ValueError, match="below 1"):
        sampler.sample(model, batch_size=1, seq_len=4)
    assert not model.states
    # In float64 the level stays below 1 and every planned probability is
    # finite.
    wide = ReMDMSampler(
        LinearTimeGrid(20),
        eta=0.5,
        t_on=0.55,
        t_off=0.05,
        alpha_on=0.99999999,
        sampling_dtype="float64",
    )
    plan = _plan(wide, wide.time_grid, model.process.schedule, torch.device("cpu"))
    assert bool(torch.isfinite(plan.unmask).all() and torch.isfinite(plan.remask).all())
    out = wide.sample(model, batch_size=2, seq_len=4, generator=torch.Generator())
    assert not bool((out.tokens == model.mask).any())


@pytest.mark.parametrize("final_step", ["reveal", "argmax"])
def test_only_reveal_follows_a_factorising_target(final_step: str) -> None:
    # One position, exact predictions, one grid step from t = 1 to 0.8: with
    # "reveal" the token is a draw from the target; with "argmax" the 80% of
    # rows still masked take the mode.
    model = Marginals(torch.tensor([[0.6, 0.3, 0.1]]))
    sampler = ReMDMSampler(
        LinearTimeGrid(1, t_end=0.8),
        eta=0.0,
        final_step=final_step,  # ty: ignore[invalid-argument-type] - one of the two
    )
    n = 20_000
    out = sampler.sample(
        model, batch_size=n, seq_len=1, generator=torch.Generator().manual_seed(14)
    )
    frequency = float((out.tokens == 0).double().mean())
    if final_step == "reveal":
        assert abs(frequency - 0.6) < 5 * math.sqrt(0.24 / n)
    else:
        expected = 0.2 * 0.6 + 0.8  # revealed by a draw, or the mode
        assert abs(frequency - expected) < 5 * math.sqrt(expected * (1 - expected) / n)


class _MaskPredicting(Marginals):
    """A prediction (as a plain softmax would give) with all its mass on the
    mask token at masked positions."""

    def predict(self, state: DiffusionState) -> Prediction:
        self.states.append(state)
        x = state.x
        probs = torch.zeros(*x.shape, self.mask + 1)
        probs[..., self.mask] = 1.0
        decoded = x != self.mask
        probs[decoded] = torch.nn.functional.one_hot(x[decoded], self.mask + 1).float()
        return Prediction(log_probs=probs.log())


def test_reveal_leaves_masks_where_the_prediction_draws_the_mask() -> None:
    model = _MaskPredicting(torch.full((4, 3), 1 / 3))
    out = ReMDMSampler(LinearTimeGrid(4), eta=0.5).sample(
        model, batch_size=2, seq_len=4, generator=torch.Generator()
    )
    assert bool((out.tokens == model.mask).all())


def test_padded_fixed_positions_are_never_remasked() -> None:
    model = _uniform_marginals(8)
    prompt = torch.tensor([[0, 0, 1], [2, 1, 2]])
    attention_mask = torch.tensor([[0, 0, 1], [1, 1, 1]])
    sampler = ReMDMSampler(
        LinearTimeGrid(30), eta=1.0, sigma_schedule="rescaled", **LOOP
    )
    for form in ("loop", "steps"):
        model.states = []
        out, _ = _run(
            sampler,
            model,
            form,
            seed=15,
            prompt_ids=prompt,
            attention_mask=attention_mask,
            seq_len=8,
        )
        for state in model.states:
            assert torch.equal(state.x[:, :3], prompt)
        assert torch.equal(out.tokens[:, :3], prompt)
        assert not bool((out.tokens == model.mask).any())


def test_the_step_form_declares_whether_it_edits_decoded_positions() -> None:
    model = _tiny_model()
    assert (
        ReMDMSampler(LinearTimeGrid(4), eta=0.5)
        .scheduler(model)
        .edits_decoded_positions
    )
    assert (
        not ReMDMSampler(LinearTimeGrid(4), eta=0.0)
        .scheduler(model)
        .edits_decoded_positions
    )
