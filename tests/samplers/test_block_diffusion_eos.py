"""``BlockDiffusionSampler(eos_token_id=..., pad_token_id=...)``: rows end at
the end-of-sequence rule over the committed positions (generated positions
that do not hold the mask token), checked after each reveal step; ended rows
are not frozen, and the loop exits once every row has ended.

Premise of every equivalence below: each model call is deterministic for
its input state and changes no observable state other than the generator
(the models here are small random networks and stand-ins on the CPU, called
twice on equal states). Under it, the run with the rule is the run without
it up to the exit, so the tokens up to each row's end and the lengths are
those of the run without the rule cut afterwards with ``eos_end``, bit for
bit, and ``nfe`` is at most the unstopped run's.

Not promised, and not asserted: that a cached and an uncached run stop at
the same time, nor that a batch gives the results of its rows run one by
one.
"""

import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional import eos_end
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import (
    BlockDiffusionSampler,
    Sampler,
    SamplerOutput,
    StepSampler,
    default_sampler,
)
from dlmkit.samplers.block_diffusion import BlockDiffusionScheduler, _Run
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

V = 16
MASK = 15  # the mask token of the tiny BD3-LM below
PAD = 0
INF = float("inf")


def _model(block: int = 4) -> DiffusionLanguageModel:
    config = bd3lm_config(
        block_size=block,
        vocab_size=V,
        hidden_size=16,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    model = DiffusionLanguageModel(config).eval()
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.2)
    assert model.process.mask_token_id == MASK
    return model


class Biased:
    """Wraps ``model.predict`` with a fixed shift of the EOS ids'
    log-probabilities, per row (renormalised; ``-inf`` never draws them,
    a large shift draws them almost surely), so that early exits happen on
    a small random model. A deterministic function of the state. Records,
    for each call, the state's tokens, the generator's state when the call
    is made, ``commit_until`` and the cache's length before the call."""

    def __init__(
        self,
        model: DiffusionLanguageModel,
        shift: list[float],
        eos: int | list[int],
        generator: torch.Generator,
    ) -> None:
        self.model = model
        self.shift = torch.tensor(shift)
        self.ids = [eos] if isinstance(eos, int) else list(eos)
        self.generator = generator
        self.original = model.predict
        self.calls: list[dict[str, Any]] = []
        model.__dict__["predict"] = self._predict

    def close(self) -> None:
        del self.model.__dict__["predict"]

    def _predict(self, state: DiffusionState, **options: Any) -> Prediction:
        cache = options.get("cache")
        before = None
        if cache is not None:
            lengths = {layer.get_seq_length() for layer in cache.layers}
            before = lengths.pop() if lengths else 0
        self.calls.append(
            {
                "x": state.x.clone(),
                "generator": self.generator.get_state(),
                "commit_until": options.get("commit_until"),
                "cache": before,
            }
        )
        prediction = self.original(state, **options)
        log_probs = cast(Tensor, prediction.log_probs).clone()
        shift = self.shift.to(log_probs)[:, None, None]
        log_probs[..., self.ids] = log_probs[..., self.ids] + shift
        return Prediction(log_probs=log_probs.log_softmax(-1))


def _sampler(setting: str, **options: Any) -> BlockDiffusionSampler:
    """The sampler of a setting: either reveal mode, first hitting with
    nucleus filtering, or first hitting with float32 draws."""
    if setting == "ancestral":
        return BlockDiffusionSampler(
            4, reveal="ancestral", time_grid=LinearTimeGrid(3), **options
        )
    if setting == "top_p":
        return BlockDiffusionSampler(4, top_p=0.9, **options)
    if setting == "float32":
        return BlockDiffusionSampler(4, sampling_dtype="float32", **options)
    return BlockDiffusionSampler(4, **options)


SETTINGS = ["first_hitting", "ancestral", "top_p", "float32"]


def _rule(eos: int | list[int]) -> dict[str, Any]:
    return {"eos_token_id": eos, "pad_token_id": PAD}


def _run(
    model: DiffusionLanguageModel,
    sampler: BlockDiffusionSampler,
    form: str,
    shift: list[float],
    eos: int | list[int],
    seed: int,
    **canvas: Any,
) -> tuple[SamplerOutput, Biased, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    biased = Biased(model, shift, eos, generator)
    try:
        if form == "loop":
            out = sampler.sample(model, generator=generator, **canvas)
        else:
            loop = StepSampler(sampler.scheduler(model))
            out = loop.sample(model, generator=generator, **canvas)
    finally:
        biased.close()
    return out, biased, generator.get_state()


def _free(tokens: Tensor, prompt: int) -> Tensor:
    free = torch.ones_like(tokens, dtype=torch.bool)
    free[:, :prompt] = False
    return free


CANVASES: dict[str, tuple[dict[str, Any], int]] = {
    "no_prompt": ({"batch_size": 3, "seq_len": 16}, 0),
    # The prompt ends inside the second block, and holds the EOS id 3, which
    # is not counted.
    "prompt": (
        {"prompt_ids": torch.tensor([[1, 3, 2, 4, 5]] * 3), "seq_len": 16},
        5,
    ),
}
# Per row, the shift of the EOS ids' log-probabilities.
SHIFTS = {
    # EOS at the first generated position (almost surely), a plain row, and
    # a row that favours EOS: the rows end at different times.
    "mixed": [20.0, 0.0, 2.0],
    "all_favour": [2.0, 2.0, 2.0],
    # The second row never ends: the whole plan runs.
    "one_never": [2.0, -INF, 0.0],
}
EOS_IDS: dict[str, int | list[int]] = {"one": 3, "several": [3, 9]}
SEEDS = range(4)


def _check_equivalence(
    stopped: SamplerOutput,
    stopped_calls: Biased,
    full: SamplerOutput,
    full_calls: Biased,
    eos: int | list[int],
    prompt: int,
) -> None:
    """The stopped run against the unstopped one cut with ``eos_end``."""
    assert full.lengths is None
    free = _free(full.tokens, prompt)
    ended, lengths = eos_end(full.tokens, free & (full.tokens != MASK), free, eos)
    assert stopped.lengths is not None
    assert stopped.lengths.dtype == torch.long
    assert torch.equal(stopped.lengths, lengths)
    for row, end in enumerate(lengths.tolist()):
        assert torch.equal(stopped.tokens[row, :end], full.tokens[row, :end])
        assert bool((stopped.tokens[row, end:] == PAD).all())
    assert stopped.nfe is not None and full.nfe is not None
    assert stopped.nfe <= full.nfe
    assert stopped.nfe == len(stopped_calls.calls)
    if not bool(ended.all()):
        assert stopped.nfe == full.nfe
    # The calls of the stopped run are the first calls of the unstopped one:
    # the same states, and the generator in the same state at each (the
    # check drew nothing).
    for mine, theirs in zip(stopped_calls.calls, full_calls.calls, strict=False):
        assert torch.equal(mine["x"], theirs["x"])
        assert torch.equal(mine["generator"], theirs["generator"])
        assert mine["commit_until"] == theirs["commit_until"]
        assert mine["cache"] == theirs["cache"]
    # Neither leaves a mask before a row's end, so neither reports any.
    assert stopped.num_masked is None and full.num_masked is None
    assert not bool(((stopped.tokens == MASK) & free).any())


@pytest.mark.parametrize("eos", list(EOS_IDS))
@pytest.mark.parametrize("canvas", list(CANVASES))
@pytest.mark.parametrize("reveal", SETTINGS)
@pytest.mark.parametrize("form", ["loop", "steps"])
def test_the_rule_cuts_the_run_without_it_bit_for_bit(
    form: str, reveal: str, canvas: str, eos: str
) -> None:
    model = _model()
    options, prompt = CANVASES[canvas]
    eos_id = EOS_IDS[eos]
    early = 0
    for label, shift in SHIFTS.items():
        for seed in SEEDS:
            full, full_calls, full_state = _run(
                model, _sampler(reveal), form, shift, eos_id, seed, **options
            )
            stopped, stopped_calls, stopped_state = _run(
                model,
                _sampler(reveal, **_rule(eos_id)),
                form,
                shift,
                eos_id,
                seed,
                **options,
            )
            _check_equivalence(stopped, stopped_calls, full, full_calls, eos_id, prompt)
            assert stopped.lengths is not None and full.nfe is not None
            if label == "mixed":
                # EOS at the first generated position.
                assert int(stopped.lengths[0]) == prompt + 1
            if label == "one_never":
                assert int(stopped.lengths[1]) == 16
                # No early exit: the generator ends where the unstopped
                # run's does.
                assert torch.equal(stopped_state, full_state)
            if cast(int, stopped.nfe) < full.nfe:
                early += 1
    # Some runs exit early, so that the comparison is not vacuous.
    assert early > 0


@pytest.mark.parametrize("eos", list(EOS_IDS))
@pytest.mark.parametrize("canvas", list(CANVASES))
@pytest.mark.parametrize("reveal", SETTINGS)
def test_the_loop_and_the_step_form_agree_bit_for_bit(
    reveal: str, canvas: str, eos: str
) -> None:
    model = _model()
    options, _ = CANVASES[canvas]
    eos_id = EOS_IDS[eos]
    sampler = _sampler(reveal, **_rule(eos_id))
    for shift in SHIFTS.values():
        for seed in SEEDS:
            loop, loop_calls, loop_state = _run(
                model, sampler, "loop", shift, eos_id, seed, **options
            )
            steps, step_calls, step_state = _run(
                model, sampler, "steps", shift, eos_id, seed, **options
            )
            assert torch.equal(loop.tokens, steps.tokens)
            assert loop.lengths is not None and steps.lengths is not None
            assert torch.equal(loop.lengths, steps.lengths)
            assert loop.nfe == steps.nfe
            assert loop.num_masked is None and steps.num_masked is None
            assert torch.equal(loop_state, step_state)
            assert len(loop_calls.calls) == len(step_calls.calls)


@pytest.mark.parametrize("canvas", list(CANVASES))
@pytest.mark.parametrize("reveal", SETTINGS)
def test_with_the_cache_the_rule_cuts_the_cached_run_without_it(
    reveal: str, canvas: str
) -> None:
    # Compared with the cached run without the rule only: a cached and an
    # uncached run may differ at a near tie, and so stop at other times.
    model = _model()
    options, prompt = CANVASES[canvas]
    early = 0
    for eos_id in EOS_IDS.values():
        for shift in SHIFTS.values():
            for seed in SEEDS:
                full, full_calls, _ = _run(
                    model,
                    _sampler(reveal, use_cache=True),
                    "loop",
                    shift,
                    eos_id,
                    seed,
                    **options,
                )
                stopped, stopped_calls, _ = _run(
                    model,
                    _sampler(reveal, use_cache=True, **_rule(eos_id)),
                    "loop",
                    shift,
                    eos_id,
                    seed,
                    **options,
                )
                # The same calls up to the exit, with the same commit_until
                # and cache lengths: nothing written to the cache is written
                # again, and no call is made after every row has ended.
                _check_equivalence(
                    stopped, stopped_calls, full, full_calls, eos_id, prompt
                )
                assert all(call["cache"] is not None for call in stopped_calls.calls)
                if cast(int, stopped.nfe) < cast(int, full.nfe):
                    early += 1
    assert early > 0


def _snapshot(
    run: _Run, x: Tensor, generator: torch.Generator, scheduler: Any
) -> dict[str, Any]:
    """Everything a reading of the rule could change: the supplied and the
    global generators, the run (its mask probabilities, free positions and
    plan), the state read, and the step form's counters and times."""
    snapshot: dict[str, Any] = {
        "generator": generator.get_state(),
        "global": torch.get_rng_state(),
        "mask_prob": None if run.mask_prob is None else run.mask_prob.clone(),
        "free": run.free.clone(),
        "plan": list(run.plan),
        "x": x.clone(),
    }
    if scheduler is not None:
        snapshot["index"] = scheduler._index
        snapshot["prepared"] = scheduler._prepared
        snapshot["timesteps"] = scheduler.timesteps.clone()
        snapshot["run"] = scheduler._run
    return snapshot


def _same(before: dict[str, Any], after: dict[str, Any]) -> None:
    assert before.keys() == after.keys()
    for key, value in before.items():
        if isinstance(value, Tensor):
            assert torch.equal(value, after[key]), key
        elif key == "run":
            assert value is after[key]
        else:
            assert value == after[key], key


class Probe:
    """Wraps ``_Run.step`` and ``_Run.row_ends`` (both forms go through
    them): records the generator's state after each reveal, and snapshots
    everything before and after each reading of the rule."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, generator: torch.Generator
    ) -> None:
        self.generator = generator
        self.scheduler: BlockDiffusionScheduler | None = None
        self.after_reveal: list[Tensor] = []
        self.readings: list[tuple[dict[str, Any], dict[str, Any], Tensor]] = []
        step, row_ends = _Run.step, _Run.row_ends
        probe = self

        def recording_step(run: _Run, *args: Any, **kwargs: Any) -> Tensor:
            x = step(run, *args, **kwargs)
            probe.after_reveal.append(probe.generator.get_state())
            return x

        def checked_row_ends(run: _Run, x: Tensor, eos: Any) -> tuple[Tensor, Tensor]:
            before = _snapshot(run, x, probe.generator, probe.scheduler)
            ended, lengths = row_ends(run, x, eos)
            after = _snapshot(run, x, probe.generator, probe.scheduler)
            probe.readings.append((before, after, ended.clone()))
            return ended, lengths

        monkeypatch.setattr(_Run, "step", recording_step)
        monkeypatch.setattr(_Run, "row_ends", checked_row_ends)


@pytest.mark.parametrize("canvas", list(CANVASES))
@pytest.mark.parametrize("reveal", SETTINGS)
@pytest.mark.parametrize("form", ["loop", "steps"])
def test_reading_the_rule_changes_nothing_and_draws_nothing(
    form: str, reveal: str, canvas: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Snapshots around every reading, the one that causes the exit
    # included: the supplied generator, torch's global generator, the run
    # and (step form) the scheduler's counters are unchanged by it. And the
    # generator at the exit is where the unstopped run's is after the same
    # reveal, so nothing was drawn between the last reveal and the exit.
    model = _model()
    options, _ = CANVASES[canvas]
    early = 0
    for shift in SHIFTS.values():
        for seed in SEEDS:
            generator = torch.Generator().manual_seed(seed)
            full_probe = Probe(monkeypatch, generator)
            biased = Biased(model, shift, 3, generator)
            try:
                sampler = _sampler(reveal)
                if form == "loop":
                    full = sampler.sample(model, generator=generator, **options)
                else:
                    scheduler = sampler.scheduler(model)
                    full = StepSampler(scheduler).sample(
                        model, generator=generator, **options
                    )
            finally:
                biased.close()
            monkeypatch.undo()
            assert full_probe.readings == []

            generator = torch.Generator().manual_seed(seed)
            probe = Probe(monkeypatch, generator)
            biased = Biased(model, shift, 3, generator)
            torch.manual_seed(seed)
            try:
                sampler = _sampler(reveal, **_rule(3))
                if form == "loop":
                    out = sampler.sample(model, generator=generator, **options)
                else:
                    probe.scheduler = sampler.scheduler(model)
                    out = StepSampler(probe.scheduler).sample(
                        model, generator=generator, **options
                    )
            finally:
                biased.close()
            monkeypatch.undo()
            nfe = cast(int, out.nfe)
            # One reading after each reveal, the last one deciding the exit.
            assert len(probe.readings) == len(probe.after_reveal) == nfe
            for before, after, _ in probe.readings:
                _same(before, after)
            if nfe < cast(int, full.nfe):
                early += 1
                assert bool(probe.readings[-1][2].all())
            assert all(not bool(ended.all()) for _, _, ended in probe.readings[:-1])
            # The generator at the exit is the unstopped run's after the
            # same reveal.
            assert torch.equal(generator.get_state(), full_probe.after_reveal[nfe - 1])
            for mine, theirs in zip(
                probe.after_reveal, full_probe.after_reveal, strict=False
            ):
                assert torch.equal(mine, theirs)
    assert early > 0


# --- a stand-in that writes EOS at fixed positions ------------------------------------


class _Network(nn.Module):
    capabilities = ("attention_structure", "position_ids", "positionwise_time")


class Table:
    """Predicts, at every position, its token in ``table`` with probability
    1; with blocks of one position, first hitting reveals the positions in
    order, one per call."""

    def __init__(self, table: Tensor) -> None:
        self.table = table
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.representation = None
        self.parameterization = SUBSParameterization()
        self.network = _Network()
        self.objective = BlockDiffusionObjective(1)
        self.calls = 0
        self.states: list[Tensor] = []

    def predict(self, state: DiffusionState) -> Prediction:
        self.calls += 1
        self.states.append(state.x.clone())
        n = state.x.shape[1]
        probs = torch.nn.functional.one_hot(self.table[:, :n], V).double()
        return Prediction(log_probs=probs.log().float())


EOS = 3


def test_the_loop_exits_after_the_call_that_ends_the_last_row() -> None:
    table = torch.tensor([[1, 2, EOS, 4, 5, 6, 7, 8], [2, 1, 4, 5, EOS, EOS, 1, 2]])
    sampler = BlockDiffusionSampler(1, eos_token_id=EOS, pad_token_id=PAD)
    for form in ("loop", "steps"):
        model = Table(table)
        out = (
            sampler.sample(model, batch_size=2, seq_len=8, generator=torch.Generator())
            if form == "loop"
            else StepSampler(sampler.scheduler(model)).sample(
                model, batch_size=2, seq_len=8, generator=torch.Generator()
            )
        )
        # Row 0 ends at the third call, row 1 at the fifth: five calls of
        # eight.
        assert out.nfe == model.calls == 5
        assert out.lengths is not None and out.lengths.tolist() == [3, 5]
        assert out.tokens.tolist() == [
            [1, 2, EOS, PAD, PAD, PAD, PAD, PAD],
            [2, 1, 4, 5, EOS, PAD, PAD, PAD],
        ]
    # A row without EOS runs the whole plan.
    model = Table(torch.tensor([[1, 2, EOS, 4], [2, 1, 4, 5]]))
    out = sampler.sample(model, batch_size=2, seq_len=4, generator=torch.Generator())
    assert out.nfe == model.calls == 4
    assert out.lengths is not None and out.lengths.tolist() == [3, 4]
    assert out.tokens.tolist() == [[1, 2, EOS, PAD], [2, 1, 4, 5]]


def test_the_rule_reads_committed_positions_only() -> None:
    # An EOS revealed while a position before it is still masked does not
    # end the row: with one block of four, first hitting reveals in a drawn
    # order, and the row ends once every position before the EOS is
    # revealed.
    sampler = BlockDiffusionSampler(4, eos_token_id=EOS, pad_token_id=PAD)
    eos_first = 0
    for seed in range(8):
        model = Table(torch.tensor([[1, 2, EOS, 4]]))
        model.objective = BlockDiffusionObjective(4)
        out = sampler.sample(
            model,
            batch_size=1,
            seq_len=4,
            generator=torch.Generator().manual_seed(seed),
        )
        assert out.lengths is not None and out.lengths.tolist() == [3]
        # The exit follows the call whose reveal leaves no mask among the
        # first three positions: every call's input state had one.
        assert out.nfe == len(model.states)
        assert all(bool((x[0, :3] == MASK).any()) for x in model.states)
        eos_first += any(
            int(x[0, 2]) == EOS and bool((x[0, :2] == MASK).any()) for x in model.states
        )
    # Some runs revealed the EOS before a position before it.
    assert eos_first > 0


# --- refusals -------------------------------------------------------------------------


def test_the_options_are_checked_when_built() -> None:
    with pytest.raises(ValueError, match="pad_token_id"):
        BlockDiffusionSampler(4, eos_token_id=3)
    with pytest.raises(TypeError, match="eos_token_id"):
        BlockDiffusionSampler(4, eos_token_id=cast(Any, "3"), pad_token_id=PAD)
    with pytest.raises(TypeError, match="eos_token_id"):
        BlockDiffusionSampler(4, eos_token_id=cast(Any, True), pad_token_id=PAD)
    with pytest.raises(ValueError, match="eos_token_id"):
        BlockDiffusionSampler(4, eos_token_id=[], pad_token_id=PAD)
    with pytest.raises(ValueError, match="eos_token_id"):
        BlockDiffusionSampler(4, eos_token_id=-1, pad_token_id=PAD)
    with pytest.raises(TypeError, match="pad_token_id"):
        BlockDiffusionSampler(4, eos_token_id=3, pad_token_id=cast(Any, 1.0))
    with pytest.raises(ValueError, match="pad_token_id"):
        BlockDiffusionSampler(4, eos_token_id=3, pad_token_id=-1)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"eos_token_id": MASK, "pad_token_id": PAD}, "mask token"),
        ({"eos_token_id": [3, MASK], "pad_token_id": PAD}, "mask token"),
        ({"eos_token_id": 3, "pad_token_id": MASK}, "mask token"),
    ],
    ids=["eos-is-mask", "one-eos-is-mask", "pad-is-mask"],
)
@pytest.mark.parametrize("form", ["loop", "steps"])
def test_ids_equal_to_the_mask_token_are_refused_before_any_call(
    form: str, options: dict[str, Any], match: str
) -> None:
    model = _model()
    sampler = BlockDiffusionSampler(4, **options)
    biased = Biased(model, [0.0, 0.0], 3, torch.Generator())
    try:
        with pytest.raises(ValueError, match=match):
            if form == "loop":
                sampler.sample(model, batch_size=2, seq_len=8)
            else:
                StepSampler(sampler.scheduler(model)).sample(
                    model, batch_size=2, seq_len=8
                )
    finally:
        biased.close()
    assert not biased.calls


@pytest.mark.parametrize("form", ["loop", "steps"])
def test_a_fixed_position_after_a_generated_one_is_refused(form: str) -> None:
    # Within the first free block, which the sampler takes without the rule;
    # with the rule, cutting at the end would drop the fixed position.
    model = _model()
    ids = torch.tensor([[1, 2, 0, 4, 0, 0, 0, 0]] * 2)
    mask = torch.tensor([[True, True, False, True] + [False] * 4] * 2)
    sampler = BlockDiffusionSampler(4, **_rule(3))
    biased = Biased(model, [0.0, 0.0], 3, torch.Generator())
    try:
        with pytest.raises(ValueError, match="after"):
            if form == "loop":
                sampler.sample(model, prompt_ids=ids, prompt_mask=mask)
            else:
                StepSampler(sampler.scheduler(model)).sample(
                    model, prompt_ids=ids, prompt_mask=mask
                )
    finally:
        biased.close()
    assert not biased.calls
    BlockDiffusionSampler(4).sample(model, prompt_ids=ids, prompt_mask=mask)


def test_the_step_form_is_refused_with_the_cache() -> None:
    model = _model()
    with pytest.raises(ValueError, match="use_cache"):
        BlockDiffusionSampler(4, use_cache=True, **_rule(3)).scheduler(model)


def test_padding_is_still_refused() -> None:
    model = _model()
    with pytest.raises(IncompatibleComponentsError, match="padding"):
        BlockDiffusionSampler(4, **_rule(3)).sample(
            model,
            prompt_ids=torch.tensor([[0, 1, 2, 4], [1, 2, 4, 5]]),
            attention_mask=torch.tensor([[False, True, True, True], [True] * 4]),
            seq_len=8,
        )


# --- declarations and the saved configuration ----------------------------------------


def test_the_declarations_follow_the_options() -> None:
    model = _model()
    plain = BlockDiffusionSampler(4)
    assert plain.variable_length is False
    assert plain.eos_token_id is None and plain.pad_token_id is None
    scheduler = plain.scheduler(model)
    assert scheduler.eos_token_id is None and scheduler.pad_token_id is None
    assert StepSampler(scheduler).variable_length is False
    ending = BlockDiffusionSampler(4, eos_token_id=[3, 9], pad_token_id=PAD)
    assert ending.variable_length is True
    assert ending.eos_token_id == [3, 9] and ending.pad_token_id == PAD
    scheduler = ending.scheduler(model)
    assert scheduler.eos_token_id == [3, 9] and scheduler.pad_token_id == PAD
    assert StepSampler(scheduler).variable_length is True
    # A padding id alone sets no rule.
    assert BlockDiffusionSampler(4, pad_token_id=PAD).variable_length is False


def test_a_configuration_without_the_options_is_unchanged() -> None:
    # The configuration written before the options existed, byte for byte.
    expected = (
        '{"type": "block_diffusion", "block_size": 4, "reveal": "first_hitting", '
        '"time_grid": null, "top_p": null, "sampling_dtype": "float64"}'
    )
    assert json.dumps(to_config(BlockDiffusionSampler(4))) == expected
    rebuilt = cast(
        BlockDiffusionSampler, from_config(json.loads(expected), kind=Sampler)
    )
    assert rebuilt.eos_token_id is None and rebuilt.pad_token_id is None
    assert rebuilt.variable_length is False


@pytest.mark.parametrize("eos", [3, [3, 9]])
def test_the_options_are_saved_with_the_model(
    eos: int | list[int], tmp_path: Path
) -> None:
    sampler = BlockDiffusionSampler(4, eos_token_id=eos, pad_token_id=PAD)
    config = to_config(sampler)
    assert config["eos_token_id"] == eos and config["pad_token_id"] == PAD
    rebuilt = cast(BlockDiffusionSampler, from_config(config, kind=Sampler))
    assert to_config(rebuilt) == config and rebuilt.variable_length is True
    only_pad = to_config(BlockDiffusionSampler(4, pad_token_id=PAD))
    assert only_pad["pad_token_id"] == PAD and "eos_token_id" not in only_pad
    model = _model()
    model.config.sampler = config
    model.save_pretrained(tmp_path)
    loaded = DiffusionLanguageModel.from_pretrained(tmp_path)
    default = default_sampler(loaded)
    assert isinstance(default, BlockDiffusionSampler)
    assert to_config(default) == config
    out = loaded.generate(
        batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(0)
    )
    assert out.lengths is not None


# --- evaluation -----------------------------------------------------------------------


def test_evaluate_passes_the_lengths_to_a_task_that_takes_them() -> None:
    from dlmkit.evaluation import UnconditionalGeneration, evaluate

    model = _model()
    sampler = BlockDiffusionSampler(4, **_rule([3, 9]))
    result = evaluate(
        model,
        UnconditionalGeneration(3, 8),
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        batch_size=2,
        keep_tokens=True,
    )
    # The runner's two batches, drawn the same way with one generator.
    generator = torch.Generator().manual_seed(0)
    first = sampler.sample(model, batch_size=2, seq_len=8, generator=generator)
    second = sampler.sample(model, batch_size=1, seq_len=8, generator=generator)
    assert first.lengths is not None and second.lengths is not None
    lengths = [*first.lengths.tolist(), *second.lengths.tolist()]
    assert result.lengths == lengths
    assert result.tokens == [*first.tokens.tolist(), *second.tokens.tolist()]
    assert result.conditions["nfe_per_batch"] == [first.nfe, second.nfe]


def test_evaluate_refuses_a_task_without_lengths_before_generating() -> None:
    from dlmkit.evaluation import SudokuInfilling, evaluate, generate_sudoku

    model = _model()
    puzzles, solutions = generate_sudoku(
        2, blanks=10, generator=torch.Generator().manual_seed(0)
    )
    biased = Biased(model, [0.0, 0.0], 3, torch.Generator())
    try:
        with pytest.raises(ValueError, match="lengths"):
            evaluate(
                model,
                SudokuInfilling(puzzles, solutions),
                sampler=BlockDiffusionSampler(1, **_rule(3)),
                generator=torch.Generator().manual_seed(0),
            )
    finally:
        biased.close()
    assert not biased.calls
