"""Variable-length output: ``SamplerOutput.lengths``, the declarations
``variable_length`` and the generic loop's end-of-sequence handling.

No built-in sampler has the end-of-sequence rule yet, so the generic loop is
driven here by small schedulers that reveal a fixed table of tokens column by
column and end rows with :func:`dlmkit.functional.eos_end`.
"""

from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.functional import eos_end
from dlmkit.samplers import (
    BlockDiffusionSampler,
    ConfidenceUnmaskingSampler,
    DreamSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    Sampler,
    SamplerOutput,
    StepOutput,
    StepSampler,
)
from dlmkit.schedules import LinearTimeGrid
from tests.samplers.networks import mdlm
from tests.support.golden_samplers import recording_predict

EOS = 5
PAD = 6


def _model() -> Any:
    torch.manual_seed(0)
    return mdlm(8, hidden_size=8, num_layers=1, num_heads=1, cond_dim=8)


MASK = 7  # the mask token of _model()


class ScriptedScheduler:
    """Reveals, at step ``i``, the columns ``order[i]`` of ``table`` (at
    generated positions only), whatever the model predicts; a column that
    holds the mask token in the table stays masked."""

    supports_prompt = True

    def __init__(
        self,
        table: Tensor,
        order: list[list[int]],
        *,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
    ) -> None:
        self.table = table
        self.order = order
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.timesteps = torch.empty(0)
        self.seen: list[Tensor] = []

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: Any = None,
        fixed_positions: Tensor | None = None,
    ) -> None:
        self.timesteps = torch.linspace(1.0, 0.0, len(self.order) + 1)[:-1]
        self._index = 0
        assert fixed_positions is not None
        self._free = ~fixed_positions
        self.seen = []

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        columns = self.order[self._index]
        self._index += 1
        x = sample.clone()
        reveal = torch.zeros_like(self._free)
        reveal[:, columns] = True
        reveal &= self._free
        x[reveal] = self.table[reveal]
        return StepOutput(prev_sample=x) if return_dict else (x,)

    def remaining_masks(self, sample: Tensor) -> Tensor:
        return ((sample == MASK) & self._free).sum(-1)


class EndingScheduler(ScriptedScheduler):
    """The scripted scheduler with the end-of-sequence rule: a generated
    position is committed once it is not a mask."""

    def row_ends(self, sample: Tensor) -> tuple[Tensor, Tensor]:
        self.seen.append(sample.clone())
        assert self.eos_token_id is not None
        committed = self._free & (sample != MASK)
        return eos_end(sample, committed, self._free, self.eos_token_id)


def _loop(scheduler: Any) -> StepSampler:
    return StepSampler(scheduler)


def _sample(loop: Any, model: Any, **options: Any) -> tuple[SamplerOutput, int]:
    with recording_predict(model) as states:
        out = loop.sample_bound(
            model, generator=torch.Generator().manual_seed(0), **options
        )
    return out, len(states)


# --- the output contract --------------------------------------------------------------


def test_lengths_is_the_last_field_and_absent_from_the_tuple_when_none() -> None:
    tokens = torch.zeros(2, 3, dtype=torch.long)
    out = SamplerOutput(tokens=tokens, nfe=4)
    assert out.lengths is None
    assert len(out.to_tuple()) == 2
    assert out[0] is tokens and out[1] == 4
    masked = torch.tensor([0, 1])
    both = SamplerOutput(tokens=tokens, nfe=4, num_masked=masked)
    assert both[2] is masked
    lengths = torch.tensor([3, 2])
    full = SamplerOutput(tokens=tokens, nfe=4, num_masked=masked, lengths=lengths)
    # Appended last: the earlier indices do not move.
    assert full[0] is tokens and full[1] == 4 and full[2] is masked
    assert full[3] is lengths
    assert list(full.keys()) == ["tokens", "nfe", "num_masked", "lengths"]


def test_samplers_are_fixed_length_by_default() -> None:
    assert Sampler.variable_length is False
    for sampler in (
        MaskedAncestralSampler(LinearTimeGrid(2)),
        ConfidenceUnmaskingSampler(2),
        LLaDASampler(num_steps=2, block_length=4),
        DreamSampler(num_steps=2),
        BlockDiffusionSampler(4),
        BlockDiffusionSampler(4, use_cache=True),
    ):
        assert sampler.variable_length is False
    from tests.support.golden_samplers import SAMPLERS

    for make in SAMPLERS.values():
        assert make().variable_length is False


@pytest.mark.parametrize(
    "sampler",
    [MaskedAncestralSampler(LinearTimeGrid(3)), ConfidenceUnmaskingSampler(3)],
    ids=["ancestral", "confidence"],
)
def test_without_the_rule_lengths_is_none_in_both_forms(sampler: Sampler) -> None:
    model = _model()
    out = sampler.sample_bound(
        model, batch_size=2, seq_len=6, generator=torch.Generator().manual_seed(1)
    )
    loop = StepSampler(sampler.scheduler_bound(model))
    again = loop.sample_bound(
        model, batch_size=2, seq_len=6, generator=torch.Generator().manual_seed(1)
    )
    assert loop.variable_length is False
    assert out.lengths is None and again.lengths is None
    assert torch.equal(out.tokens, again.tokens) and out.nfe == again.nfe


# --- the generic loop -----------------------------------------------------------------


def _table() -> Tensor:
    # Two rows of eight positions after a prompt of two.
    return torch.tensor(
        [
            [0, 0, 1, EOS, 2, 3, 4, 1],
            [0, 0, 2, 3, 1, EOS, 4, 2],
        ]
    )


PROMPT = torch.tensor([[1, 2], [3, 4]])


def test_a_scheduler_without_eos_token_id_runs_as_before() -> None:
    model = _model()
    order = [[2, 3], [4, 5], [6, 7]]
    plain = ScriptedScheduler(_table(), order)
    # row_ends is present but the rule is not set: never called.
    unset = EndingScheduler(_table(), order)
    first, calls = _sample(_loop(plain), model, prompt_ids=PROMPT, seq_len=8)
    second, _ = _sample(_loop(unset), model, prompt_ids=PROMPT, seq_len=8)
    assert StepSampler(unset).variable_length is False
    assert first.lengths is None and second.lengths is None
    assert unset.seen == []
    assert torch.equal(first.tokens, second.tokens)
    assert first.nfe == second.nfe == calls == 3
    assert first.num_masked is not None and first.num_masked.tolist() == [0, 0]


def test_the_loop_exits_once_every_row_has_ended() -> None:
    model = _model()
    order = [[2, 3], [4, 5], [6, 7]]
    scheduler = EndingScheduler(_table(), order, eos_token_id=EOS, pad_token_id=PAD)
    loop = _loop(scheduler)
    assert loop.variable_length is True
    out, calls = _sample(loop, model, prompt_ids=PROMPT, seq_len=8)
    # Row 0 ends after the first step (EOS at 3), row 1 after the second (EOS
    # at 5): the third step is not run.
    assert out.nfe == calls == 2
    assert out.lengths is not None and out.lengths.tolist() == [4, 6]
    assert out.lengths.dtype == torch.long
    # The output is padded after each row's end; the prompt is kept.
    expected = torch.tensor(
        [
            [1, 2, 1, EOS, PAD, PAD, PAD, PAD],
            [3, 4, 2, 3, 1, EOS, PAD, PAD],
        ]
    )
    assert torch.equal(out.tokens, expected)


def test_the_running_state_is_not_padded() -> None:
    model = _model()
    order = [[2, 3], [4, 5], [6, 7]]
    scheduler = EndingScheduler(_table(), order, eos_token_id=EOS, pad_token_id=PAD)
    with recording_predict(model) as states:
        out = _loop(scheduler).sample_bound(model, prompt_ids=PROMPT, seq_len=8)
    # The model's second call sees row 0 as the first step left it: revealed
    # tokens and masks, no padding, although row 0 had already ended.
    assert states[1].x[0].tolist() == [1, 2, 1, EOS, MASK, MASK, MASK, MASK]
    assert not bool((states[1].x == PAD).any())
    # Every state the rule read is the running state, unpadded.
    assert all(not bool((seen == PAD).any()) for seen in scheduler.seen)
    assert torch.equal(scheduler.seen[-1][1], torch.tensor([3, 4, 2, 3, 1, EOS, 7, 7]))
    assert out.lengths is not None


def test_rows_end_as_they_would_be_cut_after_a_full_run() -> None:
    # The rule reads the state and changes nothing: the tokens up to each end
    # are those of the run without the rule, cut by the same rule.
    model = _model()
    order = [[2, 3], [4, 5], [6, 7]]
    full, _ = _sample(
        _loop(ScriptedScheduler(_table(), order)), model, prompt_ids=PROMPT, seq_len=8
    )
    stopped, _ = _sample(
        _loop(EndingScheduler(_table(), order, eos_token_id=EOS, pad_token_id=PAD)),
        model,
        prompt_ids=PROMPT,
        seq_len=8,
    )
    free = torch.ones(2, 8, dtype=torch.bool)
    free[:, :2] = False
    _, lengths = eos_end(full.tokens, free & (full.tokens != MASK), free, EOS)
    assert stopped.lengths is not None
    assert torch.equal(stopped.lengths, lengths)
    for row, end in enumerate(lengths.tolist()):
        assert torch.equal(stopped.tokens[row, :end], full.tokens[row, :end])
    assert stopped.nfe is not None and full.nfe is not None
    assert stopped.nfe <= full.nfe


def test_an_early_stop_with_masks_after_an_eos_counts_masks_before_the_end() -> None:
    model = _model()
    # Each row reveals up to its EOS first, leaving masks after it.
    table = torch.tensor([[0, 0, 1, EOS, 2, 3, 4, 1], [0, 0, 2, EOS, 1, 2, 4, 2]])
    order = [[2], [3], [4], [5], [6], [7]]
    scheduler = EndingScheduler(table, order, eos_token_id=EOS, pad_token_id=PAD)
    out, calls = _sample(_loop(scheduler), model, prompt_ids=PROMPT, seq_len=8)
    assert out.nfe == calls == 2
    assert out.lengths is not None and out.lengths.tolist() == [4, 4]
    # Four masks are left after each EOS in the running state, none before:
    # the masks counted are those before the end.
    assert int((scheduler.seen[-1] == MASK).sum()) == 8
    assert out.num_masked is not None and out.num_masked.tolist() == [0, 0]
    assert out.num_masked.dtype == torch.long


def test_masks_before_the_end_of_a_row_that_never_ends_are_counted() -> None:
    model = _model()
    # Row 1 has no EOS, and its column 4 stays a mask (the table holds the
    # mask token there); row 0 ends.
    table = torch.tensor([[0, 0, 1, EOS, 2, 3, 4, 1], [0, 0, 2, 3, MASK, 1, 4, 2]])
    order = [[2, 3], [4, 5], [6, 7]]
    scheduler = EndingScheduler(table, order, eos_token_id=EOS, pad_token_id=PAD)
    out, calls = _sample(_loop(scheduler), model, prompt_ids=PROMPT, seq_len=8)
    # Rows that never end run the whole plan.
    assert out.nfe == calls == 3
    assert out.lengths is not None and out.lengths.tolist() == [4, 8]
    assert out.num_masked is not None and out.num_masked.tolist() == [0, 1]
    assert out.tokens[1].tolist() == [3, 4, 2, 3, MASK, 1, 4, 2]


def test_rows_that_never_end_keep_the_full_width() -> None:
    model = _model()
    table = torch.tensor([[0, 0, 1, 2, 3, 4, 1, 2], [0, 0, 2, 3, 1, 4, 4, 2]])
    order = [[2, 3], [4, 5], [6, 7]]
    full, _ = _sample(
        _loop(ScriptedScheduler(table, order)), model, prompt_ids=PROMPT, seq_len=8
    )
    scheduler = EndingScheduler(table, order, eos_token_id=EOS, pad_token_id=PAD)
    out, calls = _sample(_loop(scheduler), model, prompt_ids=PROMPT, seq_len=8)
    assert out.lengths is not None and out.lengths.tolist() == [8, 8]
    assert out.nfe == calls == 3
    assert torch.equal(out.tokens, full.tokens)


def test_several_eos_ids() -> None:
    model = _model()
    table = torch.tensor([[0, 0, 1, 4, 2, 3, 4, 1], [0, 0, 2, 3, 1, EOS, 4, 2]])
    order = [[2, 3], [4, 5], [6, 7]]
    scheduler = EndingScheduler(table, order, eos_token_id=[EOS, 4], pad_token_id=PAD)
    out, _ = _sample(_loop(scheduler), model, prompt_ids=PROMPT, seq_len=8)
    assert out.lengths is not None and out.lengths.tolist() == [4, 6]


def test_the_pad_token_may_be_an_eos_token() -> None:
    model = _model()
    order = [[2, 3], [4, 5], [6, 7]]
    scheduler = EndingScheduler(_table(), order, eos_token_id=EOS, pad_token_id=EOS)
    out, _ = _sample(_loop(scheduler), model, prompt_ids=PROMPT, seq_len=8)
    # The lengths, not the padding, tell where each row ends.
    assert out.lengths is not None and out.lengths.tolist() == [4, 6]
    assert out.tokens[0].tolist() == [1, 2, 1, EOS, EOS, EOS, EOS, EOS]


def test_a_run_of_zero_steps_has_lengths() -> None:
    model = _model()
    scheduler = EndingScheduler(_table(), [], eos_token_id=EOS, pad_token_id=PAD)
    out, calls = _sample(_loop(scheduler), model, prompt_ids=PROMPT, seq_len=8)
    assert out.nfe == calls == 0
    # The rule is read on the final state (the prior with the prompt): no
    # row has ended.
    assert len(scheduler.seen) == 1
    assert out.lengths is not None and out.lengths.tolist() == [8, 8]
    assert out.num_masked is not None and out.num_masked.tolist() == [6, 6]


def test_without_a_prompt_and_with_a_batch_size() -> None:
    model = _model()
    table = torch.tensor([[1, EOS, 2, 3], [2, 2, 2, 2], [EOS, 1, 1, 1]])
    scheduler = EndingScheduler(
        table, [[0, 1], [2, 3]], eos_token_id=EOS, pad_token_id=PAD
    )
    out, _ = _sample(_loop(scheduler), model, batch_size=3, seq_len=4)
    assert out.lengths is not None and out.lengths.tolist() == [2, 4, 1]
    assert out.tokens.tolist() == [
        [1, EOS, PAD, PAD],
        [2, 2, 2, 2],
        [EOS, PAD, PAD, PAD],
    ]


def test_with_left_padding() -> None:
    model = _model()
    table = torch.tensor([[0, 0, 0, 1, EOS, 2], [0, 0, 0, 2, 3, EOS]])
    ids = torch.tensor([[0, 0, 4], [3, 4, 4]])
    valid = torch.tensor([[False, False, True], [True, True, True]])
    scheduler = EndingScheduler(
        table, [[3, 4], [5]], eos_token_id=EOS, pad_token_id=PAD
    )
    out, calls = _sample(
        _loop(scheduler), model, prompt_ids=ids, attention_mask=valid, seq_len=6
    )
    # Lengths are in the canvas's coordinates, padding included.
    assert out.lengths is not None and out.lengths.tolist() == [5, 6]
    assert out.tokens[0].tolist() == [0, 0, 4, 1, EOS, PAD]
    assert calls == 2


# --- what the loop refuses at the start of sampling ---------------------------------


class NoRowEnds(ScriptedScheduler):
    pass


@pytest.mark.parametrize(
    ("scheduler", "match"),
    [
        (NoRowEnds(_table(), [[2]], eos_token_id=EOS, pad_token_id=PAD), "row_ends"),
        (EndingScheduler(_table(), [[2]], eos_token_id=EOS), "pad_token_id"),
        (
            EndingScheduler(_table(), [[2]], eos_token_id=EOS, pad_token_id=MASK),
            "mask token",
        ),
        (
            EndingScheduler(_table(), [[2]], eos_token_id=MASK, pad_token_id=PAD),
            "mask token",
        ),
        (
            EndingScheduler(
                _table(), [[2]], eos_token_id=[EOS, MASK], pad_token_id=PAD
            ),
            "mask token",
        ),
        (EndingScheduler(_table(), [[2]], eos_token_id=[], pad_token_id=PAD), "eos"),
    ],
    ids=[
        "no-row_ends",
        "no-pad",
        "pad-is-mask",
        "eos-is-mask",
        "one-eos-is-mask",
        "empty",
    ],
)
def test_a_scheduler_with_an_incomplete_rule_is_refused_before_any_call(
    scheduler: Any, match: str
) -> None:
    model = _model()
    loop = _loop(scheduler)
    with recording_predict(model) as states, pytest.raises(ValueError, match=match):
        loop.sample_bound(model, prompt_ids=PROMPT, seq_len=8)
    assert not states
    with pytest.raises(ValueError, match=match):
        loop.check(model)


def test_a_rule_refuses_fixed_positions_after_the_generated_ones() -> None:
    # Cutting at the end would drop the fixed positions after it.
    model = _model()
    scheduler = EndingScheduler(_table(), [[2]], eos_token_id=EOS, pad_token_id=PAD)
    ids = torch.tensor([[1, 0, 2], [1, 2, 0]])
    mask = torch.tensor([[True, False, True], [True, True, False]])
    with recording_predict(model) as states, pytest.raises(ValueError, match="after"):
        _loop(scheduler).sample_bound(model, prompt_ids=ids, prompt_mask=mask)
    assert not states
    # Without the rule the same canvas is taken.
    plain = ScriptedScheduler(torch.zeros(2, 3, dtype=torch.long), [[1], [2]])
    _loop(plain).sample_bound(model, prompt_ids=ids, prompt_mask=mask)


def test_row_ends_must_return_one_value_per_row() -> None:
    class Wrong(EndingScheduler):
        def row_ends(self, sample: Tensor) -> tuple[Tensor, Tensor]:
            ended, lengths = super().row_ends(sample)
            return ended[:1], lengths[:1]

    model = _model()
    scheduler = Wrong(_table(), [[2, 3]], eos_token_id=EOS, pad_token_id=PAD)
    with pytest.raises(ValueError, match="row_ends"):
        _loop(scheduler).sample_bound(model, prompt_ids=PROMPT, seq_len=8)


@pytest.mark.parametrize(
    ("table", "order", "calls"),
    [
        # Every row ends after the second of three steps: read after steps 1
        # and 2, and not again.
        (_table(), [[2, 3], [4, 5], [6, 7]], 2),
        # No row ends: read once after each of the three steps.
        (
            torch.tensor([[0, 0, 1, 2, 3, 4, 1, 2], [0, 0, 2, 3, 1, 4, 4, 2]]),
            [[2, 3], [4, 5], [6, 7]],
            3,
        ),
        # No step: read once, on the prior with the prompt.
        (_table(), [], 1),
    ],
    ids=["early-exit", "whole-plan", "no-step"],
)
def test_row_ends_is_read_once_per_step_or_once_without_steps(
    table: Tensor, order: list[list[int]], calls: int
) -> None:
    model = _model()
    scheduler = EndingScheduler(table, order, eos_token_id=EOS, pad_token_id=PAD)
    with recording_predict(model) as states:
        out = _loop(scheduler).sample_bound(model, prompt_ids=PROMPT, seq_len=8)
    assert len(scheduler.seen) == calls
    assert len(states) == len(scheduler.seen) or not order
    # The lengths are those of the last reading.
    free = torch.ones(2, 8, dtype=torch.bool)
    free[:, :2] = False
    last = scheduler.seen[-1]
    _, expected = eos_end(last, free & (last != MASK), free, EOS)
    assert out.lengths is not None and torch.equal(out.lengths, expected)


class DecodingScheduler(ScriptedScheduler):
    """A scheduler with decode and a remaining_masks member that raises when
    read: without the rule the loop never reads it on the decode path."""

    def decode(self, sample: Tensor) -> Tensor:
        return sample

    @property
    def remaining_masks(self) -> Any:
        raise AssertionError("remaining_masks read")


def test_without_the_rule_the_decode_path_reads_no_other_member() -> None:
    model = _model()
    loop = _loop(DecodingScheduler(_table(), [[2, 3], [4, 5], [6, 7]]))
    out, calls = _sample(loop, model, prompt_ids=PROMPT, seq_len=8)
    assert out.lengths is None and out.num_masked is None
    assert out.final_state is not None and calls == 3


def test_a_pad_token_id_alone_does_not_set_the_rule() -> None:
    model = _model()
    order = [[2, 3], [4, 5], [6, 7]]
    scheduler = ScriptedScheduler(_table(), order, pad_token_id=PAD)
    loop = _loop(scheduler)
    assert loop.variable_length is False
    out, calls = _sample(loop, model, prompt_ids=PROMPT, seq_len=8)
    assert out.lengths is None and calls == 3
    assert not bool((out.tokens == PAD).any())


def test_an_eos_token_id_alone_declares_the_rule_and_is_refused() -> None:
    # An EOS id kept as metadata under that name is read as the rule.
    model = _model()
    scheduler = ScriptedScheduler(_table(), [[2, 3]], eos_token_id=EOS)
    loop = _loop(scheduler)
    assert loop.variable_length is True
    with (
        recording_predict(model) as states,
        pytest.raises(ValueError, match="eos_token_id"),
    ):
        loop.sample_bound(model, prompt_ids=PROMPT, seq_len=8)
    assert not states
