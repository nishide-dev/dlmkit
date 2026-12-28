"""The evaluation runner and the built-in tasks with a sampler whose rows end
at different lengths (``SamplerOutput.lengths``).

No built-in sampler has the end-of-sequence rule yet: a stand-in sampler ends
each row after a number of generated tokens that the last prompt token
gives.
"""

import inspect
import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import (
    GenerationRequest,
    GenerationTask,
    SudokuInfilling,
    TaskScores,
    UnconditionalGeneration,
    evaluate_bound,
    generate_sudoku,
    sequence_unigram_entropy,
)
from dlmkit.evaluation.tasks.countdown import CountdownPrompted
from dlmkit.evaluation.tasks.humaneval import HumanEvalInfilling
from dlmkit.evaluation.tasks.sudoku_4x4 import Sudoku4x4Prompted
from dlmkit.samplers import SamplerOutput
from dlmkit.samplers.base import make_canvas, sampling_device
from tests.evaluation.stand_ins import CharTokenizer

EOS, PAD, FILL = 5, 6, 2


def _model() -> Any:
    from dlmkit.methods import mdlm_method
    from dlmkit.models import DDiTConfig, DDiTModel

    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(vocab_size=8, hidden_size=8, num_layers=1, num_heads=1, cond_dim=8)
    )
    return mdlm_method(mask_token_id=7).bind(network)


class EndingSampler:
    """Writes ``FILL`` at the generated positions and ends each row after
    ``k`` of them (the last one EOS), ``k`` being the prompt's last token;
    ``k = 0`` never ends. Positions after the end hold ``PAD``."""

    supports_prompt = True
    supports_padding = True
    variable_length = True

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def sample_bound(
        self,
        model: Any,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: Any = None,
    ) -> SamplerOutput:
        self.calls.append({"prompt_ids": prompt_ids, "attention_mask": attention_mask})
        canvas = make_canvas(
            batch_size=batch_size,
            seq_len=seq_len,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            device=sampling_device(model, device),
            attention_mask=attention_mask,
        )
        assert canvas.prompt_mask is not None and canvas.prompt_ids is not None
        tokens = canvas.place(torch.full_like(canvas.prompt_ids, FILL))
        lengths = torch.full((canvas.batch_size,), canvas.seq_len, dtype=torch.long)
        for row in range(canvas.batch_size):
            start = int((~canvas.prompt_mask[row]).long().argmax())
            k = int(canvas.prompt_ids[row, start - 1])
            if k > 0:
                tokens[row, start + k - 1] = EOS
                tokens[row, start + k :] = PAD
                lengths[row] = start + k
        return SamplerOutput(tokens=tokens, nfe=1, lengths=lengths)


class UndeclaredEndingSampler(EndingSampler):
    variable_length = False


class FixedSampler(EndingSampler):
    variable_length = False

    def sample_bound(self, model: Any, **options: Any) -> SamplerOutput:
        out = super().sample_bound(model, **options)
        return SamplerOutput(tokens=out.tokens, nfe=out.nfe)


class _Requests(GenerationTask):
    """Prompted requests ``prompt + free`` positions; records what the runner
    passes to ``score`` and scores each row's length."""

    def __init__(self, items: list[tuple[list[int], int]]) -> None:
        self.items = items
        self.seen: list[tuple[Tensor, Tensor | None]] = []

    def examples(self) -> list[dict[str, Any]]:
        return [
            {"index": i, "prompt": prompt, "free": free}
            for i, (prompt, free) in enumerate(self.items)
        ]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        prompt, free = example["prompt"], example["free"]
        ids = torch.tensor(prompt + [1] * free)
        mask = torch.zeros(len(ids), dtype=torch.bool)
        mask[: len(prompt)] = True
        return GenerationRequest(seq_len=len(ids), prompt_ids=ids, prompt_mask=mask)

    def _scores(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokens: Tensor,
        lengths: Tensor | None,
    ) -> TaskScores:
        self.seen.append((tokens.clone(), None if lengths is None else lengths.clone()))
        rows = []
        for position, example in enumerate(examples):
            width = len(example["prompt"]) + example["free"]
            assert tokens.shape[1] == width
            end = width if lengths is None else int(lengths[position])
            rows.append({"index": float(example["index"]), "length": float(end)})
        return TaskScores(per_example=rows)


class RecordingTask(_Requests):
    def score(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokens: Tensor,
        *,
        lengths: Tensor | None = None,
    ) -> TaskScores:
        return self._scores(examples, tokens, lengths)


class FullWidthTask(_Requests):
    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        return self._scores(examples, tokens, None)


def _run(task: Any, sampler: Any, **options: Any) -> Any:
    return evaluate_bound(
        _model(),
        task,
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        keep_tokens=True,
        **options,
    )


def _expected_length(prompt: list[int], free: int) -> int:
    return len(prompt) + free if prompt[-1] == 0 else len(prompt) + prompt[-1]


# Requests of two widths, interleaved so that the batches reorder them.
ITEMS = [
    ([3, 2], 4),
    ([4, 4, 1], 4),
    ([3, 3], 4),
    ([1, 0], 4),  # never ends
    ([2, 1, 3], 4),
]


def test_lengths_reach_the_task_and_the_record_in_request_coordinates() -> None:
    task = RecordingTask(ITEMS)
    sampler = EndingSampler()
    result = _run(task, sampler, batch_size=8)
    # Two widths without runner padding: two calls.
    assert len(sampler.calls) == 2
    expected = [_expected_length(p, f) for p, f in ITEMS]
    # Back in the order of the examples.
    assert result.lengths == expected
    assert [row["index"] for row in result.per_example] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert [row["length"] for row in result.per_example] == [float(n) for n in expected]
    assert result.tokens is not None
    for (prompt, free), row, end in zip(ITEMS, result.tokens, expected, strict=True):
        assert len(row) == len(prompt) + free  # the request's own width
        assert row[: len(prompt)] == prompt
        if end < len(row):
            assert row[end - 1] == EOS
            assert row[end:] == [PAD] * (len(row) - end)
    assert result.to_dict()["lengths"] == expected


def test_runner_left_padding_is_taken_off_the_lengths() -> None:
    task = RecordingTask(ITEMS)
    sampler = EndingSampler()
    result = _run(task, sampler, batch_size=8, pad_token_id=0)
    # One call: the shorter prompts are left-padded by one position.
    assert len(sampler.calls) == 1
    assert result.conditions["padding"]["runner_padded_examples"] == 3
    expected = [_expected_length(p, f) for p, f in ITEMS]
    assert result.lengths == expected
    for tokens, lengths in task.seen:
        assert lengths is not None and lengths.dtype == torch.long
        assert lengths.shape == (tokens.shape[0],)
        assert int(lengths.max()) <= tokens.shape[1]
    # The task saw each request's own canvas and its own lengths.
    assert sorted(
        int(n)
        for _, lengths in task.seen
        for n in (lengths if lengths is not None else [])
    ) == sorted(expected)


def test_batches_in_another_order_are_put_back_in_the_examples_order() -> None:
    task = RecordingTask(ITEMS)
    result = _run(task, EndingSampler(), batch_size=1)
    assert result.lengths == [_expected_length(p, f) for p, f in ITEMS]
    assert [row["index"] for row in result.per_example] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_a_variable_length_sampler_with_a_task_without_lengths_is_refused() -> None:
    sampler = EndingSampler()
    with pytest.raises(ValueError, match="lengths"):
        _run(FullWidthTask(ITEMS), sampler)
    assert sampler.calls == []  # before anything is generated


def test_an_undeclared_sampler_that_returns_lengths_is_refused_at_scoring() -> None:
    # A sampler that returns lengths without declaring variable_length is not
    # caught before generating, but its full-width rows are not scored.
    with pytest.raises(ValueError, match="variable_length"):
        _run(FullWidthTask(ITEMS), UndeclaredEndingSampler())


def test_a_fixed_length_sampler_records_no_lengths() -> None:
    task = RecordingTask(ITEMS)
    result = _run(task, FixedSampler())
    assert result.lengths is None
    assert "lengths" not in result.to_dict()
    assert "lengths" not in json.loads(result.to_json())
    assert all(lengths is None for _, lengths in task.seen)
    # A task without lengths still runs with it.
    assert _run(FullWidthTask(ITEMS), FixedSampler()).lengths is None


@pytest.mark.parametrize("task_class", [SudokuInfilling, HumanEvalInfilling])
def test_the_infilling_tasks_do_not_take_lengths(
    task_class: type[GenerationTask],
) -> None:
    # Their fixed positions after the generated ones would be cut off.
    assert "lengths" not in inspect.signature(task_class.score).parameters


def test_the_runner_refuses_sudoku_with_a_variable_length_sampler() -> None:
    puzzles, solutions = generate_sudoku(
        2, blanks=10, generator=torch.Generator().manual_seed(0)
    )
    sampler = EndingSampler()
    with pytest.raises(ValueError, match="lengths"):
        _run(SudokuInfilling(puzzles, solutions), sampler)
    assert sampler.calls == []


# --- the built-in tasks that read up to the end ---------------------------------------


def test_unconditional_generation_reads_each_row_up_to_its_end() -> None:
    decoded: list[list[int]] = []

    def decode(ids: list[int]) -> str:
        decoded.append(ids)
        return " ".join(map(str, ids))

    task = UnconditionalGeneration(2, 6, decode=decode)
    tokens = torch.tensor([[1, 2, 3, EOS, PAD, PAD], [1, 1, 2, 2, 3, 3]])
    lengths = torch.tensor([4, 6])
    scores = task.score(task.examples(), tokens, lengths=lengths)
    entropy = [row["entropy"] for row in scores.per_example]
    assert entropy[0] == float(sequence_unigram_entropy(tokens[:1, :4])[0])
    assert entropy[1] == float(sequence_unigram_entropy(tokens[1:, :6])[0])
    # Without lengths, the whole row (as before).
    whole = task.score(task.examples(), tokens).per_example[0]["entropy"]
    assert whole == float(sequence_unigram_entropy(tokens[:1])[0])
    assert whole != entropy[0]


def test_unconditional_generation_decodes_each_row_up_to_its_end() -> None:
    from tests.evaluation.test_tasks import _decode, _tiny_scorer

    decoded: list[list[int]] = []

    def decode(ids: list[int]) -> str:
        decoded.append(ids)
        return _decode(ids)

    task = UnconditionalGeneration(
        2, 6, decode=decode, scorer=_tiny_scorer(), decoding="letters", max_length=16
    )
    tokens = torch.tensor([[1, 2, 3, EOS, PAD, PAD], [1, 1, 2, 2, 3, 3]])
    task.score(task.examples(), tokens, lengths=torch.tensor([4, 6]))
    assert decoded == [[1, 2, 3, EOS], [1, 1, 2, 2, 3, 3]]


GEN = 72


@pytest.mark.parametrize("task_class", [CountdownPrompted, Sudoku4x4Prompted])
def test_the_prompted_tasks_read_the_generated_positions_up_to_the_end(
    task_class: type,
) -> None:
    tokenizer = CharTokenizer()
    if task_class is CountdownPrompted:
        task = task_class([([30, 100, 93], 23)], tokenizer=tokenizer, gen_length=GEN)
        answer, rest = "\\boxed{30+93-100}", "\\boxed{1+1+1}"
    else:
        from tests.evaluation.test_sudoku4x4 import PUZZLE, SOLUTION

        task = task_class([PUZZLE], [SOLUTION], tokenizer=tokenizer, gen_length=GEN)
        answer, rest = (
            f"<answer>{SOLUTION}</answer>",
            "<answer>0000000000000000</answer>",
        )
    (example,) = task.examples()
    request = task.request(example)
    assert request.prompt_ids is not None
    prompt = request.prompt_ids[: request.seq_len - GEN].tolist()
    # The answer, then text after the end that would change the score.
    generated = (answer + rest).ljust(GEN)
    row = torch.tensor([prompt + [ord(c) for c in generated]])
    end = len(prompt) + len(answer)
    cut = task.score([example], row, lengths=torch.tensor([end])).per_example
    whole = task.score([example], row).per_example
    alone = torch.tensor([prompt + [ord(c) for c in answer.ljust(GEN)]])
    assert cut == task.score([example], alone).per_example
    assert task.answer_text(row[0], end) == answer
    assert task.answer_text(row[0]) == generated
    if task_class is CountdownPrompted:  # the task reads the last boxed answer
        assert cut != whole


def test_the_tasks_that_take_lengths_name_them() -> None:
    for cls in (UnconditionalGeneration, CountdownPrompted, Sudoku4x4Prompted):
        parameter = inspect.signature(cls.score).parameters["lengths"]
        assert parameter.default is None
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_the_record_of_a_fixed_length_run_keeps_its_keys() -> None:
    # The serialized record's keys before variable-length output existed.
    result = _run(RecordingTask(ITEMS), FixedSampler())
    assert list(result.to_dict()) == [
        "task",
        "metrics",
        "per_example",
        "conditions",
        "tokens",
    ]
    assert list(json.loads(result.to_json())) == list(result.to_dict())


class OwnAnswerCountdown(CountdownPrompted):
    """A subclass with its own one-argument answer_text."""

    def answer_text(self, tokens: Tensor) -> str:  # ty: ignore[incompatible-method-override]  # an older one-argument form
        return super().answer_text(tokens).strip()


def test_a_one_argument_answer_text_still_scores_without_lengths() -> None:
    task = OwnAnswerCountdown(
        [([30, 100, 93], 23)], tokenizer=CharTokenizer(), gen_length=GEN
    )
    (example,) = task.examples()
    request = task.request(example)
    assert request.prompt_ids is not None
    prompt = request.prompt_ids[: request.seq_len - GEN].tolist()
    answer = "\\boxed{30+93-100}"
    row = torch.tensor([prompt + [ord(c) for c in answer.ljust(GEN)]])
    assert task.score([example], row).per_example == [
        {"correct": 1.0, "uses_numbers": 1.0}
    ]
    # With lengths, it would read past the end: refused, not scored whole.
    with pytest.raises(ValueError, match="answer_text takes no length"):
        task.score([example], row, lengths=torch.tensor([len(prompt) + 3]))


class OrderedCountdown(CountdownPrompted):
    """Records the order of its answer_text and score_answer calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[str] = []

    def answer_text(self, tokens: Tensor, length: int | None = None) -> str:
        self.calls.append("decode")
        return super().answer_text(tokens, length)

    def score_answer(self, example: Mapping[str, Any], answer: str) -> dict[str, float]:
        self.calls.append("score")
        return super().score_answer(example, answer)


@pytest.mark.parametrize("with_lengths", [False, True])
def test_each_row_is_decoded_then_scored_in_turn(with_lengths: bool) -> None:
    task = OrderedCountdown(
        # Two problems whose prompts have the same length.
        [([30, 100, 93], 23), ([31, 100, 93], 24)],
        tokenizer=CharTokenizer(),
        gen_length=GEN,
    )
    examples = task.examples()
    rows = []
    for example in examples:
        request = task.request(example)
        assert request.prompt_ids is not None
        rows.append(request.prompt_ids.tolist())
    tokens = torch.tensor(rows)
    lengths = torch.full((2,), tokens.shape[1]) if with_lengths else None
    task.score(examples, tokens, lengths=lengths)
    assert task.calls == ["decode", "score", "decode", "score"]


class FirstTokenEndingSampler(EndingSampler):
    """Writes EOS at every row's first generated position and ends it there."""

    def sample_bound(self, model: Any, **options: Any) -> SamplerOutput:
        self.calls.append(options)
        prompt_ids, prompt_mask = options["prompt_ids"], options["prompt_mask"]
        start = (~prompt_mask).long().argmax(-1)
        tokens = prompt_ids.clone()
        rows = torch.arange(tokens.shape[0])
        tokens[~prompt_mask] = PAD
        tokens[rows, start] = EOS
        return SamplerOutput(tokens=tokens, nfe=1, lengths=start + 1)


def _prompted_run(task: Any, sampler: Any) -> Any:
    # A stand-in model whose process has a mask token and no vocabulary
    # bound, so that the character tokenizer's prompts are taken; the
    # stand-in sampler never calls it.
    from tests.evaluation.stand_ins import Answerer

    return evaluate_bound(
        Answerer({}, 4),
        task,
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
    )


def _prompt_task(cls: type[CountdownPrompted]) -> CountdownPrompted:
    return cls([([30, 100, 93], 23)], tokenizer=CharTokenizer(), gen_length=4)


def test_a_one_argument_answer_text_is_refused_before_generating() -> None:
    sampler = FirstTokenEndingSampler()
    with pytest.raises(ValueError, match="answer_text takes no length"):
        _prompted_run(_prompt_task(OwnAnswerCountdown), sampler)
    assert sampler.calls == []


class OwnScoreCountdown(OwnAnswerCountdown):
    """Its own score, which reads lengths without answer_text's length."""

    def score(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokens: Tensor,
        *,
        lengths: Tensor | None = None,
    ) -> TaskScores:
        return TaskScores(per_example=[{"rows": 1.0} for _ in examples])


def test_a_task_with_its_own_score_is_not_refused_before_generating() -> None:
    sampler = FirstTokenEndingSampler()
    result = _prompted_run(_prompt_task(OwnScoreCountdown), sampler)
    assert len(sampler.calls) == 1
    assert result.per_example == [{"rows": 1.0}]


@pytest.mark.parametrize("length", [None, 3, 2])
def test_answer_text_of_a_row_shorter_than_gen_length(length: int | None) -> None:
    # A row shorter than gen_length: without a length the last gen_length
    # tokens (the whole row), with one the row up to its end.
    task = CountdownPrompted(
        [([30, 100, 93], 23)], tokenizer=CharTokenizer(), gen_length=5
    )
    tokens = torch.tensor([65, 66, 67])
    expected = {None: "ABC", 3: "ABC", 2: "AB"}[length]
    assert task.answer_text(tokens, length) == expected
    if length is None:
        assert task.answer_text(tokens) == "ABC"


def test_a_fixed_length_run_does_not_read_the_tasks_signature() -> None:
    # A score whose signature cannot be read still runs with a fixed-length
    # sampler, as before variable-length output.
    task = RecordingTask(ITEMS)

    class Unreadable:
        __signature__ = "not a signature"

        def __call__(self, *args: Any, **kwargs: Any) -> TaskScores:
            return RecordingTask.score(task, *args, **kwargs)

    task.score = Unreadable()
    with pytest.raises(TypeError):
        inspect.signature(task.score)
    result = _run(task, FixedSampler())
    assert result.lengths is None
