"""4 x 4 Sudoku in the zero-shot prompt-completion convention: answer
extraction and scoring, the requests, training pairs and a run with
stand-ins."""

import json
from typing import Any

import pytest
import torch

from dlmkit.evaluation import (
    Sudoku4x4Prompted,
    evaluate_bound,
    extract_sudoku_answer,
    generate_sudoku_4x4,
    is_solution_4x4,
    make_task,
    score_sudoku_answer,
)
from dlmkit.samplers import ConfidenceUnmaskingSampler, MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from tests.evaluation.stand_ins import Answerer, CharTokenizer

PUZZLE = "3102200002100320"
SOLUTION = "3142243142131324"


def test_the_reference_pair_and_generated_puzzles_are_valid() -> None:
    assert is_solution_4x4(PUZZLE, SOLUTION)
    assert not is_solution_4x4(PUZZLE, "3142243142131342")
    assert not is_solution_4x4(PUZZLE, "1" * 16)
    puzzles, solutions = generate_sudoku_4x4(
        20, blanks=8, generator=torch.Generator().manual_seed(0)
    )
    for puzzle, solution in zip(puzzles, solutions, strict=True):
        assert puzzle.count("0") == 8
        assert is_solution_4x4(puzzle, solution)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<answer>\n3142243142131324\n</answer>", "3142243142131324"),
        ("<answer>\n```\n3142 2431\n4213 1324\n```\n</answer>", "3142243142131324"),
        ("<answer>\n3142\n2431\n4213\n1324<|eot_id|>", "3142243142131324"),
        ("<answer>[3142243142131324]</answer>", "[3142243142131324]"),
        ("<answer>\n\n</answer>\n 1234 <|endoftext|>", "1234"),
        ("text 3142243142131324 more", "3142243142131324"),
        ("<answer> 12 </answer> then 3142243142131324", "12"),
        ("no answer at all", ""),
        ("<answer>\n</answer>", ""),
    ],
)
def test_the_answer_is_extracted(text: str, expected: str) -> None:
    assert extract_sudoku_answer(text) == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (SOLUTION, (8, 8)),
        ("", (0, 8)),
        ("31422431", (4, 8)),
        (SOLUTION + "999", (8, 8)),
        ("[3142243142131324]", (0, 8)),
        ("0" * 16, (0, 8)),
    ],
)
def test_the_empty_cells_are_scored(answer: str, expected: tuple[int, int]) -> None:
    assert score_sudoku_answer(PUZZLE, SOLUTION, answer) == expected


def _task(**kwargs: Any) -> Sudoku4x4Prompted:
    puzzles, solutions = generate_sudoku_4x4(
        3, blanks=6, generator=torch.Generator().manual_seed(1)
    )
    return Sudoku4x4Prompted(
        [PUZZLE, *puzzles], [SOLUTION, *solutions], tokenizer=CharTokenizer(), **kwargs
    )


def test_the_request_is_the_chat_prompt_and_free_positions() -> None:
    task = _task(gen_length=20)
    example = task.examples()[0]
    assert example["question"] == f"Solve the following Sudoku puzzle: {PUZZLE}\n"
    prompt = task.prompt_text(example)
    assert prompt == (
        "<u>" + task.system_prompt + "\n\n" + example["question"] + "</u><a><reasoning>"
    )
    request = task.request(example)
    assert request.seq_len == len(prompt) + 20
    assert request.num_free == 20


def test_cell_accuracy_pools_the_cells() -> None:
    task = _task(gen_length=40)
    examples = task.examples()[:2]
    answers = [
        f"<answer>{SOLUTION}</answer>",
        "<answer>0000000000000000</answer>",
    ]
    scores = []
    for example, answer in zip(examples, answers, strict=True):
        prompt = task.prompt_ids(example)
        row = torch.tensor([prompt + [ord(c) for c in answer.ljust(40)]])
        scores.append(task.score([example], row))
    metrics = task.aggregate(scores)
    assert metrics == {"cell_accuracy": 8 / 14, "solved": 0.5, "answer_found": 1.0}


@pytest.mark.parametrize(
    ("puzzles", "solutions", "error"),
    [
        (["31022"], ["3142243142131324"], ValueError),
        ([SOLUTION], [SOLUTION], ValueError),
        ([PUZZLE], ["3142243142131342"], ValueError),
        ([PUZZLE], [], ValueError),
        (PUZZLE, SOLUTION, TypeError),
    ],
)
def test_invalid_tasks(puzzles: Any, solutions: Any, error: type[Exception]) -> None:
    with pytest.raises(error):
        Sudoku4x4Prompted(puzzles, solutions, tokenizer=CharTokenizer())


def test_rows_in_the_published_file_format() -> None:
    rows = [{"Puzzle": PUZZLE, "Solution": SOLUTION}]
    task = Sudoku4x4Prompted.from_rows(rows, tokenizer=CharTokenizer())
    assert task.puzzles == [PUZZLE]
    assert task.provenance()["puzzle_column"] == "Puzzle"
    config = task.config()
    assert config["num_puzzles"] == 1 and config["gen_length"] == 256
    json.dumps(config)


def test_training_pairs_leave_out_the_test_puzzles() -> None:
    test = _task()
    pool = _task()
    assert pool.training_pairs(exclude=test.puzzles) == []
    pairs = pool.training_pairs(exclude=[PUZZLE])
    assert len(pairs) == 3
    first = pool.training_pair(pool.examples()[0])
    assert first["prompt"] == pool.prompt_text(pool.examples()[0])
    assert first["completion"] == f"\n</reasoning>\n<answer>\n{SOLUTION}\n</answer>"
    # The target completion is scored as solving its puzzle.
    assert pool.score_answer(pool.examples()[0], first["completion"])["solved"] == 1.0


@pytest.mark.parametrize(
    "sampler",
    [
        MaskedAncestralSampler(LinearTimeGrid(5), final_step="argmax"),
        ConfidenceUnmaskingSampler(num_steps=4),
    ],
    ids=["ancestral", "confidence"],
)
def test_sudoku_4x4_end_to_end(sampler: Any) -> None:
    puzzles, solutions = generate_sudoku_4x4(
        4, blanks=7, generator=torch.Generator().manual_seed(3)
    )
    task = make_task(
        "sudoku_4x4_prompted",
        puzzles=puzzles,
        solutions=solutions,
        tokenizer=CharTokenizer(),
        gen_length=36,
    )
    examples = task.examples()
    answers = {
        e["question"]: f"<answer>{s if i % 2 == 0 else '1' * 16}</answer>"
        for i, (e, s) in enumerate(zip(examples, solutions, strict=True))
    }
    result = evaluate_bound(
        Answerer(answers, 36),
        task,
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        batch_size=3,
    )
    assert [row["solved"] for row in result.per_example] == [1.0, 0.0, 1.0, 0.0]
    wrong = sum(
        sum(p == "0" and s[i] != "1" for i, p in enumerate(q))
        for q, s in zip(puzzles[1::2], solutions[1::2], strict=True)
    )
    assert result.metrics["cell_accuracy"] == pytest.approx(1 - wrong / 28)
    assert result.metrics["solved"] == 0.5
    json.loads(result.to_json())
