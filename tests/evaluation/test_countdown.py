"""The Countdown task in the zero-shot prompt-completion convention: its
answer extraction and checking, its requests and its run with stand-ins."""

import json
from typing import Any

import pytest
import torch

from dlmkit.evaluation import (
    CountdownPrompted,
    check_countdown_answer,
    evaluate_bound,
    extract_countdown_expression,
    make_task,
)
from dlmkit.samplers import ConfidenceUnmaskingSampler, MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from tests.evaluation.stand_ins import Answerer, CharTokenizer

# --- extraction and checking ------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<answer>\\boxed{30 + 93 - 100}</answer>", "30 + 93 - 100"),
        ("first \\boxed{1+2} then \\boxed{(3 * 4)}", "(3 * 4)"),
        ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
        ("no box: 30 + 93 - 100 = 23", "30 + 93 - 100"),
        ("\\boxed{30 \\times 2 \\div 4 \\cdot 1}", "30 * 2 / 4 * 1"),
        ("\\boxed{30 + 93 - 100 = 23}", "30 + 93 - 100"),
        ("\\boxed 7+8$ rest", "7+8"),
        ("an open \\boxed{1 + 2", "an open \\boxed{1 + 2"),
        ("<answer> 5 + 6 </answer> and \\boxed{1 + 2", "5 + 6"),
    ],
)
def test_the_expression_is_extracted(text: str, expected: str) -> None:
    assert extract_countdown_expression(text) == expected


@pytest.mark.parametrize(
    ("expression", "numbers", "target", "expected"),
    [
        ("30 + 93 - 100", [30, 100, 93], 23, (True, True)),
        ("(100 - 93) * 30", [30, 100, 93], 210, (True, True)),
        ("100 / 4 / 5", [100, 4, 5], 5, (True, True)),
        ("2 / 3 + 1", [2, 3, 1], 1.6666666666, (True, True)),
        ("30 + 93", [30, 100, 93], 123, (False, False)),
        ("30 + 93 + 100 - 100", [30, 100, 93], 123, (False, False)),
        ("30 + 93 - 100", [30, 100, 93], 24, (True, False)),
        ("30 + 93 - abs(100)", [30, 100, 93], 23, (True, False)),
        ("100 / (93 - 93) + 30", [30, 93, 93, 100], 30, (True, False)),
        ("2 ** 3 + 1", [2, 3, 1], 9, (True, True)),
        ("2 ** 3000 - 1", [2, 3000, 1], 7, (True, False)),
        ("-(2 - 3) * 1", [1, 2, 3], 1, (True, True)),
        ("3(4) + 1", [1, 3, 4], 13, (True, False)),
        ("05 + 1", [1, 5], 6, (True, False)),
        ("", [1, 2], 3, (False, False)),
        (None, [1, 2], 3, (False, False)),
    ],
)
def test_the_answer_is_checked(
    expression: str | None,
    numbers: list[int],
    target: float,
    expected: tuple[bool, bool],
) -> None:
    assert check_countdown_answer(expression, numbers, target) == expected


# --- the task -------------------------------------------------------------------------


PROBLEMS = [([30, 100, 93], 23), ([83, 18, 75], 10), ([76, 41, 59], 24)]


def _task(**kwargs: Any) -> CountdownPrompted:
    tokenizer = CharTokenizer()
    return CountdownPrompted(PROBLEMS, tokenizer=tokenizer, **kwargs)


def test_the_request_is_the_chat_prompt_and_free_positions() -> None:
    task = _task(gen_length=12)
    example = task.examples()[0]
    assert example["question"] == "Numbers: [30, 100, 93]\nTarget: 23"
    prompt = task.prompt_text(example)
    assert prompt.startswith("<u>" + task.system_prompt + "\n\n" + example["question"])
    assert prompt.endswith("</u><a><reasoning>")
    request = task.request(example)
    assert request.seq_len == len(prompt) + 12
    assert request.prompt_mask is not None and request.prompt_ids is not None
    assert request.prompt_mask[: len(prompt)].all()
    assert not request.prompt_mask[len(prompt) :].any()
    assert "".join(chr(i) for i in request.prompt_ids[: len(prompt)]) == prompt


def test_scoring_reads_the_generated_part() -> None:
    task = _task(gen_length=24)
    scored = []
    for example, answer in zip(
        task.examples()[:2], ["\\boxed{30+93-100}", "\\boxed{83-75+18}"], strict=True
    ):
        request = task.request(example)
        assert request.prompt_ids is not None
        prompt = request.prompt_ids[: request.seq_len - 24].tolist()
        row = torch.tensor([prompt + [ord(c) for c in answer.ljust(24)]])
        scored += task.score([example], row).per_example
    assert scored == [
        {"correct": 1.0, "uses_numbers": 1.0},
        {"correct": 0.0, "uses_numbers": 1.0},
    ]


def test_rows_in_the_published_file_format() -> None:
    rows = [{"input": "30,100,93", "output": "23"}, {"input": "1, 2", "output": "3"}]
    task = CountdownPrompted.from_rows(rows, tokenizer=CharTokenizer(), limit=1)
    assert [e["numbers"] for e in task.examples()] == [[30, 100, 93]]
    assert [e["target"] for e in task.examples()] == [23]


@pytest.mark.parametrize(
    ("problems", "error"),
    [
        ([([1, 2], 3.5)], TypeError),
        ([([1, "2"], 3)], TypeError),
        ([([], 3)], ValueError),
        ([([1, -2], 3)], ValueError),
    ],
)
def test_invalid_problems(problems: list, error: type[Exception]) -> None:
    with pytest.raises(error):
        CountdownPrompted(problems, tokenizer=CharTokenizer())


def test_the_config_records_the_convention() -> None:
    config = _task(gen_length=16).config()
    assert config["gen_length"] == 16
    assert config["prefill"] == "<reasoning>"
    assert len(config["system_prompt_sha256"]) == 64
    assert config["tokenizer"]["class"].endswith("CharTokenizer")
    assert config["tokenizer"]["name_or_path"] == "char"
    assert len(config["tokenizer"]["chat_template_sha256"]) == 64
    json.dumps(config)


@pytest.mark.parametrize(
    "sampler",
    [
        MaskedAncestralSampler(LinearTimeGrid(5), final_step="argmax"),
        ConfidenceUnmaskingSampler(num_steps=4),
    ],
    ids=["ancestral", "confidence"],
)
def test_countdown_end_to_end(sampler: Any) -> None:
    task = make_task(
        "countdown_prompted",
        problems=PROBLEMS,
        tokenizer=CharTokenizer(),
        gen_length=20,
    )
    answers = dict(
        zip(
            [e["question"] for e in task.examples()],
            ["\\boxed{30+93-100}", "\\boxed{83+18-75}", "\\boxed{59-76+41}"],
            strict=True,
        )
    )
    result = evaluate_bound(
        Answerer(answers, 20),
        task,
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        batch_size=2,
        pad_token_id=1,
    )
    assert [row["correct"] for row in result.per_example] == [1.0, 0.0, 1.0]
    assert result.metrics == {"correct": 2 / 3, "uses_numbers": 1.0}
    assert result.conditions["task"]["name"] == "countdown_prompted"
    json.loads(result.to_json())


# --- the convention's rule where it is permissive, and the safety bounds ----------


@pytest.mark.parametrize(
    ("expression", "numbers", "target", "expected"),
    [
        # The convention's checker allows every character of "**" and "//"
        # and evaluates them, so a power or a floor division can be correct.
        ("2**3", [2, 3], 8, (True, True)),
        ("8//3", [8, 3], 2, (True, True)),
        # It matches maximal runs of digits, so a decimal counts as two
        # integers: "1.2" uses 1 and 2.
        ("1.2*5", [1, 2, 5], 6, (True, True)),
    ],
)
def test_the_convention_s_permissive_cases(
    expression: str, numbers: list[int], target: int, expected: tuple[bool, bool]
) -> None:
    assert check_countdown_answer(expression, numbers, target) == expected


def test_the_spaced_boxed_form_takes_precedence_as_in_the_convention() -> None:
    # The convention's extraction looks for "\boxed " anywhere first, so an
    # earlier "\boxed 1+2 $" wins over a later "\boxed{3+4}".
    text = "\\boxed 1+2 $ then \\boxed{3+4}"
    assert extract_countdown_expression(text) == "1+2 "


@pytest.mark.parametrize(
    "expression",
    [
        "+".join(["1"] * 1500),  # longer than the bound
        "+".join(["1"] * 150),  # more syntax-tree nodes than the bound
        "1-(" * 55 + "1" + ")" * 55,  # a syntax tree deeper than the bound
        "-" * 80 + "1",  # a deep chain of unary signs
        "9**9**9",  # an exponent above the bound
        "999**999",  # an integer power above the bit bound
        "10.0**308*10",  # float overflow
        "1/(2-2)",  # division by zero
        "0**-1",
        "(-8)**0.5",  # a complex value
    ],
)
def test_malformed_or_oversized_expressions_are_incorrect(expression: str) -> None:
    numbers = [int(d) for d in __import__("re").findall(r"\d+", expression)]
    _, correct = check_countdown_answer(expression, numbers, 1)
    assert correct is False


def test_the_equation_search_is_linear_on_a_long_answer() -> None:
    import time

    started = time.perf_counter()
    assert extract_countdown_expression("1" * 200_000) == "1" * 200_000
    # A quadratic search goes far over the bound on this input; a linear one
    # stays far below it. The bound is generous for a loaded machine.
    assert time.perf_counter() - started < 10.0


@pytest.mark.parametrize(
    "text",
    [
        "x 1 + 2 = 3 y",
        "a=1 b 2*3=6",
        "(1+2)=3.0 and 4=4",
        "1+2= 3",
        "1+2=x 3*4=12",
        "== 5",
        "7 =",
        "no equals",
        "1 + 2 =3=4",
    ],
)
def test_the_equation_search_matches_the_convention_s_pattern(text: str) -> None:
    import re

    found = re.search(r"([0-9+\-*/() ]+)=[0-9. ]+", text)
    expected = found.group(1).strip() if found else text
    assert extract_countdown_expression(text) == expected


def test_a_number_beyond_the_integer_string_limit_is_incorrect() -> None:
    import sys

    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(640)
    try:
        assert check_countdown_answer("1" * 641, [1], 1) == (False, False)
    finally:
        sys.set_int_max_str_digits(limit)
