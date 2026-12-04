"""HumanEval single-line infilling on a fixed canvas: the canvas, the exact
match, and a run with stand-ins."""

import json
from typing import Any

import pytest
import torch

from dlmkit.evaluation import (
    HumanEvalInfilling,
    evaluate,
    make_task,
    normalise_lines,
)
from dlmkit.samplers import ConfidenceUnmaskingSampler, MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from tests.evaluation.stand_ins import Oracle

PROBLEMS = [
    {
        "task_id": "Toy/0/L0",
        "prompt": "def add(a, b):\n",
        "canonical_solution": "    return a + b\n",
        "suffix": "\n",
    },
    {
        "task_id": "Toy/1/L1",
        "prompt": "def f(x):\n    y = x * 2\n",
        "canonical_solution": "    y = y + 1\n",
        "suffix": "    return y\n",
    },
    {
        "task_id": "Toy/2/L0",
        "prompt": "def g():\n",
        "canonical_solution": "    return 1\n",
        "suffix": "",
    },
]


def encode(text: str) -> list[int]:
    return [ord(ch) for ch in text]


def decode(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


def _task(**kwargs: Any) -> HumanEvalInfilling:
    return HumanEvalInfilling(
        PROBLEMS, encode=encode, decode=decode, tokenization="characters", **kwargs
    )


def test_the_canvas_fixes_the_prefix_and_suffix() -> None:
    task = _task(leading_ids=[1])
    example = task.examples()[1]
    request = task.request(example)
    prefix, middle, suffix = (
        PROBLEMS[1]["prompt"],
        PROBLEMS[1]["canonical_solution"],
        PROBLEMS[1]["suffix"],
    )
    assert request.seq_len == 1 + len(prefix) + len(middle) + len(suffix)
    assert request.num_free == len(middle)
    assert request.prompt_mask is not None and request.prompt_ids is not None
    free = ~request.prompt_mask
    assert free.nonzero().flatten().tolist() == list(
        range(1 + len(prefix), 1 + len(prefix) + len(middle))
    )
    fixed = request.prompt_ids[request.prompt_mask].tolist()
    assert fixed == [1, *encode(prefix), *encode(suffix)]


@pytest.mark.parametrize(
    ("generated", "match"),
    [
        ("    y = y + 1\n", True),
        ("    y = y + 1  \n", True),
        ("    y = y + 1", True),
        ("y = y + 1\n", False),
        ("    y = y+1\n", False),
    ],
)
def test_exact_match(generated: str, match: bool) -> None:
    task = _task()
    example = task.examples()[1]
    request = task.request(example)
    assert request.prompt_ids is not None
    head = len(PROBLEMS[1]["prompt"])
    ids = request.prompt_ids.clone()
    filled = encode(generated.ljust(request.num_free))[: request.num_free]
    ids[head : head + request.num_free] = torch.tensor(filled)
    scores = task.score([example], ids.unsqueeze(0))
    assert scores.per_example == [
        {"exact_match": float(match), "middle_tokens": float(request.num_free)}
    ]


def test_normalise_lines() -> None:
    assert normalise_lines("  a  \n\tb\t\n\n\n") == "  a\n\tb"


def test_the_config_counts_middles_that_do_not_roundtrip() -> None:
    lossy = HumanEvalInfilling(
        PROBLEMS,
        encode=encode,
        decode=lambda ids: decode(ids).upper(),
        tokenization="characters, upper-cased",
    )
    assert lossy.config()["reference_roundtrip_failures"] == 3
    config = _task().config()
    assert config["reference_roundtrip_failures"] == 0
    assert config["tokenization"] == "characters"
    json.dumps(config)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"tokenization": ""}, ValueError),
        ({"problems": [{"prompt": "x"}]}, ValueError),
    ],
)
def test_invalid_tasks(kwargs: dict, error: type[Exception]) -> None:
    arguments = {
        "problems": PROBLEMS,
        "encode": encode,
        "decode": decode,
        "tokenization": "characters",
        **kwargs,
    }
    with pytest.raises(error):
        HumanEvalInfilling(**arguments)


def test_an_empty_middle_is_refused_at_its_request() -> None:
    task = HumanEvalInfilling(
        [{"prompt": "a", "canonical_solution": "", "suffix": "b"}],
        encode=encode,
        decode=decode,
        tokenization="characters",
    )
    with pytest.raises(ValueError, match="at least one token"):
        task.request(task.examples()[0])


@pytest.mark.parametrize(
    "sampler",
    [
        MaskedAncestralSampler(LinearTimeGrid(5), final_step="argmax"),
        ConfidenceUnmaskingSampler(num_steps=4),
    ],
    ids=["ancestral", "confidence"],
)
def test_infilling_end_to_end(sampler: Any) -> None:
    task = make_task(
        "humaneval_infilling",
        problems=PROBLEMS,
        encode=encode,
        decode=decode,
        tokenization="characters",
    )
    # The stand-in fills the first two problems correctly and the third
    # with another line of the same length.
    wrong = "    return 2\n"
    sequences = [
        encode(
            p["prompt"] + (wrong if i == 2 else p["canonical_solution"]) + p["suffix"]
        )
        for i, p in enumerate(PROBLEMS)
    ]
    result = evaluate(
        Oracle(sequences),
        task,
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        keep_tokens=True,
    )
    assert [row["exact_match"] for row in result.per_example] == [1.0, 1.0, 0.0]
    assert result.metrics["exact_match"] == pytest.approx(2 / 3)
    assert result.tokens == sequences
    assert result.conditions["task"]["name"] == "humaneval_infilling"
    json.loads(result.to_json())
