"""``datasets`` with the packing functions and the Sudoku task; nothing is
downloaded (a Hub read is replaced by a local dataset)."""

import datasets
import pytest

from dlmkit.data import load_hub_dataset, pack_documents, packing_map
from dlmkit.evaluation import SudokuInfilling, generate_sudoku

REVISION = "0123456789abcdef0123456789abcdef01234567"


def test_packing_map_packs_each_batch() -> None:
    documents = [[i] * (i % 5 + 1) for i in range(1, 40)]
    dataset = datasets.Dataset.from_dict({"input_ids": documents, "text": ["x"] * 39})
    packed = dataset.map(
        packing_map(8, separator_id=0, bos_id=1, eos_id=0),
        batched=True,
        batch_size=10,
        remove_columns=dataset.column_names,
    )
    expected = [
        row
        for start in range(0, 39, 10)
        for row in pack_documents(
            documents[start : start + 10], 8, separator_id=0, bos_id=1, eos_id=0
        ).sequences
    ]
    assert packed["input_ids"] == expected
    assert packed.column_names == ["input_ids"]


def test_load_hub_dataset_passes_the_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple, dict]] = []
    local = datasets.Dataset.from_dict({"a": [1]})

    def fake(*args: object, **kwargs: object) -> datasets.Dataset:
        calls.append((args, kwargs))
        return local

    monkeypatch.setattr(datasets, "load_dataset", fake)
    assert load_hub_dataset("org/name", revision=REVISION, split="test") is local
    assert calls == [(("org/name",), {"revision": REVISION, "split": "test"})]


@pytest.mark.parametrize("revision", ["main", REVISION.upper(), REVISION[:7]])
def test_load_hub_dataset_needs_a_commit(revision: str) -> None:
    with pytest.raises(ValueError, match="commit id"):
        load_hub_dataset("org/name", revision=revision, split="test")


def test_sudoku_from_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    puzzles, solutions = generate_sudoku(
        4, blanks=10, generator=torch.Generator().manual_seed(0)
    )
    local = datasets.Dataset.from_dict({"quizzes": puzzles, "solutions": solutions})
    seen: list[dict] = []

    def fake(repo_id: str, **kwargs: object) -> datasets.Dataset:
        seen.append({"repo_id": repo_id, **kwargs})
        return local

    monkeypatch.setattr(datasets, "load_dataset", fake)
    task = SudokuInfilling.from_hub(
        "org/sudoku", revision=REVISION, split="test", limit=3
    )
    assert seen == [{"repo_id": "org/sudoku", "revision": REVISION, "split": "test"}]
    assert [e["puzzle"] for e in task.examples()] == puzzles[:3]
    data = task.provenance()
    assert data["repo_id"] == "org/sudoku" and data["revision"] == REVISION
    assert data["split"] == "test" and data["num_rows"] == 4
    assert data["puzzle_column"] == "quizzes" and data["solution_column"] == "solutions"
    assert data["num_examples"] == 3 and len(data["examples_sha256"]) == 64


def test_sudoku_extreme_rows_with_dot_blanks(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    puzzles, solutions = generate_sudoku(
        2, blanks=10, generator=torch.Generator().manual_seed(1)
    )
    dotted = [p.replace("0", ".") for p in puzzles]
    local = datasets.Dataset.from_dict({"question": dotted, "answer": solutions})
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: local)
    task = SudokuInfilling.from_hub(
        "org/extreme",
        revision=REVISION,
        split="test",
        puzzle_column="question",
        solution_column="answer",
        blank=".",
    )
    assert [e["puzzle"] for e in task.examples()] == puzzles
    assert task.provenance()["blank"] == "."


def test_humaneval_infilling_reads_one_file_of_a_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlmkit.evaluation import HUMANEVAL_INFILLING, HumanEvalInfilling

    rows = {
        "task_id": ["T/0"],
        "prompt": ["def f():\n"],
        "canonical_solution": ["    return 1\n"],
        "suffix": [""],
    }
    seen: list[tuple[tuple, dict]] = []

    def fake(*args: object, **kwargs: object) -> datasets.Dataset:
        seen.append((args, kwargs))
        return datasets.Dataset.from_dict(rows)

    monkeypatch.setattr(datasets, "load_dataset", fake)
    task = HumanEvalInfilling.from_hub(
        encode=lambda s: [ord(c) for c in s],
        decode=lambda ids: "".join(map(chr, ids)),
        tokenization="characters",
    )
    url = (
        f"hf://datasets/{HUMANEVAL_INFILLING['repo_id']}@"
        f"{HUMANEVAL_INFILLING['revision']}/{HUMANEVAL_INFILLING['data_file']}"
    )
    assert seen == [(("json",), {"data_files": url, "split": "train"})]
    assert task.examples()[0]["middle"] == "    return 1\n"
    data = task.provenance()
    assert data["revision"] == HUMANEVAL_INFILLING["revision"]
    assert data["num_rows"] == 1
    with pytest.raises(ValueError, match="commit id"):
        HumanEvalInfilling.from_hub(
            revision="main", encode=list, decode=str, tokenization="x"
        )


def test_the_prompted_tasks_from_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    from dlmkit.evaluation import CountdownPrompted, Sudoku4x4Prompted
    from tests.evaluation.stand_ins import CharTokenizer

    tables = {
        "org/countdown": {"input": ["30,100,93"], "output": ["23"]},
        "org/sudoku4": {
            "Puzzle": ["3102200002100320"],
            "Solution": ["3142243142131324"],
        },
    }
    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda repo_id, **kwargs: datasets.Dataset.from_dict(tables[repo_id]),
    )
    countdown = CountdownPrompted.from_hub(
        "org/countdown", revision=REVISION, split="test", tokenizer=CharTokenizer()
    )
    assert countdown.examples()[0]["numbers"] == [30, 100, 93]
    assert countdown.provenance()["repo_id"] == "org/countdown"
    sudoku = Sudoku4x4Prompted.from_hub(
        "org/sudoku4", revision=REVISION, split="test", tokenizer=CharTokenizer()
    )
    assert sudoku.puzzles == ["3102200002100320"]
    assert sudoku.provenance()["num_rows"] == 1


def test_sudoku_extreme_rows_from_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    puzzles, solutions = generate_sudoku(
        4, blanks=10, generator=torch.Generator().manual_seed(0)
    )
    # The columns and the blank of Sudoku-Extreme (Wang et al., 2025).
    local = datasets.Dataset.from_dict(
        {
            "question": [p.replace("0", ".") for p in puzzles],
            "answer": solutions,
            "rating": [0, 1, 2, 3],
        }
    )
    seen: list[dict] = []

    def fake(repo_id: str, **kwargs: object) -> datasets.Dataset:
        seen.append(kwargs)
        return local

    monkeypatch.setattr(datasets, "load_dataset", fake)
    # The 81-digit answers would be read as integers (and overflow) without
    # the column types.
    features = datasets.Features(
        {
            "question": datasets.Value("string"),
            "answer": datasets.Value("string"),
            "rating": datasets.Value("int64"),
        }
    )
    task = SudokuInfilling.from_hub(
        "org/sudoku",
        revision=REVISION,
        split="test",
        puzzle_column="question",
        solution_column="answer",
        rows=[3, 0],
        blank=".",
        dataset_options={"features": features},
    )
    assert seen == [{"revision": REVISION, "split": "test", "features": features}]
    assert [e["puzzle"] for e in task.examples()] == [puzzles[3], puzzles[0]]
    data = task.provenance()
    assert data["num_rows"] == 4 and data["num_selected_rows"] == 2
