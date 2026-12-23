"""``DiffusionLanguageModelCollator`` with the rows of one ``datasets.Dataset``
that holds examples of several forms.

Such a dataset gives every row every column, with ``None`` where the example
has none. The collator reads a key given as ``None`` as an absent key, so the
rows collate as the same examples written without those keys: the same
batches, bit for bit, and the same refusals."""

from typing import Any

import datasets
import pytest
import torch
from torch.utils.data import DataLoader

from dlmkit.data import DiffusionLanguageModelCollator
from tests.support.bits import assert_same_bits

COLUMNS = ("input_ids", "labels", "prompt_ids", "completion_ids")

FORMS: dict[str, list[dict[str, list[int]]]] = {
    "ids": [{"input_ids": [3, 4, 5, 6]}, {"input_ids": [7, 8]}],
    "labelled": [
        {"input_ids": [9, 10, 11], "labels": [-100, 10, 11]},
        {"input_ids": [12, 13, 14, 15, 16], "labels": [-100, -100, 14, 15, 16]},
    ],
    "prompt": [
        {"prompt_ids": [17, 18], "completion_ids": [19]},
        {"prompt_ids": [20], "completion_ids": [21, 22, 23, 24, 25]},
    ],
}

MIXES = [
    ("ids", "labelled"),
    ("ids", "prompt"),
    ("labelled", "prompt"),
    ("ids", "labelled", "prompt"),
]


def interleaved(forms: tuple[str, ...]) -> list[dict[str, list[int]]]:
    """The examples of the forms, one of each form in turn."""
    return [FORMS[form][i] for i in range(2) for form in forms]


def one_dataset(
    examples: list[dict[str, Any]], columns: tuple[str, ...] = COLUMNS
) -> datasets.Dataset:
    """The examples as the rows of one ``datasets.Dataset``, as Arrow stores
    them: every row has every column, ``None`` where the example has none."""
    dataset = datasets.Dataset.from_dict(
        {name: [example.get(name) for example in examples] for name in columns}
    )
    for row, example in zip(dataset, examples, strict=True):
        assert isinstance(row, dict)
        assert row == {name: example.get(name) for name in columns}
    return dataset


def assert_same_batch(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert list(actual) == list(expected) == ["input_ids", "attention_mask", "labels"]
    for key, value in expected.items():
        assert_same_bits(actual[key], value, key)


@pytest.mark.parametrize("forms", MIXES, ids="+".join)
@pytest.mark.parametrize("formatting", ["python", "torch"])
def test_the_rows_collate_as_the_examples(
    forms: tuple[str, ...], formatting: str
) -> None:
    examples = interleaved(forms)
    dataset = one_dataset(examples)
    if formatting == "torch":
        dataset = dataset.with_format("torch")
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    rows = [dataset[i] for i in range(len(dataset))]
    assert all(any(row[name] is None for name in COLUMNS) for row in rows), (
        "every row of a mixed dataset has a column of None"
    )
    assert_same_batch(collate(rows), collate(examples))


@pytest.mark.parametrize("forms", MIXES, ids="+".join)
def test_a_data_loader_of_the_dataset_gives_the_examples_batches(
    forms: tuple[str, ...],
) -> None:
    # A DataLoader reads a datasets.Dataset batch by batch (its __getitems__),
    # as Trainer's loader and a Lightning module's loader do.
    examples = interleaved(forms)
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    # datasets.Dataset is a map-style dataset by its methods, not a subclass
    # of torch's Dataset, which the DataLoader's annotation names.
    loader = DataLoader(
        one_dataset(examples),  # ty: ignore[invalid-argument-type]
        batch_size=3,
        collate_fn=collate,
    )
    loaded = list(loader)
    expected = [collate(examples[i : i + 3]) for i in range(0, len(examples), 3)]
    assert len(loaded) == len(expected)
    for actual, batch in zip(loaded, expected, strict=True):
        assert_same_batch(actual, batch)


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_column_of_none_for_every_row_is_absent(form: str) -> None:
    # A dataset of one form with the other columns (of Arrow's null type, as
    # nothing is in them) collates as the examples without those columns.
    examples = FORMS[form]
    dataset = one_dataset(examples)
    absent = [name for name in COLUMNS if all(e.get(name) is None for e in examples)]
    assert absent and all(dataset.features[name].dtype == "null" for name in absent)
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    assert_same_batch(collate(list(dataset)), collate(examples))


@pytest.mark.parametrize(
    ("example", "message"),
    [
        ({"labels": [1, 2]}, "needs input_ids"),
        ({"prompt_ids": [1]}, "needs input_ids"),
        ({"input_ids": [1], "prompt_ids": [2]}, "needs input_ids"),
        ({"input_ids": [1, 2], "labels": [1]}, "1 labels for 2 input ids"),
    ],
)
def test_the_rows_are_refused_as_the_examples(example: dict, message: str) -> None:
    # The malformed example after a well-formed one of each form: the
    # dataset's rows are refused with the error of the examples, whose
    # message also names the keys given as None.
    examples = [*interleaved(("ids", "labelled", "prompt")), example]
    rows = list(one_dataset(examples))
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    with pytest.raises(ValueError, match=message) as from_examples:
        collate(examples)
    with pytest.raises(ValueError, match=message) as from_rows:
        collate(rows)
    assert str(from_rows.value).startswith(str(from_examples.value))


def test_a_row_without_tokens_names_its_none_columns() -> None:
    rows = list(one_dataset([{"input_ids": [1, 2]}, {"labels": None}]))
    with pytest.raises(ValueError, match="example 1 needs input_ids") as refused:
        DiffusionLanguageModelCollator(pad_token_id=0)(rows)
    assert str(refused.value).endswith(
        "got []; None for ['completion_ids', 'input_ids', 'labels', 'prompt_ids']"
    )


def test_the_torch_format_of_a_none_inside_a_sequence_is_refused() -> None:
    # datasets' torch format reads a sequence with a None as a float tensor
    # with a NaN; it is refused by name, as a None in a list is.
    dataset = datasets.Dataset.from_dict({"input_ids": [[1, 2], [3, None]]})
    row = dataset.with_format("torch")[1]
    assert torch.isnan(row["input_ids"]).any()
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    with pytest.raises(ValueError, match="input_ids of example 0 must hold token ids"):
        collate([row])
    with pytest.raises(TypeError, match="input_ids of example 0 must hold token ids"):
        collate([dataset[1]])
