"""DiffusionLanguageModelCollator: padding, attention masks, labels for context."""

import pytest
import torch

from dlmkit.data import DiffusionLanguageModelCollator
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from tests.support.bits import assert_same_bits


def test_sequences_are_padded_on_the_right() -> None:
    batch = DiffusionLanguageModelCollator(pad_token_id=9)(
        [{"input_ids": [1, 2, 3]}, {"input_ids": torch.tensor([4])}]
    )
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 9, 9]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    # Plain sequences are labelled with their own tokens, as transformers'
    # Trainer computes an evaluation loss only for a batch with labels.
    assert batch["labels"].tolist() == [[1, 2, 3], [4, -100, -100]]
    assert (
        batch["input_ids"].dtype
        == batch["attention_mask"].dtype
        == batch["labels"].dtype
        == torch.long
    )


def test_a_prompt_is_context() -> None:
    batch = DiffusionLanguageModelCollator(pad_token_id=0)(
        [
            {"prompt_ids": [5, 6], "completion_ids": [7]},
            {"prompt_ids": [1], "completion_ids": [2, 3, 4]},
        ]
    )
    assert batch["input_ids"].tolist() == [[5, 6, 7, 0], [1, 2, 3, 4]]
    assert batch["labels"].tolist() == [[-100, -100, 7, -100], [-100, 2, 3, 4]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]


def test_given_labels_are_kept_and_others_take_their_tokens() -> None:
    batch = DiffusionLanguageModelCollator(pad_token_id=0)(
        [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [4, 5], "other": "dropped"},
        ]
    )
    assert batch["labels"].tolist() == [[-100, 2, 3], [4, 5, -100]]


def test_the_batch_trains_the_model_with_the_prompt_as_context() -> None:
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    batch = collate([{"prompt_ids": [1, 2], "completion_ids": [3, 4, 5]}] * 2)
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        mdlm_config(vocab_size=8, hidden_size=16, num_layers=1, num_heads=2,
                    cond_dim=8)
    )  # fmt: skip
    out = model(**batch, generator=torch.Generator().manual_seed(0))
    assert out.loss is not None and bool(torch.isfinite(out.loss))


def test_labels_of_plain_sequences_train_as_no_labels() -> None:
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    batch = collate([{"input_ids": [1, 2, 3, 4, 5]}, {"input_ids": [6, 5]}])
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        mdlm_config(vocab_size=8, hidden_size=16, num_layers=1, num_heads=2,
                    cond_dim=8)
    )  # fmt: skip
    outputs = []
    following = []
    for labels in (batch["labels"], None):
        generator = torch.Generator().manual_seed(0)
        outputs.append(
            model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=labels,
                generator=generator,
            )
        )
        following.append(torch.rand(4, generator=generator))
    with_labels, without = outputs
    assert with_labels.loss is not None and without.loss is not None
    assert torch.equal(with_labels.loss, without.loss)
    assert with_labels.metrics is not None and without.metrics is not None
    assert with_labels.metrics.keys() == without.metrics.keys()
    for name, value in with_labels.metrics.items():
        assert torch.equal(value, without.metrics[name]), name
    assert torch.equal(following[0], following[1])


@pytest.mark.parametrize(
    ("examples", "message"),
    [
        ([], "no examples"),
        ([{"labels": [1]}], "needs input_ids"),
        ([{"prompt_ids": [1]}], "needs input_ids"),
        ([{"completion_ids": [1]}], "needs input_ids"),
        ([{"input_ids": [1, 2], "labels": [1]}], "1 labels for 2 input ids"),
        ([{"input_ids": torch.zeros(2, 2, dtype=torch.long)}], "one sequence"),
    ],
)
def test_malformed_examples_are_rejected(examples: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DiffusionLanguageModelCollator(pad_token_id=0)(examples)


@pytest.mark.parametrize(("pad", "error"), [(-1, ValueError), (True, TypeError)])
def test_the_pad_id_is_a_non_negative_integer(pad: int, error: type[Exception]) -> None:
    with pytest.raises(error):
        DiffusionLanguageModelCollator(pad_token_id=pad)


def test_the_training_package_gives_the_same_class() -> None:
    import dlmkit.training

    assert (
        dlmkit.training.DiffusionLanguageModelCollator is DiffusionLanguageModelCollator
    )


# A datasets.Dataset holding examples of several forms gives every row every
# column, with None where the example has none; the collator reads a key
# given as None as a key that is absent.

NONE_FILLED = [
    (
        {"input_ids": [1, 2, 3]},
        {"input_ids": [1, 2, 3], "labels": None, "prompt_ids": None,
         "completion_ids": None},
    ),
    (
        {"input_ids": [4, 5], "labels": [-100, 5]},
        {"input_ids": [4, 5], "labels": [-100, 5], "prompt_ids": None,
         "completion_ids": None},
    ),
    (
        {"prompt_ids": [6], "completion_ids": [7, 8]},
        {"input_ids": None, "labels": None, "prompt_ids": [6],
         "completion_ids": [7, 8]},
    ),
]  # fmt: skip


@pytest.mark.parametrize(
    "picked",
    [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2], [2, 1, 0]],
    ids=lambda picked: "-".join(map(str, picked)),
)
def test_a_key_given_as_none_is_an_absent_key(picked: list[int]) -> None:
    collate = DiffusionLanguageModelCollator(pad_token_id=9)
    expected = collate([NONE_FILLED[i][0] for i in picked])
    actual = collate([NONE_FILLED[i][1] for i in picked])
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert_same_bits(actual[key], value, key)


@pytest.mark.parametrize(
    ("absent", "none_filled"),
    [
        ({"labels": [1]}, {"input_ids": None, "labels": [1]}),
        ({"prompt_ids": [1]}, {"prompt_ids": [1], "completion_ids": None}),
        ({"completion_ids": [1]}, {"input_ids": None, "completion_ids": [1]}),
        (
            {"input_ids": [1], "prompt_ids": [2]},
            {"input_ids": [1], "prompt_ids": [2], "completion_ids": None},
        ),
        (
            {"input_ids": [1, 2], "labels": [1]},
            {"input_ids": [1, 2], "labels": [1], "prompt_ids": None},
        ),
    ],
)
def test_keys_given_as_none_are_refused_as_absent_keys(
    absent: dict, none_filled: dict
) -> None:
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    with pytest.raises(ValueError) as without_none:
        collate([{"input_ids": [3]}, absent])
    with pytest.raises(ValueError) as with_none:
        collate([{"input_ids": [3]}, none_filled])
    # The same refusal; the message also names the keys given as None.
    assert str(with_none.value).startswith(str(without_none.value))


@pytest.mark.parametrize(
    "example",
    [
        {"input_ids": None},
        {"input_ids": None, "labels": None, "prompt_ids": None,
         "completion_ids": None},
        {"prompt_ids": None, "completion_ids": None},
    ],
)  # fmt: skip
def test_a_required_key_given_as_none_is_named(example: dict) -> None:
    with pytest.raises(ValueError, match="needs input_ids") as refused:
        DiffusionLanguageModelCollator(pad_token_id=0)([example])
    message = str(refused.value)
    assert "got []" in message
    for key in example:
        assert repr(key) in message.split("None for", 1)[1]


@pytest.mark.parametrize(
    ("example", "error", "name"),
    [
        ({"input_ids": [1, None, 2]}, TypeError, "input_ids"),
        ({"input_ids": [1, 2], "labels": [None, 2]}, TypeError, "labels"),
        ({"prompt_ids": [1], "completion_ids": [None]}, TypeError, "completion_ids"),
        ({"input_ids": torch.tensor([1.0, float("nan")])}, ValueError, "input_ids"),
    ],
)
def test_a_none_inside_a_sequence_is_refused_by_name(
    example: dict, error: type[Exception], name: str
) -> None:
    # A None (or, from datasets' torch format, a NaN) inside a sequence is
    # not a missing key: no form has a sequence with holes.
    with pytest.raises(error, match=f"{name} of example 1 must hold token ids"):
        DiffusionLanguageModelCollator(pad_token_id=0)([{"input_ids": [3]}, example])


@pytest.mark.parametrize(
    ("example", "error"),
    [
        ({"input_ids": ["bad"]}, ValueError),
        ({"input_ids": torch.tensor([1.0, float("inf")])}, OverflowError),
        ({"input_ids": [1], "labels": [object()]}, TypeError),
    ],
)
def test_what_int_refuses_is_named_with_its_type_kept(
    example: dict, error: type[Exception]
) -> None:
    # Without None too, a conversion failure names the key and the example
    # and keeps the type that int() raised.
    with pytest.raises(error, match="of example 0 must hold token ids"):
        DiffusionLanguageModelCollator(pad_token_id=0)([example])


@pytest.mark.parametrize(
    ("refused_before", "read_as"),
    [
        # An incomplete prompt form beside input_ids: was refused.
        ({"input_ids": [1, 2], "prompt_ids": None}, {"input_ids": [1, 2]}),
        ({"input_ids": [1, 2], "completion_ids": None}, {"input_ids": [1, 2]}),
        # Labels given as None: was a TypeError.
        ({"input_ids": [1, 2], "labels": None}, {"input_ids": [1, 2]}),
        # Labels with an incomplete prompt form given as None: was refused.
        (
            {"input_ids": [1, 2], "labels": [-100, 2], "completion_ids": None},
            {"input_ids": [1, 2], "labels": [-100, 2]},
        ),
    ],
)
def test_examples_refused_only_for_a_none_key_are_read_by_their_other_keys(
    refused_before: dict, read_as: dict
) -> None:
    # The rule's consequence for plain mappings: what was refused or failed
    # only because of a key given as None is now read by its other keys. In
    # particular labels given as None do not restrict the loss.
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    actual, expected = collate([refused_before]), collate([read_as])
    for key, value in expected.items():
        assert_same_bits(actual[key], value, key)
