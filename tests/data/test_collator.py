"""DiffusionLanguageModelCollator: padding, attention masks, labels for context."""

import pytest
import torch

from dlmkit.data import DiffusionLanguageModelCollator
from dlmkit.models import DiffusionLanguageModel, mdlm_config


def test_sequences_are_padded_on_the_right() -> None:
    batch = DiffusionLanguageModelCollator(pad_token_id=9)(
        [{"input_ids": [1, 2, 3]}, {"input_ids": torch.tensor([4])}]
    )
    assert set(batch) == {"input_ids", "attention_mask"}
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 9, 9]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["input_ids"].dtype == batch["attention_mask"].dtype == torch.long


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
