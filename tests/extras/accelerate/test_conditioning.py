"""transformers' ``Trainer`` trains a class-conditional model: a batch key
that the objective takes reaches it through the model's ``forward``.

``Trainer`` keeps the dataset columns that the model's ``forward`` names, plus
``label``, ``label_ids`` and ``TrainingArguments.label_names``; the model's
``forward`` names its extra inputs only as ``**kwargs``, so a key with another
name is dropped unless ``remove_unused_columns=False``. The collator keeps
only the token inputs, so a wrapper adds the key to the batch.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from dlmkit.objectives import DenoisingModel
from dlmkit.registry import register
from dlmkit.training import DiffusionLanguageModelCollator, StepSeedCallback
from dlmkit.types import LossOutput
from tests.support.conditioning import (
    LabeledMDLM,
    conditional_model,
    letters,
    second_letter_accuracy,
)


class Examples(Dataset[dict[str, Any]]):
    """A map-style dataset of ready-made examples."""

    def __init__(self, examples: list[dict[str, Any]]) -> None:
        self.examples = examples

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]

    def __len__(self) -> int:
        return len(self.examples)


def examples(count: int, key: str = "label") -> Examples:
    data = torch.Generator().manual_seed(0)
    labels = torch.randint(0, 2, (count,), generator=data)
    rows = letters(labels, data)
    return Examples(
        [
            {"input_ids": row.tolist(), key: int(label)}
            for row, label in zip(rows, labels, strict=True)
        ]
    )


def collate_with(key: str):
    collate = DiffusionLanguageModelCollator(pad_token_id=0)

    def collate_labelled(rows: Sequence[Mapping[str, Any]]) -> dict[str, Tensor]:
        batch = collate(rows)
        if all(key in row for row in rows):
            batch[key] = torch.tensor([row[key] for row in rows])
        return batch

    return collate_labelled


def arguments(path: Path, **options: Any) -> TrainingArguments:
    values: dict[str, Any] = {
        "output_dir": str(path),
        "max_steps": 150,
        "per_device_train_batch_size": 32,
        "learning_rate": 1e-2,
        "lr_scheduler_type": "constant",
        "seed": 0,
        "use_cpu": True,
        "report_to": [],
        "save_strategy": "no",
        "logging_strategy": "no",
        "disable_tqdm": True,
        "dataloader_num_workers": 0,
        **options,
    }
    return TrainingArguments(**values)


def test_trainer_passes_the_label_column_and_the_model_learns_it(
    tmp_path: Path,
) -> None:
    model = conditional_model()
    received: list[Tensor | None] = []
    model.register_forward_pre_hook(
        lambda module, args, kwargs: received.append(kwargs.get("label")),
        with_kwargs=True,
    )
    trainer = Trainer(
        model=model,
        # The default remove_unused_columns: Trainer keeps a column named label.
        args=arguments(tmp_path),
        train_dataset=examples(512),
        data_collator=collate_with("label"),
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    assert len(received) == 150 and all(r is not None for r in received)
    labels = torch.arange(64) % 2
    model.eval()
    assert second_letter_accuracy(model, labels, labels) == 1.0
    assert second_letter_accuracy(model, labels, 1 - labels) == 0.0


@register("test_class_id_mdlm")
class _ClassIdMDLM(LabeledMDLM):
    """The same objective, which also takes the label as ``class_id``."""

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
        label: Tensor | None = None,
        class_id: Tensor | None = None,
    ) -> LossOutput:
        return super().forward(
            model,
            input_ids,
            attention_mask,
            generator=generator,
            target_mask=target_mask,
            label=label if class_id is None else class_id,
        )


@pytest.mark.parametrize("keep", [False, True])
def test_another_column_name_needs_remove_unused_columns_false(
    tmp_path: Path, keep: bool
) -> None:
    model = conditional_model().swap(objective=_ClassIdMDLM())
    received: list[Tensor | None] = []
    model.register_forward_pre_hook(
        lambda module, args, kwargs: received.append(kwargs.get("class_id")),
        with_kwargs=True,
    )
    options: dict[str, Any] = {"max_steps": 2}
    if keep:
        options["remove_unused_columns"] = False
    trainer = Trainer(
        model=model,
        args=arguments(tmp_path, **options),
        train_dataset=examples(64, key="class_id"),
        data_collator=collate_with("class_id"),
    )
    trainer.train()
    if keep:
        assert len(received) == 2 and all(r is not None for r in received)
    else:
        # Dropped before the collator: the objective trains unconditioned.
        assert received == [None, None]
