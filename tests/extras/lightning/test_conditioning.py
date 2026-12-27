"""The Lightning module trains a class-conditional model: the module gives the
whole batch to the method's loss, so a batch key that the objective takes
reaches it, and through its states the network. The
collator keeps only the token inputs, so a wrapper adds the key to the
batch."""

from pathlib import Path

import lightning as L
import torch
from torch import Tensor

from dlmkit.training import DiffusionCollator, DiffusionModule
from tests.support.class_conditional import (
    conditional_method,
    letters,
    second_letter_accuracy,
)


def batches(count: int, size: int = 32) -> list[dict[str, Tensor]]:
    collate = DiffusionCollator(pad_token_id=0)
    data = torch.Generator().manual_seed(0)
    out = []
    for _ in range(count):
        labels = torch.randint(0, 2, (size,), generator=data)
        batch = collate([{"input_ids": row} for row in letters(labels, data)])
        batch["label"] = labels
        out.append(batch)
    return out


def test_the_module_passes_the_label_and_the_model_learns_it(tmp_path: Path) -> None:
    model = conditional_method()
    received: list[Tensor | None] = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: (
            received.append(kwargs.get("class_labels")) if module.training else None
        ),
        with_kwargs=True,
    )
    train = batches(150)
    trainer = L.Trainer(
        max_steps=150,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    module = DiffusionModule(model.network, model.method, seed=0, learning_rate=1e-2)
    # Not a DataLoader, so Lightning does not ask for loader workers.
    trainer.fit(module, iter(train), iter(batches(1)))
    assert len(received) == 150
    for got, batch in zip(received, train, strict=True):
        assert got is not None and torch.equal(got, batch["label"])
    labels = torch.arange(64) % 2
    model.eval()
    assert second_letter_accuracy(model, labels, labels) == 1.0
    assert second_letter_accuracy(model, labels, 1 - labels) == 0.0
