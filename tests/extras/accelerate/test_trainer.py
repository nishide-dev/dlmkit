"""transformers' ``Trainer`` trains a composed model without a subclass: the
collator, the per-step seeds, saving and reloading, prompt-completion data."""

from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    StepSeedCallback,
    derive_seed,
)

VOCAB = 32  # the mask token is 31


def model(dropout: float = 0.0) -> DiffusionLanguageModel:
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=VOCAB, hidden_size=32, num_layers=2, num_heads=2, cond_dim=16,
        dropout=dropout,
    )  # fmt: skip
    return DiffusionLanguageModel(config)


class Examples(Dataset[dict[str, list[int]]]):
    """A map-style dataset of ready-made examples."""

    def __init__(self, examples: list[dict[str, list[int]]]) -> None:
        self.examples = examples

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]

    def __len__(self) -> int:
        return len(self.examples)


def dataset(count: int = 16) -> Examples:
    """Sequences of different lengths that count up from their own start."""
    return Examples(
        [
            {"input_ids": [(7 * i + k) % 30 for k in range(6 + i % 5)]}
            for i in range(count)
        ]
    )


def arguments(path: Path, **options: Any) -> TrainingArguments:
    values: dict[str, Any] = {
        "output_dir": str(path),
        "max_steps": 4,
        "per_device_train_batch_size": 4,
        "learning_rate": 1e-2,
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


def state(module: torch.nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def same(a: dict[str, Tensor], b: dict[str, Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def train(path: Path, *, seed: int = 0, **options: Any) -> DiffusionLanguageModel:
    trained = model(dropout=0.1)
    Trainer(
        model=trained,
        args=arguments(path, seed=seed, **options),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        callbacks=[StepSeedCallback()],
    ).train()
    return trained


def test_trainer_trains_and_save_model_reloads(tmp_path: Path) -> None:
    initial = state(model())
    trained = model()
    trainer = Trainer(
        model=trained,
        args=arguments(tmp_path),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    assert trainer.state.global_step == 4
    assert not same(state(trained), initial)
    trainer.save_model(str(tmp_path / "saved"))
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path / "saved")
    assert same(state(reloaded), state(trained))
    assert reloaded.config.objective == trained.config.objective


def test_two_runs_with_one_seed_give_identical_weights(tmp_path: Path) -> None:
    first = state(train(tmp_path / "a"))
    second = state(train(tmp_path / "b"))
    other = state(train(tmp_path / "c", seed=1))
    assert same(first, second)
    assert not same(first, other)


def test_each_step_starts_from_the_seed_of_its_step(tmp_path: Path) -> None:
    draws: list[float] = []

    class Spy(DiffusionLanguageModel):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            draws.append(float(torch.rand(())))
            return super().forward(*args, **kwargs)

    torch.manual_seed(0)
    spy = Spy(model().config)
    Trainer(
        model=spy,
        args=arguments(
            tmp_path,
            max_steps=3,
            seed=5,
            gradient_accumulation_steps=2,
            # The spy's forward takes *args and **kwargs; Trainer would drop
            # every column it does not name.
            remove_unused_columns=False,
        ),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        callbacks=[StepSeedCallback()],
    ).train()
    expected = []
    for step in range(3):
        torch.manual_seed(derive_seed("train", 5, step, 0, "default"))
        expected.append(float(torch.rand(())))
    # The first micro-batch of each step draws first from the seeded state.
    assert draws[0::2] == expected
    assert len(draws) == 6


def test_the_callback_seed_overrides_the_arguments(tmp_path: Path) -> None:
    assert StepSeedCallback(3).seed == 3
    first = state(train(tmp_path / "a"))
    trained = model(dropout=0.1)
    Trainer(
        model=trained,
        args=arguments(tmp_path / "b", seed=0),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        callbacks=[StepSeedCallback(seed=9)],
    ).train()
    assert not same(first, state(trained))


def test_prompt_completion_fine_tuning(tmp_path: Path) -> None:
    examples = [
        {"prompt_ids": [1, 2, 3, i % 30], "completion_ids": [4, 5, (i + 6) % 30]}
        for i in range(12)
    ]
    trained = model()
    seen: list[tuple[Tensor, Tensor | None]] = []
    forward = trained.forward

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append((kwargs["input_ids"], kwargs.get("labels")))
        return forward(*args, **kwargs)

    trained.forward = recording
    Trainer(
        model=trained,
        args=arguments(tmp_path, max_steps=2, remove_unused_columns=False),
        train_dataset=Examples(examples),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
    ).train()
    assert len(seen) == 2
    for input_ids, labels in seen:
        assert labels is not None
        assert bool((labels[:, :4] == -100).all())
        assert torch.equal(labels[:, 4:], input_ids[:, 4:])


def test_evaluate_reports_the_loss_of_plain_sequences(tmp_path: Path) -> None:
    # Trainer computes an evaluation loss only for a batch that holds every
    # name of its label_names (``labels``, read from forward's signature).
    trainer = Trainer(
        model=model(),
        args=arguments(tmp_path),
        eval_dataset=dataset(8),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
    )
    assert trainer.label_names == ["labels"]
    metrics = trainer.evaluate()
    assert "eval_loss" in metrics
    assert torch.isfinite(torch.tensor(metrics["eval_loss"]))


def test_labels_of_plain_sequences_leave_training_unchanged(tmp_path: Path) -> None:
    collate = DiffusionLanguageModelCollator(pad_token_id=0)

    def without_labels(examples: list[dict[str, list[int]]]) -> dict[str, Tensor]:
        batch = collate(examples)
        del batch["labels"]
        return batch

    weights = []
    for name, collator in (("labels", collate), ("plain", without_labels)):
        trained = model(dropout=0.1)
        Trainer(
            model=trained,
            args=arguments(tmp_path / name),
            train_dataset=dataset(),
            data_collator=collator,
            callbacks=[StepSeedCallback()],
        ).train()
        weights.append(state(trained))
    assert same(weights[0], weights[1])
