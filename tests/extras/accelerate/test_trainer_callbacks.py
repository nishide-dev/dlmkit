"""What the callbacks and the collator do in a run of ``DiffusionTrainer`` on a
tiny MDLM: the per-step seeds, saving and reloading, prompt-completion data,
the moving average of the weights, resuming, and gradient checkpointing."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import TrainerCallback, TrainingArguments
from transformers.modeling_layers import GradientCheckpointingLayer

from dlmkit.methods import DiffusionMethod, llada_method, mdlm_method
from dlmkit.models import MDLM, LLaDAModelLM, MDLMConfig
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.objectives import MDLMObjective
from dlmkit.training import (
    DiffusionCollator,
    DiffusionTrainer,
    EMATrainerCallback,
    StepSeedCallback,
    derive_seed,
)
from dlmkit.types import LossOutput

VOCAB = 32  # the mask token is 31


def model(dropout: float = 0.0) -> MDLM:
    torch.manual_seed(0)
    config = MDLMConfig(
        vocab_size=VOCAB, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16,
        dropout=dropout,
    )  # fmt: skip
    return MDLM(config)


def trainer_of(
    trained: torch.nn.Module, method: DiffusionMethod | None = None, **options: Any
) -> DiffusionTrainer:
    """``DiffusionTrainer`` with the collator; the method of :func:`model`
    unless another is given."""
    options.setdefault("data_collator", DiffusionCollator(pad_token_id=0))
    return DiffusionTrainer(
        trained, method or mdlm_method(mask_token_id=VOCAB - 1), **options
    )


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


def train(path: Path, *, seed: int = 0, **options: Any) -> MDLM:
    trained = model(dropout=0.1)
    trainer_of(
        trained,
        args=arguments(path, seed=seed, **options),
        train_dataset=dataset(),
        callbacks=[StepSeedCallback()],
    ).train()
    return trained


def test_trainer_trains_and_save_model_reloads(tmp_path: Path) -> None:
    initial = state(model())
    trained = model()
    trainer = trainer_of(
        trained,
        args=arguments(tmp_path),
        train_dataset=dataset(),
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    assert trainer.state.global_step == 4
    assert not same(state(trained), initial)
    trainer.save_model(str(tmp_path / "saved"))
    reloaded = MDLM.from_pretrained(tmp_path / "saved")
    assert same(state(reloaded), state(trained))


def test_two_runs_with_one_seed_give_identical_weights(tmp_path: Path) -> None:
    first = state(train(tmp_path / "a"))
    second = state(train(tmp_path / "b"))
    other = state(train(tmp_path / "c", seed=1))
    assert same(first, second)
    assert not same(first, other)


def test_each_step_starts_from_the_seed_of_its_step(tmp_path: Path) -> None:
    class Spy(MDLMObjective):
        def forward(self, *args: Any, **kwargs: Any) -> LossOutput:
            draws.append(float(torch.rand(())))
            return super().forward(*args, **kwargs)

    draws: list[float] = []
    trainer_of(
        model(),
        mdlm_method(mask_token_id=VOCAB - 1, objective=Spy()),
        args=arguments(tmp_path, max_steps=3, seed=5, gradient_accumulation_steps=2),
        train_dataset=dataset(),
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
    trainer_of(
        trained,
        args=arguments(tmp_path / "b", seed=0),
        train_dataset=dataset(),
        callbacks=[StepSeedCallback(seed=9)],
    ).train()
    assert not same(first, state(trained))


def test_prompt_completion_fine_tuning(tmp_path: Path) -> None:
    examples = [
        {"prompt_ids": [1, 2, 3, i % 30], "completion_ids": [4, 5, (i + 6) % 30]}
        for i in range(12)
    ]
    method = mdlm_method(mask_token_id=VOCAB - 1)
    seen: list[tuple[Tensor, Tensor | None]] = []
    loss = method.loss

    def recording(
        model: torch.nn.Module,
        batch: Mapping[str, Tensor],
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        seen.append((batch["input_ids"], batch.get("labels")))
        return loss(model, batch, generator)

    method.loss = recording
    trainer_of(
        model(),
        method,
        args=arguments(tmp_path, max_steps=2, remove_unused_columns=False),
        train_dataset=Examples(examples),
    ).train()
    assert len(seen) == 2
    for input_ids, labels in seen:
        assert labels is not None
        assert bool((labels[:, :4] == -100).all())
        assert torch.equal(labels[:, 4:], input_ids[:, 4:])


class _StepWeights(TrainerCallback):
    """Records the weights after every optimizer step."""

    def __init__(self) -> None:
        self.weights: list[dict[str, Tensor]] = []

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        weights = kwargs["model"].state_dict()
        self.weights.append({k: v.detach().clone() for k, v in weights.items()})


def test_the_average_follows_every_optimizer_step(tmp_path: Path) -> None:
    trained = model(dropout=0.1)
    initial = state(trained)
    ema = EMATrainerCallback(decay=0.9)
    recorder = _StepWeights()
    trainer_of(
        trained,
        args=arguments(tmp_path, max_steps=3, gradient_accumulation_steps=2),
        train_dataset=dataset(),
        # The recorder runs after the average's update: both see the same weights.
        callbacks=[StepSeedCallback(), ema, recorder],
    ).train()
    assert len(recorder.weights) == 3
    expected = {name: value.float() for name, value in initial.items()}
    for weights in recorder.weights:
        for name, value in weights.items():
            expected[name].lerp_(value.float(), 1 - 0.9)
    assert ema.average is not None
    assert same(ema.average, expected)
    assert not same(ema.average, {k: v.float() for k, v in state(trained).items()})


def test_ema_weights_swaps_the_average_in_and_back(tmp_path: Path) -> None:
    trained = model()
    ema = EMATrainerCallback(decay=0.5)
    trainer_of(
        trained,
        args=arguments(tmp_path, max_steps=2),
        train_dataset=dataset(),
        callbacks=[ema],
    ).train()
    training = state(trained)
    assert ema.average is not None
    with ema.ema_weights(trained):
        inside = state(trained)
    assert same(inside, ema.average)
    assert same(state(trained), training)
    with pytest.raises(RuntimeError, match="inside"), ema.ema_weights(trained):
        raise RuntimeError("inside")
    assert same(state(trained), training)


def test_ema_weights_restores_a_model_moved_inside_the_block(tmp_path: Path) -> None:
    # Lightning's validate moves the model to the accelerator and back, which
    # replaces the parameters' tensors; the training weights must still return.
    trained = model()
    ema = EMATrainerCallback(decay=0.5)
    trainer_of(
        trained,
        args=arguments(tmp_path, max_steps=2),
        train_dataset=dataset(),
        callbacks=[ema],
    ).train()
    training = state(trained)
    with ema.ema_weights(trained):
        trained.to(torch.float64)
    trained.to(torch.float32)
    assert same(state(trained), training)


def test_a_failed_swap_leaves_every_weight_unchanged(tmp_path: Path) -> None:
    trained = model()
    ema = EMATrainerCallback(decay=0.5)
    trainer_of(
        trained,
        args=arguments(tmp_path, max_steps=2),
        train_dataset=dataset(),
        callbacks=[ema],
    ).train()
    assert ema.average is not None
    # A model with one entry more than the average, last in its state_dict:
    # the swap fails after the other weights were overwritten.
    list(trained.modules())[-1].register_buffer("extra", torch.zeros(3))
    assert list(trained.state_dict())[-1].endswith("extra")
    training = state(trained)
    with pytest.raises(KeyError, match="extra"), ema.ema_weights(trained):
        pass
    assert same(state(trained), training)


def test_the_average_of_bf16_weights_is_kept_in_float32(tmp_path: Path) -> None:
    trained = model().to(torch.bfloat16)
    initial = state(trained)
    ema = EMATrainerCallback()  # decay 0.9999: a bf16 average would not move
    trainer_of(
        trained,
        args=arguments(tmp_path, max_steps=3, learning_rate=0.1),
        train_dataset=dataset(),
        callbacks=[ema],
    ).train()
    assert ema.average is not None
    moved = [
        name
        for name, value in ema.average.items()
        if value.dtype == torch.float32
        and not torch.equal(value, initial[name].float())
    ]
    assert moved
    assert all(
        value.dtype == torch.float32
        for name, value in ema.average.items()
        if initial[name].is_floating_point()
    )


def test_a_resumed_run_without_its_average_is_refused(tmp_path: Path) -> None:
    def trainer(callbacks: list[TrainerCallback]) -> DiffusionTrainer:
        return trainer_of(
            model(),
            args=arguments(tmp_path, max_steps=2, save_strategy="steps", save_steps=1),
            train_dataset=dataset(),
            callbacks=callbacks,
        )

    trainer([]).train()
    resumed = trainer([EMATrainerCallback()])
    resumed.args.max_steps = 3
    with pytest.raises(ValueError, match="average"):
        resumed.train(resume_from_checkpoint=str(tmp_path / "checkpoint-2"))


def test_the_decay_must_be_in_the_unit_interval() -> None:
    with pytest.raises(ValueError, match="decay"):
        EMATrainerCallback(decay=1.5)


def test_evaluate_reports_the_loss_of_plain_sequences(tmp_path: Path) -> None:
    trainer = trainer_of(
        model(),
        args=arguments(tmp_path),
        eval_dataset=dataset(8),
    )
    assert trainer.label_names == ["labels"]
    metrics = trainer.evaluate()
    assert "eval_loss" in metrics
    assert torch.isfinite(torch.tensor(metrics["eval_loss"]))


def test_labels_of_plain_sequences_leave_training_unchanged(tmp_path: Path) -> None:
    collate = DiffusionCollator(pad_token_id=0)

    def without_labels(examples: list[dict[str, list[int]]]) -> dict[str, Tensor]:
        batch = collate(examples)
        del batch["labels"]
        return batch

    weights = []
    for name, collator in (("labels", collate), ("plain", without_labels)):
        trained = model(dropout=0.1)
        trainer_of(
            trained,
            args=arguments(tmp_path / name),
            train_dataset=dataset(),
            data_collator=collator,
            callbacks=[StepSeedCallback()],
        ).train()
        weights.append(state(trained))
    assert same(weights[0], weights[1])


class _Recording(DiffusionCollator):
    """Records the input ids of every batch it makes."""

    def __init__(self) -> None:
        super().__init__(pad_token_id=0)
        self.batches: list[list[list[int]]] = []

    def __call__(self, examples: Any) -> dict[str, Tensor]:
        batch = super().__call__(examples)
        self.batches.append(batch["input_ids"].tolist())
        return batch


@pytest.mark.parametrize("step_seeds", [True, False], ids=["step-seeds", "no-callback"])
@pytest.mark.parametrize(
    "stop",
    [
        pytest.param(1, id="mid-epoch"),
        pytest.param(2, id="end-of-epoch"),
        pytest.param(3, id="mid-second-epoch"),
    ],
)
def test_a_resumed_run_reads_the_batches_and_gives_the_weights_of_an_uninterrupted_one(
    tmp_path: Path, stop: int, step_seeds: bool
) -> None:
    # Nothing beyond Trainer's own saving and resuming: it skips the batches
    # an interrupted run read and restores the generators from the
    # checkpoint. Sixteen examples in batches of four, two batches per
    # optimizer step: two steps per epoch, and the order changes every epoch.
    def run(max_steps: int, checkpoint: str | None = None) -> tuple[Any, _Recording]:
        trained = model(dropout=0.1)
        collator = _Recording()
        trainer_of(
            trained,
            args=arguments(
                tmp_path / "out",
                max_steps=max_steps,
                gradient_accumulation_steps=2,
                save_strategy="steps",
                save_steps=1,
            ),
            train_dataset=dataset(),
            data_collator=collator,
            callbacks=[StepSeedCallback()] if step_seeds else [],
        ).train(resume_from_checkpoint=checkpoint)
        return trained, collator

    uninterrupted, read = run(6)
    resumed, resumed_read = run(6, str(tmp_path / "out" / f"checkpoint-{stop}"))
    assert resumed_read.batches == read.batches[2 * stop :]
    assert same(state(resumed), state(uninterrupted))


def test_trainer_enables_gradient_checkpointing_of_the_network(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    trained = LLaDAModelLM(
        LLaDAConfig(
            d_model=32, n_layers=2, n_heads=4, n_kv_heads=4, mlp_hidden_size=48,
            embedding_size=VOCAB, vocab_size=VOCAB, max_sequence_length=64,
            mask_token_id=VOCAB - 1, pad_token_id=None, eos_token_id=None,
        )
    )  # fmt: skip
    initial = state(trained)
    trainer = trainer_of(
        trained,
        llada_method(mask_token_id=VOCAB - 1),
        args=arguments(tmp_path, activation_checkpointing=True),
        train_dataset=dataset(),
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    layers = [
        module
        for module in trained.modules()
        if isinstance(module, GradientCheckpointingLayer)
    ]
    assert layers and all(layer.gradient_checkpointing for layer in layers)
    assert trainer.state.global_step == 4
    assert not same(state(trained), initial)
