"""transformers' ``Trainer`` trains a composed model without a subclass: the
collator, the per-step seeds, saving and reloading, prompt-completion data,
and the moving average of the weights."""

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.modeling_layers import GradientCheckpointingLayer

from dlmkit.models import DiffusionLanguageModel, LLaDAConfig, llada_config, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    EMATrainerCallback,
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
    Trainer(
        model=trained,
        args=arguments(tmp_path, max_steps=3, gradient_accumulation_steps=2),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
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
    Trainer(
        model=trained,
        args=arguments(tmp_path, max_steps=2),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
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
    Trainer(
        model=trained,
        args=arguments(tmp_path, max_steps=2),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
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
    Trainer(
        model=trained,
        args=arguments(tmp_path, max_steps=2),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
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
    Trainer(
        model=trained,
        args=arguments(tmp_path, max_steps=3, learning_rate=0.1),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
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
    def trainer(callbacks: list[TrainerCallback]) -> Trainer:
        return Trainer(
            model=model(),
            args=arguments(tmp_path, max_steps=2, save_strategy="steps", save_steps=1),
            train_dataset=dataset(),
            data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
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


class _Recording(DiffusionLanguageModelCollator):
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
        Trainer(
            model=trained,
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


# The argument's name from transformers 5.23.0, which deprecates the older
# one; the older one is the only name before 5.23.0.
CHECKPOINTING = (
    "activation_checkpointing"
    if "activation_checkpointing" in TrainingArguments.__dataclass_fields__
    else "gradient_checkpointing"
)


def test_trainer_enables_gradient_checkpointing_through_the_composed_model(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    network = LLaDAConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, mask_token_id=VOCAB - 1, pad_token_id=None,
        eos_token_id=None,
    )  # fmt: skip
    trained = DiffusionLanguageModel(llada_config(network=network))
    initial = state(trained)
    trainer = Trainer(
        model=trained,
        args=arguments(tmp_path, **{CHECKPOINTING: True}),
        train_dataset=dataset(),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    layers = [
        module
        for module in trained.network.modules()
        if isinstance(module, GradientCheckpointingLayer)
    ]
    assert layers and all(layer.gradient_checkpointing for layer in layers)
    assert trainer.state.global_step == 4
    assert not same(state(trained), initial)
