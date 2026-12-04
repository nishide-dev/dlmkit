"""A callback for transformers' ``Trainer``: per-step seeds."""

from typing import Any

import torch
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from dlmkit.training._seeds import derive_seed


class StepSeedCallback(TrainerCallback):
    """Seed torch's default generators at the start of every optimizer step
    from ``("train", seed, global step, process index, "default")``.

    ``Trainer`` calls the model as ``model(**batch)``, without a generator, so
    the objective draws its times and noise from torch's default generators.
    ``Trainer`` seeds them once with ``TrainingArguments.seed``, the same in
    every process, so the processes of a distributed run would draw the same
    numbers. With this callback each process draws its own, the draws of a
    step depend only on the seed, the step and the process (a resumed run
    draws what the uninterrupted one drew), and the micro-batches of one
    gradient accumulation group draw one after the other from the seeded
    state. ``Trainer`` itself needs no subclass::

        Trainer(model=model, args=args, train_dataset=dataset,
                data_collator=DiffusionLMCollator(pad_token_id),
                callbacks=[StepSeedCallback()])

    The generators are seeded with :func:`~dlmkit.training.derive_seed` of
    those parts through ``torch.manual_seed`` (the CPU and every CUDA
    device). Everything that draws from them after the step starts (dropout,
    a data loader started during the step) follows the seeded state.

    Args:
        seed: The run's seed; ``None`` takes ``TrainingArguments.seed``.
    """

    def __init__(self, seed: int | None = None) -> None:
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError(f"seed must be an integer or None, got {seed!r}")
        self.seed = seed

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        seed = args.seed if self.seed is None else self.seed
        torch.manual_seed(
            derive_seed("train", seed, state.global_step, args.process_index, "default")
        )
