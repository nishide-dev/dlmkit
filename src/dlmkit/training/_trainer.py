"""Callbacks for transformers' ``Trainer``: per-step seeds and the moving
average of the weights."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor, nn
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from dlmkit.training._ema import check_decay, start_average, update_average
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
                data_collator=DiffusionLanguageModelCollator(pad_token_id),
                callbacks=[StepSeedCallback()])

    The generators are seeded with :func:`~dlmkit.training.derive_seed` of
    those parts through ``torch.manual_seed`` (the CPU and every CUDA
    device), and are not restored afterwards: everything that draws from
    them after the step starts (the objective, dropout, a data loader or a
    user's callback that draws during the step, an evaluation that runs at
    the step's end) shares that stream, so such draws change the numbers of
    the later micro-batches of the same step. Unlike the Lightning module,
    there is no separate generator for the objective. The order of the data
    and its loader's workers are fixed by ``Trainer``'s own seeds, not by
    this callback.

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


class EMATrainerCallback(TrainerCallback):
    """Keep an exponential moving average of the weights that ``Trainer``
    trains.

    The average starts from the model's weights when training begins and,
    after every optimizer step, every floating-point parameter is averaged
    as ``ema = decay * ema + (1 - decay) * param``; buffers are copied. It is
    kept in float32 (float64 for float64 entries) whatever the model's dtype,
    as :class:`~dlmkit.training.EMACallback` does for Lightning, and is the
    attribute :attr:`average`, keyed like the model's ``state_dict``.

    ``Trainer`` neither evaluates on the average nor saves it. Evaluate or
    save it by swapping it into the model::

        ema = EMATrainerCallback(decay=0.999)
        Trainer(model=model, args=args, ..., callbacks=[ema]).train()
        with ema.ema_weights(model):
            model.save_pretrained(directory)

    The average is not part of ``Trainer``'s checkpoints, so a run resumed
    from one is refused (``ValueError`` when training begins after step 0)
    rather than restarting the average from the loaded weights. The refusal
    detects only a ``Trainer`` resume from a checkpoint: a model loaded from
    ``save_model`` or ``save_pretrained`` output and trained in a new run
    starts a new average, and that output holds the earlier average only if
    it was saved inside ``ema_weights``.

    Checked with one process on one device; distributed, sharded and
    multi-GPU training are not verified.

    Args:
        decay: Weight of the previous average, in ``[0, 1]``.
    """

    def __init__(self, decay: float = 0.9999) -> None:
        check_decay(decay)
        self.decay = decay
        self.average: dict[str, Tensor] | None = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        if model is None:
            raise ValueError("EMATrainerCallback needs the model from Trainer")
        if state.global_step > 0:
            raise ValueError(
                f"training begins at step {state.global_step}: the moving average "
                "is not saved in Trainer's checkpoints, so a resumed run cannot "
                "continue it"
            )
        self.average = start_average(model)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        if self.average is None or model is None:
            raise ValueError("the average starts when training begins")
        update_average(self.average, model, self.decay)

    @contextmanager
    def ema_weights(self, model: nn.Module) -> Generator[None]:
        """Copy the average into ``model`` (rounded to its dtype), and the
        training weights back on exit, also when the block raises or moves
        the model to another device or dtype, and when the swap itself fails
        (a model whose ``state_dict`` entries differ from the average's)."""
        if self.average is None:
            raise ValueError("there is no average before training begins")
        average = self.average
        training = {k: v.detach().clone() for k, v in model.state_dict().items()}
        try:
            # Inside the protected region: if the swap fails part way (a model
            # whose entries differ from the average), the weights already
            # overwritten are restored.
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    value.copy_(average[name])
            yield
        finally:
            # The block may have moved the model (to another device or dtype),
            # which replaces its tensors: copy into the current ones.
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    value.copy_(training[name])
