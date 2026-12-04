"""The Lightning module that trains a composed model, and the EMA callback.

This module imports Lightning when it is imported; ``dlmkit.training``
imports it only when one of its names is first used, so that ``import
dlmkit.training`` works without the extra ``lightning``.
"""

import math
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

from dlmkit._optional import import_optional

# Imported through import_optional first, so that a missing Lightning names the
# extra to install.
import_optional("lightning")

import lightning as L  # noqa: E402
import torch  # noqa: E402
from lightning.pytorch.utilities.types import (  # noqa: E402
    STEP_OUTPUT,
    OptimizerLRScheduler,
)
from torch import Tensor, nn  # noqa: E402

from dlmkit.training._muon import Muon, muon_param_groups  # noqa: E402
from dlmkit.training._seeds import seeded_step  # noqa: E402

_OPTIMIZERS = ("adamw", "muon")


def _batch_size(batch: Mapping[str, Any]) -> int:
    for name in ("input_ids", "labels"):
        value = batch.get(name)
        if isinstance(value, Tensor):
            return value.shape[0]
    raise ValueError("a batch needs input_ids or labels")


class DiffusionLanguageModule(L.LightningModule):
    """Train a :class:`~dlmkit.models.DiffusionLanguageModel` (or a PEFT model that
    wraps one) with Lightning.

    The module holds the model as its submodule ``model``. A step calls
    ``model(**batch, generator=...)``, so the loss is computed inside the
    model's ``forward`` and the distributed strategies, which wrap
    ``forward``, synchronise the gradients. A batch is a mapping of the
    model's training inputs: ``input_ids``, and optionally ``attention_mask``
    and ``labels`` (``-100`` marks context, as in transformers; see
    :class:`~dlmkit.training.DiffusionLanguageModelCollator`). Each step logs the loss
    as ``<stage>/loss`` and every metric of the output as ``<stage>/<name>``
    (``stage`` is ``train`` or ``val``); a metric named ``loss`` is rejected.
    The loss of a step is the mean over its batch's target tokens; with
    gradient accumulation and across processes, the batch means are averaged
    with equal weights (Lightning's and DDP's averaging), not weighted by
    their numbers of target tokens.

    **Randomness.** With ``seed`` set (the default), every training step
    draws from its own seeds, derived (:func:`~dlmkit.training.derive_seed`)
    from ``("train", seed, global step, global rank, micro-batch)``, where the
    micro-batch is the batch's place in its gradient accumulation group. The
    model receives a generator on the batch's device for the objective's
    times and noise, and torch's default generators (CPU, and the batch's
    CUDA device) are seeded from the same parts for the duration of the step,
    for dropout, and restored afterwards. So two runs with the same seed,
    initial weights and data give the same weights; the processes of a
    distributed run draw different numbers; a resumed run draws what the
    uninterrupted one drew; and the training draws do not depend on how
    often the run validates. The seeds fix the objective's draws and dropout
    only: the order of the data, the data loader's workers and their seeds,
    and the distributed configuration (number of processes, which data each
    gets) are the caller's to fix. A resumed run gives the uninterrupted
    run's weights when its data loader resumes where it stopped (a loader
    that keeps its position in its state, which Lightning saves). The
    numbers depend on the device type (CPU and CUDA generators give different
    streams from one seed). With
    ``seed=None``, the steps draw from torch's default generators, which the
    caller seeds (``lightning.seed_everything``).

    Validation does the same with ``("val", val_seed, global rank, dataloader
    index, batch index)``: the validation loss is a function of the weights
    and the validation data, the same at every validation and in every run
    with the same ``val_seed``, and it leaves the training draws alone.
    ``val_seed=None`` draws from the default generators.

    **Optimizers.** ``optimizer="adamw"`` (the default) trains every
    trainable parameter (``requires_grad``) with ``torch.optim.AdamW``; clip
    its gradients with the trainer's ``gradient_clip_val``.
    ``optimizer="muon"`` uses :class:`~dlmkit.training.Muon` on the groups of
    :func:`~dlmkit.training.muon_param_groups`: Muon for the weights of
    ``nn.Linear``, a Nesterov Adam with ``betas`` and ``eps`` for every other
    trainable parameter, and with ``max_grad_norm`` the global gradient norm
    clipped inside the optimizer. Configuring Muon raises ``ValueError`` when
    the trainer has a ``gradient_clip_val``. Both use the same learning rate
    and warmup.

    ``fit`` puts the model in training mode when it starts
    (``from_pretrained`` returns a model in eval mode); a part that keeps
    itself in eval mode, such as ELF's frozen encoder, stays there. The
    module saves no hyperparameters: to build it again, pass the same
    arguments. A full checkpoint keeps the optimizer's state.

    Args:
        model: The model to train.
        seed: Seed of the training draws (see above), or ``None``.
        val_seed: Seed of the validation draws, or ``None``.
        learning_rate: Peak learning rate.
        weight_decay: AdamW's weight decay; must be 0 with Muon, which has
            none.
        betas: AdamW's (or Muon's Adam group's) coefficients of the running
            averages, each in ``[0, 1)``.
        eps: AdamW's (or Muon's Adam group's) denominator term, finite and
            positive.
        warmup_steps: Optimizer steps over which the learning rate rises
            linearly from zero: step ``k`` (from zero) runs at
            ``learning_rate * min(1, (k + warmup_offset) / warmup_steps)``,
            then the rate stays constant. Zero means no warmup.
        warmup_offset: Steps the warmup counts as taken before the first
            step (1 starts at ``learning_rate / warmup_steps``, as
            implementations that count a step before computing its rate). A
            non-negative integer; 0 without warmup.
        optimizer: ``"adamw"`` or ``"muon"``.
        max_grad_norm: With Muon, the threshold of the global gradient norm,
            finite and positive, or ``None``. Not taken with AdamW.

    Raises:
        ValueError: For an invalid setting.
        TypeError: If ``warmup_offset``, ``seed`` or ``val_seed`` is not an
            integer.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        seed: int | None = 0,
        val_seed: int | None = 0,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        warmup_steps: int = 0,
        warmup_offset: int = 0,
        optimizer: Literal["adamw", "muon"] = "adamw",
        max_grad_norm: float | None = None,
    ) -> None:
        super().__init__()
        for name, value in (("seed", seed), ("val_seed", val_seed)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise TypeError(f"{name} must be an integer or None, got {value!r}")
        if optimizer not in _OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {_OPTIMIZERS}, got {optimizer!r}"
            )
        if optimizer == "muon" and weight_decay != 0:
            raise ValueError(
                f"weight_decay must be 0 with optimizer='muon', got {weight_decay}"
            )
        if max_grad_norm is not None:
            if optimizer != "muon":
                raise ValueError(
                    "max_grad_norm is taken only with optimizer='muon'; clip "
                    "AdamW's gradients with the trainer's gradient_clip_val"
                )
            if not (math.isfinite(max_grad_norm) and max_grad_norm > 0):
                raise ValueError(
                    f"max_grad_norm must be finite and positive, got {max_grad_norm}"
                )
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        if isinstance(warmup_offset, bool) or not isinstance(warmup_offset, int):
            raise TypeError(f"warmup_offset must be an integer, got {warmup_offset!r}")
        if warmup_offset < 0:
            raise ValueError(f"warmup_offset must be non-negative, got {warmup_offset}")
        if warmup_steps == 0 and warmup_offset != 0:
            raise ValueError(
                "warmup_offset must be 0 without warmup (warmup_steps=0), "
                f"got {warmup_offset}"
            )
        if len(betas) != 2 or not all(0.0 <= b < 1.0 for b in betas):
            raise ValueError(f"betas must be two values in [0, 1), got {betas}")
        if not (math.isfinite(eps) and eps > 0):
            raise ValueError(f"eps must be finite and positive, got {eps}")
        self.model = model
        self.seed = seed
        self.val_seed = val_seed
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.warmup_steps = warmup_steps
        self.warmup_offset = warmup_offset
        self.optimizer = optimizer
        self.max_grad_norm = max_grad_norm
        # Set by EMACallback while the average is swapped into the model: the
        # training weights, keyed like the model's state_dict.
        self._swapped_out_weights: dict[str, Tensor] | None = None

    def on_fit_start(self) -> None:
        # from_pretrained returns the model in eval mode, and Lightning keeps
        # the modes it finds (only warning about them). Parts that keep
        # themselves in eval mode (a frozen encoder) stay there.
        self.model.train()

    def training_step(self, batch: Mapping[str, Any], batch_idx: int) -> Tensor:
        if self.seed is None:
            return self._step(batch, "train", None)
        micro_batch = batch_idx % self.trainer.accumulate_grad_batches
        parts = ("train", self.seed, self.global_step, self.global_rank, micro_batch)
        with self._seeded(batch, parts) as generator:
            return self._step(batch, "train", generator)

    def validation_step(
        self, batch: Mapping[str, Any], batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        if self.val_seed is None:
            return self._step(batch, "val", None)
        parts = ("val", self.val_seed, self.global_rank, dataloader_idx, batch_idx)
        with self._seeded(batch, parts) as generator:
            return self._step(batch, "val", generator)

    @contextmanager
    def _seeded(
        self, batch: Mapping[str, Any], parts: tuple[int | str, ...]
    ) -> Generator[torch.Generator]:
        value = batch.get("input_ids", batch.get("labels"))
        device = value.device if isinstance(value, Tensor) else self.device
        with seeded_step(parts, device) as generator:
            yield generator

    def _step(
        self,
        batch: Mapping[str, Any],
        stage: str,
        generator: torch.Generator | None,
    ) -> Tensor:
        if not isinstance(batch, Mapping):
            raise TypeError(
                "a batch is a mapping of the model's inputs (input_ids, "
                f"attention_mask, labels), got {type(batch).__name__}"
            )
        # The output's fields are read by name: a model whose configuration
        # asks for tuples (return_dict False, as transformers' models honour
        # it) is asked for its output object. Other models are called as they
        # are, since their forward need not take return_dict.
        inputs = dict(batch)
        config = getattr(self.model, "config", None)
        if not getattr(config, "return_dict", True):
            inputs["return_dict"] = True
        output = self.model(**inputs, generator=generator)
        metrics = getattr(output, "metrics", None) or {}
        if "loss" in metrics:
            raise ValueError(
                "the model's metrics must not contain the key 'loss'; it would "
                f"collide with '{stage}/loss', which logs the loss"
            )
        batch_size = _batch_size(batch)
        # Epoch-level validation metrics are averaged across processes.
        sync_dist = stage == "val"
        self.log(
            f"{stage}/loss",
            output.loss,
            prog_bar=True,
            batch_size=batch_size,
            sync_dist=sync_dist,
        )
        for name, value in metrics.items():
            self.log(
                f"{stage}/{name}", value, batch_size=batch_size, sync_dist=sync_dist
            )
        return output.loss

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Save the training weights while EMACallback has swapped in the
        average (Lightning skips the callbacks' hooks for weights-only
        checkpoints; this hook covers them)."""
        if self._swapped_out_weights is None:
            return
        state_dict = checkpoint["state_dict"]
        for name, value in self._swapped_out_weights.items():
            state_dict[f"model.{name}"] = value

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer: torch.optim.Optimizer
        if self.optimizer == "muon":
            trainer = self._trainer
            if trainer is not None and trainer.gradient_clip_val:
                raise ValueError(
                    "optimizer='muon' clips inside the optimizer (max_grad_norm); "
                    "leave the trainer's gradient_clip_val unset"
                )
            optimizer = Muon(
                muon_param_groups(self.model),
                lr=self.learning_rate,
                betas=self.betas,
                eps=self.eps,
                max_grad_norm=self.max_grad_norm,
            )
        else:
            optimizer = torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=self.learning_rate,
                betas=self.betas,
                eps=self.eps,
                weight_decay=self.weight_decay,
            )
        if self.warmup_steps == 0:
            return optimizer
        warmup_steps = self.warmup_steps
        offset = self.warmup_offset
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: min(1.0, (step + offset) / warmup_steps)
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


EMA_CHECKPOINT_KEY = "ema_state_dict"
"""Checkpoint key under which :class:`EMACallback` saves the averaged weights."""


def _diffusion_module(pl_module: L.LightningModule) -> DiffusionLanguageModule:
    if not isinstance(pl_module, DiffusionLanguageModule):
        raise TypeError(
            "EMACallback requires a DiffusionLanguageModule, "
            f"got {type(pl_module).__name__}"
        )
    return pl_module


def _accumulator(value: Tensor, like: Tensor | None = None) -> Tensor:
    """``value`` as an entry of the average: on the device of ``like`` (or of
    ``value``), and, for floating point, in float64 if ``like`` (or ``value``)
    is float64, else float32. A new tensor, detached."""
    like = value if like is None else like
    dtype = value.dtype
    if like.is_floating_point():
        dtype = torch.float64 if like.dtype == torch.float64 else torch.float32
    return value.detach().to(device=like.device, dtype=dtype, copy=True)


class EMACallback(L.Callback):
    """Keep an exponential moving average of the trained model's weights.

    After each optimizer step every parameter is averaged as
    ``ema = decay * ema + (1 - decay) * param``; buffers are copied, not
    averaged. The average is kept in float32 (float64 for float64 entries)
    whatever the model's dtype, and rounded to the model's dtype when it is
    swapped in, so that it moves with bf16 parameters too; a saved average is
    converted when it is loaded, so a checkpoint resumes under another
    precision. The average starts from the weights before the first step
    (after any checkpoint has been loaded). Validation, ``trainer.test`` and
    ``trainer.predict`` run on the averaged weights, and the training weights
    are restored afterwards, also when the loop raises. The average is saved
    in the checkpoint under :data:`EMA_CHECKPOINT_KEY` and restored from it;
    a checkpoint without it starts the average from the loaded weights. While
    the average is swapped in, a checkpoint's ``state_dict`` still gets the
    training weights. Lightning does not call callbacks' ``on_save_checkpoint``
    for weights-only checkpoints, so those drop the average.

    To save the average as a transformers model::

        with ema.ema_weights(module):
            module.model.save_pretrained(directory)

    Args:
        decay: Weight of the previous average, in ``[0, 1]``.
    """

    def __init__(self, decay: float = 0.9999) -> None:
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"decay must be in [0, 1], got {decay}")
        self.decay = decay
        # Keyed like the trained model's state_dict.
        self._ema: dict[str, Tensor] | None = None
        # The training weights while the averaged ones are swapped in.
        self._training_weights: dict[str, Tensor] | None = None
        self._step_before_batch = 0

    @contextmanager
    def ema_weights(self, pl_module: L.LightningModule) -> Generator[None]:
        """Swap the averaged weights into the model, and back on exit.

        Does nothing if they are already swapped in (during validation).
        """
        if self._training_weights is not None:
            yield
            return
        self._swap_in(pl_module)
        try:
            yield
        finally:
            self._restore(pl_module)

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._averages(_diffusion_module(pl_module).model)
        self._step_before_batch = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        # With gradient accumulation, not every batch ends in an optimizer step.
        if trainer.global_step > self._step_before_batch:
            self._update(_diffusion_module(pl_module).model)

    def on_validation_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self._evaluation_start(pl_module)

    def on_validation_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self._restore(pl_module)

    def on_test_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._evaluation_start(pl_module)

    def on_test_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._restore(pl_module)

    def on_predict_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self._evaluation_start(pl_module)

    def on_predict_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._restore(pl_module)

    def on_exception(
        self, trainer: L.Trainer, pl_module: L.LightningModule, exception: BaseException
    ) -> None:
        self._restore(pl_module)

    def on_save_checkpoint(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        if self._ema is not None:
            # A copy: the live average keeps changing in place after the save.
            checkpoint[EMA_CHECKPOINT_KEY] = {
                name: value.detach().clone() for name, value in self._ema.items()
            }
        if self._training_weights is not None:
            # Saved while the average is swapped in: the model's entries must
            # still be the training weights (the module's own hook writes the
            # same values for weights-only checkpoints).
            state_dict = checkpoint["state_dict"]
            for name, value in self._training_weights.items():
                state_dict[f"model.{name}"] = value

    def on_load_checkpoint(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        # Without a saved average, start one from the loaded weights on first use.
        self._ema = checkpoint.get(EMA_CHECKPOINT_KEY)

    def _evaluation_start(self, pl_module: L.LightningModule) -> None:
        if self._training_weights is None:
            self._swap_in(pl_module)

    def _averages(self, model: nn.Module) -> dict[str, Tensor]:
        """Return the average, starting it from ``model`` if there is none.

        Floating-point entries are kept in float32 (float64 stays float64)
        whatever the model's dtype, on the model's device: with bf16
        accumulators, ``decay * ema + (1 - decay) * param`` rounds back to
        ``ema`` for a decay such as 0.9999, and the average would not move. A
        loaded average is converted, so a checkpoint resumes under another
        precision or device.
        """
        state = model.state_dict()
        if self._ema is None:
            self._ema = {name: _accumulator(value) for name, value in state.items()}
        elif self._ema.keys() != state.keys():
            raise ValueError(
                "the EMA state does not match the model: "
                f"{sorted(self._ema.keys() ^ state.keys())}"
            )
        else:
            self._ema = {
                name: _accumulator(value, like=state[name])
                for name, value in self._ema.items()
            }
        return self._ema

    @torch.no_grad()
    def _update(self, model: nn.Module) -> None:
        ema = self._averages(model)
        parameters = {
            name for name, _ in model.named_parameters(remove_duplicate=False)
        }
        for name, value in model.state_dict().items():
            if name in parameters and ema[name].is_floating_point():
                ema[name].lerp_(value.to(ema[name].dtype), 1 - self.decay)
            else:
                ema[name].copy_(value)

    @torch.no_grad()
    def _swap_in(self, pl_module: L.LightningModule) -> None:
        module = _diffusion_module(pl_module)
        model = module.model
        ema = self._averages(model)
        # state_dict tensors share storage with the model, so copy_ writes into it.
        state = model.state_dict()
        self._training_weights = {name: value.clone() for name, value in state.items()}
        module._swapped_out_weights = self._training_weights
        for name, value in state.items():
            value.copy_(ema[name])

    @torch.no_grad()
    def _restore(self, pl_module: L.LightningModule) -> None:
        if self._training_weights is None:
            return
        module = _diffusion_module(pl_module)
        for name, value in module.model.state_dict().items():
            value.copy_(self._training_weights[name])
        self._training_weights = None
        module._swapped_out_weights = None
