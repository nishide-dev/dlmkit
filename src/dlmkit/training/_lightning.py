"""The Lightning modules that train a composed model, or a plain model with a
diffusion method, the EMA callback and the evaluation callback.

This module imports Lightning when it is imported; ``dlmkit.training``
imports it only when one of its names is first used, so that ``import
dlmkit.training`` works without the extra ``lightning``.
"""

import contextlib
import math
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

from dlmkit._optional import import_optional

# Imported through import_optional first, so that a missing Lightning names the
# extra to install.
import_optional("lightning")

import lightning as L  # noqa: E402
import torch  # noqa: E402
from lightning.pytorch.strategies import SingleDeviceStrategy  # noqa: E402
from lightning.pytorch.utilities.types import (  # noqa: E402
    STEP_OUTPUT,
    OptimizerLRScheduler,
)
from torch import Tensor, nn  # noqa: E402

from dlmkit._methods.method import DiffusionMethod  # noqa: E402
from dlmkit.evaluation._runner import EvaluationResult  # noqa: E402
from dlmkit.evaluation._tasks import Task  # noqa: E402
from dlmkit.training._ema import (  # noqa: E402
    accumulator,
    accumulator_dtype,
    check_decay,
    start_average,
    update_average,
)
from dlmkit.training._evaluation import (  # noqa: E402
    ScheduledEvaluation,
    check_unique,
)
from dlmkit.training._muon import Muon, muon_param_groups  # noqa: E402
from dlmkit.training._seeds import seeded_step  # noqa: E402

_OPTIMIZERS = ("adamw", "muon")


def _batch_size(batch: Mapping[str, Any]) -> int:
    for name in ("input_ids", "labels"):
        value = batch.get(name)
        if isinstance(value, Tensor):
            return value.shape[0]
    raise ValueError("a batch needs input_ids or labels")


class _SeededModule(L.LightningModule):
    """The base of DLMKit's Lightning modules, which the callbacks take.

    What :class:`EMACallback` and :class:`EvaluationCallback` read from it:
    ``model``, the trained ``nn.Module``, whose ``state_dict`` is averaged
    and swapped (its entries are ``model.<name>`` in the module's
    checkpoint); ``_swapped_out_weights``, the training weights while the
    average is swapped in, which :meth:`on_save_checkpoint` writes back into
    a checkpoint; and :meth:`_evaluation_method`, the only way a diffusion
    method reaches the evaluation.
    """

    model: nn.Module

    def __init__(self) -> None:
        super().__init__()
        # Set by EMACallback while the average is swapped into the model: the
        # training weights, keyed like the model's state_dict.
        self._swapped_out_weights: dict[str, Tensor] | None = None

    def _evaluation_method(self) -> "DiffusionMethod | None":
        """The diffusion method that ``model`` is trained with, which the
        evaluation binds the model to; ``None`` (the default) evaluates
        ``model`` as it is. A module that trains a plain model with a method
        overrides it; the children a module registers play no part."""
        return None

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Save the training weights while EMACallback has swapped in the
        average (Lightning skips the callbacks' hooks for weights-only
        checkpoints; this hook covers them)."""
        if self._swapped_out_weights is None:
            return
        state_dict = checkpoint["state_dict"]
        for name, value in self._swapped_out_weights.items():
            state_dict[f"model.{name}"] = value


class DiffusionLanguageModule(_SeededModule):
    """Train a :class:`~dlmkit.models.DiffusionLanguageModel` (or a PEFT model that
    wraps one) with Lightning.

    The module holds the model as its submodule ``model``. A step calls
    ``model(**batch, generator=...)``, so the loss is computed inside the
    model's ``forward`` and the distributed strategies, which wrap
    ``forward``, synchronise the gradients. A batch is a mapping of the
    model's training inputs: ``input_ids``, and optionally ``attention_mask``
    and ``labels`` (``-100`` marks context, as in transformers; see
    :class:`~dlmkit.training.DiffusionLanguageModelCollator`), and any further
    input that the model's objective takes (such as a class label), which the
    model's ``forward`` passes to it. Each step logs the loss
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
    that keeps its position in its state, which Lightning saves, such as
    ``dlmkit.data.ShuffledBatches``). The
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


class DiffusionModule(_SeededModule):
    """Train a plain model (a ``PreTrainedModel`` such as
    :class:`~dlmkit.models.TransformerModel`) with a diffusion method, with
    Lightning.

    The module holds the model as its submodule ``model`` and the method as
    its submodule ``method``. A step computes the loss with
    ``method.loss(model, batch, generator=...)``, which binds the model to
    the method (checking them) and calls the model through its ``__call__``,
    so the distributed strategies, which wrap the module's step, synchronise
    the gradients. The arguments, their checks and meaning, the batches, the
    logged loss and metrics, the per-step seeds of the training and
    validation draws, the optimizers (of the trainable parameters of the
    model and of the method) and the warmup are those of
    :class:`DiffusionLanguageModule`, which has its own copy of the same
    steps; ``fit`` puts the model and the method in training mode when it
    starts. :class:`EMACallback` averages the model alone, and
    :class:`EvaluationCallback` evaluates the model bound to the method.

    What the tests compare with the composed module (same weights, seeds and
    batches, one CPU process in float32 unless said otherwise), for
    DLMKit's Transformer with MDLM (T) and LLaDA with its method (L):

    - three steps with AdamW, and three with Muon: the losses and weights
      (T, L), with the average of ``EMACallback`` and the records of
      ``EvaluationCallback`` (T only);
    - Muon's groups and settings (T, L);
    - the validation metrics (T, L);
    - four steps with a warmup, uninterrupted and resumed from a checkpoint
      of step two, with AdamW (T, L);
    - three steps with AdamW under DDP on two CPU processes: losses,
      gradients and weights (T, L).

    Other combinations, methods, models and precisions are not compared.

    **A method with weights.** The components of DLMKit's methods have no
    trainable parameter; one of your own may. Its trainable parameters are
    trained with the model's, by the same optimizer and settings, and DDP
    synchronises them, since the method is a submodule; under DDP every step
    must use them all, unless the strategy is told to look for unused
    parameters. The tests train a component that they define, on the
    CPU in float32: two processes under DDP against the mean of each one's
    own gradient, and a resumed run against the uninterrupted one. Two things
    leave out the weights that only the method holds.
    ``module.model.save_pretrained`` saves the model alone: those weights are
    in the module's checkpoints and in ``module.method.state_dict()``. And
    :class:`EMACallback` averages the model alone: while the average is
    swapped in, those weights keep their training values, so the validation
    during ``fit``, and :class:`EvaluationCallback` with ``ema``, use the
    averaged model with the method as last trained.

    A parameter that a component shares with the model (the same tensor
    object) is the model's: the optimizer takes it once, ``save_pretrained``
    writes it, and the average is swapped into it, so the method uses the
    average too. A checkpoint names it under both prefixes. Build such a
    method with ``DiffusionMethod(...)``: ``swap`` copies the components, and
    the copy is not shared.

    Building the module binds the model to the method, so a model that does
    not fit is refused then, as is a wrapper whose declarations cannot be
    read through it (a ``torch.compile`` model, see
    :meth:`DiffusionMethod.bind`); every step binds again.

    **Checkpoints.** The module's state, so a checkpoint's ``state_dict``,
    holds the model's tensors under ``model.`` and the method's own tensors
    (its weights, or a schedule's buffers; the presets have none) under
    ``method.``; resuming restores both, strictly (a missing or unexpected
    entry of the method is an error). Nothing else about the method is
    saved, and the module saves no hyperparameters: to resume, build the
    module again with the same model and method, and the same arguments.
    ``DiffusionModule.load_from_checkpoint(path)`` therefore needs
    ``model=`` and ``method=`` (without them it raises ``TypeError`` for the
    missing arguments), and its settings are the defaults unless they are
    passed too.

    Args:
        model: The model to train.
        method: The diffusion method to train it with.
        seed: Seed of the training draws, or ``None``.
        val_seed: Seed of the validation draws, or ``None``.
        learning_rate: Peak learning rate.
        weight_decay: AdamW's weight decay; must be 0 with Muon.
        betas: AdamW's (or Muon's Adam group's) coefficients of the running
            averages, each in ``[0, 1)``.
        eps: AdamW's (or Muon's Adam group's) denominator term, finite and
            positive.
        warmup_steps: Optimizer steps over which the learning rate rises
            linearly from zero; zero means no warmup.
        warmup_offset: Steps the warmup counts as taken before the first
            step; 0 without warmup.
        optimizer: ``"adamw"`` or ``"muon"``.
        max_grad_norm: With Muon, the threshold of the global gradient norm,
            finite and positive, or ``None``. Not taken with AdamW.

    Raises:
        ValueError: For an invalid setting.
        TypeError: If ``method`` is not a ``DiffusionMethod``, or
            ``warmup_offset``, ``seed`` or ``val_seed`` is not an integer.
        IncompatibleComponentsError: If the model does not fit the method.
    """

    method: DiffusionMethod

    def __init__(
        self,
        model: nn.Module,
        method: DiffusionMethod,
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
        if not isinstance(method, DiffusionMethod):
            raise TypeError(
                f"method must be a DiffusionMethod, got {type(method).__name__}"
            )
        method.bind(model)
        self.model = model
        self.method = method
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

    def _evaluation_method(self) -> DiffusionMethod:
        return self.method

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        super().on_save_checkpoint(checkpoint)
        swapped_out = self._swapped_out_weights
        if swapped_out is None:
            return
        # A parameter that the method shares with the model (the same tensor
        # object) holds the average too: its entry under method. also gets the
        # training weight. Every other entry of the method stays as it is.
        names = {
            id(parameter): name
            for name, parameter in self.model.named_parameters(remove_duplicate=False)
        }
        for name, parameter in self.method.named_parameters(remove_duplicate=False):
            shared = names.get(id(parameter))
            if shared is not None:
                checkpoint["state_dict"][f"method.{name}"] = swapped_out[shared]

    def on_fit_start(self) -> None:
        # As DiffusionLanguageModule's; the composed model's components train
        # with it, so the method's do too.
        self.model.train()
        self.method.train()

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
        output = self.method.loss(self.model, batch, generator=generator)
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

    def configure_optimizers(self) -> OptimizerLRScheduler:
        # The model and the method as one module: the model's parameters, then
        # the method's (none for most methods), each once.
        trained = self.method.bind(self.model)
        optimizer: torch.optim.Optimizer
        if self.optimizer == "muon":
            trainer = self._trainer
            if trainer is not None and trainer.gradient_clip_val:
                raise ValueError(
                    "optimizer='muon' clips inside the optimizer (max_grad_norm); "
                    "leave the trainer's gradient_clip_val unset"
                )
            optimizer = Muon(
                muon_param_groups(trained),
                lr=self.learning_rate,
                betas=self.betas,
                eps=self.eps,
                max_grad_norm=self.max_grad_norm,
            )
        else:
            optimizer = torch.optim.AdamW(
                [p for p in trained.parameters() if p.requires_grad],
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


def _diffusion_module(pl_module: L.LightningModule) -> _SeededModule:
    if not isinstance(pl_module, _SeededModule):
        raise TypeError(
            "EMACallback requires a DiffusionLanguageModule, "
            f"got {type(pl_module).__name__}"
        )
    return pl_module


def _converted(value: Tensor, like: Tensor) -> Tensor:
    """``value`` as an entry of the average of ``like``: itself when it
    already has the accumulator's device and dtype (no copy at every step),
    else converted (a loaded average, another precision or device)."""
    dtype = accumulator_dtype(like) if like.is_floating_point() else value.dtype
    if value.device == like.device and value.dtype == dtype:
        return value
    return accumulator(value, like=like)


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
        check_decay(decay)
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
        if self._ema is None:
            self._ema = start_average(model)
            return self._ema
        state = model.state_dict()
        if self._ema.keys() != state.keys():
            raise ValueError(
                "the EMA state does not match the model: "
                f"{sorted(self._ema.keys() ^ state.keys())}"
            )
        self._ema = {
            name: _converted(value, state[name]) for name, value in self._ema.items()
        }
        return self._ema

    def _update(self, model: nn.Module) -> None:
        update_average(self._averages(model), model, self.decay)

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


_STATE_VERSION = 1
"""The version of the state that :class:`EvaluationCallback` saves."""


class EvaluationCallback(L.Callback):
    """Evaluate tasks on a schedule of optimizer steps during ``fit``.

    At every optimizer step ``s`` that is a multiple of ``every_n_steps``
    (and, with ``evaluate_final_step``, at the step that reaches the
    trainer's ``max_steps``), each task runs with
    :func:`~dlmkit.evaluation.evaluate` on the trained model, after the
    optimizer step and before Lightning's ``ModelCheckpoint`` saves that
    step's checkpoint (Lightning moves it after the other callbacks). Each
    task draws from a new generator on the model's device seeded with
    ``derive_seed("evaluation", seed, label)``: the same numbers at every
    evaluation (common random numbers, which can reduce the variance of a
    comparison between steps; a change of the weights can still change
    which numbers a task uses, so a difference is not only the weights').
    No evaluation runs within a gradient-accumulation group, at step 0, or
    in ``on_train_end``: a fit that ends on ``max_epochs``, early stopping
    or a time limit is not evaluated at its end unless its last step is
    scheduled; evaluate its final weights with ``evaluate`` afterwards.

    **Weights and precision.** With ``ema``, the
    :class:`~dlmkit.training.EMACallback` (listed before this callback), the
    average is evaluated (rounded to the model's dtype); otherwise the
    training weights. The evaluation runs with autocast off and the
    parameters in the dtype they are stored in (bfloat16 under
    ``"bf16-true"``, float32 under ``"bf16-mixed"``): its numbers are those
    of ``evaluate`` on the same weights in the same dtype on the same device
    with the model in eval mode and the same generator, bit for bit, for a
    deterministic configuration. A model or submodule that turns autocast on
    inside its own ``forward`` is outside the contract: autocast is off only
    around the evaluation.

    **The supported-task contract.** A task draws its random numbers only
    from the generator it is given; it changes nothing the training holds
    (the model's parameters and buffers, gradients, the optimizer, the data,
    other callbacks) and no process-wide setting; and it is correct with the
    model in eval mode. The callback restores what the evaluation itself
    changes: torch's CPU generator and the model device's CUDA generator,
    Python's ``random`` and NumPy's global state, every module's mode
    (written back without calling ``train()``; a module whose
    ``train()``/``eval()`` has side effects on the training is outside the
    contract), grad mode and autocast, and the EMA swap. After the tasks
    ran, a tripwire compares, with what they were before, the identity and
    version counter of the parameters, gradients and buffers,
    ``requires_grad``, the number of hooks of each module, the identity and
    version of the optimizer's state tensors, the default dtype and device,
    the deterministic-algorithms, float32 matmul precision, cuDNN and
    anomaly settings, and raises
    :class:`~dlmkit.exceptions.EvaluationContractError` on a difference
    (the training stops; restored are the generators and modes, not what
    the task wrote). It detects writes and replacements that torch tracks;
    it does not prove that nothing changed: writes through ``.data``, hooks
    replaced by as many others, the optimizer's scalar settings (such as the
    learning rate), caches in Python attributes, generators held by others
    and external state go unseen, and an in-place operation that keeps the
    values (``mul_(1)``) is refused. A tracked write to a buffer during
    evaluation (a model that rebuilds a table) is refused.

    **Records.** With ``output_dir``, each task's
    :class:`~dlmkit.evaluation.EvaluationResult` is written to
    ``<output_dir>/<name>/<label>/step-<global step, 9 digits>.json``, with
    ``conditions["training"]``: ``framework`` (``"lightning"``),
    ``framework_version``, ``name``, ``label``, ``global_step``,
    ``every_n_steps``, ``seed``, ``task_seed``, ``weights`` (``"ema"`` or
    ``"training"``), ``ema_decay``, ``precision`` (the trainer's),
    ``autocast`` (``False``), ``model_mode`` (``"eval"``) and ``seconds``.
    A record is written to a new temporary file and linked to its name, so
    a reader sees all of it or nothing and no file is overwritten (a second
    record of one step raises ``FileExistsError``); it is not made durable
    against a power loss. When ``fit`` starts, the temporary files that an
    interrupted write left under ``<output_dir>/<name>`` are removed, and a
    new run that finds records there, or a resumed run that finds records
    of steps after the checkpoint's, raises ``FileExistsError`` naming them:
    nothing is moved. Passing a directory that belongs to this run is the
    caller's responsibility; the callback checks the settings only in part.
    In memory, the callback keeps the latest result of each task
    (:attr:`latest`, :attr:`latest_step`); the history is in the records
    and the loggers.

    **Resuming.** The callback's state in a checkpoint is its name,
    ``every_n_steps``, ``seed`` and labels, under the state key
    ``EvaluationCallback{'name': <name>}``. A run resumed from the
    checkpoint of step ``G`` evaluates only the evaluations due after ``G``
    (the scheduled steps, and the final step when it is reached), and
    raises ``ValueError`` if the saved settings differ from the callback's
    or the state is not of version 1. Records exist for the evaluations
    that were due at step ``G`` and before and were written (with
    ``output_dir``). When step ``G`` was due, its record was written before
    the checkpoint if the checkpoint was saved after the evaluation
    callbacks of step ``G`` ran (by Lightning's ``ModelCheckpoint``, or by
    a callback of one's own placed after every ``EvaluationCallback``). A
    checkpoint saved earlier in step ``G`` (a callback listed before this
    one that calls ``trainer.save_checkpoint``) resumes without the record
    of step ``G`` when ``G`` was due and the run stopped before its
    evaluation; the resumed run does not detect the gap. A checkpoint
    saved before the callback was added to the run has no state of it and
    resumes: the callback's records then cover only the evaluations due
    after ``G``.

    **Logging.** At every evaluation, the metrics are written to each of the
    trainer's loggers with ``log_metrics({"eval/<label>/<metric>": value},
    step=global_step)``, whatever ``log_every_n_steps`` is: the row at step
    ``k`` evaluates the weights after ``k`` optimizer updates (the average
    with ``ema``). Lightning's ``train/loss`` row at step ``k`` is the loss
    of the batch (with accumulation, the last micro-batch) of the ``k +
    1``-th update, computed in training mode with the weights after ``k``
    updates, before that update: both rows at step ``k`` correspond to
    ``k`` updates, and they are the same weights only without ``ema`` (with
    it, the evaluation row is the average). The first evaluation is at step
    ``every_n_steps``, or at ``max_steps`` when that is smaller and
    ``evaluate_final_step`` is set (none at step 0); with ``log_every_n_steps=1``
    the training rows run from step 0 to ``max_steps - 1``, so the
    evaluation of the final step has no training row at its step. One
    line goes to the ``dlmkit.training`` logger at INFO. Values that
    are not finite pass as they are (records write them as strings). They
    are not in ``trainer.callback_metrics``, so ``ModelCheckpoint(monitor=...)``
    and ``EarlyStopping`` cannot use them.

    **Refused** when ``fit`` sets up (``ValueError``, ``TypeError`` for the
    module): any strategy other than Lightning's ``SingleDeviceStrategy`` on
    a CPU or CUDA device (DDP, FSDP, DeepSpeed, other single-device
    strategies), a world size other than 1, a module that is not a
    :class:`DiffusionLanguageModule`, manual optimization, ``ema`` that is
    not among the trainer's callbacks or comes after this one, and two
    ``EvaluationCallback`` with the same ``name`` or a label in common.

    Args:
        tasks: The tasks by label. A label is letters, digits, ``_``, ``.``
            and ``-`` (not ``.`` or ``..``): a directory name and the middle
            of the logged names.
        name: The callback's name, unique in the training, with the rules of
            a label: its state key and the directory of its records.
        every_n_steps: Evaluate every this many optimizer steps.
        seed: The seed from which each task's generator is derived.
        sampler: The sampler of the generation tasks, required with one and
            refused without. A task that takes a sampler of its own (one
            that decides what it estimates) keeps it; this one is the
            runner's, which generates.
        batch_size: The most examples at once (``evaluate``'s).
        pad_token_id: For the generation tasks, as ``evaluate`` takes it.
        ema: The :class:`EMACallback` whose average to evaluate.
        output_dir: The directory of the records, or ``None`` for none.
        evaluate_final_step: Also evaluate the step that reaches
            ``max_steps``.
        weights_sha256: Record the SHA-256 of the evaluated weights
            (``evaluate``'s).

    Raises:
        ValueError: For an invalid name, label, ``every_n_steps`` or
            ``batch_size``, no task, a generation task without a sampler, or
            a sampler or ``pad_token_id`` without a generation task.
        TypeError: For a task of neither kind, a seed that is not an
            integer, or an ``ema`` that is not an ``EMACallback``.
    """

    def __init__(
        self,
        tasks: Mapping[str, Task],
        *,
        name: str,
        every_n_steps: int,
        seed: int,
        sampler: Any = None,
        batch_size: int = 32,
        pad_token_id: int | None = None,
        ema: EMACallback | None = None,
        output_dir: str | os.PathLike[str] | None = None,
        evaluate_final_step: bool = True,
        weights_sha256: bool = False,
    ) -> None:
        if ema is not None and not isinstance(ema, EMACallback):
            raise TypeError(f"ema must be an EMACallback, got {type(ema).__name__}")
        self._evaluation = ScheduledEvaluation(
            tasks,
            name=name,
            every_n_steps=every_n_steps,
            seed=seed,
            sampler=sampler,
            batch_size=batch_size,
            pad_token_id=pad_token_id,
            output_dir=output_dir,
            evaluate_final_step=evaluate_final_step,
            weights_sha256=weights_sha256,
        )
        self.ema = ema
        self._step_before_batch = 0
        self._loaded: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        """The callback's name."""
        return self._evaluation.name

    @property
    def latest(self) -> dict[str, EvaluationResult]:
        """The result of each task at the latest evaluation of this process."""
        return self._evaluation.latest

    @property
    def latest_step(self) -> int | None:
        """The step of :attr:`latest`, or ``None`` before the first."""
        return self._evaluation.latest_step

    @property
    def state_key(self) -> str:
        return self._generate_state_key(name=self.name)

    def setup(
        self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str
    ) -> None:
        if stage != "fit":
            return
        self._loaded = None
        strategy = trainer.strategy
        device = strategy.root_device
        if (
            type(strategy) is not SingleDeviceStrategy
            or trainer.world_size != 1
            or device.type not in ("cpu", "cuda")
        ):
            raise ValueError(
                "EvaluationCallback runs in a single process on one CPU or CUDA "
                f"device; strategy {type(strategy).__name__} with world size "
                f"{trainer.world_size} on {device} is not supported"
            )
        if not isinstance(pl_module, _SeededModule):
            raise TypeError(
                "EvaluationCallback requires a DiffusionLanguageModule, "
                f"got {type(pl_module).__name__}"
            )
        if not pl_module.automatic_optimization:
            raise ValueError(
                "EvaluationCallback needs Lightning's automatic optimization (its "
                "steps are the optimizer steps)"
            )
        # Set on the trainer when it is built; not declared on the class.
        callbacks: list[L.Callback] = trainer.callbacks  # ty: ignore[missing-attribute]
        if self.ema is not None:
            if not any(c is self.ema for c in callbacks):
                raise ValueError(
                    "the EMACallback given as ema is not among the trainer's callbacks"
                )
            position = next(i for i, c in enumerate(callbacks) if c is self.ema)
            if position > next(i for i, c in enumerate(callbacks) if c is self):
                raise ValueError(
                    "the EMACallback must come before the EvaluationCallback in the "
                    "trainer's callbacks, so that the average is updated before it "
                    "is evaluated"
                )
        check_unique(
            [c._evaluation for c in callbacks if isinstance(c, EvaluationCallback)]
        )

    def state_dict(self) -> dict[str, Any]:
        return {"version": _STATE_VERSION, **self._evaluation.settings()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        version = state_dict.get("version")
        if type(version) is not int or version != _STATE_VERSION:
            raise ValueError(
                f"the checkpoint holds the state of EvaluationCallback {self.name!r} "
                f"in version {version!r}; this release reads version "
                f"{_STATE_VERSION} only"
            )
        self._loaded = dict(state_dict)

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # The global step is restored from a checkpoint by now (not yet in
        # on_fit_start).
        if self._loaded is not None:
            self._evaluation.check_settings(self._loaded)
        self._evaluation.start(trainer.global_step)

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._step_before_batch = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        step = trainer.global_step
        # With gradient accumulation, not every batch ends in an optimizer step.
        if step == self._step_before_batch:
            return
        max_steps = trainer.max_steps if trainer.max_steps >= 0 else None
        if not self._evaluation.is_due(step, max_steps):
            return
        module = _diffusion_module(pl_module)
        training = {
            "framework": "lightning",
            "framework_version": L.__version__,
            "weights": "training" if self.ema is None else "ema",
            "ema_decay": None if self.ema is None else self.ema.decay,
            "precision": str(trainer.precision),
        }
        weights = (
            contextlib.nullcontext()
            if self.ema is None
            else self.ema.ema_weights(module)
        )
        with weights:
            metrics = self._evaluation.run(
                module.model,
                step,
                optimizers=trainer.optimizers,
                training=training,
                method=module._evaluation_method(),
            )
        for logger in trainer.loggers:
            logger.log_metrics(metrics, step=step)
