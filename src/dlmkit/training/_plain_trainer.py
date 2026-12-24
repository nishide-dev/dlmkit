"""transformers' ``Trainer`` for a plain model trained with a diffusion
method (private).

This module imports transformers' ``Trainer``, which needs accelerate, when
it is imported; nothing imports it on ``import dlmkit.training``.
"""

# Imported through import_optional first, so that a missing accelerate names
# the extra to install.
from dlmkit._optional import import_optional

import_optional("accelerate")

import inspect  # noqa: E402
import weakref  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from accelerate.utils import convert_to_fp32  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: E402

from dlmkit._methods.method import DiffusionMethod  # noqa: E402
from dlmkit.models._prediction import _objective_inputs  # noqa: E402
from dlmkit.training._trainer import EvaluationTrainerCallback  # noqa: E402
from dlmkit.types import LossOutput  # noqa: E402

TRAINING_INPUTS = ("input_ids", "attention_mask", "labels")
"""The inputs of a training batch that the bound method's ``forward`` names,
as the composed model's training ``forward`` names them."""

_OWNERS: weakref.WeakKeyDictionary[
    EvaluationTrainerCallback, "weakref.ref[DiffusionTrainer]"
] = weakref.WeakKeyDictionary()
"""The trainer each evaluation callback belongs to, held weakly on both
sides: neither keeps the other alive."""


def _owner(callback: EvaluationTrainerCallback) -> "DiffusionTrainer | None":
    held = _OWNERS.get(callback)
    return None if held is None else held()


class DiffusionTrainer(Trainer):
    """``Trainer`` for a plain model (a network such as
    :class:`~dlmkit.models.TransformerModel`) trained with a
    :class:`~dlmkit._methods.method.DiffusionMethod`: the training of the
    composed model with ``Trainer``, with the method held by the trainer.

    It changes ``Trainer`` through its own extension points only:

    - **The loss** (``compute_loss``) is ``method.loss(model, inputs)``, with
      ``model`` as ``Trainer`` passes it (the DDP wrapper under DDP, so that
      the gradients are synchronised): a per-batch mean that ``Trainer``
      divides by the number of accumulation steps (``loss_is_scaled_for_ga
      = False``), as it divides the composed model's loss.
      ``num_items_in_batch`` is not used, and is not counted
      (``model_accepts_loss_kwargs`` is false whatever the model's
      ``forward`` takes). The objective draws from torch's default
      generators, as the composed model's ``forward`` does under
      ``Trainer``: :class:`~dlmkit.training.StepSeedCallback` seeds them.
      Before every loss, the method's mode is set to the model's (``train``
      in training, ``eval`` in evaluation), as the composed model's
      components follow it.
    - **Mixed precision** (``bf16``, ``fp16``): Accelerate runs the model's
      ``forward`` under autocast and converts its floating outputs to
      float32. The composed model's ``forward`` holds the objective, the
      process and the parameterization; the plain model's does not. The
      loss is therefore computed inside Accelerate's own autocast context
      (``accelerator.autocast()``) and, when Accelerate's mixed precision is
      on, its tensors are converted to float32 with Accelerate's
      ``convert_to_fp32``, in training, evaluation and prediction.
      Accelerate also wraps the plain model's ``forward``, as ``Trainer``
      does for any model, so the network's raw output (the logits) reaches
      the parameterization in float32, where inside the composed model it
      stays in autocast's dtype. Accelerate's public
      ``unwrap_model(model, keep_fp32_wrapper=False)`` removes that wrapper
      (there is no configuration option for it), and in the runs made the
      loss then matched the composed model's; it is not used because it
      changes the model's wrapper for good: the evaluation callback then
      refuses the model, and ``evaluate()`` before ``train()`` wraps it
      again. The parameterizations of the discrete methods that a plain
      model can be trained with (SUBS, Softmax, LogScore and PlugIn) cast
      the raw output to float32 before they compute, so the values are the
      same and, for a single use of the raw output, its gradient is rounded
      to the lower precision once on both paths. The paths can differ when
      the raw output receives gradients from more than one use at the same
      positions, or is computed on in the lower precision before a cast: a
      custom objective can do so (an objective that adds a z-loss on the
      raw logits to the MDLM loss differed). Block diffusion's
      autoregressive term is not such a case: its two terms read different
      positions. Checked by a test: on the CPU with ``bf16``, the
      Transformer with MDLM and LLaDA with its method train and evaluate bit
      for bit as the composed model, with an objective whose loss passes
      through a matrix product. Measured in recorded runs (tiny models,
      three steps, values compared for exact equality): nine configurations
      (the Transformer with MDLM, SEDD absorbing and uniform, UDLM and DUO;
      LLaDA with its method; DDiT with MDLM and with BD3LM, without and with
      its autoregressive term) gave exactly the composed model's losses,
      gradients, final parameter values and evaluation loss on the CPU with
      ``bf16`` and on one GPU type with ``bf16`` and with ``fp16`` and
      gradient scaling. Other objectives (D3PM, for one) were read, not
      measured.
    - **Evaluation and prediction** (``prediction_step``): the same loss
      without gradients, with no predictions and no labels. There is
      nothing for ``compute_metrics`` to read, so it is refused: evaluation
      metrics come from :class:`~dlmkit.training.EvaluationTrainerCallback`.
    - **The columns kept** with ``remove_unused_columns`` (the default):
      ``Trainer`` keeps the dataset columns that the model's ``forward``
      names, and the plain model's does not name ``labels``. The trainer
      keeps the columns of the composed model's training ``forward``
      (``input_ids``, ``attention_mask``, ``labels``), the extra inputs that
      the method's objective names, and the label columns ``Trainer`` always
      keeps (``label``, ``label_ids`` and ``TrainingArguments.label_names``,
      by default ``labels``). As with the composed model, ``prompt_ids`` and
      ``completion_ids`` are dropped: pass
      ``TrainingArguments(remove_unused_columns=False)`` for such examples.
      Unlike the composed model's ``Trainer``, the columns named after the
      objective's extra inputs are kept.
    - **The evaluation callbacks**: every
      :class:`~dlmkit.training.EvaluationTrainerCallback` among the
      trainer's callbacks evaluates the model bound to the method. The
      trainer gives it the method when it is built, when the callback is
      added (``add_callback``) and when training begins (for a callback
      added to ``callback_handler`` directly); a callback removed with
      ``remove_callback`` or ``pop_callback`` gives it back. A callback
      belongs to one trainer at a time: one that another trainer still owns
      is refused (``ValueError``), whatever that trainer's method; remove it
      from that trainer first, or build one per trainer. A trainer holds its
      callbacks' ownership weakly: once it is garbage-collected, its
      callbacks no longer hold its method and may be given to another
      trainer. Removing a callback from a trainer that does not own it
      leaves the callback as it is.

    **Checkpoints.** ``Trainer`` saves the model (``save_pretrained``: its
    configuration and weights, nothing of the method), the optimizer, the
    scheduler, the generator states and its state. Nothing of the method is
    saved: a method has no trained tensors (one with trainable parameters is
    refused), and a resumed run is given the method again, as it is given
    the model; a resumed run with another method is not detected. A
    method's buffers (a schedule's tables) are neither saved nor restored.

    **Devices.** The method is not moved: ``Trainer`` moves the model to
    its device, and the caller puts the method there
    (``method.to(device)``) before training. This is checked only on the
    CPU, where the model and the method share the device; what a method
    left on the CPU does with a model on another device is not checked. The
    model is checked against the method when the trainer is built and at
    every loss (``method.bind``).

    **Not supported** (refused when the trainer is built): more than one
    visible GPU in one process without distributed training
    (``TrainingArguments.n_gpu > 1``), where ``Trainer`` can use
    DataParallel, under which the method's loss would be one mean over the
    gathered batch, not one per replica. The refusal is conservative: it
    also covers models that ``Trainer`` would not wrap (4-bit and 8-bit
    models, models parallel across devices). Launch the training in
    several processes (``torchrun``, ``accelerate launch``) for
    DistributedDataParallel, or limit the process to one GPU.
    ``TrainingArguments.torch_compile``: the compiled wrapper hides the
    declarations of the model that the method reads (a model compiled
    before it is given is refused later, when it is bound).

    Args:
        model: The plain model to train.
        method: The diffusion method it is trained with.
        args: ``Trainer``'s arguments.
        **kwargs: ``Trainer``'s other arguments, except
            ``compute_loss_func`` and ``compute_metrics``.

    Raises:
        TypeError: If ``method`` is not a ``DiffusionMethod``.
        IncompatibleComponentsError: If the model does not fit the method.
        ValueError: If the method has a parameter that requires a gradient
            (``Trainer``'s optimizer trains the model's parameters only),
            for ``compute_loss_func`` or a ``label_smoothing_factor`` (the
            method computes the loss), for ``compute_metrics``, for
            DataParallel (``n_gpu > 1``) or ``torch_compile``, or for an
            evaluation callback that another trainer owns.
    """

    # The method's loss is a mean over the batch's targets: Trainer divides
    # it by the number of accumulation steps.
    loss_is_scaled_for_ga = False

    def __init__(
        self,
        model: nn.Module,
        method: DiffusionMethod,
        args: TrainingArguments | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(method, DiffusionMethod):
            raise TypeError(
                f"method must be a DiffusionMethod, got {type(method).__name__}"
            )
        trained = [
            name
            for name, parameter in method.named_parameters()
            if parameter.requires_grad
        ]
        if trained:
            raise ValueError(
                "the method has parameters that require a gradient "
                f"({', '.join(trained)}); Trainer's optimizer trains the model's "
                "parameters only, so a method with trained parameters is not "
                "supported: freeze them (requires_grad_(False))"
            )
        if kwargs.get("compute_loss_func") is not None:
            raise ValueError(
                "DiffusionTrainer computes the loss with the method; "
                "compute_loss_func is not supported"
            )
        if kwargs.get("compute_metrics") is not None:
            raise ValueError(
                "DiffusionTrainer's evaluation gives the method's loss and no "
                "predictions, so compute_metrics is not supported: evaluate "
                "with an EvaluationTrainerCallback"
            )
        if args is not None:
            self._check_arguments(args)
        method.bind(model)
        # Set before Trainer's __init__, which adds callbacks; they are
        # handed the method once the trainer is built.
        self._method = method
        self._built = False
        for callback in kwargs.get("callbacks") or ():
            self._check_callback(callback)
        super().__init__(model=model, args=args, **kwargs)
        # Trainer's default arguments, when none were given.
        self._check_arguments(self.args)
        self.model_accepts_loss_kwargs = False
        if self.args.label_names is None:
            # The composed model's forward names labels; the plain model's
            # does not, so Trainer found none.
            self.label_names = ["labels"]
        self._built = True
        self._hand_method()

    @staticmethod
    def _check_arguments(args: TrainingArguments) -> None:
        if args.label_smoothing_factor != 0:
            raise ValueError(
                "DiffusionTrainer computes the loss with the method; "
                f"label_smoothing_factor={args.label_smoothing_factor} is not "
                "supported"
            )
        if args.n_gpu > 1:
            # Conservative: broader than Trainer's condition for wrapping
            # the model in DataParallel.
            raise ValueError(
                f"this process sees {args.n_gpu} GPUs without distributed "
                "training, where Trainer can use DataParallel, under which the "
                "method's loss would be one mean over the gathered batch, not "
                "one per replica: more than one visible GPU in one process is "
                "not supported; launch one process per GPU (torchrun or "
                "accelerate launch) for DistributedDataParallel, or limit the "
                "process to one GPU"
            )
        if args.torch_compile:
            raise ValueError(
                "torch_compile is not supported: the compiled model's wrapper "
                "hides the declarations of the model that the method reads"
            )

    @property
    def method(self) -> DiffusionMethod:
        """The diffusion method the model is trained with."""
        return self._method

    # --- the loss -------------------------------------------------------------

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor | tuple[Tensor, LossOutput]:
        """``method.loss(model, inputs)``, with the method in the model's
        mode, under Accelerate's autocast context and with its outputs
        converted to float32 as Accelerate converts a model's; the objective
        draws from torch's default generators."""
        del num_items_in_batch
        self._method.train(model.training)
        with self.accelerator.autocast():
            output = self._method.loss(model, inputs)
        if self.accelerator.native_amp:
            # Accelerate's conversion of the outputs of a model's forward.
            output = LossOutput(
                loss=convert_to_fp32(output.loss),
                metrics=convert_to_fp32(output.metrics),
            )
        return (output.loss, output) if return_outputs else output.loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, Tensor | Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        """The loss of ``compute_loss`` without gradients; no predictions and
        no labels."""
        del prediction_loss_only, ignore_keys
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        assert isinstance(loss, Tensor)
        return loss.detach(), None, None

    def _set_signature_columns_if_needed(self) -> None:
        """The columns kept: the composed model's training inputs, the
        objective's extra inputs, and Trainer's label columns."""
        if self._signature_columns is None:
            objective = self._method.objective
            extra = _objective_inputs(inspect.signature(objective.forward).parameters)
            labels = {"label", "label_ids", *self.label_names}
            self._signature_columns = [*TRAINING_INPUTS, *extra, *sorted(labels)]

    # --- the evaluation callbacks ----------------------------------------------

    def _check_callback(self, callback: Any) -> None:
        if not isinstance(callback, EvaluationTrainerCallback):
            return
        owner = _owner(callback)
        if owner is not None and owner is not self:
            raise ValueError(
                f"the EvaluationTrainerCallback {callback.name!r} belongs to "
                "another DiffusionTrainer: a callback belongs to one trainer at "
                "a time; remove it from that trainer (remove_callback or "
                "pop_callback) or build one per trainer"
            )

    def _hand_method(self) -> None:
        """Give the method to every evaluation callback and own it, refusing
        one that another trainer owns."""
        if not self._built:
            return
        callbacks = self.callback_handler.callbacks
        for callback in callbacks:
            self._check_callback(callback)
        for callback in callbacks:
            if isinstance(callback, EvaluationTrainerCallback):
                if _owner(callback) is not self:
                    _OWNERS[callback] = weakref.ref(self, _forgetting(callback))
                callback._method = self._method

    def _release(self, callback: TrainerCallback | None) -> None:
        if (
            isinstance(callback, EvaluationTrainerCallback)
            and _owner(callback) is self
            and callback not in self.callback_handler.callbacks
        ):
            del _OWNERS[callback]
            callback._method = None

    def add_callback(self, callback: type[TrainerCallback] | TrainerCallback) -> None:
        """``Trainer.add_callback``; an evaluation callback receives the
        method, and one that holds another method is refused (and not
        added)."""
        self._check_callback(callback)
        super().add_callback(callback)
        self._hand_method()

    def pop_callback(
        self, callback: type[TrainerCallback] | TrainerCallback
    ) -> TrainerCallback | None:
        """``Trainer.pop_callback``; a removed evaluation callback no longer
        holds the method."""
        removed = super().pop_callback(callback)
        self._release(removed)
        return removed

    def remove_callback(
        self, callback: type[TrainerCallback] | TrainerCallback
    ) -> None:
        """``Trainer.remove_callback``; a removed evaluation callback no
        longer holds the method."""
        removed = (
            next(
                (c for c in self.callback_handler.callbacks if isinstance(c, callback)),
                None,
            )
            if isinstance(callback, type)
            else callback
        )
        super().remove_callback(callback)
        self._release(removed)

    def train(self, *args: Any, **kwargs: Any) -> Any:
        """``Trainer.train``, after giving the method to every evaluation
        callback (also those added to ``callback_handler`` directly)."""
        self._hand_method()
        return super().train(*args, **kwargs)


def _forgetting(callback: EvaluationTrainerCallback) -> Any:
    """What runs when the trainer owning ``callback`` is collected: the
    callback no longer holds its method. It holds the callback weakly."""
    held = weakref.ref(callback)

    def forget(owner: "weakref.ref[DiffusionTrainer]") -> None:
        callback = held()
        if callback is not None and _OWNERS.get(callback) is owner:
            del _OWNERS[callback]
            callback._method = None

    return forget
