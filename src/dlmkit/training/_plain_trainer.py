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
from typing import Any  # noqa: E402

import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: E402

from dlmkit._methods.method import DiffusionMethod  # noqa: E402
from dlmkit.models._prediction import _objective_inputs  # noqa: E402
from dlmkit.training._trainer import EvaluationTrainerCallback  # noqa: E402
from dlmkit.types import LossOutput  # noqa: E402

TRAINING_INPUTS = ("input_ids", "attention_mask", "labels")
"""The inputs of a training batch that the bound method's ``forward`` names,
as the composed model's training ``forward`` names them."""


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
    - **Evaluation and prediction** (``prediction_step``): the same loss
      without gradients, with no predictions and no labels.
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
      holds one method: one that holds another trainer's method is refused
      (``ValueError``); remove it from that trainer first, or build one per
      trainer.

    **Checkpoints.** ``Trainer`` saves the model (``save_pretrained``: its
    configuration and weights, nothing of the method), the optimizer, the
    scheduler, the generator states and its state. Nothing of the method is
    saved: a method has no trained tensors (one with trainable parameters is
    refused), and a resumed run is given the method again, as it is given
    the model; a resumed run with another method is not detected. A
    method's buffers (a schedule's tables) are neither saved nor restored.

    The method is not moved: ``Trainer`` moves the model to its device, and
    a method that holds tensors must be put there by the caller. The model
    is checked against the method when the trainer is built and at every
    loss (``method.bind``).

    Args:
        model: The plain model to train.
        method: The diffusion method it is trained with.
        args: ``Trainer``'s arguments.
        **kwargs: ``Trainer``'s other arguments, except
            ``compute_loss_func``.

    Raises:
        TypeError: If ``method`` is not a ``DiffusionMethod``.
        IncompatibleComponentsError: If the model does not fit the method.
        ValueError: If the method has a parameter that requires a gradient
            (``Trainer``'s optimizer trains the model's parameters only),
            for ``compute_loss_func`` or a ``label_smoothing_factor`` (the
            method computes the loss), or for an evaluation callback that
            holds another method.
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
        if args is not None and args.label_smoothing_factor != 0:
            raise ValueError(
                "DiffusionTrainer computes the loss with the method; "
                f"label_smoothing_factor={args.label_smoothing_factor} is not "
                "supported"
            )
        method.bind(model)
        for callback in kwargs.get("callbacks") or ():
            self._check_callback(callback, method)
        # Set before Trainer's __init__, which adds callbacks.
        self._method = method
        super().__init__(model=model, args=args, **kwargs)
        self.model_accepts_loss_kwargs = False
        if self.args.label_names is None:
            # The composed model's forward names labels; the plain model's
            # does not, so Trainer found none.
            self.label_names = ["labels"]
        self._hand_method()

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
        mode; the objective draws from torch's default generators."""
        del num_items_in_batch
        self._method.train(model.training)
        output = self._method.loss(model, inputs)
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

    @staticmethod
    def _check_callback(callback: Any, method: DiffusionMethod) -> None:
        if not isinstance(callback, EvaluationTrainerCallback):
            return
        held = callback._method
        if held is not None and held is not method:
            raise ValueError(
                f"the EvaluationTrainerCallback {callback.name!r} evaluates with "
                "another method, of another trainer: a callback evaluates with one "
                "method; remove it from that trainer (remove_callback or "
                "pop_callback) or build one per trainer"
            )

    def _hand_method(self) -> None:
        """Give the method to every evaluation callback, refusing one that
        holds another."""
        callbacks = self.callback_handler.callbacks
        for callback in callbacks:
            self._check_callback(callback, self._method)
        for callback in callbacks:
            if isinstance(callback, EvaluationTrainerCallback):
                callback._method = self._method

    def _release(self, callback: TrainerCallback | None) -> None:
        if (
            isinstance(callback, EvaluationTrainerCallback)
            and callback._method is self._method
            and callback not in self.callback_handler.callbacks
        ):
            callback._method = None

    def add_callback(self, callback: type[TrainerCallback] | TrainerCallback) -> None:
        """``Trainer.add_callback``; an evaluation callback receives the
        method, and one that holds another method is refused (and not
        added)."""
        self._check_callback(callback, self._method)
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
