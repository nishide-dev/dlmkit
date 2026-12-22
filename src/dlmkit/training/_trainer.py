"""Callbacks for transformers' ``Trainer``: per-step seeds, the moving
average of the weights, and evaluation on a schedule."""

import contextlib
import os
import weakref
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
import transformers
from torch import Tensor, nn
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.training_args import ParallelMode

from dlmkit._optional import import_optional
from dlmkit.evaluation._runner import EvaluationResult
from dlmkit.evaluation._tasks import Task
from dlmkit.training._ema import check_decay, start_average, update_average
from dlmkit.training._evaluation import (
    ScheduledEvaluation,
    check_unique,
    recorded_settings,
)
from dlmkit.training._seeds import derive_seed

if TYPE_CHECKING:
    from dlmkit._methods.method import DiffusionMethod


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
        # The run (its TrainerState) the average was started in, by which an
        # evaluation callback checks that the average is this run's.
        self._run: weakref.ref[TrainerState] | None = None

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
        self._run = weakref.ref(state)

    def _started_in(self, state: TrainerState) -> bool:
        """Whether the average was started in the run of ``state``."""
        return self._run is not None and self._run() is state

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


_RUNS: dict[int, tuple[weakref.ref[TrainerState], list[ScheduledEvaluation]]] = {}
"""The evaluations that began in each run, by the run's ``TrainerState``
(which ``Trainer`` makes anew for every ``train`` and passes to every
callback): callbacks do not see one another, so they meet here. An entry is
removed when its state is collected, also after a run that raised."""


def _register(state: TrainerState, evaluation: ScheduledEvaluation) -> None:
    """Add ``evaluation`` to the evaluations of the run of ``state`` and
    refuse a name or a label that another one has."""
    key = id(state)
    entry = _RUNS.get(key)
    if entry is None or entry[0]() is not state:
        entry = (weakref.ref(state), [])
        _RUNS[key] = entry
        weakref.finalize(state, _RUNS.pop, key, None)
    entry[1].append(evaluation)
    check_unique(entry[1])


_ACCELERATE_VERIFIED = "1.16.0"
"""The accelerate release whose autocast wrapper of ``forward`` was
verified."""


def _mixed_precision(args: TrainingArguments) -> bool:
    return bool(args.bf16 or args.fp16)


def _has_accelerate_wrapper(model: nn.Module) -> bool:
    return "forward" in model.__dict__ and "_original_forward" in model.__dict__


def _missing_wrapper(args: TrainingArguments) -> ValueError:
    return ValueError(
        f"under {_precision(args)}, EvaluationTrainerCallback expects the model's "
        "forward to be accelerate's autocast wrapper (an attribute 'forward' of "
        "the instance, with the original in '_original_forward', as accelerate "
        f"{_ACCELERATE_VERIFIED} installs it), so that it can evaluate without "
        "autocast; the model has another arrangement"
    )


@contextmanager
def _original_forward(model: nn.Module, args: TrainingArguments) -> Generator[None]:
    """Run the block with the model's own ``forward``.

    Under ``bf16`` or ``fp16``, accelerate replaces the ``forward`` of the
    model that ``Trainer`` trains with one that runs under autocast (an
    attribute of the instance, the original kept in the private attribute
    ``_original_forward``; verified with accelerate 1.16.0), which an outer
    ``autocast(enabled=False)`` does not reach. The block runs with the
    original, and the replacement is put back afterwards, also when the
    block raises. Under mixed precision, a model without that arrangement
    raises ``ValueError``; in float32 the block runs as it is.
    """
    if not _mixed_precision(args):
        yield
        return
    if not _has_accelerate_wrapper(model):
        raise _missing_wrapper(args)
    replaced = model.__dict__["forward"]
    model.forward = model.__dict__["_original_forward"]
    try:
        yield
    finally:
        model.forward = replaced


def _precision(args: TrainingArguments) -> str:
    if args.bf16:
        return "bf16"
    if args.fp16:
        return "fp16"
    return "fp32"


class EvaluationTrainerCallback(TrainerCallback):
    """Evaluate tasks on a schedule of optimizer steps during ``Trainer.train``.

    At every optimizer step ``s`` that is a multiple of ``every_n_steps``
    (and, with ``evaluate_final_step``, at the step that reaches
    ``TrainingArguments.max_steps`` when it is set), each task runs with
    :func:`~dlmkit.evaluation.evaluate` on the trained model, in
    ``on_step_end``: after the optimizer step and before ``Trainer`` logs,
    evaluates and saves that step (it does so after every callback's
    ``on_step_end``). Each task draws from a new generator on the model's
    device seeded with ``derive_seed("evaluation", seed, label)``: the same
    numbers at every evaluation (common random numbers, which can reduce the
    variance of a comparison between steps; a change of the weights can
    still change which numbers a task uses, so a difference is not only the
    weights'). No evaluation runs within a gradient-accumulation group, at
    step 0, or in ``on_train_end``: a run bounded by ``num_train_epochs``
    (``max_steps`` not set) or stopped early is not evaluated at its end
    unless its last step is scheduled; evaluate its final weights with
    ``evaluate`` afterwards.

    The trained model is evaluated as ``Trainer`` hands it to the callback.
    A trainer that trains a plain model with a diffusion method sets the
    callback's private attribute ``_method`` to that method, on every
    evaluation callback it is given, when it is built and when a callback
    is added; the tasks then evaluate the model bound to the method. Without
    it, the model is evaluated as given, which a plain model cannot do.

    **Weights and precision.** With ``ema``, the
    :class:`~dlmkit.training.EMATrainerCallback` (listed before this
    callback), the average is evaluated (rounded to the model's dtype);
    otherwise the training weights. The evaluation runs with autocast off
    and the parameters in the dtype they are stored in (float32 under
    ``bf16=True``): its numbers are those of ``evaluate`` on the same
    weights in the same dtype on the same device with the model in eval
    mode and the same generator, bit for bit, for a deterministic
    configuration. Under ``bf16`` or ``fp16``, accelerate wraps the model's
    ``forward`` in autocast; the evaluation runs the original ``forward``,
    which accelerate keeps in the private attribute ``_original_forward``
    (verified with accelerate 1.16.0), and a model without that arrangement
    is refused (``ValueError``) rather than evaluated under autocast. A
    model or submodule that turns autocast on inside its own ``forward`` is
    outside the contract: autocast is off only around the evaluation.

    **The supported-task contract** is that of
    :class:`~dlmkit.training.EvaluationCallback`: a task draws its random
    numbers only from the generator it is given, changes nothing the
    training holds and no process-wide setting, and is correct with the
    model in eval mode. The callback restores what the evaluation itself
    changes (torch's CPU generator and the model device's CUDA generator,
    Python's ``random`` and NumPy's global state, every module's mode,
    written back without calling ``train()``, grad mode and autocast, and
    the EMA swap), and a tripwire raises
    :class:`~dlmkit.exceptions.EvaluationContractError` on a tracked write
    or replacement of the parameters, gradients, buffers, hooks, the
    optimizer's state tensors and torch's process-wide settings. It is not a
    proof that nothing changed: writes through ``.data``, hooks replaced by
    as many others, the optimizer's scalar settings, caches in Python
    attributes, generators held by others and external state go unseen,
    and an in-place operation that keeps the values (``mul_(1)``) is
    refused.

    **Records.** With ``output_dir``, each task's
    :class:`~dlmkit.evaluation.EvaluationResult` is written to
    ``<output_dir>/<name>/<label>/step-<global step, 9 digits>.json``, with
    ``conditions["training"]``: ``framework`` (``"transformers"``),
    ``framework_version``, ``name``, ``label``, ``global_step``,
    ``every_n_steps``, ``seed``, ``task_seed``, ``weights`` (``"ema"`` or
    ``"training"``), ``ema_decay``, ``precision`` (``"bf16"``, ``"fp16"``
    or ``"fp32"`` from the arguments), ``autocast`` (``False``),
    ``model_mode`` (``"eval"``) and ``seconds``. A record is written to a
    new temporary file and linked to its name, so a reader sees all of it or
    nothing and no file is overwritten (a second record of one step raises
    ``FileExistsError``); it is not made durable against a power loss. When
    training begins, the temporary files that an interrupted write left
    under ``<output_dir>/<name>`` are removed, and a new run that finds
    records there, or a resumed run that finds records of steps after the
    checkpoint's, raises ``FileExistsError`` naming them: nothing is moved.
    Passing a directory that belongs to this run is the caller's
    responsibility; the callback checks the settings only in part. In
    memory, the callback keeps the latest result of each task
    (:attr:`latest`, :attr:`latest_step`); the history is in the records and
    ``state.log_history``.

    **Resuming.** The callback keeps nothing in ``Trainer``'s checkpoints. A
    run resumed from the checkpoint of step ``G`` evaluates only the
    evaluations due after ``G`` (the scheduled steps, and the final step
    when it is reached). With ``output_dir``, its records of the latest step
    at or before ``G`` are read when training begins, and ``ValueError`` is
    raised if their ``every_n_steps``, ``seed`` or set of labels differ from
    the callback's; without such a record (no ``output_dir``, none written
    yet, or a checkpoint saved before the callback was added), nothing is
    checked. ``Trainer`` saves a step's checkpoint after every callback's
    ``on_step_end`` of that step, so when step ``G`` was due and records are
    written, the checkpoint of ``G`` comes after the record of ``G``. A
    resumed run does not detect a record that is missing. A resumed run with
    ``ema`` is refused (``ValueError``), as ``EMATrainerCallback`` refuses
    it: the average is not in ``Trainer``'s checkpoints.

    **Logging.** At every evaluation, ``{"eval/<label>/<metric>": value,
    ..., "step": global_step}`` is appended to ``state.log_history``,
    whatever ``logging_steps`` is, before ``Trainer`` logs the step: the
    entry at step ``k`` evaluates the weights after ``k`` optimizer updates
    (the average with ``ema``). ``Trainer``'s ``loss`` entry at step ``k``
    is the mean loss of the micro-batches of the ``k``-th update (with
    ``logging_steps=1``), computed in training mode with the weights after
    ``k - 1`` updates. The entries are kept in the checkpoints'
    ``trainer_state.json`` (non-finite values as ``Infinity`` and ``NaN``)
    and come back with a resumed run. They do not go through ``on_log``, so
    the ``report_to`` integrations and callbacks that read ``on_log`` do not
    receive them, and ``metric_for_best_model`` and early stopping, which
    read ``evaluate``'s metrics, cannot use them. One line goes to the
    ``dlmkit.training`` logger at INFO.

    **Refused** when training begins (``ValueError``): more than one
    process or a parallel mode other than ``NOT_PARALLEL``
    (``torch.distributed``, ``DataParallel`` on several GPUs, DeepSpeed and
    FSDP), a device other than a CPU or a CUDA device, a resumed run with
    ``ema``, an ``ema`` that has not started in this run (not among the
    trainer's callbacks, or listed after this one), a model without
    accelerate's autocast wrapper under ``bf16`` or ``fp16``, and two
    ``EvaluationTrainerCallback`` with the same ``name`` or a label in
    common; before an evaluation, an ``ema`` that another run has started
    since (an ``EMATrainerCallback`` serves one run at a time). Concurrent
    training runs in threads are not verified.

    Args:
        tasks: The tasks by label. A label is letters, digits, ``_``, ``.``
            and ``-`` (not ``.`` or ``..``): a directory name and the middle
            of the logged names.
        name: The callback's name, unique in the training, with the rules of
            a label: the directory of its records.
        every_n_steps: Evaluate every this many optimizer steps.
        seed: The seed from which each task's generator is derived.
        sampler: The sampler of the generation tasks, required with one and
            refused without. A task that takes a sampler of its own (one
            that decides what it estimates) keeps it; this one is the
            runner's, which generates.
        batch_size: The most examples at once (``evaluate``'s).
        pad_token_id: For the generation tasks, as ``evaluate`` takes it.
        ema: The :class:`EMATrainerCallback` whose average to evaluate.
        output_dir: The directory of the records, or ``None`` for none.
        evaluate_final_step: Also evaluate the step that reaches
            ``TrainingArguments.max_steps``.
        weights_sha256: Record the SHA-256 of the evaluated weights
            (``evaluate``'s).

    Raises:
        ValueError: For an invalid name, label, ``every_n_steps`` or
            ``batch_size``, no task, a generation task without a sampler, or
            a sampler or ``pad_token_id`` without a generation task.
        TypeError: For a task of neither kind, a seed that is not an
            integer, or an ``ema`` that is not an ``EMATrainerCallback``.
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
        ema: EMATrainerCallback | None = None,
        output_dir: str | os.PathLike[str] | None = None,
        evaluate_final_step: bool = True,
        weights_sha256: bool = False,
    ) -> None:
        if ema is not None and not isinstance(ema, EMATrainerCallback):
            raise TypeError(
                f"ema must be an EMATrainerCallback, got {type(ema).__name__}"
            )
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
        # The diffusion method that the trained plain model is trained with
        # (see the class): set by the trainer on every evaluation callback it
        # is given, at construction and when callbacks are added.
        self._method: DiffusionMethod | None = None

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

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        if model is None:
            raise ValueError("EvaluationTrainerCallback needs the model from Trainer")
        accelerate_state = import_optional("accelerate.state")
        distributed = accelerate_state.PartialState().distributed_type
        device = args.device
        if (
            args.parallel_mode != ParallelMode.NOT_PARALLEL
            or args.world_size != 1
            or distributed.value != "NO"
            or device.type not in ("cpu", "cuda")
        ):
            raise ValueError(
                "EvaluationTrainerCallback runs in a single process on one CPU or "
                f"CUDA device; parallel mode {args.parallel_mode.value}, world size "
                f"{args.world_size}, distributed type {distributed.value} on "
                f"{device} is not supported"
            )
        step = state.global_step
        if self.ema is not None and step > 0:
            raise ValueError(
                f"EvaluationTrainerCallback {self.name!r} cannot evaluate the moving "
                f"average of a run resumed at step {step}: EMATrainerCallback does "
                "not save the average in Trainer's checkpoints"
            )
        # Every callback's on_train_begin receives this run's state, in the
        # order of the callbacks: an EMA listed before has started in it.
        if self.ema is not None and not self.ema._started_in(state):
            raise ValueError(
                "the EMATrainerCallback given as ema has not started in this run: "
                "it is not among the trainer's callbacks, or it comes after the "
                "EvaluationTrainerCallback; list it before, so that the average "
                "is updated before it is evaluated"
            )
        if _mixed_precision(args) and not _has_accelerate_wrapper(model):
            raise _missing_wrapper(args)
        _register(state, self._evaluation)
        directory = self._evaluation.directory
        if directory is not None and step > 0:
            saved = recorded_settings(directory, step)
            if saved is not None:
                self._evaluation.check_settings(
                    saved, source=f"its records at or before step {step}"
                )
        self._evaluation.start(step)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        **kwargs: Any,
    ) -> None:
        step = state.global_step
        max_steps = args.max_steps if args.max_steps > 0 else None
        if not self._evaluation.is_due(step, max_steps):
            return
        if model is None:
            raise ValueError("EvaluationTrainerCallback needs the model from Trainer")
        training = {
            "framework": "transformers",
            "framework_version": transformers.__version__,
            "weights": "training" if self.ema is None else "ema",
            "ema_decay": None if self.ema is None else self.ema.decay,
            "precision": _precision(args),
        }
        if self.ema is not None and not self.ema._started_in(state):
            raise ValueError(
                "the EMATrainerCallback given as ema has been started by another "
                "run since this run began, which replaced its average; an "
                "EMATrainerCallback serves one run at a time"
            )
        weights = (
            contextlib.nullcontext()
            if self.ema is None
            else self.ema.ema_weights(model)
        )
        with weights, _original_forward(model, args):
            metrics = self._evaluation.run(
                model,
                step,
                optimizers=[] if optimizer is None else [optimizer],
                training=training,
                method=self._method,
            )
        state.log_history.append({**metrics, "step": step})
