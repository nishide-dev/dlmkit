"""Evaluation on a schedule during training: the part that the callbacks of
the training frameworks share (no Lightning, no ``Trainer`` here).

It runs tasks with :func:`~dlmkit.evaluation.evaluate_bound` at the optimizer steps
of a schedule, restores what the evaluation itself changes, checks a
tripwire on what the tasks must not change, writes one record per task and
step, and keeps the latest result of each task.
"""

import contextlib
import json
import logging
import os
import random
import re
import secrets
import time
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from dlmkit.evaluation._runner import EvaluationResult, evaluate_bound
from dlmkit.evaluation._tasks import GenerationTask, ModelScoringTask, Task
from dlmkit.exceptions import EvaluationContractError
from dlmkit.training._seeds import derive_seed

if TYPE_CHECKING:
    from dlmkit.methods.method import DiffusionMethod
    from dlmkit.samplers.base import SamplingModel

logger = logging.getLogger("dlmkit.training")

_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_RECORD = re.compile(r"step-(\d+)\.json")
_TEMPORARY = ".step-*.tmp"
_SHOWN = 20
"""The most paths an error message lists."""


def check_name(value: object, what: str) -> str:
    """``value`` if it is a non-empty string of letters, digits, ``_``,
    ``.`` and ``-`` other than ``.`` and ``..`` (a directory name and a part
    of a logged name, without ``/``)."""
    if not isinstance(value, str) or not _NAME.fullmatch(value) or value in {".", ".."}:
        raise ValueError(
            f"a {what} is a non-empty string of letters, digits, '_', '.' and "
            f"'-', other than '.' and '..'; got {value!r}"
        )
    return value


def _positive_integer(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be a positive integer, got {value!r}")
    return value


# --- what the evaluation restores, and the tripwire ---------------------------


def _globals() -> dict[str, Any]:
    return {
        "default_dtype": torch.get_default_dtype(),
        "default_device": str(torch.get_default_device()),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn.benchmark": torch.backends.cudnn.benchmark,
        "cudnn.deterministic": torch.backends.cudnn.deterministic,
        "anomaly_mode": torch.is_anomaly_enabled(),
    }


def _tracked(tensor: torch.Tensor | None) -> tuple[int, int] | None:
    """A tensor's identity and version counter (advanced by every in-place
    write that autograd tracks, under ``no_grad`` too)."""
    return None if tensor is None else (id(tensor), tensor._version)


def _snapshot(
    model: nn.Module, optimizers: Sequence[torch.optim.Optimizer]
) -> dict[str, dict[str, Any]]:
    parameters = {
        name: (_tracked(p), p.requires_grad, _tracked(p.grad))
        for name, p in model.named_parameters(remove_duplicate=False)
    }
    buffers = {
        name: _tracked(b) for name, b in model.named_buffers(remove_duplicate=False)
    }
    hooks = {
        name: (
            len(m._forward_hooks),
            len(m._forward_pre_hooks),
            len(m._backward_hooks),
            len(m._backward_pre_hooks),
        )
        for name, m in model.named_modules()
    }
    optimizer = {
        f"{i}.{j}.{key}": _tracked(value)
        for i, o in enumerate(optimizers)
        for j, state in enumerate(o.state.values())
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
    }
    return {
        "parameters": parameters,
        "buffers": buffers,
        "hooks": hooks,
        "optimizer": optimizer,
        "globals": _globals(),
    }


def _differences(
    before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]
) -> list[str]:
    changed = []
    for section, entries in before.items():
        later = after[section]
        for key in sorted(entries.keys() | later.keys()):
            if entries.get(key) != later.get(key):
                changed.append(f"{section}:{key}")
    return changed


def evaluation_device(model: nn.Module) -> torch.device:
    """The device the model evaluates on (its ``device``, else its first
    parameter's, else the CPU), as :func:`~dlmkit.evaluation.evaluate`
    chooses it."""
    from dlmkit.samplers.base import sampling_device

    return sampling_device(model, None)


@contextlib.contextmanager
def isolated(
    model: nn.Module, optimizers: Sequence[torch.optim.Optimizer] = ()
) -> Generator[None]:
    """Run the block as an evaluation inside a training step.

    Restored afterwards, also when the block raises: torch's CPU generator
    and the CUDA generator of the model's device, Python's ``random`` and
    NumPy's global state, and every module's mode (written back to
    ``training``, without calling an overridden ``train()``). Inside: every
    module in eval mode (``model.eval()``), no gradients, autocast off.

    Then, if the block completed, the tripwire: the identity and version of
    the parameters, gradients and buffers, ``requires_grad``, the number of
    hooks of each module, the identity and version of the optimizers' state
    tensors and torch's process-wide settings are compared with what they
    were before, and any difference raises :class:`EvaluationContractError`.
    """
    # NumPy is a dependency of transformers; imported here so that a task
    # that imports it first does not escape the restore.
    import numpy as np

    device = evaluation_device(model)
    devices: list[int] = []
    if device.type == "cuda":
        devices = [
            torch.cuda.current_device() if device.index is None else device.index
        ]
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    modes = [(module, module.training) for module in model.modules()]
    before = _snapshot(model, optimizers)
    with torch.random.fork_rng(devices=devices, device_type="cuda"):
        try:
            model.eval()
            with torch.no_grad(), torch.autocast(device.type, enabled=False):
                yield
        finally:
            for module, training in modes:
                module.training = training
            random.setstate(python_state)
            np.random.set_state(numpy_state)
    changed = _differences(before, _snapshot(model, optimizers))
    if changed:
        shown = ", ".join(changed[:_SHOWN])
        more = f" and {len(changed) - _SHOWN} more" if len(changed) > _SHOWN else ""
        raise EvaluationContractError(
            "an evaluation task changed what the training holds (a write or "
            f"replacement the tripwire tracks): {shown}{more}"
        )


# --- records ------------------------------------------------------------------


def record_path(directory: Path, label: str, step: int) -> Path:
    return directory / label / f"step-{step:09d}.json"


def _listed(paths: Sequence[Path]) -> str:
    shown = ", ".join(str(p) for p in paths[:_SHOWN])
    more = f" and {len(paths) - _SHOWN} more" if len(paths) > _SHOWN else ""
    return shown + more


def prepare_records(directory: Path, start_step: int) -> None:
    """Make ``directory`` (one evaluation's records, ``<label>/step-<n>.json``)
    ready for a run that starts at ``start_step``.

    Removes the temporary files that an interrupted write left in it (only
    under ``directory``). Raises ``FileExistsError`` naming the records that
    the run would contradict: any record for a run that starts at step 0,
    the records of later steps for a resumed one (``start_step > 0``).
    Nothing is moved.
    """
    for path in directory.glob(f"*/{_TEMPORARY}"):
        path.unlink(missing_ok=True)
    found = []
    for path in sorted(directory.glob("*/step-*.json")):
        match = _RECORD.fullmatch(path.name)
        if match is None:
            continue
        # A new run refuses every record; a resumed one those after its step.
        if start_step == 0 or int(match.group(1)) > start_step:
            found.append(path)
    if not found:
        return
    if start_step == 0:
        what = "a new run found evaluation records"
    else:
        what = f"the run resumes at step {start_step} and found later records"
    raise FileExistsError(
        f"{what}: {_listed(found)}. They may come from another run or from "
        "the steps after the checkpoint that an earlier attempt ran; move them "
        "to another place, or pass another output_dir"
    )


def recorded_settings(directory: Path, step: int) -> dict[str, Any] | None:
    """The settings that the latest records at or before ``step`` under
    ``directory`` were written with (``name``, ``every_n_steps``, ``seed``
    and the labels recorded at that step, as :meth:`ScheduledEvaluation.settings`
    gives them), or ``None`` when there is no such record."""
    steps: dict[int, list[Path]] = {}
    for path in directory.glob("*/step-*.json"):
        match = _RECORD.fullmatch(path.name)
        if match is not None and int(match.group(1)) <= step:
            steps.setdefault(int(match.group(1)), []).append(path)
    if not steps:
        return None
    trainings = [
        json.loads(path.read_text(encoding="utf-8"))["conditions"]["training"]
        for path in sorted(steps[max(steps)])
    ]
    return {
        "name": trainings[0]["name"],
        "every_n_steps": trainings[0]["every_n_steps"],
        "seed": trainings[0]["seed"],
        "labels": sorted(training["label"] for training in trainings),
    }


def write_record(path: Path, text: str) -> None:
    """Publish ``text`` at ``path`` without overwriting.

    The text goes to a new temporary file next to it, which is then linked
    to ``path`` (``FileExistsError`` if ``path`` exists) and removed: a
    reader sees the whole record or none, and an existing file is never
    replaced. Not made durable against a power loss.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as file:
            file.write(text)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# --- the schedule -------------------------------------------------------------


class ScheduledEvaluation:
    """Tasks evaluated at the optimizer steps of a schedule (see the
    callbacks for the arguments)."""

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
        output_dir: str | os.PathLike[str] | None = None,
        evaluate_final_step: bool = True,
        weights_sha256: bool = False,
    ) -> None:
        self.name = check_name(name, "name")
        self.every_n_steps = _positive_integer(every_n_steps, "every_n_steps")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an integer, got {seed!r}")
        self.seed = seed
        self.batch_size = _positive_integer(batch_size, "batch_size")
        if not tasks:
            raise ValueError("an evaluation needs at least one task")
        for label, task in tasks.items():
            check_name(label, "label")
            if not isinstance(task, GenerationTask | ModelScoringTask):
                raise TypeError(
                    f"the task {label!r} ({type(task).__name__}) is neither a "
                    "GenerationTask nor a ModelScoringTask"
                )
        self.tasks = dict(tasks)
        generation = [k for k, t in self.tasks.items() if isinstance(t, GenerationTask)]
        if generation and sampler is None:
            raise ValueError(f"a generation task needs a sampler: {generation}")
        if not generation and (sampler is not None or pad_token_id is not None):
            raise ValueError(
                "a sampler and pad_token_id are for generation tasks, and no task "
                "generates"
            )
        self.sampler = sampler
        self.pad_token_id = pad_token_id
        self.directory = None if output_dir is None else Path(output_dir) / self.name
        self.evaluate_final_step = bool(evaluate_final_step)
        self.weights_sha256 = bool(weights_sha256)
        self.latest: dict[str, EvaluationResult] = {}
        self.latest_step: int | None = None

    @property
    def labels(self) -> list[str]:
        return sorted(self.tasks)

    def settings(self) -> dict[str, Any]:
        """What a checkpoint keeps to check a resumed run against."""
        return {
            "name": self.name,
            "every_n_steps": self.every_n_steps,
            "seed": self.seed,
            "labels": self.labels,
        }

    def check_settings(
        self, saved: Mapping[str, Any], source: str = "a checkpoint"
    ) -> None:
        """Raise ``ValueError`` if the settings saved in ``source`` (a
        checkpoint, or the records) differ."""
        current = self.settings()
        differ = [k for k in current if saved.get(k) != current[k]]
        if differ:
            raise ValueError(
                f"the evaluation {self.name!r} resumes from {source} whose "
                f"{', '.join(differ)} differ: saved "
                f"{ {k: saved.get(k) for k in differ} }, now "
                f"{ {k: current[k] for k in differ} }"
            )

    def is_due(self, step: int, max_steps: int | None) -> bool:
        """Whether optimizer step ``step`` (from 1) is evaluated: a multiple
        of ``every_n_steps``, or, with ``evaluate_final_step``, the
        configured maximum ``max_steps`` (``None`` when there is none)."""
        if step < 1:
            return False
        if step % self.every_n_steps == 0:
            return True
        return self.evaluate_final_step and max_steps is not None and step == max_steps

    def start(self, step: int) -> None:
        """Prepare the records for a run that starts at ``step``."""
        if self.directory is not None:
            prepare_records(self.directory, step)

    def run(
        self,
        model: nn.Module,
        step: int,
        *,
        optimizers: Sequence[torch.optim.Optimizer],
        training: Mapping[str, Any],
        method: "DiffusionMethod | None" = None,
    ) -> dict[str, float]:
        """Evaluate every task on ``model`` at ``step``, write the records,
        keep the latest results and return the metrics as
        ``eval/<label>/<metric>``. ``training`` goes to each record's
        ``conditions["training"]`` with what this evaluation adds.

        With ``method`` (for a model trained with a diffusion method), the
        tasks evaluate ``method.bind(model)``, checked once before any task
        runs; the restore and the tripwire then cover the method's modules
        too."""
        evaluated: nn.Module = model
        if method is not None:
            from dlmkit.methods.method import DiffusionMethod

            if not isinstance(method, DiffusionMethod):
                raise TypeError(
                    f"method must be a DiffusionMethod, got {type(method).__name__}"
                )
            evaluated = method.bind(model)
        device = evaluation_device(evaluated)
        sampling_model: SamplingModel = evaluated  # ty: ignore[invalid-assignment]  # a bound method is a SamplingModel; nn.Module is not typed as one
        results: dict[str, tuple[EvaluationResult, int, float]] = {}
        with isolated(evaluated, optimizers):
            for label, task in self.tasks.items():
                task_seed = derive_seed("evaluation", self.seed, label)
                generator = torch.Generator(device=device)
                generator.manual_seed(task_seed)
                generation = isinstance(task, GenerationTask)
                begin = time.perf_counter()
                result = evaluate_bound(
                    sampling_model,
                    task,
                    generator=generator,
                    sampler=self.sampler if generation else None,
                    batch_size=self.batch_size,
                    device=device,
                    weights_sha256=self.weights_sha256,
                    pad_token_id=self.pad_token_id if generation else None,
                )
                results[label] = (result, task_seed, time.perf_counter() - begin)
        metrics: dict[str, float] = {}
        for label, (result, task_seed, seconds) in results.items():
            result.conditions["training"] = {
                **training,
                "name": self.name,
                "label": label,
                "global_step": step,
                "every_n_steps": self.every_n_steps,
                "seed": self.seed,
                "task_seed": task_seed,
                "autocast": False,
                "model_mode": "eval",
                "seconds": seconds,
            }
            if self.directory is not None:
                write_record(
                    record_path(self.directory, label, step), result.to_json(indent=1)
                )
            for metric, value in result.metrics.items():
                metrics[f"eval/{label}/{metric}"] = float(value)
        self.latest = {label: result for label, (result, _, _) in results.items()}
        self.latest_step = step
        logger.info("evaluation %s at step %d: %s", self.name, step, metrics)
        return metrics


def check_unique(evaluations: Sequence[ScheduledEvaluation]) -> None:
    """Raise ``ValueError`` if two evaluations of one training share a name
    or a label (their records, states and logged names would collide)."""
    names: set[str] = set()
    labels: dict[str, str] = {}
    for evaluation in evaluations:
        if evaluation.name in names:
            raise ValueError(
                f"two evaluation callbacks have the name {evaluation.name!r}; give "
                "each its own"
            )
        names.add(evaluation.name)
        for label in evaluation.tasks:
            if label in labels:
                raise ValueError(
                    f"the label {label!r} is in the evaluations {labels[label]!r} "
                    f"and {evaluation.name!r}; labels must be unique in a training"
                )
            labels[label] = evaluation.name
