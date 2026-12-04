"""The task abstraction: examples, generation requests and scoring, by name."""

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import torch
from torch import Tensor


@dataclass(frozen=True)
class GenerationRequest:
    """How one example becomes one sequence to generate.

    The canvas has ``seq_len`` positions. Without a prompt every position is
    free. With ``prompt_ids`` and ``prompt_mask`` (both ``[seq_len]``), the
    positions where the mask is True are fixed to the prompt's tokens and the
    others are free: a prefix prompt, or givens anywhere on the canvas, as in
    fixed-position infilling. The runner passes them to the sampler's
    ``prompt_ids`` and ``prompt_mask``; the tokens of ``prompt_ids`` at free
    positions are not read for generation, but must be tokens of the
    vocabulary other than the mask token.

    Raises:
        ValueError: If ``seq_len`` is not positive, only one of the two prompt
            tensors is given, their shapes differ from ``[seq_len]``, the mask
            is not boolean, or it leaves no free position.
    """

    seq_len: int
    prompt_ids: Tensor | None = None
    prompt_mask: Tensor | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seq_len, bool) or not isinstance(self.seq_len, int):
            raise TypeError(f"seq_len must be an integer, got {self.seq_len!r}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")
        if (self.prompt_ids is None) != (self.prompt_mask is None):
            raise ValueError("give both prompt_ids and prompt_mask, or neither")
        if self.prompt_ids is not None and self.prompt_mask is not None:
            for name, value in (
                ("prompt_ids", self.prompt_ids),
                ("prompt_mask", self.prompt_mask),
            ):
                if tuple(value.shape) != (self.seq_len,):
                    raise ValueError(
                        f"{name} must have shape [{self.seq_len}], got "
                        f"{tuple(value.shape)}"
                    )
            if self.prompt_mask.dtype != torch.bool:
                raise ValueError(
                    f"prompt_mask must be boolean, got {self.prompt_mask.dtype}"
                )
            if bool(self.prompt_mask.all()):
                raise ValueError("the request leaves no position to generate")

    @property
    def num_free(self) -> int:
        """The number of positions to generate."""
        if self.prompt_mask is None:
            return self.seq_len
        return self.seq_len - int(self.prompt_mask.sum())


@dataclass(frozen=True)
class TaskScores:
    """What :meth:`Task.score` returns for a batch of examples.

    Attributes:
        per_example: One mapping of metric names to numbers per example, in
            the order of the examples.
        totals: Sums that the task aggregates over batches (counts, sums of
            negative log-likelihoods); :meth:`Task.aggregate` reads them.
    """

    per_example: list[dict[str, float]]
    totals: dict[str, float] = field(default_factory=dict)


class Task(ABC):
    """An evaluation task: where examples come from, how each becomes a
    generation request, and how the generated tokens are scored.

    A subclass implements :meth:`examples`, :meth:`request` and
    :meth:`score`, and may override :meth:`aggregate` (the default averages
    every per-example metric) and :meth:`config` (the arguments to record).
    It is registered by name with :func:`register_task`, so that it can be
    made from its name with :func:`make_task`. The runner
    (:func:`dlmkit.evaluation.evaluate`) generates the requests with a model
    and a sampler and calls the task to score them; the task never calls the
    model.

    Attributes:
        name: The registered name, set by :func:`register_task`.
    """

    name: str = ""

    @abstractmethod
    def examples(self) -> Sequence[Mapping[str, Any]]:
        """The examples, in a fixed order (a dataset's rows, or generated)."""

    @abstractmethod
    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        """The generation request of one example."""

    @abstractmethod
    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        """Score generated tokens.

        Args:
            examples: The examples of one batch.
            tokens: ``[N, L]``, the generated sequences of these examples (on
                the CPU), with the prompt's tokens at the fixed positions.
        """

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        """The task's metrics over every batch: by default, the mean of each
        per-example metric over all examples."""
        rows = [row for batch in scores for row in batch.per_example]
        if not rows:
            return {}
        names = sorted({name for row in rows for name in row})
        return {
            name: sum(row[name] for row in rows if name in row)
            / sum(1 for row in rows if name in row)
            for name in names
        }

    def config(self) -> dict[str, Any]:
        """The task's arguments as JSON values, for the evaluation record."""
        return {}


_TaskType = TypeVar("_TaskType", bound=type[Task])

_TASKS: dict[str, type[Task]] = {}
_LOCK = threading.RLock()

BUILTIN_TASKS = {
    "sudoku_infilling": "dlmkit.evaluation._sudoku",
    "unconditional_generation": "dlmkit.evaluation._unconditional",
}
"""The built-in task names and the modules that register them (imported on
first lookup)."""


def register_task(name: str) -> Callable[[_TaskType], _TaskType]:
    """Register a :class:`Task` subclass under ``name`` (a class decorator).

    The built-in names are reserved for the built-in tasks.

    Raises:
        TypeError: If the decorated class is not a ``Task`` subclass.
        ValueError: If ``name`` is empty or already taken by another class.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"a task name must be a non-empty string, got {name!r}")

    def decorate(cls: _TaskType) -> _TaskType:
        if not (isinstance(cls, type) and issubclass(cls, Task)):
            raise TypeError(f"{cls!r} is not a subclass of Task")
        module = BUILTIN_TASKS.get(name)
        if module is not None and cls.__module__ != module:
            raise ValueError(f"the task name {name!r} is reserved for a built-in task")
        with _LOCK:
            existing = _TASKS.get(name)
            if existing is not None and existing is not cls:
                raise ValueError(
                    f"the task name {name!r} is taken by {existing.__qualname__}"
                )
            _TASKS[name] = cls
            cls.name = name
        return cls

    return decorate


def task_class(name: str) -> type[Task]:
    """The task class registered under ``name``.

    Raises:
        KeyError: If no task is registered under ``name``.
    """
    module = BUILTIN_TASKS.get(name)
    if module is not None:
        import importlib

        importlib.import_module(module)
    with _LOCK:
        found = _TASKS.get(name)
        if found is None:
            raise KeyError(
                f"no task is registered as {name!r}; registered: {registered_tasks()}"
            )
        return found


def make_task(name: str, /, **arguments: Any) -> Task:
    """Make the task registered under ``name`` with ``arguments``."""
    return task_class(name)(**arguments)


def registered_tasks() -> list[str]:
    """The registered task names, the built-in ones included."""
    with _LOCK:
        return sorted({*_TASKS, *BUILTIN_TASKS})
