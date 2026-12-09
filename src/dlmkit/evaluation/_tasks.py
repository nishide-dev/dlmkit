"""The task abstraction: examples, and their generation and scoring or their
scoring with the model, registered by name."""

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, TypeVar

import torch
from torch import Tensor

from dlmkit.registry import _is_redefinition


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

    ``attention_mask`` (``[seq_len]`` bool, with a prompt only) marks
    padding with False, as a tokenizer's mask of a left-padded prompt does.
    Padding is fixed (it keeps the token of ``prompt_ids``), is not counted
    among the free positions and is not attended to: the runner passes the
    mask to the sampler's ``attention_mask`` (see
    :meth:`dlmkit.samplers.Sampler.sample`).

    Raises:
        ValueError: If ``seq_len`` is not positive, only one of the two prompt
            tensors is given, ``attention_mask`` is given without them, a
            shape differs from ``[seq_len]``, a mask is not boolean, or no
            free position is left.
    """

    seq_len: int
    prompt_ids: Tensor | None = None
    prompt_mask: Tensor | None = None
    attention_mask: Tensor | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seq_len, bool) or not isinstance(self.seq_len, int):
            raise TypeError(f"seq_len must be an integer, got {self.seq_len!r}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")
        if (self.prompt_ids is None) != (self.prompt_mask is None):
            raise ValueError("give both prompt_ids and prompt_mask, or neither")
        if self.attention_mask is not None and self.prompt_ids is None:
            raise ValueError(
                "attention_mask marks the padding of a prompt and needs prompt_ids "
                "and prompt_mask"
            )
        if self.prompt_ids is not None and self.prompt_mask is not None:
            tensors = [
                ("prompt_ids", self.prompt_ids),
                ("prompt_mask", self.prompt_mask),
            ]
            if self.attention_mask is not None:
                tensors.append(("attention_mask", self.attention_mask))
            for name, value in tensors:
                if tuple(value.shape) != (self.seq_len,):
                    raise ValueError(
                        f"{name} must have shape [{self.seq_len}], got "
                        f"{tuple(value.shape)}"
                    )
                if name != "prompt_ids" and value.dtype != torch.bool:
                    raise ValueError(f"{name} must be boolean, got {value.dtype}")
            if self.num_free == 0:
                raise ValueError("the request leaves no position to generate")

    @property
    def fixed(self) -> Tensor | None:
        """``[seq_len]`` bool, True at the fixed positions (the prompt and its
        padding), or ``None`` without a prompt."""
        if self.prompt_mask is None:
            return None
        if self.attention_mask is None:
            return self.prompt_mask
        return self.prompt_mask | ~self.attention_mask

    @property
    def num_free(self) -> int:
        """The number of positions to generate."""
        fixed = self.fixed
        if fixed is None:
            return self.seq_len
        return self.seq_len - int(fixed.sum())


@dataclass(frozen=True)
class TaskScores:
    """What a task's scoring returns for a batch of examples.

    Attributes:
        per_example: One mapping of metric names to numbers per example, in
            the order of the examples.
        totals: Numbers that the task sums over batches (counts, sums of
            negative log-likelihoods); :meth:`Task.aggregate` reads them.
    """

    per_example: list[dict[str, float]]
    totals: dict[str, float] = field(default_factory=dict)


class Task(ABC):
    """An evaluation task: where its examples come from and how they are
    scored. A task is one of two kinds, which the runner
    (:func:`dlmkit.evaluation.evaluate`) tells apart by its class:

    - :class:`GenerationTask`: each example becomes a generation request, a
      sampler generates it, and the task scores the generated tokens without
      the model.
    - :class:`ModelScoringTask`: the task scores its examples with the model
      itself and a generator (a likelihood, for example); no sampler.

    A task is registered by name with :func:`register_task`, so that it can
    be made from its name with :func:`make_task`. It may override
    :meth:`aggregate` (the default averages every per-example metric),
    :meth:`config` (the arguments to record) and :meth:`provenance` (where
    the examples come from; by default the SHA-256 of the examples).

    Attributes:
        name: The registered name, set by :func:`register_task`.
        kind: ``"generation"`` or ``"model_scoring"``, set by the two base
            classes.
    """

    name: str = ""
    kind: ClassVar[str] = ""

    @abstractmethod
    def examples(self) -> Sequence[Mapping[str, Any]]:
        """The examples, in a fixed order (a dataset's rows, or generated)."""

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

    def provenance(self) -> dict[str, Any]:
        """Where the examples come from, for the evaluation record: by
        default the number of examples and the SHA-256 of their canonical
        JSON (sorted keys, no spaces between JSON tokens, so the hash does
        not depend on the order of mapping entries; the exact conversion and
        serialisation are in ``docs/concepts/evaluation/index.md``, "Running
        and records"). A task read from a dataset adds its repository,
        revision, split and columns."""
        from dlmkit.evaluation._records import json_sha256

        examples = list(self.examples())
        return {"num_examples": len(examples), "examples_sha256": json_sha256(examples)}


class GenerationTask(Task):
    """A task whose examples are generated by a sampler and then scored.

    A subclass implements :meth:`examples`, :meth:`request` and
    :meth:`score`. The task never calls the model.
    """

    kind: ClassVar[str] = "generation"

    @abstractmethod
    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        """The generation request of one example."""

    @abstractmethod
    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        """Score generated tokens.

        A task that can score rows of different lengths takes an optional
        keyword ``lengths`` too: ``score(examples, tokens, *, lengths=None)``.
        The runner passes it only when the task's signature names it and the
        sampler returned lengths (``SamplerOutput.lengths``, a sampler with
        an end-of-sequence rule); ``lengths[i]`` is where row ``i`` ends in
        the request's own coordinates (``tokens[i, :lengths[i]]`` is its
        output, the positions after it hold the sampler's padding), ``[N]``
        long on the CPU. A sampler that declares ``variable_length`` is
        refused, before anything is generated, with a task whose ``score``
        does not name it. The keyword is not part of this abstract signature,
        so that a task without it stays a valid subclass.

        Args:
            examples: The examples of one batch.
            tokens: ``[N, L]``, the generated sequences of these examples (on
                the CPU), with the prompt's tokens at the fixed positions.
        """


class ModelScoringTask(Task):
    """A task that scores its examples with the model, without a sampler.

    A subclass implements :meth:`examples` and :meth:`score_with_model`.
    """

    kind: ClassVar[str] = "model_scoring"

    @abstractmethod
    def score_with_model(
        self,
        model: Any,
        examples: Sequence[Mapping[str, Any]],
        *,
        generator: torch.Generator,
    ) -> TaskScores:
        """Score one batch of examples with ``model``, drawing every random
        number from ``generator``."""


_TaskType = TypeVar("_TaskType", bound=type[Task])

_TASKS: dict[str, type[Task]] = {}
_NAMES: dict[type[Task], str] = {}
_LOCK = threading.RLock()

BUILTIN_TASKS = {
    "countdown_prompted": "dlmkit.evaluation.tasks.countdown",
    "discrete_time_likelihood_bound": (
        "dlmkit.evaluation.tasks.discrete_time_likelihood"
    ),
    "held_out_batch_one_loss": "dlmkit.evaluation.tasks.held_out_loss",
    "humaneval_infilling": "dlmkit.evaluation.tasks.humaneval",
    "masked_likelihood_bound": "dlmkit.evaluation.tasks.masked_likelihood",
    "score_entropy_likelihood_bound": (
        "dlmkit.evaluation.tasks.score_entropy_likelihood"
    ),
    "sudoku_4x4_prompted": "dlmkit.evaluation.tasks.sudoku_4x4",
    "sudoku_infilling": "dlmkit.evaluation.tasks.sudoku",
    "unconditional_generation": "dlmkit.evaluation.tasks.unconditional",
}
"""The built-in task names and the modules that register them (imported on
first lookup)."""


def register_task(name: str) -> Callable[[_TaskType], _TaskType]:
    """Register a :class:`Task` subclass under ``name`` (a class decorator).

    The conventions are those of the component registry
    (:func:`dlmkit.registry.register`): one class, one name. Registering the
    same class under the same name again does nothing, and a new definition
    of the registered class (another class with the same module and
    qualified name, as re-running a notebook cell or reloading a module
    makes) replaces it; a name taken by another class, a class already
    registered under another name and a built-in name used outside its
    module are refused. The class's
    :attr:`Task.name` is set to ``name``. A subclass of a registered task is
    a class of its own and is registered under a name of its own.

    Raises:
        TypeError: If ``name`` is not a non-empty string, or the decorated
            class is not a subclass of ``GenerationTask`` or
            ``ModelScoringTask``.
        ValueError: If ``name`` is reserved for a built-in task or taken by
            another class, or the class is registered under another name.
    """
    if not isinstance(name, str) or not name:
        raise TypeError(f"a task name must be a non-empty str, got {name!r}")

    def decorate(cls: _TaskType) -> _TaskType:
        if not (
            isinstance(cls, type) and issubclass(cls, GenerationTask | ModelScoringTask)
        ):
            raise TypeError(
                f"{cls!r} is not a subclass of GenerationTask or ModelScoringTask"
            )
        module = BUILTIN_TASKS.get(name)
        if module is not None and cls.__module__ != module:
            raise ValueError(f"the task name {name!r} is reserved for a built-in task")
        with _LOCK:
            existing = _TASKS.get(name)
            if existing is cls:
                return cls
            if existing is not None and not _is_redefinition(existing, cls):
                raise ValueError(
                    f"the task name {name!r} is taken by {existing.__qualname__}"
                )
            if cls in _NAMES:
                raise ValueError(
                    f"{cls.__qualname__} is already registered as {_NAMES[cls]!r}"
                )
            if existing is not None:
                del _NAMES[existing]
            _TASKS[name] = cls
            _NAMES[cls] = name
            cls.name = name
        return cls

    return decorate


def task_class(name: str) -> type[Task]:
    """The task class registered under ``name``.

    Raises:
        ValueError: If no task is registered under ``name``.
    """
    module = BUILTIN_TASKS.get(name)
    if module is not None:
        import importlib

        importlib.import_module(module)
    with _LOCK:
        found = _TASKS.get(name)
        if found is None:
            raise ValueError(
                f"no task is registered as {name!r}; registered: {registered_tasks()}; "
                "import the module that registers it first"
            )
        return found


def make_task(name: str, /, **arguments: Any) -> Task:
    """Make the task registered under ``name`` with ``arguments``.

    Raises:
        ValueError: If no task is registered under ``name``.
    """
    return task_class(name)(**arguments)


def registered_tasks() -> list[str]:
    """The registered task names, the built-in ones included."""
    with _LOCK:
        return sorted({*_TASKS, *BUILTIN_TASKS})
