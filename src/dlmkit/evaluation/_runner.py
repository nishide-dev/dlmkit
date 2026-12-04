"""Running a task with a model (and, for a generation task, a sampler), and
recording the conditions that produced its numbers."""

import hashlib
import importlib.metadata
import json
import platform
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import Tensor

from dlmkit.evaluation._records import (
    generator_state_sha256,
    to_json_value,
    weights_sha256,
)
from dlmkit.evaluation._tasks import (
    GenerationRequest,
    GenerationTask,
    ModelScoringTask,
    Task,
    TaskScores,
)


class _Sampler(Protocol):
    def sample(
        self,
        model: Any,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> Any: ...


@dataclass
class EvaluationResult:
    """The metrics of one run of a task, with the conditions of the run.

    Attributes:
        task: The task's registered name.
        metrics: The task's aggregated metrics.
        per_example: One mapping of metric names to numbers per example.
        conditions: How the numbers were produced:

            - ``task``: name, kind, arguments (``config()``) and ``data``,
              where the examples come from (``provenance()``: a Hub
              dataset's repository, revision, split and columns, or the
              SHA-256 of in-memory examples, and their number).
            - ``sampler`` (generation tasks): the sampler's registered
              configuration, or its class and ``repr``; ``nfe`` and
              ``nfe_per_batch``, the model calls.
            - ``generator``: its device, ``initial_seed()`` and the SHA-256
              of its state when the run started (so that a generator that
              has already drawn is told apart from a fresh one).
            - ``model``: class, number of parameters and, for a transformers
              model, the configuration's ``name_or_path``, the Hub commit it
              was loaded from (``_commit_hash``) when known and the SHA-256
              of the configuration's JSON. Without ``weights_sha256=True``,
              two checkpoints with the same configuration are
              indistinguishable in the record (``weights_sha256`` is then
              ``None``).
            - ``batch_size``, ``num_examples`` and ``environment`` (the
              versions of Python, DLMKit, torch and transformers).
        tokens: The generated sequences, one list of token ids per example,
            when the run kept them (``keep_tokens=True``).
    """

    task: str
    metrics: dict[str, float]
    per_example: list[dict[str, float]]
    conditions: dict[str, Any]
    tokens: list[list[int]] | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        """The record as JSON values (``to_json_value``: non-finite numbers
        become strings, tensors and NumPy scalars their values).

        Raises:
            TypeError: For a value that is not a JSON value, naming its path.
        """
        return to_json_value(
            {
                "task": self.task,
                "metrics": self.metrics,
                "per_example": self.per_example,
                "conditions": self.conditions,
                "tokens": self.tokens,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        """``json.dumps`` of :meth:`to_dict` (``kwargs`` are passed on)."""
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _sampler_config(sampler: object) -> dict[str, Any]:
    from dlmkit.registry import ComponentConfigError, to_config

    try:
        return {"config": to_config(sampler)}
    except ComponentConfigError:
        # Not a registered component: its class and representation only.
        return {"class": _qualified(type(sampler)), "repr": repr(sampler)}


def model_identity(model: object, *, hash_weights: bool = False) -> dict[str, Any]:
    """The model's identity for an evaluation record (see
    :class:`EvaluationResult`); ``hash_weights`` adds the SHA-256 of the
    state dict (``weights_sha256``), which reads every parameter once."""
    identity: dict[str, Any] = {"class": _qualified(type(model))}
    config = getattr(model, "config", None)
    to_json_string = getattr(config, "to_json_string", None)
    if callable(to_json_string):
        text = to_json_string(use_diff=False)
        identity["name_or_path"] = getattr(config, "name_or_path", None) or None
        commit = getattr(config, "_commit_hash", None)
        identity["commit_hash"] = commit if isinstance(commit, str) else None
        identity["config_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    if isinstance(model, torch.nn.Module):
        identity["num_parameters"] = sum(p.numel() for p in model.parameters())
        identity["weights_sha256"] = weights_sha256(model) if hash_weights else None
    elif hash_weights:
        raise TypeError("weights_sha256=True needs a torch.nn.Module")
    return identity


def environment() -> dict[str, str | None]:
    """The versions of Python, DLMKit, torch and transformers."""
    import dlmkit

    return {
        "python": platform.python_version(),
        "dlmkit": dlmkit.__version__,
        "torch": torch.__version__,
        "transformers": _version("transformers"),
    }


def _prompt(request: GenerationRequest) -> tuple[Tensor, Tensor]:
    # Requests are batched with others that have a prompt only.
    if request.prompt_ids is None or request.prompt_mask is None:
        raise AssertionError("a request without a prompt in a batch of prompts")
    return request.prompt_ids, request.prompt_mask


def _batches(requests: Sequence[GenerationRequest], batch_size: int) -> list[list[int]]:
    # Examples whose requests share the canvas length, the presence of a
    # prompt and the number of free positions are generated together (the
    # confidence unmasking sampler needs the same number of free positions
    # in every row), in chunks of batch_size, in the order of their first
    # example.
    groups: dict[tuple[int, bool, int], list[int]] = {}
    for index, request in enumerate(requests):
        key = (request.seq_len, request.prompt_mask is not None, request.num_free)
        groups.setdefault(key, []).append(index)
    batches: list[list[int]] = []
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            batches.append(indices[start : start + batch_size])
    return batches


@dataclass(frozen=True)
class _Call:
    """The arguments of one ``sampler.sample`` call."""

    indices: list[int]
    batch_size: int | None
    seq_len: int
    prompt_ids: Tensor | None
    prompt_mask: Tensor | None


def _calls(
    requests: Sequence[GenerationRequest], batch_size: int, target: torch.device
) -> list[_Call]:
    calls = []
    for indices in _batches(requests, batch_size):
        batch = [requests[i] for i in indices]
        first = batch[0]
        if first.prompt_ids is None:
            calls.append(_Call(indices, len(batch), first.seq_len, None, None))
        else:
            prompts = [_prompt(r) for r in batch]
            ids = torch.stack([p for p, _ in prompts]).to(target)
            mask = torch.stack([m for _, m in prompts]).to(target)
            calls.append(_Call(indices, None, first.seq_len, ids, mask))
    return calls


def _preflight(
    model: Any,
    sampler: object,
    calls: Sequence[_Call],
    generator: torch.Generator,
    device: torch.device | str | None,
) -> None:
    # The checks that the samplers make at the start of `sample`, made for
    # every call before the first one, so that an incompatible request fails
    # before anything is generated.
    from dlmkit.samplers.base import (
        check_generator,
        check_length,
        check_prompt,
        make_canvas,
        sampling_device,
    )

    sampling = sampling_device(model, device)
    check_generator(generator, sampling)
    check = getattr(sampler, "check", None)
    if callable(check):
        check(model)
    for call in calls:
        canvas = make_canvas(
            batch_size=call.batch_size,
            seq_len=call.seq_len,
            prompt_ids=call.prompt_ids,
            prompt_mask=call.prompt_mask,
            device=sampling,
        )
        check_length(model, canvas)
        check_prompt(sampler, model, canvas)


def evaluate(
    model: Any,
    task: Task,
    *,
    generator: torch.Generator,
    sampler: _Sampler | None = None,
    batch_size: int = 32,
    device: torch.device | str | None = None,
    keep_tokens: bool = False,
    weights_sha256: bool = False,
) -> EvaluationResult:
    """Run ``task`` and record the conditions that produced its numbers.

    The runner dispatches on the task's kind:

    - :class:`GenerationTask`: every example's request is generated with
      ``sampler`` (required) and ``model``, and the task scores the tokens.
      Requests are grouped by canvas length, prompt and number of free
      positions and generated in batches of at most ``batch_size``, in a
      fixed order. Before the first sample, every batch is checked as the
      samplers check their arguments (generator device and index, the
      sampler's ``check(model)``, the canvas, the length bound of the
      model's network, prompt support): an incompatible request fails before
      anything is generated. A failure during sampling or scoring propagates
      and returns no partial result.
    - :class:`ModelScoringTask`: the task scores its examples with ``model``
      and ``generator``, in batches of at most ``batch_size``; no sampler (a
      sampler given is an error).

    Every random number comes from ``generator``. Memory: the examples, the
    per-example scores and each batch's :class:`TaskScores` are kept until
    the end (they make the result); generated tokens are kept only with
    ``keep_tokens``, and each batch's tensors are released after scoring.
    To measure the trade-off between model calls and quality, run a
    generation task once per sampler setting and compare the records'
    ``nfe``.

    Args:
        model: The model.
        task: The task.
        generator: The generator of every random number, on the sampling
            device; its device, initial seed and the hash of its state at the
            start are recorded.
        sampler: For a generation task: anything with the samplers'
            ``sample(...)`` call.
        batch_size: The most examples at once.
        device: The sampling device (by default the model's).
        keep_tokens: Keep the generated tokens in the result.
        weights_sha256: Record the SHA-256 of the model's state dict (one
            read of every parameter; seconds to minutes for a large model).

    Raises:
        ValueError: If the task has no example, ``batch_size`` is not
            positive, a generation task has no sampler or a model-scoring
            task has one, or a preflight check fails.
        TypeError: If the task is neither kind.
        IncompatibleComponentsError: If the sampler cannot take a request.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not isinstance(task, GenerationTask | ModelScoringTask):
        raise TypeError(
            f"{type(task).__name__} is neither a GenerationTask nor a "
            "ModelScoringTask, the kinds the runner knows"
        )
    label = task.name or type(task).__name__
    if isinstance(task, GenerationTask) and sampler is None:
        raise ValueError(f"the generation task {label} needs a sampler")
    if isinstance(task, ModelScoringTask) and sampler is not None:
        raise ValueError(
            f"the model-scoring task {label} scores with the model and takes no sampler"
        )
    examples = list(task.examples())
    if not examples:
        raise ValueError(f"the task {label} has no example")
    conditions: dict[str, Any] = {
        "task": {
            "name": task.name,
            "kind": task.kind,
            "arguments": task.config(),
            "data": task.provenance(),
        },
        "generator": {
            "device": str(generator.device),
            "initial_seed": generator.initial_seed(),
            "state_sha256": generator_state_sha256(generator),
        },
        "batch_size": batch_size,
        "num_examples": len(examples),
        "model": model_identity(model, hash_weights=weights_sha256),
        "environment": environment(),
    }
    per_example: list[dict[str, float] | None] = [None] * len(examples)
    tokens: list[list[int] | None] | None = (
        [None] * len(examples) if keep_tokens else None
    )
    scores: list[TaskScores] = []

    def record(indices: Sequence[int], batch_scores: TaskScores) -> None:
        if len(batch_scores.per_example) != len(indices):
            raise ValueError(
                f"the task scored {len(batch_scores.per_example)} examples of a "
                f"batch of {len(indices)}"
            )
        scores.append(batch_scores)
        for position, index in enumerate(indices):
            per_example[index] = batch_scores.per_example[position]

    if isinstance(task, ModelScoringTask):
        for begin in range(0, len(examples), batch_size):
            indices = list(range(begin, min(begin + batch_size, len(examples))))
            batch = [examples[i] for i in indices]
            record(indices, task.score_with_model(model, batch, generator=generator))
    else:
        assert sampler is not None
        requests = [task.request(example) for example in examples]
        calls = _calls(requests, batch_size, generator.device)
        _preflight(model, sampler, calls, generator, device)
        nfe_per_batch: list[int | None] = []
        for call in calls:
            output = sampler.sample(
                model,
                batch_size=call.batch_size,
                seq_len=call.seq_len,
                prompt_ids=call.prompt_ids,
                prompt_mask=call.prompt_mask,
                generator=generator,
                device=device,
            )
            generated = output.tokens.detach().to("cpu")
            nfe = getattr(output, "nfe", None)
            nfe_per_batch.append(None if nfe is None else int(nfe))
            batch_examples = [examples[i] for i in call.indices]
            record(call.indices, task.score(batch_examples, generated))
            if tokens is not None:
                for position, index in enumerate(call.indices):
                    tokens[index] = generated[position].tolist()
            del output, generated
        known = [n for n in nfe_per_batch if n is not None]
        conditions["sampler"] = _sampler_config(sampler)
        conditions["nfe"] = sum(known) if len(known) == len(nfe_per_batch) else None
        conditions["nfe_per_batch"] = nfe_per_batch
    return EvaluationResult(
        task=task.name,
        metrics=task.aggregate(scores),
        per_example=[row if row is not None else {} for row in per_example],
        conditions=conditions,
        tokens=None if tokens is None else [row for row in tokens if row is not None],
    )
