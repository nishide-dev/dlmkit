"""Running a task: generate its requests with a model and a sampler, score them,
and record the conditions."""

import hashlib
import importlib.metadata
import json
import math
import platform
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import Tensor

from dlmkit.evaluation._tasks import GenerationRequest, Task, TaskScores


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


def _json_number(value: float) -> float | str:
    # JSON has no infinities or NaN: they are written as strings.
    if math.isfinite(value):
        return value
    return repr(value)


@dataclass
class EvaluationResult:
    """The metrics of one run of a task, with the conditions of the run.

    Attributes:
        task: The task's registered name.
        metrics: The task's aggregated metrics.
        per_example: One mapping of metric names to numbers per example.
        conditions: How the numbers were produced: the task's arguments, the
            sampler's configuration, the number of model calls (``nfe``: the
            sum over batches, and ``nfe_per_batch``), the generator's initial
            seed and device, the batching, the model's identity (class, name
            or path, a SHA-256 of its configuration, number of parameters)
            and the versions of Python, DLMKit, torch and transformers.
        tokens: The generated sequences, one list of token ids per example,
            when the run kept them.
    """

    task: str
    metrics: dict[str, float]
    per_example: list[dict[str, float]]
    conditions: dict[str, Any]
    tokens: list[list[int]] | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable record (non-finite numbers become strings)."""
        return {
            "task": self.task,
            "metrics": {k: _json_number(v) for k, v in self.metrics.items()},
            "per_example": [
                {k: _json_number(v) for k, v in row.items()} for row in self.per_example
            ],
            "conditions": self.conditions,
            "tokens": self.tokens,
        }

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


def model_identity(model: object) -> dict[str, Any]:
    """The model's identity for an evaluation record: its class, its
    configuration's ``name_or_path`` and the SHA-256 of the configuration's
    JSON (for a transformers model), and its number of parameters."""
    identity: dict[str, Any] = {"class": _qualified(type(model))}
    config = getattr(model, "config", None)
    to_json_string = getattr(config, "to_json_string", None)
    if callable(to_json_string):
        text = to_json_string(use_diff=False)
        identity["name_or_path"] = getattr(config, "name_or_path", None) or None
        identity["config_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    if isinstance(model, torch.nn.Module):
        identity["num_parameters"] = sum(p.numel() for p in model.parameters())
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
    # prompt and the number of free positions are generated together (some
    # samplers count the free positions per row), in chunks of batch_size, in
    # the order of their first example.
    groups: dict[tuple[int, bool, int], list[int]] = {}
    for index, request in enumerate(requests):
        key = (request.seq_len, request.prompt_mask is not None, request.num_free)
        groups.setdefault(key, []).append(index)
    batches: list[list[int]] = []
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            batches.append(indices[start : start + batch_size])
    return batches


def evaluate(
    model: Any,
    sampler: _Sampler,
    task: Task,
    *,
    generator: torch.Generator,
    batch_size: int = 32,
    device: torch.device | str | None = None,
    keep_tokens: bool = False,
) -> EvaluationResult:
    """Run ``task``: generate every request with ``sampler`` and ``model``,
    score the outputs and record the conditions.

    The examples' requests are grouped by canvas length, prompt and number of
    free positions, and generated in batches of at most ``batch_size`` in a
    fixed order; every random number comes from ``generator``. The result
    holds the task's metrics, the per-example scores and the conditions
    (see :class:`EvaluationResult`). To measure the trade-off between the
    number of model calls and quality, run the task once per sampler setting
    and compare the records' ``nfe``.

    Args:
        model: The model to sample from.
        sampler: Anything with the samplers' ``sample(...)`` call.
        task: The task.
        generator: The generator of every random number, on the sampling
            device; its initial seed is recorded.
        batch_size: The most sequences generated at once.
        device: The sampling device (by default the sampler's choice).
        keep_tokens: Keep the generated tokens in the result.

    Raises:
        ValueError: If the task has no example or ``batch_size`` is not
            positive.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    examples = list(task.examples())
    if not examples:
        raise ValueError(f"the task {task.name or type(task).__name__} has no example")
    requests = [task.request(example) for example in examples]
    seed = generator.initial_seed()
    scores: list[TaskScores] = []
    per_example: list[dict[str, float] | None] = [None] * len(examples)
    tokens: list[list[int] | None] = [None] * len(examples)
    nfe_per_batch: list[int | None] = []
    for indices in _batches(requests, batch_size):
        batch = [requests[i] for i in indices]
        first = batch[0]
        if first.prompt_ids is None:
            output = sampler.sample(
                model,
                batch_size=len(batch),
                seq_len=first.seq_len,
                generator=generator,
                device=device,
            )
        else:
            prompts = [_prompt(r) for r in batch]
            prompt_ids = torch.stack([ids for ids, _ in prompts])
            prompt_mask = torch.stack([mask for _, mask in prompts])
            target = generator.device
            output = sampler.sample(
                model,
                seq_len=first.seq_len,
                prompt_ids=prompt_ids.to(target),
                prompt_mask=prompt_mask.to(target),
                generator=generator,
                device=device,
            )
        generated = output.tokens.detach().to("cpu")
        nfe = getattr(output, "nfe", None)
        nfe_per_batch.append(None if nfe is None else int(nfe))
        batch_scores = task.score([examples[i] for i in indices], generated)
        if len(batch_scores.per_example) != len(indices):
            raise ValueError(
                f"the task scored {len(batch_scores.per_example)} examples of a "
                f"batch of {len(indices)}"
            )
        scores.append(batch_scores)
        for position, index in enumerate(indices):
            per_example[index] = batch_scores.per_example[position]
            tokens[index] = generated[position].tolist()
    known = [n for n in nfe_per_batch if n is not None]
    conditions: dict[str, Any] = {
        "task": {"name": task.name, "arguments": task.config()},
        "sampler": _sampler_config(sampler),
        "nfe": sum(known) if len(known) == len(nfe_per_batch) else None,
        "nfe_per_batch": nfe_per_batch,
        "generator": {"initial_seed": seed, "device": str(generator.device)},
        "batch_size": batch_size,
        "num_examples": len(examples),
        "model": model_identity(model),
        "environment": environment(),
    }
    return EvaluationResult(
        task=task.name,
        metrics=task.aggregate(scores),
        per_example=[row if row is not None else {} for row in per_example],
        conditions=conditions,
        tokens=[row for row in tokens if row is not None] if keep_tokens else None,
    )
