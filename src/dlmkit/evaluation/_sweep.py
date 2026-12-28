"""One generation task over several sampler settings, with the same examples
and the same seed, as one record."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from dlmkit.evaluation._records import to_json_value
from dlmkit.evaluation._runner import EvaluationResult, evaluate_bound
from dlmkit.evaluation._tasks import GenerationTask

if TYPE_CHECKING:
    from torch import nn

    from dlmkit.methods.method import DiffusionMethod


@dataclass
class SamplerSweep:
    """The results of :func:`sweep_samplers`.

    Attributes:
        task: The task's registered name.
        seed: The seed of every setting's generator.
        results: One :class:`EvaluationResult` per setting, by label, in the
            order given.
    """

    task: str
    seed: int
    results: dict[str, EvaluationResult]

    def table(self) -> list[dict[str, Any]]:
        """One row per setting: ``setting`` (the label), ``sampler`` (its
        recorded configuration), ``nfe`` (model calls over all batches),
        ``nfe_per_example`` (the generation budget of one example) and
        ``metrics``."""
        return [
            {
                "setting": label,
                "sampler": result.conditions["sampler"],
                "nfe": result.conditions["nfe"],
                "nfe_per_example": result.conditions["nfe_per_example"],
                "metrics": result.metrics,
            }
            for label, result in self.results.items()
        ]

    def to_dict(self) -> dict[str, Any]:
        """The table and every setting's full record, as JSON values."""
        return to_json_value(
            {
                "task": self.task,
                "seed": self.seed,
                "table": self.table(),
                "results": {k: v.to_dict() for k, v in self.results.items()},
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        """``json.dumps`` of :meth:`to_dict` (``kwargs`` are passed on)."""
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)


def sweep_samplers(
    model: "nn.Module",
    task: GenerationTask,
    samplers: Mapping[str, Any],
    *,
    method: "DiffusionMethod | None" = None,
    seed: int,
    device: torch.device | str | None = None,
    **options: Any,
) -> SamplerSweep:
    """Run ``task`` once per sampler setting with the same examples and seed.

    The model is bound to the method once. Each setting is run as
    :func:`evaluate` runs it, with a new generator on the
    evaluation device seeded with ``seed``, so that the settings differ only
    in the sampler: the same examples in the same batches, and the same
    first random numbers. Each record has the setting's model calls
    (``nfe``) and the generation budget per example (``nfe_per_example``);
    :meth:`SamplerSweep.table` sets them beside the metrics.

    Args:
        model: The model, as :func:`evaluate` takes it.
        task: A generation task.
        samplers: The settings, by label (for example ``{"steps=64": ...,
            "steps=256": ...}``), run in this order. They are what is
            compared, so they are required: a default sampler of the model's
            class is not read.
        method: The method, as :func:`evaluate` takes it: when it is left out,
            the one that the model's class declares.
        seed: The seed of each setting's generator.
        device: The evaluation device (:func:`evaluate`'s).
        options: Other arguments of :func:`evaluate` (``batch_size``,
            ``pad_token_id``, ``keep_tokens``, ``weights_sha256``), the same
            for every setting.

    Raises:
        ValueError: If ``samplers`` is empty or ``options`` holds a
            ``generator`` or ``sampler``.
        TypeError: If the model is already bound to a method or made by hand
            (:func:`evaluate_bound`, once per setting, takes these), or
            ``method`` is left out and the model's class declares no default.
    """
    if not samplers:
        raise ValueError("a sweep needs at least one sampler setting")
    for name in ("generator", "sampler"):
        if name in options:
            raise ValueError(f"a sweep makes each setting's {name}; do not pass {name}")
    from dlmkit.methods._entry import bind_for
    from dlmkit.samplers.base import sampling_device

    bound = bind_for(model, method, entry="sweep_samplers")
    running = sampling_device(bound, device)
    results = {}
    for label, sampler in samplers.items():
        generator = torch.Generator(device=running).manual_seed(seed)
        results[str(label)] = evaluate_bound(
            bound, task, generator=generator, sampler=sampler, device=device, **options
        )
    return SamplerSweep(task=task.name, seed=seed, results=results)
