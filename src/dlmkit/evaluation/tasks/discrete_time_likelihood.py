"""A model-scoring task: the discrete-time likelihood bound of the chain of an
``InterpolatingAncestralSampler``, on held-out sequences."""

import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from dlmkit.evaluation._runner import check_bound
from dlmkit.evaluation._tasks import ModelScoringTask, TaskScores, register_task
from dlmkit.evaluation.metrics.discrete_time import (
    ESTIMAND,
    _discrete_time_nelbo,
    chain_times,
    check_step_samples,
)
from dlmkit.evaluation.metrics.perplexity import perplexity


def _ids(name: str, values: Sequence[Any]) -> list[int]:
    out = []
    for value in values:
        if isinstance(value, bool):
            raise TypeError(f"{name} must hold integers, got {value!r}")
        out.append(operator.index(value))
    return out


def _mean_and_error(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, math.nan
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(variance / len(values))


@register_task("discrete_time_likelihood_bound")
class DiscreteTimeLikelihoodBound(ModelScoringTask):
    """The discrete-time likelihood bound of held-out sequences under the
    chain of an ``InterpolatingAncestralSampler``
    (:func:`dlmkit.evaluation.discrete_time_nelbo`), in nats and bits per
    target token, with its three terms and the replicates' standard errors.

    ``sampler`` defines what is estimated: the chain of that sampler on its
    grid, with the model's predictions (the generative model whose negative
    log-likelihood is bounded). It is not a sampler the runner generates
    with: ``evaluate`` takes no sampler for a model-scoring task, and this
    task never calls ``sampler.sample``. Its class and configuration and the
    chain's times are recorded with the task's arguments. Generating with
    the same sampler draws from (the float32 implementation of) the chain
    the numbers bound; another sampler, another grid or a preset's default
    sampler draws from another model.

    Each example is a sequence of token ids and, optionally, a target mask
    of the same length (True at the positions to score; the others are
    context, kept clean and not scored, which bounds ``-log p(targets |
    context)`` of the chain with the context as its prompt: absorbing
    diffusion only, as the sampler takes a prompt only there). With target
    masks the bound is for the targets' joint likelihood under the
    prompt-conditioned chain, the context fixed as the sampler's prompt from
    the start, not under the unconditional chain. The runner
    passes batches; within a batch the sequences of each length are scored
    together, in the order of their first example, without padding (the
    sampler's chain under uniform diffusion takes no padding), so every call
    of the estimator is the chain of a canvas of that length.

    Metrics: ``discrete_time_nelbo`` (nats per target token over all
    examples), ``discrete_time_nelbo_standard_error`` (from the
    ``num_replicates`` independent replicates, each summed over all batches;
    NaN with one replicate or an infinite replicate, which the JSON record
    writes as ``"nan"``), ``discrete_time_bits_per_token``,
    ``discrete_time_perplexity_bound``, the terms
    ``discrete_time_nelbo/prior`` (exact), ``discrete_time_nelbo/diffusion``
    and ``discrete_time_nelbo/reconstruction`` with
    ``discrete_time_nelbo/diffusion_standard_error`` and
    ``discrete_time_nelbo/reconstruction_standard_error``, ``num_steps``
    (``T``), ``target_tokens`` and ``alpha_one`` (``alpha(1)`` of the model's
    schedule, in float64). Per example: ``discrete_time_nelbo`` (nats per
    target token of the example, averaged over the replicates) and
    ``target_tokens``. The metric ``nelbo`` of ``MaskedLikelihoodBound``
    bounds another model (the continuous-time limit) and is not produced
    here; under uniform diffusion the value can grow with ``T`` (compare
    values at the same ``T`` and grid only).

    Args:
        sequences: The token ids of each example.
        sampler: The ``InterpolatingAncestralSampler`` whose chain is bounded.
        target_masks: One mask per example, or ``None`` to score every token.
        num_step_samples: Strata over the steps ``2..T`` per replicate and
            call; ``None`` (the default) for ``T - 1``, every step.
        num_replicates: Independent replicates. One is accepted, but the
            standard errors need at least 2.

    Raises:
        TypeError: For ids that are not integers, a sampler that is not an
            ``InterpolatingAncestralSampler``, or counts that are not
            integers.
        ValueError: For an empty sequence, a mask of another length, a mask
            with no target, or counts out of range.
    """

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        sampler: Any,
        target_masks: Sequence[Sequence[bool]] | None = None,
        num_step_samples: int | None = None,
        num_replicates: int = 4,
    ) -> None:
        from dlmkit.samplers.interpolating import InterpolatingAncestralSampler

        rows = [_ids(f"sequence {i}", s) for i, s in enumerate(sequences)]
        if any(not row for row in rows):
            raise ValueError("every sequence needs at least one token")
        masks: list[list[bool]] | None = None
        if target_masks is not None:
            masks = [[bool(v) for v in m] for m in target_masks]
            if len(masks) != len(rows):
                raise ValueError(f"{len(rows)} sequences but {len(masks)} target masks")
            for i, (row, mask) in enumerate(zip(rows, masks, strict=True)):
                if len(mask) != len(row):
                    raise ValueError(f"target mask {i} has another length")
                if not any(mask):
                    raise ValueError(f"target mask {i} selects no token")
        if type(sampler) is not InterpolatingAncestralSampler:
            raise TypeError(
                "sampler must be an InterpolatingAncestralSampler (that class "
                f"itself), the chain whose likelihood is bounded; got "
                f"{type(sampler).__name__}"
            )
        if (
            isinstance(num_replicates, bool)
            or not isinstance(num_replicates, int)
            or num_replicates < 1
        ):
            raise ValueError(
                f"num_replicates must be a positive integer, got {num_replicates!r}"
            )
        times = chain_times(sampler, torch.device("cpu"))
        self.sequences = rows
        self.target_masks = masks
        self.sampler = sampler
        self.num_steps = int(times.shape[0])
        self.num_step_samples = check_step_samples(num_step_samples, self.num_steps)
        self.num_replicates = num_replicates
        self.times = [*(float(t) for t in times.tolist()), 0.0]

    def examples(self) -> list[dict[str, Any]]:
        masks = self.target_masks or [None] * len(self.sequences)
        return [
            {"index": i, "input_ids": s, "target_mask": m}
            for i, (s, m) in enumerate(zip(self.sequences, masks, strict=True))
        ]

    def score_with_model(
        self,
        model: Any,
        examples: Sequence[Mapping[str, Any]],
        *,
        generator: torch.Generator,
    ) -> TaskScores:
        check_bound(model)
        device = generator.device
        groups: dict[int, list[int]] = {}
        for position, example in enumerate(examples):
            groups.setdefault(len(example["input_ids"]), []).append(position)
        rows: list[dict[str, float] | None] = [None] * len(examples)
        totals: dict[str, float] = {
            "target_tokens": 0.0,
            "prior_sum": 0.0,
            **{
                f"{name}/{r}": 0.0 for name in _SUMS for r in range(self.num_replicates)
            },
        }
        for positions in groups.values():
            batch = [examples[p] for p in positions]
            ids = torch.tensor([e["input_ids"] for e in batch], device=device)
            target = torch.tensor(
                [
                    [True] * len(e["input_ids"])
                    if e["target_mask"] is None
                    else e["target_mask"]
                    for e in batch
                ],
                dtype=torch.bool,
                device=device,
            )
            bound = _discrete_time_nelbo(
                model,
                ids,
                sampler=self.sampler,
                target_mask=target,
                num_step_samples=self.num_step_samples,
                num_replicates=self.num_replicates,
                generator=generator,
            )
            for position, value, count in zip(
                positions,
                bound.per_sequence.tolist(),
                bound.tokens_per_sequence.tolist(),
                strict=True,
            ):
                rows[position] = {
                    "discrete_time_nelbo": float(value),
                    "target_tokens": float(count),
                }
            totals["target_tokens"] += float(bound.num_tokens)
            totals["prior_sum"] += float(bound.prior.sum())
            totals["alpha_one"] = bound.alpha_one
            for name, tensor in (
                ("estimate_sum", bound.sequence_estimates),
                ("diffusion_sum", bound.diffusion),
                ("reconstruction_sum", bound.reconstruction),
            ):
                for r, value in enumerate(tensor.sum(dim=1).tolist()):
                    totals[f"{name}/{r}"] += value
        return TaskScores(
            per_example=[row for row in rows if row is not None], totals=totals
        )

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        tokens = sum(s.totals["target_tokens"] for s in scores)

        def replicates(name: str) -> list[float]:
            return [
                sum(s.totals[f"{name}/{r}"] for s in scores) / tokens
                for r in range(self.num_replicates)
            ]

        nelbo, error = _mean_and_error(replicates("estimate_sum"))
        diffusion, diffusion_error = _mean_and_error(replicates("diffusion_sum"))
        reconstruction, reconstruction_error = _mean_and_error(
            replicates("reconstruction_sum")
        )
        return {
            "discrete_time_nelbo": nelbo,
            "discrete_time_nelbo_standard_error": error,
            "discrete_time_bits_per_token": nelbo / math.log(2),
            "discrete_time_perplexity_bound": perplexity(nelbo),
            "discrete_time_nelbo/prior": sum(s.totals["prior_sum"] for s in scores)
            / tokens,
            "discrete_time_nelbo/diffusion": diffusion,
            "discrete_time_nelbo/diffusion_standard_error": diffusion_error,
            "discrete_time_nelbo/reconstruction": reconstruction,
            "discrete_time_nelbo/reconstruction_standard_error": reconstruction_error,
            "num_steps": float(self.num_steps),
            "target_tokens": tokens,
            # One model scores every batch: alpha(1) is the same in each.
            "alpha_one": scores[0].totals["alpha_one"],
        }

    def config(self) -> dict[str, Any]:
        """The arguments for the record: ``estimand`` (what the estimator
        estimates), the sampler that defines the chain (qualified class name
        and registry configuration), the chain's times (``T + 1`` values from
        1 to 0, the grid's last time replaced by 0), ``num_steps``, and the
        counts."""
        from dlmkit.evaluation._runner import _described

        return {
            "estimand": dict(ESTIMAND),
            "sampler": _described(self.sampler),
            "num_steps": self.num_steps,
            "times": list(self.times),
            "num_step_samples": self.num_step_samples,
            "num_replicates": self.num_replicates,
            "with_target_masks": self.target_masks is not None,
        }


_SUMS = ("estimate_sum", "diffusion_sum", "reconstruction_sum")
"""The per-replicate sums each batch reports, by name."""
