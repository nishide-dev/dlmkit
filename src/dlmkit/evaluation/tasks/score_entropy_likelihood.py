"""A model-scoring task: the continuous-time likelihood bound of the chain of a
model that outputs a log-score, on held-out sequences."""

import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from dlmkit.evaluation._runner import check_bound
from dlmkit.evaluation._tasks import ModelScoringTask, TaskScores, register_task
from dlmkit.evaluation.metrics.perplexity import perplexity
from dlmkit.evaluation.metrics.score_entropy import ESTIMAND, _score_entropy_nelbo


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


@register_task("score_entropy_likelihood_bound")
class ScoreEntropyLikelihoodBound(ModelScoringTask):
    """The continuous-time likelihood bound of held-out sequences under the
    chain of a model that outputs a log-score
    (:func:`dlmkit.evaluation.score_entropy_nelbo`), in nats and bits per
    target token, with its two terms and the replicates' standard errors.

    The generative model is the continuous-time chain whose rates are the
    model's score (the chain that ``AnalyticScoreSampler(final_step=
    "to_zero")`` approximates on a grid), started from the process's prior
    at ``t = 1``; it is recorded with the task's arguments as ``estimand``.
    The task takes no sampler: ``evaluate`` takes none for a model-scoring
    task, and nothing is generated.

    Each example is a sequence of token ids and, optionally, a target mask
    of the same length (True at the positions to score; the others are
    context, kept clean and not scored, which bounds ``-log p(targets |
    context)`` of the chain with the context fixed: absorbing diffusion
    only). The runner passes batches; within a batch the sequences of each
    length are scored together, in the order of their first example, without
    padding.

    Metrics: ``score_entropy_nelbo`` (nats per target token over all
    examples), ``score_entropy_nelbo_standard_error`` (from the
    ``num_replicates`` independent replicates, each summed over all batches;
    not a confidence interval, the estimator is heavy-tailed at small ``t``;
    NaN with one replicate or an infinite replicate, which the JSON record
    writes as ``"nan"``), ``score_entropy_bits_per_token``,
    ``score_entropy_perplexity_bound``, the terms
    ``score_entropy_nelbo/prior`` (exact; 0 under absorbing diffusion) and
    ``score_entropy_nelbo/diffusion`` with
    ``score_entropy_nelbo/diffusion_standard_error``, ``target_tokens`` and
    ``alpha_one`` (``alpha(1)`` of the model's schedule, in float64). Per
    example: ``score_entropy_nelbo`` (nats per target token of the example,
    averaged over the replicates) and ``target_tokens``. With ``t_min > 0``
    the diffusion integral is truncated and the value is not a bound: every
    name of an estimate starts with ``truncated_``
    (``truncated_score_entropy_nelbo``, its ``_standard_error``,
    ``truncated_score_entropy_bits_per_token``, the terms
    ``truncated_score_entropy_nelbo/prior`` and ``/diffusion``), and there is
    no perplexity bound. The metric ``nelbo`` of ``MaskedLikelihoodBound``
    and ``discrete_time_nelbo`` of ``DiscreteTimeLikelihoodBound`` bound
    other models and are not produced here.

    Args:
        sequences: The token ids of each example.
        num_time_samples: Strata (time draws) per replicate and call.
        target_masks: One mask per example, or ``None`` to score every token.
        num_replicates: Independent replicates. One is accepted, but the
            standard errors need at least 2.
        t_min: The time cut-off of the estimator (0, the bound, by default).

    Raises:
        TypeError: For ids that are not integers.
        ValueError: For an empty sequence, a mask of another length, a mask
            with no target, counts that are not positive integers, or a
            ``t_min`` outside ``[0, 1)``.
    """

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        num_time_samples: int,
        target_masks: Sequence[Sequence[bool]] | None = None,
        num_replicates: int = 4,
        t_min: float = 0.0,
    ) -> None:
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
        for name, value in (
            ("num_time_samples", num_time_samples),
            ("num_replicates", num_replicates),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if isinstance(t_min, bool) or not 0.0 <= float(t_min) < 1.0:
            raise ValueError(f"t_min must be in [0, 1), got {t_min!r}")
        self.sequences = rows
        self.target_masks = masks
        self.num_time_samples = num_time_samples
        self.num_replicates = num_replicates
        self.t_min = float(t_min)

    @property
    def _name(self) -> str:
        prefix = "truncated_" if self.t_min > 0.0 else ""
        return f"{prefix}score_entropy_nelbo"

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
            bound = _score_entropy_nelbo(
                model,
                ids,
                target_mask=target,
                num_time_samples=self.num_time_samples,
                num_replicates=self.num_replicates,
                generator=generator,
                t_min=self.t_min,
            )
            for position, value, count in zip(
                positions,
                bound.per_sequence.tolist(),
                bound.tokens_per_sequence.tolist(),
                strict=True,
            ):
                rows[position] = {
                    self._name: float(value),
                    "target_tokens": float(count),
                }
            totals["target_tokens"] += float(bound.num_tokens)
            totals["prior_sum"] += float(bound.prior.sum())
            totals["alpha_one"] = bound.alpha_one
            for name, tensor in (
                ("estimate_sum", bound.sequence_estimates),
                ("diffusion_sum", bound.diffusion),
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

        value, error = _mean_and_error(replicates("estimate_sum"))
        diffusion, diffusion_error = _mean_and_error(replicates("diffusion_sum"))
        name = self._name
        prefix = "truncated_" if self.t_min > 0.0 else ""
        metrics = {
            name: value,
            f"{name}_standard_error": error,
            f"{prefix}score_entropy_bits_per_token": value / math.log(2),
        }
        if self.t_min == 0.0:
            metrics["score_entropy_perplexity_bound"] = perplexity(value)
        return {
            **metrics,
            f"{name}/prior": sum(s.totals["prior_sum"] for s in scores) / tokens,
            f"{name}/diffusion": diffusion,
            f"{name}/diffusion_standard_error": diffusion_error,
            "target_tokens": tokens,
            # One model scores every batch: alpha(1) is the same in each.
            "alpha_one": scores[0].totals["alpha_one"],
        }

    def config(self) -> dict[str, Any]:
        """The arguments for the record: ``estimand`` (what the estimator
        estimates), ``t_min`` and the counts."""
        return {
            "estimand": dict(ESTIMAND),
            "num_time_samples": self.num_time_samples,
            "num_replicates": self.num_replicates,
            "t_min": self.t_min,
            "with_target_masks": self.target_masks is not None,
        }


_SUMS = ("estimate_sum", "diffusion_sum")
"""The per-replicate sums each batch reports, by name."""
