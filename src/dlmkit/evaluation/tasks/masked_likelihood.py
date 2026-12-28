"""A model-scoring task: the masked-diffusion likelihood bound of held-out
sequences."""

import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from dlmkit.evaluation._runner import check_bound
from dlmkit.evaluation._tasks import ModelScoringTask, TaskScores, register_task
from dlmkit.evaluation.metrics.likelihood import ESTIMAND, _masked_diffusion_nelbo
from dlmkit.evaluation.metrics.perplexity import perplexity


def _ids(name: str, values: Sequence[Any]) -> list[int]:
    out = []
    for value in values:
        if isinstance(value, bool):
            raise TypeError(f"{name} must hold integers, got {value!r}")
        out.append(operator.index(value))
    return out


@register_task("masked_likelihood_bound")
class MaskedLikelihoodBound(ModelScoringTask):
    """The masked-diffusion likelihood bound of held-out sequences
    (:func:`dlmkit.evaluation.masked_diffusion_nelbo`), in nats and bits per
    target token, with the replicates' standard error.

    Each example is a sequence of token ids and, optionally, a target mask of
    the same length (True at the positions to score; the others are context,
    kept clean and not scored, which bounds ``-log p(targets | context)``).
    The runner passes batches; each batch is padded on the right with
    ``pad_token_id`` (not attended to, not scored). With ``block_size``, the
    estimate is the block-diffusion bound (``masked_diffusion_nelbo(...,
    block_size=...)``), and each batch is padded to a whole number of blocks
    (the blocks start at position 0, so right padding does not move them).

    Metrics: ``nelbo`` (nats per target token over all examples),
    ``nelbo_standard_error`` (from the ``num_replicates`` independent
    replicates, each summed over all batches; see the estimator for what it
    does and does not guarantee: the estimator is heavy-tailed at small
    ``t``; with one replicate it is unavailable and reported as NaN, which
    the JSON record writes as the string ``"nan"``), ``bits_per_token``,
    ``perplexity_bound`` (``exp(nelbo)``; ``inf`` on overflow),
    ``target_tokens`` and ``alpha_one`` (``alpha(1)`` of
    the model's schedule, in float64: 0, or positive when the masks were
    drawn from the process conditioned on the all-mask end; not a measured
    quantity, but needed to read the others).
    Per example: ``nelbo`` (nats per target token of the example) and
    ``target_tokens``. With ``t_min > 0`` the estimate is a truncated
    integral, not a bound: the metrics are then ``truncated_nelbo``,
    ``truncated_nelbo_standard_error``, ``truncated_bits_per_token``,
    ``target_tokens`` and ``alpha_one`` (no ``perplexity_bound``), and
    ``truncated_nelbo`` per example.

    What the numbers estimate is recorded with the task's arguments, as
    ``estimand``: the negative evidence lower bound of the model that starts
    from all masks at ``t = 1`` and reveals by the continuous-time ancestral
    process of its schedule, under the forward process conditioned on every
    position masked at ``t = 1``, with the network fed the model's own time
    (``num_time_samples``, ``num_replicates`` and ``t_min`` are recorded
    beside it).

    Args:
        sequences: The token ids of each example.
        target_masks: One mask per example, or ``None`` to score every token.
        num_time_samples: Strata (time draws) per replicate and batch.
        num_replicates: Independent replicates. One is accepted, but the
            standard error needs at least 2: with one, the metric
            ``nelbo_standard_error`` is NaN (``"nan"`` in the JSON record).
        pad_token_id: The id written at padded positions (any token of the
            vocabulary other than the mask).
        t_min: The time cut-off of the estimator (0, the bound, by default).
        block_size: Positions per block for the block-diffusion bound, or
            ``None`` (the default) for the bound over whole sequences.

    Raises:
        ValueError: For an empty sequence, a mask of another length, a mask
            with no target, invalid counts or a block size below 1.
        TypeError: For ids that are not integers, or a block size that is not
            an integer.
    """

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        target_masks: Sequence[Sequence[bool]] | None = None,
        num_time_samples: int,
        num_replicates: int = 4,
        pad_token_id: int = 0,
        t_min: float = 0.0,
        block_size: int | None = None,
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
        if not 0.0 <= float(t_min) < 1.0:
            raise ValueError(f"t_min must be in [0, 1), got {t_min!r}")
        self.sequences = rows
        self.target_masks = masks
        self.num_time_samples = num_time_samples
        self.num_replicates = num_replicates
        self.pad_token_id = operator.index(pad_token_id)
        self.t_min = float(t_min)
        if block_size is not None:
            if isinstance(block_size, bool) or not isinstance(block_size, int):
                raise TypeError(f"block_size must be an integer, got {block_size!r}")
            if block_size < 1:
                raise ValueError(f"block_size must be at least 1, got {block_size}")
        self.block_size = block_size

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
        length = max(len(e["input_ids"]) for e in examples)
        if self.block_size is not None:
            length = -(-length // self.block_size) * self.block_size
        device = generator.device
        ids = torch.full((len(examples), length), self.pad_token_id, device=device)
        valid = torch.zeros(len(examples), length, dtype=torch.bool, device=device)
        target = torch.zeros_like(valid)
        for row, example in enumerate(examples):
            n = len(example["input_ids"])
            ids[row, :n] = torch.tensor(example["input_ids"], device=device)
            valid[row, :n] = True
            mask = example["target_mask"]
            target[row, :n] = (
                True if mask is None else torch.tensor(mask, device=device)
            )
        bound = _masked_diffusion_nelbo(
            model,
            ids,
            valid,
            target_mask=target,
            num_time_samples=self.num_time_samples,
            num_replicates=self.num_replicates,
            generator=generator,
            t_min=self.t_min,
            block_size=self.block_size,
        )
        name = "nelbo" if self.t_min == 0.0 else "truncated_nelbo"
        rows = [
            {name: float(value), "target_tokens": float(count)}
            for value, count in zip(
                bound.per_sequence.tolist(),
                bound.tokens_per_sequence.tolist(),
                strict=True,
            )
        ]
        totals = {
            "target_tokens": float(bound.num_tokens),
            "alpha_one": bound.alpha_one,
        }
        sums = bound.sequence_nll.sum(dim=1).tolist()
        for r, value in enumerate(sums):
            totals[f"nll_sum/{r}"] = value
        return TaskScores(per_example=rows, totals=totals)

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        tokens = sum(s.totals["target_tokens"] for s in scores)
        replicates = [
            sum(s.totals[f"nll_sum/{r}"] for s in scores) / tokens
            for r in range(self.num_replicates)
        ]
        nelbo = sum(replicates) / len(replicates)
        # One model scores every batch: alpha(1) is the same in each.
        alpha_one = scores[0].totals["alpha_one"]
        if len(replicates) > 1:
            variance = sum((v - nelbo) ** 2 for v in replicates) / (len(replicates) - 1)
            error = math.sqrt(variance / len(replicates))
        else:
            error = math.nan
        if self.t_min > 0.0:
            # The truncated integral is not a bound: no bound-named metric.
            return {
                "truncated_nelbo": nelbo,
                "truncated_nelbo_standard_error": error,
                "truncated_bits_per_token": nelbo / math.log(2),
                "target_tokens": tokens,
                "alpha_one": alpha_one,
            }
        return {
            "nelbo": nelbo,
            "nelbo_standard_error": error,
            "bits_per_token": nelbo / math.log(2),
            "perplexity_bound": perplexity(nelbo),
            "target_tokens": tokens,
            "alpha_one": alpha_one,
        }

    def config(self) -> dict[str, Any]:
        """The arguments for the record, with ``estimand`` (what the
        estimator estimates); ``block_size`` only when it is set."""
        config: dict[str, Any] = {
            "estimand": dict(ESTIMAND),
            "num_time_samples": self.num_time_samples,
            "num_replicates": self.num_replicates,
            "pad_token_id": self.pad_token_id,
            "t_min": self.t_min,
            "with_target_masks": self.target_masks is not None,
        }
        if self.block_size is not None:
            config["block_size"] = self.block_size
        return config
