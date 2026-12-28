"""A model-scoring task: the model's own objective on held-out sequences,
each sequence alone (a batch of one)."""

import math
import operator
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch

from dlmkit.evaluation._runner import _bound_parts
from dlmkit.evaluation._tasks import ModelScoringTask, TaskScores, register_task
from dlmkit.exceptions import IncompatibleComponentsError

ESTIMAND = {
    "quantity": "the scalar loss that the model's forward (its objective) "
    "returns for one sequence alone: a batch of one row, no padding, labels of "
    "-100 at the context positions",
    "mode": "evaluation mode (train(False) on every module) under "
    "torch.no_grad(); every module's previous mode is restored afterwards",
    "randomness": "the objective's configured randomness (its time sampler, "
    "corruption and other draws) from a dedicated generator per example and "
    "replicate; draws from torch's default generators are not controlled",
    "is_not": "not in general the quantity training minimises (no dropout, "
    "the times a batch of one draws, no multi-row batch denominators); not a "
    "likelihood, NELBO, perplexity or bound",
    "comparable": "only between models with the same objective configuration, "
    "on the same sequences and target masks in the same order",
}
"""What :class:`HeldOutBatchOneLoss` computes, as its record states it."""

DEFINITIONS = {
    "v": "v[i, r]: the loss of sequence i alone in replicate r",
    "n": "n[i]: the scored tokens of sequence i (its target positions; every "
    "token without a target mask)",
    "batch_one_loss_token_weighted_mean": "mean over r of "
    "sum_i n[i] v[i, r] / sum_i n[i]",
    "batch_one_loss_sequence_mean": "mean over r of (1 / N) sum_i v[i, r]",
    "standard_error": "sample standard deviation over the R replicates of the "
    "aggregate, divided by sqrt(R): the Monte Carlo error given these "
    "sequences, masks, order, model and generator state; not the error of "
    "sampling the data, not a confidence interval; NaN when R = 1 or an "
    "aggregate is not finite",
    "summation": "math.fsum over the examples in their order (the sum rounded "
    "once); when a partial sum overflows, the terms are first halved until "
    "none does, which keeps a small residual left by cancelling large terms "
    "except a subnormal one, which the halving can lose; IEEE addition in "
    "that order when a term is not finite",
    "seeds": "for each example in order, one seed s torch.randint(0, 2**62) "
    "from the runner's generator; replicate r runs with a new torch.Generator "
    "on the runner generator's device, seeded with "
    "dlmkit.training.derive_seed('held_out_batch_one_loss', s, r), so that "
    "the seed of replicate r of every example does not depend on R; its value "
    "is then the same with deterministic model execution and all randomness "
    "drawn from these generators",
}
"""The formulas of :class:`HeldOutBatchOneLoss`'s metrics, as its record
states them."""

_SEED_BOUND = 2**62


def _ids(name: str, values: Sequence[Any]) -> list[int]:
    out = []
    for value in values:
        if isinstance(value, bool):
            raise TypeError(f"{name} must hold integers, got {value!r}")
        out.append(operator.index(value))
    return out


def _exponent(terms: Sequence[float]) -> int:
    """``k`` with every ``|term| * 2**-k`` at most 1 (0 for no or zero terms)."""
    largest = max((abs(t) for t in terms), default=0.0)
    return math.frexp(largest)[1] if largest > 0 else 0


def _ldexp(x: float, k: int) -> float:
    """``x * 2**k``, or an infinity of the sign of ``x`` when it overflows."""
    try:
        return math.ldexp(x, k)
    except OverflowError:
        return math.copysign(math.inf, x)


def _scaled_fsum(terms: Sequence[float]) -> tuple[float, int]:
    """``(s, k)`` with ``s * 2**k`` the sum of finite ``terms``: ``math.fsum``
    of the terms halved ``k`` times, for the smallest ``k`` at which no
    partial sum overflows. Halving is exact outside the subnormal range, so a
    small residual left by cancelling large terms is kept, except a
    subnormal one, which the halving can lose; the result is then not the
    exact sum rounded once."""
    k = 0
    while True:
        try:
            return math.fsum(math.ldexp(t, -k) for t in terms), k
        except OverflowError:
            k += 1


def _sum(values: Iterable[float]) -> float:
    """``math.fsum`` of the terms (the exact sum rounded once, independent of
    the order); when a partial sum overflows, the sum of the halved terms of
    ``_scaled_fsum``, which can lose a subnormal residual; with a term that
    is not finite, IEEE addition in the given order (``math.fsum`` refuses
    ``inf - inf``); a sum that overflows itself is an infinity."""
    terms = list(values)
    if not all(math.isfinite(t) for t in terms):
        return sum(terms, 0.0)
    try:
        return math.fsum(terms)
    except OverflowError:
        scaled, k = _scaled_fsum(terms)
        return _ldexp(scaled, k)


def _weighted_mean(weights: Sequence[float], values: Sequence[float]) -> float:
    """``sum(w * v) / sum(w)``: ``math.fsum`` of the products (the exact sum
    rounded once) divided by the weights' sum; only when a product or a
    partial sum overflows, the same computed on values halved until it does
    not, which can lose a subnormal residual. IEEE arithmetic in order when a
    value is not finite."""
    total = _sum(weights)
    if not all(math.isfinite(v) for v in values):
        return sum((w * v for w, v in zip(weights, values, strict=True)), 0.0) / total
    products = [w * v for w, v in zip(weights, values, strict=True)]
    if all(math.isfinite(p) for p in products):
        try:
            return math.fsum(products) / total
        except OverflowError:
            # A partial sum overflows: halve the products until none does.
            scaled, k = _scaled_fsum(products)
            return _ldexp(scaled / total, k)
    # A product overflows: scale the values so that every product is finite.
    k = _exponent(values)
    halved = [math.ldexp(v, -k) for v in values]
    scaled, extra = _scaled_fsum([w * h for w, h in zip(weights, halved, strict=True)])
    return _ldexp(scaled / total, k + extra)


def _mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    """The mean and the standard error of the mean (sample standard
    deviation over ``sqrt(n)``), by the straightforward formulas; only when
    a deviation, its square or a sum overflows from finite values, the
    standard error is computed on the values scaled by a power of two (it is
    at most their largest magnitude, so the result is finite)."""
    mean = _weighted_mean([1.0] * len(values), values)
    n = len(values)
    if n < 2 or not all(math.isfinite(v) for v in values):
        return mean, math.nan
    try:
        deviations = [v - mean for v in values]
        if all(math.isfinite(d) for d in deviations):
            variance = math.fsum(d**2 for d in deviations) / (n - 1)
            error = math.sqrt(variance / n)
            if math.isfinite(error):
                return mean, error
    except OverflowError:
        pass
    k = _exponent(values)
    scaled = [math.ldexp(v, -k) for v in values]
    centre = math.fsum(scaled) / n
    variance = math.fsum((u - centre) * (u - centre) for u in scaled) / (n - 1)
    return mean, _ldexp(math.sqrt(variance / n), k)


@register_task("held_out_batch_one_loss")
class HeldOutBatchOneLoss(ModelScoringTask):
    """The model's own objective on held-out sequences, each sequence alone:
    a number for any objective, including one without a likelihood
    estimate. Not a likelihood.

    Definition. Each sequence is passed alone (a batch of one row, no
    padding) to the model's ``forward``, ``model(input_ids=..., labels=...,
    generator=...)``, with labels of -100 at its context positions (no
    labels when it has none), ``num_replicates`` times, in evaluation mode
    (``train(False)`` on every module, each module's previous mode restored
    afterwards, also on an exception) and under ``torch.no_grad()``. ``v[i,
    r]`` is the scalar loss of sequence ``i`` in replicate ``r`` and ``n[i]``
    its scored tokens (its target positions, or all its tokens without a
    target mask). Metrics:

    - ``batch_one_loss_token_weighted_mean`` (the primary number): the mean
      over replicates of ``sum_i n[i] v[i, r] / sum_i n[i]``;
    - ``batch_one_loss_sequence_mean``: the mean over replicates of the mean
      over sequences of ``v[i, r]``;
    - ``..._standard_error`` of each: the sample standard deviation of the
      ``num_replicates`` replicate aggregates divided by
      ``sqrt(num_replicates)``. It is the Monte Carlo error given these
      sequences, masks and order, this model and this generator state; not
      the error of sampling the data and not a confidence interval. With one
      replicate it is unavailable, reported as NaN (``"nan"`` in the JSON
      record), not 0;
    - ``scored_tokens`` (``sum_i n[i]``), ``context_tokens`` and
      ``non_finite_losses`` (the number of ``v[i, r]`` that are not finite).

    Per example: ``batch_one_loss`` (the mean over replicates),
    ``batch_one_loss/<r>`` for each replicate, ``scored_tokens`` and
    ``context_tokens``. The units are those of the objective's loss: nats per
    scored token for the built-in discrete objectives (whose batch-one loss
    is the sequence's sum divided by its ``n[i]``), a mixture with squared
    errors for the Gaussian and ELF objectives. The objective's
    ``LossOutput.metrics`` are not aggregated: their denominators are not
    returned and some are ratios.

    What it is not. The quantity is the evaluation-mode, batch-one output of
    the model's objective under the objective's configured randomness. It is
    not in general what training minimises: dropout is off; a time sampler
    stratified over a batch draws as for a batch of one (with ordered
    strata, the expected loss of a fixed multi-row batch depends on the
    rows' order and number); multi-row batches have other denominators. It
    is not a likelihood, a NELBO, a perplexity or a bound: for a masked
    diffusion model, :class:`MaskedLikelihoodBound` estimates the NELBO. Two
    numbers are comparable only between models with the same objective
    configuration, on the same sequences and target masks in the same order
    (the record holds the components' configurations, as aids, not as a
    proof). A user objective whose loss couples the rows of a batch
    (in-batch negatives, a batch statistic) is outside what this task
    describes: it is still called on one sequence at a time, and its number
    is not what it computes on a multi-row batch.

    Time at a batch of one. The objective's time sampler is asked for one
    time per call (block diffusion: one per block, in a random order across
    the blocks). Uniform samplers then draw uniformly over their range
    (shared offset and ordered strata draw alike); a logit-normal sampler
    stays logit-normal; a clipped one stays in its range (``(1, 1)`` always
    gives 1); a discrete one stays on its grid. ELF draws its branch per
    row, so each replicate of a sequence sees one branch.

    Randomness. For each example in order, one seed ``s`` is drawn from the
    runner's generator (``torch.randint(0, 2**62)``), and replicate ``r``
    runs with a new generator on that generator's device seeded with
    ``dlmkit.training.derive_seed("held_out_batch_one_loss", s, r)``. So
    the seed of replicate ``r`` of every example does not depend on
    ``num_replicates``: under the conditions below, the replicates of a run
    with ``R = 1`` are the first replicates of a run with ``R = 4`` from the
    same generator state, and records with different ``num_replicates`` can
    be compared replicate by replicate (their aggregates and standard errors
    differ, being over other replicates). The task assigns seeds per example
    and replicate and aggregates in example order, independently of
    ``batch_size``: the examples are aggregated in a fixed order using
    ``math.fsum``, with scaling when intermediate sums overflow, so the
    aggregation does not depend on the runner's batch grouping. With
    deterministic model execution and all randomness drawn from the
    generators the task supplies, the same sequences, masks, order, model
    and generator state give the same values, bit for bit, for any
    ``batch_size`` given to ``evaluate``. Draws from torch's default
    generators (dropout is off, but a user objective or network may use
    them) and nondeterministic kernels are not controlled. Not promised
    either: the same numbers in another order (the order is part of the
    data's identity in the record); common random numbers across models (an
    objective may draw differently for another configuration); equality
    across devices, dtypes, PyTorch versions or kernels.

    Failures. A sequence without a scored token is refused when the task is
    built. Errors of the model's components propagate as they raise them
    (context for an objective that cannot keep it clean, a length that is
    not a whole number of blocks, a network that takes only certain
    lengths, the mask token in a sequence), with the modes restored and no
    partial result. A loss that is not finite is reported, not dropped: the
    means are then ``inf`` or NaN, the standard errors NaN, and
    ``non_finite_losses`` counts them; look at the per-example values to
    find the sequences.

    Cost: ``len(sequences) * num_replicates`` calls of the model on one
    sequence each (more for an objective that calls the network several
    times), whatever ``batch_size``. Time a few calls on the intended lengths
    and hardware before a large run.

    Args:
        sequences: The token ids of each example.
        target_masks: One mask per example (True at the positions to score;
            the others are context: kept clean and not scored, for an
            objective that supports it), or ``None`` to score every token.
        num_replicates: Independent replicates per sequence. One is
            accepted; the standard errors then are NaN.

    Raises:
        ValueError: For an empty sequence, a mask of another length or with
            no target (no scored token), a number of masks other than of
            sequences, or a ``num_replicates`` that is not a positive
            integer.
        TypeError: For ids that are not integers.
    """

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        target_masks: Sequence[Sequence[bool]] | None = None,
        num_replicates: int = 4,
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
                    raise ValueError(
                        f"target mask {i} has no scored token: its batch-one "
                        "loss would divide by zero"
                    )
        if (
            isinstance(num_replicates, bool)
            or not isinstance(num_replicates, int)
            or num_replicates < 1
        ):
            raise ValueError(
                f"num_replicates must be a positive integer, got {num_replicates!r}"
            )
        self.sequences = rows
        self.target_masks = masks
        self.num_replicates = num_replicates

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
        if getattr(model, "objective", None) is None:
            raise IncompatibleComponentsError(
                f"{type(model).__name__} has no objective: HeldOutBatchOneLoss "
                "evaluates the objective of a model bound to a method"
            )
        from dlmkit.training import derive_seed

        device = generator.device
        modules = list(model.modules()) if isinstance(model, torch.nn.Module) else []
        modes = [(module, module.training) for module in modules]
        # A model configured for tuples is asked for its output object. A model
        # bound to a diffusion method is not: its config is that of the model
        # inside, while its own forward always returns the objective's output
        # object and would pass the keyword on to the objective.
        _, method = _bound_parts(model)
        config = getattr(model, "config", None)
        tuples = method is None and not getattr(config, "return_dict", True)
        extra = {"return_dict": True} if tuples else {}
        rows = []
        try:
            for module, _ in modes:
                module.train(False)
            with torch.no_grad():
                for example in examples:
                    # One draw per example, whatever num_replicates.
                    seed = int(
                        torch.randint(
                            0, _SEED_BOUND, (1,), generator=generator, device=device
                        )
                    )
                    seeds = [
                        derive_seed("held_out_batch_one_loss", seed, r)
                        for r in range(self.num_replicates)
                    ]
                    ids = torch.tensor([example["input_ids"]], device=device)
                    mask = example["target_mask"]
                    inputs: dict[str, Any] = {"input_ids": ids, **extra}
                    context = 0
                    if mask is not None and not all(mask):
                        labels = ids.clone()
                        labels[0, ~torch.tensor(mask, device=device)] = -100
                        inputs["labels"] = labels
                        context = len(mask) - sum(mask)
                    values = [self._loss(model, inputs, seed, device) for seed in seeds]
                    row = {
                        "batch_one_loss": _mean_and_error(values)[0],
                        "scored_tokens": float(len(ids[0]) - context),
                        "context_tokens": float(context),
                    }
                    for r, value in enumerate(values):
                        row[f"batch_one_loss/{r}"] = value
                    rows.append(row)
        finally:
            for module, training in modes:
                module.train(training)
        return TaskScores(per_example=rows)

    @staticmethod
    def _loss(
        model: Any, inputs: dict[str, Any], seed: int, device: torch.device
    ) -> float:
        own = torch.Generator(device=device).manual_seed(seed)
        loss = model(**inputs, generator=own).loss
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
            raise ValueError(f"the model's loss must be a scalar tensor, got {loss!r}")
        return float(loss.detach().to(device="cpu", dtype=torch.float64))

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        # In example order: the runner passes the batches in order.
        rows = [row for batch in scores for row in batch.per_example]
        counts = [row["scored_tokens"] for row in rows]
        tokens = _sum(counts)
        weighted, plain = [], []
        for r in range(self.num_replicates):
            values = [row[f"batch_one_loss/{r}"] for row in rows]
            weighted.append(_weighted_mean(counts, values))
            plain.append(_mean_and_error(values)[0])
        token_mean, token_error = _mean_and_error(weighted)
        sequence_mean, sequence_error = _mean_and_error(plain)
        return {
            "batch_one_loss_token_weighted_mean": token_mean,
            "batch_one_loss_token_weighted_mean_standard_error": token_error,
            "batch_one_loss_sequence_mean": sequence_mean,
            "batch_one_loss_sequence_mean_standard_error": sequence_error,
            "scored_tokens": tokens,
            "context_tokens": _sum(row["context_tokens"] for row in rows),
            "non_finite_losses": float(
                sum(
                    1
                    for row in rows
                    for r in range(self.num_replicates)
                    if not math.isfinite(row[f"batch_one_loss/{r}"])
                )
            ),
        }

    def config(self) -> dict[str, Any]:
        """The arguments for the record, with ``estimand`` (what is computed)
        and ``definitions`` (the formulas of the metrics and the seeds)."""
        return {
            "estimand": dict(ESTIMAND),
            "definitions": dict(DEFINITIONS),
            "num_replicates": self.num_replicates,
            "with_target_masks": self.target_masks is not None,
        }

    def provenance(self) -> dict[str, Any]:
        """The default identity of the examples (their number and the SHA-256
        of the ordered sequences and masks), with the numbers of scored and
        context tokens, and a note that the order is part of it."""
        data = super().provenance()
        masks = self.target_masks or [None] * len(self.sequences)
        scored = sum(
            len(s) if m is None else sum(m)
            for s, m in zip(self.sequences, masks, strict=True)
        )
        total = sum(len(s) for s in self.sequences)
        data["scored_tokens"] = scored
        data["context_tokens"] = total - scored
        data["order"] = (
            "the examples' order is part of the hash and of the result: seeds "
            "are drawn in example order"
        )
        return data
