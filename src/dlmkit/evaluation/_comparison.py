"""The seed-cluster interval of a mean, and the equivalence verdict against a
fixed published value."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
from torch import Tensor

from dlmkit.evaluation._student_t import student_t_quantile

LEVEL = 0.90
"""Two-sided coverage of both intervals."""
BOOTSTRAP_RESAMPLES = 10_000
MIN_SEEDS = 12
"""The fewest seeds a verdict accepts."""

Verdict = Literal["consistent", "not consistent", "inconclusive", "protocol-invalid"]


class SeedClusterInterval(NamedTuple):
    """The estimate and the two intervals of :func:`seed_cluster_interval`."""

    estimate: float
    """The mean of the seed means."""
    t_interval: tuple[float, float]
    """The main interval: Student's t over the seed means."""
    bootstrap_interval: tuple[float, float]
    """The sensitivity interval: percentiles of resampled seed means."""
    num_seeds: int
    samples_per_seed: int


def seed_cluster_interval(
    values: Tensor, *, bootstrap_seed: int
) -> SeedClusterInterval:
    """Two-sided 90 % intervals for the mean of per-sample values, with the
    seed as the independent unit.

    Row ``s`` of ``values`` holds the ``n`` per-sample values (for example
    per-sample perplexities) generated under seed ``s``; every seed has the
    same number of samples. Computed in float64, with ``m_s`` the mean of row
    ``s`` and ``S`` the number of rows:

    - ``estimate`` is ``m = (1/S) sum_s m_s``.
    - ``t_interval`` is ``m -/+ t_{0.95, S-1} sd(m_s) / sqrt(S)``, with the
      sample standard deviation (divisor ``S - 1``). It is exact when the
      ``m_s`` are independent and normally distributed, and an approximation
      otherwise.
    - ``bootstrap_interval``, the sensitivity check, resamples the ``S`` seed
      means with replacement 10,000 times (one ``[10000, S]`` matrix of
      indices from ``torch.randint`` on a CPU generator seeded with
      ``bootstrap_seed``) and takes the 5th and 95th percentiles of the
      resampled means (``torch.quantile`` with linear interpolation).

    Both intervals describe the uncertainty of this mean only; a value it is
    compared with is treated as a fixed number.

    Args:
        values: Floating-point values of shape ``[S, n]``, ``S >= 2``,
            ``n >= 1``, all finite.
        bootstrap_seed: The registered seed of the resampling, a
            non-negative integer.

    Raises:
        ValueError: If ``values`` has another shape or dtype, or a value that
            is not finite, or if ``bootstrap_seed`` is not a non-negative
            integer.
    """
    if values.dim() != 2:
        raise ValueError(f"values must have shape [S, n], got {tuple(values.shape)}")
    if not values.is_floating_point():
        raise ValueError(f"values must be floating point, got {values.dtype}")
    num_seeds, samples = values.shape
    if num_seeds < 2 or samples < 1:
        raise ValueError(
            f"values needs at least two seeds and one sample each, got shape "
            f"{tuple(values.shape)}"
        )
    if not bool(torch.isfinite(values).all()):
        raise ValueError("values holds a value that is not finite")
    if (
        isinstance(bootstrap_seed, bool)
        or not isinstance(bootstrap_seed, int)
        or bootstrap_seed < 0
    ):
        raise ValueError(
            f"bootstrap_seed must be a non-negative integer, got {bootstrap_seed!r}"
        )
    means = values.detach().to(device="cpu", dtype=torch.float64).mean(dim=1)
    estimate = means.mean().item()
    half_width = (
        student_t_quantile(1 - (1 - LEVEL) / 2, num_seeds - 1)
        * means.std().item()
        / math.sqrt(num_seeds)
    )
    generator = torch.Generator().manual_seed(bootstrap_seed)
    index = torch.randint(
        0, num_seeds, (BOOTSTRAP_RESAMPLES, num_seeds), generator=generator
    )
    resampled = means[index].mean(dim=1)
    tails = torch.tensor([(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2], dtype=torch.float64)
    low, high = torch.quantile(resampled, tails).tolist()
    return SeedClusterInterval(
        estimate=estimate,
        t_interval=(estimate - half_width, estimate + half_width),
        bootstrap_interval=(low, high),
        num_seeds=num_seeds,
        samples_per_seed=samples,
    )


def _check_interval(name: str, interval: tuple[float, float]) -> None:
    low, high = interval
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError(f"{name} must be finite with low <= high, got {interval}")


@dataclass(frozen=True)
class EquivalenceVerdict:
    """The result of :func:`equivalence_verdict`.

    ``verdict`` is the code of the rule that applied; ``label``, which
    ``str()`` returns, is the full statement to report, with the target, the
    margin and the conditions, never the bare code. ``reasons`` are the
    reasons of a protocol-invalid result.
    """

    verdict: Verdict
    label: str
    target: float
    margin: float
    conditions: tuple[str, ...]
    reasons: tuple[str, ...] = ()

    def __str__(self) -> str:
        return self.label


def _strings(name: str, values: Sequence[str], *, empty: bool) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError(f"{name} must be a sequence of strings, not a string")
    items = tuple(values)
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"every entry of {name} must be a non-empty string")
    if not empty and not items:
        raise ValueError(f"{name} must name at least one condition")
    return items


def _context(
    target: object, margin: object, conditions: object
) -> tuple[float, float, tuple[str, ...]] | None:
    # The comparison's target, margin and conditions if they are well formed,
    # else None; never raises (used to describe a protocol-invalid result).
    try:
        stated = _strings("conditions", conditions, empty=False)  # ty: ignore[invalid-argument-type]  # any object is examined here
        good = (
            isinstance(target, int | float)
            and isinstance(margin, int | float)
            and math.isfinite(target)
            and math.isfinite(margin)
            and margin > 0
        )
    except (TypeError, ValueError):
        return None
    if not good:
        return None
    return float(target), float(margin), stated


def _invalid(
    reasons: tuple[str, ...], target: float, margin: float, conditions: object
) -> EquivalenceVerdict:
    context = _context(target, margin, conditions)
    if context is None:
        about = (
            " (the comparison's target, margin or conditions are malformed, so "
            "its context is unavailable)"
        )
        stated: tuple[str, ...] = ()
    else:
        _, _, stated = context
        about = (
            f" for the comparison with {target!r} (judgement margin \u00b1{margin!r},"
            f" conditional on: {'; '.join(stated)})"
        )
    return EquivalenceVerdict(
        verdict="protocol-invalid",
        label=f"protocol-invalid: no equivalence verdict{about}; reasons: "
        + "; ".join(reasons),
        target=target,
        margin=margin,
        conditions=stated,
        reasons=reasons,
    )


def _label(verdict: Verdict, target: float, margin: float, conditions: str) -> str:
    where = f"{target!r} {{}} the judgement margin ±{margin!r}"
    text = {
        "consistent": "consistent with " + where.format("within"),
        "not consistent": f"not consistent with {target!r}: outside the "
        f"judgement margin \u00b1{margin!r} on the same side for both intervals",
        "inconclusive": "inconclusive against " + where.format("with"),
    }[verdict]
    return f"{text}, conditional on: {conditions}"


def equivalence_verdict(
    interval: SeedClusterInterval | None,
    *,
    target: float,
    margin: float,
    conditions: Sequence[str],
    inconclusive_only: bool = False,
    protocol_invalid: Sequence[str] = (),
) -> EquivalenceVerdict:
    """The verdict of comparing a seed-cluster interval with a fixed value,
    within a judgement margin, under the comparison's stated conditions.

    The verdict is only as good as the protocol audit before it: the caller
    must have checked everything this function cannot see (the expected
    number of seeds and of samples per seed, samples without scored targets,
    non-finite values and overflow in the scoring, exhausted retries, the
    weights, scoring rule and environment that were registered) and pass
    every failure in ``protocol_invalid``. Values that were dropped or
    replaced before ``interval`` was computed are invisible here.

    ``conditions`` are the assumptions the comparison rests on (for example
    ``"checkpoint identity assumed"``, ``"reduction inferred"``), at least
    one, each a short non-empty string; the label states them.

    In order:

    1. ``"protocol-invalid"`` if ``protocol_invalid`` names a reason. This
       is decided once ``protocol_invalid`` itself is a sequence of
       non-empty strings. ``interval`` is then not looked at, and the
       target, margin and conditions are read only to describe the
       comparison in the label: if they are well formed the label states
       them with the reasons, otherwise it says the comparison's context is
       unavailable. Nothing malformed turns this into another result or an
       error. ``interval`` may be ``None`` only here.
    2. The other arguments are checked (see Raises).
    3. ``"protocol-invalid"`` if fewer than 12 seeds were used.
    4. ``"inconclusive"`` if ``inconclusive_only``: the protocol fixed this
       before any sample was drawn.
    5. ``"consistent"`` if both the t interval and the bootstrap interval lie
       in the closed band ``[target - margin, target + margin]`` (an end
       point equal to the band's end is inside).
    6. ``"not consistent"`` if both lie outside on the same side: both lower
       ends above ``target + margin``, or both upper ends below
       ``target - margin``.
    7. ``"inconclusive"`` otherwise, including when the two intervals lead
       to different verdicts.

    ``"consistent"`` supports that this mean is compatible with ``target``
    within ``margin`` under the conditions; it does not locate the unknown
    mean or prove that two populations are the same. The margin does not
    cover the uncertainty of ``target``. Under normality the t interval at
    90 % corresponds to two one-sided tests at 5 %; the combined rule makes
    no claim about its error rates.

    Returns:
        An :class:`EquivalenceVerdict` whose ``label`` (and ``str()``) reads,
        for example, ``"consistent with 52.0 within the judgement margin
        ±2.6, conditional on: checkpoint identity assumed; reduction
        inferred"``.

    Raises:
        ValueError: If ``protocol_invalid`` is a string or holds an empty
            reason, or, when it names no reason: if ``target`` is not finite,
            ``margin`` is not finite and positive, ``conditions`` is empty, a
            string, or holds an empty entry, or ``interval`` is ``None`` or
            one of its intervals is not finite or has its ends reversed.
    """
    reasons = _strings("protocol_invalid", protocol_invalid, empty=True)
    if reasons:
        return _invalid(reasons, target, margin, conditions)
    if not math.isfinite(target):
        raise ValueError(f"target must be finite, got {target}")
    if not (math.isfinite(margin) and margin > 0):
        raise ValueError(f"margin must be finite and positive, got {margin}")
    stated = _strings("conditions", conditions, empty=False)
    if interval is None:
        raise ValueError("interval is None, and protocol_invalid gives no reason")
    _check_interval("t_interval", interval.t_interval)
    _check_interval("bootstrap_interval", interval.bootstrap_interval)
    joined = "; ".join(stated)
    if interval.num_seeds < MIN_SEEDS:
        reason = f"{interval.num_seeds} seeds, fewer than {MIN_SEEDS}"
        return _invalid((reason,), target, margin, stated)
    band_low, band_high = target - margin, target + margin
    both = (interval.t_interval, interval.bootstrap_interval)
    verdict: Verdict
    if inconclusive_only:
        verdict = "inconclusive"
    elif all(band_low <= low and high <= band_high for low, high in both):
        verdict = "consistent"
    elif all(low > band_high for low, _ in both) or all(
        high < band_low for _, high in both
    ):
        verdict = "not consistent"
    else:
        verdict = "inconclusive"
    return EquivalenceVerdict(
        verdict=verdict,
        label=_label(verdict, target, margin, joined),
        target=target,
        margin=margin,
        conditions=stated,
    )
