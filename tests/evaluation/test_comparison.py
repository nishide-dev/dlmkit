"""Tests for the seed-cluster interval and the equivalence verdict."""

import math
import statistics
from collections.abc import Sequence

import pytest
import torch

from dlmkit.evaluation import equivalence_verdict, seed_cluster_interval
from dlmkit.evaluation._comparison import EquivalenceVerdict, SeedClusterInterval
from dlmkit.evaluation._student_t import student_t_quantile

# --- Student's t quantile ----------------------------------------------------


@pytest.mark.parametrize("p", [0.5, 0.75, 0.9, 0.95, 0.975, 0.999])
def test_t_quantile_with_one_and_two_degrees_of_freedom(p: float) -> None:
    # Closed forms: Cauchy for one degree of freedom, and
    # (2p - 1) / sqrt(2 p (1 - p)) for two.
    assert student_t_quantile(p, 1) == pytest.approx(
        math.tan(math.pi * (p - 0.5)), rel=1e-10, abs=1e-12
    )
    assert student_t_quantile(p, 2) == pytest.approx(
        (2 * p - 1) / math.sqrt(2 * p * (1 - p)), rel=1e-10, abs=1e-12
    )


@pytest.mark.parametrize("p", [0.75, 0.95, 0.99])
def test_t_quantile_with_four_degrees_of_freedom(p: float) -> None:
    # Closed form for four degrees of freedom.
    a = 4 * p * (1 - p)
    q = math.cos(math.acos(math.sqrt(a)) / 3) / math.sqrt(a)
    assert student_t_quantile(p, 4) == pytest.approx(2 * math.sqrt(q - 1), rel=1e-10)


def _t_cdf_by_integration(t: float, df: int, steps: int = 20_000) -> float:
    # Composite Simpson rule on the density from 0 to t, plus 1/2.
    log_c = (
        math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    )

    def density(x: float) -> float:
        return math.exp(log_c - (df + 1) / 2 * math.log1p(x * x / df))

    h = t / steps
    total = density(0.0) + density(t)
    for i in range(1, steps):
        total += (4 if i % 2 else 2) * density(i * h)
    return 0.5 + total * h / 3


@pytest.mark.parametrize("df", [3, 11, 15, 23, 47, 200])
def test_t_quantile_inverts_the_distribution_function(df: int) -> None:
    t = student_t_quantile(0.95, df)

    assert _t_cdf_by_integration(t, df) == pytest.approx(0.95, abs=1e-10)


def test_t_quantile_values_from_tables() -> None:
    # Two-sided 90 % critical values (one-sided 0.95) as printed in tables.
    assert student_t_quantile(0.95, 11) == pytest.approx(1.796, abs=5e-4)
    assert student_t_quantile(0.95, 15) == pytest.approx(1.753, abs=5e-4)
    assert student_t_quantile(0.95, 30) == pytest.approx(1.697, abs=5e-4)
    assert student_t_quantile(0.95, 10**6) == pytest.approx(1.6449, abs=1e-4)


# --- the seed-cluster interval -----------------------------------------------


def _values(seed_means: list[float], n: int = 4) -> torch.Tensor:
    # Each seed's samples spread symmetrically around its mean.
    offsets = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
    return torch.tensor(seed_means, dtype=torch.float64)[:, None] + offsets


def test_t_interval_by_hand_with_two_seeds() -> None:
    # S = 2: t_{0.95, 1} = tan(0.45 pi), sd of (50, 54) is 2 sqrt(2).
    result = seed_cluster_interval(_values([50.0, 54.0]), bootstrap_seed=0)

    half = math.tan(0.45 * math.pi) * (2 * math.sqrt(2)) / math.sqrt(2)
    assert result.estimate == pytest.approx(52.0, rel=1e-15)
    assert result.t_interval == pytest.approx((52.0 - half, 52.0 + half), rel=1e-10)
    assert result.num_seeds == 2
    assert result.samples_per_seed == 4


def test_t_interval_by_hand_with_twelve_seeds() -> None:
    means = [50.0 + 0.5 * s for s in range(12)]
    result = seed_cluster_interval(_values(means, n=3), bootstrap_seed=0)

    mean = statistics.fmean(means)
    half = 1.7958848187040433 * statistics.stdev(means) / math.sqrt(12)
    assert result.estimate == pytest.approx(mean, rel=1e-15)
    assert result.t_interval == pytest.approx((mean - half, mean + half), rel=1e-10)


def test_seed_means_not_sample_values_make_the_interval() -> None:
    # Two data sets with the same seed means and different spreads within
    # seeds give the same interval: the seed is the unit.
    means = [50.0, 51.0, 53.0, 52.5]
    narrow = 0.01 * torch.linspace(-1, 1, 6, dtype=torch.float64)
    wide = 10.0 * torch.linspace(-1, 1, 6, dtype=torch.float64)
    base = torch.tensor(means, dtype=torch.float64)[:, None]

    a = seed_cluster_interval(base + narrow, bootstrap_seed=1)
    b = seed_cluster_interval(base + wide, bootstrap_seed=1)

    assert a.t_interval == pytest.approx(b.t_interval, rel=1e-12)
    assert a.bootstrap_interval == pytest.approx(b.bootstrap_interval, rel=1e-12)


def test_bootstrap_interval_is_the_percentile_of_resampled_seed_means() -> None:
    # The registered procedure: 10,000 resamples of the S seed means with
    # replacement, drawn as one [10000, S] matrix of indices from a CPU
    # generator seeded with bootstrap_seed; the 5th and 95th percentiles of
    # the resampled means, interpolated linearly between order statistics.
    means = torch.tensor([50.0, 51.0, 49.0, 55.0, 52.0, 53.0], dtype=torch.float64)
    generator = torch.Generator().manual_seed(7)
    index = torch.randint(0, 6, (10_000, 6), generator=generator)
    resampled = means[index].mean(dim=1).sort().values
    position = 0.05 * (10_000 - 1)
    low_rank = math.floor(position)
    fraction = position - low_rank
    low = resampled[low_rank] + fraction * (
        resampled[low_rank + 1] - resampled[low_rank]
    )
    position = 0.95 * (10_000 - 1)
    high_rank = math.floor(position)
    fraction = position - high_rank
    high = resampled[high_rank] + fraction * (
        resampled[high_rank + 1] - resampled[high_rank]
    )

    result = seed_cluster_interval(_values(means.tolist()), bootstrap_seed=7)

    assert result.bootstrap_interval == pytest.approx(
        (low.item(), high.item()), rel=1e-12
    )


def test_bootstrap_depends_only_on_its_seed() -> None:
    values = _values([50.0, 51.0, 49.0, 55.0, 52.0, 53.0, 48.0, 51.5])
    torch.manual_seed(123)  # the global generator is not used

    first = seed_cluster_interval(values, bootstrap_seed=3)
    torch.manual_seed(456)
    again = seed_cluster_interval(values, bootstrap_seed=3)
    other = seed_cluster_interval(values, bootstrap_seed=4)

    assert first.bootstrap_interval == again.bootstrap_interval
    assert first.bootstrap_interval != other.bootstrap_interval
    low, high = first.bootstrap_interval
    assert 48.0 <= low <= high <= 55.0


def test_equal_seed_means_give_a_point_interval() -> None:
    result = seed_cluster_interval(_values([52.0] * 12), bootstrap_seed=0)

    assert result.t_interval == (52.0, 52.0)
    assert result.bootstrap_interval == pytest.approx((52.0, 52.0), rel=1e-15)


@pytest.mark.parametrize(
    "values",
    [
        torch.ones(12, dtype=torch.float64),  # one dimension
        torch.ones(1, 4, dtype=torch.float64),  # one seed: no spread
        torch.ones(12, 0, dtype=torch.float64),  # no samples
        torch.ones(12, 4, dtype=torch.long),  # integers
        torch.tensor([[1.0, math.nan], [1.0, 2.0]]),  # not finite
        torch.tensor([[1.0, math.inf], [1.0, 2.0]]),
    ],
)
def test_interval_rejects_invalid_values(values: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        seed_cluster_interval(values, bootstrap_seed=0)


@pytest.mark.parametrize("seed", [-1, True, 1.5])
def test_interval_rejects_invalid_seeds(seed: int) -> None:
    with pytest.raises(ValueError, match="bootstrap_seed"):
        seed_cluster_interval(_values([1.0, 2.0]), bootstrap_seed=seed)


def test_interval_has_no_default_seed() -> None:
    with pytest.raises(TypeError):
        seed_cluster_interval(_values([1.0, 2.0]))  # ty: ignore[missing-argument]  # left out on purpose


# --- the verdict -------------------------------------------------------------

TARGET = 52.0
MARGIN = 2.6
LOW, HIGH = TARGET - MARGIN, TARGET + MARGIN


def _interval(
    t: tuple[float, float], bootstrap: tuple[float, float], num_seeds: int = 12
) -> SeedClusterInterval:
    return SeedClusterInterval(
        estimate=(t[0] + t[1]) / 2,
        t_interval=t,
        bootstrap_interval=bootstrap,
        num_seeds=num_seeds,
        samples_per_seed=25,
    )


CONDITIONS = ("checkpoint identity assumed", "reduction inferred")


def _result(
    interval: SeedClusterInterval | None,
    *,
    inconclusive_only: bool = False,
    protocol_invalid: Sequence[str] = (),
) -> EquivalenceVerdict:
    return equivalence_verdict(
        interval,
        target=TARGET,
        margin=MARGIN,
        conditions=CONDITIONS,
        inconclusive_only=inconclusive_only,
        protocol_invalid=protocol_invalid,
    )


def _verdict(
    interval: SeedClusterInterval | None,
    *,
    inconclusive_only: bool = False,
    protocol_invalid: Sequence[str] = (),
) -> str:
    result = _result(
        interval,
        inconclusive_only=inconclusive_only,
        protocol_invalid=protocol_invalid,
    )
    return result.verdict


@pytest.mark.parametrize(
    ("t", "bootstrap", "expected"),
    [
        ((51.0, 53.0), (51.2, 52.8), "consistent"),
        ((LOW, HIGH), (LOW, HIGH), "consistent"),  # end points count as inside
        ((HIGH + 0.1, 60.0), (HIGH + 0.5, 59.0), "not consistent"),  # both above
        ((40.0, LOW - 0.1), (41.0, LOW - 0.5), "not consistent"),  # both below
        ((HIGH, 60.0), (HIGH + 0.5, 59.0), "inconclusive"),  # touches the band
        ((40.0, LOW), (41.0, LOW - 0.5), "inconclusive"),
        ((51.0, 53.0), (50.0, 55.0), "inconclusive"),  # the two disagree
        ((HIGH + 0.1, 60.0), (40.0, LOW - 0.1), "inconclusive"),  # opposite sides
        ((48.0, 56.0), (48.5, 55.5), "inconclusive"),  # wider than the band
        ((53.0, 56.0), (53.5, 55.5), "inconclusive"),  # crosses the upper end
    ],
)
def test_verdict(
    t: tuple[float, float], bootstrap: tuple[float, float], expected: str
) -> None:
    assert _verdict(_interval(t, bootstrap)) == expected


@pytest.mark.parametrize(
    ("t", "bootstrap", "start"),
    [
        ((51.0, 53.0), (51.2, 52.8), "consistent with 52.0 within the judgement "),
        (
            (60.0, 61.0),
            (60.0, 61.0),
            "not consistent with 52.0: outside the judgement margin \u00b12.6 on "
            "the same side for both intervals, ",
        ),
        ((51.0, 53.0), (50.0, 55.0), "inconclusive against 52.0 with the "),
    ],
)
def test_the_label_states_target_margin_and_conditions(
    t: tuple[float, float], bootstrap: tuple[float, float], start: str
) -> None:
    result = _result(_interval(t, bootstrap))

    assert result.label.startswith(start)
    assert "margin \u00b12.6" in result.label
    assert result.label.endswith(
        "conditional on: checkpoint identity assumed; reduction inferred"
    )
    assert str(result) == result.label
    assert result.conditions == CONDITIONS
    assert result.label not in ("consistent", "not consistent", "inconclusive")


def test_the_protocol_invalid_label_keeps_the_comparison() -> None:
    result = _result(None, protocol_invalid=["a retry limit was reached"])

    assert result.verdict == "protocol-invalid"
    assert result.reasons == ("a retry limit was reached",)
    assert result.label == (
        "protocol-invalid: no equivalence verdict for the comparison with 52.0 "
        "(judgement margin \u00b12.6, conditional on: checkpoint identity "
        "assumed; reduction inferred); reasons: a retry limit was reached"
    )
    assert result.conditions == CONDITIONS


def test_too_few_seeds_keeps_the_comparison_in_the_label() -> None:
    result = _result(_interval((51.0, 53.0), (51.2, 52.8), num_seeds=11))

    assert result.verdict == "protocol-invalid"
    assert result.label.startswith(
        "protocol-invalid: no equivalence verdict for the comparison with 52.0 "
        "(judgement margin \u00b12.6, conditional on: "
    )
    assert result.label.endswith("; reasons: 11 seeds, fewer than 12")


@pytest.mark.parametrize(
    "kwargs",
    [{"target": math.nan}, {"margin": 0.0}, {"conditions": ()}, {"conditions": "x"}],
)
def test_a_malformed_context_is_marked_unavailable(kwargs: dict[str, object]) -> None:
    arguments: dict[str, object] = {
        "target": TARGET,
        "margin": MARGIN,
        "conditions": CONDITIONS,
        "protocol_invalid": ["a seed was missing"],
        **kwargs,
    }

    result = equivalence_verdict(None, **arguments)  # ty: ignore[invalid-argument-type]  # wrong values on purpose

    assert result.verdict == "protocol-invalid"
    assert result.label == (
        "protocol-invalid: no equivalence verdict (the comparison's target, "
        "margin or conditions are malformed, so its context is unavailable); "
        "reasons: a seed was missing"
    )
    assert result.conditions == ()


@pytest.mark.parametrize(
    "conditions",
    [(), [], "checkpoint identity assumed", ("",), ("ok", 3)],
)
def test_conditions_are_required_short_strings(conditions: object) -> None:
    interval = _interval((51.0, 53.0), (51.2, 52.8))

    with pytest.raises(ValueError, match="conditions"):
        equivalence_verdict(
            interval,
            target=TARGET,
            margin=MARGIN,
            conditions=conditions,  # ty: ignore[invalid-argument-type]  # wrong values on purpose
        )


def test_conditions_have_no_default() -> None:
    interval = _interval((51.0, 53.0), (51.2, 52.8))

    with pytest.raises(TypeError):
        equivalence_verdict(interval, target=TARGET, margin=MARGIN)  # ty: ignore[missing-argument]  # left out on purpose


def test_inconclusive_only_never_gives_another_verdict() -> None:
    for t, bootstrap in [((51.0, 53.0), (51.2, 52.8)), ((60.0, 61.0), (60.0, 61.0))]:
        verdict = _verdict(_interval(t, bootstrap), inconclusive_only=True)
        assert verdict == "inconclusive"


def test_protocol_invalid_comes_first() -> None:
    consistent = _interval((51.0, 53.0), (51.2, 52.8))

    assert _verdict(consistent, protocol_invalid=["a retry limit was reached"]) == (
        "protocol-invalid"
    )
    assert _verdict(None, protocol_invalid=["a sample had no scored target"]) == (
        "protocol-invalid"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"margin": 0.0},
        {"target": math.nan},
        {"conditions": ()},
    ],
)
def test_a_reason_makes_the_result_invalid_whatever_else_is_wrong(
    kwargs: dict[str, object],
) -> None:
    # With a reason given, nothing else can turn the result into another
    # verdict or an error: the comparison is invalid.
    arguments: dict[str, object] = {
        "target": TARGET,
        "margin": MARGIN,
        "conditions": CONDITIONS,
        "protocol_invalid": ["a seed was missing"],
        **kwargs,
    }
    reversed_interval = _interval((53.0, 51.0), (51.2, 52.8))

    result = equivalence_verdict(reversed_interval, **arguments)  # ty: ignore[invalid-argument-type]  # wrong values on purpose

    assert result.verdict == "protocol-invalid"


def test_fewer_than_twelve_seeds_is_protocol_invalid() -> None:
    interval = _interval((51.0, 53.0), (51.2, 52.8), num_seeds=11)

    assert _verdict(interval) == "protocol-invalid"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"margin": 0.0},
        {"margin": -1.0},
        {"margin": math.inf},
        {"target": math.nan},
        {"protocol_invalid": [""]},
        {"protocol_invalid": "a reason"},  # a string, not a list of reasons
    ],
)
def test_verdict_rejects_invalid_arguments(kwargs: dict[str, object]) -> None:
    arguments: dict[str, object] = {
        "target": TARGET,
        "margin": MARGIN,
        "conditions": CONDITIONS,
        **kwargs,
    }
    interval = _interval((51.0, 53.0), (51.2, 52.8))

    with pytest.raises(ValueError):
        equivalence_verdict(interval, **arguments)  # ty: ignore[invalid-argument-type]  # wrong values on purpose


@pytest.mark.parametrize(
    "interval",
    [
        None,  # no interval and no reason for it
        _interval((53.0, 51.0), (51.2, 52.8)),  # reversed
        _interval((51.0, math.nan), (51.2, 52.8)),
        _interval((51.0, 53.0), (51.2, math.inf)),
    ],
)
def test_verdict_rejects_invalid_intervals(
    interval: SeedClusterInterval | None,
) -> None:
    with pytest.raises(ValueError):
        _verdict(interval)


def test_from_values_to_verdict() -> None:
    generator = torch.Generator().manual_seed(0)
    values = 52.0 + 0.5 * torch.randn(12, 25, generator=generator, dtype=torch.float64)

    interval = seed_cluster_interval(values, bootstrap_seed=2026)

    assert _verdict(interval) == "consistent"
    assert _verdict(interval, inconclusive_only=True) == "inconclusive"
