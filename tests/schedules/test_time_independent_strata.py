"""``UniformTimeSampler(independent_strata=True)``: one independent uniform
draw within each of ``B`` equal strata, stratum ``i`` for sequence ``i``.

This is how the MDLM reference implementation draws its training times:
``t_i = eps + (1 - eps) (i + u_i) / B`` with ``u_i`` independent and
uniform. Over a batch the times cover ``[eps, 1]`` with one time in each
stratum, but each sequence's own time is uniform on its stratum only, so its
marginal depends on its position in the batch (unlike the shared-offset
mode).

Tolerance of the frequency checks: ``Z * sqrt(p (1 - p) / N)`` with ``Z = 5``
for each bin, as in the tests of the other modes.
"""

import math

import pytest
import torch

from dlmkit.schedules.time_samplers import UniformTimeSampler, _independent_strata_times

EPS = 1e-3
CPU = torch.device("cpu")
Z = 5.0


def _sampler() -> UniformTimeSampler:
    return UniformTimeSampler(eps=EPS, independent_strata=True)


def test_matches_the_formula_with_the_generators_draws() -> None:
    t = _sampler().sample(8, device=CPU, generator=torch.Generator().manual_seed(1))

    u = torch.rand(8, generator=torch.Generator().manual_seed(1)).double()
    position = (torch.arange(8, dtype=torch.float64) + u) / 8
    expected = (EPS + (1 - EPS) * position).float()
    assert t.dtype == torch.float32
    assert torch.equal(t, expected)


@pytest.mark.parametrize("batch_size", [1, 2, 7, 64])
def test_one_time_in_each_stratum_before_rounding(batch_size: int) -> None:
    # Before the one float32 rounding, sequence i's time is in stratum i; the
    # rounding may move a time near a boundary across it.
    generator = torch.Generator().manual_seed(2)
    eps32 = float(torch.tensor(EPS, dtype=torch.float32))
    for _ in range(50):
        draws = torch.rand(batch_size, generator=generator)
        t = _independent_strata_times(draws, EPS)
        position = (t - EPS) / (1 - EPS)
        stratum = torch.floor(position * batch_size)
        assert torch.equal(stratum, torch.arange(batch_size, dtype=torch.float64))
        rounded = t.float()
        assert bool(((rounded >= eps32) & (rounded <= 1)).all())


def test_endpoints() -> None:
    # A draw of 0 at position 0 gives exactly eps (eps32 after rounding). The
    # largest float32 draw at the last position stays below 1 in float64; with
    # B >= 2 it rounds to exactly 1; with B = 1 and this test's EPS it rounds
    # to the float32 just below 1 (a larger eps can make it round to 1).
    eps32 = torch.tensor(EPS, dtype=torch.float32)
    largest = 1 - 2.0**-24
    for batch_size in (1, 4, 64):
        draws = torch.zeros(batch_size)
        draws[-1] = largest
        t = _independent_strata_times(draws, EPS)
        if batch_size > 1:
            assert float(t[0]) == EPS
        assert float(t[-1]) < 1
        expected = 1.0 if batch_size >= 2 else largest
        assert float(t[-1].float()) == expected
    first = _independent_strata_times(torch.zeros(3), EPS)[0]
    assert float(first) == EPS
    assert torch.equal(first.float(), eps32)


def _order_dependent_estimates(permute: bool, num_batches: int) -> torch.Tensor:
    # Two sequences with different time-dependent losses: f_0(t) = t and
    # f_1(t) = t**8. Each batch's estimate is their mean at the batch's times.
    sampler = _sampler()
    generator = torch.Generator().manual_seed(8)
    estimates = []
    for _ in range(num_batches):
        t = sampler.sample(2, device=CPU, generator=generator).double()
        if permute:
            t = t[torch.randperm(2, generator=generator)]
        estimates.append(0.5 * (t[0] + t[1] ** 8))
    return torch.stack(estimates)


def _mean_power(k: int, low: float, high: float) -> float:
    """E[t**k] for t uniform on [low, high]."""
    return (high ** (k + 1) - low ** (k + 1)) / ((k + 1) * (high - low))


def test_a_fixed_batch_order_changes_the_expectation_and_a_random_order_does_not() -> (
    None
):
    # Exact expectations on the sampler's interval [EPS, 1]; the tolerance is
    # Z standard errors from the sample count. The float32 rounding of the
    # times (about 1e-7) is far below that and needs no allowance.
    num_batches = 40_000
    middle = EPS + (1 - EPS) / 2
    full = 0.5 * (_mean_power(1, EPS, 1) + _mean_power(8, EPS, 1))
    fixed_expected = 0.5 * (_mean_power(1, EPS, middle) + _mean_power(8, middle, 1))
    fixed = _order_dependent_estimates(False, num_batches)
    shuffled = _order_dependent_estimates(True, num_batches)
    tolerance = Z * float(fixed.std()) / math.sqrt(num_batches)
    assert abs(float(fixed.mean()) - fixed_expected) < tolerance
    assert abs(fixed_expected - full) > 10 * tolerance
    tolerance = Z * float(shuffled.std()) / math.sqrt(num_batches)
    assert abs(float(shuffled.mean()) - full) < tolerance


def test_each_position_is_uniform_on_its_own_stratum() -> None:
    batch_size, num_batches, bins = 4, 20_000, 4
    sampler = _sampler()
    generator = torch.Generator().manual_seed(3)
    t = torch.stack(
        [
            sampler.sample(batch_size, device=CPU, generator=generator)
            for _ in range(num_batches)
        ]
    ).double()
    position = (t - EPS) / (1 - EPS)
    p = 1 / bins
    tolerance = Z * math.sqrt(p * (1 - p) / num_batches)
    for i in range(batch_size):
        within = (position[:, i] * batch_size - i).clamp(0, 1 - 1e-12)
        counts = torch.bincount(torch.floor(within * bins).long(), minlength=bins)
        assert torch.allclose(
            counts.double() / num_batches,
            torch.full((bins,), p, dtype=torch.float64),
            atol=tolerance,
        ), i


def test_the_batch_is_uniform_over_eps_to_one() -> None:
    batch_size, num_batches, bins = 8, 5_000, 16
    sampler = _sampler()
    generator = torch.Generator().manual_seed(4)
    t = torch.cat(
        [
            sampler.sample(batch_size, device=CPU, generator=generator)
            for _ in range(num_batches)
        ]
    ).double()
    position = ((t - EPS) / (1 - EPS)).clamp(0, 1 - 1e-12)
    counts = torch.bincount(torch.floor(position * bins).long(), minlength=bins)
    n = batch_size * num_batches
    p = 1 / bins
    assert torch.allclose(
        counts.double() / n,
        torch.full((bins,), p, dtype=torch.float64),
        atol=Z * math.sqrt(p * (1 - p) / n),
    )


def test_batch_of_one_is_uniform_on_eps_to_one() -> None:
    t = _sampler().sample(1, device=CPU, generator=torch.Generator().manual_seed(5))

    u = torch.rand(1, generator=torch.Generator().manual_seed(5)).double()
    assert torch.equal(t, (EPS + (1 - EPS) * u).float())


def test_reproducible_with_a_seeded_generator() -> None:
    sampler = _sampler()
    first = sampler.sample(16, device=CPU, generator=torch.Generator().manual_seed(6))
    second = sampler.sample(16, device=CPU, generator=torch.Generator().manual_seed(6))
    other = sampler.sample(16, device=CPU, generator=torch.Generator().manual_seed(7))
    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_requires_low_discrepancy() -> None:
    with pytest.raises(ValueError, match="independent_strata"):
        UniformTimeSampler(low_discrepancy=False, independent_strata=True)


def test_the_default_modes_are_unchanged() -> None:
    sampler = UniformTimeSampler()
    assert sampler.low_discrepancy is True
    assert sampler.independent_strata is False
