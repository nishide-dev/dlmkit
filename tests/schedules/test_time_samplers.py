"""Tests for the continuous-time sampler ``UniformTimeSampler``.

The claim under test is that each sequence's time is uniform on ``[eps, 1]``
whatever its position in the batch, in both modes, since the estimate of an
objective that applies no weight to the time is unbiased for a fixed batch
only then. With ``low_discrepancy`` the batch must also cover the range
evenly: exactly one time in each of ``B`` equal strata. A sampler that gives
sequence ``b`` stratum ``b`` covers the range evenly and is uniform over the
batch, but not at each position; the negative control below draws in that way
and fails the check per position, so the check can tell the two apart.

Tolerance: with ``N`` batches, the frequency of each of ``K`` equal bins of
``[eps, 1]`` at each position is compared with ``1 / K`` within ``Z * sqrt(p
(1 - p) / N)``. At ``Z = 5`` a correct sampler fails one comparison with
probability below ``1e-6``, so the few hundred comparisons here fail together
with probability below ``1e-3``; the generators are seeded, so the outcome is
fixed.
"""

import math
from collections.abc import Callable
from fractions import Fraction

import pytest
import torch
from torch import Tensor

from dlmkit.schedules.time_samplers import UniformTimeSampler, _stratified_positions

EPS = 1e-3
CPU = torch.device("cpu")
Z = 5.0
NUM_BATCHES = 20_000
BINS = 8


@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_values_in_range(low_discrepancy: bool) -> None:
    sampler = UniformTimeSampler(eps=EPS, low_discrepancy=low_discrepancy)

    t = sampler.sample(10_000, device=CPU, generator=torch.Generator().manual_seed(0))

    assert t.shape == (10_000,)
    assert t.dtype == torch.float32
    # Compared as Python floats, so that the bound is not rounded to float32.
    assert min(t.tolist()) >= _float32(EPS)
    assert max(t.tolist()) <= 1
    # Roughly uniform on [eps, 1]: mean (1 + eps) / 2, standard error < 0.003.
    assert abs(t.mean().item() - (1 + EPS) / 2) < 0.02


def _float32(value: float) -> float:
    return float(torch.tensor(value, dtype=torch.float32))


def _counts(draw: Callable[[torch.Generator], Tensor], batch_size: int) -> Tensor:
    """Counts ``[batch_size, BINS]`` of the times in each bin at each position."""
    generator = torch.Generator().manual_seed(0)
    t = torch.stack([draw(generator) for _ in range(NUM_BATCHES)])
    u = (t.double() - EPS) / (1 - EPS)
    bins = (u * BINS).long().clamp(0, BINS - 1)
    return torch.stack(
        [
            torch.bincount(bins[:, position], minlength=BINS)
            for position in range(batch_size)
        ]
    ).double()


def _within(frequencies: Tensor, trials: int) -> bool:
    p = 1 / BINS
    tolerance = Z * math.sqrt(p * (1 - p) / trials)
    return bool(((frequencies - p).abs() <= tolerance).all())


# B = 3 does not divide the 8 bins, so the strata straddle bins; B = 1 has a
# single stratum, the whole range.
@pytest.mark.parametrize("batch_size", [1, 3, 4])
@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_each_sequence_time_is_uniform_whatever_its_position(
    batch_size: int, low_discrepancy: bool
) -> None:
    sampler = UniformTimeSampler(eps=EPS, low_discrepancy=low_discrepancy)

    def draw(generator: torch.Generator) -> Tensor:
        return sampler.sample(batch_size, device=CPU, generator=generator)

    counts = _counts(draw, batch_size)

    assert _within(counts / NUM_BATCHES, NUM_BATCHES)


def test_per_position_check_rejects_strata_assigned_by_position() -> None:
    # Negative control: sequence b draws from stratum b, the earlier
    # construction of the stratified mode. Over the batch the times are
    # uniform, but not at each position.
    batch_size = 4

    def draw(generator: torch.Generator) -> Tensor:
        u = torch.rand(batch_size, generator=generator)
        u = (torch.arange(batch_size) + u) / batch_size
        return EPS + (1 - EPS) * u

    counts = _counts(draw, batch_size)

    assert not _within(counts / NUM_BATCHES, NUM_BATCHES)
    # The pooled frequencies of the control are uniform, so only the check
    # per position can tell it from the right sampler.
    pooled = counts.sum(0) / (NUM_BATCHES * batch_size)
    assert _within(pooled, NUM_BATCHES * batch_size)


def _float32_offsets(batch_size: int) -> list[float]:
    """Offsets at and next to each stratum boundary ``k / B``, and the ends.

    Each is a float32 value in ``[0, 1)``, as ``torch.rand`` returns.
    """
    below_one = float(torch.nextafter(torch.tensor(1.0), torch.tensor(0.0)))
    offsets = {0.0, below_one}
    for k in range(1, batch_size):
        nearest = torch.tensor(k / batch_size, dtype=torch.float32)
        for value in (
            nearest,
            torch.nextafter(nearest, torch.tensor(0.0)),
            torch.nextafter(nearest, torch.tensor(1.0)),
        ):
            if 0 <= float(value) < 1:
                offsets.add(float(value))
    return sorted(offsets)


# The offset 5592405 / 2^24 with B = 3: in float32, 5592405 / 2^24 + 2 / 3
# rounds to exactly 1, so a construction that adds and then takes the
# remainder in float32 puts two positions in stratum 0 and none in stratum 2.
BOUNDARY_OFFSET = 5592405 / 2**24


@pytest.mark.parametrize("batch_size", [1, 2, 3, 7, 256])
def test_stratified_positions_are_exact_at_stratum_boundaries(batch_size: int) -> None:
    offsets = _float32_offsets(batch_size)
    if batch_size == 3:
        assert BOUNDARY_OFFSET in offsets
    for offset in offsets:
        strata, fraction = _stratified_positions(
            torch.tensor([offset], dtype=torch.float32), batch_size
        )

        # One position in each stratum, the strata a rotation of the positions.
        assert torch.equal(strata.sort().values, torch.arange(batch_size))
        assert torch.equal((strata - strata[0]) % batch_size, torch.arange(batch_size))
        # In exact arithmetic, (stratum + fraction) / B is (u_0 + i / B) mod 1.
        f = Fraction(float(fraction))
        assert 0 <= f < 1
        for i, stratum in enumerate(strata.tolist()):
            assert (stratum + f) / batch_size == (
                Fraction(offset) + Fraction(i, batch_size)
            ) % 1


def _exact_times(offset: float, batch_size: int) -> list[Fraction]:
    eps = Fraction(EPS)
    return [
        eps + (1 - eps) * ((Fraction(offset) + Fraction(i, batch_size)) % 1)
        for i in range(batch_size)
    ]


@pytest.mark.parametrize("batch_size", [3, 7, 256])
def test_sampled_times_round_the_exact_positions_once(
    batch_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    sampler = UniformTimeSampler(eps=EPS, low_discrepancy=True)
    for offset in _float32_offsets(batch_size):
        # Inject the offset as the batch's single uniform draw.
        monkeypatch.setattr(
            torch, "rand", lambda *_, offset=offset, **__: torch.tensor([offset])
        )

        t = sampler.sample(batch_size, device=CPU)

        assert t.dtype == torch.float32
        assert (t >= EPS).all()
        assert (t <= 1).all()
        # Within one float32 rounding (half an ulp, below 2^-25 for t <= 1)
        # of the exact time, plus the float64 rounding before it.
        for value, exact in zip(
            t.tolist(), _exact_times(offset, batch_size), strict=True
        ):
            assert abs(Fraction(value) - exact) <= Fraction(1, 2**25) + Fraction(
                1, 2**50
            )


def test_boundary_offset_keeps_one_time_per_stratum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "rand", lambda *_, **__: torch.tensor([BOUNDARY_OFFSET]))

    t = UniformTimeSampler(eps=EPS).sample(3, device=CPU)

    # The exact positions are (k + f) / 3 with f = 1 - 2^-24: one just below
    # the upper end of each third. Their times are increasing; the last rounds
    # to 1, the end of [eps, 1]. (Each lies within 2^-24 of a stratum
    # boundary, so the float32 times need not stay below it.)
    strata, fraction = _stratified_positions(torch.tensor([BOUNDARY_OFFSET]), 3)
    assert strata.tolist() == [0, 1, 2]
    assert float(fraction) == 1 - 2**-24
    assert t[0] < t[1] < t[2]
    assert t[2] == 1


def test_low_discrepancy_shifts_an_even_grid_by_one_shared_offset() -> None:
    batch_size = 5
    sampler = UniformTimeSampler(eps=EPS, low_discrepancy=True)
    generator = torch.Generator().manual_seed(4)

    t = sampler.sample(batch_size, device=CPU, generator=generator)

    # One uniform draw, the offset; then the generator continues as if only
    # that draw had been made.
    reference = torch.Generator().manual_seed(4)
    offset = torch.rand(1, generator=reference)
    strata, fraction = _stratified_positions(offset, batch_size)
    u = (strata + fraction) / batch_size
    assert torch.equal(t, (EPS + (1 - EPS) * u).float())
    assert torch.equal(
        torch.rand(4, generator=generator), torch.rand(4, generator=reference)
    )
    # The strata of seeded batches are rotations, too.
    for _ in range(200):
        strata, _ = _stratified_positions(torch.rand(1, generator=reference), 16)
        assert torch.equal((strata - strata[0]) % 16, torch.arange(16))


def test_independent_mode_draws_one_uniform_per_sequence() -> None:
    sampler = UniformTimeSampler(eps=EPS, low_discrepancy=False)

    t = sampler.sample(6, device=CPU, generator=torch.Generator().manual_seed(5))

    u = torch.rand(6, generator=torch.Generator().manual_seed(5))
    assert torch.equal(t, EPS + (1 - EPS) * u)


def test_batch_of_one() -> None:
    sampler = UniformTimeSampler(eps=EPS)

    t = sampler.sample(1, device=CPU, generator=torch.Generator().manual_seed(2))

    u = torch.rand(1, generator=torch.Generator().manual_seed(2))
    assert t.shape == (1,)
    assert torch.equal(t, EPS + (1 - EPS) * u)


@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_reproducible_with_generator(low_discrepancy: bool) -> None:
    sampler = UniformTimeSampler(low_discrepancy=low_discrepancy)

    first = sampler.sample(8, device=CPU, generator=torch.Generator().manual_seed(3))
    second = sampler.sample(8, device=CPU, generator=torch.Generator().manual_seed(3))
    other = sampler.sample(8, device=CPU, generator=torch.Generator().manual_seed(4))

    assert torch.equal(first, second)
    assert not torch.equal(first, other)


@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_without_generator_draws_from_the_global_state(low_discrepancy: bool) -> None:
    sampler = UniformTimeSampler(low_discrepancy=low_discrepancy)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        first = sampler.sample(8, device=CPU)
        torch.manual_seed(7)
        second = sampler.sample(8, device=CPU)

    assert torch.equal(first, second)


@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_returns_times_on_the_requested_device(low_discrepancy: bool) -> None:
    sampler = UniformTimeSampler(low_discrepancy=low_discrepancy)

    t = sampler.sample(4, device=torch.device("meta"))

    assert t.device.type == "meta"
    assert t.shape == (4,)
    assert t.dtype == torch.float32


@pytest.mark.parametrize("eps", [0.0, -0.1, 1.0, 1.5])
def test_rejects_eps_outside_open_unit_interval(eps: float) -> None:
    with pytest.raises(ValueError, match="eps"):
        UniformTimeSampler(eps=eps)


# Strictly between 0 and 1, but 0 and 1 in float32: the times would reach 0.
@pytest.mark.parametrize("eps", [1e-50, 1 - 1e-12])
def test_rejects_eps_whose_float32_rounding_is_zero_or_one(eps: float) -> None:
    with pytest.raises(ValueError, match="rounds to"):
        UniformTimeSampler(eps=eps)


def _inject_rand(monkeypatch: pytest.MonkeyPatch, value: float) -> None:
    """Make every ``torch.rand`` call return ``value`` in its requested shape."""

    def rand(*size: int, **kwargs: object) -> Tensor:
        dtype = kwargs.get("dtype")
        return torch.full(
            size, value, dtype=dtype if isinstance(dtype, torch.dtype) else None
        )

    monkeypatch.setattr(torch, "rand", rand)


@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_position_zero_gives_eps_rounded_to_float32(
    low_discrepancy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # float32(0.7) = 0.699999988...: below eps, which is the documented bound.
    _inject_rand(monkeypatch, 0.0)

    t = UniformTimeSampler(eps=0.7, low_discrepancy=low_discrepancy).sample(
        4, device=CPU
    )

    assert t.tolist()[0] == _float32(0.7)
    assert _float32(0.7) < 0.7
    assert min(t.tolist()) == _float32(0.7)


@pytest.mark.parametrize("eps", [1e-30, EPS, 0.7])
@pytest.mark.parametrize("batch_size", [3, 7, 256])
def test_every_time_is_at_least_eps_rounded_to_float32(
    eps: float, batch_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    sampler = UniformTimeSampler(eps=eps)
    for offset in _float32_offsets(batch_size):
        _inject_rand(monkeypatch, offset)
        strata, fraction = _stratified_positions(
            torch.tensor([offset], dtype=torch.float32), batch_size
        )

        times = sampler.sample(batch_size, device=CPU).tolist()

        # The sequence in stratum 0 has the smallest time; with f = 0 its
        # position is 0, which maps to eps exactly and rounds once.
        first = times[strata.tolist().index(0)]
        assert first == min(times)
        assert first >= _float32(eps)
        if float(fraction) == 0:
            assert first == _float32(eps)
        assert max(times) <= 1


def test_stratified_path_under_a_float64_default_dtype() -> None:
    generator_seed = 6
    expected = UniformTimeSampler().sample(
        5, device=CPU, generator=torch.Generator().manual_seed(generator_seed)
    )
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        # An offset where float64 rounding matters: 3 u_0 is just below 1 in
        # float64 but rounds to 1 there. Drawn as float32 it is another
        # value, whose product is exact; a float64 offset is refused.
        offset = float.fromhex("0x1.5555555555555p-2")
        with pytest.raises(TypeError, match="float32"):
            _stratified_positions(torch.tensor([offset]), 3)
        offset32 = torch.tensor([offset], dtype=torch.float32)
        strata, fraction = _stratified_positions(offset32, 3)
        f = Fraction(float(fraction))
        for i, stratum in enumerate(strata.tolist()):
            assert (stratum + f) / 3 == (Fraction(float(offset32)) + Fraction(i, 3)) % 1

        t = UniformTimeSampler().sample(
            5, device=CPU, generator=torch.Generator().manual_seed(generator_seed)
        )
    finally:
        torch.set_default_dtype(previous)

    # The same float32 draw and the same float32 times as under the default.
    assert t.dtype == torch.float32
    assert torch.equal(t, expected)


def test_rejects_a_stratified_batch_of_2_to_the_29_before_drawing() -> None:
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()

    # Raises before any tensor of that size is made (it would need 4 GiB).
    with pytest.raises(ValueError, match="batch_size"):
        UniformTimeSampler().sample(2**29, device=CPU, generator=generator)

    assert torch.equal(generator.get_state(), state)
