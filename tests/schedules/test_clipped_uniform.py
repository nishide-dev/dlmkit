"""The clipped uniform time sampler of block diffusion (Arriola et al., 2025,
Sec. 5.2): times uniform on ``[low, high]``, stratified like
``UniformTimeSampler``."""

import pytest
import torch

from dlmkit.registry import from_config, to_config
from dlmkit.schedules import ClippedUniformTimeSampler, UniformTimeSampler

SIZES = [1, 7, 64]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    "options",
    [
        {"low_discrepancy": True, "independent_strata": True},
        {"low_discrepancy": True, "independent_strata": False},
        {"low_discrepancy": False, "independent_strata": False},
    ],
)
@pytest.mark.parametrize("eps", [1e-3, 0.25])
def test_the_full_range_is_the_uniform_sampler_bit_for_bit(
    size: int, options: dict[str, bool], eps: float
) -> None:
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    clipped = ClippedUniformTimeSampler(eps, 1.0, **options).sample(
        size, device=torch.device("cpu"), generator=g1
    )
    uniform = UniformTimeSampler(eps, **options).sample(
        size, device=torch.device("cpu"), generator=g2
    )
    assert clipped.dtype == uniform.dtype == torch.float32
    assert torch.equal(clipped, uniform)
    assert torch.equal(g1.get_state(), g2.get_state())


@pytest.mark.parametrize("independent_strata", [True, False])
def test_times_lie_in_the_range_and_cover_it(independent_strata: bool) -> None:
    sampler = ClippedUniformTimeSampler(0.3, 0.8, independent_strata=independent_strata)
    t = sampler.sample(1000, device=torch.device("cpu"), generator=torch.Generator())
    assert float(t.min()) >= 0.3 - 1e-7 and float(t.max()) <= 0.8 + 1e-7
    # Stratified: one time in each of the 1000 strata of [0.3, 0.8].
    strata = ((t.double() - 0.3) / 0.5 * 1000).floor().clamp(0, 999)
    assert strata.unique().numel() >= 990


def test_a_point_range_gives_that_time() -> None:
    t = ClippedUniformTimeSampler(1.0, 1.0).sample(
        5, device=torch.device("cpu"), generator=torch.Generator()
    )
    assert torch.equal(t, torch.ones(5))


@pytest.mark.parametrize(
    ("low", "high"), [(0.0, 1.0), (0.5, 0.4), (0.2, 1.1), (-0.1, 0.5), (1e-50, 0.5)]
)
def test_a_range_outside_zero_one_is_refused(low: float, high: float) -> None:
    with pytest.raises(ValueError, match="low"):
        ClippedUniformTimeSampler(low, high)


def test_independent_strata_need_low_discrepancy() -> None:
    with pytest.raises(ValueError, match="independent_strata"):
        ClippedUniformTimeSampler(0.1, 0.9, low_discrepancy=False)


def test_it_is_a_registered_time_sampler() -> None:
    sampler = ClippedUniformTimeSampler(0.45, 0.95)
    config = to_config(sampler)
    assert config == {
        "type": "clipped_uniform",
        "low": 0.45,
        "high": 0.95,
        "low_discrepancy": True,
        "independent_strata": True,
    }
    rebuilt = from_config(config)
    assert (
        isinstance(rebuilt, ClippedUniformTimeSampler) and to_config(rebuilt) == config
    )
