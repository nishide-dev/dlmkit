"""LogitNormalTimeSampler: the distribution, the stratification and the checks."""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.schedules.time_samplers import LogitNormalTimeSampler

EPS = 1e-3


def _cdf(t: Tensor, mean: float, std: float) -> Tensor:
    """``u' = Phi((logit((t - eps) / (1 - eps)) - mean) / std)``, with the ends."""
    t = t.double()
    p = ((t - EPS) / (1 - EPS)).clamp(0, 1)
    inner = torch.special.ndtr((torch.logit(p) - mean) / std)
    inner = torch.where(t <= EPS, 0.0, inner)
    return torch.where(t >= 1, 1.0, inner)


def _ks(t: Tensor, mean: float, std: float) -> float:
    values, _ = torch.sort(t.double())
    n = len(values)
    f = _cdf(values, mean, std)
    i = torch.arange(1, n + 1, dtype=torch.float64)
    return float(torch.maximum(i / n - f, f - (i - 1) / n).max())


@pytest.mark.parametrize(("mean", "std"), [(1.5, 0.8), (-0.7, 1.2)])
def test_independent_draws_follow_the_distribution(mean: float, std: float) -> None:
    n = 100_000
    sampler = LogitNormalTimeSampler(mean, std, eps=EPS, low_discrepancy=False)
    t = sampler.sample(
        n, device=torch.device("cpu"), generator=torch.Generator().manual_seed(0)
    )
    assert t.dtype == torch.float32
    eps32 = float(torch.tensor(EPS, dtype=torch.float32))
    assert float(t.min()) >= eps32 and float(t.max()) <= 1.0
    # Kolmogorov's upper 1e-3 point for independent draws.
    bound = 1.949 / math.sqrt(n)
    assert _ks(t, mean, std) <= bound
    # Negative controls: a shifted mean, and the reversed map t -> 1 - t.
    assert _ks(t, mean + 0.1, std) > bound
    assert _ks(1 - t, mean, std) > bound


def _one_to_one(t: Tensor, mean: float, std: float) -> bool:
    """Every point has a stratum within its float32 rounding allowance, one each."""
    batch = len(t)
    u = _cdf(t, mean, std)
    # du'/dt times half a float32 ulp of t bounds the move of u' by the rounding.
    tt = t.double().clamp(EPS * 1.0001, 1 - 1e-12)
    p = (tt - EPS) / (1 - EPS)
    z = (torch.logit(p) - mean) / std
    density = (
        torch.exp(-0.5 * z * z)
        / math.sqrt(2 * math.pi)
        / std
        / (p * (1 - p) * (1 - EPS))
    )
    ulp = torch.nextafter(t, torch.tensor(2.0)).double() - t.double()
    allowance = density * ulp + 1e-12
    low = ((u - allowance) * batch).floor().clamp(0, batch - 1).long()
    high = ((u + allowance) * batch).floor().clamp(0, batch - 1).long()
    order = torch.argsort(u)
    taken = torch.zeros(batch, dtype=torch.bool)
    for i in order.tolist():
        for k in range(int(low[i]), int(high[i]) + 1):
            if not taken[k]:
                taken[k] = True
                break
        else:
            return False
    return bool(taken.all())


@pytest.mark.parametrize(("mean", "std"), [(1.5, 0.8), (-0.7, 1.2)])
def test_stratified_batches_cover_the_strata_once(mean: float, std: float) -> None:
    sampler = LogitNormalTimeSampler(mean, std, eps=EPS)
    generator = torch.Generator().manual_seed(0)
    for _ in range(400):
        t = sampler.sample(256, device=torch.device("cpu"), generator=generator)
        assert _one_to_one(t, mean, std)
    # The reversed map does not.
    t = sampler.sample(256, device=torch.device("cpu"), generator=generator)
    assert not _one_to_one(1 - t + EPS, mean, std)


def test_reproducible_with_a_generator() -> None:
    sampler = LogitNormalTimeSampler(1.5, 0.8)
    a = sampler.sample(
        64, device=torch.device("cpu"), generator=torch.Generator().manual_seed(4)
    )
    b = sampler.sample(
        64, device=torch.device("cpu"), generator=torch.Generator().manual_seed(4)
    )
    c = sampler.sample(
        64, device=torch.device("cpu"), generator=torch.Generator().manual_seed(5)
    )
    assert torch.equal(a, b) and not torch.equal(a, c)


@pytest.mark.parametrize(
    ("mean", "std", "eps"),
    [
        (0.0, 0.0, EPS),
        (0.0, -1.0, EPS),
        (0.0, math.inf, EPS),
        (math.nan, 1.0, EPS),
        (math.inf, 1.0, EPS),
        (0.0, 1.0, 0.0),
        (0.0, 1.0, 1.0),
        (0.0, 1.0, 1e-50),
    ],
)
def test_constructor_checks(mean: float, std: float, eps: float) -> None:
    with pytest.raises(ValueError):
        LogitNormalTimeSampler(mean, std, eps)
