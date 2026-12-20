"""LogitNormalMixtureTimeSampler: FLUNG's time distribution (equation (11)).

A logit-normal body mixed with a uniform tail at the noisy end and one at the
clean end, mapped onto ``[eps, 1]`` like ``LogitNormalTimeSampler``.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.gaussian import decodability_boundary
from dlmkit.registry import from_config, to_config
from dlmkit.schedules import LogitNormalMixtureTimeSampler, LogitNormalTimeSampler

EPS = 1e-3
CPU = torch.device("cpu")


def _cdf(t: Tensor, sampler: LogitNormalMixtureTimeSampler) -> Tensor:
    """The distribution function of the mixture mapped onto ``[eps, 1]``."""
    t = t.double()
    p = ((t - sampler.eps) / (1 - sampler.eps)).clamp(0, 1)
    body = torch.special.ndtr((torch.logit(p) - sampler.mean) / sampler.std)
    clean = (p / sampler.clean_tail_end).clamp(0, 1)
    start = sampler.noisy_tail_start
    noisy = ((p - start) / (1 - start)).clamp(0, 1)
    low, high = sampler.clean_tail_weight, sampler.noisy_tail_weight
    return low * clean + (1 - low - high) * body + high * noisy


def _ks(t: Tensor, sampler: LogitNormalMixtureTimeSampler) -> float:
    values, _ = torch.sort(t.double())
    n = len(values)
    f = _cdf(values, sampler)
    i = torch.arange(1, n + 1, dtype=torch.float64)
    return float(torch.maximum(i / n - f, f - (i - 1) / n).max())


def _draw(sampler: object, n: int, seed: int) -> Tensor:
    assert isinstance(sampler, (LogitNormalMixtureTimeSampler, LogitNormalTimeSampler))
    return sampler.sample(n, device=CPU, generator=torch.Generator().manual_seed(seed))


def test_the_defaults_are_the_papers() -> None:
    sampler = LogitNormalMixtureTimeSampler(mean=-1.0)
    assert sampler.std == 0.4
    assert sampler.noisy_tail_weight == 0.05
    assert sampler.noisy_tail_start == 0.55
    assert sampler.clean_tail_weight == 0.05
    assert sampler.clean_tail_end == 0.2
    assert sampler.eps == EPS
    assert sampler.low_discrepancy is True


def test_the_mean_is_required() -> None:
    with pytest.raises(TypeError):
        LogitNormalMixtureTimeSampler()  # ty: ignore[missing-argument] - the missing argument is what is tested


def _ks_bound(n: int, alpha: float = 1e-3) -> float:
    """Kolmogorov's upper ``alpha`` point for ``n`` independent draws."""
    return math.sqrt(-0.5 * math.log(alpha / 2)) / math.sqrt(n)


def test_the_tails_are_not_interchangeable() -> None:
    # The body unchanged and the tails' weights exchanged: the draws of the
    # sampler with more weight at the noisy end are rejected against the one
    # with more weight at the clean end.
    n = 100_000
    noisy = LogitNormalMixtureTimeSampler(
        -1.4, noisy_tail_weight=0.15, clean_tail_weight=0.05, low_discrepancy=False
    )
    clean = LogitNormalMixtureTimeSampler(
        -1.4, noisy_tail_weight=0.05, clean_tail_weight=0.15, low_discrepancy=False
    )
    bound = _ks_bound(n)
    t = _draw(noisy, n, seed=5)
    assert _ks(t, noisy) <= bound
    assert _ks(t, clean) > bound


@pytest.mark.parametrize(
    "options",
    [
        {"mean": -1.4},
        {"mean": 0.5, "std": 1.0, "noisy_tail_weight": 0.2, "clean_tail_weight": 0.1},
        {"mean": -2.0, "noisy_tail_start": 0.3, "clean_tail_end": 0.6},
    ],
)
def test_independent_draws_follow_the_mixture(options: dict[str, float]) -> None:
    n = 100_000
    sampler = LogitNormalMixtureTimeSampler(**options, low_discrepancy=False)
    t = _draw(sampler, n, seed=0)
    assert t.dtype == torch.float32
    eps32 = float(torch.tensor(EPS, dtype=torch.float32))
    assert float(t.min()) >= eps32 and float(t.max()) <= 1.0
    bound = _ks_bound(n)
    assert _ks(t, sampler) <= bound
    # Negative control: the same body without tails.
    no_tails = LogitNormalMixtureTimeSampler(
        sampler.mean, sampler.std, noisy_tail_weight=0.0, clean_tail_weight=0.0
    )
    assert _ks(t, no_tails) > bound


def test_about_one_percent_lies_above_nine_tenths_with_the_body_at_the_boundary() -> (
    None
):
    # FLUNG's appendix on evaluation: its schedule "puts about 1% of the blocks
    # above t = 0.9", with c = 1.2 at V = 151,936, D = 768. With the body
    # centred at the boundary, almost all of that mass is the noisy tail's
    # 0.05 * 0.1 / 0.45; with t = 1 taken as data it would be far larger.
    boundary = decodability_boundary(1.2, 151_936, 768)
    sampler = LogitNormalMixtureTimeSampler(mean=math.log(boundary / (1 - boundary)))
    expected = 1 - float(_cdf(torch.tensor([0.9]), sampler))
    assert 0.010 < expected < 0.012
    n = 200_000
    t = _draw(
        LogitNormalMixtureTimeSampler(sampler.mean, low_discrepancy=False), n, seed=1
    )
    share = float((t > 0.9).double().mean())
    # Five binomial standard errors.
    assert abs(share - expected) <= 5 * math.sqrt(expected * (1 - expected) / n)


@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_without_tails_it_is_the_logit_normal_sampler(low_discrepancy: bool) -> None:
    mixture = LogitNormalMixtureTimeSampler(
        0.3,
        0.9,
        noisy_tail_weight=0.0,
        clean_tail_weight=0.0,
        low_discrepancy=low_discrepancy,
    )
    plain = LogitNormalTimeSampler(0.3, 0.9, low_discrepancy=low_discrepancy)
    assert torch.equal(_draw(mixture, 257, seed=3), _draw(plain, 257, seed=3))


def _segments(t: Tensor, sampler: LogitNormalMixtureTimeSampler) -> tuple[int, int]:
    """With the body pushed to ``eps``, the counts of the two tails' draws."""
    eps32 = float(torch.tensor(sampler.eps, dtype=torch.float32))
    start = sampler.eps + (1 - sampler.eps) * sampler.noisy_tail_start
    noisy = int((t >= start).sum())
    clean = int(((t > eps32) & (t < start)).sum())
    return clean, noisy


def test_a_stratified_batch_draws_each_part_in_proportion() -> None:
    # A body mean of -30 puts every body draw at eps (in float32), so the
    # draws of the tails can be counted. Stratified by one shared offset, a
    # batch of B has floor or ceil of B times each weight in each part.
    batch = 100
    weights = (0.13, 0.071)
    sampler = LogitNormalMixtureTimeSampler(
        -30.0, 0.4, noisy_tail_weight=weights[0], clean_tail_weight=weights[1]
    )
    generator = torch.Generator().manual_seed(0)
    for _ in range(400):
        t = sampler.sample(batch, device=CPU, generator=generator)
        clean, noisy = _segments(t, sampler)
        assert clean in (7, 8)
        assert noisy == 13
    # Independent draws do not.
    independent = LogitNormalMixtureTimeSampler(
        -30.0,
        0.4,
        noisy_tail_weight=weights[0],
        clean_tail_weight=weights[1],
        low_discrepancy=False,
    )
    counts = {
        _segments(independent.sample(batch, device=CPU, generator=generator), sampler)
        for _ in range(400)
    }
    assert any(clean not in (7, 8) or noisy != 13 for clean, noisy in counts)


def test_a_stratified_batch_puts_one_tail_draw_in_each_stratum() -> None:
    # The clean tail maps u in [0, w) linearly onto [0, end): its stratified
    # draws u_i = (k_i + f) / B share the fraction f.
    batch = 64
    sampler = LogitNormalMixtureTimeSampler(-30.0, 0.4, clean_tail_weight=0.25)
    generator = torch.Generator().manual_seed(1)
    for _ in range(100):
        t = sampler.sample(batch, device=CPU, generator=generator).double()
        eps32 = float(torch.tensor(EPS, dtype=torch.float32))
        clean = t[(t > eps32) & (t < 0.5)]
        u = (clean - EPS) / (1 - EPS) / sampler.clean_tail_end * 0.25
        scaled = u * batch
        strata = scaled.floor()
        assert len(set(strata.tolist())) == len(strata) == 16
        fraction = scaled - strata
        assert float(fraction.max() - fraction.min()) < 1e-3


def test_reproducible_with_a_generator() -> None:
    sampler = LogitNormalMixtureTimeSampler(-1.4)
    a, b, c = (_draw(sampler, 64, seed) for seed in (4, 4, 5))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_saved_and_read_back_through_the_registry() -> None:
    sampler = LogitNormalMixtureTimeSampler(
        -1.4, 0.5, noisy_tail_weight=0.1, clean_tail_end=0.3, low_discrepancy=False
    )
    config = to_config(sampler)
    assert config["type"] == "logit_normal_mixture"
    back = from_config(config)
    assert isinstance(back, LogitNormalMixtureTimeSampler)
    assert torch.equal(_draw(sampler, 32, seed=2), _draw(back, 32, seed=2))


@pytest.mark.parametrize(
    "options",
    [
        {"mean": math.nan},
        {"mean": math.inf},
        {"std": 0.0},
        {"std": -1.0},
        {"std": math.inf},
        {"noisy_tail_weight": -0.1},
        {"clean_tail_weight": math.nan},
        {"noisy_tail_weight": 0.5, "clean_tail_weight": 0.5},
        {"noisy_tail_weight": 0.7, "clean_tail_weight": 0.4},
        {"noisy_tail_start": -0.1},
        {"noisy_tail_start": 1.0},
        {"noisy_tail_start": math.nan},
        {"clean_tail_end": 0.0},
        {"clean_tail_end": 1.1},
        {"clean_tail_end": math.nan},
        {"eps": 0.0},
        {"eps": 1.0},
        {"eps": 1e-50},
    ],
)
def test_constructor_checks(options: dict[str, float]) -> None:
    arguments = {"mean": -1.0, **options}
    with pytest.raises(ValueError):
        LogitNormalMixtureTimeSampler(**arguments)  # ty: ignore[invalid-argument-type] - arguments are keyword arguments of the sampler
