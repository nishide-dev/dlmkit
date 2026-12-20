"""FLUNG's backtrack before each sampling step (Abdessaied et al., 2026,
"Towards Training Your Language Flow Model from Scratch", Appendix D, eq. 21).

The marginal check draws states of the path ``x_t = (1 - t) x_0 + c t noise``
at fixed ``x_0``, backtracks them and standardises the result with the
path's law at ``t_s``: ``r = (x_ts - (1 - t_s) x_0) / (c t_s)``. If the law is
the path's, ``r`` is standard normal. With ``N`` independent values, the
sample mean has standard error ``1 / sqrt(N)`` and the sample variance
``sqrt(2 / N)`` (the variance of a normal sample's variance is ``2 / N`` for
unit variance, to leading order); the tolerances are five of them.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.gaussian import elf_renoise, elf_renoise_time, flung_backtrack

F64 = torch.float64
SAMPLES = 400_000
MEAN_TOLERANCE = 5 / math.sqrt(SAMPLES)
VARIANCE_TOLERANCE = 5 * math.sqrt(2 / SAMPLES)


def test_the_backtrack_on_hand_values() -> None:
    # t = 0.5, alpha = 0.5: t_s = 0.75 and t_s^2 - alpha^2 t^2 = 0.5.
    xt = torch.full((1, 1, 1), 2.0, dtype=F64)
    noise = torch.full((1, 1, 1), 1.0, dtype=F64)
    out = flung_backtrack(
        xt, noise, torch.tensor([0.5], dtype=F64), torch.tensor([0.5], dtype=F64), 1.0
    )
    torch.testing.assert_close(
        out, torch.full_like(xt, 1.0 + math.sqrt(0.5)), rtol=0, atol=1e-15
    )
    # The noise scale multiplies the added noise only.
    scaled = flung_backtrack(
        xt, noise, torch.tensor([0.5], dtype=F64), torch.tensor([0.5], dtype=F64), 2.0
    )
    torch.testing.assert_close(
        scaled, torch.full_like(xt, 1.0 + 2 * math.sqrt(0.5)), rtol=0, atol=1e-15
    )


def test_the_ends_of_the_share_are_exact() -> None:
    generator = torch.Generator().manual_seed(0)
    xt = torch.randn(2, 3, 4, generator=generator)
    noise = torch.randn(2, 3, 4, generator=generator)
    t = torch.tensor([0.3, 0.9])
    kept = flung_backtrack(xt, noise, torch.ones(2), t, 2.0)
    assert torch.equal(kept, xt)
    fresh = flung_backtrack(xt, noise, torch.zeros(2), t, 2.0)
    assert torch.equal(fresh, 2.0 * noise)


def _standardised(
    backtrack, t: float, t_next: float, gamma: float, scale: float, seed: int
) -> tuple[Tensor, float, float]:
    """``r`` for ``SAMPLES`` values, and ``alpha`` and ``t_s``."""
    generator = torch.Generator().manual_seed(seed)
    x0 = torch.randn(1, SAMPLES, 1, generator=generator, dtype=F64)
    time = torch.tensor([t], dtype=F64)
    alpha, t_back = elf_renoise_time(time, torch.tensor([t_next], dtype=F64), gamma)
    path = torch.randn(x0.shape, generator=generator, dtype=F64)
    xt = (1 - t) * x0 + scale * t * path
    noise = torch.randn(x0.shape, generator=generator, dtype=F64)
    out = backtrack(xt, noise, alpha, time, scale)
    s = float(t_back[0])
    return (out - (1 - s) * x0) / (scale * s), float(alpha[0]), s


def _flung(xt: Tensor, noise: Tensor, alpha: Tensor, t: Tensor, c: float) -> Tensor:
    return flung_backtrack(xt, noise, alpha, t, c)


def _linear_mixing(
    xt: Tensor, noise: Tensor, alpha: Tensor, t: Tensor, c: float
) -> Tensor:
    # The naive noise scale c (1 - alpha) = c (t_s - alpha t): ELF's re-noising.
    return elf_renoise(xt, noise, alpha, c)


@pytest.mark.parametrize(
    ("t", "t_next", "gamma", "scale"),
    [(0.5, 0.4, 5.0, 1.0), (0.2, 0.15, 3.0, 1.0), (0.8, 0.7, 4.0, 2.0)],
)
def test_the_backtrack_keeps_the_marginal_of_the_path(
    t: float, t_next: float, gamma: float, scale: float
) -> None:
    r, alpha, _ = _standardised(_flung, t, t_next, gamma, scale, seed=1)
    assert 0 < alpha < 1  # a step that does add noise
    assert abs(float(r.mean())) < MEAN_TOLERANCE
    assert abs(float(r.var()) - 1) < VARIANCE_TOLERANCE


@pytest.mark.parametrize(
    ("t", "t_next", "gamma", "scale"),
    [(0.5, 0.4, 5.0, 1.0), (0.2, 0.15, 3.0, 1.0), (0.8, 0.7, 4.0, 2.0)],
)
def test_linear_mixing_of_the_noise_fails_the_same_check(
    t: float, t_next: float, gamma: float, scale: float
) -> None:
    # The negative control: the check can fail. Its variance is (alpha^2 t^2
    # + (1 - alpha)^2) / t_s^2, below 1 whenever 0 < alpha < 1.
    r, alpha, s = _standardised(_linear_mixing, t, t_next, gamma, scale, seed=1)
    expected = (alpha**2 * t**2 + (1 - alpha) ** 2) / s**2
    assert 1 - expected > 10 * VARIANCE_TOLERANCE
    assert abs(float(r.var()) - 1) > VARIANCE_TOLERANCE
    assert abs(float(r.var()) - expected) < 5 * expected * math.sqrt(2 / SAMPLES)


def test_the_backtrack_checks() -> None:
    xt = torch.zeros(2, 3, 4)
    one, half = torch.ones(2), torch.full((2,), 0.5)
    with pytest.raises(ValueError, match="noise_scale must be positive"):
        flung_backtrack(xt, xt, one, half, 0.0)
    with pytest.raises(ValueError, match="alpha must be in"):
        flung_backtrack(xt, xt, torch.tensor([1.5, 0.5]), half, 1.0)
    with pytest.raises(ValueError, match="t must be in"):
        flung_backtrack(xt, xt, one, torch.tensor([0.5, -0.1]), 1.0)
    with pytest.raises(ValueError, match="same shape"):
        flung_backtrack(xt, torch.zeros(2, 3, 5), one, half, 1.0)
    with pytest.raises(TypeError, match="real number"):
        flung_backtrack(xt, xt, one, half, "1")  # ty: ignore[invalid-argument-type] - the test passes an invalid type on purpose
