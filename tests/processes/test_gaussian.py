"""Tests for the Gaussian diffusion forward process."""

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.schedules.gaussian import (
    CosineGaussianSchedule,
    GaussianSchedule,
    LinearGaussianSchedule,
)

# Standard normal tolerances: a sample mean of N draws has std 1 / sqrt(N) and a
# sample variance has std sqrt(2 / N); Z standard deviations make a seeded test
# robust to any change of seed (P(|z| > 6) ~ 2e-9).
Z = 6.0


def _process() -> GaussianDiffusion:
    return GaussianDiffusion(schedule=CosineGaussianSchedule())


def test_corrupt_mean_and_variance_match_schedule() -> None:
    times = [0.1, 0.5, 0.9]
    batch, length, dim = len(times), 64, 512
    n = length * dim  # draws per sequence
    x0 = torch.randn(batch, length, dim, generator=torch.Generator().manual_seed(0))
    t = torch.tensor(times)

    out = _process().corrupt(x0, t, generator=torch.Generator().manual_seed(1))

    xt = out.state.x
    assert xt.shape == x0.shape
    torch.testing.assert_close(out.state.t, t)
    for i, time in enumerate(times):
        alpha = math.cos(math.pi * time / 2)
        sigma = math.sin(math.pi * time / 2)
        residual = (xt[i] - alpha * x0[i]).double()
        # mean of the residual: sigma * N(0, 1) mean, std sigma / sqrt(n)
        assert abs(residual.mean().item()) < Z * sigma / math.sqrt(n)
        # variance of the residual: sigma^2 * (1 +- Z sqrt(2 / n))
        variance = residual.var().item()
        assert abs(variance / sigma**2 - 1) < Z * math.sqrt(2 / n)


def test_corrupt_limits() -> None:
    generator = torch.Generator().manual_seed(0)
    x0 = torch.randn(2, 5, 8, generator=generator)
    other_x0 = torch.randn(2, 5, 8, generator=generator)
    process = _process()

    at_data = process.corrupt(
        x0, torch.zeros(2), generator=torch.Generator().manual_seed(1)
    )
    at_noise = process.corrupt(
        x0, torch.ones(2), generator=torch.Generator().manual_seed(1)
    )
    other_at_noise = process.corrupt(
        other_x0, torch.ones(2), generator=torch.Generator().manual_seed(1)
    )

    # t = 0 is the data, exactly.
    torch.testing.assert_close(at_data.state.x, x0, rtol=0, atol=0)
    # t = 1 is pure noise: the returned noise, independent of x0.
    assert at_noise.noise is not None
    torch.testing.assert_close(at_noise.state.x, at_noise.noise, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        at_noise.state.x, other_at_noise.state.x, rtol=0, atol=1e-6
    )


def test_corrupt_keeps_padding_and_carries_mask() -> None:
    x0 = torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(0))
    attention_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]).bool()

    out = _process().corrupt(
        x0,
        torch.full((2,), 0.5),
        attention_mask=attention_mask,
        generator=torch.Generator().manual_seed(1),
    )

    assert out.state.attention_mask is attention_mask
    torch.testing.assert_close(out.state.x[0, 2:], x0[0, 2:], rtol=0, atol=0)
    assert not torch.allclose(out.state.x[1], x0[1])


def test_corrupt_noise_is_zero_at_padding() -> None:
    # At valid positions x_t = alpha x0 + sigma noise; at padding positions
    # x_t = x0 and the returned noise is zero, since no noise was applied there.
    x0 = torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(0))
    attention_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]).bool()
    t = torch.tensor([0.3, 0.7])
    process = _process()

    out = process.corrupt(
        x0, t, attention_mask=attention_mask, generator=torch.Generator().manual_seed(1)
    )

    assert out.noise is not None
    alpha = process.schedule.alpha(t)[:, None, None]
    sigma = process.schedule.sigma(t)[:, None, None]
    valid = attention_mask.unsqueeze(-1).expand_as(x0)
    torch.testing.assert_close(
        out.state.x[valid], (alpha * x0 + sigma * out.noise)[valid]
    )
    torch.testing.assert_close(out.noise[~valid], torch.zeros(6), rtol=0, atol=0)
    assert bool((out.noise[valid] != 0).all())


def test_sample_prior_is_standard_normal() -> None:
    shape = (4, 64, 256)
    n = math.prod(shape)

    x = _process().sample_prior(
        shape, device=torch.device("cpu"), generator=torch.Generator().manual_seed(0)
    )

    assert x.shape == shape
    assert x.dtype == torch.float32
    assert abs(x.double().mean().item()) < Z / math.sqrt(n)
    assert abs(x.double().var().item() - 1) < Z * math.sqrt(2 / n)
    again = _process().sample_prior(
        shape, device=torch.device("cpu"), generator=torch.Generator().manual_seed(0)
    )
    torch.testing.assert_close(x, again, rtol=0, atol=0)


def _next_draws(generator: torch.Generator) -> Tensor:
    """The next uniform and normal draws: they differ if a call drew more or less."""
    return torch.cat(
        [torch.rand(4, generator=generator), torch.randn(3, generator=generator)]
    )


@pytest.mark.parametrize(
    "schedule",
    [CosineGaussianSchedule(), LinearGaussianSchedule()],
    ids=["cosine", "linear"],
)
def test_sample_prior_of_built_in_schedules_is_bit_identical_to_standard_normal(
    schedule: GaussianSchedule,
) -> None:
    # sigma(1) is exactly 1 for both, so the prior is the standard normal draw
    # itself: the same generator calls, dtype, order and bits.
    shape = (3, 17, 5)
    generator = torch.Generator().manual_seed(4)
    x = GaussianDiffusion(schedule).sample_prior(
        shape, device=torch.device("cpu"), generator=generator
    )
    reference_generator = torch.Generator().manual_seed(4)
    reference = torch.randn(shape, generator=reference_generator)

    assert x.dtype == torch.float32
    assert torch.equal(x.view(torch.int32), reference.view(torch.int32))
    assert torch.equal(_next_draws(generator), _next_draws(reference_generator))


def test_sample_prior_without_generator_uses_the_global_generator() -> None:
    process = GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))
    torch.manual_seed(9)
    x = process.sample_prior((2, 3, 4), device=torch.device("cpu"))
    torch.manual_seed(9)
    assert torch.equal(x, 2.0 * torch.randn(2, 3, 4))


def test_sample_prior_with_noise_scale_two_has_variance_four() -> None:
    shape = (4, 64, 256)
    n = math.prod(shape)
    scale = 2.0

    x = GaussianDiffusion(LinearGaussianSchedule(noise_scale=scale)).sample_prior(
        shape, device=torch.device("cpu"), generator=torch.Generator().manual_seed(0)
    )

    assert x.shape == shape and x.dtype == torch.float32
    # c N(0, 1), n = 65,536 draws: the sample mean has std c / sqrt(n); the
    # unbiased sample variance divided by c^2 has std sqrt(2 / (n - 1)).
    assert n == 65_536
    assert abs(x.double().mean().item()) < Z * scale / math.sqrt(n)
    assert abs(x.double().var().item() / scale**2 - 1) < Z * math.sqrt(2 / (n - 1))


def test_sample_prior_with_noise_scale_is_reproducible() -> None:
    process = GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))

    def draw(seed: int) -> Tensor:
        return process.sample_prior(
            (2, 8, 3),
            device=torch.device("cpu"),
            generator=torch.Generator().manual_seed(seed),
        )

    assert torch.equal(draw(1), draw(1))
    assert not torch.equal(draw(1), draw(2))
    # Scaling by 2 is exact: the draw is the standard normal one, doubled.
    assert torch.equal(
        draw(1), 2.0 * torch.randn(2, 8, 3, generator=torch.Generator().manual_seed(1))
    )


class _HalfAtTheEnd(GaussianSchedule):
    """A user-defined schedule with ``sigma(1) = 0.5`` and ``alpha(1) = 0``."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t

    def sigma(self, t: Tensor) -> Tensor:
        return 0.5 * t


def test_sample_prior_of_a_custom_schedule_is_scaled_by_its_sigma_at_one() -> None:
    # The prior is the law of x_1 = sigma(1) noise, not the standard normal.
    shape = (2, 6, 3)
    x = GaussianDiffusion(_HalfAtTheEnd()).sample_prior(
        shape, device=torch.device("cpu"), generator=torch.Generator().manual_seed(3)
    )
    reference = torch.randn(shape, generator=torch.Generator().manual_seed(3))
    assert x.dtype == torch.float32
    assert torch.equal(x, 0.5 * reference)
    corrupted = GaussianDiffusion(_HalfAtTheEnd()).corrupt(
        torch.zeros(shape), torch.ones(2), generator=torch.Generator().manual_seed(3)
    )
    assert torch.equal(corrupted.state.x, x)


class _Float64Sigma(GaussianSchedule):
    """A user-defined schedule whose values come back in float64."""

    def alpha(self, t: Tensor) -> Tensor:
        return (1 - t).double()

    def sigma(self, t: Tensor) -> Tensor:
        return (3 * t).double()


def test_sample_prior_keeps_the_dtype_of_the_draw_whatever_the_schedule_dtype() -> None:
    x = GaussianDiffusion(_Float64Sigma()).sample_prior(
        (2, 3, 4),
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(0),
    )
    assert x.dtype == torch.float32
    reference = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0))
    assert torch.equal(x, 3 * reference)


@pytest.mark.parametrize(
    "make",
    [
        CosineGaussianSchedule,
        LinearGaussianSchedule,
        lambda: LinearGaussianSchedule(noise_scale=2.0),
    ],
    ids=["cosine", "linear", "linear-2"],
)
def test_sample_prior_follows_the_default_dtype_as_before(
    make: Callable[[], GaussianSchedule],
) -> None:
    # The draw is the same call as before, so it follows the global default
    # dtype as it always did; the scale is cast to the dtype of the draw.
    schedule = make()
    shape = (2, 9, 3)
    scale = float(schedule.sigma(torch.ones(1, dtype=torch.float64))[0])
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        x = GaussianDiffusion(schedule).sample_prior(
            shape,
            device=torch.device("cpu"),
            generator=torch.Generator().manual_seed(6),
        )
        reference = torch.randn(shape, generator=torch.Generator().manual_seed(6))
    finally:
        torch.set_default_dtype(previous)
    assert x.dtype == reference.dtype == torch.float64
    assert torch.equal(x.view(torch.int64), (reference * scale).view(torch.int64))


class _Batched(GaussianSchedule):
    """A user-defined schedule that reads the batch dimension of ``t``, as a
    schedule evaluated only on ``[B]`` times may."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[int, ...]] = []

    def alpha(self, t: Tensor) -> Tensor:
        return t.new_zeros(t.shape[0]) + (1 - t)

    def sigma(self, t: Tensor) -> Tensor:
        self.seen.append(tuple(t.shape))
        return t.new_full((t.shape[0],), 0.5) * t


def test_sample_prior_evaluates_the_schedule_on_a_one_element_time_vector() -> None:
    schedule = _Batched()
    x = GaussianDiffusion(schedule).sample_prior(
        (2, 4, 3),
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(2),
    )
    assert schedule.seen == [(1,)]
    reference = torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(2))
    assert torch.equal(x, 0.5 * reference)


@pytest.mark.parametrize("dtype", [torch.long, torch.int32, torch.uint8, torch.float32])
def test_corrupt_rejects_attention_mask_that_is_not_bool(dtype: torch.dtype) -> None:
    attention_mask = torch.ones(2, 4, dtype=dtype)

    with pytest.raises(
        TypeError, match=rf"attention_mask must be torch.bool, got {dtype}"
    ):
        _process().corrupt(
            torch.zeros(2, 4, 3), torch.full((2,), 0.5), attention_mask=attention_mask
        )


def test_corrupt_with_bool_attention_mask_draws_as_without_it() -> None:
    # The check consumes no random numbers: valid positions get the same draws
    # as without a mask, and padding keeps x0 with zero noise.
    x0 = torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(0))
    t = torch.tensor([0.3, 0.7])
    attention_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]).bool()
    process = _process()

    masked = process.corrupt(
        x0, t, attention_mask=attention_mask, generator=torch.Generator().manual_seed(1)
    )
    unmasked = process.corrupt(x0, t, generator=torch.Generator().manual_seed(1))

    valid = attention_mask.unsqueeze(-1)
    assert masked.noise is not None and unmasked.noise is not None
    assert torch.equal(masked.state.x, torch.where(valid, unmasked.state.x, x0))
    assert torch.equal(masked.noise, torch.where(valid, unmasked.noise, 0.0))


def test_rejected_attention_mask_draws_no_random_number() -> None:
    # The mask is checked before any draw: the generator's state is untouched.
    attention_mask = torch.ones(2, 4).long()
    generator = torch.Generator().manual_seed(5)

    with pytest.raises(TypeError, match="attention_mask"):
        _process().corrupt(
            torch.zeros(2, 4, 3),
            torch.full((2,), 0.5),
            attention_mask=attention_mask,
            generator=generator,
        )

    expected = torch.rand(8, generator=torch.Generator().manual_seed(5))
    assert torch.equal(torch.rand(8, generator=generator), expected)
