"""Every function of ``dlmkit.functional`` and every schedule method that takes
a time or a coefficient of time either handles a time per position correctly
or refuses it before computing, for B = 1, B = L and B != L.

Handled: the corruption functions (one value per row or per position) and
the elementwise functions of time (any shape, elementwise). Refused: the
reverse steps and posteriors, which take one value per row.
"""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.functional import gaussian, interpolating, masked, remasking, uniform
from dlmkit.schedules import (
    CosineGaussianSchedule,
    LinearGaussianSchedule,
    LogLinearInterpolatingSchedule,
)

V, MASK = 6, 5
# (B, L): one row; as many rows as positions; more rows than positions.
SHAPES = [(1, 4), (4, 4), (3, 5)]


def _times(batch: int, length: int, seed: int = 0) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(batch, length, generator=g) * 0.8 + 0.1


def _tokens(batch: int, length: int) -> Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, MASK, (batch, length), generator=g)


# --- handled: one value per row or per position ---------------------------------


@pytest.mark.parametrize(("batch", "length"), SHAPES)
def test_the_corruption_functions_corrupt_each_position_at_its_value(
    batch: int, length: int
) -> None:
    x0 = _tokens(batch, length)
    keep = _times(batch, length)
    for function, other in ((masked.mask_tokens, MASK), (uniform.resample_tokens, V)):
        g1, g2 = torch.Generator().manual_seed(2), torch.Generator().manual_seed(2)
        out = function(x0, keep, other, generator=g1)
        assert out.shape == (batch, length)
        u = torch.rand(x0.shape, generator=g2)
        assert torch.equal(out == x0, (u < keep) | (out == x0))
        assert bool((out[u < keep] == x0[u < keep]).all())
    latents = torch.randn(batch, length, 3, generator=torch.Generator().manual_seed(3))
    sigma = (1 - keep**2).sqrt()
    g1, g2 = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
    xt, noise = gaussian.gaussian_corrupt(latents, keep, sigma, generator=g1)
    assert xt.shape == (batch, length, 3)
    assert torch.equal(noise, torch.randn(latents.shape, generator=g2))
    assert torch.equal(xt, keep[..., None] * latents + sigma[..., None] * noise)


@pytest.mark.parametrize(("batch", "length"), SHAPES)
def test_the_elementwise_functions_of_time_keep_the_shape(
    batch: int, length: int
) -> None:
    t, s = _times(batch, length, 0), _times(batch, length, 1) * 0.5
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    alpha, alpha_prime = schedule.alpha(t), schedule.alpha_prime(t)
    elementwise: dict[str, Callable[[], Tensor]] = {
        "alpha": lambda: alpha,
        "alpha_prime": lambda: alpha_prime,
        "one_minus_alpha": lambda: schedule.one_minus_alpha(t),
        "time_at_masked_fraction": lambda: schedule.time_at_masked_fraction(t),
        "mdlm_weight": lambda: masked.mdlm_weight(alpha, alpha_prime),
        "unmask_probability": lambda: masked.unmask_probability(
            schedule.alpha(s), alpha
        ),
        "total_noise": lambda: interpolating.total_noise(schedule.one_minus_alpha(t)),
        "elf_guidance_scale": lambda: gaussian.elf_guidance_scale(t),
        "elf_renoise_time": lambda: gaussian.elf_renoise_time(t, s, 0.5)[1],
    }
    for gaussian_schedule in (LinearGaussianSchedule(), CosineGaussianSchedule()):
        for method in ("alpha", "sigma", "alpha_prime", "sigma_prime"):
            elementwise[f"{type(gaussian_schedule).__name__}.{method}"] = (
                lambda g=gaussian_schedule, m=method: getattr(g, m)(t)
            )
    for name, compute in elementwise.items():
        out = compute()
        assert out.shape == (batch, length), name
    # Elementwise: each entry is the function of its own time.
    for j in range(length):
        assert torch.equal(alpha[:, j], schedule.alpha(t[:, j]))
        assert torch.equal(
            masked.mdlm_weight(alpha, alpha_prime)[:, j],
            masked.mdlm_weight(schedule.alpha(t[:, j]), schedule.alpha_prime(t[:, j])),
        )


def test_a_single_coefficient_still_applies_to_every_row() -> None:
    x0 = torch.randn(3, 4, 2, generator=torch.Generator().manual_seed(0))
    for alpha in (torch.tensor(0.6), torch.tensor([0.6])):
        g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
        xt, _ = gaussian.gaussian_corrupt(
            x0, alpha, (1 - alpha**2).sqrt(), generator=g1
        )
        expected, _ = gaussian.gaussian_corrupt(
            x0,
            alpha.reshape(1).expand(3),
            (1 - alpha**2).sqrt().reshape(1).expand(3),
            generator=g2,
        )
        assert torch.equal(xt, expected)


@pytest.mark.parametrize(
    "call",
    [
        lambda g: masked.mask_tokens(
            _tokens(3, 5), torch.full((3, 4), 0.5), MASK, generator=g
        ),
        lambda g: uniform.resample_tokens(
            _tokens(3, 5), torch.full((2, 5), 0.5), V, generator=g
        ),
        lambda g: gaussian.gaussian_corrupt(
            torch.zeros(3, 5, 2),
            torch.full((3, 4), 0.5),
            torch.full((3, 4), 0.5),
            generator=g,
        ),
        lambda g: gaussian.gaussian_corrupt(
            torch.zeros(3, 5, 2),
            torch.full((2,), 0.5),
            torch.full((2,), 0.5),
            generator=g,
        ),
    ],
    ids=["mask_tokens", "resample_tokens", "gaussian_per_position", "gaussian_rows"],
)
def test_a_refused_corruption_draws_no_random_number(call: Any) -> None:
    g = torch.Generator().manual_seed(0)
    before = g.get_state()
    with pytest.raises(ValueError):
        call(g)
    assert torch.equal(g.get_state(), before)


# --- refused: one value per row only ---------------------------------------------


def _refusals(batch: int, length: int) -> dict[str, Callable[[], Any]]:
    per_position = _times(batch, length)
    xt = _tokens(batch, length).masked_fill(torch.rand(batch, length) < 0.5, MASK)
    log_probs = torch.log_softmax(torch.randn(batch, length, V), -1)
    latents = torch.randn(batch, length, 3)
    log_pi = torch.full((V,), -torch.inf)
    log_pi[MASK] = 0.0
    row = per_position[:, 0]
    drop = torch.full_like(per_position, 0.1)
    return {
        "ancestral_step": lambda: masked.ancestral_step(
            log_probs, xt, per_position, MASK
        ),
        "ancestral_step_dtype": lambda: masked.ancestral_step(
            log_probs, xt, per_position, MASK, dtype=torch.float64
        ),
        "gaussian_posterior": lambda: gaussian.gaussian_posterior(
            latents, latents, per_position, per_position, per_position, per_position
        ),
        "velocity_from_x0": lambda: gaussian.velocity_from_x0(
            latents, latents, per_position, per_position, -per_position, per_position
        ),
        "x0_from_velocity": lambda: gaussian.x0_from_velocity(
            latents, latents, per_position, per_position, -per_position, per_position
        ),
        "velocity_loss_weight": lambda: gaussian.velocity_loss_weight(
            per_position, per_position, -per_position, per_position
        ),
        "elf_velocity": lambda: gaussian.elf_velocity(latents, latents, per_position),
        "elf_guided_velocity": lambda: gaussian.elf_guided_velocity(
            latents, latents, latents, per_position + 1
        ),
        "elf_renoise": lambda: gaussian.elf_renoise(
            latents, latents, per_position, 1.0
        ),
        "elf_flow_step": lambda: gaussian.elf_flow_step(
            latents, latents, per_position, per_position * 0.5
        ),
        "marginal_log_probs": lambda: interpolating.marginal_log_probs(
            xt.clamp(max=MASK - 1), per_position, 1 - per_position, log_pi
        ),
        "posterior_log_probs": lambda: interpolating.posterior_log_probs(
            xt.clamp(max=MASK - 1),
            xt,
            per_position,
            1 - per_position,
            per_position * 0.5,
            1 - per_position * 0.5,
            drop,
            log_pi,
        ),
        "reverse_log_probs": lambda: interpolating.reverse_log_probs(
            log_probs,
            xt,
            per_position,
            1 - per_position,
            per_position * 0.5,
            1 - per_position * 0.5,
            drop,
            log_pi,
        ),
        "prior_kl": lambda: interpolating.prior_kl(
            xt.clamp(max=MASK - 1), per_position, 1 - per_position, log_pi
        ),
        "log_score_from_x0": lambda: interpolating.log_score_from_x0(
            log_probs, xt, per_position, 1 - per_position, log_pi
        ),
        "score_entropy": lambda: interpolating.score_entropy(
            log_probs,
            xt.clamp(max=MASK - 1),
            xt,
            per_position,
            1 - per_position,
            -torch.ones_like(row),
            log_pi,
        ),
        "dream_origin_step": lambda: remasking.dream_origin_step(
            log_probs, xt, per_position, MASK, temperature=0.0, top_p=None, top_k=None
        ),
        "dream_transfer_count": lambda: remasking.dream_transfer_count(
            xt, MASK, per_position, per_position * 0.5, False
        ),
    }


@pytest.mark.parametrize(("batch", "length"), SHAPES)
def test_the_per_row_functions_refuse_a_time_per_position(
    batch: int, length: int
) -> None:
    for name, call in _refusals(batch, length).items():
        with pytest.raises(ValueError, match=r"\[B\]|single|one value per row"):
            call()
        assert name


def test_the_per_row_functions_still_take_one_value_per_row() -> None:
    batch, length = 3, 5
    row = _times(batch, length)[:, 0]
    xt = _tokens(batch, length).masked_fill(torch.rand(batch, length) < 0.5, MASK)
    log_probs = torch.log_softmax(torch.randn(batch, length, V), -1)
    out = masked.ancestral_step(log_probs, xt, row, MASK, generator=torch.Generator())
    assert out.shape == (batch, length)
    latents = torch.randn(batch, length, 3)
    mean, std = gaussian.gaussian_posterior(latents, latents, row, row, row * 0.9, row)
    assert mean.shape == (batch, length, 3) and std.shape == (batch, 1, 1)
    count = remasking.dream_transfer_count(
        xt, MASK, torch.tensor(0.8), torch.tensor(0.4), False
    )
    assert isinstance(count, int)


# --- several time arguments in one call: one shape -----------------------------


def _paired(batch: int, length: int) -> dict[str, Callable[[Tensor, Tensor], Any]]:
    latents = torch.randn(batch, length, 3, generator=torch.Generator().manual_seed(5))
    return {
        "mdlm_weight": lambda a, b: masked.mdlm_weight(a, -b),
        "unmask_probability": lambda a, b: masked.unmask_probability(a, b * 0.5),
        "elf_renoise_time": lambda a, b: gaussian.elf_renoise_time(a, b * 0.5, 0.5),
        "gaussian_corrupt": lambda a, b: gaussian.gaussian_corrupt(
            latents, a, b, generator=torch.Generator().manual_seed(0)
        ),
    }


@pytest.mark.parametrize(("batch", "length"), SHAPES)
def test_paired_times_of_different_shapes_are_refused(batch: int, length: int) -> None:
    per_position = _times(batch, length)
    per_row = per_position[:, 0]
    for name, call in _paired(batch, length).items():
        for first, second in ((per_position, per_row), (per_row, per_position)):
            if batch == 1 and name != "elf_renoise_time":
                # With one row, the value per row is a single value, which
                # applies to every entry (the ELF times have always had to
                # share one shape exactly).
                call(first, second)
                continue
            with pytest.raises(ValueError, match="same shape"):
                call(first, second)
        assert name


@pytest.mark.parametrize(("batch", "length"), SHAPES)
def test_paired_times_of_one_shape_are_computed_entry_by_entry(
    batch: int, length: int
) -> None:
    a, b = _times(batch, length, 0), _times(batch, length, 1)
    weight = masked.mdlm_weight(a, -b)
    assert weight.shape == (batch, length)
    assert torch.equal(weight, b / (1 - a))
    for row in range(batch):
        assert torch.equal(masked.mdlm_weight(a[:, 0], -b[:, 0])[row], weight[row, 0])
    # A single value applies to every entry.
    single = masked.mdlm_weight(a, torch.tensor(-1.0))
    assert torch.equal(single, 1 / (1 - a))
    assert masked.unmask_probability(a, a * 0.5).shape == (batch, length)


# --- shapes accepted before 0.2.0 --------------------------------------------


@pytest.mark.parametrize(("batch", "length"), SHAPES)
def test_a_value_per_row_with_trailing_singletons_is_read_per_row(
    batch: int, length: int
) -> None:
    row = _times(batch, length)[:, 0]
    latents = torch.randn(batch, length, 3, generator=torch.Generator().manual_seed(6))
    sigma = (1 - row**2).sqrt()
    expected, _ = gaussian.gaussian_corrupt(
        latents, row, sigma, generator=torch.Generator().manual_seed(1)
    )
    for shape in ((batch, 1), (batch, 1, 1)):
        out, _ = gaussian.gaussian_corrupt(
            latents,
            row.reshape(shape),
            sigma.reshape(shape),
            generator=torch.Generator().manual_seed(1),
        )
        assert torch.equal(out, expected)
    mean, std = gaussian.gaussian_posterior(latents, latents, row, sigma, row, sigma)
    for shape in ((batch, 1), (batch, 1, 1)):
        m, s = gaussian.gaussian_posterior(
            latents, latents, *(v.reshape(shape) for v in (row, sigma, row, sigma))
        )
        assert torch.equal(m, mean) and torch.equal(s, std)
    tokens = _tokens(batch, length)
    keep = masked.mask_tokens(
        tokens, row, MASK, generator=torch.Generator().manual_seed(2)
    )
    keep_column = masked.mask_tokens(
        tokens, row[:, None], MASK, generator=torch.Generator().manual_seed(2)
    )
    assert torch.equal(keep, keep_column)


def test_a_one_row_keep_probability_over_the_positions_is_read_per_position() -> None:
    # Before 0.2.0 a [1, L] keep probability for [1, L] tokens broadcast into a
    # [1, 1, L] result; it is now one probability per position.
    tokens = _tokens(1, 4)
    keep = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    for function, other in ((masked.mask_tokens, MASK), (uniform.resample_tokens, V)):
        out = function(tokens, keep, other, generator=torch.Generator().manual_seed(0))
        assert out.shape == (1, 4)
        assert torch.equal(out[:, ::2], tokens[:, ::2])
    out = masked.mask_tokens(tokens, keep, MASK, generator=torch.Generator())
    assert bool((out[:, 1::2] == MASK).all())
