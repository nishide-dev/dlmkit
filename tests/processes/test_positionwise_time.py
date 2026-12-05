"""Corruption with a time per position, ``t`` of shape ``[B, L]``, in the
built-in processes and the functions they use, and the parameterizations that
read the time."""

from typing import Any

import pytest
import torch

from dlmkit.functional.gaussian import gaussian_corrupt
from dlmkit.functional.masked import mask_tokens
from dlmkit.functional.uniform import resample_tokens
from dlmkit.parameterizations import LogScoreParameterization, VelocityParameterization
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion, UniformDiffusion
from dlmkit.schedules import (
    CosineGaussianSchedule,
    LinearGaussianSchedule,
    LogLinearInterpolatingSchedule,
)
from dlmkit.types import DiffusionState

B, L, V, MASK = 3, 7, 11, 10


def _tokens() -> torch.Tensor:
    return torch.randint(0, MASK, (B, L), generator=torch.Generator().manual_seed(0))


def _processes() -> list[tuple[Any, torch.Tensor]]:
    latents = torch.randn(B, L, 4, generator=torch.Generator().manual_seed(1))
    return [
        (MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK), _tokens()),
        (UniformDiffusion(LogLinearInterpolatingSchedule(), V), _tokens()),
        (GaussianDiffusion(LinearGaussianSchedule()), latents),
    ]


@pytest.mark.parametrize("index", range(3), ids=["masked", "uniform", "gaussian"])
def test_a_time_constant_along_each_row_corrupts_as_the_time_per_row(
    index: int,
) -> None:
    process, x0 = _processes()[index]
    t = torch.tensor([0.2, 0.55, 0.9])
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[0, -2:] = False
    g_row, g_pos = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)

    per_row = process.corrupt(x0, t, attention_mask=mask, generator=g_row)
    per_position = process.corrupt(
        x0, t[:, None].expand(B, L), attention_mask=mask, generator=g_pos
    )

    assert torch.equal(per_row.state.x, per_position.state.x)
    if per_row.noise is not None:
        assert per_position.noise is not None
        assert torch.equal(per_row.noise, per_position.noise)
    assert torch.equal(g_row.get_state(), g_pos.get_state())
    assert per_position.state.t.shape == (B, L)


def test_each_masked_position_is_corrupted_at_its_own_time() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
    x0 = _tokens()
    t = torch.zeros(B, L)
    t[:, L // 2 :] = 1.0  # alpha = 0 there: always masked; alpha = 1: never

    xt = process.corrupt(x0, t, generator=torch.Generator().manual_seed(0)).state.x

    assert torch.equal(xt[:, : L // 2], x0[:, : L // 2])
    assert bool((xt[:, L // 2 :] == MASK).all())


def test_each_uniform_position_is_corrupted_at_its_own_time() -> None:
    x0 = _tokens()
    keep = torch.zeros(B, L)
    keep[:, : L // 2] = 1.0
    g1, g2 = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)

    xt = resample_tokens(x0, keep, V, generator=g1)
    # The same draws as the function makes: the uniforms, then the tokens.
    torch.rand(x0.shape, generator=g2)
    noise = torch.randint(0, V, x0.shape, generator=g2)

    assert torch.equal(xt[:, : L // 2], x0[:, : L // 2])
    assert torch.equal(xt[:, L // 2 :], noise[:, L // 2 :])


def test_each_gaussian_position_is_corrupted_at_its_own_time() -> None:
    x0 = torch.randn(B, L, 4, generator=torch.Generator().manual_seed(1))
    alpha = torch.rand(B, L, generator=torch.Generator().manual_seed(2))
    sigma = (1 - alpha**2).sqrt()
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)

    xt, noise = gaussian_corrupt(x0, alpha, sigma, generator=g1)
    expected_noise = torch.randn(x0.shape, generator=g2)

    assert torch.equal(noise, expected_noise)
    assert torch.equal(xt, alpha[..., None] * x0 + sigma[..., None] * noise)


@pytest.mark.parametrize("index", range(3), ids=["masked", "uniform", "gaussian"])
@pytest.mark.parametrize("shape", [(B, L - 1), (1, L), (B, L, 1)])
def test_a_time_of_another_shape_is_refused(index: int, shape: tuple[int, ...]) -> None:
    process, x0 = _processes()[index]

    with pytest.raises(ValueError, match="t "):
        process.corrupt(x0, torch.full(shape, 0.5))


@pytest.mark.parametrize("function", [mask_tokens, resample_tokens])
def test_a_keep_probability_of_another_shape_is_refused(function: Any) -> None:
    other = MASK if function is mask_tokens else V
    with pytest.raises(ValueError, match="keep_prob"):
        function(_tokens(), torch.full((B, L + 1), 0.5), other)


# --- parameterizations that read the time --------------------------------------


def test_the_noise_scaled_log_score_takes_a_time_per_position() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
    parameterization = LogScoreParameterization(scale_by_noise=True)
    raw = torch.randn(B, L, V, generator=torch.Generator().manual_seed(6))
    xt = _tokens().masked_fill(torch.rand(B, L) < 0.5, MASK)
    t = torch.tensor([0.3, 0.6, 0.9])

    per_row = parameterization(raw, DiffusionState(x=xt, t=t), process=process)
    constant = parameterization(
        raw, DiffusionState(x=xt, t=t[:, None].expand(B, L)), process=process
    )
    assert per_row.log_score is not None and constant.log_score is not None
    assert torch.equal(per_row.log_score, constant.log_score)

    varied = torch.rand(B, L, generator=torch.Generator().manual_seed(7)) * 0.8 + 0.1
    out = parameterization(raw, DiffusionState(x=xt, t=varied), process=process)
    assert out.log_score is not None
    for j in range(L):
        column = parameterization(
            raw, DiffusionState(x=xt, t=varied[:, j]), process=process
        ).log_score
        assert column is not None
        assert torch.equal(out.log_score[:, j], column[:, j])


def test_the_velocity_takes_a_time_per_position() -> None:
    process = GaussianDiffusion(CosineGaussianSchedule())
    parameterization = VelocityParameterization()
    raw = torch.randn(B, L, 4, generator=torch.Generator().manual_seed(8))
    x = torch.randn(B, L, 4, generator=torch.Generator().manual_seed(9))
    t = torch.tensor([0.3, 0.6, 0.9])

    per_row = parameterization(raw, DiffusionState(x=x, t=t), process=process).x0
    constant = parameterization(
        raw, DiffusionState(x=x, t=t[:, None].expand(B, L)), process=process
    ).x0
    assert per_row is not None and constant is not None
    assert torch.equal(per_row, constant)

    varied = torch.rand(B, L, generator=torch.Generator().manual_seed(10)) * 0.8 + 0.1
    out = parameterization(raw, DiffusionState(x=x, t=varied), process=process).x0
    assert out is not None
    for j in range(L):
        column = parameterization(
            raw, DiffusionState(x=x, t=varied[:, j]), process=process
        ).x0
        assert column is not None
        assert torch.equal(out[:, j], column[:, j])


@pytest.mark.parametrize("index", range(3), ids=["masked", "uniform", "gaussian"])
@pytest.mark.parametrize("single", [torch.tensor(0.4), torch.tensor([0.4])])
def test_a_single_time_still_applies_to_every_row(
    index: int, single: torch.Tensor
) -> None:
    process, x0 = _processes()[index]
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)

    one = process.corrupt(x0, single, generator=g1).state.x
    every = process.corrupt(x0, single.reshape(1).expand(B), generator=g2).state.x

    assert torch.equal(one, every)
