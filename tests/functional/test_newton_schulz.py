"""Tests for the quintic Newton-Schulz iteration.

The iteration acts on each singular value of the normalized matrix through
one odd polynomial, so the expected values come from scalar arithmetic and an
SVD, not from the implementation.
"""

import pytest
import torch
from torch import Tensor

from dlmkit.functional import newton_schulz

A, B, C = 3.4445, -4.7750, 2.0315
STEPS = 5
EPS = 1e-8
EPS64 = torch.finfo(torch.float64).eps
# Normalized singular values lie in [0, 1]. f(s) = a s + b s^3 + c s^5 maps
# [0, VISITED] into itself, so every iterate stays there, and |f'| <= 4 on
# that interval (both checked below). A rounding error of one step is carried
# to the next scaled by at most 4; each step rounds matrix products of at most
# 8 terms per entry, so after five steps the error is below 4**5 * 100 * eps.
VISITED = 1.2025
DERIVATIVE_BOUND = 4.0
TOL = DERIVATIVE_BOUND**STEPS * 100 * EPS64


def _f(s: float) -> float:
    return A * s + B * s**3 + C * s**5


def _poly(s: float, steps: int = STEPS) -> float:
    for _ in range(steps):
        s = _f(s)
    return s


def _random(shape: tuple[int, int], dtype: torch.dtype = torch.float64) -> Tensor:
    generator = torch.Generator().manual_seed(3)
    return torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype)


def test_the_tolerance_bounds_hold_on_the_visited_interval() -> None:
    grid = torch.linspace(0, VISITED, 200_001, dtype=torch.float64)
    image = A * grid + B * grid**3 + C * grid**5
    derivative = A + 3 * B * grid**2 + 5 * C * grid**4
    assert image.min() >= 0 and image.max() <= VISITED
    assert derivative.abs().max() <= DERIVATIVE_BOUND


@pytest.mark.parametrize("shape", [(4, 6), (6, 4), (5, 5)])
def test_maps_each_singular_value_through_the_polynomial(
    shape: tuple[int, int],
) -> None:
    x = _random(shape)
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    normalized = s / (torch.linalg.matrix_norm(x) + EPS)
    mapped = torch.tensor([_poly(v) for v in normalized.tolist()], dtype=torch.float64)

    out = newton_schulz(x, eps=EPS)

    torch.testing.assert_close(out, u @ torch.diag(mapped) @ vh, rtol=0, atol=TOL)


def test_runs_five_iterations() -> None:
    x = _random((4, 6))
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    normalized = (s / (torch.linalg.matrix_norm(x) + EPS)).tolist()
    out = newton_schulz(x, eps=EPS)

    for steps in (4, 6):
        other = torch.tensor([_poly(v, steps) for v in normalized], dtype=x.dtype)
        # Four or six iterations land far outside the rounding tolerance.
        assert (out - u @ torch.diag(other) @ vh).abs().max() > 1e3 * TOL


def test_a_diagonal_matrix_by_hand() -> None:
    # diag(3, -4) has Frobenius norm 5: the entries become 0.6 and -0.8 (up
    # to eps), then go through the polynomial five times.
    x = torch.tensor([[3.0, 0.0, 0.0], [0.0, -4.0, 0.0]], dtype=torch.float64)
    out = newton_schulz(x, eps=EPS)
    expected = torch.zeros_like(x)
    expected[0, 0] = _poly(3.0 / (5.0 + EPS))
    expected[1, 1] = _poly(-4.0 / (5.0 + EPS))
    torch.testing.assert_close(out, expected, rtol=0, atol=TOL)


def test_is_nearly_orthogonal_within_the_polynomial_band() -> None:
    # The iteration does not reach exact orthogonality: X X^T has the squared
    # polynomial images of the normalized singular values as eigenvalues.
    x = _random((4, 6))
    s = torch.linalg.svdvals(x) / (torch.linalg.matrix_norm(x) + EPS)
    images = [_poly(v) for v in s.tolist()]
    out = newton_schulz(x, eps=EPS)

    eigenvalues = torch.linalg.eigvalsh(out @ out.T)

    assert eigenvalues.min() >= min(images) ** 2 - TOL
    assert eigenvalues.max() <= max(images) ** 2 + TOL
    assert min(images) > 0.6 and max(images) < 1.2


def test_is_equivariant_under_transposition() -> None:
    x = _random((3, 5))
    assert torch.equal(newton_schulz(x.T, eps=EPS), newton_schulz(x, eps=EPS).T)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_keeps_the_dtype(dtype: torch.dtype) -> None:
    out = newton_schulz(_random((4, 6), dtype), eps=EPS)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_zero_gives_zero(dtype: torch.dtype) -> None:
    zero = torch.zeros(3, 4, dtype=dtype)
    assert torch.equal(newton_schulz(zero, eps=EPS), zero)


def test_computes_float32_in_float32() -> None:
    x = _random((4, 6), torch.float32)
    in_float32 = newton_schulz(x, eps=EPS)
    in_float64 = newton_schulz(x.double(), eps=EPS)
    assert not torch.equal(in_float32, in_float64.float())
    tol = DERIVATIVE_BOUND**STEPS * 100 * torch.finfo(torch.float32).eps
    torch.testing.assert_close(in_float32.double(), in_float64, rtol=0, atol=tol)


def _bfloat16_steps(x: Tensor, scalars: tuple[float | Tensor, ...]) -> Tensor:
    """The iteration's operations in bfloat16, with the given scalars."""
    a, b, c, eps = scalars
    x = x.T
    x = x / (torch.linalg.matrix_norm(x) + eps)
    for _ in range(STEPS):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T


def test_bfloat16_uses_coefficients_rounded_to_bfloat16() -> None:
    # The coefficients and eps are cast to the input's dtype before they
    # multiply: 3.4445 becomes 3.4375 in bfloat16. Python floats would be
    # applied at higher precision by torch's kernels and give other values.
    x = _random((6, 4), torch.bfloat16)
    rounded = tuple(torch.tensor(v, dtype=torch.bfloat16) for v in (A, B, C, EPS))
    unrounded = (A, B, C, EPS)
    expected = _bfloat16_steps(x, rounded)
    assert not torch.equal(expected, _bfloat16_steps(x, unrounded))

    assert torch.equal(newton_schulz(x, eps=EPS), expected)


def test_rejects_an_eps_that_rounds_to_zero() -> None:
    # 1e-8 is below float16's smallest subnormal: a zero matrix would give
    # 0 / 0.
    with pytest.raises(ValueError, match="eps"):
        newton_schulz(torch.zeros(2, 3, dtype=torch.float16), eps=EPS)


@pytest.mark.parametrize(
    ("x", "eps"),
    [
        (torch.zeros(3), EPS),
        (torch.zeros(2, 2, 2), EPS),
        (torch.zeros(2, 3, dtype=torch.long), EPS),
        (torch.zeros(2, 3), 0.0),
        (torch.zeros(2, 3), float("nan")),
    ],
)
def test_rejects_invalid_input(x: Tensor, eps: float) -> None:
    with pytest.raises(ValueError, match=r"matrix|floating|eps"):
        newton_schulz(x, eps=eps)
