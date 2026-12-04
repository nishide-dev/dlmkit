"""The quintic Newton-Schulz iteration that approximately orthogonalizes a
matrix (the direction of a Muon update)."""

import math

import torch
from torch import Tensor

# Coefficients (a, b, c) of the quintic iteration and its number of steps.
_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
_STEPS = 5


def newton_schulz(x: Tensor, *, eps: float = 1e-8) -> Tensor:
    """Approximately orthogonalize the matrix ``x``, computed in its dtype.

    A tall matrix is transposed first and back at the end, so the iteration
    works on the smaller Gram matrix. ``X = x / (||x||_F + eps)``, then five
    times ``A = X X^T`` and ``X <- a X + (b A + c A A) X`` with ``(a, b, c) =
    (3.4445, -4.7750, 2.0315)``. The coefficients and ``eps`` are cast to
    ``x.dtype`` first, so in bfloat16 they are the bfloat16-rounded values.

    Each singular value ``s`` of the normalized matrix becomes ``f^5(s)``
    with ``f(s) = a s + b s^3 + c s^5`` and the singular vectors are kept:
    the result is near, not at, an orthogonal matrix. A zero matrix gives
    zero.

    Args:
        x: A floating-point matrix ``[m, n]``.
        eps: Added to the Frobenius norm; finite and positive, and not zero
            once rounded to ``x.dtype`` (1e-8 is zero in float16).

    Raises:
        ValueError: If ``x`` is not a floating-point matrix, or ``eps`` is not
            finite and positive or rounds to zero in ``x.dtype``.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be a matrix, got shape {tuple(x.shape)}")
    if not x.is_floating_point():
        raise ValueError(f"x must be floating point, got {x.dtype}")
    if not (math.isfinite(eps) and eps > 0):
        raise ValueError(f"eps must be finite and positive, got {eps}")
    eps_t = torch.tensor(eps, dtype=x.dtype, device=x.device)
    if eps_t == 0:
        raise ValueError(f"eps {eps} rounds to zero in {x.dtype}")
    a, b, c = (torch.tensor(v, dtype=x.dtype, device=x.device) for v in _COEFFICIENTS)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (torch.linalg.matrix_norm(x) + eps_t)
    for _ in range(_STEPS):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T if transposed else x
