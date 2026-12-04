"""Drawing tokens from categorical distributions, for every process family.

Re-exported from :mod:`dlmkit.functional`, which is the public place to
import the public functions from.
"""

import torch
from torch import Tensor

# The dtypes in which sample_exponential_race computes.
RACE_DTYPES = (torch.float32, torch.float64)


def sample_categorical(
    log_probs: Tensor, *, generator: torch.Generator | None = None
) -> Tensor:
    """Draw one token per position from ``exp(log_probs)``.

    Args:
        log_probs: Log-probabilities ``[..., V]``; ``-inf`` marks impossible
            tokens. Every position needs some finite entry.
        generator: Random number generator; with a fixed seed and device the
            draw is reproducible.

    Returns:
        Token ids ``[...]`` long.
    """
    probs = log_probs.float().exp().reshape(-1, log_probs.shape[-1])
    tokens = torch.multinomial(probs, 1, generator=generator)
    return tokens.reshape(log_probs.shape[:-1])


def race_choice(log_weights: Tensor, u: Tensor) -> Tensor:
    """The index the exponential race chooses for given uniforms (private).

    The key of entry ``k`` is ``l_k - ln e_k`` with ``e_k = -log1p(-u_k)``:
    ``+inf`` where ``e_k = 0`` (``u_k = 0``) and ``-inf`` where ``l_k =
    -inf``, whatever ``e_k``. Returns the index of the largest key, the
    lowest index among equal keys. The rows are not checked; see
    :func:`sample_exponential_race`.

    Args:
        log_weights: Log-weights ``[..., V]``.
        u: Uniforms in ``[0, 1)``, the same shape and dtype.

    Returns:
        Indices ``[...]`` long.
    """
    e = -torch.log1p(-u)
    keys = torch.where(torch.isneginf(log_weights), -torch.inf, log_weights - e.log())
    best = keys.amax(dim=-1, keepdim=True)
    size = log_weights.shape[-1]
    index = torch.arange(size, device=log_weights.device)
    return torch.where(keys == best, index, size).amin(dim=-1)


def check_race_rows(log_weights: Tensor, what: str) -> None:
    """Raise ``ValueError`` for a row the exponential race cannot draw from.

    A row is invalid if it holds a NaN or ``+inf``, or if every entry is
    ``-inf``. The message names ``what`` and the first invalid row (its index
    in the rows flattened over the leading dimensions).
    """
    rows = log_weights.reshape(-1, log_weights.shape[-1])
    bad = (torch.isnan(rows) | torch.isposinf(rows)).any(-1)
    empty = torch.isneginf(rows).all(-1)
    invalid = bad | empty
    if bool(invalid.any()):
        i = int(invalid.nonzero()[0, 0])
        reason = "holds NaN or +inf" if bool(bad[i]) else "has no finite entry"
        raise ValueError(
            f"{what}: row {i} {reason}; every entry must be finite or -inf, "
            "with at least one finite entry"
        )


def sample_exponential_race(
    log_weights: Tensor, *, generator: torch.Generator | None = None
) -> Tensor:
    """Draw one index per row of ``log_weights`` by an exponential race.

    The Gumbel-max draw written as a race of exponential clocks, computed in
    the dtype of ``log_weights`` (float32 or float64). For each row of
    log-weights ``l_k`` (not necessarily normalized; ``-inf`` is a weight of
    0):

    1. Draw uniforms ``u_k`` in ``[0, 1)`` with ``torch.rand`` from
       ``generator``, in the same dtype and on the same device.
    2. Let ``e_k = -log1p(-u_k)``, in ``[0, inf)``; ``u_k = 0`` gives ``e_k =
       0``.
    3. Choose the ``k`` with the largest key ``l_k - ln e_k``. The key is
       ``+inf`` where ``e_k = 0``; an entry with ``l_k = -inf`` has the key
       ``-inf`` whatever ``e_k`` and is never chosen.
    4. Among equal keys, choose the lowest index.

    With exact arithmetic the ``e_k`` are independent standard exponentials,
    ``e_k / w_k`` is the time at which a clock of rate ``w_k = exp(l_k)``
    rings, and the first clock to ring is ``k`` with probability ``w_k / sum
    w``. This is the definition of the draw in the given dtype: it is not
    claimed to draw exactly from the categorical distribution with uniforms
    and arithmetic of finite precision. One uniform is drawn per entry.

    Args:
        log_weights: Log-weights ``[..., V]``, float32 or float64.
        generator: Random number generator on the device of ``log_weights``;
            the same generator state gives the same draws.

    Returns:
        Indices ``[...]`` long.

    Raises:
        ValueError: If the dtype is not float32 or float64, the last dimension
            is empty, or a row holds a NaN or ``+inf`` or has no finite entry.
    """
    if log_weights.dtype not in RACE_DTYPES:
        raise ValueError(
            "sample_exponential_race computes in float32 or float64, got "
            f"log-weights of dtype {log_weights.dtype}"
        )
    if log_weights.dim() == 0 or log_weights.shape[-1] == 0:
        raise ValueError(
            "sample_exponential_race needs rows with at least one entry, got "
            f"shape {tuple(log_weights.shape)}"
        )
    check_race_rows(log_weights, "sample_exponential_race")
    u = torch.rand(
        log_weights.shape,
        dtype=log_weights.dtype,
        device=log_weights.device,
        generator=generator,
    )
    return race_choice(log_weights, u)
