"""The broadcasting of a time-dependent value against a state (private).

The shapes a time (or a coefficient of time) may take:

- a single value (one element: 0-dimensional, ``[1]``, ...), which applies to
  every row;
- one value per row: ``[B]``, or ``[B]`` followed only by singleton
  dimensions (``[B, 1]``, ``[B, 1, 1]``), which the functions have always
  read per row;
- one value per position, ``[B, L]``, read only by the functions that take a
  time per position (:func:`per_position`).

A function that takes one value per row only (:func:`as_per_row`) refuses a
``[B, L]`` value before it computes, and a function that takes several times
in one call requires them to have one shape (:func:`check_same_shape`), so
that a ``[B]`` value is never broadcast against a ``[B, L]`` one by column.
"""

from torch import Tensor


def _per_row_shape(value: Tensor, batch: int) -> bool:
    """Whether ``value`` is ``[B]`` followed only by singleton dimensions."""
    return (
        value.dim() >= 1
        and value.shape[0] == batch
        and all(size == 1 for size in value.shape[1:])
    )


def per_position(value: Tensor, like: Tensor, name: str) -> Tensor:
    """``value`` reshaped to broadcast against ``like`` (``[B, L, ...]``).

    A single value becomes ``[1, ..., 1]``; one value per row (``[B]``, with
    or without trailing singleton dimensions) becomes ``[B, 1, ..., 1]``; one
    value per position, ``[B, L]``, becomes ``[B, L, 1, ..., 1]``.

    Raises:
        ValueError: For any other shape, naming ``name``.
    """
    batch = like.shape[0]
    if value.numel() == 1:
        return value.reshape([1] * like.dim())
    if _per_row_shape(value, batch) and value.dim() <= like.dim():
        return value.reshape(batch, *([1] * (like.dim() - 1)))
    if value.dim() == 2 and tuple(value.shape) == tuple(like.shape[:2]):
        return value.reshape(*value.shape, *([1] * (like.dim() - 2)))
    raise ValueError(
        f"{name} has shape {tuple(value.shape)}; it must be [B] (one value per row) "
        f"or [B, L] (one per position) for a state of shape {tuple(like.shape)}"
    )


def as_per_row(name: str, value: Tensor, batch: int) -> Tensor:
    """``value`` as one value per row, ``[B]``, or as the single value it is.

    A function that calls this takes no time per position: a ``[B, L]``
    value would broadcast into a result of the wrong shape, so it is refused.

    Raises:
        ValueError: Unless ``value`` is a single value, ``[B]``, or ``[B]``
            followed only by singleton dimensions.
    """
    if value.numel() == 1:
        return value
    if _per_row_shape(value, batch):
        return value.reshape(batch)
    raise ValueError(
        f"{name} has shape {tuple(value.shape)}; it takes one value per row, "
        f"[B] = [{batch}] (or a single value), not one per position"
    )


def check_same_shape(**values: Tensor) -> None:
    """Raise ``ValueError`` unless the values that are not single values all
    have the same shape.

    The functions that take several times (or coefficients) in one call
    compute entry by entry; a ``[B]`` value next to a ``[B, L]`` one would be
    broadcast by column, not by row, so the mix is refused rather than
    guessed.
    """
    shapes = {
        name: tuple(value.shape) for name, value in values.items() if value.numel() != 1
    }
    if len(set(shapes.values())) > 1:
        listed = ", ".join(f"{name} {shape}" for name, shape in shapes.items())
        raise ValueError(
            f"the times of one call must have the same shape (one per row, [B], or "
            f"one per position, [B, L]; a single value applies to every entry); "
            f"got {listed}"
        )
