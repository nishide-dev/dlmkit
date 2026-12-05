"""The broadcasting of a time-dependent value against a state (private).

Two rules, one per kind of function:

- :func:`per_position`: a function that takes one value per row or one per
  position (the corruption functions);
- :func:`check_per_row`: a function that takes one value per row only (the
  reverse steps and posteriors), which refuses anything else before it
  computes, rather than broadcasting a ``[B, L]`` value into a wrong shape.
"""

from torch import Tensor


def per_position(value: Tensor, like: Tensor, name: str) -> Tensor:
    """``value`` reshaped to broadcast against ``like``.

    ``value`` is one value per row, ``[B]``, which becomes ``[B, 1, ...,
    1]``; one value per position, ``[B, L]`` (the first two dimensions of
    ``like``), which becomes ``[B, L, 1, ..., 1]``; or a single value (a
    0-dimensional or one-element ``[1]`` tensor), which becomes ``[1, ...,
    1]`` and applies to every row, as it always did.

    Raises:
        ValueError: For any other shape, naming ``name``.
    """
    if value.dim() <= 1 and value.numel() == 1:
        return value.reshape([1] * like.dim())
    if value.dim() not in (1, 2) or tuple(value.shape) != tuple(
        like.shape[: value.dim()]
    ):
        raise ValueError(
            f"{name} has shape {tuple(value.shape)}; it must be [B] (one value per "
            f"row) or [B, L] (one per position) for a state of shape "
            f"{tuple(like.shape)}"
        )
    return value.reshape(*value.shape, *([1] * (like.dim() - value.dim())))


def check_per_row(name: str, value: Tensor, batch: int) -> None:
    """Raise ``ValueError`` unless ``value`` is one value per row, ``[B]``, or a
    single value (0-dimensional or ``[1]``) that applies to every row.

    A function that calls this takes no time per position: a ``[B, L]``
    value would broadcast into a result of the wrong shape.
    """
    if value.dim() > 1 or (value.dim() == 1 and value.shape[0] not in (1, batch)):
        raise ValueError(
            f"{name} has shape {tuple(value.shape)}; it takes one value per row, "
            f"[B] = [{batch}] (or a single value), not one per position"
        )
