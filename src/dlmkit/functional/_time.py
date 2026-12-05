"""The broadcasting of a time-dependent value against a state (private)."""

from torch import Tensor


def per_position(value: Tensor, like: Tensor, name: str) -> Tensor:
    """``value`` reshaped to broadcast against ``like``.

    ``value`` is either one value per row, ``[B]``, which becomes ``[B, 1,
    ..., 1]``, or one value per position, ``[B, L]`` (the first two
    dimensions of ``like``), which becomes ``[B, L, 1, ..., 1]``.

    Raises:
        ValueError: For any other shape, naming ``name``.
    """
    if value.dim() not in (1, 2) or tuple(value.shape) != tuple(
        like.shape[: value.dim()]
    ):
        raise ValueError(
            f"{name} has shape {tuple(value.shape)}; it must be [B] (one value per "
            f"row) or [B, L] (one per position) for a state of shape "
            f"{tuple(like.shape)}"
        )
    return value.reshape(*value.shape, *([1] * (like.dim() - value.dim())))
