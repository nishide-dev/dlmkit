"""Checks of sampler arguments, and the nucleus filter, shared by several
samplers (private)."""

import torch
from torch import Tensor

from dlmkit.functional.remasking import top_p_filter
from dlmkit.schedules.time_grids import LinearTimeGrid, TimeGrid

SAMPLING_DTYPES = {"float32": torch.float32, "float64": torch.float64}
"""The names of the dtypes a sampler may draw in, and the dtypes."""


def check_time_grid(time_grid: object) -> TimeGrid:
    """Return ``time_grid`` if it is a ``TimeGrid``; raise ``TypeError`` if not."""
    if not isinstance(time_grid, TimeGrid):
        raise TypeError(f"time_grid must be a TimeGrid, got {type(time_grid).__name__}")
    return time_grid


def grid_times(
    time_grid: TimeGrid, device: torch.device, *, start_at_one: bool = False
) -> Tensor:
    """Return the grid's times on ``device`` after checking them.

    A sampler steps through the times of its grid: they must be a 1-D floating
    point tensor of at least two times (one step), strictly decreasing, each in
    ``(0, 1]`` except the last, which may also be ``0``: the built-in samplers
    resolve their last step from its prediction and never call the model at
    it (``FLUNGSampler`` reads it only for its last step's backtrack).
    With ``start_at_one``, the first time must be ``1`` (the time of the
    prior).

    Raises:
        ValueError: If the times break one of these rules; the message names
            the grid and the first offending time.
    """
    times = time_grid.times(device=device)
    where = f"time_grid {type(time_grid).__name__}"
    if not times.is_floating_point():
        raise ValueError(f"{where} must give floating-point times, got {times.dtype}")
    if times.dim() != 1 or times.shape[0] < 2:
        raise ValueError(
            f"{where} must give a 1-D tensor of at least 2 times (one step), "
            f"got shape {tuple(times.shape)}"
        )
    above_zero = times > 0
    above_zero[-1] = times[-1] >= 0  # the last time may be 0
    outside = ~(above_zero & (times <= 1))  # also catches NaN
    if bool(outside.any()):
        i = int(outside.nonzero()[0])
        raise ValueError(
            f"{where} must give times in (0, 1] (the last may be 0), got "
            f"times[{i}] = {times[i].item()}"
        )
    increasing = times[1:] >= times[:-1]
    if bool(increasing.any()):
        i = int(increasing.nonzero()[0])
        raise ValueError(
            f"{where} must give strictly decreasing times, got times[{i}] = "
            f"{times[i].item()} followed by times[{i + 1}] = {times[i + 1].item()}"
        )
    if start_at_one and times[0].item() != 1.0:
        raise ValueError(
            f"{where} must start at t = 1, the time of the prior, got {times[0].item()}"
        )
    return times


def sampling_dtype_option(value: object) -> str | None:
    """The name of a sampling dtype: ``None``, ``"float32"`` or ``"float64"``,
    given as the name or as ``torch.float32`` / ``torch.float64``.

    The name is what the sampler keeps (a configuration holds JSON values).

    Raises:
        ValueError: For any other value.
    """
    if value is None:
        return None
    for name, dtype in SAMPLING_DTYPES.items():
        if value == name or (isinstance(value, torch.dtype) and value == dtype):
            return name
    raise ValueError(
        "sampling_dtype must be None, 'float32', 'float64', torch.float32 or "
        f"torch.float64, got {value!r}"
    )


def sampling_dtype(name: str | None) -> torch.dtype | None:
    """The dtype of a name kept by :func:`sampling_dtype_option`."""
    return None if name is None else SAMPLING_DTYPES[name]


def grid_with_steps(time_grid: TimeGrid, num_inference_steps: int | None) -> TimeGrid:
    """``time_grid``, or a ``LinearTimeGrid`` like it with ``num_inference_steps``
    steps (the step form's ``set_timesteps``).

    Raises:
        ValueError: If another number of steps is asked of a grid that is not
            a ``LinearTimeGrid``.
    """
    if num_inference_steps is None:
        return time_grid
    if isinstance(time_grid, LinearTimeGrid):
        if num_inference_steps == time_grid.num_steps:
            return time_grid
        return LinearTimeGrid(
            num_inference_steps, t_start=time_grid.t_start, t_end=time_grid.t_end
        )
    raise ValueError(
        f"num_inference_steps changes the number of steps of a LinearTimeGrid only; "
        f"the sampler has {type(time_grid).__name__}"
    )


def top_p_option(value: float | None) -> float | None:
    """A nucleus option: ``None``, or a number in ``(0, 1]`` kept as a float.

    Raises:
        ValueError: For a number outside ``(0, 1]`` (NaN included).
    """
    if value is not None and not 0 < float(value) <= 1:
        raise ValueError(f"top_p must be in (0, 1], got {value}")
    return None if value is None else float(value)


def nucleus(log_probs: Tensor, top_p: float) -> Tensor:
    """``log_probs`` with the tokens outside the nucleus at ``-inf``.

    The nucleus is that of :func:`dlmkit.functional.remasking.top_p_filter`
    over the last dimension: tokens ordered by decreasing probability, each
    kept when the probability of the tokens before it is at most ``top_p``
    (the first always). A draw from the result is a draw from the nucleus,
    renormalised. Computed in the dtype of ``log_probs``.
    """
    keep = top_p_filter(log_probs, top_p) > torch.finfo(log_probs.dtype).min
    return log_probs.where(keep, -torch.inf)
