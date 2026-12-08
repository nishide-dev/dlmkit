"""The one rule for the shape of a time-like argument (private).

A time-like argument is a time, a keep or unmask probability, or a schedule
coefficient that accompanies data with batch size ``B`` and sequence length
``L``. :func:`classify_time` reads it as exactly one of three kinds, by rank
and exact shape (never by whether it would broadcast):

- ``"single"``: exactly one element, of any rank (``[]``, ``[1]``, ``[1, 1]``,
  ...); it applies to every entry. It is normalised to rank at most one: a
  0-dimensional value stays 0-dimensional and any other becomes ``[1]``, so
  that it never adds a dimension to a result, while torch's type promotion,
  which treats 0-dimensional tensors apart from dimensioned ones, gives the
  same dtype as before.
- ``"per_row"``: ``[B]``, or ``[B]`` followed only by singleton dimensions
  (``[B, 1]``, ``[B, 1, 1]``, ...); normalised to ``[B]``.
- ``"per_position"``: exactly ``[B, L]``, with ``L > 1``; kept as it is. (With
  ``L = 1``, ``[B, 1]`` is both; it is read per row, which gives the same
  result.)

Anything else (a first dimension that is neither ``B`` nor a single element,
``[L]`` for ``L != B``, ``[B, L, 1]`` for ``L > 1``, ...) raises
``ValueError`` naming the argument, its shape, ``B`` and ``L``. With ``B = 1``
a one-element argument is single and ``[1, L]`` (``L > 1``) per position; with
``B = L > 1`` ``[B]`` is per row and ``[B, L]`` per position.

The argument must be a tensor: a Python number (or anything else that is not
a tensor) raises ``TypeError`` naming the argument. The functions that also
take Python numbers set them aside before the rule (:func:`read_elementwise`).

A function states which kinds it accepts (:func:`read_times`): the corruption
functions and the elementwise weights all three; the per-row functions (the
reverse steps and posteriors) single and per row. A function with several
time-like arguments requires those that are not single to be of the same kind.
All of this happens before anything is computed or drawn.
"""

from collections.abc import Mapping

import torch
from torch import Tensor

SINGLE = "single"
PER_ROW = "per_row"
PER_POSITION = "per_position"
ALL_KINDS = frozenset({SINGLE, PER_ROW, PER_POSITION})
PER_ROW_KINDS = frozenset({SINGLE, PER_ROW})

_DESCRIPTION = {
    SINGLE: "a single value",
    PER_ROW: "one value per row",
    PER_POSITION: "one value per position",
}


def classify_time(
    name: str, value: Tensor, batch: int, length: int
) -> tuple[str, Tensor]:
    """The kind of the time-like argument ``value`` and its normalised form.

    Args:
        name: The argument's name, for the error message.
        value: The argument.
        batch: ``B``, the batch size of the data it accompanies.
        length: ``L``, the sequence length of the data (1 when the data has
            no sequence dimension).

    Returns:
        ``(kind, normalised)``: ``("single", [] or [1])``, ``("per_row", [B])``
        or ``("per_position", [B, L])``.

    Raises:
        TypeError: If ``value`` is not a tensor.
        ValueError: For any other shape.
    """
    if not isinstance(value, Tensor):
        raise TypeError(
            f"{name} must be a tensor (a single value is a one-element tensor, "
            f"such as torch.tensor(0.5)), got {type(value).__name__}"
        )
    shape = tuple(value.shape)
    if value.numel() == 1:
        return SINGLE, value if value.dim() == 0 else value.reshape(1)
    if value.dim() >= 1 and shape[0] == batch and all(s == 1 for s in shape[1:]):
        return PER_ROW, value.reshape(batch)
    if shape == (batch, length) and length > 1:
        return PER_POSITION, value
    raise ValueError(
        f"{name} must be a single value (one element), one value per row ([B], or "
        "[B] followed by singleton dimensions) or one value per position ([B, L]); "
        f"it has shape {shape}, with B = {batch} and L = {length}"
    )


def read_times(
    values: Mapping[str, Tensor],
    batch: int,
    length: int,
    *,
    accept: frozenset[str] = ALL_KINDS,
    function: str = "this function",
) -> tuple[str, dict[str, Tensor]]:
    """Classify the time-like arguments of one call and normalise them.

    Returns:
        ``(kind, normalised)``: the kind of the arguments that are not single
        (``"single"`` when all are), and each argument normalised.

    Raises:
        TypeError: For an argument that is not a tensor.
        ValueError: For an argument of no kind, of a kind ``function`` does
            not accept, or for two arguments that are not single and of
            different kinds.
    """
    kinds: dict[str, str] = {}
    normalised: dict[str, Tensor] = {}
    for name, value in values.items():
        kind, normal = classify_time(name, value, batch, length)
        if kind not in accept:
            taken = " or ".join(_DESCRIPTION[k] for k in sorted(accept))
            raise ValueError(
                f"{name} must be {taken} ([B] = [{batch}]) for {function}; it has "
                f"shape {tuple(value.shape)}, {_DESCRIPTION[kind]} for B = {batch} "
                f"and L = {length}"
            )
        kinds[name], normalised[name] = kind, normal
    others = {name: kind for name, kind in kinds.items() if kind != SINGLE}
    if len(set(others.values())) > 1:
        listed = ", ".join(f"{name} {_DESCRIPTION[k]}" for name, k in others.items())
        raise ValueError(
            "the time-like arguments of one call that are not single values must be "
            f"of the same kind (all per row or all per position); got {listed}"
        )
    kind = next(iter(others.values()), SINGLE)
    return kind, normalised


def infer_layout(values: Mapping[str, Tensor]) -> tuple[int, int]:
    """``(B, L)`` for a function whose time-like arguments come without data
    (the elementwise weights): ``B`` is the first dimension of the first
    argument that is not single, ``L`` its second dimension when that is above
    1 in some argument, else 1. The arguments are then classified against it."""
    batch, length = 1, 1
    for value in values.values():
        if value.numel() != 1 and value.dim() >= 1:
            batch = int(value.shape[0])
            break
    for value in values.values():
        if value.numel() != 1 and value.dim() >= 2 and value.shape[1] > 1:
            length = int(value.shape[1])
            break
    return batch, length


def against(value: Tensor, like: Tensor) -> Tensor:
    """A normalised time-like value reshaped to broadcast against ``like``
    (``[B, L, ...]``): a single value becomes ``[1, ..., 1]``, one per row
    ``[B, 1, ..., 1]``, one per position ``[B, L, 1, ..., 1]`` (the forms the
    library has always broadcast with, so the results and their dtypes are
    those of a ``[B]`` or single value before)."""
    if value.dim() == 0:
        return value.reshape([1] * like.dim())
    return value.reshape(*value.shape, *([1] * (like.dim() - value.dim())))


def layout_of(data: Tensor) -> tuple[int, int]:
    """``(B, L)`` of data ``[B, L, ...]`` (``L = 1`` for ``[B]``)."""
    return int(data.shape[0]), int(data.shape[1]) if data.dim() >= 2 else 1


POSITION_DTYPES = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}
)
"""The dtypes of position ids: the ordinary integer dtypes (the signed ones and
``uint8``); quantised, unsigned 16- to 64-bit, bool, floating and complex
tensors are refused."""


def read_elementwise(
    values: Mapping[str, Tensor | float], *, function: str
) -> dict[str, Tensor | float]:
    """The arguments of a function that computes entry by entry from
    time-like arguments that come without data (``mdlm_weight``,
    ``unmask_probability``), read by the rule.

    A Python number is a single value and is returned as it is, so that the
    arithmetic gives the type and dtype it always gave (an all-number call
    returns a number). The tensors are classified against the layout their
    shapes give (:func:`infer_layout`) and normalised; those that are not
    single must be of one kind.

    Raises:
        ValueError: As :func:`read_times`.
    """
    tensors = {name: v for name, v in values.items() if isinstance(v, Tensor)}
    _, read = read_times(tensors, *infer_layout(tensors), function=function)
    return {name: read.get(name, value) for name, value in values.items()}
