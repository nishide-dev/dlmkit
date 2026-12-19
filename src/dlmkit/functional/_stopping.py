"""The end-of-sequence rule: where a row of a fixed-width canvas ends."""

import operator
from collections.abc import Sequence
from typing import SupportsIndex

import torch
from torch import Tensor


def eos_ids(eos_token_id: object, name: str = "eos_token_id") -> tuple[int, ...]:
    """``eos_token_id`` (one id, or a sequence of ids, as transformers'
    ``generation_config.eos_token_id``) as a non-empty tuple of
    non-negative ids. ``name`` is the argument's name in the error messages.

    Raises:
        TypeError: If it is not an integer or a sequence of integers (a
            boolean is not an id).
        ValueError: If the sequence is empty or an id is negative.
    """
    values = (
        list(eos_token_id)
        if isinstance(eos_token_id, Sequence) and not isinstance(eos_token_id, str)
        else [eos_token_id]
    )
    if not values:
        raise ValueError(f"{name} must name at least one token")
    ids = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, SupportsIndex):
            raise TypeError(
                f"{name} must be a token id or a sequence of them, got {value!r}"
            )
        index = operator.index(value)
        if index < 0:
            raise ValueError(f"{name} must be non-negative, got {index}")
        ids.append(index)
    return tuple(ids)


def eos_end(
    tokens: Tensor,
    committed: Tensor,
    free: Tensor,
    eos_token_id: int | Sequence[int],
) -> tuple[Tensor, Tensor]:
    """Where each row ends under the end-of-sequence rule.

    Row ``b`` ends when, among its generated positions (``free``), the first
    one that is either not committed or committed to an id of
    ``eos_token_id`` exists and is a committed EOS, at position ``p``: every
    generated position before ``p`` is committed, and ``p`` holds EOS. The
    row's output is then ``tokens[b, :p + 1]`` (the EOS included, as in
    transformers' ``sequences``). Positions that are not generated (a
    prompt, its padding) are neither read for EOS nor gaps. A row that does
    not end has the full width ``L``.

    A committed position is one whose token does not change for the rest of
    the run; which positions are committed is the caller's to say, and the
    rule is only as right as that. For the built-in samplers of absorbing
    diffusion, which never change a token once it is not a mask, the
    generated positions that do not hold the mask token are committed. On a
    final output, no token changes any more, but a mask left there is still
    not committed: build ``committed`` without the mask token's positions.
    A committed position must not hold the mask token.

    Args:
        tokens: ``[B, L]`` integer token ids.
        committed: ``[B, L]`` bool, True at committed positions (read at
            generated positions only).
        free: ``[B, L]`` bool, True at generated positions.
        eos_token_id: One id or a sequence of ids, any of which ends a row.

    Returns:
        ``(ended, lengths)``: ``[B]`` bool, whether each row has ended, and
        ``[B]`` long, its end (exclusive): one past its EOS, or ``L``.

    Raises:
        TypeError: For tensors of the wrong dtype, or an ``eos_token_id``
            that is not one or more integers.
        ValueError: For tensors of the wrong shapes, no EOS id, or a
            negative one.
    """
    ids = eos_ids(eos_token_id)
    if (
        not isinstance(tokens, Tensor)
        or tokens.is_floating_point()
        or (tokens.dtype == torch.bool or tokens.is_complex())
    ):
        raise TypeError("tokens must be an integer tensor")
    if tokens.dim() != 2:
        raise ValueError(f"tokens must be [B, L], got shape {tuple(tokens.shape)}")
    for name, value in (("committed", committed), ("free", free)):
        if not isinstance(value, Tensor) or value.dtype != torch.bool:
            raise TypeError(f"{name} must be a torch.bool tensor")
        if value.shape != tokens.shape:
            raise ValueError(
                f"{name} {tuple(value.shape)} must have the shape of tokens "
                f"{tuple(tokens.shape)}"
            )
    batch, length = tokens.shape
    if length == 0:
        # No position, so no EOS: no row ends, and every row is empty.
        return (
            torch.zeros(batch, dtype=torch.bool, device=tokens.device),
            torch.zeros(batch, dtype=torch.long, device=tokens.device),
        )
    is_eos = torch.isin(tokens, torch.tensor(ids, device=tokens.device))
    final = committed & is_eos
    # The first generated position that decides: a gap (not committed) or a
    # committed EOS.
    decides = free & (~committed | final)
    found = decides.any(-1)
    first = decides.to(torch.uint8).argmax(-1)
    ended = found & final.gather(1, first[:, None]).squeeze(1)
    full = torch.full_like(first, length, dtype=torch.long)
    lengths = torch.where(ended, first.to(torch.long) + 1, full)
    return ended, lengths
