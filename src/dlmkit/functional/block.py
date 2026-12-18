"""Block diffusion: the attention structures and the two-stream input.

Block diffusion (Arriola et al., 2025, "Block Diffusion: Interpolating
Between Autoregressive and Diffusion Language Models", arXiv:2503.09573)
splits a sequence of ``L`` tokens into ``B = L / L'`` blocks of ``L'``
tokens, models the blocks autoregressively and each block by masked
diffusion given the clean earlier blocks (eqs. 4 and 6). Training computes
every block's conditional in one forward pass over the concatenation
``x_t (+) x`` of the noised and the clean sequence (Sec. 3.2), with the
attention structure of Suppl. B.6:

- ``M_BD`` (noisy -> noisy): a noisy token attends to the noisy tokens of its
  own block;
- ``M_OBC`` (noisy -> clean): and to the clean tokens of the earlier blocks;
- ``M_BC`` (clean -> clean): a clean token attends to the clean tokens of its
  own and the earlier blocks;
- a clean token never attends to a noisy one.

Both halves take the positions ``0 .. L - 1``. Written from these
definitions; structures are boolean ``[1, 1, N, N]`` tensors (``[B, 1, N, N]``
when they differ per row), True where the query may attend to the key, as
``DiffusionState.attention_structure`` takes them.

:func:`two_stream_structure` is the general form: blocks are replaced by any
integer groups per position (the sets of an order, for instance), and the
clean stream may follow other ranks than the groups (the positions themselves
for a clean stream that is causal token by token).
"""

import operator

import torch
from torch import Tensor

__all__ = [
    "block_causal_structure",
    "block_diffusion_structure",
    "block_ids",
    "block_masked_nll",
    "two_stream_position_ids",
    "two_stream_structure",
]


def block_ids(
    length: int, block_size: int, *, device: torch.device | None = None
) -> Tensor:
    """The block of each position, ``[L]`` long: ``position // block_size``.

    Raises:
        ValueError: If ``block_size`` is below 1 or ``length`` is not a whole
            number of blocks.
    """
    length, block_size = operator.index(length), operator.index(block_size)
    if block_size < 1 or length < 1 or length % block_size != 0:
        raise ValueError(
            f"the length {length} must be a whole number of blocks of block_size "
            f"{block_size} (at least 1)"
        )
    return torch.arange(length, device=device) // block_size


def block_causal_structure(
    length: int, block_size: int, *, device: torch.device | None = None
) -> Tensor:
    """``[1, 1, L, L]``: each position attends to its own and the earlier
    blocks (the clean stream of training, and a model call on the clean
    prefix followed by the block being generated)."""
    block = block_ids(length, block_size, device=device)
    return (block[None, :] <= block[:, None])[None, None]


def block_diffusion_structure(
    length: int, block_size: int, *, device: torch.device | None = None
) -> Tensor:
    """``[1, 1, 2L, 2L]``: the structure of the two-stream input ``x_t (+) x``
    (Suppl. B.6: ``M_BD``, ``M_OBC``, ``M_BC``). Every query may attend to its
    own key. It is :func:`two_stream_structure` with the blocks as groups."""
    return two_stream_structure(block_ids(length, block_size, device=device)[None])


def two_stream_structure(groups: Tensor, clean_ranks: Tensor | None = None) -> Tensor:
    """``[B, 1, 2L, 2L]`` (``B`` is 1 when both arguments have one row): the
    structure of a two-stream input, the noisy copy (positions ``0 .. L - 1``)
    followed by the clean copy (``L .. 2L - 1``) of a sequence of ``L``
    positions.

    - A noisy query attends to the noisy keys of its own group
      (``groups[j] == groups[i]``) and to the clean keys of the earlier
      groups (``groups[j] < groups[i]``).
    - A clean query attends to the clean keys whose rank is at most its own
      (``clean_ranks[j] <= clean_ranks[i]``); without ``clean_ranks`` the
      ranks are the groups.
    - A clean query never attends to a noisy key.

    Every query may attend to its own key. With the blocks as groups
    (``block_ids(L, L')[None]``) this is block diffusion's structure
    (:func:`block_diffusion_structure`); with the positions as clean ranks
    (``torch.arange(L)[None]``) the clean stream is causal token by token:
    each clean position sees the clean positions up to itself, as in a
    causal call on the clean sequence.

    Args:
        groups: ``[B, L]`` or ``[1, L]`` integers, the group of each position.
        clean_ranks: ``[B, L]`` or ``[1, L]`` integers, or ``None`` (the
            groups). Either argument may have one row when the other has
            ``B``.

    Raises:
        TypeError: If an argument is not an integer tensor (``bool`` is not
            an integer here).
        ValueError: If an argument is not two-dimensional with at least one
            position, or the two differ in length, or in rows when neither
            has one.
    """
    _check_ranks("groups", groups)
    ranks = groups if clean_ranks is None else clean_ranks
    if clean_ranks is not None:
        _check_ranks("clean_ranks", clean_ranks)
        rows = {int(groups.shape[0]), int(clean_ranks.shape[0])}
        if groups.shape[1] != clean_ranks.shape[1] or (
            len(rows) == 2 and 1 not in rows
        ):
            raise ValueError(
                f"groups {tuple(groups.shape)} and clean_ranks "
                f"{tuple(clean_ranks.shape)} must have the same length and the "
                "same number of rows, or one row"
            )
    query, key = groups[:, :, None], groups[:, None, :]
    noisy_noisy = key == query
    noisy_clean = key < query
    clean_clean = ranks[:, None, :] <= ranks[:, :, None]
    batch = max(int(groups.shape[0]), int(ranks.shape[0]))
    length = int(groups.shape[1])
    size = (batch, length, length)
    top = torch.cat([noisy_noisy.expand(size), noisy_clean.expand(size)], dim=2)
    bottom = torch.cat(
        [torch.zeros_like(top[:, :, :length]), clean_clean.expand(size)], dim=2
    )
    return torch.cat([top, bottom], dim=1)[:, None]


def _check_ranks(name: str, value: Tensor) -> None:
    if (
        not isinstance(value, Tensor)
        or value.dtype == torch.bool
        or value.is_floating_point()
        or value.is_complex()
    ):
        raise TypeError(f"{name} must be an integer tensor")
    if value.dim() != 2 or value.shape[1] < 1:
        raise ValueError(
            f"{name} has shape {tuple(value.shape)}; it must be [B, L] or [1, L] "
            "with L at least 1"
        )


def two_stream_position_ids(
    length: int, *, device: torch.device | None = None
) -> Tensor:
    """``[1, 2L]``: the positions ``0 .. L - 1`` for each half of the two-stream
    input, which both halves share."""
    positions = torch.arange(operator.index(length), device=device)
    return torch.cat([positions, positions])[None]


def block_masked_nll(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    mask_token_id: int,
    block_size: int,
    scored: Tensor | None = None,
) -> Tensor:
    """``-sum log p(x0)`` over the masked, scored positions of each block,
    ``[B, L / block_size]``.

    The per-position terms are those of
    :func:`dlmkit.functional.masked.masked_nll` (zero where a position is not
    counted), summed within each block.

    Args:
        log_probs: Log-probabilities over clean tokens, ``[B, L, V]``.
        x0: Clean tokens, ``[B, L]``.
        xt: Corrupted tokens, ``[B, L]``; only positions masked here count.
        mask_token_id: Id of the mask token.
        block_size: Positions per block; ``L`` must be a whole number of
            blocks.
        scored: ``[B, L]`` bool; positions where it is False are not counted.

    Raises:
        ValueError: If ``L`` is not a whole number of blocks.
    """
    batch, length = x0.shape
    num_blocks = block_ids(length, block_size).shape[0] // block_size
    nll = -log_probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
    counted = xt == mask_token_id
    if scored is not None:
        counted = counted & scored
    # where (not multiplication) keeps inf at ignored positions out of the sum.
    terms = torch.where(counted, nll, 0.0)
    return terms.view(batch, num_blocks, block_size).sum(dim=-1)
