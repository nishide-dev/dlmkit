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
definitions; structures are boolean ``[1, 1, N, N]`` tensors, True where the
query may attend to the key, as ``DiffusionState.attention_structure``
takes them.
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
    own key."""
    block = block_ids(length, block_size, device=device)
    query, key = block[:, None], block[None, :]
    noisy_noisy = query == key
    noisy_clean = key < query
    clean_clean = key <= query
    top = torch.cat([noisy_noisy, noisy_clean], dim=1)
    bottom = torch.cat([torch.zeros_like(clean_clean), clean_clean], dim=1)
    return torch.cat([top, bottom], dim=0)[None, None]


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
