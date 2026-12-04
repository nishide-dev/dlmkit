"""Entropy of generated tokens, a check for degenerate (repetitive) samples."""

import torch
from torch import Tensor


def unigram_entropy(tokens: Tensor, vocab_size: int) -> Tensor:
    """Entropy, in nats, of the empirical distribution of token ids.

    All positions of all sequences are pooled into one distribution.

    Args:
        tokens: Token ids of any shape, with values in ``[0, vocab_size)``.
        vocab_size: Number of token ids.

    Returns:
        Scalar float32 tensor in ``[0, ln vocab_size]``.

    Raises:
        ValueError: If ``tokens`` is empty or holds an id outside the vocabulary.
    """
    if tokens.numel() == 0:
        raise ValueError("tokens is empty")
    if bool(((tokens < 0) | (tokens >= vocab_size)).any()):
        raise ValueError(f"tokens must be in [0, {vocab_size})")
    counts = torch.bincount(tokens.flatten(), minlength=vocab_size)
    probs = counts.float() / tokens.numel()
    return torch.special.entr(probs).sum()


_SIGNED_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


def sequence_unigram_entropy(tokens: Tensor) -> Tensor:
    """Entropy, in nats, of the empirical distribution of ids in each row.

    Row ``i`` gives ``-sum_k p_ik ln p_ik``, where ``p_ik`` is the share of the
    row's ``L`` positions that hold id ``k``. Unlike :func:`unigram_entropy`,
    rows are separate distributions. Every position counts and ids are counted
    as given (no vocabulary check): which ids to count is the caller's choice.

    Args:
        tokens: Ids of shape ``[N, L]``, with ``N >= 1`` and ``L >= 1``, of a
            signed integer dtype (int8, int16, int32 or int64).

    Returns:
        Float64 tensor of shape ``[N]``, each value in ``[0, ln L]``.

    Raises:
        ValueError: If ``tokens`` is not a two-dimensional tensor of a signed
            integer dtype with at least one row and one column.
    """
    if tokens.dim() != 2:
        raise ValueError(f"tokens must have shape [N, L], got {tuple(tokens.shape)}")
    if tokens.dtype not in _SIGNED_INTEGER_DTYPES:
        raise ValueError(
            f"tokens must have a signed integer dtype {_SIGNED_INTEGER_DTYPES}, "
            f"got {tokens.dtype}"
        )
    num_rows, length = tokens.shape
    if num_rows == 0 or length == 0:
        raise ValueError(f"tokens must not be empty, got shape {tuple(tokens.shape)}")
    entropies = []
    for row in tokens:
        counts = torch.unique(row, return_counts=True)[1]
        probs = counts.to(torch.float64) / length
        entropies.append(torch.special.entr(probs).sum())
    return torch.stack(entropies)
