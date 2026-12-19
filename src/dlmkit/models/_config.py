"""Checks shared by the network configurations (private)."""

import math
from typing import Any, NamedTuple, SupportsFloat

from dlmkit._validation import check_vocab_size, positive_int


def refuse_tied_embeddings(name: str, kwargs: dict[str, Any]) -> None:
    """Default ``tie_word_embeddings`` to False in a configuration's
    ``kwargs``, and refuse True: the model has no output layer that shares
    the input embedding. (transformers' own configurations of networks that
    cannot tie refuse the flag in the same way.)

    Raises:
        ValueError: If ``tie_word_embeddings`` is true.
    """
    kwargs.setdefault("tie_word_embeddings", False)
    if kwargs["tie_word_embeddings"]:
        raise ValueError(
            f"tie_word_embeddings is not supported for {name}: the model has "
            "no output layer that can share the input embedding"
        )


def refuse_causal(name: str, is_causal: object) -> None:
    """Refuse a configuration that makes a bidirectional port causal by
    itself: causal attention is asked for per call, through the attention
    structure. Only the value given at construction is checked; one set
    afterwards (by assignment, or by a keyword of ``from_pretrained`` or
    ``from_dict``, which transformers sets after construction) is not.

    Raises:
        ValueError: If ``is_causal`` is true.
    """
    if is_causal:
        raise ValueError(
            f"is_causal=True is not supported for {name}: the network attends "
            "bidirectionally; to attend causally, give a causal attention "
            "structure (DiffusionState.attention_structure, or a causal "
            "attention_mask in a direct call; for Dream, with "
            "shift_logits=False)"
        )


class Widths(NamedTuple):
    """The checked sizes of a transformer network."""

    vocab_size: int | None
    embedding_dim: int | None
    hidden_size: int
    num_layers: int
    num_heads: int
    dropout: float


def check_dropout(dropout: object) -> float:
    """``dropout`` as a ``float`` in ``[0, 1]``.

    Raises:
        ValueError: If it is not a real number in ``[0, 1]``.
    """
    if isinstance(dropout, bool) or not isinstance(dropout, SupportsFloat):
        raise ValueError(f"dropout must be in [0, 1], got {dropout!r}")
    value = float(dropout)
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout!r}")
    return value


def check_heads(hidden_size: int, num_heads: int) -> None:
    """Require a per-head dimension that is a whole, even number (the rotary
    embedding rotates pairs of coordinates).

    Raises:
        ValueError: If ``hidden_size`` is not divisible by ``num_heads`` or
            the per-head dimension is odd.
    """
    if hidden_size % num_heads != 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
        )
    if (hidden_size // num_heads) % 2 != 0:
        raise ValueError(
            f"the per-head dimension ({hidden_size // num_heads}) must be even "
            "for the rotary position embedding"
        )


def check_widths(
    *,
    vocab_size: object,
    embedding_dim: object,
    hidden_size: object,
    num_layers: object,
    num_heads: object,
    dropout: object,
) -> Widths:
    """Check the sizes of a network that reads tokens or continuous states.

    With ``embedding_dim`` given the network reads continuous states and its
    ``vocab_size`` is ``None``; otherwise ``vocab_size`` is required.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is out of range (see :func:`check_heads` and
            :func:`check_dropout`), or neither ``vocab_size`` nor
            ``embedding_dim`` is given.
    """
    if embedding_dim is not None:
        embedding = positive_int("embedding_dim", embedding_dim)
        vocab = None
    elif vocab_size is None:
        raise ValueError("give vocab_size (tokens) or embedding_dim (continuous)")
    else:
        embedding = None
        vocab = check_vocab_size(vocab_size)
    hidden = positive_int("hidden_size", hidden_size)
    heads = positive_int("num_heads", num_heads)
    check_heads(hidden, heads)
    return Widths(
        vocab_size=vocab,
        embedding_dim=embedding,
        hidden_size=hidden,
        num_layers=positive_int("num_layers", num_layers),
        num_heads=heads,
        dropout=check_dropout(dropout),
    )
