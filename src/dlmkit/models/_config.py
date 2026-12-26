"""Checks shared by the network configurations (private)."""

import math
from collections.abc import Mapping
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


def check_published(
    config: Mapping[str, Any],
    read: frozenset[str],
    refused: Mapping[str, object],
    ignored: frozenset[str],
) -> None:
    """Refuse a publisher's configuration with a field that is neither read,
    nor at the value the port implements, nor known to be irrelevant."""
    for key, expected in refused.items():
        value = config.get(key, expected)
        if value != expected:
            raise ValueError(
                f"the published configuration has {key} = {value!r}; the port "
                f"implements only {expected!r}"
            )
    unknown = sorted(set(config) - read - set(refused) - ignored)
    if unknown:
        raise ValueError(
            f"the published configuration has fields the port does not know: "
            f"{unknown}; they may change the network"
        )


class Widths(NamedTuple):
    """The checked sizes of a transformer network."""

    vocab_size: int | None
    embedding_dim: int | None
    output: str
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


def check_self_condition(self_condition: object, embedding_dim: int | None) -> bool:
    """``self_condition`` as a bool, allowed only for continuous states.

    Raises:
        TypeError: If it is not a bool.
        ValueError: If it is true for a network that reads tokens.
    """
    if not isinstance(self_condition, bool):
        raise TypeError(f"self_condition must be a bool, got {self_condition!r}")
    if self_condition and embedding_dim is None:
        raise ValueError(
            "self_condition needs embedding_dim: the self-conditioning input "
            "is a previous estimate of the clean continuous state"
        )
    return self_condition


def check_widths(
    *,
    vocab_size: object,
    embedding_dim: object,
    hidden_size: object,
    num_layers: object,
    num_heads: object,
    dropout: object,
    output: object = None,
) -> Widths:
    """Check the sizes and the output of a network that reads tokens or
    continuous states.

    Three combinations:

    - Without ``embedding_dim``, the network reads tokens and returns logits
      over ``vocab_size`` (required) tokens; ``output`` is ``"logits"``.
    - With ``embedding_dim`` and ``output`` ``"state"`` (or ``None``), it
      reads continuous states and returns states of the same width; its
      ``vocab_size`` is ``None`` whatever was given.
    - With ``embedding_dim`` and ``output`` ``"logits"``, it reads continuous
      states and returns logits over ``vocab_size`` (required) tokens.

    ``output`` ``None`` (a configuration saved before the field existed)
    stands for the combination's own output.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is out of range (see :func:`check_heads` and
            :func:`check_dropout`), neither ``vocab_size`` nor
            ``embedding_dim`` is given, ``output`` is not ``None``,
            ``"logits"`` or ``"state"``, ``"state"`` is asked of a network
            that reads tokens, or ``"logits"`` of one without ``vocab_size``.
    """
    if output not in (None, "logits", "state"):
        raise ValueError(f"output must be 'logits' or 'state', got {output!r}")
    if embedding_dim is not None:
        embedding = positive_int("embedding_dim", embedding_dim)
        if output == "logits":
            if vocab_size is None:
                raise ValueError(
                    "output 'logits' over continuous states needs vocab_size"
                )
            vocab = check_vocab_size(vocab_size)
            kind = "logits"
        else:
            kind = "state"
            vocab = None
    elif vocab_size is None:
        raise ValueError("give vocab_size (tokens) or embedding_dim (continuous)")
    elif output == "state":
        raise ValueError(
            "a network that reads tokens returns logits; output 'state' needs "
            "embedding_dim"
        )
    else:
        kind = "logits"
        embedding = None
        vocab = check_vocab_size(vocab_size)
    hidden = positive_int("hidden_size", hidden_size)
    heads = positive_int("num_heads", num_heads)
    check_heads(hidden, heads)
    return Widths(
        vocab_size=vocab,
        embedding_dim=embedding,
        output=kind,
        hidden_size=hidden,
        num_layers=positive_int("num_layers", num_layers),
        num_heads=heads,
        dropout=check_dropout(dropout),
    )
