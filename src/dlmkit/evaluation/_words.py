"""The share of generated words that are frequent in a reference text.

Unigram entropy only shows whether token frequencies have collapsed; this
metric asks whether the generated words are words of the reference. It works
on whitespace-separated text or on token sequences with a separator token,
and the reference counts are an input, so nothing here depends on a dataset.
"""

import math
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import TypeVar

from torch import Tensor

W = TypeVar("W", bound=Hashable)


def text_words(text: str) -> list[str]:
    """The words of ``text``: maximal runs of non-whitespace characters
    (``str.split()`` without arguments)."""
    return text.split()


def token_words(
    tokens: Tensor | Sequence[int], separator_id: int
) -> list[tuple[int, ...]]:
    """The words of a token sequence: maximal runs of tokens other than
    ``separator_id``, as tuples of ids.

    For a character vocabulary whose separator is the space, the words are
    those of :func:`text_words` of the decoded text (as long as the text holds
    no other whitespace).

    Args:
        tokens: A one-dimensional sequence of token ids.
        separator_id: The id that separates words, such as the space.
    """
    ids = tokens.tolist() if isinstance(tokens, Tensor) else list(tokens)
    words: list[tuple[int, ...]] = []
    current: list[int] = []
    for token in ids:
        if token == separator_id:
            if current:
                words.append(tuple(current))
                current = []
        else:
            current.append(token)
    if current:
        words.append(tuple(current))
    return words


def reference_word_counts(corpus: str) -> Counter[str]:
    """How often each word of :func:`text_words` occurs in ``corpus``: the
    reference counts of :func:`frequent_word_share` for text samples."""
    return Counter(text_words(corpus))


def frequent_word_share(
    samples: Iterable[Sequence[W]],
    reference_counts: Mapping[W, int],
    *,
    min_count: int = 5,
    drop_edge_words: bool = True,
) -> float:
    """The share of the samples' words that occur at least ``min_count`` times
    in the reference.

    With ``drop_edge_words`` (the default), the first and the last word of
    every sample are left out, whether or not they are complete: a
    fixed-length sample, or a chunk of a text, may begin or end inside a word.
    A sample of one or two words then contributes nothing. The share is the
    number of remaining words ``w`` with ``reference_counts.get(w, 0) >=
    min_count``, over the number of remaining words, pooled over all samples
    (each word counts once per occurrence).

    Args:
        samples: Each sample as its sequence of words, such as
            :func:`text_words` of a decoded sample or :func:`token_words` of a
            token sequence.
        reference_counts: Occurrences of each word in the reference text,
            such as :func:`reference_word_counts` of it; missing words count
            zero times.
        min_count: The number of occurrences that makes a word frequent.
        drop_edge_words: Leave out the first and last word of each sample.

    Returns:
        A share in ``[0, 1]``, or ``nan`` if no word is left to count.

    Raises:
        ValueError: If ``min_count`` is not positive.
    """
    if min_count < 1:
        raise ValueError(f"min_count must be positive, got {min_count}")
    frequent = total = 0
    for words in samples:
        counted = words[1:-1] if drop_edge_words else words
        total += len(counted)
        frequent += sum(reference_counts.get(word, 0) >= min_count for word in counted)
    if total == 0:
        return math.nan
    return frequent / total
