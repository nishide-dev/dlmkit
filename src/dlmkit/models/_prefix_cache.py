"""The bookkeeping of the cache of a clean prefix (private): reading and
checking the shape of a transformers ``DynamicCache``, and cutting its layers
back to given lengths.

The cache is transformers' own; DLMKit keeps no record of it. Every layer
must be a plain ``DynamicLayer``: a layer with a window or one that
quantises its keys and values crops differently or changes the values.
"""

from typing import cast

from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer


def _layers(cache: DynamicCache) -> list[DynamicLayer]:
    """The cache's layers, as the ``DynamicLayer`` that :func:`check_cache`
    makes sure they are (a direct network call is not checked)."""
    return cast(list[DynamicLayer], cache.layers)


def layer_lengths(cache: DynamicCache) -> list[int]:
    """The number of positions each layer holds (0 for a layer that is not
    initialised)."""
    return [layer.get_seq_length() for layer in _layers(cache)]


def prefix_length(cache: DynamicCache) -> int:
    """The number of positions the cache holds, the same in every layer.

    Raises:
        ValueError: If the layers hold different numbers of positions (a
            layer that is not initialised holds none).
    """
    lengths = layer_lengths(cache)
    if len(set(lengths)) > 1:
        raise ValueError(
            f"the cache's layers hold different numbers of positions ({lengths}; "
            "a layer that is not initialised has length 0): a cache of a prefix "
            "holds the same positions in every layer"
        )
    return lengths[0] if lengths else 0


def check_cache(cache: object, batch: int) -> int:
    """The length of the prefix that ``cache`` holds, after checking its
    shape: a ``DynamicCache`` of ``DynamicLayer`` layers of one length,
    written for ``batch`` rows.

    Raises:
        TypeError: If ``cache`` is not a ``DynamicCache``.
        ValueError: If a layer is of another class, the lengths differ, or a
            layer holds another number of rows.
    """
    if not isinstance(cache, DynamicCache):
        raise TypeError(
            "cache must be a transformers DynamicCache (built without a "
            f"configuration), got {type(cache).__name__}"
        )
    for index, layer in enumerate(cache.layers):
        if type(layer) is not DynamicLayer:
            raise ValueError(
                f"layer {index} of the cache is a {type(layer).__name__}; the cache "
                "of a prefix takes DynamicLayer layers only (a layer with a window "
                "or quantised keys and values crops differently or changes them), "
                "as DynamicCache() builds without a configuration"
            )
    length = prefix_length(cache)
    for index, layer in enumerate(_layers(cache)):
        keys = layer.keys
        written = layer.is_initialized and keys is not None and keys.dim() == 4
        if written and keys.shape[0] != batch:
            raise ValueError(
                f"layer {index} of the cache was written for a batch of "
                f"{keys.shape[0]} rows, and the state has {batch}; a cache is "
                "bound to the batch it was first written with: use a new one"
            )
    return length


def restore(cache: DynamicCache, lengths: list[int]) -> None:
    """Cut each layer back to ``lengths[i]`` positions (0 for a layer beyond
    the list, created since), removing only what was added.

    ``crop`` is called with a negative count of at least 1, never with 0 or
    a positive number (whose meaning changed between transformers
    releases). ``DynamicLayer`` appends by concatenation and crops by
    slicing, so the positions kept are the tensors that were there.
    """
    for index, layer in enumerate(_layers(cache)):
        target = lengths[index] if index < len(lengths) else 0
        removed = layer.get_seq_length() - target
        if removed >= 1:
            layer.crop(-removed)
