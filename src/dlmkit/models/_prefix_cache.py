"""The bookkeeping of the cache of a clean prefix (private): reading and
checking the shape of a transformers ``DynamicCache``, and cutting its layers
back to given lengths.

The cache is transformers' own; DLMKit keeps no record of it. Every layer
must be a plain ``DynamicLayer`` (a layer with a window or one that
quantises its keys and values crops differently or changes the values),
unless the network declares other classes in ``cache_layer_types``: the
DiffusionGemma network takes transformers' own cache built from its
configuration, whose sliding layers keep the last ``sliding_window - 1``
positions and report every position written, and cannot be cut back once
they report ``sliding_window`` positions or more (``crop`` raises
``RuntimeError``).

Also what the networks that take the cache share: the check of a cache in a
network's own call, the refusal of one under gradient checkpointing,
and, for the ports that run a transformers backbone,
the rotary embeddings under which they take it and the call of the backbone
with it.
"""

from collections.abc import Mapping
from typing import Any, cast

import torch
from torch import nn
from transformers import Cache, DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.modeling_layers import GradientCheckpointingLayer

from dlmkit.exceptions import IncompatibleComponentsError

CACHE_ROPE_TYPES = ("default", "yarn")
"""The rotary embeddings of transformers under which a port with a
transformers backbone takes the cache: their frequencies are fixed by the
configuration. ``"dynamic"`` rewrites them from the largest position of a
call and ``"longrope"`` switches them when a call passes the original
length, so keys cached by one call would not be those of another; the other
kinds are not declared until they are tested."""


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


def check_cache(
    cache: object,
    batch: int,
    layer_types: tuple[type[DynamicLayer], ...] = (DynamicLayer,),
) -> int:
    """The length of the prefix that ``cache`` holds, after checking its
    shape: a ``DynamicCache`` whose layers are each of one of the classes
    ``layer_types`` (the network's ``cache_layer_types``; the plain
    ``DynamicLayer`` by default), of one length, written for ``batch`` rows.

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
        if type(layer) not in layer_types:
            if layer_types == (DynamicLayer,):
                raise ValueError(
                    f"layer {index} of the cache is a {type(layer).__name__}; the "
                    "cache of a prefix takes DynamicLayer layers only (a layer with "
                    "a window or quantised keys and values crops differently or "
                    "changes them), as DynamicCache() builds without a configuration"
                )
            names = ", ".join(kind.__name__ for kind in layer_types)
            raise ValueError(
                f"layer {index} of the cache is a {type(layer).__name__}; the "
                f"network takes layers of the classes {names} only"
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


def check_committed(cache: DynamicCache, start: int, end: int) -> None:
    """After the network's call, before the layers are cut back to ``end``:
    when the call commits positions (``end > start``), check that they were
    written, so that a commit never leaves the cache shorter than ``end``
    without an error. Nothing is checked when ``end == start``: a call that
    commits nothing need not have written anything.

    Only lengths are checked, and only at least one layer: the model does
    not know the network's number of attention layers (the network checks
    it), nor whether the positions written are the right ones.

    Raises:
        ValueError: If the cache has no layer, or a layer holds fewer than
            ``end`` positions.
    """
    if end <= start:
        return
    lengths = layer_lengths(cache)
    if not lengths:
        raise ValueError(
            f"commit_until={end} commits the positions {start} .. {end - 1}, but "
            "after the network's call the cache has no layer, so they were not "
            "written"
        )
    for index, length in enumerate(lengths):
        if length < end:
            raise ValueError(
                f"commit_until={end} commits the positions {start} .. {end - 1}, "
                f"but after the network's call layer {index} of the cache holds "
                f"{length} positions, fewer than the commit point {end}, so not "
                "every committed position was written"
            )


def network_prefix_length(cache: object, layers: int, network: str) -> int:
    """For a network's own call with ``cache``: the number of positions it
    holds, after checking that it is a ``DynamicCache`` and, when it holds
    any, that it has one layer per attention layer of the network
    (``layers``; ``network`` names it in the message).

    Raises:
        TypeError: If ``cache`` is not a ``DynamicCache``.
        ValueError: If the layers hold different numbers of positions, or
            positions in another number of layers than ``layers``.
    """
    if not isinstance(cache, DynamicCache):
        raise TypeError(
            f"cache must be a transformers DynamicCache, got {type(cache).__name__}"
        )
    past = prefix_length(cache)
    if past > 0 and len(cache.layers) != layers:
        raise ValueError(
            f"the cache holds {past} positions in {len(cache.layers)} layers, "
            f"and {network} has {layers} attention layers; use the cache "
            "written by this network"
        )
    return past


def rope_type(config: object) -> object:
    """The kind of rotary embedding of a transformers configuration
    (``rope_parameters["rope_type"]``), or None when it names none."""
    parameters = getattr(config, "rope_parameters", None)
    return parameters.get("rope_type") if isinstance(parameters, Mapping) else None


def takes_cache_rope(config: object) -> bool:
    """Whether the configuration's rotary embedding is one under which a
    port takes the cache (:data:`CACHE_ROPE_TYPES`)."""
    return rope_type(config) in CACHE_ROPE_TYPES


def check_cache_rope(config: object, network: str) -> None:
    """Refuse a cache under a rotary embedding that is not in
    :data:`CACHE_ROPE_TYPES` (``network`` names the network in the message).

    Raises:
        ValueError: If the configuration's rotary embedding is another.
    """
    if not takes_cache_rope(config):
        raise ValueError(
            f"{network} with the rotary embedding {rope_type(config)!r} does not "
            f"take a cache; only {' and '.join(map(repr, CACHE_ROPE_TYPES))} do: "
            "'dynamic' and 'longrope' change their frequencies with the positions "
            "of a call, so cached keys would not be those of another call, and "
            "the other kinds have not been tested with a cache"
        )


def refuse_checkpointed_cache(module: nn.Module, *, readers: bool = False) -> None:
    """Refuse a call with a cache when a layer of ``module`` would checkpoint
    its call and so not use the cache correctly.

    A transformers ``GradientCheckpointingLayer`` checkpoints its call when
    checkpointing is enabled on it, in training mode, with gradients enabled:

    - it then runs without the cache it is given, unless its class says that
      it only reads the cache (``_can_checkpoint_with_cache``), because the
      recomputation in the backward pass would write to the cache again. The
      positions given would be computed without the cached ones, in some
      calls without an error;
    - a layer that only reads the cache keeps it, and reads it again in the
      backward pass. By then the cache may hold other positions (``predict``
      cuts back what a call does not commit, and a later call appends), and
      the backward pass fails or gives wrong gradients. Such layers are
      refused with ``readers=True``.

    Whatever the cache holds: an empty one would not be written, or be read
    after it was cut back. The check is conservative: it looks at every
    ``GradientCheckpointingLayer`` inside ``module``, one at a time (they may
    be enabled separately), and not at whether that layer runs or receives
    the cache, so ``module`` should hold the layers that do.

    Raises:
        IncompatibleComponentsError: If there is such a layer.
    """
    if not torch.is_grad_enabled():
        return
    for layer in module.modules():
        if not (
            isinstance(layer, GradientCheckpointingLayer)
            and layer.gradient_checkpointing
            and layer.training
        ):
            continue
        if not layer._can_checkpoint_with_cache:
            why = (
                f"transformers runs a checkpointed layer ({type(layer).__name__}) "
                "without the cache, so the positions given would be computed "
                "without the cached ones"
            )
        elif readers:
            why = (
                f"a checkpointed layer ({type(layer).__name__}) reads the cache "
                "again in the backward pass, when it may hold other positions"
            )
        else:
            continue
        raise IncompatibleComponentsError(
            "a cache cannot be used with gradient checkpointing in training mode "
            f"with gradients enabled: {why}. Call the model in evaluation mode "
            "(model.eval()) or under torch.no_grad(), turn checkpointing off "
            "(activation_checkpointing_disable()), or call without a cache"
        )


def call_backbone(backbone: nn.Module, cache: Cache | None, **inputs: Any) -> Any:
    """``backbone(**inputs)``, with ``cache`` when one is given (the call
    without a cache is unchanged).

    transformers' attention appends the new keys and values to a cache it
    is given whatever ``use_cache`` says, as the ports need.

    Raises:
        IncompatibleComponentsError: If a layer of the backbone would run
            without the cache (:func:`refuse_checkpointed_cache`), before the
            backbone runs.
    """
    if cache is None:
        return backbone(**inputs)
    refuse_checkpointed_cache(backbone)
    return backbone(**inputs, cache=cache)
