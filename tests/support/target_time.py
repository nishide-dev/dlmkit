"""A check of the rule that a network declaring ``"target_time"`` promises.

The state's ``target_time`` has a meaning only at a position whose time is
positive. A network that declares the capability promises that nothing it
computes depends on ``target_time`` at a position whose time is 0: neither
the output at any position nor the keys and values it writes to a cache
depends on the value there (NaN and infinities included), and, for a state
without a position of positive time, neither depends on whether the field is
``None`` or a tensor. ``predict`` cannot check this declaration; the tests of
each declaring network call :func:`check_target_time_rule` on it.

Every comparison is bit for bit: the raw outputs (the network's ``logits``)
and the cached keys and values are compared as integers of their width, so a
change of the sign of a zero, or of a NaN's payload, also counts.
"""

import dataclasses
from typing import Any

import torch
from torch import Tensor
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.models import DiffusionLanguageModel
from dlmkit.protocols import _effective_capabilities
from dlmkit.types import DiffusionState

_INTEGERS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@dataclasses.dataclass
class _Call:
    """What one call computed: the raw outputs and, when a cache was written,
    each layer's keys and values."""

    outputs: Tensor
    keys: list[Tensor]
    values: list[Tensor]


def check_target_time_rule(
    model: DiffusionLanguageModel, state: DiffusionState, *, prefix: int, seed: int = 0
) -> None:
    """Assert that the network of ``model`` follows the rule of
    ``"target_time"`` on ``state``, bit for bit.

    ``state`` holds a time per position (``[B, L]``) that is 0 at the
    positions before ``prefix`` and positive at some later position, and a
    ``target_time`` (a tensor; the checks replace its values at the positions
    of time 0). For a network that also declares ``"prefix_cache"``, the
    state has ``position_ids`` and a structure under which the positions
    before ``prefix`` do not see later ones. Checked:

    1. Replacing ``target_time`` at every position of time 0 by random
       values, NaN, ``+inf`` or ``-inf`` changes neither the raw outputs of
       an uncached call nor, for a network with ``"prefix_cache"``, those of
       a call that writes every position to an empty cache, nor the keys and
       values it writes.
    2. On the state cut to its first ``prefix`` positions (every time 0),
       ``target_time=None`` and a tensor (the state's values, random values,
       NaN, ``+inf``, a single value) give the same raw outputs, keys and
       values.
    3. For a network with ``"prefix_cache"``: writing the prefix with
       ``target_time=None`` and then reading the whole state with any values
       of ``target_time`` at the prefix gives the same raw outputs, keys and
       values as writing the prefix with those values and reading the same
       state.

    The draws come from a generator seeded with ``seed``.
    """
    batch, length = state.x.shape[0], state.x.shape[1]
    if tuple(state.t.shape) != (batch, length):
        raise ValueError("the check needs a time per position, [B, L]")
    if state.target_time is None:
        raise ValueError("the check needs a state with a target_time")
    zero = state.t == 0
    if not bool(zero[:, :prefix].all()) or not 0 < prefix < length:
        raise ValueError("the time must be 0 before prefix, with 0 < prefix < L")
    if not bool((~zero).any()):
        raise ValueError("the state needs a position whose time is positive")
    declaration = _effective_capabilities(model.network, "forward")[0]
    cached = isinstance(declaration, tuple) and "prefix_cache" in declaration
    generator = torch.Generator().manual_seed(seed)
    given = _per_position(state.target_time, batch, length)
    noise = 10 * torch.randn(given.shape, generator=generator, dtype=torch.float64)
    replacements: dict[str, Tensor] = {
        "random values": noise.to(given.dtype),
        "NaN": torch.full_like(given, float("nan")),
        "+inf": torch.full_like(given, float("inf")),
        "-inf": torch.full_like(given, float("-inf")),
    }

    # 1. The values at the positions of time 0, in a state with both kinds.
    base = dataclasses.replace(state, target_time=given)
    expected = _calls(model, base, cached)
    for name, replacement in replacements.items():
        changed = torch.where(zero, replacement, given)
        actual = _calls(model, dataclasses.replace(state, target_time=changed), cached)
        _same(actual, expected, f"target_time set to {name} at the positions of time 0")

    # 2. None or a tensor, in a state whose times are all 0.
    clean = _cut(base, prefix)
    expected = _calls(model, dataclasses.replace(clean, target_time=None), cached)
    tensors = {
        "the state's values": given[:, :prefix],
        **{name: value[:, :prefix] for name, value in replacements.items()},
        "a single value": torch.tensor(0.5, dtype=given.dtype),
    }
    for name, value in tensors.items():
        actual = _calls(model, dataclasses.replace(clean, target_time=value), cached)
        _same(actual, expected, f"target_time None or {name} at time 0 only")

    # 3. A prefix written without the field, read with any values there.
    if not cached:
        return
    for name, replacement in replacements.items():
        read = dataclasses.replace(
            state, target_time=torch.where(zero, replacement, given)
        )
        without = _write_then_read(model, read, prefix, written=None)
        same = _write_then_read(model, read, prefix, written=read.target_time)
        _same(
            without,
            same,
            f"a prefix written without target_time, read with {name} there",
        )


def _per_position(value: Tensor, batch: int, length: int) -> Tensor:
    """A target time as ``[B, L]``, whatever its form (single, per row, per
    position)."""
    if tuple(value.shape) == (batch, length):
        return value.clone()
    if value.numel() == 1:
        return value.reshape(1, 1).expand(batch, length).clone()
    return value.reshape(batch, 1).expand(batch, length).clone()


def _cut(state: DiffusionState, end: int) -> DiffusionState:
    """The state of the positions ``0 .. end - 1``."""

    def part(value: Tensor | None) -> Tensor | None:
        return None if value is None else value[:, :end]

    structure = state.attention_structure
    return DiffusionState(
        x=state.x[:, :end],
        t=state.t[:, :end],
        attention_mask=part(state.attention_mask),
        attention_structure=None if structure is None else structure[..., :end, :end],
        position_ids=part(state.position_ids),
        self_condition=part(state.self_condition),
        target_time=part(state.target_time),
    )


def _calls(model: DiffusionLanguageModel, state: DiffusionState, cached: bool) -> _Call:
    """The raw outputs of an uncached call and, with ``cached``, those of a
    call that writes every position to an empty cache, with the keys and
    values it wrote."""
    outputs, _ = _raw(model, state)
    if not cached:
        return _Call(outputs=outputs, keys=[], values=[])
    cache = DynamicCache()
    written, _ = _raw(model, state, cache=cache, commit_until=state.x.shape[1])
    keys, values = _written(cache)
    return _Call(outputs=torch.cat([outputs, written], dim=1), keys=keys, values=values)


def _write_then_read(
    model: DiffusionLanguageModel,
    state: DiffusionState,
    prefix: int,
    *,
    written: Tensor | None,
) -> _Call:
    """Write the first ``prefix`` positions with ``target_time=written`` (cut
    to them), then read the whole state, committing every position."""
    cache = DynamicCache()
    clean = _cut(state, prefix)
    target = None if written is None else written[:, :prefix]
    _raw(
        model,
        dataclasses.replace(clean, target_time=target),
        cache=cache,
        commit_until=prefix,
    )
    outputs, _ = _raw(model, state, cache=cache, commit_until=state.x.shape[1])
    keys, values = _written(cache)
    return _Call(outputs=outputs, keys=keys, values=values)


def _written(cache: DynamicCache) -> tuple[list[Tensor], list[Tensor]]:
    """Each layer's keys and values."""
    keys: list[Tensor] = []
    values: list[Tensor] = []
    for layer in cache.layers:
        assert isinstance(layer, DynamicLayer)
        assert layer.keys is not None and layer.values is not None
        keys.append(layer.keys)
        values.append(layer.values)
    return keys, values


def _raw(
    model: DiffusionLanguageModel, state: DiffusionState, **options: Any
) -> tuple[Tensor, Any]:
    """The network's raw output in ``model.predict(state, **options)``, and
    the prediction."""
    captured: list[Tensor] = []

    def keep(module: Any, inputs: Any, output: Any) -> None:
        captured.append(output.logits)

    handle = model.network.register_forward_hook(keep)
    try:
        with torch.no_grad():
            prediction = model.predict(state, **options)
    finally:
        handle.remove()
    (outputs,) = captured
    return outputs, prediction


def _bits(value: Tensor) -> Tensor:
    return value.contiguous().view(_INTEGERS[value.element_size()])


def _same_bits(actual: Tensor, expected: Tensor, what: str) -> None:
    assert actual.dtype == expected.dtype, f"{what}: dtype"
    assert actual.shape == expected.shape, f"{what}: shape"
    assert torch.equal(_bits(actual), _bits(expected)), f"{what}: the bits differ"


def _same(actual: _Call, expected: _Call, what: str) -> None:
    _same_bits(actual.outputs, expected.outputs, f"{what}, raw outputs")
    assert len(actual.keys) == len(expected.keys), f"{what}: cache layers"
    for index, (keys, values, expected_keys, expected_values) in enumerate(
        zip(actual.keys, actual.values, expected.keys, expected.values, strict=True)
    ):
        _same_bits(keys, expected_keys, f"{what}, keys of layer {index}")
        _same_bits(values, expected_values, f"{what}, values of layer {index}")
