"""A check of the rule that a network declaring ``"target_time"`` promises.

The state's ``target_time`` has a meaning only at a position whose time is
positive. A network that declares the capability promises that nothing it
computes depends on ``target_time`` at a position whose time is 0: neither
the output at any position nor the keys and values it writes to a cache
depends on the value there (NaN and infinities included), and, for a state
without a position of positive time, neither depends on whether the field is
``None`` or a tensor. A single target time, or one per row, stands at every
position of the state, or of its row, and is the value at each of them: it
may change the results only through the positions of positive time where it
stands, and a row (or a state) without a position of positive time does not
depend on it at all. ``predict`` cannot check this
declaration; the tests of each declaring network call
:func:`check_target_time_rule` on it.

Every comparison is bit for bit: the raw outputs (the network's ``logits``)
and the cached keys and values are compared as integers of their width, so a
change of the sign of a zero, or of a NaN's payload, also counts.
"""

import dataclasses
from collections.abc import Collection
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
    """What the calls on one state computed: the raw outputs of the uncached
    call and, when a cache was written, those of the writing call and each
    layer's keys and values."""

    outputs: Tensor
    written: Tensor | None
    keys: list[Tensor]
    values: list[Tensor]

    def first(self, end: int) -> "_Call":
        """What was computed at the positions ``0 .. end - 1`` (the keys and
        values are ``[B, heads, positions, width]``)."""
        return _Call(
            outputs=self.outputs[:, :end],
            written=None if self.written is None else self.written[:, :end],
            keys=[keys[..., :end, :] for keys in self.keys],
            values=[values[..., :end, :] for values in self.values],
        )


TARGET_FORMS = ("per position", "per row", "single")


def check_target_time_rule(
    model: DiffusionLanguageModel,
    state: DiffusionState,
    *,
    prefix: int,
    seed: int = 0,
    target_forms: Collection[str] = TARGET_FORMS,
) -> None:
    """Assert that the network of ``model`` follows the rule of
    ``"target_time"`` on ``state``, bit for bit.

    ``state`` holds a time per position (``[B, L]``) that is 0 at the
    positions before ``prefix`` and positive at some later position, and a
    ``target_time`` (a tensor; the checks replace its values at the positions
    of time 0, and replace it by a single value and by one per row). The time
    must be per position because the rule is about a state that mixes
    positions of time 0 with positions of positive time, which a single time
    cannot express, and because a clean prefix (time 0) followed by noisy
    positions is the form of state that the cache meets. For a network that
    also declares ``"prefix_cache"``, the state has ``position_ids`` and a
    structure under which the positions before ``prefix`` do not see later
    ones. Checked, for every form of the field that ``predict`` hands a
    network (``[B, L]``; ``[B]``; ``[]`` and ``[1]``, a single value):

    1. Replacing ``target_time`` at every position of time 0 by random
       values, NaN, ``+inf`` or ``-inf`` changes neither the raw outputs of
       an uncached call nor, for a network with ``"prefix_cache"``, those of
       a call that writes every position to an empty cache, nor the keys and
       values it writes.
    2. On the state cut to its first ``prefix`` positions (every time 0),
       with the time in every form (per position ``[B, prefix]``, per row
       ``[B]``, single ``[1]`` and ``[]``, all 0), ``target_time=None``
       gives the same raw outputs, keys and values as the field in every
       form (``[B, prefix]``, ``[B]``, ``[1]`` and ``[]``), each with random
       values, NaN, ``+inf`` and ``-inf`` (and the state's own values in the
       form ``[B, prefix]``): neither the presence of the field nor its form
       may change how a state without a positive time is computed.
    3. For a network with ``"prefix_cache"``: writing the prefix with
       ``target_time=None`` and then reading the whole state with any values
       of ``target_time`` at the prefix gives the same raw outputs, keys and
       values as writing the prefix with those values and reading the same
       state.
    4. With ``B > 1``, on the state whose first row is set to time 0 (the
       other rows keep their positive times): replacing the first row's
       entry of a target time per row (``[B]``) by a random value, NaN,
       ``+inf`` or ``-inf`` changes no raw output, key or value, in any row.
       That entry stands at positions of time 0 only.
    5. For a network with ``"prefix_cache"``: a single target time (``[]``
       and ``[1]``) and one per row (``[B]``) also stand at the positions of
       positive time, so changing them may change the results there. But the
       positions before ``prefix`` are at time 0 and see no later position,
       and such a network computes each position outside the attention from
       that position's own inputs, so their raw outputs, keys and values
       must not change when the value changes. The values compared, the
       baseline included, are random times in ``[0, 1]`` drawn here, not the
       state's ``target_time`` (which may hold anything): NaN and
       infinities would also stand at the positions of positive time, where
       the field is a time and the rule says nothing, and the masked
       attention multiplies the values of the keys it hides by 0, which
       keeps NaN and infinities. A network
       without ``"prefix_cache"`` may compute across positions, so its
       results at the prefix may follow the later positions; this check does
       not apply to it.

    ``target_forms`` names the forms of ``target_time`` the network takes
    with a time per position when some time is positive (``"per position"``,
    ``"per row"``, ``"single"``; all by default). A network that refuses the
    others (as one that takes the two times only in the same form) leaves
    them out, and checks 4 and 5 then skip them. Check 1 needs ``"per
    position"``. Check 2, where no time is positive, always takes every
    form: there the field is not read, so no form may be refused.

    The draws come from a generator seeded with ``seed``.
    """
    batch, length = state.x.shape[0], state.x.shape[1]
    if tuple(state.t.shape) != (batch, length):
        raise ValueError("the check needs a time per position, [B, L]")
    if state.target_time is None:
        raise ValueError("the check needs a state with a target_time")
    unknown = set(target_forms) - set(TARGET_FORMS)
    if unknown or "per position" not in target_forms:
        raise ValueError(
            f"target_forms must include 'per position' and name only {TARGET_FORMS}"
        )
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

    # 2. None or a tensor, in a state whose times are all 0, in every form.
    cut = _cut(base, prefix)
    zeros = cut.t.new_zeros
    times = {
        "per position": cut.t,
        "per row [B]": zeros(batch),
        "single [1]": zeros(1),
        "single []": zeros(()),
    }
    every_form = {
        "a value per position": lambda value: value[:, :prefix].clone(),
        "a value per row [B]": lambda value: value[:, 0].clone(),
        "a single value [1]": lambda value: value[0, 0].reshape(1),
        "a single value []": lambda value: value[0, 0].reshape(()),
    }
    tensors = {"a value per position, the state's values": given[:, :prefix]}
    for form, make in every_form.items():
        for name, value in replacements.items():
            tensors[f"{form} set to {name}"] = make(value)
    for time_form, time in times.items():
        clean = dataclasses.replace(cut, t=time)
        expected = _calls(model, dataclasses.replace(clean, target_time=None), cached)
        for name, value in tensors.items():
            actual = _calls(
                model, dataclasses.replace(clean, target_time=value), cached
            )
            _same(
                actual,
                expected,
                f"target_time None or {name} at time 0 only, the time {time_form}",
            )

    # 4. A value per row that stands at positions of time 0 only.
    if batch > 1 and "per row" in target_forms:
        rows_t = state.t.clone()
        rows_t[0] = 0
        per_row = given[:, -1].clone()
        rows = dataclasses.replace(state, t=rows_t, target_time=per_row)
        expected = _calls(model, rows, cached)
        for name, replacement in replacements.items():
            changed = per_row.clone()
            changed[0] = replacement[0, 0]
            actual = _calls(
                model, dataclasses.replace(rows, target_time=changed), cached
            )
            _same(
                actual,
                expected,
                f"target_time per row set to {name} in a row whose times are 0",
            )

    if not cached:
        return

    # 5. A single value, or one per row, at a prefix that sees nothing later.
    forms = {
        name: make
        for name, (form, make) in {
            "a single value []": ("single", lambda value: value[0, -1].reshape(())),
            "a single value [1]": ("single", lambda value: value[0, -1].reshape(1)),
            "a value per row [B]": ("per row", lambda value: value[:, -1].clone()),
        }.items()
        if form in target_forms
    }
    # Finite times only, the baseline included (see the docstring).
    baseline, *times = [
        torch.rand(given.shape, generator=generator, dtype=torch.float64).to(
            given.dtype
        )
        for _ in range(4)
    ]
    for form, make in forms.items():
        expected = _calls(
            model, dataclasses.replace(state, target_time=make(baseline)), cached
        ).first(prefix)
        for index, time in enumerate(times):
            changed = dataclasses.replace(state, target_time=make(time))
            _same(
                _calls(model, changed, cached).first(prefix),
                expected,
                f"target_time as {form} set to random time {index}, at the prefix",
            )

    # 3. A prefix written without the field, read with any values there.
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
        return _Call(outputs=outputs, written=None, keys=[], values=[])
    cache = DynamicCache()
    written, _ = _raw(model, state, cache=cache, commit_until=state.x.shape[1])
    keys, values = _written(cache)
    return _Call(outputs=outputs, written=written, keys=keys, values=values)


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
    return _Call(outputs=outputs, written=None, keys=keys, values=values)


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
    assert (actual.written is None) == (expected.written is None), what
    if actual.written is not None and expected.written is not None:
        _same_bits(
            actual.written, expected.written, f"{what}, raw outputs of the write"
        )
    assert len(actual.keys) == len(expected.keys), f"{what}: cache layers"
    for index, (keys, values, expected_keys, expected_values) in enumerate(
        zip(actual.keys, actual.values, expected.keys, expected.values, strict=True)
    ):
        _same_bits(keys, expected_keys, f"{what}, keys of layer {index}")
        _same_bits(values, expected_values, f"{what}, values of layer {index}")
