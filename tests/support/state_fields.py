"""Checks of the rules that a network promises when it declares the capability
of an optional state field that has a meaning only at some positions.

Three fields are of this kind, each with the capability of the same name:

- ``target_time``, the target time of a network that takes two times, and
  ``log_snr``, the noise level of a network conditioned on the log
  signal-to-noise ratio: both have a meaning only at the positions whose time
  is positive, and are read by the rule of a time (a single value, one per
  row or one per position);
- ``clean_tokens``, the clean token ids of a network that reads tokens at
  its clean positions besides a continuous state: it has a meaning only at
  the positions whose time is 0, and is one integer id per position.

A network that declares the capability promises that nothing it computes
depends on the field at a position where it has no meaning: neither the
output at any position nor the keys and values it writes to a cache depends
on the value there (random values, NaN and infinities for a time-like field;
ids out of the vocabulary's range and negative ids for the tokens), and, for
a state without a position where the field has a meaning, neither depends
on whether the field is ``None`` or a tensor. A single value, or one per
row, stands at every position of the state, or of its row, and is the value
at each of them: it may change the results only through the positions where
it has a meaning, and a row (or a state) without such a position does not
depend on it at all. ``predict`` cannot check this declaration; the tests of
each declaring network call :func:`check_field_rule` (through the function
named after the field) on it.

Every comparison is bit for bit: the raw outputs (the network's ``logits``)
and the cached keys and values are compared as integers of their width, so a
change of the sign of a zero, or of a NaN's payload, also counts.
"""

import dataclasses
from collections.abc import Callable, Collection
from typing import Any

import torch
from torch import Tensor
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.models import DiffusionLanguageModel
from dlmkit.protocols import _effective_capabilities
from dlmkit.types import DiffusionState

_INTEGERS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}

FORMS = ("per position", "per row", "single")
"""The forms of a time-like field: one value per position (``[B, L]``), one
per row (``[B]``) and a single value (``[]`` or ``[1]``)."""

POSITIVE = "positive"
"""The field has a meaning at the positions whose time is positive."""
ZERO = "zero"
"""The field has a meaning at the positions whose time is 0."""

Replacements = Callable[[Tensor, torch.Generator], dict[str, Tensor]]
"""Given the field as ``[B, L]`` and a generator, the values to put at the
positions where the field has no meaning, by name."""


def time_replacements(given: Tensor, generator: torch.Generator) -> dict[str, Tensor]:
    """Random values, NaN, ``+inf`` and ``-inf``, of the field's dtype."""
    noise = 10 * torch.randn(given.shape, generator=generator, dtype=torch.float64)
    return {
        "random values": noise.to(given.dtype),
        "NaN": torch.full_like(given, float("nan")),
        "+inf": torch.full_like(given, float("inf")),
        "-inf": torch.full_like(given, float("-inf")),
    }


def token_replacements(vocab_size: int) -> Replacements:
    """Random ids of the vocabulary (drawn with the check's seed, which must
    differ from the seed the state's ids were drawn with), the id
    ``vocab_size`` (just out of range), the largest id of the dtype and, for
    a signed dtype, ``-1`` and the smallest id of the dtype."""

    def replacements(given: Tensor, generator: torch.Generator) -> dict[str, Tensor]:
        info = torch.iinfo(given.dtype)
        values = {
            "random ids": torch.randint(
                0, vocab_size, given.shape, generator=generator
            ).to(given.dtype),
            "the id vocab_size": torch.full_like(given, vocab_size),
            "the largest id": torch.full_like(given, info.max),
        }
        if info.min < 0:
            values["-1"] = torch.full_like(given, -1)
            values["the smallest id"] = torch.full_like(given, info.min)
        return values

    return replacements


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


def check_field_rule(
    model: DiffusionLanguageModel,
    state: DiffusionState,
    field: str,
    *,
    prefix: int,
    meaningful: str,
    replacements: Replacements,
    forms: Collection[str] = FORMS,
    taken_forms: Collection[str] | None = None,
    form_equivalence: bool = False,
    meaningful_prefix: bool = False,
    seed: int = 0,
) -> None:
    """Assert that the network of ``model`` follows the rule of the
    capability ``field`` on ``state``, bit for bit.

    ``state`` holds a time per position (``[B, L]``) and the field (a
    tensor; the checks replace its values at the positions where it has no
    meaning, and, when ``forms`` allows, replace it by a single value and by
    one per row). The field has a meaning at the positions whose time is
    positive (``meaningful = POSITIVE``) or 0 (``meaningful = ZERO``). The
    positions before ``prefix`` are all positions where it has none, and
    some later position is one where it has. The time must be per position
    because the rule is about a state that mixes the two kinds of
    positions, which a single time cannot express. For a network that also
    declares ``"prefix_cache"``, the state has ``position_ids`` and a
    structure under which the positions before ``prefix`` do not see later
    ones, so that they can be cached before the others. Checked, for every
    form of the field in ``forms`` that ``predict`` hands a network
    (``[B, L]``; ``[B]``; ``[]`` and ``[1]``, a single value):

    1. Replacing the field at every position where it has no meaning by
       each of ``replacements`` changes neither the raw outputs of an
       uncached call nor, for a network with ``"prefix_cache"``, those of a
       call that writes every position to an empty cache, nor the keys and
       values it writes.
    2. On the state cut to its first ``prefix`` positions (none where the
       field has a meaning), with the time in every form (per position
       ``[B, prefix]``, per row ``[B]``, single ``[1]`` and ``[]``, from the
       cut's own times), ``None`` gives the same raw outputs, keys and
       values as the field in every form of ``forms``, each with every
       replacement (and the state's own values in the form ``[B, prefix]``):
       neither the presence of the field nor its form may change how a state
       is computed where the field has no meaning.
    3. For a network with ``"prefix_cache"``: writing the prefix with the
       field ``None`` and then reading the whole state with any values of the
       field at the prefix gives the same raw outputs, keys and values as
       writing the prefix with those values and reading the same state.
    4. With ``B > 1``, on the state whose first row has no position where
       the field has a meaning (the other rows keep their times): replacing
       the first row's entry of a field per row (``[B]``) by each
       replacement changes no raw output, key or value, in any row.
    5. For a network with ``"prefix_cache"``: a single value (``[]`` and
       ``[1]``) and one per row (``[B]``) also stand at the positions where
       the field has a meaning, so changing them may change the results
       there. But the positions before ``prefix`` see no later position,
       and such a network computes each position outside the attention from
       that position's own inputs, so their raw outputs, keys and values
       must not change when the value changes. The values compared, the
       baseline included, are random values in ``[0, 1]`` drawn here, not
       the state's field (which may hold anything): NaN and infinities would
       also stand at the positions where the field has a meaning, and the
       masked attention multiplies the values of the keys it hides by 0,
       which keeps NaN and infinities. A network without ``"prefix_cache"``
       may compute across positions, so its results at the prefix may
       follow the later positions; this check does not apply to it.
    6. With ``form_equivalence``, for a field meaningful at the positions of
       positive time: on the state whose positions before ``prefix`` are
       given a positive time, a single value and one per row give the same
       raw outputs (and, for a network with ``"prefix_cache"``, keys and
       values) as the same values spread to every position (``[B, L]``):
       without a cache and writing every position, for every network; and,
       for a network with ``"prefix_cache"``, writing the prefix and then
       reading the whole state. The field counts by its value at each
       position, whatever its form.
    7. With ``meaningful_prefix``, for a network with ``"prefix_cache"``: on
       the state whose positions before ``prefix`` are given a time at which
       the field has a meaning (0, or the state's largest time), with the
       state's own values there (which must then be valid values of the
       field), writing the prefix and reading the whole state with the same
       values gives the raw outputs of the positions from ``prefix`` on and
       the keys and values of an uncached call that writes every position,
       within ``torch.testing.assert_close``'s tolerances for their dtype
       (the two are computed with matrices of other shapes, so not bit for
       bit).

    ``taken_forms`` (by default ``forms``) names the forms of the field the
    network takes when some position has a meaning for it. A network that
    refuses the others leaves them out, and checks 4, 5 and 6 then skip
    them. Check 1 needs ``"per position"``. Check 2, where the field has no
    meaning anywhere, always takes every form of ``forms``: there the field
    is not read, so no form may be refused.

    The draws come from a generator seeded with ``seed``.
    """
    batch, length = state.x.shape[0], state.x.shape[1]
    if tuple(state.t.shape) != (batch, length):
        raise ValueError("the check needs a time per position, [B, L]")
    value = getattr(state, field)
    if value is None:
        raise ValueError(f"the check needs a state with a {field}")
    if meaningful not in (POSITIVE, ZERO):
        raise ValueError(f"meaningful must be {POSITIVE!r} or {ZERO!r}")
    taken = set(forms if taken_forms is None else taken_forms)
    if not set(forms) <= set(FORMS) or "per position" not in forms:
        raise ValueError(f"forms must include 'per position' and name only {FORMS}")
    if not taken <= set(forms) or "per position" not in taken:
        raise ValueError(
            f"the forms taken must include 'per position' and name only {FORMS}"
        )
    meaningless = state.t == 0 if meaningful == POSITIVE else state.t > 0
    where = (
        "the positions of time 0"
        if meaningful == POSITIVE
        else "the positions of positive time"
    )
    if not bool(meaningless[:, :prefix].all()) or not 0 < prefix < length:
        before = "0" if meaningful == POSITIVE else "positive"
        raise ValueError(
            f"the time must be {before} before prefix, with 0 < prefix < L"
        )
    if bool(meaningless.all()):
        needed = "positive" if meaningful == POSITIVE else "0"
        raise ValueError(f"the state needs a position whose time is {needed}")
    declaration = _effective_capabilities(model.network, "forward")[0]
    cached = isinstance(declaration, tuple) and "prefix_cache" in declaration
    generator = torch.Generator().manual_seed(seed)
    given = _per_position(value, batch, length)
    replaced = replacements(given, generator)

    def field_is(value: Tensor | None) -> dict[str, Tensor | None]:
        return {field: value}

    # 1. The values where the field has no meaning, in a state with both kinds.
    base = dataclasses.replace(state, **field_is(given))
    expected = _calls(model, base, cached)
    for name, replacement in replaced.items():
        changed = torch.where(meaningless, replacement, given)
        actual = _calls(model, dataclasses.replace(state, **field_is(changed)), cached)
        _same(actual, expected, f"{field} set to {name} at {where}")

    # 2. None or a tensor, in a state without a position where the field has
    # a meaning, in every form.
    cut = _cut(base, prefix)
    times = {
        "per position": cut.t,
        "per row [B]": cut.t[:, 0].clone(),
        "single [1]": cut.t[0, 0].reshape(1),
        "single []": cut.t[0, 0].reshape(()),
    }
    every_form = {
        "a value per position": ("per position", lambda v: v[:, :prefix].clone()),
        "a value per row [B]": ("per row", lambda v: v[:, 0].clone()),
        "a single value [1]": ("single", lambda v: v[0, 0].reshape(1)),
        "a single value []": ("single", lambda v: v[0, 0].reshape(())),
    }
    tensors = {"a value per position, the state's values": given[:, :prefix]}
    for form, (kind, make) in every_form.items():
        if kind in forms:
            for name, replacement in replaced.items():
                tensors[f"{form} set to {name}"] = make(replacement)
    for time_form, time in times.items():
        clean = dataclasses.replace(cut, t=time)
        expected = _calls(model, dataclasses.replace(clean, **field_is(None)), cached)
        for name, tensor in tensors.items():
            actual = _calls(
                model, dataclasses.replace(clean, **field_is(tensor)), cached
            )
            _same(
                actual,
                expected,
                f"{field} None or {name} at {where} only, the time {time_form}",
            )

    # 4. A value per row that stands at positions without a meaning only.
    if batch > 1 and "per row" in taken:
        rows_t = state.t.clone()
        rows_t[0] = 0 if meaningful == POSITIVE else state.t.max()
        per_row = given[:, -1].clone()
        rows = dataclasses.replace(state, t=rows_t, **field_is(per_row))
        expected = _calls(model, rows, cached)
        for name, replacement in replaced.items():
            changed = per_row.clone()
            changed[0] = replacement[0, 0]
            actual = _calls(
                model, dataclasses.replace(rows, **field_is(changed)), cached
            )
            _same(
                actual,
                expected,
                f"{field} per row set to {name} in a row without a meaning for it",
            )

    shared = {
        name: make
        for name, (form, make) in {
            "a single value []": ("single", lambda v: v[0, -1].reshape(())),
            "a single value [1]": ("single", lambda v: v[0, -1].reshape(1)),
            "a value per row [B]": ("per row", lambda v: v[:, -1].clone()),
        }.items()
        if form in taken
    }
    # Finite values only, the baseline included (see the docstring).
    baseline, *draws = [
        torch.rand(given.shape, generator=generator, dtype=torch.float64).to(
            given.dtype
        )
        for _ in range(4)
    ]

    # 6. The field counts by its value at each position, whatever its form.
    equivalent = form_equivalence and meaningful == POSITIVE
    noisy = dataclasses.replace(
        state, t=torch.where(state.t == 0, state.t.max(), state.t)
    )
    if equivalent:
        for form, make in shared.items():
            value = make(baseline)
            spread = _per_position(value, batch, length)
            _same(
                _calls(model, dataclasses.replace(noisy, **field_is(value)), cached),
                _calls(model, dataclasses.replace(noisy, **field_is(spread)), cached),
                f"{field} as {form} and the same values per position",
            )

    if not cached:
        return

    # 5. A single value, or one per row, at a prefix that sees nothing later.
    for form, make in shared.items():
        expected = _calls(
            model, dataclasses.replace(state, **field_is(make(baseline))), cached
        ).first(prefix)
        for index, draw in enumerate(draws):
            changed = dataclasses.replace(state, **field_is(make(draw)))
            _same(
                _calls(model, changed, cached).first(prefix),
                expected,
                f"{field} as {form} set to random value {index}, at the prefix",
            )

    # 3. A prefix written without the field, read with any values there.
    for name, replacement in replaced.items():
        read = dataclasses.replace(
            state, **field_is(torch.where(meaningless, replacement, given))
        )
        without = _write_then_read(model, read, field, prefix, written=None)
        same = _write_then_read(
            model, read, field, prefix, written=getattr(read, field)
        )
        _same(
            without,
            same,
            f"a prefix written without {field}, read with {name} there",
        )

    # 6, under the cache: a cached position is bound by its value.
    if equivalent:
        for form, make in shared.items():
            value = make(baseline)
            spread = _per_position(value, batch, length)
            _same(
                _write_then_read(
                    model,
                    dataclasses.replace(noisy, **field_is(value)),
                    field,
                    prefix,
                    written=value,
                ),
                _write_then_read(
                    model,
                    dataclasses.replace(noisy, **field_is(spread)),
                    field,
                    prefix,
                    written=spread,
                ),
                f"{field} as {form} and the same values per position, cached at "
                "positions of positive time",
            )

    # 7. A cached prefix where the field has a meaning, written and read with
    # the same values, gives the uncached results.
    if meaningful_prefix:
        bound_t = state.t.clone()
        bound_t[:, :prefix] = 0 if meaningful == ZERO else state.t.max()
        bound = dataclasses.replace(state, t=bound_t, **field_is(given))
        uncached = _calls(model, bound, cached)
        written = _write_then_read(model, bound, field, prefix, written=given)
        what = f"a prefix where {field} has a meaning, cached and uncached"
        torch.testing.assert_close(
            written.outputs,
            uncached.outputs[:, prefix:],
            msg=lambda m: f"{what}, raw outputs: {m}",
        )
        for index, pair in enumerate(
            zip(
                written.keys,
                written.values,
                uncached.keys,
                uncached.values,
                strict=True,
            )
        ):
            keys, values, expected_keys, expected_values = pair
            torch.testing.assert_close(
                keys, expected_keys, msg=lambda m, i=index: f"{what}, keys {i}: {m}"
            )
            torch.testing.assert_close(
                values,
                expected_values,
                msg=lambda m, i=index: f"{what}, values {i}: {m}",
            )


def _per_position(value: Tensor, batch: int, length: int) -> Tensor:
    """A field as ``[B, L]``, whatever its form (single, per row, per
    position)."""
    if tuple(value.shape) == (batch, length):
        return value.clone()
    if value.numel() == 1:
        return value.reshape(1, 1).expand(batch, length).clone()
    return value.reshape(batch, 1).expand(batch, length).clone()


def _part(value: Tensor | None, batch: int, length: int, end: int) -> Tensor | None:
    """A field of the state cut to the positions ``0 .. end - 1``: a value
    per position is cut, a single value and one per row stay."""
    if value is None or tuple(value.shape) != (batch, length):
        return value
    return value[:, :end]


def _cut(state: DiffusionState, end: int) -> DiffusionState:
    """The state of the positions ``0 .. end - 1``."""
    batch, length = state.x.shape[0], state.x.shape[1]

    def part(value: Tensor | None) -> Tensor | None:
        return None if value is None else value[:, :end]

    def time_like(value: Tensor | None) -> Tensor | None:
        return _part(value, batch, length, end)

    structure = state.attention_structure
    return DiffusionState(
        x=state.x[:, :end],
        t=state.t[:, :end],
        attention_mask=part(state.attention_mask),
        attention_structure=None if structure is None else structure[..., :end, :end],
        position_ids=part(state.position_ids),
        self_condition=part(state.self_condition),
        target_time=time_like(state.target_time),
        clean_tokens=part(state.clean_tokens),
        log_snr=time_like(state.log_snr),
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
    field: str,
    prefix: int,
    *,
    written: Tensor | None,
) -> _Call:
    """Write the first ``prefix`` positions with the field ``written`` (cut
    to them when it is per position), then read the whole state, committing
    every position."""
    cache = DynamicCache()
    batch, length = state.x.shape[0], state.x.shape[1]
    clean = _cut(state, prefix)
    _raw(
        model,
        dataclasses.replace(clean, **{field: _part(written, batch, length, prefix)}),
        cache=cache,
        commit_until=prefix,
    )
    outputs, _ = _raw(model, state, cache=cache, commit_until=length)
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


def check_log_snr_rule(
    model: DiffusionLanguageModel,
    state: DiffusionState,
    *,
    prefix: int,
    seed: int = 0,
    taken_forms: Collection[str] = FORMS,
) -> None:
    """Assert the rule of ``"log_snr"`` (:func:`check_field_rule`, with checks
    6 and 7): the field has a meaning at the positions of positive time; at
    the positions of time 0 it is replaced by random values, NaN, ``+inf``
    and ``-inf``. The positions before ``prefix`` are at time 0, and the
    state's values there are finite (check 7 gives them a positive time)."""
    check_field_rule(
        model,
        state,
        "log_snr",
        prefix=prefix,
        meaningful=POSITIVE,
        replacements=time_replacements,
        taken_forms=taken_forms,
        form_equivalence=True,
        meaningful_prefix=True,
        seed=seed,
    )


def check_clean_tokens_rule(
    model: DiffusionLanguageModel,
    state: DiffusionState,
    *,
    prefix: int,
    vocab_size: int,
    seed: int = 0,
) -> None:
    """Assert the rule of ``"clean_tokens"`` (:func:`check_field_rule`): the
    field, one integer id per position, has a meaning at the positions of
    time 0; at the positions of positive time it is replaced by random ids
    of the vocabulary of ``vocab_size`` tokens, ids out of its range and
    negative ids. The positions before ``prefix`` are at a positive time, so
    that a prefix written to the cache holds only positions where the field
    has no meaning; check 7 then gives them time 0 and caches them with
    the state's ids there, which must be ids of the vocabulary."""
    check_field_rule(
        model,
        state,
        "clean_tokens",
        prefix=prefix,
        meaningful=ZERO,
        replacements=token_replacements(vocab_size),
        forms=("per position",),
        meaningful_prefix=True,
        seed=seed,
    )
