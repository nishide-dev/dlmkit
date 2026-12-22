"""The clean tokens and the log signal-to-noise ratio: the optional state fields
``clean_tokens`` and ``log_snr`` and the network capabilities of the same
names.

A network that reads the token ids of its clean positions besides a
continuous state takes them from ``clean_tokens`` (one integer id per
position, with a meaning only at the positions whose time is 0); a network
conditioned on the noise level as a log signal-to-noise ratio takes it from
``log_snr`` (read by the rule of a time, with a meaning only at the
positions whose time is positive). ``predict`` passes each field, as the
keyword of its name, only to a network that declares the capability and only
when the field is set, without and with the cache of a clean prefix (cut to
the positions after the cache when it is per position), and never changes
its dtype; it refuses a state that carries one for any other network. A
declaring network depends on nothing of the field at the positions where it
has no meaning (checked by ``tests/support/state_fields.py``, exercised
here on small test-only networks).
"""

import dataclasses
import math
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import DDiTModel, DiffusionLanguageModel
from dlmkit.models.diffusion_language_model.modeling_diffusion_language_model import (
    check_assembly,
)
from dlmkit.models.presets import bd3lm_config, flung_config, sedd_config
from dlmkit.protocols import NETWORK_CAPABILITIES
from dlmkit.types import DiffusionState
from tests.models.test_prefix_cache import FLOAT64_ATOL
from tests.support.state_fields import check_clean_tokens_rule, check_log_snr_rule

V = 32
MASK = V - 1
SIZES: dict[str, Any] = {
    "hidden_size": 32,
    "num_layers": 2,
    "num_heads": 2,
    "cond_dim": 16,
    "dropout": 0.0,
}
B, L, BLOCK, PREFIX = 2, 12, 4, 8
FIELDS = ("clean_tokens", "log_snr")
INTEGER_DTYPES = [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8]


def _per_position(value: Tensor, batch: int, length: int) -> Tensor:
    if value.dim() == 2 and value.shape[1] == length and length > 1:
        return value
    if value.numel() == 1:
        return value.reshape(1, 1).expand(batch, length)
    return value.reshape(batch, 1).expand(batch, length)


class _FieldsDDiT(DDiTModel):
    """A DDiT that adds a term of each field to each position's token
    embedding, so that it reaches that position's keys and values; records
    what it receives.

    The term of ``clean_tokens`` is a row of a random table picked by the id,
    at the positions of time 0. ``clean_mode`` chooses how the others are
    treated: ``"select"`` replaces their ids by 0 before the lookup and
    chooses per position (the rule holds); ``"everywhere"`` adds the row of
    every position's id (taken modulo the vocabulary size); ``"presence"``
    selects as ``"select"`` but also adds a constant whenever the field is
    given; ``"lookup_first"`` looks every id up before choosing, so an id out
    of the table's range raises.

    The term of ``log_snr`` is the value times a random direction, at the
    positions of positive time. ``snr_mode`` chooses how the others are
    treated: ``"select"`` chooses per position (the rule holds);
    ``"multiply"`` multiplies the term by ``t > 0`` (NaN and infinities
    survive); ``"everywhere"`` adds the term at every position;
    ``"presence"`` selects but also adds a constant whenever the field is
    given; ``"per_row"`` and ``"single_mixed"`` add the term of a value per
    row, or of a single value, at every position when some time is
    positive; ``"form_dependent"`` selects but adds a constant at the
    positions of positive time when the value is not per position (the same
    values in another form give another result)."""

    clean_mode: str
    caching: bool = True
    snr_mode: str
    table: Tensor
    direction: Tensor
    received: dict[str, list[Tensor | None]]
    keyword_given: dict[str, list[bool]]

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        names = (*base.fget(self), *FIELDS)  # ty: ignore[not-callable] - a property's getter, always set here
        return names if self.caching else tuple(n for n in names if n != "prefix_cache")

    def forward(self, *args: Any, **kwargs: Any):
        # Read from kwargs, so that an omitted keyword and an explicit None
        # are told apart.
        for name in FIELDS:
            self.keyword_given[name].append(name in kwargs)
        clean: Tensor | None = kwargs.pop("clean_tokens", None)
        snr: Tensor | None = kwargs.pop("log_snr", None)
        self.received["clean_tokens"].append(clean)
        self.received["log_snr"].append(snr)
        if clean is None and snr is None:
            return super().forward(*args, **kwargs)
        time: Tensor = kwargs["timestep"]

        def add(module: nn.Module, inputs: Any, output: Tensor) -> Tensor:
            batch, length = output.shape[0], output.shape[1]
            t = _per_position(time, batch, length)[..., None]
            if clean is not None:
                output = output + self._clean_term(clean, t == 0, output.dtype)
            if snr is not None:
                output = output + self._snr_term(snr, t, output.dtype)
            return output

        handle = self.embedding.register_forward_hook(add)
        try:
            return super().forward(*args, **kwargs)
        finally:
            handle.remove()

    def _clean_term(self, ids: Tensor, clean: Tensor, dtype: torch.dtype) -> Tensor:
        table, mode = self.table.to(dtype), self.clean_mode
        zero = torch.zeros((), dtype=dtype)
        if mode == "everywhere":
            return table[ids.long().remainder(V)]
        if mode == "lookup_first":
            return torch.where(clean, table[ids.long()], zero)
        safe = torch.where(clean[..., 0], ids.long(), 0)
        term = torch.where(clean, table[safe], zero)
        if mode == "presence":
            term = term + self.direction.to(dtype)
        return term

    def _snr_term(self, snr: Tensor, t: Tensor, dtype: torch.dtype) -> Tensor:
        batch, length = t.shape[0], t.shape[1]
        direction, mode = self.direction.to(dtype), self.snr_mode
        term = _per_position(snr, batch, length)[..., None].to(dtype) * direction
        positive = bool((t > 0).any())
        leaks = (
            mode == "per_row" and snr.dim() == 1 and snr.numel() > 1 and positive
        ) or (mode == "single_mixed" and snr.numel() == 1 and positive)
        if mode == "multiply":
            term = term * (t > 0)
        elif mode != "everywhere" and not leaks:
            term = torch.where(t > 0, term, torch.zeros_like(term))
        if mode == "presence":
            term = term + direction
        if mode == "form_dependent" and snr.dim() < 2:
            term = term + torch.where(t > 0, direction, torch.zeros_like(direction))
        return term


def _model(
    clean_mode: str = "select",
    snr_mode: str = "select",
    *,
    declare: bool = True,
    caching: bool = True,
) -> DiffusionLanguageModel:
    """The DDiT network without time conditioning (blocks of 4), in float64
    with nonzero random weights; ``declare=False`` keeps the class that
    declares neither capability, ``caching=False`` leaves ``"prefix_cache"``
    out of the declaration (the computation is the same)."""
    config = bd3lm_config(block_size=BLOCK, vocab_size=V, **SIZES)
    # The initialisation draws from the global generator before the weights
    # are replaced.
    torch.manual_seed(0)
    model = DiffusionLanguageModel(config)
    generator = torch.Generator().manual_seed(0)
    scale = 0.2 * math.sqrt(32 / SIZES["hidden_size"])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)
    model = model.to(torch.float64).eval()
    if declare:
        # The same weights and configuration, under the class that declares
        # the capabilities.
        model.network.__class__ = _FieldsDDiT
        network = _network(model)
        network.clean_mode = clean_mode
        network.snr_mode = snr_mode
        network.table = torch.randn(
            V, SIZES["hidden_size"], generator=generator, dtype=torch.float64
        )
        network.direction = torch.randn(
            SIZES["hidden_size"], generator=generator, dtype=torch.float64
        )
        network.caching = caching
        network.received = {name: [] for name in FIELDS}
        network.keyword_given = {name: [] for name in FIELDS}
    return model


def _network(model: DiffusionLanguageModel) -> _FieldsDDiT:
    return cast(_FieldsDDiT, model.network)


def _tokens(seed: int = 0) -> Tensor:
    return torch.randint(0, MASK, (B, L), generator=torch.Generator().manual_seed(seed))


def _state(
    *,
    clean_tokens: Tensor | None = None,
    log_snr: Tensor | None = None,
    seed: int = 0,
    clean_until: int = PREFIX,
    noisy_first: bool = False,
) -> DiffusionState:
    """Clean tokens at time 0 before ``clean_until`` and partly masked tokens
    at time 0.5 after it, under the block-causal structure; with
    ``noisy_first``, the noisy positions come first and the clean ones
    after."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, MASK, (B, L), generator=generator)
    noisy = torch.zeros(B, L, dtype=torch.bool)
    if noisy_first:
        noisy[:, :clean_until] = True
    else:
        noisy[:, clean_until:] = True
    tokens[noisy & (torch.rand(B, L, generator=generator) < 0.5)] = MASK
    t = torch.where(noisy, 0.5, 0.0).to(torch.float64)
    return DiffusionState(
        x=tokens,
        t=t,
        attention_structure=block_causal_structure(L, BLOCK),
        position_ids=torch.arange(L)[None],
        clean_tokens=clean_tokens,
        log_snr=log_snr,
    )


def _log_snr(seed: int = 1) -> Tensor:
    """A log-SNR per position: -1.5 after the prefix, random values at the
    prefix."""
    generator = torch.Generator().manual_seed(seed)
    value = 10 * torch.randn(B, L, generator=generator, dtype=torch.float64)
    value[:, PREFIX:] = -1.5
    return value


def _clean_tokens(seed: int = 2) -> Tensor:
    """Clean token ids per position (any ids of the vocabulary)."""
    return torch.randint(0, V, (B, L), generator=torch.Generator().manual_seed(seed))


def _log_probs(
    model: DiffusionLanguageModel, state: DiffusionState, **options: Any
) -> Tensor:
    with torch.no_grad():
        log_probs = model.predict(state, **options).log_probs
    assert log_probs is not None
    return log_probs


def _raw(model: DiffusionLanguageModel, state: DiffusionState) -> Tensor:
    """The network's raw output in ``model.predict(state)``: SUBS copies an
    unmasked token, so its log-probabilities do not show the clean
    positions' output."""
    captured: list[Tensor] = []
    handle = model.network.register_forward_hook(
        lambda module, inputs, output: captured.append(output.logits)
    )
    try:
        _log_probs(model, state)
    finally:
        handle.remove()
    (raw,) = captured
    return raw


def _close(actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=FLOAT64_ATOL)


# --- the fields ------------------------------------------------------------------


def test_the_fields_are_optional_and_keyword_only() -> None:
    state = DiffusionState(_tokens(), torch.zeros(B))
    assert state.clean_tokens is None and state.log_snr is None
    fields = {f.name: f for f in dataclasses.fields(DiffusionState)}
    assert fields["clean_tokens"].kw_only and fields["log_snr"].kw_only


@pytest.mark.parametrize("dtype", INTEGER_DTYPES, ids=str)
def test_clean_tokens_of_an_integer_dtype_are_accepted(dtype: torch.dtype) -> None:
    ids = torch.zeros(B, L, dtype=dtype)
    state = DiffusionState(_tokens(), torch.zeros(B), clean_tokens=ids)
    assert state.clean_tokens is ids


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bool], ids=str)
def test_clean_tokens_of_another_dtype_are_refused(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match="clean_tokens"):
        DiffusionState(
            _tokens(), torch.zeros(B), clean_tokens=torch.zeros(B, L, dtype=dtype)
        )


@pytest.mark.parametrize("value", [3, [[0] * L] * B], ids=["int", "list"])
def test_clean_tokens_that_are_not_a_tensor_are_refused(value: object) -> None:
    with pytest.raises(TypeError, match="clean_tokens"):
        DiffusionState(_tokens(), torch.zeros(B), clean_tokens=value)  # ty: ignore[invalid-argument-type] - the value the test refuses


@pytest.mark.parametrize(
    "shape", [(B,), (1, L), (B, L - 1), (B, L, 1), (L,), (B + 1, L)], ids=str
)
def test_clean_tokens_of_another_shape_are_refused(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="clean_tokens"):
        DiffusionState(
            _tokens(), torch.zeros(B), clean_tokens=torch.zeros(shape, dtype=torch.long)
        )


@pytest.mark.parametrize(
    "shape", [(), (1,), (1, 1), (B,), (B, 1), (B, 1, 1), (B, L)], ids=str
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_the_shapes_of_a_time_are_accepted_for_log_snr(
    shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    value = torch.zeros(shape, dtype=dtype)
    state = DiffusionState(_tokens(), torch.zeros(B), log_snr=value)
    assert state.log_snr is value


@pytest.mark.parametrize("shape", [(L,), (B + 1,), (B, L - 1), (B, L, 1), (1, L)])
def test_other_shapes_of_log_snr_are_refused(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="log_snr"):
        DiffusionState(_tokens(), torch.zeros(B), log_snr=torch.zeros(shape))


@pytest.mark.parametrize("value", [0.5, [0.5, 0.5]], ids=["float", "list"])
def test_a_log_snr_that_is_not_a_tensor_is_refused(value: object) -> None:
    with pytest.raises(TypeError, match="log_snr"):
        DiffusionState(_tokens(), torch.zeros(B), log_snr=value)  # ty: ignore[invalid-argument-type] - the value the test refuses


def test_a_continuous_state_counts_its_positions() -> None:
    x = torch.zeros(B, L, 3)
    DiffusionState(
        x,
        torch.zeros(B),
        clean_tokens=torch.zeros(B, L, dtype=torch.long),
        log_snr=torch.zeros(B, L),
    )
    with pytest.raises(ValueError, match="clean_tokens"):
        DiffusionState(
            x, torch.zeros(B), clean_tokens=torch.zeros(B, 3, dtype=torch.long)
        )
    with pytest.raises(ValueError, match="log_snr"):
        DiffusionState(x, torch.zeros(B), log_snr=torch.zeros(B, 3))


def test_replace_checks_the_fields_again() -> None:
    state = DiffusionState(_tokens(), torch.zeros(B))
    with pytest.raises(ValueError, match="clean_tokens"):
        dataclasses.replace(state, clean_tokens=torch.zeros(B, L + 1, dtype=torch.long))
    with pytest.raises(ValueError, match="log_snr"):
        dataclasses.replace(state, log_snr=torch.zeros(B, L + 1))


# --- the capabilities and predict without a cache --------------------------------


def test_the_capabilities_are_known_names() -> None:
    assert set(FIELDS) <= set(NETWORK_CAPABILITIES)


def test_predict_passes_the_fields_to_a_network_that_declares_them() -> None:
    model = _model()
    clean, snr = _clean_tokens(), _log_snr()
    state = _state(clean_tokens=clean, log_snr=snr)
    with_fields = _raw(model, state)
    without = _raw(model, dataclasses.replace(state, clean_tokens=None, log_snr=None))
    network = _network(model)
    assert network.received["clean_tokens"][0] is clean
    assert network.received["log_snr"][0] is snr
    assert network.received["clean_tokens"][1] is None
    assert network.received["log_snr"][1] is None
    assert network.keyword_given == {
        "clean_tokens": [True, False],
        "log_snr": [True, False],
    }
    # The clean tokens reach the positions of time 0, the log-SNR those of
    # positive time.
    assert not torch.equal(with_fields[:, :PREFIX], without[:, :PREFIX])
    snr_only = _raw(model, dataclasses.replace(state, clean_tokens=None))
    assert not torch.equal(snr_only[:, PREFIX:], without[:, PREFIX:])


@pytest.mark.parametrize("field", FIELDS)
def test_each_field_is_passed_alone(field: str) -> None:
    model = _model()
    values = {"clean_tokens": _clean_tokens(), "log_snr": _log_snr()}
    _log_probs(model, dataclasses.replace(_state(), **{field: values[field]}))
    network = _network(model)
    other = next(name for name in FIELDS if name != field)
    assert network.keyword_given == {field: [True], other: [False]}


@pytest.mark.parametrize(
    ("given", "passed"),
    [
        ((B, L), (B, L)),
        ((B,), (B,)),
        ((B, 1), (B,)),
        ((B, 1, 1), (B,)),
        ((), ()),
        ((1,), (1,)),
        ((1, 1), (1,)),
    ],
    ids=str,
)
def test_log_snr_reaches_the_network_in_the_form_of_the_time(
    given: tuple[int, ...], passed: tuple[int, ...]
) -> None:
    """As ``t`` does: one per position and a 0-dimensional or ``[1]`` value
    as given, a single value of higher rank as ``[1]``, one per row as
    ``[B]``."""
    model = _model()
    value = torch.full(given, -1.5, dtype=torch.float64)
    _log_probs(model, _state(log_snr=value))
    (received,) = _network(model).received["log_snr"]
    assert received is not None
    assert tuple(received.shape) == passed
    if given in ((B, L), (), (1,)):
        assert received is value


@pytest.mark.parametrize("shape", [(B, L), (B,), (B, 1), (), (1,), (1, 1)], ids=str)
def test_a_float64_log_snr_reaches_a_float32_network_as_float64(
    shape: tuple[int, ...],
) -> None:
    """``predict`` casts neither field, in any form, with or without a cache:
    a noise level computed in float64 reaches the network unrounded even
    when the weights are float32. The value is not representable in
    float32, so a cast on the way would change it."""
    exact = -1.5 + 2.0**-40
    assert torch.tensor(exact, dtype=torch.float32).item() != exact
    model = _model().to(torch.float32)
    value = torch.full(shape, exact, dtype=torch.float64)
    state = _state(clean_tokens=_clean_tokens().to(torch.int32), log_snr=value)
    _log_probs(model, state)
    cache = DynamicCache()
    _log_probs(model, state, cache=cache, commit_until=PREFIX)
    _log_probs(model, state, cache=cache)
    received = _network(model).received
    for snr in received["log_snr"]:
        assert snr is not None and snr.dtype == torch.float64
        assert bool((snr == exact).all())
    for ids in received["clean_tokens"]:
        assert ids is not None and ids.dtype == torch.int32


def test_without_the_fields_the_network_gets_the_call_it_had_before() -> None:
    declaring, plain = _model(), _model(declare=False)
    state = _state()
    assert torch.equal(_log_probs(declaring, state), _log_probs(plain, state))
    assert _network(declaring).keyword_given == {
        "clean_tokens": [False],
        "log_snr": [False],
    }


@pytest.mark.parametrize("field", FIELDS)
def test_predict_refuses_a_field_for_a_network_that_does_not_declare_it(
    field: str,
) -> None:
    model = _model(declare=False)
    calls: list[object] = []
    model.network.register_forward_hook(lambda *args: calls.append(args))
    values = {"clean_tokens": _clean_tokens(), "log_snr": _log_snr()}
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match=field),
    ):
        model.predict(dataclasses.replace(_state(), **{field: values[field]}))
    assert calls == []


def test_forward_with_timestep_takes_the_fields() -> None:
    model = _model()
    state = _state(clean_tokens=_clean_tokens(), log_snr=_log_snr())
    with torch.no_grad():
        out = model(
            input_ids=state.x,
            timestep=state.t,
            attention_structure=state.attention_structure,
            position_ids=state.position_ids,
            clean_tokens=state.clean_tokens,
            log_snr=state.log_snr,
        )
    assert out.log_probs is not None
    assert torch.equal(out.log_probs, _log_probs(model, state))


@pytest.mark.parametrize("field", FIELDS)
def test_state_inputs_may_not_fill_a_field(field: str) -> None:
    model = _model(declare=False)
    model.network.state_inputs = {field: "total_noise"}  # ty: ignore[invalid-assignment] - the mapping the test refuses
    state = DiffusionState(_tokens(), torch.full((B,), 0.5), total_noise=torch.zeros(B))
    with pytest.raises(IncompatibleComponentsError, match=field):
        model.predict(state)
    with pytest.raises(IncompatibleComponentsError, match=field):
        check_assembly(
            network=model.network,
            representation=None,
            process=model.process,
            parameterization=model.parameterization,
            objective=model.objective,
            time_input="t",
        )


# --- a continuous state in float64 ------------------------------------------------

EMBEDDING = 8


class _LatentDDiT(DDiTModel):
    """FLUNG's continuous DDiT without time conditioning, declaring both
    capabilities; records the latents and fields it receives, then runs in
    its own dtype (as a network that computes its noise level in float64
    and its backbone in a lower precision does)."""

    received: list[dict[str, Tensor | None]]

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        return (*base.fget(self), *FIELDS)  # ty: ignore[not-callable] - a property's getter, always set here

    def forward(self, *args: Any, **kwargs: Any):
        latents: Tensor = kwargs["latents"]
        self.received.append(
            {
                "latents": latents,
                "clean_tokens": kwargs.pop("clean_tokens", None),
                "log_snr": kwargs.pop("log_snr", None),
            }
        )
        kwargs["latents"] = latents.to(self.in_proj.weight.dtype)
        return super().forward(*args, **kwargs)


def test_float64_latents_and_log_snr_reach_the_network_unchanged() -> None:
    config = flung_config(
        vocab_size=V,
        embedding_dim=EMBEDDING,
        time_mean=0.0,
        time_conditioning=False,
        **SIZES,
    )
    torch.manual_seed(0)
    model = DiffusionLanguageModel(config).eval()
    assert model.network.in_proj.weight.dtype == torch.float32
    model.network.__class__ = _LatentDDiT
    network = cast(_LatentDDiT, model.network)
    network.received = []
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(B, L, EMBEDDING, generator=generator, dtype=torch.float64)
    t = torch.zeros(B, L, dtype=torch.float64)
    t[:, PREFIX:] = 0.5
    snr = torch.randn(B, L, generator=generator, dtype=torch.float64)
    clean = _clean_tokens()
    state = DiffusionState(
        x=x,
        t=t,
        attention_structure=block_causal_structure(L, BLOCK),
        position_ids=torch.arange(L)[None],
        clean_tokens=clean,
        log_snr=snr,
    )
    with torch.no_grad():
        model.predict(state)
        cache = DynamicCache()
        model.predict(state, cache=cache, commit_until=PREFIX)
        model.predict(state, cache=cache)
    uncached, written, read = network.received
    assert uncached["latents"] is x
    assert uncached["log_snr"] is snr
    assert uncached["clean_tokens"] is clean
    # The cached calls take the positions from the cache's length on, a view.
    for call, start in ((written, 0), (read, PREFIX)):
        for name, value in (("latents", x), ("log_snr", snr), ("clean_tokens", clean)):
            part = call[name]
            assert part is not None
            assert part.dtype == value.dtype
            assert torch.equal(part, value[:, start:])


# --- under the cache of a clean prefix --------------------------------------------


def test_the_network_receives_the_positions_after_the_cache() -> None:
    model = _model()
    clean, snr = _clean_tokens(), _log_snr()
    state = _state(clean_tokens=clean, log_snr=snr)
    cache = DynamicCache()
    _log_probs(model, state, cache=cache, commit_until=PREFIX)
    received = _network(model).received
    for name, value in (("clean_tokens", clean), ("log_snr", snr)):
        written = received[name][-1]
        assert written is not None and torch.equal(written, value)
    _log_probs(model, state, cache=cache)
    for name, value in (("clean_tokens", clean), ("log_snr", snr)):
        read = received[name][-1]
        assert read is not None and torch.equal(read, value[:, PREFIX:])


@pytest.mark.parametrize("shape", [(B,), (), (1,)], ids=str)
def test_a_log_snr_per_row_or_single_is_not_cut(shape: tuple[int, ...]) -> None:
    model = _model()
    value = torch.full(shape, -1.5, dtype=torch.float64)
    state = _state(log_snr=value)
    cache = DynamicCache()
    _log_probs(model, state, cache=cache, commit_until=PREFIX)
    _log_probs(model, state, cache=cache)
    received = _network(model).received["log_snr"][-1]
    assert received is not None and received.dtype == value.dtype
    assert received.shape == value.shape and torch.equal(received, value)


def test_without_the_fields_the_cached_call_gets_no_keyword() -> None:
    model = _model()
    state = _state()
    cache = DynamicCache()
    _log_probs(model, state, cache=cache, commit_until=PREFIX)
    _log_probs(model, state, cache=cache)
    assert _network(model).keyword_given == {
        "clean_tokens": [False, False],
        "log_snr": [False, False],
    }


def test_a_cached_prediction_is_the_uncached_one() -> None:
    """A clean prefix with its clean tokens, then noisy positions with their
    log-SNR."""
    model = _model()
    state = _state(clean_tokens=_clean_tokens(), log_snr=_log_snr())
    cache = DynamicCache()
    full = _log_probs(model, state)
    first = _log_probs(model, state, cache=cache, commit_until=PREFIX)
    again = _log_probs(model, state, cache=cache)
    _close(first, full)
    _close(again, full[:, PREFIX:])


def test_a_clean_prefix_written_without_log_snr_is_read_with_any_values_there() -> None:
    """The positions of time 0 do not bind the log-SNR: the clean prefix may
    be written with ``log_snr=None`` and read with a tensor whose values
    there are arbitrary, NaN included."""
    model = _model()
    clean = _clean_tokens()
    snr = _log_snr()
    snr[:, :PREFIX] = float("nan")
    state = _state(clean_tokens=clean, log_snr=snr)
    cache = DynamicCache()
    _log_probs(
        model,
        DiffusionState(
            x=state.x[:, :PREFIX],
            t=state.t[:, :PREFIX],
            attention_structure=block_causal_structure(PREFIX, BLOCK),
            position_ids=torch.arange(PREFIX)[None],
            clean_tokens=clean[:, :PREFIX],
        ),
        cache=cache,
        commit_until=PREFIX,
    )
    cached = _log_probs(model, state, cache=cache)
    full = _log_probs(model, dataclasses.replace(state, log_snr=_log_snr()))
    _close(cached, full[:, PREFIX:])


def test_a_noisy_prefix_written_without_clean_tokens_is_read_with_any_ids_there() -> (
    None
):
    """The positions of positive time do not bind the clean tokens: a noisy
    prefix may be written with ``clean_tokens=None`` and read with ids that
    are out of the vocabulary's range or negative there."""
    model = _model()
    clean = _clean_tokens()
    clean[0, :PREFIX] = V
    clean[1, :PREFIX] = -1
    snr = torch.full((B, L), -1.5, dtype=torch.float64)
    state = _state(clean_tokens=clean, log_snr=snr, noisy_first=True)
    cache = DynamicCache()
    _log_probs(
        model,
        DiffusionState(
            x=state.x[:, :PREFIX],
            t=state.t[:, :PREFIX],
            attention_structure=block_causal_structure(PREFIX, BLOCK),
            position_ids=torch.arange(PREFIX)[None],
            log_snr=snr[:, :PREFIX],
        ),
        cache=cache,
        commit_until=PREFIX,
    )
    cached = _log_probs(model, state, cache=cache)
    full = _log_probs(model, dataclasses.replace(state, clean_tokens=_clean_tokens()))
    _close(cached, full[:, PREFIX:])


@pytest.mark.parametrize("field", FIELDS)
def test_a_network_that_does_not_declare_a_field_is_refused_with_a_cache(
    field: str,
) -> None:
    model = _model(declare=False)
    assert "prefix_cache" in cast(DDiTModel, model.network).capabilities
    values = {"clean_tokens": _clean_tokens(), "log_snr": _log_snr()}
    cache = DynamicCache()
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match=field),
    ):
        model.predict(
            dataclasses.replace(_state(), **{field: values[field]}), cache=cache
        )
    assert len(cache.layers) == 0


def test_a_cached_position_of_positive_time_stays_bound_by_log_snr() -> None:
    """Only the cached positions of time 0 may be written without the
    log-SNR: a committed position of positive time written with
    ``log_snr=None`` and read with a tensor gives another prediction than
    the uncached one (not detected)."""
    model = _model()
    read = _state(
        log_snr=torch.full((B, L), -1.5, dtype=torch.float64), clean_until=BLOCK
    )
    written = dataclasses.replace(read, log_snr=None)
    assert bool((read.t[:, BLOCK:PREFIX] > 0).all())
    cache = DynamicCache()
    _log_probs(model, written, cache=cache, commit_until=PREFIX)
    cached = _log_probs(model, read, cache=cache)
    full = _log_probs(model, read)
    finite = full[:, PREFIX:].isfinite()
    assert bool((cached - full[:, PREFIX:])[finite].abs().max() > 1e-6)


def test_a_cached_position_of_time_0_stays_bound_by_clean_tokens() -> None:
    """A committed position of time 0 written with ``clean_tokens=None`` and
    read with ids gives another prediction than the uncached one (not
    detected)."""
    model = _model()
    read = _state(clean_tokens=_clean_tokens())
    written = dataclasses.replace(read, clean_tokens=None)
    cache = DynamicCache()
    _log_probs(model, written, cache=cache, commit_until=PREFIX)
    cached = _log_probs(model, read, cache=cache)
    full = _log_probs(model, read)
    finite = full[:, PREFIX:].isfinite()
    assert bool((cached - full[:, PREFIX:])[finite].abs().max() > 1e-6)


# --- the rule at the positions where a field has no meaning ---------------------


def test_a_network_that_selects_per_position_follows_the_log_snr_rule() -> None:
    check_log_snr_rule(_model(), _state(log_snr=_log_snr()), prefix=PREFIX, seed=2)


def test_a_network_that_selects_per_position_follows_the_clean_tokens_rule() -> None:
    state = _state(clean_tokens=_clean_tokens(), noisy_first=True)
    check_clean_tokens_rule(_model(), state, prefix=PREFIX, vocab_size=V, seed=3)


@pytest.mark.parametrize(
    ("mode", "broken"),
    [
        ("multiply", "log_snr set to NaN"),
        ("everywhere", "log_snr set to random values"),
        ("presence", "log_snr None or"),
        ("per_row", "log_snr per row set to"),
        ("single_mixed", "log_snr as a single value"),
        ("form_dependent", "log_snr as a single value .* and the same values"),
    ],
)
def test_the_check_finds_a_network_that_breaks_the_log_snr_rule(
    mode: str, broken: str
) -> None:
    with pytest.raises(AssertionError, match=broken):
        check_log_snr_rule(
            _model(snr_mode=mode), _state(log_snr=_log_snr()), prefix=PREFIX, seed=2
        )


@pytest.mark.parametrize(
    ("mode", "broken"),
    [
        ("everywhere", "clean_tokens set to random ids"),
        ("presence", "clean_tokens None or"),
    ],
)
def test_the_check_finds_a_network_that_breaks_the_clean_tokens_rule(
    mode: str, broken: str
) -> None:
    state = _state(clean_tokens=_clean_tokens(), noisy_first=True)
    with pytest.raises(AssertionError, match=broken):
        check_clean_tokens_rule(
            _model(clean_mode=mode), state, prefix=PREFIX, vocab_size=V, seed=3
        )


def test_the_check_finds_a_network_that_looks_every_id_up() -> None:
    """Looking up an id out of the vocabulary's range at a position of
    positive time raises before anything is chosen."""
    state = _state(clean_tokens=_clean_tokens(), noisy_first=True)
    with pytest.raises(IndexError):
        check_clean_tokens_rule(
            _model(clean_mode="lookup_first"), state, prefix=PREFIX, vocab_size=V
        )


def test_the_checks_refuse_a_state_they_cannot_read() -> None:
    model = _model()
    with pytest.raises(ValueError, match="log_snr"):
        check_log_snr_rule(model, _state(), prefix=PREFIX)
    with pytest.raises(ValueError, match="positive"):
        check_log_snr_rule(
            model, _state(log_snr=_log_snr(), clean_until=L), prefix=PREFIX
        )
    with pytest.raises(ValueError, match="clean_tokens"):
        check_clean_tokens_rule(
            model, _state(noisy_first=True), prefix=PREFIX, vocab_size=V
        )
    with pytest.raises(ValueError, match="positive before prefix"):
        check_clean_tokens_rule(
            model, _state(clean_tokens=_clean_tokens()), prefix=PREFIX, vocab_size=V
        )
    with pytest.raises(ValueError, match="time is 0"):
        check_clean_tokens_rule(
            model,
            _state(clean_tokens=_clean_tokens(), clean_until=L, noisy_first=True),
            prefix=PREFIX,
            vocab_size=V,
        )


def test_a_network_without_the_cache_follows_the_log_snr_rule() -> None:
    check_log_snr_rule(
        _model(caching=False), _state(log_snr=_log_snr()), prefix=PREFIX, seed=2
    )


def test_the_check_finds_a_form_dependent_network_without_the_cache() -> None:
    """The form of the field must not count for a network that does not
    declare ``"prefix_cache"`` either: the comparison runs without a cache."""
    with pytest.raises(
        AssertionError,
        match=r"log_snr as a single value .* and the same values per position, raw",
    ):
        check_log_snr_rule(
            _model(snr_mode="form_dependent", caching=False),
            _state(log_snr=_log_snr()),
            prefix=PREFIX,
            seed=2,
        )


# --- the total noise --------------------------------------------------------------


class _TotalNoiseFieldsDDiT(DDiTModel):
    """SEDD's DDiT (time conditioning on the total noise), declaring both
    capabilities; records whether it is called."""

    calls: int

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        return (*base.fget(self), *FIELDS)  # ty: ignore[not-callable] - a property's getter, always set here

    def forward(
        self,
        *args: Any,
        clean_tokens: Tensor | None = None,
        log_snr: Tensor | None = None,
        **kwargs: Any,
    ):
        self.calls += 1
        return super().forward(*args, **kwargs)


@pytest.mark.parametrize("cached", [False, True], ids=["uncached", "cached"])
@pytest.mark.parametrize("field", FIELDS)
def test_the_fields_are_refused_with_the_total_noise_as_the_time_input(
    field: str, cached: bool
) -> None:
    """Their meaning depends on whether a position's time is 0 or positive,
    which the total noise rounded to float32 need not keep; the network is
    not called and the cache is left as it was."""
    torch.manual_seed(0)
    model = DiffusionLanguageModel(sedd_config(vocab_size=V, **SIZES)).eval()
    assert model.config.time_input == "total_noise"
    model.network.__class__ = _TotalNoiseFieldsDDiT
    network = cast(_TotalNoiseFieldsDDiT, model.network)
    network.calls = 0
    values = {
        "clean_tokens": _clean_tokens(),
        "log_snr": torch.full((B,), -1.5, dtype=torch.float64),
    }
    state = DiffusionState(
        _tokens(),
        torch.full((B,), 0.5),
        position_ids=torch.arange(L)[None],
        **{field: values[field]},
    )
    options: dict[str, Any] = {"cache": DynamicCache()} if cached else {}
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="total_noise"),
    ):
        model.predict(state, **options)
    assert network.calls == 0
    if cached:
        assert len(options["cache"].layers) == 0
    # Without the field the model predicts as before (SEDD's log-score).
    with torch.no_grad():
        model.predict(dataclasses.replace(state, **{field: None}))
    assert network.calls == 1
