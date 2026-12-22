"""The target time: the optional state field ``target_time`` and the network
capability ``"target_time"``.

A network that takes two times (a flow map, which jumps from the state's
time to a target time) reads the second one from the state's field
``target_time``. ``predict`` passes the field, as the keyword
``target_time``, only to a network that declares the capability and only
when the field is set, without and with the cache of a clean prefix (cut to
the positions after the cache when it is per position); it refuses a state
that carries it for any other network, and refuses it with
``time_input = "total_noise"``, which defines no conversion of a target
time. The field has a meaning only at the positions whose time is positive,
and a declaring network depends on nothing of it at the positions of time 0
(checked by ``tests/support/target_time.py``, exercised here on small
test-only networks).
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
from dlmkit.models.presets import bd3lm_config, sedd_config
from dlmkit.protocols import NETWORK_CAPABILITIES
from dlmkit.types import DiffusionState
from tests.models.test_prefix_cache import FLOAT64_ATOL
from tests.support.target_time import check_target_time_rule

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


def _per_position(value: Tensor, batch: int, length: int) -> Tensor:
    if value.dim() == 2 and value.shape[1] == length and length > 1:
        return value
    if value.numel() == 1:
        return value.reshape(1, 1).expand(batch, length)
    return value.reshape(batch, 1).expand(batch, length)


class _TargetTimeDDiT(DDiTModel):
    """A DDiT that adds a function of the target time to each position's
    token embedding, so that it reaches that position's keys and values;
    records what it receives.

    ``mode`` chooses how the time-0 positions are treated: ``"select"``
    leaves them out by choosing per position (the rule holds);
    ``"multiply"`` multiplies the term by ``t > 0`` (NaN and infinities
    survive); ``"everywhere"`` adds the term at every position; ``"presence"``
    selects as ``"select"`` but also adds a constant whenever the field is
    given; ``"per_row"`` selects for every form but one per row (``[B]``),
    whose term it adds at every position when some position's time is
    positive; ``"single_mixed"`` selects for
    every form but a single one, whose term it adds at every position when
    some position's time is positive; ``"per_row_all_zero"`` selects for
    every form but one per row, whose term it adds at every position when
    every time is 0; ``"single_non_finite"`` selects for every form but adds
    a constant at every position when a single value is not finite;
    ``"mixed_forms"`` selects for every form but adds a constant at every
    position when the target time is per position and the time is not, even
    when every time is 0 (the form of the field changes the computation)."""

    mode: str
    direction: Tensor
    received: list[Tensor | None]
    keyword_given: list[bool]

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        return (*base.fget(self), "target_time")  # ty: ignore[not-callable] - a property's getter, always set here

    def forward(self, *args: Any, **kwargs: Any):
        # Read from kwargs, so that an omitted keyword and an explicit None
        # are told apart.
        self.keyword_given.append("target_time" in kwargs)
        target: Tensor | None = kwargs.pop("target_time", None)
        self.received.append(target)
        if target is None:
            return super().forward(*args, **kwargs)
        time: Tensor = kwargs["timestep"]
        direction, mode = self.direction, self.mode

        def add(module: nn.Module, inputs: Any, output: Tensor) -> Tensor:
            batch, length = output.shape[0], output.shape[1]
            t = _per_position(time, batch, length)[..., None]
            term = _per_position(target, batch, length)[..., None].to(
                output.dtype
            ) * direction.to(output.dtype)
            leaks = (
                mode == "per_row"
                and target.dim() == 1
                and target.numel() > 1
                and bool((t > 0).any())
            ) or (
                mode == "single_mixed" and target.numel() == 1 and bool((t > 0).any())
            )
            all_zero = bool((t == 0).all())
            leaks = leaks or (
                mode == "per_row_all_zero"
                and target.dim() == 1
                and target.numel() > 1
                and all_zero
            )
            if mode == "multiply":
                term = term * (t > 0)
            elif mode != "everywhere" and not leaks:
                term = torch.where(t > 0, term, torch.zeros_like(term))
            mixed = mode == "mixed_forms" and target.dim() == 2 and time.dim() < 2
            if (
                mixed
                or mode == "presence"
                or (
                    mode == "single_non_finite"
                    and target.numel() == 1
                    and not bool(target.isfinite().all())
                )
            ):
                term = term + direction.to(output.dtype)
            return output + term

        handle = self.embedding.register_forward_hook(add)
        try:
            return super().forward(*args, **kwargs)
        finally:
            handle.remove()


def _model(mode: str | None = "select") -> DiffusionLanguageModel:
    """The DDiT network without time conditioning (blocks of 4), in float64
    with nonzero random weights; ``mode=None`` keeps the class that does not
    declare the capability."""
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
    if mode is not None:
        # The same weights and configuration, under the class that declares it.
        model.network.__class__ = _TargetTimeDDiT
        network = _network(model)
        network.mode = mode
        network.direction = torch.randn(
            SIZES["hidden_size"], generator=generator, dtype=torch.float64
        )
        network.received = []
        network.keyword_given = []
    return model


def _network(model: DiffusionLanguageModel) -> _TargetTimeDDiT:
    return cast(_TargetTimeDDiT, model.network)


def _tokens(seed: int = 0) -> Tensor:
    return torch.randint(0, MASK, (B, L), generator=torch.Generator().manual_seed(seed))


def _state(
    target_time: Tensor | None, *, seed: int = 0, clean_until: int = PREFIX
) -> DiffusionState:
    """Clean tokens before ``clean_until`` at time 0, partly masked tokens
    after it at time 0.5, under the block-causal structure."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, MASK, (B, L), generator=generator)
    masked = torch.rand(B, L, generator=generator) < 0.5
    masked[:, :clean_until] = False
    tokens[masked] = MASK
    t = torch.zeros(B, L, dtype=torch.float64)
    t[:, clean_until:] = 0.5
    return DiffusionState(
        x=tokens,
        t=t,
        attention_structure=block_causal_structure(L, BLOCK),
        position_ids=torch.arange(L)[None],
        target_time=target_time,
    )


def _target(seed: int = 1) -> Tensor:
    """A target time per position: 0.25 after the prefix (below the state's
    0.5), random values at the prefix."""
    generator = torch.Generator().manual_seed(seed)
    target = torch.rand(B, L, generator=generator, dtype=torch.float64)
    target[:, PREFIX:] = 0.25
    return target


def _log_probs(
    model: DiffusionLanguageModel, state: DiffusionState, **options: Any
) -> Tensor:
    with torch.no_grad():
        log_probs = model.predict(state, **options).log_probs
    assert log_probs is not None
    return log_probs


def _close(actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=FLOAT64_ATOL)


# --- the field -----------------------------------------------------------------


def test_the_field_is_optional_keyword_only_and_last() -> None:
    state = DiffusionState(_tokens(), torch.zeros(B))
    assert state.target_time is None
    fields = dataclasses.fields(DiffusionState)
    assert fields[-1].name == "target_time"
    assert fields[-1].kw_only


@pytest.mark.parametrize(
    "shape", [(), (1,), (1, 1), (B,), (B, 1), (B, 1, 1), (B, L)], ids=str
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_the_shapes_of_a_time_are_accepted_whatever_the_dtype(
    shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    target = torch.zeros(shape, dtype=dtype)
    state = DiffusionState(_tokens(), torch.zeros(B), target_time=target)
    assert state.target_time is target


def test_a_continuous_state_counts_its_positions() -> None:
    x = torch.zeros(B, L, 3)
    DiffusionState(x, torch.zeros(B), target_time=torch.zeros(B, L))
    with pytest.raises(ValueError, match="target_time"):
        DiffusionState(x, torch.zeros(B), target_time=torch.zeros(B, 3))


@pytest.mark.parametrize("shape", [(L,), (B + 1,), (B, L - 1), (B, L, 1), (1, L)])
def test_other_shapes_are_refused(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="target_time"):
        DiffusionState(_tokens(), torch.zeros(B), target_time=torch.zeros(shape))


@pytest.mark.parametrize("value", [0.5, [0.5, 0.5]], ids=["float", "list"])
def test_a_field_that_is_not_a_tensor_is_refused(value: object) -> None:
    with pytest.raises(TypeError, match="target_time"):
        DiffusionState(_tokens(), torch.zeros(B), target_time=value)  # ty: ignore[invalid-argument-type] - the value the test refuses


def test_replace_checks_the_field_again() -> None:
    state = DiffusionState(_tokens(), torch.zeros(B))
    with pytest.raises(ValueError, match="target_time"):
        dataclasses.replace(state, target_time=torch.zeros(B, L + 1))


# --- the capability and predict without a cache ---------------------------------


def test_the_capability_is_a_known_name() -> None:
    assert "target_time" in NETWORK_CAPABILITIES


def test_predict_passes_the_field_to_a_network_that_declares_it() -> None:
    model = _model()
    target = _target()
    state = _state(target)
    with_field = _log_probs(model, state)
    without = _log_probs(model, dataclasses.replace(state, target_time=None))
    received = _network(model).received
    assert received[0] is target
    assert received[1] is None
    assert _network(model).keyword_given == [True, False]
    # The term reaches the output at the positions of positive time.
    assert not torch.equal(with_field[:, PREFIX:], without[:, PREFIX:])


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
def test_the_field_reaches_the_network_in_the_form_of_the_time(
    given: tuple[int, ...], passed: tuple[int, ...]
) -> None:
    """As ``t`` does: one per position and a 0-dimensional or ``[1]`` value
    as given, a single value of higher rank as ``[1]``, one per row as
    ``[B]``."""
    model = _model()
    target = torch.full(given, 0.25, dtype=torch.float64)
    _log_probs(model, _state(target))
    (received,) = _network(model).received
    assert received is not None
    assert tuple(received.shape) == passed
    if given in ((B, L), (), (1,)):
        assert received is target


def test_without_the_field_the_network_gets_the_call_it_had_before() -> None:
    declaring, plain = _model(), _model(None)
    state = _state(None)
    assert torch.equal(_log_probs(declaring, state), _log_probs(plain, state))
    assert _network(declaring).keyword_given == [False]


def test_predict_refuses_the_field_for_a_network_that_does_not_declare_it() -> None:
    model = _model(None)
    calls: list[object] = []
    model.network.register_forward_hook(lambda *args: calls.append(args))
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="target_time"),
    ):
        model.predict(_state(_target()))
    assert calls == []


def test_forward_with_timestep_takes_the_field() -> None:
    model = _model()
    state = _state(_target())
    with torch.no_grad():
        out = model(
            input_ids=state.x,
            timestep=state.t,
            attention_structure=state.attention_structure,
            position_ids=state.position_ids,
            target_time=state.target_time,
        )
    assert out.log_probs is not None
    assert torch.equal(out.log_probs, _log_probs(model, state))


def test_state_inputs_may_not_fill_the_field() -> None:
    model = _model(None)
    model.network.state_inputs = {"target_time": "total_noise"}  # ty: ignore[invalid-assignment] - the mapping the test refuses
    state = DiffusionState(_tokens(), torch.full((B,), 0.5), total_noise=torch.zeros(B))
    with pytest.raises(IncompatibleComponentsError, match="target_time"):
        model.predict(state)
    with pytest.raises(IncompatibleComponentsError, match="target_time"):
        check_assembly(
            network=model.network,
            representation=None,
            process=model.process,
            parameterization=model.parameterization,
            objective=model.objective,
            time_input="t",
        )


# --- the total noise -------------------------------------------------------------


class _TotalNoiseTargetTimeDDiT(DDiTModel):
    """SEDD's DDiT (time conditioning on the total noise), declaring the
    capability; records whether it is called."""

    calls: int

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        return (*base.fget(self), "target_time")  # ty: ignore[not-callable] - a property's getter, always set here

    def forward(self, *args: Any, target_time: Tensor | None = None, **kwargs: Any):
        self.calls += 1
        return super().forward(*args, **kwargs)


def _total_noise_model() -> DiffusionLanguageModel:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(sedd_config(vocab_size=V, **SIZES)).eval()
    assert model.config.time_input == "total_noise"
    model.network.__class__ = _TotalNoiseTargetTimeDDiT
    cast(_TotalNoiseTargetTimeDDiT, model.network).calls = 0
    return model


def test_the_field_is_refused_with_the_total_noise_as_the_time_input() -> None:
    model = _total_noise_model()
    state = DiffusionState(
        _tokens(), torch.full((B,), 0.5), target_time=torch.full((B,), 0.25)
    )
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="total_noise"),
    ):
        model.predict(state)
    assert cast(_TotalNoiseTargetTimeDDiT, model.network).calls == 0
    # Without the field the model predicts as before (SEDD's log-score).
    with torch.no_grad():
        model.predict(dataclasses.replace(state, target_time=None))
    assert cast(_TotalNoiseTargetTimeDDiT, model.network).calls == 1


# --- under the cache of a clean prefix -------------------------------------------


def test_the_network_receives_the_positions_after_the_cache() -> None:
    model = _model()
    target = _target()
    state = _state(target)
    cache = DynamicCache()
    _log_probs(model, state, cache=cache, commit_until=PREFIX)
    received = _network(model).received
    assert received[-1] is not None and torch.equal(received[-1], target)
    _log_probs(model, state, cache=cache)
    assert received[-1] is not None
    assert torch.equal(received[-1], target[:, PREFIX:])


def test_a_target_time_per_row_is_not_cut() -> None:
    model = _model()
    target = torch.full((B,), 0.25, dtype=torch.float64)
    state = _state(target)
    cache = DynamicCache()
    _log_probs(model, state, cache=cache, commit_until=PREFIX)
    _log_probs(model, state, cache=cache)
    received = _network(model).received[-1]
    assert received is not None and torch.equal(received, target)


def test_without_the_field_the_cached_call_gets_no_keyword() -> None:
    model = _model()
    state = _state(None)
    cache = DynamicCache()
    _log_probs(model, state, cache=cache, commit_until=PREFIX)
    _log_probs(model, state, cache=cache)
    assert _network(model).keyword_given == [False, False]


def test_a_cached_prediction_is_the_uncached_one() -> None:
    model = _model()
    state = _state(_target())
    cache = DynamicCache()
    full = _log_probs(model, state)
    first = _log_probs(model, state, cache=cache, commit_until=PREFIX)
    again = _log_probs(model, state, cache=cache)
    _close(first, full)
    _close(again, full[:, PREFIX:])


def test_a_prefix_written_without_the_field_is_read_with_any_values_there() -> None:
    """The positions of time 0 do not bind the field: the prefix may be
    written with ``target_time=None`` and read with a tensor whose values
    there are arbitrary, NaN included."""
    model = _model()
    target = _target()
    target[:, :PREFIX] = float("nan")
    state = _state(target)
    cache = DynamicCache()
    _log_probs(
        model,
        DiffusionState(
            x=state.x[:, :PREFIX],
            t=state.t[:, :PREFIX],
            attention_structure=block_causal_structure(PREFIX, BLOCK),
            position_ids=torch.arange(PREFIX)[None],
        ),
        cache=cache,
        commit_until=PREFIX,
    )
    cached = _log_probs(model, state, cache=cache)
    full = _log_probs(model, dataclasses.replace(state, target_time=_target()))
    _close(cached, full[:, PREFIX:])


def test_a_network_that_does_not_declare_the_field_is_refused_with_a_cache() -> None:
    model = _model(None)
    assert "prefix_cache" in cast(DDiTModel, model.network).capabilities
    cache = DynamicCache()
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="target_time"),
    ):
        model.predict(_state(_target()), cache=cache)
    assert len(cache.layers) == 0


# --- the rule at the positions of time 0 ----------------------------------------


def test_a_network_that_selects_per_position_follows_the_rule() -> None:
    check_target_time_rule(_model("select"), _state(_target()), prefix=PREFIX, seed=2)


@pytest.mark.parametrize(
    ("mode", "broken"),
    [
        ("multiply", "NaN"),
        ("everywhere", "random values"),
        ("presence", "None or"),
        ("per_row", "per row set to"),
        ("single_mixed", "as a single value"),
        ("per_row_all_zero", r"None or a value per row \[B\] set to random"),
        ("single_non_finite", r"None or a single value \[1\] set to NaN"),
        ("mixed_forms", r"None or a value per position.*the time per row"),
    ],
)
def test_the_check_finds_a_network_that_breaks_the_rule(mode: str, broken: str) -> None:
    with pytest.raises(AssertionError, match=broken):
        check_target_time_rule(_model(mode), _state(_target()), prefix=PREFIX, seed=2)


def test_the_check_refuses_a_state_it_cannot_read() -> None:
    model = _model()
    with pytest.raises(ValueError, match="target_time"):
        check_target_time_rule(model, _state(None), prefix=PREFIX)
    with pytest.raises(ValueError, match="positive"):
        check_target_time_rule(model, _state(_target(), clean_until=L), prefix=PREFIX)
    with pytest.raises(ValueError, match="target_forms"):
        check_target_time_rule(
            model, _state(_target()), prefix=PREFIX, target_forms=("per row",)
        )
    with pytest.raises(ValueError, match="target_forms"):
        check_target_time_rule(
            model, _state(_target()), prefix=PREFIX, target_forms=("diagonal",)
        )


def test_a_cached_position_of_positive_time_stays_bound_by_the_field() -> None:
    """Only the cached positions of time 0 may be written without the field:
    a committed position of positive time written with ``target_time=None``
    and read with a tensor gives another prediction than the uncached one
    (not detected)."""
    model = _model()
    target = torch.full((B, L), 0.25, dtype=torch.float64)
    read = _state(target, clean_until=BLOCK)
    written = dataclasses.replace(read, target_time=None)
    assert bool((read.t[:, BLOCK:PREFIX] > 0).all())
    cache = DynamicCache()
    _log_probs(model, written, cache=cache, commit_until=PREFIX)
    cached = _log_probs(model, read, cache=cache)
    full = _log_probs(model, read)
    finite = full[:, PREFIX:].isfinite()
    assert bool((cached - full[:, PREFIX:])[finite].abs().max() > 1e-6)
