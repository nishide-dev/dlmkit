"""Self-conditioning under the cache of a clean prefix.

A cached ``model.predict(state, cache=..., commit_until=...)`` takes a state
with ``self_condition`` when the network declares both ``"prefix_cache"`` and
``"self_condition"``: the network receives ``self_condition[:, p:]`` (no
keyword when the field is ``None``). A position's self-conditioning enters
its hidden state, and so its keys and values, which later positions read
through attention. Showing every cached position to later calls with the
self-conditioning input it was written with (both ``None``, or both tensors
equal at that position) is one of the conditions under which the cached
prediction is the uncached one; breaking it is not detected and can make the
two differ.

The network here is the DDiT network without time conditioning, in float64,
with nonzero random weights, that adds a fixed linear map of each position's
self-conditioning to that position's token embedding. The comparisons use an
absolute tolerance of 1e-10 on the SUBS log-probabilities, which are float32
(as for every SUBS model), and on the network's float64 raw output.
"""

import math
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.methods import BoundMethod, bd3lm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.types import DiffusionState

V = 32
MASK = V - 1
SIZES: dict[str, Any] = {
    "hidden_size": 32,
    "num_layers": 2,
    "num_heads": 2,
    "cond_dim": 16,
    "dropout": 0.0,
}
B, L, BLOCK, W = 2, 12, 4, 5
FLOAT64_ATOL = 1e-10


class _EmbeddingSelfConditionedDDiT(DDiTModel):
    """A DDiT that adds ``self_condition @ projection`` to each position's
    token embedding, so that a position's self-conditioning reaches the
    keys and values of that position; records what it receives."""

    projection: Tensor
    received: list[Tensor | None]
    keyword_given: list[bool]
    outputs: list[Tensor]

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        return (*base.fget(self), "self_condition")  # ty: ignore[not-callable] - a property's getter, always set here

    def forward(self, *args: Any, **kwargs: Any):
        # Read from kwargs, so that an omitted keyword and an explicit None
        # are told apart.
        self.keyword_given.append("self_condition" in kwargs)
        self_condition: Tensor | None = kwargs.pop("self_condition", None)
        self.received.append(self_condition)
        if self_condition is None:
            output = super().forward(*args, **kwargs)
        else:
            projection = self.projection

            def add(module: nn.Module, inputs: Any, output: Tensor) -> Tensor:
                return output + self_condition.to(output.dtype) @ projection

            handle = self.embedding.register_forward_hook(add)
            try:
                output = super().forward(*args, **kwargs)
            finally:
                handle.remove()
        assert output.logits is not None
        self.outputs.append(output.logits)
        return output


class _WithAStateInput(_EmbeddingSelfConditionedDDiT):
    state_inputs = {"extra": "x"}  # noqa: RUF012 - the declaration being tested

    @property
    def capabilities(self) -> tuple[str, ...]:
        base = cast(property, vars(DDiTModel)["capabilities"])
        return (*base.fget(self), "self_condition")  # ty: ignore[not-callable] - a property's getter, always set here

    def forward(self, *args: Any, extra: Tensor | None = None, **kwargs: Any):
        return super().forward(*args, **kwargs)


class _StateWithAField(DiffusionState):
    pass


def _model(
    network_class: type = _EmbeddingSelfConditionedDDiT,
) -> BoundMethod:
    network = DDiTModel(DDiTConfig(vocab_size=V, time_conditioning=False, **SIZES))
    model = bd3lm_method(mask_token_id=MASK, block_size=BLOCK, time_range=None).bind(
        network
    )
    generator = torch.Generator().manual_seed(0)
    scale = 0.2 * math.sqrt(32 / SIZES["hidden_size"])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)
    model = model.to(torch.float64).eval()
    if network_class is not DDiTModel:
        # The same weights and configuration, under a class that declares it.
        model.network.__class__ = network_class
        network = _network(model)
        network.projection = torch.randn(
            W, SIZES["hidden_size"], generator=generator, dtype=torch.float64
        )
        network.received = []
        network.keyword_given = []
        network.outputs = []
    return model


def _network(model: BoundMethod) -> _EmbeddingSelfConditionedDDiT:
    return cast(_EmbeddingSelfConditionedDDiT, model.network)


def _condition(seed: int = 1) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(B, L, W, generator=generator, dtype=torch.float64)


def _state(
    self_condition: Tensor | None,
    *,
    seed: int = 0,
    clean_until: int = 8,
    state_class: type[DiffusionState] = DiffusionState,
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
    return state_class(
        x=tokens,
        t=t,
        attention_structure=block_causal_structure(L, BLOCK),
        position_ids=torch.arange(L)[None],
        self_condition=self_condition,
    )


def _same_prefix(
    state: DiffusionState, other: DiffusionState, p: int
) -> DiffusionState:
    """``other`` with the tokens, times and self-conditioning of ``state``
    before ``p``."""
    x = other.x.clone()
    x[:, :p] = state.x[:, :p]
    t = other.t.clone()
    t[:, :p] = state.t[:, :p]
    condition = other.self_condition
    if condition is not None:
        assert state.self_condition is not None
        condition = condition.clone()
        condition[:, :p] = state.self_condition[:, :p]
    return DiffusionState(
        x=x,
        t=t,
        attention_structure=other.attention_structure,
        position_ids=other.position_ids,
        self_condition=condition,
    )


def _log_probs(model: BoundMethod, state: DiffusionState, **options: Any) -> Tensor:
    log_probs = model.predict(state, **options).log_probs
    assert log_probs is not None
    return log_probs


def _close(actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=FLOAT64_ATOL)


def _differs(actual: Tensor, expected: Tensor) -> bool:
    finite = expected.isfinite()
    return bool((actual - expected)[finite].abs().max() > 1e-6)


def _conditions() -> dict[str, Tensor | None]:
    after_prefix = _condition()
    after_prefix[:, :8] = 0
    return {
        "none": None,
        "nonzero": _condition(),
        "zero_on_the_prefix": after_prefix,
    }


def test_a_prefix_self_condition_changes_a_later_output() -> None:
    """The dependency the cache must keep: without it the comparisons below
    would hold for any self-conditioning of the prefix."""
    model = _model()
    condition = _condition()
    changed = condition.clone()
    changed[:, :8] = _condition(seed=2)[:, :8]
    with torch.no_grad():
        before = _log_probs(model, _state(condition))
        after = _log_probs(model, _state(changed))
    assert _differs(after[:, 8:], before[:, 8:])


@pytest.mark.parametrize("name", list(_conditions()))
def test_a_cached_prediction_is_the_uncached_one(name: str) -> None:
    model = _model()
    state = _state(_conditions()[name])
    cache = DynamicCache()
    outputs = _network(model).outputs
    with torch.no_grad():
        full = _log_probs(model, state)
        first = _log_probs(model, state, cache=cache, commit_until=8)
        again = _log_probs(model, state, cache=cache)
    _close(first, full)
    _close(again, full[:, 8:])
    raw_full, raw_first, raw_again = outputs
    assert raw_full.dtype == torch.float64
    _close(raw_first, raw_full)
    _close(raw_again, raw_full[:, 8:])


def test_the_network_receives_the_positions_after_the_cache() -> None:
    model = _model()
    condition = _condition()
    state = _state(condition)
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=8)
        received = _network(model).received
        received.clear()
        model.predict(state, cache=cache)
    assert len(received) == 1
    assert received[0] is not None
    assert torch.equal(received[0], condition[:, 8:])


def test_without_the_field_the_network_gets_no_keyword() -> None:
    """Omitted, not passed as None: with an empty cache, with a populated one,
    and without a cache."""
    model = _model()
    state = _state(None)
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=8)
        model.predict(state, cache=cache)
        model.predict(state)
    assert _network(model).keyword_given == [False, False, False]
    with torch.no_grad():
        model.predict(_state(_condition()), cache=DynamicCache())
    assert _network(model).keyword_given[-1]


def test_committed_positions_keep_their_self_condition() -> None:
    """A call with ``p < commit_until`` writes positions that carry a nonzero
    self-conditioning; later reads agree with the uncached prediction."""
    model = _model()
    state = _state(_condition())
    cache = DynamicCache()
    with torch.no_grad():
        full = _log_probs(model, state)
        first = _log_probs(model, state, cache=cache, commit_until=4)
        second = _log_probs(model, state, cache=cache, commit_until=8)
        third = _log_probs(model, state, cache=cache)
    _close(first, full)
    _close(second, full[:, 4:])
    _close(third, full[:, 8:])


def test_a_read_with_another_state_that_shares_the_prefix() -> None:
    model = _model()
    written = _state(_condition())
    read = _same_prefix(written, _state(_condition(seed=3), seed=5), 8)
    assert not torch.equal(read.x[:, 8:], written.x[:, 8:])
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(written, cache=cache, commit_until=8)
        cached = _log_probs(model, read, cache=cache)
        full = _log_probs(model, read)
    _close(cached, full[:, 8:])


@pytest.mark.parametrize("change", ["prefix_value", "none_to_tensor"])
def test_breaking_the_rule_is_not_detected(change: str) -> None:
    """Documents the caller's rule, which is not checked: a read that shows a
    cached position with another self-conditioning input than the write
    returns a value without raising. On this network and these inputs that
    value differs from the uncached prediction of the state read (a network
    that ignores the input at the prefix would give the same value)."""
    model = _model()
    if change == "prefix_value":
        written = _state(_condition())
        condition = _condition()
        condition[:, :8] = _condition(seed=2)[:, :8]
        read = _state(condition)
    else:
        written = _state(None)
        read = _state(_condition())
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(written, cache=cache, commit_until=8)
        cached = _log_probs(model, read, cache=cache)
        full = _log_probs(model, read)
    assert _differs(cached, full[:, 8:])


def test_a_network_that_does_not_declare_the_field_is_refused() -> None:
    model = _model(DDiTModel)
    assert "prefix_cache" in cast(DDiTModel, model.network).capabilities
    cache = DynamicCache()
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="self_condition"),
    ):
        model.predict(_state(_condition()), cache=cache)
    assert len(cache.layers) == 0


def test_a_network_with_state_inputs_is_still_refused() -> None:
    model = _model(_WithAStateInput)
    cache = DynamicCache()
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="state_inputs"),
    ):
        model.predict(_state(_condition()), cache=cache)


def test_a_subclass_of_the_state_is_still_refused() -> None:
    model = _model()
    cache = DynamicCache()
    state = _state(_condition(), state_class=_StateWithAField)
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="subclass"),
    ):
        model.predict(state, cache=cache)
