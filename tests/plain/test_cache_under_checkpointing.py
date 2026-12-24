"""A cache given to a network whose layers would drop it is refused.

transformers' ``GradientCheckpointingLayer`` runs a checkpointed layer
without the cache it is given (in training mode, with gradients enabled),
because the recomputation in the backward pass would write to it a second
time. The rest of the call does not know: the positions given would be
predicted without their prefix. So the networks refuse such a call before
their backbone runs, through ``predict`` and called directly, and keep using
the cache wherever transformers does.
"""

import logging
from collections.abc import Callable
from itertools import product
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.modeling_layers import GradientCheckpointingLayer

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import NemotronSigmaConfig, NemotronSigmaModel
from dlmkit.models._prefix_cache import refuse_dropped_cache
from tests.plain import test_diffusion_gemma_method as gemma
from tests.plain import test_dream_method as dream
from tests.plain import test_llada_method as llada
from tests.plain import test_nemotron_method as nemotron
from tests.plain.baseline import cases
from tests.plain.test_llada_method import _assert_same_caches, assert_same_prediction

pytestmark = pytest.mark.filterwarnings("error")

PAIRS: dict[str, Callable[[], tuple[Any, Any]]] = {
    "dream": lambda: dream.pair(2, shift=False),
    "nemotron": lambda: nemotron.pair(2),
    "llada": lambda: llada.pair(2),
}
"""The composed model and the bound plain model of each family, with the same
weights, in a configuration that takes the cache."""

MODELS = [
    pytest.param(family, side, id=f"{family}-{name}")
    for family in PAIRS
    for side, name in enumerate(("composed", "plain"))
]

CALLS: dict[str, tuple[int, int, int | None]] = {
    # The number of tokens in the state, the cached prefix and commit_until.
    "every_query_sees_the_whole_prefix": (12, 8, None),
    "a_mask_over_the_prefix": (12, 4, None),
    "commit_after_a_prefix": (8, 4, 8),
    "commit_from_an_empty_cache": (8, 0, 4),
    "an_empty_cache_only_read": (4, 0, None),
}


@pytest.fixture
def transformers_messages(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The messages transformers logs once per process, on every call."""
    messages: list[str] = []
    monkeypatch.setattr(
        logging.Logger,
        "warning_once",
        lambda self, message, *args, **kwargs: messages.append(message),
    )
    return messages


def _checkpointed(family: str, side: int) -> Any:
    model = PAIRS[family]()[side]
    model.network.activation_checkpointing_enable()
    return model


def _states() -> list[Any]:
    return cases.block_states(cases.tokens(2, 12, seed=109), 4, seed=110)


def _prefilled(model: Any, state: Any, prefix: int) -> DynamicCache:
    cache = DynamicCache()
    if prefix:
        model.eval()
        with torch.no_grad():
            model.predict(state, cache=cache, commit_until=prefix)
    assert cache.get_seq_length() == prefix
    return cache


def _copy(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    layers = cast(list[Any], cache.layers)
    return [(layer.keys.clone(), layer.values.clone()) for layer in layers]


def _assert_unchanged(cache: DynamicCache, before: list[tuple[Tensor, Tensor]]) -> None:
    after = _copy(cache)
    assert len(after) == len(before)
    for new, old in zip(after, before, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(new, old, strict=True))


def _layers(network: nn.Module) -> list[GradientCheckpointingLayer]:
    layers = [m for m in network.modules() if isinstance(m, GradientCheckpointingLayer)]
    assert layers
    return layers


def _record_layer_calls(network: nn.Module) -> list[str]:
    calls: list[str] = []
    for layer in _layers(network):
        layer.register_forward_pre_hook(
            lambda module, args: calls.append(type(module).__name__)
        )
    return calls


@pytest.mark.parametrize("call", list(CALLS))
@pytest.mark.parametrize(("family", "side"), MODELS)
def test_predict_refuses_a_cache_the_layers_would_drop(
    family: str, side: int, call: str, transformers_messages: list[str]
) -> None:
    """No layer runs, the cache keeps its keys and values, and transformers
    is not reached to report a dropped cache. The error names the ways out."""
    length, prefix, commit_until = CALLS[call]
    model = _checkpointed(family, side)
    state = _states()[length // 4 - 1]
    cache = _prefilled(model, state, prefix)
    before = _copy(cache)
    model.train()
    transformers_messages.clear()
    calls = _record_layer_calls(model.network)
    with pytest.raises(
        IncompatibleComponentsError, match="gradient checkpointing"
    ) as e:
        model.predict(state, cache=cache, commit_until=commit_until)
    for way_out in ("eval()", "torch.no_grad()", "activation_checkpointing_disable()"):
        assert way_out in str(e.value)
    assert calls == []
    _assert_unchanged(cache, before)
    assert transformers_messages == []


@pytest.mark.parametrize("mask", ["none", "all_valid"])
@pytest.mark.parametrize("prefix", [0, 8])
@pytest.mark.parametrize(("family", "side"), MODELS)
def test_a_direct_call_refuses_it_too(
    family: str, side: int, prefix: int, mask: str
) -> None:
    """The calls without an attention bias, in which no shape would
    disagree if the layers ran without the prefix."""
    network = _checkpointed(family, side).network
    tokens = _states()[2].x
    cache = DynamicCache()
    network.eval()
    if prefix:
        with torch.no_grad():
            network(tokens[:, :prefix], cache=cache)
    before = _copy(cache)
    network.train()
    calls = _record_layer_calls(network)
    valid = None if mask == "none" else torch.ones(2, 12, dtype=torch.bool)
    with pytest.raises(IncompatibleComponentsError, match="gradient checkpointing"):
        network(tokens[:, prefix:], attention_mask=valid, cache=cache)
    assert calls == []
    _assert_unchanged(cache, before)


@pytest.mark.parametrize(("family", "side"), MODELS)
def test_one_checkpointed_layer_is_enough(family: str, side: int) -> None:
    """transformers can checkpoint every n-th layer only: the others would
    use the cache and this one would not."""
    model = _checkpointed(family, side)
    first, *others = _layers(model.network)
    first.gradient_checkpointing = False
    assert others
    state = _states()[2]
    cache = _prefilled(model, state, 8)
    model.train()
    with pytest.raises(IncompatibleComponentsError, match="gradient checkpointing"):
        model.predict(state, cache=cache)
    assert cache.get_seq_length() == 8


@pytest.mark.parametrize("mode", ["eval", "no_grad", "disabled"])
@pytest.mark.parametrize("family", list(PAIRS))
def test_where_nothing_is_checkpointed_the_cache_is_used(
    family: str, mode: str
) -> None:
    """Evaluation mode, training mode without gradients, and checkpointing
    turned off again: the prediction and the cache are, bit for bit, those of
    a model on which checkpointing was never enabled."""
    state = _states()[2]
    for side in (0, 1):
        results = []
        for model in (_checkpointed(family, side), PAIRS[family]()[side]):
            cache = _prefilled(model, state, 8)
            model.train(mode != "eval")
            if mode == "disabled":
                model.network.activation_checkpointing_disable()
            with torch.set_grad_enabled(mode != "no_grad"):
                prediction = model.predict(state, cache=cache, commit_until=12)
            assert cache.get_seq_length() == 12
            results.append((prediction, cache))
        assert_same_prediction(results[0][0], results[1][0])
        _assert_same_caches(results[0][1], results[1][1])


class _Layer(GradientCheckpointingLayer):
    """Records whether transformers ran it with the cache it was given."""

    def __init__(self, reads_only: bool) -> None:
        super().__init__()
        self._can_checkpoint_with_cache = reads_only
        self._gradient_checkpointing_func = lambda function, *args: function(*args)
        self.kept: bool | None = None

    def forward(self, x: Tensor, cache: DynamicCache | None = None) -> Tensor:
        self.kept = cache is not None
        return x


@pytest.mark.parametrize(
    ("enabled", "training", "gradients", "reads_only"),
    list(product([False, True], repeat=4)),
)
def test_the_refusal_is_exactly_where_transformers_drops_the_cache(
    enabled: bool, training: bool, gradients: bool, reads_only: bool
) -> None:
    layer = _Layer(reads_only)
    layer.gradient_checkpointing = enabled
    backbone = nn.Sequential(nn.Identity(), layer).train(training)
    refused = False
    with torch.set_grad_enabled(gradients):
        try:
            refuse_dropped_cache(backbone)
        except IncompatibleComponentsError as error:
            refused = True
            assert "_Layer" in str(error)
        layer(torch.zeros(1), cache=DynamicCache())
    assert layer.kept is not None
    assert refused is not layer.kept


@pytest.mark.parametrize("prefix", [0, 4])
def test_the_sigma_network_refuses_it_too(prefix: int) -> None:
    torch.manual_seed(0)
    network = NemotronSigmaModel(
        NemotronSigmaConfig(
            vocab_size=50,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
        )
    )
    network.activation_checkpointing_enable()

    def call(start: int, end: int, cache: DynamicCache) -> Any:
        return network(
            latents=torch.zeros(1, end - start, network.config.embed_dim),
            timestep=torch.zeros(1, end - start),
            clean_tokens=torch.arange(start, end)[None],
            cache=cache,
        )

    cache = DynamicCache()
    network.eval()
    if prefix:
        with torch.no_grad():
            call(0, prefix, cache)
    network.train()
    calls = _record_layer_calls(network)
    with pytest.raises(IncompatibleComponentsError, match="gradient checkpointing"):
        call(prefix, 8, cache)
    assert calls == []
    assert cache.get_seq_length() == prefix


@pytest.mark.parametrize("prefix", [0, 5])
@pytest.mark.parametrize("form", ["composed", "plain"])
def test_diffusion_gemma_keeps_the_cache_and_is_not_refused(
    form: str, prefix: int, transformers_messages: list[str]
) -> None:
    """Its encoder layers, which write the cache, are not checkpointed, and
    transformers lets its decoder layers, which only read it, keep it."""
    composed, upstream, bound = gemma.pair()
    owner, model = (composed, composed) if form == "composed" else (upstream, bound)
    owner.activation_checkpointing_enable()
    state = cases.canvas_state(cases.tokens(2, 11, seed=5), 5)
    model = cast(Any, model)
    predictions = []
    for training in (False, True):
        cache = model.network.new_cache()
        model.eval()
        if prefix:
            with torch.no_grad():
                model.predict(state, cache=cache, commit_until=prefix)
        model.train(training)
        predictions.append(model.predict(state, cache=cache, commit_until=5))
        assert cache.get_seq_length() == 5
    assert_same_prediction(predictions[1], predictions[0])
    assert transformers_messages == []
