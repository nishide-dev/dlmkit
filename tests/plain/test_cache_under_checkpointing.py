"""A cache given to a network whose layers are checkpointed is refused.

transformers' ``GradientCheckpointingLayer`` runs a checkpointed layer
without the cache it is given (in training mode, with gradients enabled),
because the recomputation in the backward pass would write to it a second
time. The rest of the call does not know: the positions given would be
predicted without their prefix. DiffusionGemma's checkpointed layers only read
the cache and keep it, but read it again in the backward pass, when it may
have been cut back or extended. So the networks refuse such a call before
their backbone runs, through ``predict`` and called directly, and use the
cache where nothing is checkpointed.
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
from dlmkit.models._prefix_cache import refuse_checkpointed_cache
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
def test_one_layer_is_refused_where_transformers_drops_its_cache(
    enabled: bool, training: bool, gradients: bool, reads_only: bool
) -> None:
    layer = _Layer(reads_only)
    layer.gradient_checkpointing = enabled
    backbone = nn.Sequential(nn.Identity(), layer).train(training)
    refused = False
    with torch.set_grad_enabled(gradients):
        try:
            refuse_checkpointed_cache(backbone)
        except IncompatibleComponentsError as error:
            refused = True
            assert "_Layer" in str(error)
        layer(torch.zeros(1), cache=DynamicCache())
    assert layer.kept is not None
    assert refused is not layer.kept


def test_a_layer_that_only_reads_the_cache_is_refused_on_request() -> None:
    layer = _Layer(reads_only=True)
    refuse_checkpointed_cache(layer, readers=True)
    layer.gradient_checkpointing = True
    refuse_checkpointed_cache(layer)
    with pytest.raises(IncompatibleComponentsError, match="backward pass"):
        refuse_checkpointed_cache(layer, readers=True)


def test_a_checkpointed_layer_inside_another_module_is_refused_unrun() -> None:
    """The check does not know which layers will run: a layer nested in one
    that keeps its cache is enough."""
    outer, inner = _Layer(reads_only=True), _Layer(reads_only=False)
    outer.add_module("inner", inner)
    outer.gradient_checkpointing = inner.gradient_checkpointing = True
    with pytest.raises(IncompatibleComponentsError, match="without the cache"):
        refuse_checkpointed_cache(outer)
    outer(torch.zeros(1), cache=DynamicCache())
    assert outer.kept is True and inner.kept is None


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


def _gemma(form: str) -> tuple[Any, Any]:
    """The module on which checkpointing is enabled, and the model."""
    composed, upstream, bound = gemma.pair()
    return (composed, composed) if form == "composed" else (upstream, bound)


def _gemma_state(clean: int = 5) -> Any:
    return cases.canvas_state(cases.tokens(2, 11, seed=5), clean)


def _gradients_of(prediction: Any, model: Any) -> dict[str, Tensor]:
    """The gradients of a seeded random projection of the last 4 positions."""
    scores = prediction.log_probs[:, -4:]
    generator = torch.Generator().manual_seed(6)
    weights = torch.randn(scores.shape, generator=generator, dtype=scores.dtype)
    (scores * weights).sum().backward()
    gradients = {
        name: parameter.grad
        for name, parameter in model.network.named_parameters()
        if parameter.grad is not None
    }
    assert gradients
    return gradients


def _assert_same_gradients(
    actual: dict[str, Tensor], expected: dict[str, Tensor]
) -> None:
    assert actual.keys() == expected.keys()
    for name, gradient in expected.items():
        assert torch.equal(actual[name], gradient), name


@pytest.mark.parametrize("commit_until", [None, 5])
@pytest.mark.parametrize("prefix", [0, 2, 5])
@pytest.mark.parametrize("form", ["composed", "plain"])
def test_diffusion_gemma_refuses_a_cache_its_layers_would_read_again(
    form: str, prefix: int, commit_until: int | None
) -> None:
    """Its decoder layers would read the cache in the backward pass, after
    ``predict`` cut back what the call did not commit or a later call
    appended to it."""
    owner, model = _gemma(form)
    owner.activation_checkpointing_enable()
    cache = model.network.new_cache()
    model.eval()
    with torch.no_grad():
        if prefix:
            model.predict(_gemma_state(prefix), cache=cache, commit_until=prefix)
    model.train()
    calls = _record_layer_calls(model.network.decoder)
    with pytest.raises(IncompatibleComponentsError, match="backward pass"):
        model.predict(_gemma_state(), cache=cache, commit_until=commit_until)
    assert calls == []
    assert cache.get_seq_length() == prefix
    with torch.no_grad():
        model.predict(_gemma_state(), cache=cache, commit_until=5)
    assert cache.get_seq_length() == 5


@pytest.mark.parametrize("form", ["composed", "plain"])
def test_diffusion_gemma_without_a_cache_has_the_gradients_without_checkpointing(
    form: str,
) -> None:
    """The network's own cache of such a call is not changed before the
    backward pass."""
    results = []
    for checkpointed in (False, True):
        owner, model = _gemma(form)
        if checkpointed:
            owner.activation_checkpointing_enable()
        model.train()
        results.append(_gradients_of(model.predict(_gemma_state()), model))
    _assert_same_gradients(results[1], results[0])


@pytest.mark.parametrize("form", ["composed", "plain", "transformers_alone"])
def test_diffusion_gemma_has_no_backward_under_reentrant_checkpointing(
    form: str,
) -> None:
    """The decoder layers read the keys and values the encoder wrote in the
    same call, which are not arguments of the checkpointed function. Reentrant
    checkpointing runs one backward pass per layer: the first one goes on
    through the encoder and frees its graph, which the next one needs. It is
    an error, not a wrong gradient, and transformers' own forward has it too."""
    owner, model = _gemma("composed" if form == "composed" else "plain")
    owner.activation_checkpointing_enable({"use_reentrant": True})
    owner.train()
    if form == "transformers_alone":
        tokens = cases.tokens(2, 11, seed=5)
        scores = owner(input_ids=tokens[:, :5], decoder_input_ids=tokens[:, 5:]).logits
    else:
        model.train()
        scores = model.predict(_gemma_state()).log_probs[:, 5:]
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        scores.sum().backward()


@pytest.mark.parametrize("family", [*PAIRS, "gemma"])
@pytest.mark.parametrize("side", [0, 1], ids=["composed", "plain"])
def test_later_calls_with_the_cache_do_not_change_the_gradients(
    family: str, side: int
) -> None:
    """In evaluation mode with gradients, checkpointing enabled: a prediction
    that is cut back, then a later call that extends the cache before the
    backward pass, against a prediction whose cache is left alone."""
    results = []
    for extend in (False, True):
        if family == "gemma":
            owner, model = _gemma(["composed", "plain"][side])
            owner.activation_checkpointing_enable()
            cache = model.network.new_cache()
            state, later = _gemma_state(), _gemma_state()
            commit, end = (None, 5) if extend else (5, 5)
        else:
            model = _checkpointed(family, side)
            state = later = _states()[2]
            cache = _prefilled(model, state, 4)
            commit, end = (None, 12) if extend else (12, 12)
        model.eval()
        prediction = model.predict(state, cache=cache, commit_until=commit)
        if extend:
            with torch.no_grad():
                model.predict(later, cache=cache, commit_until=end)
        assert cache.get_seq_length() == end
        results.append(_gradients_of(prediction, model))
    _assert_same_gradients(results[1], results[0])
