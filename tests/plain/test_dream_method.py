"""Dream through ``dream_method`` and its samplers bound to the
publisher-named ``DreamModel`` reproduces the composed Dream model, bit for
bit, against two references:

- the composed model in the same process
  (``DiffusionLanguageModel(dream_config(network=<the port's DreamConfig>))``)
  with the same weights (the names are the same: transformers' Qwen2 names).
  Both networks take their ``forward`` from the same mixin and both models
  call the same prediction, loss and sampling functions, so this comparison
  does not catch a regression of that shared code: it checks what differs,
  the configuration, the backbone's class, the method's components and the
  binding;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``dream``, ``dream_unshifted``, ``dream_sampler`` and
  ``dream_sampler_step``, compared only where the environment is the recorded
  one (else skipped as not run). It was recorded before the two networks
  shared their call, so it does not depend on the shared code of today.

The plain configurations here have ``use_cache=True``, as the published files
do and the port's does not. Every pair is checked to have the same dtype,
attention implementation and shift on both sides (``assert_same_settings``).
"""

import logging
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import diffucoder_sampler, dream_method, dream_sampler
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import DiffusionLanguageModel, diffucoder_config, dream_config
from dlmkit.models import DreamConfig as PortConfig
from dlmkit.models import DreamModel as PortModel
from dlmkit.models.dream._plain_configuration import DreamConfig
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.objectives import MDLMObjective
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import DreamSampler, StepSampler
from dlmkit.types import DiffusionState
from tests.models.ports.test_ports import _write_published
from tests.plain.baseline import cases, record
from tests.plain.test_llada_method import (
    _assert_same_caches,
    _Calls,
    _outcome,
    _sample,
    assert_same,
    assert_same_prediction,
)
from tests.plain.test_transformer_mdlm import _compare_with_baseline

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
ATTENTION = ("sdpa", "eager")


# --- the pair: the composed model and the bound plain model ---------------------


def port_of(composed: DiffusionLanguageModel) -> PortModel:
    return cast(PortModel, composed.network)


def plain_of(bound: BoundMethod) -> DreamModel:
    network = bound.network
    assert type(network) is DreamModel
    return network


def plain_config(port: PortConfig) -> DreamConfig:
    """The publisher-named configuration of the network the port's
    configuration describes, a new object for each network (a network writes
    to the configuration it is built with)."""
    assert port.rope_parameters is not None
    return DreamConfig(
        vocab_size=port.vocab_size,
        hidden_size=port.hidden_size,
        intermediate_size=port.intermediate_size,
        num_hidden_layers=port.num_hidden_layers,
        num_attention_heads=port.num_attention_heads,
        num_key_value_heads=port.num_key_value_heads,
        hidden_act=port.hidden_act,
        max_position_embeddings=port.max_position_embeddings,
        rms_norm_eps=port.rms_norm_eps,
        rope_theta=port.rope_parameters["rope_theta"],
        attention_dropout=port.attention_dropout,
        initializer_range=port.initializer_range,
        mask_token_id=port.mask_token_id,
        pad_token_id=port.pad_token_id,
        bos_token_id=port.bos_token_id,
        eos_token_id=port.eos_token_id,
        shift_logits=port.shift_logits,
        use_cache=True,
    )


def assert_same_settings(plain: DreamModel, port: PortModel) -> None:
    """The settings a comparison states on both sides: the dtype of every
    parameter, the attention implementation and the shift."""
    assert {p.dtype for p in plain.parameters()} == {p.dtype for p in port.parameters()}
    assert plain.config._attn_implementation == port.config._attn_implementation
    assert plain.config.shift_logits is port.config.shift_logits
    assert plain.config.is_causal is port.config.is_causal is False
    assert plain.config.use_cache is True and port.config.use_cache is False


def plain_network(composed: DiffusionLanguageModel) -> DreamModel:
    """The plain network with the composed network's weights, dtype,
    attention implementation and mode."""
    port = port_of(composed)
    # Converted before loading, so that weights of a wider dtype are kept.
    config = plain_config(cast(PortConfig, port.config))
    network = DreamModel(config).to(next(port.parameters()).dtype)
    network.set_attn_implementation(cast(str, port.config._attn_implementation))
    weights = port.state_dict()
    network.load_state_dict(weights, strict=True)
    for name, value in network.state_dict().items():
        assert_same(value, weights[name], name)
    assert_same_settings(network, port)
    return network.train(composed.training)


def cart_objective() -> MDLMObjective:
    return MDLMObjective(cart_p=0.1, normalization="masked")


def bound_of(composed: DiffusionLanguageModel, *, cart: bool = False) -> BoundMethod:
    """The plain network with the composed model's weights, bound to
    ``dream_method`` with the composed model's mask token (and, with
    ``cart``, the objective of Dream's published fine-tuning)."""
    process = cast(MaskedDiffusion, composed.process)
    objective = {"objective": cart_objective()} if cart else {}
    method = dream_method(mask_token_id=process.mask_token_id, **objective)
    bound = method.bind(plain_network(composed))
    return bound.to(next(composed.parameters()).dtype).train(composed.training)


def pair(
    seed: int = 1,
    *,
    shift: bool = True,
    cart: bool = False,
    dtype: torch.dtype = torch.float32,
    attention: str = "sdpa",
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The composed model of the baseline's Dream cases and the bound plain
    model with the same weights."""
    composed = cases.dream(seed=seed, shift=shift, cart=cart).to(dtype)
    port_of(composed).set_attn_implementation(attention)
    return composed, bound_of(composed, cart=cart)


# --- the presets ------------------------------------------------------------------


def _components(model: Any) -> list[Any]:
    parts = (model.process, model.parameterization, model.objective)
    return [to_config(part) for part in parts]


@pytest.mark.parametrize("cart", [False, True], ids=["preset", "cart"])
def test_the_method_has_the_composed_presets_components(cart: bool) -> None:
    composed, bound = pair(cart=cart)
    assert _components(bound) == _components(composed)
    assert cast(MaskedDiffusion, bound.process).mask_token_id == cases.MASK
    assert bound.time_input == composed.config.time_input


def test_the_methods_defaults_are_the_published_models() -> None:
    method = dream_method()
    for config in (dream_config(), diffucoder_config()):
        assert to_config(method.process) == config.process
        assert to_config(method.parameterization) == config.parameterization
        assert to_config(method.objective) == config.objective
    assert cast(MaskedDiffusion, method.process).mask_token_id == 151666
    assert DreamConfig().mask_token_id == 151666


def test_the_samplers_are_the_composed_presets() -> None:
    assert to_config(dream_sampler()) == dream_config().sampler
    assert to_config(diffucoder_sampler()) == diffucoder_config().sampler
    assert to_config(dream_sampler()) == to_config(DreamSampler())
    assert to_config(diffucoder_sampler()) == to_config(DreamSampler(eps=1e-12))
    assert to_config(dream_sampler()) != to_config(diffucoder_sampler())


# --- predictions without a cache --------------------------------------------------


def _valid(length: int) -> Tensor:
    """Three rows: padded on the left, padded on the right, full."""
    valid = torch.ones(3, length, dtype=torch.bool)
    valid[0, :3] = False
    valid[1, -4:] = False
    return valid


def shifted_states(length: int = 12) -> dict[str, DiffusionState]:
    plain = cases.masked_state(cases.tokens(3, length, seed=20), seed=21)
    return {
        "plain": plain,
        "left_padded": cases.padded_state(
            cases.tokens(3, length, seed=20), [3, 0, 5], seed=21
        ),
        "padded": DiffusionState(x=plain.x, t=plain.t, attention_mask=_valid(length)),
        "positionwise_time": DiffusionState(
            x=plain.x, t=plain.t[:, None].expand(3, length).contiguous()
        ),
    }


def structured_states(length: int = 12) -> dict[str, DiffusionState]:
    """The states only the network without the shift takes."""
    plain = cases.masked_state(cases.tokens(3, length, seed=20), seed=21)
    valid = _valid(length)
    block = block_causal_structure(length, 4)
    common: dict[str, Any] = {"x": plain.x, "t": plain.t}
    arange = torch.arange(length)
    return {
        "structure": DiffusionState(
            **common, attention_structure=block, position_ids=arange[None]
        ),
        "causal_structure": DiffusionState(
            **common, attention_structure=block_causal_structure(length, 1)
        ),
        "structure_and_padding": DiffusionState(
            **common, attention_structure=block, attention_mask=valid
        ),
        "positions": DiffusionState(
            **common, position_ids=torch.stack([arange, arange + 7, arange * 3])
        ),
        "padded_positions": DiffusionState(
            **common,
            attention_mask=valid,
            position_ids=(valid.long().cumsum(-1) - 1).clamp(min=0),
        ),
    }


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(shifted_states()))
def test_the_shifted_prediction_is_the_composed_models(
    name: str, dtype: str, attention: str
) -> None:
    composed, bound = pair(dtype=DTYPES[dtype], attention=attention)
    composed.eval()
    bound.eval()
    state = shifted_states()[name]
    with torch.no_grad():
        assert_same_prediction(bound.predict(state), composed.predict(state))


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", [*shifted_states(), *structured_states()])
def test_the_unshifted_prediction_is_the_composed_models(
    name: str, dtype: str, attention: str
) -> None:
    composed, bound = pair(2, shift=False, dtype=DTYPES[dtype], attention=attention)
    composed.eval()
    bound.eval()
    state = (shifted_states() | structured_states())[name]
    with torch.no_grad():
        assert_same_prediction(bound.predict(state), composed.predict(state))


@pytest.mark.parametrize("name", ["structure", "positions", "cache"])
def test_the_shift_refuses_structure_positions_and_the_cache_alike(name: str) -> None:
    composed, bound = pair()
    options: dict[str, Any] = {"cache": DynamicCache()} if name == "cache" else {}
    state = structured_states()["structure" if name == "cache" else name]
    models: list[Any] = [composed, bound]
    outcomes = [
        _outcome(lambda model=model: model.predict(state, **options))
        for model in models
    ]
    assert outcomes[0] is not None
    assert outcomes[0][0] == "IncompatibleComponentsError"
    assert outcomes[1] == outcomes[0]


# --- predictions with the cache of a clean prefix ---------------------------------


Call = tuple[DiffusionState, bool, int | None]
"""A state, whether the call takes the cache, and ``commit_until``."""


def _run_alike(
    composed: DiffusionLanguageModel, bound: BoundMethod, calls: list[Call]
) -> None:
    """Each model with its own cache: the same predictions, and the same keys
    and values after every call."""
    caches = DynamicCache(), DynamicCache()
    with torch.no_grad():
        for state, cached, commit_until in calls:
            options: list[dict[str, Any]] = [
                {"cache": cache, "commit_until": commit_until} if cached else {}
                for cache in caches
            ]
            expected = composed.predict(state, **options[0])
            actual = bound.predict(state, **options[1])
            assert_same_prediction(actual, expected)
            _assert_same_caches(caches[1], caches[0])
    assert caches[0].get_seq_length() > 0


def _unshifted_eval_pair(
    dtype: str, attention: str
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    composed, bound = pair(2, shift=False, dtype=DTYPES[dtype], attention=attention)
    return composed.eval(), bound.eval()


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_block_by_block_cached_predictions_are_the_composed_models(
    dtype: str, attention: str
) -> None:
    """Block by block, as the block sampler calls the model; each cached call
    followed by the uncached call on the same state."""
    composed, bound = _unshifted_eval_pair(dtype, attention)
    calls: list[Call] = []
    for state in cases.block_states(cases.tokens(2, 24, seed=22), 4, seed=23):
        prefix = state.x.shape[1] - 4
        calls += [(state, True, prefix), (state, True, None), (state, False, None)]
    _run_alike(composed, bound, calls)


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_causal_structure_with_padding_and_the_cache_is_the_composed_models(
    dtype: str, attention: str
) -> None:
    composed, bound = _unshifted_eval_pair(dtype, attention)
    clean = cases.tokens(2, 12, seed=24)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[0, :3] = False
    t = torch.zeros(2, 12)
    t[:, 8:] = 0.5
    for mask in (None, valid):
        state = DiffusionState(
            x=torch.cat([clean[:, :8], torch.full((2, 4), cases.MASK)], dim=1),
            t=t,
            attention_mask=mask,
            attention_structure=block_causal_structure(12, 1),
            position_ids=torch.arange(12)[None],
        )
        calls: list[Call] = [
            (state, False, None),
            (state, True, 4),
            (state, True, 8),
            (state, True, None),
        ]
        _run_alike(composed, bound, calls)


# --- the loss, the metrics and the gradients ---------------------------------------


def _gradients(network: nn.Module) -> dict[str, Tensor | None]:
    return {name: parameter.grad for name, parameter in network.named_parameters()}


def _without_gradient(network: nn.Module) -> list[str]:
    return [name for name, grad in _gradients(network).items() if grad is None]


def _loss_and_gradients(
    composed: DiffusionLanguageModel, bound: BoundMethod, index: int, seed: int
) -> None:
    """``method.loss`` on the plain network and the composed model's training
    call: the same loss, metrics, gradients, and parameters without one."""
    batch = cases.batches()[index]
    composed.train()
    bound.train()
    assert_same_settings(plain_of(bound), port_of(composed))
    generators = record.seeded(seed), record.seeded(seed)
    expected = composed(**batch, generator=generators[0])
    expected.loss.backward()
    actual = bound.method.loss(bound.model, batch, generators[1])
    actual.loss.backward()
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    plain, port = _gradients(bound.network), _gradients(composed.network)
    assert plain.keys() == port.keys()
    for name, gradient in port.items():
        assert_same(plain[name], gradient, name)
    assert _without_gradient(bound.network) == _without_gradient(composed.network)
    assert any(gradient is not None for gradient in plain.values())
    assert torch.equal(generators[1].get_state(), generators[0].get_state())


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("cart", [False, True], ids=["preset", "cart"])
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    cart: bool, index: int, attention: str
) -> None:
    composed, bound = pair(cart=cart, attention=attention)
    _loss_and_gradients(composed, bound, index, seed=12)


def test_the_cart_objective_changes_the_loss() -> None:
    losses = []
    for cart in (False, True):
        _, bound = pair(cart=cart)
        losses.append(bound(**cases.batches()[0], generator=record.seeded(12)).loss)
    assert not torch.equal(losses[0], losses[1])


# --- gradient checkpointing ---------------------------------------------------------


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


def _layers(network: nn.Module) -> list[Qwen2DecoderLayer]:
    return [m for m in network.modules() if isinstance(m, Qwen2DecoderLayer)]


def _count_inside_the_layers(network: nn.Module) -> _Calls:
    """Counts the calls of the normalisation before each layer's feed-forward
    part. A layer checkpoints its ``forward``, not its ``__call__``, so its
    own hooks run once either way; the output of this normalisation is saved
    for the backward of the projections after it, so a recomputation reaches
    it."""
    return _Calls([layer.post_attention_layernorm for layer in _layers(network)])


@pytest.mark.parametrize("cart", [False, True], ids=["preset", "cart"])
def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients(
    cart: bool, transformers_messages: list[str]
) -> None:
    """In one loss and its backward every layer runs twice with checkpointing
    and once without, on the plain network as on the composed one, and the
    loss and the gradients are those of the composed model with checkpointing
    and of the plain model without. transformers does not report a cache it
    had to drop, though the plain configuration says ``use_cache``."""
    composed, bound = pair(cart=cart)
    _, unchanged = pair(cart=cart)
    composed.activation_checkpointing_enable()
    plain_of(bound).activation_checkpointing_enable()
    networks = {
        "composed": composed.network,
        "plain": bound.network,
        "unchanged": unchanged.network,
    }
    for name, network in networks.items():
        flags = [layer.gradient_checkpointing for layer in _layers(network)]
        assert flags == [name != "unchanged"] * 2, name
    counts = {name: _count_inside_the_layers(n) for name, n in networks.items()}
    _loss_and_gradients(composed, bound, 0, seed=24)
    unchanged.train()
    out = unchanged(**cases.batches()[0], generator=record.seeded(24))
    out.loss.backward()
    for counter in counts.values():
        counter.remove()
    assert {name: c.counts for name, c in counts.items()} == {
        "composed": [2, 2],
        "plain": [2, 2],
        "unchanged": [1, 1],
    }
    with_checkpointing = _gradients(bound.network)
    for name, gradient in _gradients(unchanged.network).items():
        assert_same(with_checkpointing[name], gradient, name)
    assert transformers_messages == []


# transformers' checkpointed layers run without the cache they are given (in
# training mode with gradients), and the rest of the call does not know. What
# follows depends on the call, and is the composed model's on both sides.


def _prefilled(model: Any, state: DiffusionState, prefix: int) -> DynamicCache:
    cache = DynamicCache()
    if prefix:
        model.eval()
        with torch.no_grad():
            model.predict(state, cache=cache, commit_until=prefix)
    assert cache.get_seq_length() == prefix
    return cache


def _checkpointed_unshifted_pair() -> tuple[DiffusionLanguageModel, BoundMethod]:
    composed, bound = pair(2, shift=False)
    composed.activation_checkpointing_enable()
    plain_of(bound).activation_checkpointing_enable()
    return composed, bound


def test_a_checkpointed_call_ignores_a_cached_prefix_every_query_sees(
    transformers_messages: list[str],
) -> None:
    """The last block of a block-causal state sees the whole prefix, so the
    call has no mask and nothing fails: the prediction is silently that of
    the block alone at its positions, not that of the block after its
    prefix. The composed model and the plain one give the same wrong
    prediction and the same gradients, and transformers logs that it drops
    the cache."""
    composed, bound = _checkpointed_unshifted_pair()
    state = cases.block_states(cases.tokens(2, 12, seed=109), 4, seed=110)[2]
    alone = DiffusionState(
        x=state.x[:, 8:], t=state.t[:, 8:], position_ids=torch.arange(8, 12)[None]
    )
    models: list[Any] = [composed, bound]
    predictions, caches = [], []
    for model in models:
        cache = _prefilled(model, state, 8)
        with torch.no_grad():
            right = model.predict(state, cache=cache)
            block_alone = model.predict(alone)
        model.train()
        transformers_messages.clear()
        prediction = model.predict(state, cache=cache)
        assert any(
            "incompatible with gradient checkpointing" in message
            for message in transformers_messages
        )
        assert_same_prediction(prediction, block_alone)
        assert not torch.allclose(prediction.log_probs, right.log_probs, atol=1e-3)
        assert cache.get_seq_length() == 8
        prediction.log_probs[..., 0].sum().backward()
        predictions.append(prediction)
        caches.append(cache)
    assert_same_prediction(predictions[1], predictions[0])
    _assert_same_caches(caches[1], caches[0])
    port = _gradients(composed.network)
    for name, gradient in _gradients(bound.network).items():
        assert_same(gradient, port[name], name)


REFUSED_CALLS: dict[str, tuple[int, int, int | None, str]] = {
    # The number of tokens in the state, the cached prefix, commit_until, and
    # the error: nothing was written to commit, or the mask covers cached keys
    # that the layers no longer have.
    "commit_from_an_empty_cache": (8, 0, 4, "ValueError"),
    "commit_after_a_prefix": (8, 4, 8, "ValueError"),
    "a_mask_over_the_prefix": (12, 4, None, "RuntimeError"),
}


@pytest.mark.parametrize("name", list(REFUSED_CALLS))
def test_a_checkpointed_call_that_needs_the_cache_fails_alike(name: str) -> None:
    """The error is the composed model's, and the cache is left as it was."""
    length, prefix, commit_until, error = REFUSED_CALLS[name]
    composed, bound = _checkpointed_unshifted_pair()
    states = cases.block_states(cases.tokens(2, 12, seed=109), 4, seed=110)
    state = states[length // 4 - 1]
    models: list[Any] = [composed, bound]
    outcomes = []
    for model in models:
        cache = _prefilled(model, state, prefix)
        model.train()
        outcomes.append(
            _outcome(
                lambda model=model, cache=cache: model.predict(
                    state, cache=cache, commit_until=commit_until
                )
            )
        )
        assert cache.get_seq_length() == prefix
    assert outcomes[0] is not None and outcomes[0][0] == error
    assert outcomes[1] == outcomes[0]


@pytest.mark.parametrize("mode", ["eval", "no_grad"])
def test_nothing_is_checkpointed_without_training_and_the_cache_is_used(
    mode: str,
) -> None:
    composed, bound = _checkpointed_unshifted_pair()
    _, unchanged = pair(2, shift=False)
    state = cases.block_states(cases.tokens(2, 12, seed=109), 4, seed=110)[2]
    models: list[Any] = [composed, bound, unchanged]
    results = []
    for model in models:
        cache = _prefilled(model, state, 8)
        model.train(mode == "no_grad")
        with torch.set_grad_enabled(mode != "no_grad"):
            results.append((model.predict(state, cache=cache, commit_until=12), cache))
        assert cache.get_seq_length() == 12
    for prediction, cache in results[1:]:
        assert_same_prediction(prediction, results[0][0])
        _assert_same_caches(cache, results[0][1])


# --- a checkpoint in the published layout --------------------------------------------


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("shift", [True, False], ids=["shifted", "unshifted"])
def test_a_network_read_from_a_published_file_predicts_and_trains_alike(
    tmp_path: Path, shift: bool, attention: str
) -> None:
    """The file says ``torch_dtype: bfloat16`` and ``use_cache: true``; the
    dtype, the attention and the shift are given when it is read."""
    _, port = _write_published(tmp_path / "published", "dream")
    port.config.shift_logits = shift
    composed = DiffusionLanguageModel(dream_config(network=port.config))
    port_of(composed).load_state_dict(port.state_dict(), strict=True)
    port_of(composed).set_attn_implementation(attention)
    network = DreamModel.from_pretrained(
        tmp_path / "published",
        dtype=torch.float32,
        attn_implementation=attention,
        shift_logits=shift,
    )
    assert_same_settings(network, port_of(composed))
    bound = dream_method(mask_token_id=network.config.mask_token_id).bind(network)
    composed.eval()
    states = shifted_states() if shift else shifted_states() | structured_states()
    with torch.no_grad():
        for state in states.values():
            assert_same_prediction(bound.predict(state), composed.predict(state))
    composed.activation_checkpointing_enable()
    network.activation_checkpointing_enable()
    _loss_and_gradients(composed, bound, 0, seed=12)


# --- the samplers --------------------------------------------------------------------


def _samplers() -> dict[str, DreamSampler]:
    """The baseline's samplers, with the presets for the two defaults."""
    recorded = cases.dream_samplers()
    presets = {"default": dream_sampler(), "diffucoder": diffucoder_sampler()}
    for name, sampler in presets.items():
        assert to_config(sampler) == to_config(recorded[name])
    return recorded | presets


def _padded_prompt() -> dict[str, Any]:
    """The baseline's prompts: the first of two rows padded on the left."""
    valid = torch.tensor([[False, True, True, True], [True, True, True, True]])
    prompt = cases.tokens(2, 4, seed=111).masked_fill(~valid, cases.PAD)
    return {"prompt_ids": prompt, "attention_mask": valid, "seq_len": 12}


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("name", list(cases.dream_samplers()))
def test_the_sampler_gives_the_composed_models_samples(name: str, form: str) -> None:
    composed, bound = pair(3)
    calls: list[dict[str, Any]] = [_padded_prompt()]
    if name in ("origin", "entropy"):
        calls.append({"batch_size": 3, "seq_len": 8})
    for options in calls:
        sampler = _samplers()[name]
        expected, expected_state = _sample(form, sampler, composed, 30, **options)
        actual, actual_state = _sample(form, sampler, bound, 30, **options)
        assert_same(actual.tokens, expected.tokens, "tokens")
        assert actual.nfe == expected.nfe
        assert actual.nfe == (512 if name in ("default", "diffucoder") else 6)
        assert_same(actual.num_masked, expected.num_masked, "num_masked")
        assert torch.equal(actual_state, expected_state)


# --- the baseline recorded at the pinned commit --------------------------------------


def _add_plain_loss_and_gradients(
    outputs: record.Outputs, prefix: str, bound: BoundMethod, seed: int
) -> None:
    """``record.add_loss_and_gradients`` with the bound object; the gradients
    are named as the composed model's (``network.`` and the name, which is the
    same on both networks)."""
    bound.train()
    bound.zero_grad(set_to_none=True)
    batch = cases.batches()[0]
    output = bound.method.loss(bound.model, batch, record.seeded(seed))
    outputs.add(f"{prefix}/output", {"loss": output.loss, "metrics": output.metrics})
    output.loss.backward()
    without = []
    for name, gradient in _gradients(bound.network).items():
        if gradient is None:
            without.append(f"network.{name}")
        else:
            outputs.tensors[f"{prefix}/grad/network.{name}"] = gradient.clone()
    outputs.values[f"{prefix}/without_gradient"] = without


@pytest.mark.recorded_environment
def test_the_bound_predictions_loss_and_gradients_match_the_baseline() -> None:
    # The procedure of record.dream, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(1)
        bound.eval()
        with torch.no_grad():
            state = cases.masked_state(cases.tokens(2, 12, seed=100), seed=101)
            record.add_prediction(outputs, "predict", bound.predict(state))
            clean = cases.tokens(2, 12, seed=102)
            padded = cases.padded_state(clean, [3, 0], seed=103)
            record.add_prediction(outputs, "padded", bound.predict(padded))
        _add_plain_loss_and_gradients(outputs, "train", bound, seed=104)
        _, cart = pair(1, cart=True)
        _add_plain_loss_and_gradients(outputs, "cart", cart, seed=104)
        _, checkpointed = pair(1)
        plain_of(checkpointed).activation_checkpointing_enable()
        _add_plain_loss_and_gradients(outputs, "checkpointed", checkpointed, seed=104)
    _compare_with_baseline("dream", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_unshifted_predictions_and_cache_match_the_baseline() -> None:
    # The procedure of record.dream_unshifted, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(2, shift=False)
        bound.eval()
        cache = DynamicCache()
        block = 4
        with torch.no_grad():
            state = cases.masked_state(cases.tokens(2, 12, seed=105), seed=106)
            record.add_prediction(outputs, "predict", bound.predict(state))
            clean = cases.tokens(2, 12, seed=107)
            padded = cases.padded_state(clean, [3, 0], seed=108)
            record.add_prediction(outputs, "padded", bound.predict(padded))
            states = cases.block_states(cases.tokens(2, 12, seed=109), block, seed=110)
            for index, each in enumerate(states):
                prefix = each.x.shape[1] - block
                cached = bound.predict(each, cache=cache, commit_until=prefix)
                record.add_prediction(outputs, f"cached/{index}", cached)
                record.add_prediction(outputs, f"uncached/{index}", bound.predict(each))
            record.add_cache(outputs, "cache", cache)
    _compare_with_baseline("dream_unshifted", record.finish(outputs))


@pytest.mark.recorded_environment
@pytest.mark.parametrize(
    ("form", "case"),
    [("loop", "dream_sampler"), ("step", "dream_sampler_step")],
    ids=["loop", "step"],
)
def test_the_bound_samples_match_the_baseline(form: str, case: str) -> None:
    # The procedure of record._dream_samples, with the bound object and the
    # presets for the two defaults. Each form has a recorded case of its own.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(3)
        for index, (name, sampler) in enumerate(_samplers().items()):
            generator = record.seeded(112 + index)
            out = _drawn(form, sampler, bound, generator)
            record.add_sample(outputs, name, out, generator)
    _compare_with_baseline(case, record.finish(outputs))


def _drawn(
    form: str, sampler: DreamSampler, bound: BoundMethod, generator: torch.Generator
) -> Any:
    if form == "loop":
        return sampler.sample(bound, generator=generator, **_padded_prompt())
    steps = StepSampler(sampler.scheduler(bound))
    return steps.sample(bound, generator=generator, **_padded_prompt())
