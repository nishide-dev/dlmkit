"""Dream through ``dream_method`` and its samplers bound to the
publisher-named ``DreamModel``: the components of the presets, what the shift
refuses, gradient checkpointing with the preset's objective and with that of
Dream's published fine-tuning, and ``DreamSampler`` in its two forms.

The values are compared elsewhere: the predictions with and without the shift
and the cache, the losses, the gradients and the samples (in both forms) with
the recorded baseline in ``tests/baseline/test_weighted_baseline.py`` (cases
``dream``, ``dream_unshifted``, ``dream_sampler`` and ``dream_sampler_step``),
and the cached predictions with the uncached ones in
``tests/models/test_prefix_cache_ports.py``.

Beside the records, the predictions, the losses, the metrics and the gradients
are compared with those of the same model in float64 and with SDPA attention,
which is no reference for their values.
"""

import copy
import logging
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import diffucoder_sampler, dream_method, dream_sampler
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import DreamSampler
from dlmkit.types import DiffusionState
from tests.baseline import inputs, procedures, weighted
from tests.methods.test_llada_method import _Calls, _sample
from tests.support.comparisons import (
    assert_same,
    assert_same_caches,
    assert_same_prediction,
    assert_same_samples,
)
from tests.support.precision import (
    assert_predicts_alike,
    assert_trains_as_in_float64,
)
from tests.support.published_layouts import write_published
from tests.support.states import shifted_states, valid_positions

pytestmark = pytest.mark.filterwarnings("error")


DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
ATTENTION = ("sdpa", "eager")


def network_of(bound: BoundMethod) -> DreamModel:
    network = bound.network
    assert type(network) is DreamModel
    return network


def dream(seed: int = 1, **options: bool) -> BoundMethod:
    """The baseline's model, with ``use_cache=True`` in its configuration as the
    published files have it (the baseline's has the class's default)."""
    given = weighted.dream(seed, **options)
    config = cast(DreamConfig, copy.deepcopy(network_of(given).config))
    config.use_cache = True
    network = DreamModel(config)
    network.load_state_dict(given.network.state_dict(), strict=True)
    return given.method.bind(network)


# --- the presets ------------------------------------------------------------------


def test_the_methods_defaults_are_the_published_models() -> None:
    method = dream_method()
    assert to_config(method.process) == {
        "type": "masked",
        "schedule": {"type": "log_linear", "eps": 0.0},
        "mask_token_id": 151666,
    }
    assert to_config(method.parameterization) == {"type": "softmax"}
    assert to_config(method.objective) == {
        "type": "mdlm",
        "time_sampler": {
            "type": "uniform",
            "eps": 1e-3,
            "low_discrepancy": False,
            "independent_strata": False,
        },
        "normalization": "token",
    }
    assert method.time_input == "t"
    assert DreamConfig().mask_token_id == 151666
    small = dream().method
    assert cast(MaskedDiffusion, small.process).mask_token_id == inputs.MASK


def test_the_samplers_are_the_routines_defaults() -> None:
    assert to_config(dream_sampler()) == to_config(DreamSampler())
    assert to_config(diffucoder_sampler()) == to_config(DreamSampler(eps=1e-12))
    assert to_config(dream_sampler()) != to_config(diffucoder_sampler())


# --- predictions ------------------------------------------------------------------


def structured_states(length: int = 12) -> dict[str, DiffusionState]:
    """The states only the network without the shift takes."""
    plain = inputs.masked_state(inputs.tokens(3, length, seed=20), seed=21)
    valid = valid_positions(length)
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


STATES = [
    *((True, name) for name in shifted_states()),
    *((False, name) for name in (*shifted_states(), *structured_states())),
]
"""The shift, and a state that the network takes with it."""


def _with_attention(bound: BoundMethod, attention: str) -> BoundMethod:
    network_of(bound).set_attn_implementation(attention)
    return bound


PRECISIONS = [
    ("float64", "eager"),
    ("float32", "sdpa"),
    ("float32", "eager"),
    ("bfloat16", "sdpa"),
    ("bfloat16", "eager"),
]
"""Each dtype and attention implementation, compared with float64 and SDPA."""


@pytest.mark.parametrize(("dtype", "attention"), PRECISIONS)
@pytest.mark.parametrize(("shift", "name"), STATES)
def test_the_prediction_is_that_in_float64(
    shift: bool, name: str, dtype: str, attention: str
) -> None:
    """At every position with SDPA; the two implementations agree at the
    positions that are not padding."""
    bound, exact = (dream(1 if shift else 2, shift=shift) for _ in range(2))
    assert network_of(exact).config._attn_implementation == "sdpa"
    state = (shifted_states() | structured_states())[name]
    assert_predicts_alike(
        _with_attention(bound.to(DTYPES[dtype]), attention),
        exact.double(),
        state,
        positions=state.attention_mask if attention == "eager" else None,
    )


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("shift", [True, False], ids=["shifted", "unshifted"])
def test_a_network_read_from_a_published_file_predicts_and_trains_as_the_written_one(
    tmp_path: Path, shift: bool, attention: str
) -> None:
    """The file says ``torch_dtype: bfloat16`` and ``use_cache: true``; the
    dtype, the attention and the shift are given when it is read. The other
    network is built from the configuration and given the written tensors."""
    tensors, _ = write_published(tmp_path, "dream")
    network = DreamModel.from_pretrained(
        tmp_path,
        dtype=torch.float32,
        attn_implementation=attention,
        shift_logits=shift,
    )
    assert network.config._attn_implementation == attention
    assert network.config.shift_logits is shift
    built = DreamModel(cast(DreamConfig, copy.deepcopy(network.config)))
    built.load_state_dict(tensors, strict=True)
    method = dream_method(mask_token_id=network.config.mask_token_id)
    read, written = method.bind(network), method.bind(built)
    given = shifted_states() if shift else shifted_states() | structured_states()
    with torch.no_grad():
        for state in given.values():
            assert_same_prediction(
                read.eval().predict(state), written.eval().predict(state)
            )
    network.activation_checkpointing_enable()
    results = []
    for bound in (read, written):
        generator = procedures.seeded(12)
        out = bound.train()(**inputs.batches()[0], generator=generator)
        out.loss.backward()
        results.append((out, _gradients(bound.network), generator.get_state()))
    (out, gradients, state), (expected, expected_gradients, expected_state) = results
    assert torch.equal(state, expected_state)
    assert_same(out.loss, expected.loss, "loss")
    assert out.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(out.metrics[name], value, name)
    for name, gradient in expected_gradients.items():
        assert_same(gradients[name], gradient, name)


# --- what the shift refuses --------------------------------------------------------

_DECLARED = "but DreamModel declares positionwise_time in its capabilities."
_BOTH = f"needs a network with attention_structure, position_ids, {_DECLARED}"
REFUSALS = {
    "structure": f"the state {_BOTH}",
    "positions": f"the state needs a network with position_ids, {_DECLARED}",
    "cache": f"the state {_BOTH}",
}


@pytest.mark.parametrize("name", ["structure", "positions", "cache"])
def test_the_shift_refuses_structure_positions_and_the_cache(name: str) -> None:
    bound = dream()
    plain = inputs.masked_state(inputs.tokens(3, 12, seed=20), seed=21)
    arange = torch.arange(12)
    fields: dict[str, Any] = (
        {"position_ids": torch.stack([arange, arange + 7, arange * 3])}
        if name == "positions"
        else {
            "attention_structure": block_causal_structure(12, 4),
            "position_ids": arange[None],
        }
    )
    options: dict[str, Any] = {"cache": DynamicCache()} if name == "cache" else {}
    with pytest.raises(IncompatibleComponentsError) as caught:
        bound.predict(DiffusionState(x=plain.x, t=plain.t, **fields), **options)
    assert str(caught.value) == REFUSALS[name]


# --- the loss, the metrics and the gradients ---------------------------------------


def _gradients(network: nn.Module) -> dict[str, Tensor | None]:
    return {name: parameter.grad for name, parameter in network.named_parameters()}


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("cart", [False, True], ids=["preset", "cart"])
def test_the_loss_metrics_and_gradients_are_those_in_float64(
    cart: bool, index: int, attention: str
) -> None:
    _, gradients = assert_trains_as_in_float64(
        lambda dtype: _with_attention(dream(cart=cart).to(dtype), attention),
        torch.float32,
        inputs.batches()[index],
        seed=12,
    )
    assert any(gradient is not None for gradient in gradients.values())


def test_the_cart_objective_changes_the_loss() -> None:
    losses = []
    for cart in (False, True):
        bound = dream(cart=cart)
        generator = procedures.seeded(12)
        losses.append(bound(**inputs.batches()[0], generator=generator).loss)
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


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("cart", [False, True], ids=["preset", "cart"])
def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients(
    cart: bool, index: int, attention: str, transformers_messages: list[str]
) -> None:
    """In one loss and its backward every layer runs twice with checkpointing
    and once without, and the loss and the gradients are the same.
    transformers does not report a cache it had to drop, though the
    configuration says ``use_cache``."""
    checkpointed, unchanged = (
        _with_attention(dream(cart=cart), attention) for _ in range(2)
    )
    assert network_of(checkpointed).config.use_cache is True
    network_of(checkpointed).activation_checkpointing_enable()
    results = []
    for bound, enabled in ((checkpointed, True), (unchanged, False)):
        flags = [layer.gradient_checkpointing for layer in _layers(bound.network)]
        assert flags == [enabled] * 2
        calls = _count_inside_the_layers(bound.network)
        generator = procedures.seeded(24)
        out = bound.train()(**inputs.batches()[index], generator=generator)
        out.loss.backward()
        calls.remove()
        assert calls.counts == [2 if enabled else 1] * 2
        results.append((out, _gradients(bound.network), generator.get_state()))
    (out, gradients, state), (expected, expected_gradients, expected_state) = results
    assert torch.equal(state, expected_state)
    assert_same(out.loss, expected.loss, "loss")
    assert out.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(out.metrics[name], value, name)
    assert any(gradient is not None for gradient in expected_gradients.values())
    for name, gradient in expected_gradients.items():
        assert_same(gradients[name], gradient, name)
    assert transformers_messages == []


# With a cache, the calls whose layers transformers would run without it are
# refused (``tests/models/test_cache_under_checkpointing.py``, for every family);
# the calls below checkpoint nothing.


def _prefilled(model: Any, state: DiffusionState, prefix: int) -> DynamicCache:
    cache = DynamicCache()
    if prefix:
        model.eval()
        with torch.no_grad():
            model.predict(state, cache=cache, commit_until=prefix)
    assert cache.get_seq_length() == prefix
    return cache


@pytest.mark.parametrize("mode", ["eval", "no_grad"])
def test_nothing_is_checkpointed_without_training_and_the_cache_is_used(
    mode: str,
) -> None:
    checkpointed, unchanged = (dream(2, shift=False) for _ in range(2))
    network_of(checkpointed).activation_checkpointing_enable()
    state = inputs.block_states(inputs.tokens(2, 12, seed=109), 4, seed=110)[2]
    results = []
    for model in (checkpointed, unchanged):
        cache = _prefilled(model, state, 8)
        model.train(mode == "no_grad")
        with torch.set_grad_enabled(mode != "no_grad"):
            results.append((model.predict(state, cache=cache, commit_until=12), cache))
        assert cache.get_seq_length() == 12
    assert_same_prediction(results[0][0], results[1][0])
    assert_same_caches(results[0][1], results[1][1])


# --- the samplers --------------------------------------------------------------------


def _samplers() -> dict[str, DreamSampler]:
    """The baseline's samplers, with the presets for the two defaults."""
    recorded = inputs.dream_samplers()
    presets = {"default": dream_sampler(), "diffucoder": diffucoder_sampler()}
    for name, sampler in presets.items():
        assert to_config(sampler) == to_config(recorded[name])
    return recorded | presets


def _padded_prompt() -> dict[str, Any]:
    """The baseline's prompts: the first of two rows padded on the left."""
    valid = torch.tensor([[False, True, True, True], [True, True, True, True]])
    prompt = inputs.tokens(2, 4, seed=111).masked_fill(~valid, inputs.PAD)
    return {"prompt_ids": prompt, "attention_mask": valid, "seq_len": 12}


@pytest.mark.parametrize("name", list(inputs.dream_samplers()))
def test_the_two_forms_of_the_sampler_give_the_same_samples(name: str) -> None:
    bound = dream(3)
    calls: list[dict[str, Any]] = [_padded_prompt()]
    if name in ("origin", "entropy"):
        calls.append({"batch_size": 3, "seq_len": 8})
    for options in calls:
        sampler = _samplers()[name]
        loop, step = (
            _sample(form, sampler, bound, 30, **options) for form in ("loop", "step")
        )
        assert_same_samples(step, loop)
        assert loop[0].nfe == (512 if name in ("default", "diffucoder") else 6)
