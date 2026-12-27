"""Dream through ``dream_method`` and its samplers bound to the
publisher-named ``DreamModel``: the components of the presets, what the shift
refuses, gradient checkpointing with the preset's objective and with that of
Dream's published fine-tuning, and ``DreamSampler`` in its two forms.

The values are compared elsewhere: the predictions with and without the shift
and the cache, the losses, the gradients and the samples (in both forms) with
the recorded baseline in ``tests/plain/test_weighted_baseline.py`` (cases
``dream``, ``dream_unshifted``, ``dream_sampler`` and ``dream_sampler_step``),
and the cached predictions with the uncached ones in
``tests/models/test_prefix_cache_ports.py``.
"""

import copy
import logging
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
from dlmkit.models.dream._plain_configuration import DreamConfig
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import DreamSampler
from dlmkit.types import DiffusionState
from tests.plain.baseline import inputs, procedures, weighted
from tests.plain.test_llada_method import _Calls, _sample
from tests.support.comparisons import (
    assert_same,
    assert_same_caches,
    assert_same_prediction,
    assert_same_samples,
)

pytestmark = pytest.mark.filterwarnings("error")


def plain_of(bound: BoundMethod) -> DreamModel:
    network = bound.network
    assert type(network) is DreamModel
    return network


def dream(seed: int = 1, **options: bool) -> BoundMethod:
    """The baseline's model, with ``use_cache=True`` in its configuration as the
    published files have it (the baseline's has the class's default)."""
    given = weighted.dream(seed, **options)
    config = cast(DreamConfig, copy.deepcopy(plain_of(given).config))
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


@pytest.mark.parametrize("cart", [False, True], ids=["preset", "cart"])
def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients(
    cart: bool, transformers_messages: list[str]
) -> None:
    """In one loss and its backward every layer runs twice with checkpointing
    and once without, and the loss and the gradients are the same.
    transformers does not report a cache it had to drop, though the
    configuration says ``use_cache``."""
    checkpointed, unchanged = dream(cart=cart), dream(cart=cart)
    assert plain_of(checkpointed).config.use_cache is True
    plain_of(checkpointed).activation_checkpointing_enable()
    results = []
    for bound, enabled in ((checkpointed, True), (unchanged, False)):
        flags = [layer.gradient_checkpointing for layer in _layers(bound.network)]
        assert flags == [enabled] * 2
        calls = _count_inside_the_layers(bound.network)
        out = bound.train()(**inputs.batches()[0], generator=procedures.seeded(24))
        out.loss.backward()
        calls.remove()
        assert calls.counts == [2 if enabled else 1] * 2
        results.append((out.loss, _gradients(bound.network)))
    (loss, gradients), (expected_loss, expected) = results
    assert_same(loss, expected_loss, "loss")
    assert any(gradient is not None for gradient in expected.values())
    for name, gradient in expected.items():
        assert_same(gradients[name], gradient, name)
    assert transformers_messages == []


# With a cache, the calls whose layers transformers would run without it are
# refused (``tests/plain/test_cache_under_checkpointing.py``, for every family);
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
    plain_of(checkpointed).activation_checkpointing_enable()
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
