"""The cache of a clean prefix on the LLaDA port, whose attention is its own.

Each attention layer appends the rotated keys and the values of the new
positions to transformers' ``DynamicCache`` with ``cache.update`` (as the
DDiT network's does) and attends to all of them; the mask is then ``[B, 1,
q, p + q]`` and the positions default to ``p .. p + q - 1``. Every option of
``LLaDAConfig`` keeps the computation outside the attention per position
(the rotary frequencies depend on ``rope_theta`` alone), so every
configuration declares ``"prefix_cache"``.

The published LLaDA weights were trained bidirectionally. A bidirectional
call (no structure) on a non-empty cache is refused by the check of the
structure that ``predict`` makes on every cached call, since the cached
positions would see later ones; declaring the capability says that the
cached call is exact under a structure whose prefix does not look forward,
not what the published weights generate under such a structure.

As for the other networks (``tests/models/test_prefix_cache.py``,
``tests/models/test_prefix_cache_ports.py``), the promise tested is the
comparison on the same state: float64 to an absolute 1e-10, float32 to
``torch.testing.assert_close``'s defaults; these are the thresholds of the
small configurations below, not bounds for every input. The weights are
replaced by random values large enough for the attention to be far from
uniform, so that a wrong key or position shows.
"""

import math
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.functional.block import block_causal_structure
from dlmkit.methods import BoundMethod, llada_method
from dlmkit.models import (
    LLaDAModelLM,
)
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.samplers import BlockDiffusionSampler
from dlmkit.types import DiffusionState, Prediction

# The builder of the replaced model, which ``tests/plain/`` imports from here.
from tests.models.ports.composed_ports import llada_cache_model as _model  # noqa: F401
from tests.samplers.test_block_diffusion_cache import _Calls
from tests.support.published_layouts import tiny_llada_published

pytestmark = pytest.mark.filterwarnings("error")

V = 64
MASK = 60
FLOAT64_ATOL = 1e-10
DTYPES = [torch.float64, torch.float32]
# Short enough for the calls below to pass the end of the rotary table, after
# which each call computes a table of its own.
MAX_POSITIONS = 32

SIZES: dict[str, Any] = {
    "vocab_size": V,
    "hidden_size": 32,
    "mlp_hidden_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": MAX_POSITIONS,
    "mask_token_id": MASK,
    "rope_theta": 10000.0,
    "pad_token_id": 0,
    "eos_token_id": 0,
}
# The options of LLaDAConfig that change how the attention, the positions or
# the normalisation are computed (the others are sizes, token ids and the
# initialisation).
OPTIONS: dict[str, dict[str, Any]] = {
    "default": {},
    "rotation_in_dtype": {"rope_full_precision": False},
    "all_heads_for_keys": {"num_key_value_heads": 4},
    "any_attention_kernel": {"exact_attention_kernel": False},
    "other_theta_and_eps": {"rope_theta": 500000.0, "rms_norm_eps": 1e-2},
    "long_table": {"max_position_embeddings": 4096},
}


def _config(layers: int = 2, **options: Any) -> LLaDAConfig:
    arguments: dict[str, Any] = {**SIZES, "num_hidden_layers": layers, **options}
    return LLaDAConfig(**arguments)


def _randomize(module: nn.Module, seed: int = 0, scale: float = 0.3) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                * scale
            )


def _network(
    *, layers: int = 2, dtype: torch.dtype = torch.float32, seed: int = 0, **options
) -> LLaDAModelLM:
    """A fresh network; the same arguments give the same weights."""
    network = LLaDAModelLM(_config(layers, **options))
    _randomize(network, seed)
    return network.to(dtype).eval()


def _bound(
    *, layers: int = 2, dtype: torch.dtype = torch.float32, seed: int = 0, **options
) -> BoundMethod:
    network = _network(layers=layers, dtype=dtype, seed=seed, **options)
    return llada_method(mask_token_id=MASK).bind(network)


def _network_of(model: BoundMethod) -> LLaDAModelLM:
    return cast(LLaDAModelLM, model.network)


def _layer(cache: DynamicCache, index: int) -> DynamicLayer:
    return cast(DynamicLayer, cache.layers[index])


def _lengths(cache: DynamicCache) -> list[int]:
    return [_layer(cache, i).get_seq_length() for i in range(len(cache.layers))]


def _layer_tensors(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    layers = [_layer(cache, i) for i in range(len(cache.layers))]
    return [
        (cast(Tensor, layer.keys).clone(), cast(Tensor, layer.values).clone())
        for layer in layers
    ]


def _same(first: list[tuple[Tensor, Tensor]], second: list[tuple[Tensor, Tensor]]):
    assert len(first) == len(second)
    for (k1, v1), (k2, v2) in zip(first, second, strict=True):
        assert torch.equal(k1, k2)
        assert torch.equal(v1, v2)


def _close(actual: Tensor, expected: Tensor, dtype: torch.dtype) -> None:
    """An absolute 1e-10 for float64 tensors, ``assert_close``'s defaults
    otherwise."""
    if dtype == torch.float64 and actual.dtype == torch.float64:
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=FLOAT64_ATOL)
    else:
        torch.testing.assert_close(actual, expected)


def _log_probs(prediction: Prediction) -> Tensor:
    assert prediction.log_probs is not None
    return prediction.log_probs


def _tokens(batch: int, length: int, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(3, MASK, (batch, length), generator=generator)


class _RawOutputs:
    """Records the network's raw output of every call."""

    def __init__(self, network: nn.Module) -> None:
        self.outputs: list[Tensor] = []
        network.register_forward_hook(self._hook)

    def _hook(self, module: nn.Module, args: Any, output: Any) -> None:
        self.outputs.append(output.logits.detach().clone())

    def pop(self) -> Tensor:
        return self.outputs.pop()


def _block_state(
    x: Tensor, lo: int, hi: int, block: int, step: int, seed: int = 0
) -> DiffusionState:
    """A call of the block sampler: the clean prefix ``x[:, :lo]`` and the
    block ``lo .. hi - 1`` partly masked, under the block-causal structure."""
    generator = torch.Generator().manual_seed(seed + step)
    tokens = x[:, :hi].clone()
    masked = torch.rand(tokens.shape, generator=generator) < 0.5 / (step + 1)
    masked[:, :lo] = False
    tokens[masked] = MASK
    t = torch.zeros(x.shape[0], hi)
    t[:, lo:hi] = 0.8 / (step + 1)
    return DiffusionState(
        x=tokens,
        t=t,
        attention_structure=block_causal_structure(hi, block),
        position_ids=torch.arange(hi)[None],
    )


# --- the same state, with and without the cache -------------------------------


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("option", list(OPTIONS))
def test_cached_predictions_agree_with_the_uncached_ones_on_the_same_state(
    option: str, dtype: torch.dtype
) -> None:
    """Block by block as the block sampler calls the model, past the end of
    the rotary table (except with the long table); then the keys and values
    written block by block against those of one call."""
    block, length, layers = 8, 40, 2
    model = _bound(dtype=dtype, **OPTIONS[option])
    assert "prefix_cache" in _network_of(model).capabilities
    raw = _RawOutputs(model.network)
    x = _tokens(2, length)
    cache = DynamicCache()
    p = 0
    with torch.no_grad():
        for lo in range(0, length, block):
            for step in range(2):
                state = _block_state(x, lo, lo + block, block, step)
                cached = model.predict(state, cache=cache, commit_until=lo)
                cached_raw = raw.pop()
                uncached = model.predict(state)
                uncached_raw = raw.pop()
                assert cached_raw.shape[1] == lo + block - p
                _close(cached_raw, uncached_raw[:, p:], dtype)
                _close(_log_probs(cached), _log_probs(uncached)[:, p:], dtype)
                assert _lengths(cache) == [lo] * layers
                p = lo
        last = length - block
        whole = DynamicCache()
        model.predict(
            _block_state(x, last, length, block, 0), cache=whole, commit_until=last
        )
    for (keys, values), (whole_keys, whole_values) in zip(
        _layer_tensors(cache), _layer_tensors(whole), strict=True
    ):
        assert keys.shape[-2] == whole_keys.shape[-2] == last
        _close(keys, whole_keys, dtype)
        _close(values, whole_values, dtype)


def _prefill_structure(length: int, start: int) -> Tensor:
    """Causal over the prompt and the committed blocks before ``start``; the
    block from ``start`` attends to everything before it and to itself."""
    structure = torch.ones(length, length, dtype=torch.bool).tril()
    structure[start:, start:] = True
    return structure[None, None]


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_a_causal_prefill_block_calls_and_causal_commits(dtype: torch.dtype) -> None:
    """A causal prompt kept in the cache, each block attending to the cache
    and to itself, and a decided block kept as computed causally; each call
    against one uncached pass under the corresponding structure."""
    prompt, block, blocks = 6, 4, 3
    model = _bound(dtype=dtype)
    x = _tokens(2, prompt + block * blocks, seed=5)
    cache = DynamicCache()
    p = 0
    with torch.no_grad():
        for index in range(blocks):
            start = prompt + index * block
            length = start + block
            for step in range(2):
                tokens = x[:, :length].clone()
                if step == 0:
                    tokens[:, start:] = MASK
                state = DiffusionState(
                    x=tokens,
                    t=torch.zeros(2, length),
                    attention_structure=_prefill_structure(length, start),
                    position_ids=torch.arange(length)[None],
                )
                cached = model.predict(state, cache=cache, commit_until=start)
                uncached = model.predict(state)
                _close(_log_probs(cached), _log_probs(uncached)[:, p:], dtype)
                p = start
            assert _lengths(cache) == [start] * 2


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_padding_positions_per_row_and_a_causal_boundary_inside_a_block(
    dtype: torch.dtype,
) -> None:
    """Rectangular masks with padding (a left-padded row, a padded key inside
    another row's prefix) and positions of each row's own, some beyond the
    rotary table."""
    model = _bound(dtype=dtype)
    length = 14
    x = _tokens(2, length, seed=3)
    x[:, 10:] = MASK
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[0, :2] = False  # left padding
    valid[1, 3] = False  # a padded key inside the prefix
    positions = torch.stack(
        [(torch.arange(length) - 2).clamp(min=0), torch.arange(length) * 2 + 5]
    )
    causal = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
    t = torch.zeros(2, length)
    t[:, 10:] = torch.tensor([[0.8], [0.3]])
    state = DiffusionState(
        x=x,
        t=t,
        attention_mask=valid,
        attention_structure=causal,
        position_ids=positions,
    )
    cache = DynamicCache()
    with torch.no_grad():
        uncached = _log_probs(model.predict(state))
        first = model.predict(state, cache=cache, commit_until=5)
        second = model.predict(state, cache=cache, commit_until=9)
        third = model.predict(state, cache=cache)
    assert _lengths(cache) == [9, 9]
    # The padded positions' own outputs are unspecified; the others agree.
    _close(_log_probs(first)[valid], uncached[valid], dtype)
    _close(_log_probs(second)[valid[:, 5:]], uncached[:, 5:][valid[:, 5:]], dtype)
    _close(_log_probs(third), uncached[:, 9:], dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_negative_positions_and_positions_past_the_table(dtype: torch.dtype) -> None:
    """Positions below 0 and beyond the table make each call compute a table
    of its own, from the lowest position; the cached call's table starts
    elsewhere than the uncached one's, and the rows still agree."""
    model = _bound(dtype=dtype)
    length = 12
    x = _tokens(2, length, seed=8)
    x[:, 8:] = MASK
    positions = torch.stack([torch.arange(length) - 5, torch.arange(length) + 30])
    t = torch.zeros(2, length)
    t[:, 8:] = 0.5
    state = DiffusionState(
        x=x,
        t=t,
        attention_structure=block_causal_structure(length, 4),
        position_ids=positions,
    )
    cache = DynamicCache()
    with torch.no_grad():
        uncached = _log_probs(model.predict(state))
        first = model.predict(state, cache=cache, commit_until=4)
        second = model.predict(state, cache=cache, commit_until=8)
        third = model.predict(state, cache=cache)
    _close(_log_probs(first), uncached, dtype)
    _close(_log_probs(second), uncached[:, 4:], dtype)
    _close(_log_probs(third), uncached[:, 8:], dtype)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_padding_without_a_structure_agrees_with_the_uncached_call(
    dtype: torch.dtype, side: str
) -> None:
    """Without a structure every position sees every other, so the cache can
    only start empty; the uncached call then takes the padding mask itself
    (a key bias), which must hide the same keys as the rectangular mask."""
    model = _bound(dtype=dtype)
    length = 10
    x = _tokens(2, length, seed=7)
    x[:, 6:] = MASK
    valid = torch.ones(2, length, dtype=torch.bool)
    if side == "left":
        valid[0, :3] = False
    else:
        valid[0, -3:] = False
    state = DiffusionState(
        x=x,
        t=torch.tensor([0.4, 0.7]),
        attention_mask=valid,
        position_ids=(valid.long().cumsum(-1) - 1).clamp(min=0),
    )
    cache = DynamicCache()
    with torch.no_grad():
        uncached = _log_probs(model.predict(state))
        read = _log_probs(model.predict(state, cache=cache))
        kept = _log_probs(model.predict(state, cache=cache, commit_until=length))
    assert _lengths(cache) == [length] * 2
    for cached in (read, kept):
        _close(cached[valid], uncached[valid], dtype)


def test_a_direct_call_takes_a_padding_mask_over_the_cached_and_new_keys() -> None:
    """A ``[B, p + L]`` padding mask in a direct call: the rows of one call on
    all ``p + L`` positions in which the first ``p`` see only each other and
    no row sees a padded key; without positions, those after the cache."""
    network = _network(dtype=torch.float64)
    ids = _tokens(2, 12, seed=4)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, 2] = False
    positions = torch.arange(12)[None].expand(2, 12)
    allowed = valid[:, None, None, :].expand(2, 1, 12, 12).clone()
    allowed[:, :, :7, 7:] = False
    with torch.no_grad():
        whole = network(
            input_ids=ids, attention_mask=allowed, position_ids=positions
        ).logits
        cache = DynamicCache()
        network(
            input_ids=ids[:, :7],
            attention_mask=valid[:, :7],
            position_ids=positions[:, :7],
            cache=cache,
        )
        lengths = _lengths(cache)
        rest = network(input_ids=ids[:, 7:], attention_mask=valid, cache=cache).logits
        # A padding mask with no padded key is the call without a mask.
        outputs = []
        for mask in (torch.ones(2, 12, dtype=torch.bool), None):
            each = DynamicCache()
            network(input_ids=ids[:, :7], cache=each)
            outputs.append(
                network(input_ids=ids[:, 7:], attention_mask=mask, cache=each).logits
            )
    assert lengths == [7, 7]
    _close(rest, whole[:, 7:], torch.float64)
    assert torch.equal(outputs[0], outputs[1])


def test_the_cached_keys_are_rotated_at_their_positions_and_not_repeated() -> None:
    """The cache holds each layer's keys after the rotation and before they
    are shared among the query heads: ``[B, key heads, p, head width]``."""
    network = _network()
    cache = DynamicCache()
    with torch.no_grad():
        network(input_ids=_tokens(2, 5), cache=cache)
    keys = cast(Tensor, _layer(cache, 0).keys)
    values = cast(Tensor, _layer(cache, 0).values)
    assert tuple(keys.shape) == tuple(values.shape) == (2, 2, 5, 8)


def test_a_square_mask_after_cached_positions_is_refused() -> None:
    network = _network()
    cache = DynamicCache()
    with torch.no_grad():
        network(input_ids=_tokens(2, 4), cache=cache)
        with pytest.raises(ValueError, match=r"p \+ L"):
            network(
                input_ids=_tokens(2, 3),
                attention_mask=torch.ones(2, 1, 3, 3, dtype=torch.bool),
                cache=cache,
            )


# --- the declaration -------------------------------------------------------------


@pytest.mark.parametrize("option", list(OPTIONS))
def test_every_configuration_declares_the_cache(option: str) -> None:
    assert "prefix_cache" in LLaDAModelLM(_config(**OPTIONS[option])).capabilities


def test_the_published_configuration_declares_the_cache() -> None:
    config = LLaDAConfig(**tiny_llada_published())
    assert "prefix_cache" in LLaDAModelLM(config).capabilities


def _bidirectional_state(length: int = 8) -> DiffusionState:
    """A state as the published weights were trained on: no structure, every
    position sees every other."""
    return DiffusionState(
        x=_tokens(2, length),
        t=torch.tensor([0.3, 0.6]),
        position_ids=torch.arange(length)[None],
    )


def test_a_bidirectional_call_on_a_non_empty_cache_is_refused_by_the_structure() -> (
    None
):
    """The published configuration and bidirectional states: the check of
    the structure that every cached call makes refuses a non-empty cache (the
    cached positions would see later ones) and a commit short of the whole
    state; an empty cache, read or filled with all positions, is taken."""
    config = LLaDAConfig(**tiny_llada_published())
    network = LLaDAModelLM(config).eval()
    model = llada_method(mask_token_id=config.mask_token_id).bind(network)
    state = _bidirectional_state()
    cache = DynamicCache()
    with torch.no_grad():
        uncached = _log_probs(model.predict(state))
        read = _log_probs(model.predict(state, cache=cache))
        with pytest.raises(ValueError, match=r"row 0 .* column 3"):
            model.predict(state, cache=cache, commit_until=3)
        assert all(length == 0 for length in _lengths(cache))
        model.predict(state, cache=cache, commit_until=8)
        assert _lengths(cache) == [8] * config.num_hidden_layers
        longer = DiffusionState(
            x=torch.cat([state.x, _tokens(2, 4, seed=1)], dim=1),
            t=state.t,
            position_ids=torch.arange(12)[None],
        )
        before = _layer_tensors(cache)
        with pytest.raises(ValueError, match=r"row 0 .* column 8"):
            model.predict(longer, cache=cache)
    _same(_layer_tensors(cache), before)
    torch.testing.assert_close(read, uncached)


@pytest.mark.parametrize("layers", [1, 3])
def test_a_cache_of_another_number_of_layers_is_refused(layers: int) -> None:
    other = _network(layers=layers)
    network = _network()
    cache = DynamicCache()
    with torch.no_grad():
        other(input_ids=_tokens(2, 4), cache=cache)
        with pytest.raises(ValueError, match=f"{layers} layers"):
            network(input_ids=_tokens(2, 3), cache=cache)
    assert _lengths(cache) == [4] * layers


@pytest.mark.parametrize("layers", [1, 3])
def test_predict_refuses_a_cache_of_another_number_of_layers(layers: int) -> None:
    other = _bound(layers=layers)
    model = _bound()
    x = _tokens(2, 8)
    cache = DynamicCache()
    with torch.no_grad():
        other.predict(_block_state(x, 4, 8, 4, 0), cache=cache, commit_until=4)
        before = _layer_tensors(cache)
        with pytest.raises(ValueError, match=f"{layers} layers"):
            model.predict(_block_state(x, 4, 8, 4, 0), cache=cache)
    _same(_layer_tensors(cache), before)


def test_an_empty_cache_is_taken_whatever_its_layers() -> None:
    """With no positions cached there is nothing to compare: the call fills
    the layers."""
    network = _network()
    cache = DynamicCache()
    with torch.no_grad():
        network(input_ids=_tokens(2, 4), cache=cache)
    assert _lengths(cache) == [4, 4]


# --- failures --------------------------------------------------------------------


class _Boom(Exception):
    pass


def _raise(*_: Any) -> None:
    raise _Boom


def _fail_in_middle_layer(model: BoundMethod) -> Any:
    return _network_of(model).model.transformer.blocks[1].register_forward_hook(_raise)


def _fail_in_parameterization(model: BoundMethod) -> Any:
    return model.parameterization.register_forward_pre_hook(_raise)


FAILURES: dict[str, Callable[[BoundMethod], Any]] = {
    "middle_layer": _fail_in_middle_layer,
    "parameterization": _fail_in_parameterization,
}


@pytest.mark.parametrize("prefix", [0, 4])
@pytest.mark.parametrize("name", list(FAILURES))
def test_a_failed_call_restores_the_cache_and_it_can_be_used_again(
    name: str, prefix: int
) -> None:
    model = _bound(layers=3, dtype=torch.float64)
    x = _tokens(2, 12)
    state = _block_state(x, 8, 12, 4, 0)
    cache = DynamicCache()
    reference = DynamicCache()
    with torch.no_grad():
        if prefix:
            for each in (cache, reference):
                model.predict(state, cache=each, commit_until=prefix)
        before = _layer_tensors(cache)
        handle = FAILURES[name](model)
        with pytest.raises(_Boom):
            model.predict(state, cache=cache, commit_until=8)
        handle.remove()
        if prefix:
            _same(_layer_tensors(cache), before)
            assert _lengths(cache) == [prefix] * 3
        else:
            # The layers created by the call are left with no positions.
            assert all(length == 0 for length in _lengths(cache))
        after = model.predict(state, cache=cache, commit_until=8)
        expected = model.predict(state, cache=reference, commit_until=8)
    assert torch.equal(_log_probs(after), _log_probs(expected))
    _same(_layer_tensors(cache), _layer_tensors(reference))


def test_read_only_calls_leave_the_cache_unchanged() -> None:
    model = _bound(dtype=torch.float64)
    x = _tokens(2, 12)
    state = _block_state(x, 8, 12, 4, 0)
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=8)
        before = _layer_tensors(cache)
        first = model.predict(state, cache=cache)
        second = model.predict(state, cache=cache)
    _same(_layer_tensors(cache), before)
    assert torch.equal(_log_probs(first), _log_probs(second))


# --- the block sampler -------------------------------------------------------------


def _block_sampler_model(dtype: torch.dtype) -> BoundMethod:
    model = _bound(dtype=dtype)
    method = model.method.swap(
        objective=BlockDiffusionObjective(4), parameterization=SUBSParameterization()
    )
    return method.bind(model.network)


PROMPTS: dict[str, dict[str, Any]] = {
    "no_prompt": {"batch_size": 2, "seq_len": 16},
    "prompt": {
        "prompt_ids": torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11]] * 2),
        "seq_len": 16,
    },
}


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("prompt", list(PROMPTS))
def test_the_block_sampler_with_the_cache_on_a_llada_model(
    prompt: str, dtype: torch.dtype
) -> None:
    model = _block_sampler_model(dtype)
    calls = _Calls(model)
    out = BlockDiffusionSampler(4, use_cache=True).sample(
        model, generator=torch.Generator().manual_seed(3), **PROMPTS[prompt]
    )
    assert out.nfe == len(calls.calls)
    p = 0
    for call in calls.calls:
        state = call["state"]
        lo = state.x.shape[1] - 4
        assert call["commit_until"] == lo and call["p"] == p
        expected, expected_raw = calls.uncached(state)
        _close(call["raw"], expected_raw[:, p:], dtype)
        # SUBS normalises in float32 whatever the network's dtype.
        torch.testing.assert_close(call["log_probs"], expected[:, p:])
        p = lo
    uncached = BlockDiffusionSampler(4).sample(
        _block_sampler_model(dtype),
        generator=torch.Generator().manual_seed(3),
        **PROMPTS[prompt],
    )
    assert out.nfe == uncached.nfe


# --- without a cache -------------------------------------------------------------


@pytest.mark.parametrize("option", list(OPTIONS))
def test_without_a_cache_the_call_is_unchanged(option: str) -> None:
    """``cache=None`` is the call without the keyword, bit for bit, with and
    without padding, a structure and positions."""
    network = _network(**OPTIONS[option])
    ids = _tokens(2, 10)
    valid = torch.ones(2, 10, dtype=torch.bool)
    valid[0, :3] = False
    causal = torch.ones(10, 10, dtype=torch.bool).tril().expand(2, 1, 10, 10)
    calls: list[dict[str, Any]] = [
        {},
        {"attention_mask": valid},
        {"attention_mask": causal, "position_ids": torch.arange(10)[None] + 30},
    ]
    with torch.no_grad():
        for inputs in calls:
            plain = network(input_ids=ids, **inputs).logits
            explicit = network(input_ids=ids, cache=None, **inputs).logits
            assert torch.equal(plain, explicit)


# --- padding against an independent computation ------------------------------------


def _rms(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _reference(network: LLaDAModelLM, ids: Tensor, allowed: Tensor) -> Tensor:
    """The network's logits written out in float64, with the keys a query
    may not attend to excluded from its softmax (``-inf``), positions ``0 ..
    L - 1``."""
    config = network.config
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    width = config.hidden_size // heads
    weights = {name: p.double() for name, p in network.named_parameters()}
    h = weights["model.transformer.wte.weight"][ids]
    batch, length, _ = h.shape
    exponents = torch.arange(0, width, 2, dtype=torch.float64) / width
    angles = torch.arange(length, dtype=torch.float64)[:, None] / (
        config.rope_theta**exponents
    )
    angles = torch.cat((angles, angles), dim=-1)

    def rotate(x: Tensor) -> Tensor:
        first, second = x.chunk(2, dim=-1)
        return x * angles.cos() + torch.cat((-second, first), dim=-1) * angles.sin()

    for i in range(config.num_hidden_layers):
        name = f"model.transformer.blocks.{i}."
        x = _rms(h, weights[name + "attn_norm.weight"], config.rms_norm_eps)

        def project(part: str, count: int, x: Tensor = x, name: str = name) -> Tensor:
            out = x @ weights[f"{name}{part}.weight"].T
            return out.view(batch, length, count, width).transpose(1, 2)

        q = rotate(project("q_proj", heads))
        k = rotate(project("k_proj", kv_heads)).repeat_interleave(
            heads // kv_heads, dim=1
        )
        v = project("v_proj", kv_heads).repeat_interleave(heads // kv_heads, dim=1)
        scores = (q @ k.transpose(-1, -2) / math.sqrt(width)).masked_fill(
            ~allowed, float("-inf")
        )
        out = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, -1)
        h = h + out @ weights[name + "attn_out.weight"].T
        x = _rms(h, weights[name + "ff_norm.weight"], config.rms_norm_eps)
        gate = x @ weights[name + "ff_proj.weight"].T
        up = x @ weights[name + "up_proj.weight"].T
        h = (
            h
            + (torch.nn.functional.silu(gate) * up) @ weights[name + "ff_out.weight"].T
        )
    h = _rms(h, weights["model.transformer.ln_f.weight"], config.rms_norm_eps)
    return h @ weights["model.transformer.ff_out.weight"].T


# The port normalises (transformers' RMSNorm) and builds its rotary table in
# float32, and rotates in float32 by default, also with float64 weights; on
# these models the valid positions then differ from the float64 computation
# by at most 2.7e-7 (float64 weights) and 9.1e-7 (float32). Hiding a padded
# key or not changes them by far more than this.
REFERENCE_ATOL = 2e-6


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("padding", ["left", "right", "inside"])
def test_padding_agrees_with_an_independent_computation(
    padding: str, dtype: torch.dtype
) -> None:
    """The padding mask and a structure with padding, as ``predict`` builds
    it, against the network written out with the hidden keys excluded from
    the softmax: the valid positions agree, also in float64 (no bias turns
    into ``-inf`` or into a value that does not hide the key)."""
    model = _bound(dtype=dtype)
    network = _network_of(model)
    length = 12
    ids = _tokens(3, length, seed=9)
    valid = torch.ones(3, length, dtype=torch.bool)
    rows = {"left": (slice(None), slice(0, 3)), "right": (slice(None), slice(-4, None))}
    if padding == "inside":
        valid[:, [2, 7]] = False
    else:
        valid[rows[padding]] = False
    valid[2] = True  # a row without padding in the same batch
    causal = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
    with torch.no_grad():
        padded = network(input_ids=ids, attention_mask=valid).logits
        structured = (causal & valid[:, None, None, :]) | torch.eye(
            length, dtype=torch.bool
        )
        under_structure = network(input_ids=ids, attention_mask=structured).logits
    keys = valid[:, None, None, :].expand(3, 1, length, length)
    expected = _reference(network, ids, keys)
    expected_structured = _reference(network, ids, structured)
    torch.testing.assert_close(
        padded.double()[valid], expected[valid], rtol=0.0, atol=REFERENCE_ATOL
    )
    torch.testing.assert_close(
        under_structure.double()[valid],
        expected_structured[valid],
        rtol=0.0,
        atol=REFERENCE_ATOL,
    )
