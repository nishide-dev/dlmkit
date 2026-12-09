"""The cache of a clean prefix on the ports that run a transformers backbone:
Nemotron-Labs-Diffusion (Ministral 3) and Dream without the shift (Qwen2).

The ports pass transformers' own cache to the backbone, turn the boolean
mask ``[B, 1, q, p + q]`` into the additive bias of their square masks, and
declare ``"prefix_cache"`` only for rotary embeddings whose frequencies do
not depend on the call (``"default"`` and ``"yarn"``) and, for Dream, only
without the shift (the shifted output at the first new position would come
from the cached position before it). Every other configuration does not
declare it and refuses a direct call with a cache.

As for the DDiT network (``tests/models/test_prefix_cache.py``), the promise
tested is the comparison on the same state: float64 to an absolute 1e-10,
float32 to ``torch.testing.assert_close``'s defaults; these are the
thresholds of the small configurations below, not bounds for every input.
The weights are replaced by random values large enough for the attention
to be far from uniform, so that a wrong key or position shows.
"""

from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import (
    DiffusionLanguageModel,
    DreamConfig,
    DreamModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
    dream_config,
    nemotron_diffusion_config,
)
from dlmkit.models._layers import structured_attention_bias
from dlmkit.models._prefix_cache import backbone_cache_keyword
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.samplers import BlockDiffusionSampler
from dlmkit.types import DiffusionState, Prediction
from tests.samplers.test_block_diffusion_cache import _Calls

# Every warning fails these tests: the backbone's keyword for the cache is
# chosen so that no supported transformers release warns about it.
pytestmark = pytest.mark.filterwarnings("error")

V = 64
MASK = 60
FLOAT64_ATOL = 1e-10
DTYPES = [torch.float64, torch.float32]
PORTS = ["nemotron", "dream"]
ATTENTION = ["sdpa", "eager"]
# Short enough for the calls below to cross it (the original length of YaRN
# and of the threshold-switching embeddings, and Ministral 3's query scaling).
MAX_POSITIONS = 32

SIZES: dict[str, Any] = {
    "vocab_size": V,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": MAX_POSITIONS,
    "mask_token_id": MASK,
}
ROPES: dict[str, dict[str, Any]] = {
    "default": {"rope_type": "default", "rope_theta": 10000.0},
    "yarn": {
        "rope_type": "yarn",
        "rope_theta": 10000.0,
        "factor": 4.0,
        "original_max_position_embeddings": MAX_POSITIONS,
    },
    "dynamic": {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0},
    "longrope": {
        "rope_type": "longrope",
        "rope_theta": 10000.0,
        "short_factor": [1.0, 1.0, 1.0, 1.0],
        "long_factor": [1.0, 2.0, 4.0, 8.0],
        "original_max_position_embeddings": MAX_POSITIONS,
    },
    "linear": {"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0},
    "llama3": {
        "rope_type": "llama3",
        "rope_theta": 10000.0,
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": MAX_POSITIONS,
    },
}
DECLARING_ROPES = ["default", "yarn"]
# "dynamic" and "longrope" change their frequencies with the positions of the
# call; the others are not declared until they are tested.
OTHER_ROPES = ["dynamic", "longrope", "linear", "llama3"]
# Ministral 3 scales its queries by a function of their own position.
_LLAMA_4: dict[str, Any] = {
    "llama_4_scaling_beta": 0.1,
    "original_max_position_embeddings": MAX_POSITIONS,
}

Network = NemotronDiffusionModel | DreamModel


def _nemotron_config(rope: str = "default", layers: int = 2) -> NemotronDiffusionConfig:
    return NemotronDiffusionConfig(
        **SIZES,
        head_dim=8,
        num_hidden_layers=layers,
        rope_parameters={**_LLAMA_4, **ROPES[rope]},
        bos_token_id=1,
        eos_token_id=2,
    )


def _dream_config(
    rope: str = "default", layers: int = 2, shift: bool = False
) -> DreamConfig:
    return DreamConfig(
        **SIZES,
        num_hidden_layers=layers,
        rope_parameters=dict(ROPES[rope]),
        shift_logits=shift,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=0,
    )


def _randomize(module: nn.Module, seed: int = 0, scale: float = 0.3) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                * scale
            )


def _ready(network: Network, attention: str, dtype: torch.dtype, seed: int) -> None:
    _randomize(network, seed)
    network.set_attn_implementation(attention)
    network.to(dtype).eval()


def _network_of(model: DiffusionLanguageModel) -> Network:
    return cast(Network, model.network)


def _network(
    port: str,
    rope: str = "default",
    *,
    layers: int = 2,
    shift: bool = False,
    attention: str = "sdpa",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> Network:
    """A fresh network; the same arguments give the same weights."""
    network: Network = (
        NemotronDiffusionModel(_nemotron_config(rope, layers))
        if port == "nemotron"
        else DreamModel(_dream_config(rope, layers, shift))
    )
    _ready(network, attention, dtype, seed)
    return network


def _model(
    port: str,
    rope: str = "default",
    *,
    layers: int = 2,
    shift: bool = False,
    attention: str = "sdpa",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> DiffusionLanguageModel:
    config = (
        nemotron_diffusion_config(network=_nemotron_config(rope, layers))
        if port == "nemotron"
        else dream_config(network=_dream_config(rope, layers, shift))
    )
    model = DiffusionLanguageModel(config)
    _ready(_network_of(model), attention, dtype, seed)
    return model.eval()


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


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("rope", DECLARING_ROPES)
@pytest.mark.parametrize("port", PORTS)
def test_cached_predictions_agree_with_the_uncached_ones_on_the_same_state(
    port: str, rope: str, dtype: torch.dtype, attention: str
) -> None:
    """Block by block as the block sampler calls the model, past the original
    length of YaRN and of Ministral 3's query scaling; then the keys and
    values written block by block against those of one call."""
    block, length, layers = 8, 40, 2
    model = _model(port, rope, attention=attention, dtype=dtype)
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
@pytest.mark.parametrize("port", PORTS)
def test_a_causal_prefill_block_calls_and_causal_commits(
    port: str, dtype: torch.dtype
) -> None:
    """The publishers' block decoding of Nemotron-Labs-Diffusion: the prompt
    runs causally and is kept, each block attends to the cache and to itself,
    and a decided block is kept as computed causally. Each call against one
    uncached pass under the corresponding structure."""
    prompt, block, blocks = 6, 4, 3
    model = _model(port, dtype=dtype)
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
                # The first call of a block keeps what precedes it (the
                # prompt, or the block just decided, now causal); the second
                # only reads.
                cached = model.predict(state, cache=cache, commit_until=start)
                uncached = model.predict(state)
                _close(_log_probs(cached), _log_probs(uncached)[:, p:], dtype)
                p = start
            assert _lengths(cache) == [start] * 2


def test_nemotron_block_call_on_the_cache_is_the_is_causal_form_bit_for_bit() -> None:
    """The form of the publishers' block call that agrees with their network
    bit for bit (``docs/validation.md``): the prefix runs with the backbone's
    causal switch and fills the cache, the block runs bidirectionally on it.
    The port's call with the rectangular boolean mask gives the same bits."""
    network = _network("nemotron", "yarn")
    ids = _tokens(2, 14, seed=2)
    prefix = 9
    keyword = backbone_cache_keyword(network.model)
    with torch.no_grad():
        switched = DynamicCache()
        network.model(input_ids=ids[:, :prefix], is_causal=True, **{keyword: switched})
        hidden = network.model(
            input_ids=ids[:, prefix:], is_causal=False, **{keyword: switched}
        ).last_hidden_state
        expected = network.lm_head(hidden)

        cache = DynamicCache()
        causal = torch.ones(prefix, prefix, dtype=torch.bool).tril()
        network(
            input_ids=ids[:, :prefix],
            attention_mask=causal.expand(2, 1, prefix, prefix),
            position_ids=torch.arange(prefix)[None],
            cache=cache,
        )
        block = torch.ones(2, 1, 14 - prefix, 14, dtype=torch.bool)
        actual = network(
            input_ids=ids[:, prefix:],
            attention_mask=block,
            position_ids=torch.arange(prefix, 14)[None],
            cache=cache,
        ).logits
    assert torch.equal(actual, expected)
    _same(_layer_tensors(cache), _layer_tensors(switched))


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("port", PORTS)
def test_padding_positions_per_row_and_a_causal_boundary_inside_a_block(
    port: str, dtype: torch.dtype
) -> None:
    """Rectangular masks with padding (a left-padded row, a padded key inside
    another row's prefix) and positions of each row's own."""
    model = _model(port, dtype=dtype)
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


@pytest.mark.parametrize("port", PORTS)
def test_a_direct_call_takes_a_padding_mask_over_the_cached_and_new_keys(
    port: str,
) -> None:
    """A ``[B, p + L]`` padding mask in a direct call: the rows of one call on
    all ``p + L`` positions in which the first ``p`` see only each other and
    no row sees a padded key; without positions, those after the cache."""
    network = _network(port, dtype=torch.float64)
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
    assert lengths == [7, 7]
    _close(rest, whole[:, 7:], torch.float64)


@pytest.mark.parametrize("port", PORTS)
def test_a_square_mask_after_cached_positions_is_refused(port: str) -> None:
    network = _network(port)
    cache = DynamicCache()
    with torch.no_grad():
        network(input_ids=_tokens(2, 4), cache=cache)
        with pytest.raises(ValueError, match=r"p \+ L"):
            network(
                input_ids=_tokens(2, 3),
                attention_mask=torch.ones(2, 1, 3, 3, dtype=torch.bool),
                cache=cache,
            )


# --- what does not declare the cache --------------------------------------------


def _state(length: int = 8) -> DiffusionState:
    return DiffusionState(
        x=_tokens(2, length),
        t=torch.tensor([0.3, 0.6]),
        position_ids=torch.arange(length)[None],
    )


@pytest.mark.parametrize("rope", OTHER_ROPES)
@pytest.mark.parametrize("port", PORTS)
def test_other_rotary_embeddings_do_not_declare_the_cache_and_are_refused(
    port: str, rope: str
) -> None:
    model = _model(port, rope)
    assert "prefix_cache" not in _network_of(model).capabilities
    cache = DynamicCache()
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="prefix_cache"),
    ):
        model.predict(_state(), cache=cache)
    with torch.no_grad(), pytest.raises(ValueError, match=rope):
        model.network(input_ids=_tokens(2, 4), cache=cache)
    assert len(cache.layers) == 0


def _split_call(network: Network, ids: Tensor, prefix: int) -> Tensor:
    """The backbone's hidden states after ``prefix``, computed with a cache of
    the first ``prefix`` positions (the backbone called directly, past the
    port's refusal)."""
    keyword = backbone_cache_keyword(network.model)
    cache = DynamicCache()
    with torch.no_grad():
        network.model(input_ids=ids[:, :prefix], **{keyword: cache})
        return network.model(
            input_ids=ids[:, prefix:], **{keyword: cache}
        ).last_hidden_state


def _one_call(network: Network, ids: Tensor, prefix: int) -> Tensor:
    """The same rows from one call, under the structure in which the first
    ``prefix`` positions see only each other."""
    length = ids.shape[1]
    allowed = torch.ones(length, length, dtype=torch.bool)
    allowed[:prefix, prefix:] = False
    bias = structured_attention_bias(network, allowed.expand(2, 1, length, length))
    with torch.no_grad():
        hidden = network.model(input_ids=ids, attention_mask=bias).last_hidden_state
    return hidden[:, prefix:]


@pytest.mark.parametrize("rope", ["default", "yarn", "dynamic", "longrope"])
@pytest.mark.parametrize("port", PORTS)
def test_why_dynamic_and_longrope_do_not_declare(port: str, rope: str) -> None:
    """With a prefix below the original length and a call that crosses it,
    ``"dynamic"`` and ``"longrope"`` encode the cached positions with other
    frequencies than one call over the whole sequence does; ``"default"`` and
    ``"yarn"`` do not. Each side runs on a fresh network with the same
    weights, since ``"dynamic"`` rewrites its frequencies when called."""
    ids = _tokens(2, 40, seed=6)
    split = _split_call(_network(port, rope, dtype=torch.float64), ids, 24)
    whole = _one_call(_network(port, rope, dtype=torch.float64), ids, 24)
    difference = float((split - whole).abs().max())
    if rope in DECLARING_ROPES:
        assert difference <= FLOAT64_ATOL
    else:
        assert difference > 1e-4


def test_a_shifting_dream_does_not_declare_the_cache_and_is_refused() -> None:
    model = _model("dream", shift=True)
    assert "prefix_cache" not in _network_of(model).capabilities
    cache = DynamicCache()
    # Without position ids, which the shifting network does not take either.
    state = DiffusionState(x=_tokens(2, 8), t=torch.tensor([0.3, 0.6]))
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="prefix_cache"),
    ):
        model.predict(state, cache=cache)
    with torch.no_grad(), pytest.raises(ValueError, match="shift_logits"):
        model.network(input_ids=_tokens(2, 4), cache=cache)
    assert len(cache.layers) == 0


def test_the_published_configurations_declare_as_the_ports_promise() -> None:
    nemotron = NemotronDiffusionModel(_nemotron_config("yarn"))
    assert "prefix_cache" in nemotron.capabilities
    # The published Dream configuration shifts its output.
    assert "prefix_cache" not in DreamModel(_dream_config(shift=True)).capabilities


@pytest.mark.parametrize("layers", [1, 3])
@pytest.mark.parametrize("port", PORTS)
def test_a_cache_of_another_number_of_layers_is_refused(port: str, layers: int) -> None:
    other = _network(port, layers=layers)
    network = _network(port)
    cache = DynamicCache()
    with torch.no_grad():
        other(input_ids=_tokens(2, 4), cache=cache)
        with pytest.raises(ValueError, match=f"{layers} layers"):
            network(input_ids=_tokens(2, 3), cache=cache)
    assert _lengths(cache) == [4] * layers


@pytest.mark.parametrize("port", PORTS)
def test_an_empty_cache_is_taken_whatever_its_layers(port: str) -> None:
    """With no positions cached there is nothing to compare: the call fills
    the layers."""
    network = _network(port)
    cache = DynamicCache()
    with torch.no_grad():
        network(input_ids=_tokens(2, 4), cache=cache)
    assert _lengths(cache) == [4, 4]


# --- failures --------------------------------------------------------------------


class _Boom(Exception):
    pass


def _raise(*_: Any) -> None:
    raise _Boom


def _fail_in_middle_layer(model: DiffusionLanguageModel) -> Any:
    backbone = cast(Network, model.network).model
    return backbone.layers[1].register_forward_hook(_raise)


def _fail_in_parameterization(model: DiffusionLanguageModel) -> Any:
    return model.parameterization.register_forward_pre_hook(_raise)


FAILURES: dict[str, Callable[[DiffusionLanguageModel], Any]] = {
    "middle_layer": _fail_in_middle_layer,
    "parameterization": _fail_in_parameterization,
}


@pytest.mark.parametrize("prefix", [0, 4])
@pytest.mark.parametrize("name", list(FAILURES))
@pytest.mark.parametrize("port", PORTS)
def test_a_failed_call_restores_the_cache_and_it_can_be_used_again(
    port: str, name: str, prefix: int
) -> None:
    model = _model(port, layers=3, dtype=torch.float64)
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


# --- the backbone's keyword --------------------------------------------------------


class _OldBackbone(nn.Module):
    def forward(self, input_ids: Tensor, past_key_values: Any = None) -> None:
        del input_ids, past_key_values


class _NewBackbone(nn.Module):
    def forward(
        self, input_ids: Tensor, cache: Any = None, past_key_values: Any = None
    ) -> None:
        del input_ids, cache, past_key_values


def test_the_backbone_keyword_follows_the_signature() -> None:
    """transformers' backbones take ``cache`` from 5.24 (and warn about
    ``past_key_values`` from then on), ``past_key_values`` before."""
    assert backbone_cache_keyword(_OldBackbone()) == "past_key_values"
    assert backbone_cache_keyword(_NewBackbone()) == "cache"
    for port in PORTS:
        backbone = _network(port).model
        assert backbone_cache_keyword(backbone) in ("cache", "past_key_values")


# --- the block sampler -------------------------------------------------------------


def _block_sampler_model(dtype: torch.dtype) -> DiffusionLanguageModel:
    model = _model("nemotron", "yarn", dtype=dtype)
    model.swap(
        objective=BlockDiffusionObjective(4), parameterization=SUBSParameterization()
    )
    return model.to(dtype).eval()


PROMPTS: dict[str, dict[str, Any]] = {
    "no_prompt": {"batch_size": 2, "seq_len": 16},
    "prompt": {
        "prompt_ids": torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11]] * 2),
        "seq_len": 16,
    },
}


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("prompt", list(PROMPTS))
def test_the_block_sampler_with_the_cache_on_a_nemotron_model(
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


def test_without_a_cache_the_call_is_unchanged() -> None:
    """``cache=None`` is the call without the keyword, bit for bit."""
    for port in PORTS:
        network = _network(port)
        ids = _tokens(2, 10)
        with torch.no_grad():
            plain = network(input_ids=ids).logits
            explicit = network(input_ids=ids, cache=None).logits
        assert torch.equal(plain, explicit)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("port", PORTS)
def test_padding_without_a_structure_agrees_with_the_uncached_call(
    port: str, dtype: torch.dtype, attention: str, side: str
) -> None:
    """Without a structure every position sees every other, so the cache can
    only start empty; the uncached call then takes the padding mask itself
    (no structured mask), which must hide the same keys."""
    model = _model(port, attention=attention, dtype=dtype)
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
