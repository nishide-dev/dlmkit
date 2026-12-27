"""The exact cache of a clean prefix through ``model.predict(state,
cache=..., commit_until=...)``, with the DDiT network without time
conditioning.

What is promised and tested: on the same state, the cached call returns the
uncached prediction of the positions after the cache (compared in float64 to
an absolute 1e-10 and in float32 to ``torch.testing.assert_close``'s
defaults; these are the tests' thresholds on the configurations below, not
bounds for every input); the keys and values a cache holds are those that
one call over the whole prefix computes; what the state and the cache can
show (the two boundary regions of the attention structure, the shape of the
cache) is checked on every call; and after a call that raises, or after a
call that only reads, the layers that existed hold their lengths, keys and
values bit for bit. The network's declaration ``"prefix_cache"`` and the
parameterization's guarantee ``"positionwise"`` are read with the rule of
the capabilities: a class that overrides ``forward`` after the declaration
loses it unless it declares again.

The DDiT network initialises its gates and output layer to zero, under which
a broken cache would still give the same output; every model here has its
weights replaced by nonzero random values.
"""

import math
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    bd3lm_method,
    elf_method,
    sedd_method,
    sedd_uniform_method,
)
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentationConfig,
)
from dlmkit.models.ddit.modeling_ddit import DDiTBackbone, DDiTBlock
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.objectives import D3PMObjective, GaussianX0Objective
from dlmkit.parameterizations import (
    LogScoreParameterization,
    Parameterization,
    PlugInParameterization,
    SoftmaxParameterization,
    SUBSParameterization,
    VelocityParameterization,
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion, UniformDiffusion
from dlmkit.protocols import declared_guarantees
from dlmkit.registry import register
from dlmkit.schedules import CosineGaussianSchedule, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from tests.models import small_models

V = 32
MASK = V - 1
SIZES: dict[str, Any] = {
    "hidden_size": 32,
    "num_layers": 3,
    "num_heads": 2,
    "cond_dim": 16,
    "dropout": 0.0,
}
SMALL: dict[str, Any] = {**SIZES, "num_layers": 2}
FLOAT64_ATOL = 1e-10


def _randomize(module: nn.Module, seed: int = 0, scale: float = 0.2) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                * scale
            )


def _ready(model: BoundMethod, dtype: torch.dtype, hidden_size: int) -> BoundMethod:
    _randomize(model, scale=0.2 * math.sqrt(32 / hidden_size))
    return model.to(dtype).eval()


def _block_model(
    dtype: torch.dtype = torch.float32,
    *,
    block: int = 4,
    **sizes: Any,
) -> BoundMethod:
    options = {**SIZES, **sizes}
    network = DDiTModel(DDiTConfig(vocab_size=V, time_conditioning=False, **options))
    method = bd3lm_method(mask_token_id=MASK, block_size=block, time_range=None)
    return _ready(method.bind(network), dtype, options["hidden_size"])


def _backbone(model: BoundMethod) -> DDiTBackbone:
    return cast(DDiTBackbone, cast(DDiTModel, model.network).backbone)


def _block(model: BoundMethod, index: int) -> DDiTBlock:
    return cast(DDiTBlock, _backbone(model).blocks[index])


def _layer(cache: DynamicCache, index: int) -> DynamicLayer:
    return cast(DynamicLayer, cache.layers[index])


def _assert_nonzero_gates_and_head(model: BoundMethod) -> None:
    backbone = _backbone(model)
    for index in range(len(backbone.blocks)):
        assert bool(_block(model, index).adaLN_modulation.weight.ne(0).any())
    assert bool(backbone.output_layer.adaLN_modulation.weight.ne(0).any())
    assert bool(cast(DDiTModel, model.network).head.weight.ne(0).any())


def _tokens(batch: int, length: int, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, MASK, (batch, length), generator=generator)


def _block_state(
    x: Tensor, lo: int, hi: int, block: int, t_block: Tensor, seed: int = 0
) -> DiffusionState:
    """A call of the block sampler: the clean prefix ``x[:, :lo]`` and the
    block ``lo .. hi - 1`` partly masked at its time, under the block-causal
    structure with the positions ``0 .. hi - 1``."""
    generator = torch.Generator().manual_seed(seed)
    tokens = x[:, :hi].clone()
    masked = torch.rand(tokens.shape, generator=generator) < 0.5
    masked[:, :lo] = False
    tokens[masked] = MASK
    t = torch.zeros(x.shape[0], hi)
    t[:, lo:hi] = t_block[:, None]
    return DiffusionState(
        x=tokens,
        t=t,
        attention_structure=block_causal_structure(hi, block),
        position_ids=torch.arange(hi)[None],
    )


class _RawOutputs:
    """Records the network's raw output of every call."""

    def __init__(self, network: nn.Module) -> None:
        self.outputs: list[Tensor] = []
        self.handle = network.register_forward_hook(self._hook)

    def _hook(self, module: nn.Module, args: Any, output: Any) -> None:
        self.outputs.append(output.logits.detach().clone())

    def pop(self) -> Tensor:
        return self.outputs.pop()


def _close(actual: Tensor, expected: Tensor, dtype: torch.dtype) -> None:
    """The thresholds of the comparison: an absolute 1e-10 for float64
    tensors, the defaults of ``assert_close`` otherwise."""
    if dtype == torch.float64 and actual.dtype == torch.float64:
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=FLOAT64_ATOL)
    else:
        torch.testing.assert_close(actual, expected)


def _log_probs(prediction: Prediction) -> Tensor:
    assert prediction.log_probs is not None
    return prediction.log_probs


def _layer_tensors(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    layers = [_layer(cache, i) for i in range(len(cache.layers))]
    return [
        (cast(Tensor, layer.keys).clone(), cast(Tensor, layer.values).clone())
        for layer in layers
    ]


def _lengths(cache: DynamicCache) -> list[int]:
    return [_layer(cache, i).get_seq_length() for i in range(len(cache.layers))]


def _same(first: list[tuple[Tensor, Tensor]], second: list[tuple[Tensor, Tensor]]):
    assert len(first) == len(second)
    for (k1, v1), (k2, v2) in zip(first, second, strict=True):
        assert torch.equal(k1, k2)
        assert torch.equal(v1, v2)


# --- the same state, with and without the cache -------------------------------------


CONFIGS: dict[str, dict[str, Any]] = {
    "block4_len16_width32_layers2": {
        "block": 4,
        "length": 16,
        "hidden_size": 32,
        "num_layers": 2,
        "num_heads": 2,
    },
    "block8_len64_width64_layers3": {
        "block": 8,
        "length": 64,
        "hidden_size": 64,
        "num_layers": 3,
        "num_heads": 4,
    },
    "block16_len256_width128_layers2": {
        "block": 16,
        "length": 256,
        "hidden_size": 128,
        "num_layers": 2,
        "num_heads": 4,
    },
}
DTYPES = [torch.float64, torch.float32]


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("name", list(CONFIGS))
def test_cached_predictions_agree_with_the_uncached_ones_on_the_same_state(
    name: str, dtype: torch.dtype
) -> None:
    options = dict(CONFIGS[name])
    block, length = options.pop("block"), options.pop("length")
    model = _block_model(dtype, block=block, **options)
    _assert_nonzero_gates_and_head(model)
    raw = _RawOutputs(model.network)
    x = _tokens(2, length)
    cache = DynamicCache()
    p = 0
    with torch.no_grad():
        for lo in range(0, length, block):
            hi = lo + block
            for step in range(2):
                state = _block_state(
                    x, lo, hi, block, torch.tensor([0.9, 0.4]) / (step + 1), seed=step
                )
                cached = model.predict(state, cache=cache, commit_until=lo)
                cached_raw = raw.pop()
                uncached = model.predict(state)
                uncached_raw = raw.pop()
                assert cached_raw.shape[1] == hi - p
                _close(cached_raw, uncached_raw[:, p:], dtype)
                _close(_log_probs(cached), _log_probs(uncached)[:, p:], dtype)
                assert _lengths(cache) == [lo] * options["num_layers"]
                # The block's first call commits the previous block; the
                # second only reads.
                p = lo
        # The keys and values written block by block are those of one call
        # over the whole prefix.
        last = length - block
        whole = DynamicCache()
        model.predict(
            _block_state(x, last, length, block, torch.tensor([0.5, 0.5])),
            cache=whole,
            commit_until=last,
        )
    for (keys, values), (whole_keys, whole_values) in zip(
        _layer_tensors(cache), _layer_tensors(whole), strict=True
    ):
        assert keys.shape[-2] == whole_keys.shape[-2] == last
        _close(keys, whole_keys, dtype)
        _close(values, whole_values, dtype)


def test_a_call_with_an_empty_cache_is_the_uncached_call() -> None:
    model = _block_model(torch.float64)
    state = _block_state(_tokens(2, 12), 8, 12, 4, torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        cached = model.predict(state, cache=DynamicCache())
        uncached = model.predict(state)
    _close(_log_probs(cached), _log_probs(uncached), torch.float64)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_padding_positions_per_row_and_a_causal_boundary_inside_a_block(
    dtype: torch.dtype,
) -> None:
    """Under a causal structure every boundary is allowed, also one inside a
    block; rows with their own positions and padding keep agreeing."""
    model = _block_model(dtype)
    length = 14
    x = _tokens(2, length, seed=3)
    x[:, 10:] = MASK
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[1, 2] = False  # a padded key inside the prefix of one row
    positions = torch.stack([torch.arange(length), torch.arange(length) * 2 + 5])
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
    assert _lengths(cache) == [9] * SIZES["num_layers"]
    # The padded position's own output is unspecified; the others agree.
    _close(_log_probs(first)[valid], uncached[valid], dtype)
    _close(_log_probs(second), uncached[:, 5:], dtype)
    _close(_log_probs(third), uncached[:, 9:], dtype)


def test_a_boundary_inside_a_block_of_a_block_causal_structure_is_refused() -> None:
    model = _block_model()
    state = _block_state(_tokens(2, 12), 8, 12, 4, torch.tensor([0.5, 0.5]))
    cache = DynamicCache()
    with torch.no_grad():
        with pytest.raises(ValueError, match=r"row 4 .* column 6"):
            model.predict(state, cache=cache, commit_until=6)
        model.predict(state, cache=cache, commit_until=4)
        with pytest.raises(ValueError, match=r"row 4 .* column 6"):
            model.predict(state, cache=cache, commit_until=6)
    assert _lengths(cache) == [4] * SIZES["num_layers"]


def _cache_of(model: BoundMethod, length: int, batch: int = 2) -> DynamicCache:
    """A cache holding the first ``length`` positions under a causal
    structure."""
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(
            _causal_state(length + 1, batch), cache=cache, commit_until=length
        )
    return cache


def _causal_state(length: int, batch: int = 2) -> DiffusionState:
    return DiffusionState(
        x=_tokens(batch, length),
        t=torch.zeros(batch, length),
        attention_structure=torch.ones(length, length, dtype=torch.bool).tril()[
            None, None
        ],
        position_ids=torch.arange(length)[None],
    )


def test_a_prefix_row_that_sees_an_uncommitted_column_is_refused() -> None:
    """Region A: with ``p = 2 < c = 4``, row 0 sees column 3. Checking only
    the rows ``0 .. c - 1`` against the columns from ``c`` would pass."""
    model = _block_model()
    cache = _cache_of(model, 2)
    state = _causal_state(8)
    structure = cast(Tensor, state.attention_structure).clone()
    structure[..., 0, 3] = True
    state = DiffusionState(
        x=state.x,
        t=state.t,
        attention_structure=structure,
        position_ids=state.position_ids,
    )
    before = _layer_tensors(cache)
    with torch.no_grad(), pytest.raises(ValueError, match=r"row 0 .* column 3"):
        model.predict(state, cache=cache, commit_until=4)
    _same(_layer_tensors(cache), before)


def test_a_committed_row_that_sees_a_later_column_is_refused() -> None:
    """Region B: with ``p = 2 < c = 4``, row 3 sees column 5."""
    model = _block_model()
    cache = _cache_of(model, 2)
    state = _causal_state(8)
    structure = cast(Tensor, state.attention_structure).clone()
    structure[..., 3, 5] = True
    state = DiffusionState(
        x=state.x,
        t=state.t,
        attention_structure=structure,
        position_ids=state.position_ids,
    )
    with torch.no_grad(), pytest.raises(ValueError, match=r"row 3 .* column 5"):
        model.predict(state, cache=cache, commit_until=4)
    # The same structure only read from position 2 on is accepted.
    with torch.no_grad():
        model.predict(state, cache=cache)


def test_without_a_structure_only_the_whole_or_nothing_is_committed() -> None:
    model = _block_model()
    state = DiffusionState(
        x=_tokens(2, 6), t=torch.zeros(2, 6), position_ids=torch.arange(6)[None]
    )
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache)
        model.predict(state, cache=cache, commit_until=0)
        with pytest.raises(ValueError, match=r"row 0 .* column 3"):
            model.predict(state, cache=cache, commit_until=3)
        model.predict(state, cache=cache, commit_until=6)
        assert _lengths(cache) == [6] * SIZES["num_layers"]
        with pytest.raises(ValueError, match="nothing to predict"):
            model.predict(state, cache=cache)


# --- what predict refuses -----------------------------------------------------------


def test_the_state_and_commit_until_are_checked() -> None:
    model = _block_model()
    state = _causal_state(6)
    with torch.no_grad():
        with pytest.raises(ValueError, match="position_ids"):
            model.predict(
                DiffusionState(
                    x=state.x,
                    t=state.t,
                    attention_structure=state.attention_structure,
                ),
                cache=DynamicCache(),
            )
        cache = _cache_of(model, 6)
        with pytest.raises(ValueError, match="nothing to predict"):
            model.predict(state, cache=cache)
        cache = _cache_of(model, 3)
        with pytest.raises(ValueError, match="commit_until"):
            model.predict(state, cache=cache, commit_until=2)
        with pytest.raises(ValueError, match="commit_until"):
            model.predict(state, cache=cache, commit_until=7)
        with pytest.raises(ValueError, match="commit_until needs a cache"):
            model.predict(state, commit_until=3)
        with pytest.raises(TypeError, match="DynamicCache"):
            model.predict(state, cache=cast(Any, object()))


def _layers_missing(cache: DynamicCache) -> None:
    cache.layers.pop()


def _layer_uninitialised(cache: DynamicCache) -> None:
    cache.layers[1] = DynamicLayer()


def _layer_extra(cache: DynamicCache) -> None:
    extra = DynamicLayer()
    first = _layer(cache, 0)
    extra.update(cast(Tensor, first.keys).clone(), cast(Tensor, first.values).clone())
    cache.layers.append(extra)


def _layer_shorter(cache: DynamicCache) -> None:
    _layer(cache, 2).crop(-1)


def _layer_sliding(cache: DynamicCache) -> None:
    sliding = DynamicSlidingWindowLayer(sliding_window=16)
    first = _layer(cache, 0)
    sliding.update(cast(Tensor, first.keys).clone(), cast(Tensor, first.values).clone())
    cache.layers[0] = sliding


BROKEN_CACHES: dict[str, tuple[Callable[[DynamicCache], None], str]] = {
    "a_layer_missing": (_layers_missing, "layers"),
    "an_uninitialised_layer": (_layer_uninitialised, "length"),
    "an_extra_layer": (_layer_extra, "layers"),
    "unequal_lengths": (_layer_shorter, "length"),
    "a_sliding_window_layer": (_layer_sliding, "DynamicLayer"),
}


@pytest.mark.parametrize("name", list(BROKEN_CACHES))
def test_a_cache_of_another_shape_is_refused(name: str) -> None:
    model = _block_model()
    cache = _cache_of(model, 3)
    breaks, words = BROKEN_CACHES[name]
    breaks(cache)
    with torch.no_grad(), pytest.raises(ValueError, match=words):
        model.predict(_causal_state(6), cache=cache)


def test_a_cache_written_for_another_batch_size_is_refused() -> None:
    model = _block_model()
    cache = _cache_of(model, 3, batch=2)
    with torch.no_grad(), pytest.raises(ValueError, match="batch"):
        model.predict(_causal_state(6, batch=3), cache=cache)


def test_the_network_checks_its_number_of_layers_in_a_direct_call() -> None:
    model = _block_model()
    cache = _cache_of(model, 3)
    _layer_extra(cache)
    network = model.network
    with torch.no_grad(), pytest.raises(ValueError, match="layers"):
        network(
            input_ids=_tokens(2, 2),
            attention_mask=torch.ones(2, 1, 2, 5, dtype=torch.bool),
            position_ids=torch.tensor([[3, 4]]),
            cache=cache,
        )


def test_a_time_conditioned_ddit_is_refused() -> None:
    network = DDiTModel(DDiTConfig(vocab_size=V, time_conditioning=True, **SIZES))
    method = sedd_method(mask_token_id=MASK, time_range=None)
    model = _ready(method.bind(network), torch.float32, SIZES["hidden_size"])
    assert network.config.time_conditioning
    assert "prefix_cache" not in network.capabilities
    state = DiffusionState(
        x=_tokens(2, 6), t=torch.tensor([0.3, 0.6]), position_ids=torch.arange(6)[None]
    )
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="prefix_cache"),
    ):
        model.predict(state, cache=DynamicCache())
    with torch.no_grad(), pytest.raises(ValueError, match="time conditioning"):
        model.network(
            input_ids=_tokens(2, 6),
            timestep=torch.tensor([0.3, 0.6]),
            cache=DynamicCache(),
        )


NON_DECLARING = ["transformer"]


@pytest.mark.parametrize("name", NON_DECLARING)
def test_every_network_that_does_not_declare_the_cache_is_refused(name: str) -> None:
    from tests.models.test_structured_attention import _model

    model = _model(name)
    state = DiffusionState(
        x=torch.randint(0, 60, (2, 8)),
        t=torch.tensor([0.3, 0.6]),
        position_ids=torch.arange(8)[None],
    )
    cache = DynamicCache()
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="prefix_cache"),
    ):
        model.predict(state, cache=cache)
    assert len(cache.layers) == 0


def test_elf_is_refused() -> None:
    from dlmkit.objectives.elf import ELFState

    model = elf_method().bind(ELF(small_models.config("elf"))).eval()
    width = small_models.config("elf").encoder.d_model
    state = ELFState(
        x=torch.randn(2, 6, width),
        t=torch.tensor([0.3, 0.6]),
        decode=torch.tensor([False, False]),
        self_condition=torch.zeros(2, 6, width),
        guidance_scale=torch.ones(2),
    )
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="prefix_cache"),
    ):
        model.predict(state, cache=DynamicCache())


class _StateWithAField(DiffusionState):
    pass


def test_a_subclass_of_the_state_is_refused() -> None:
    model = _block_model()
    base = _causal_state(6)
    state = _StateWithAField(
        x=base.x,
        t=base.t,
        attention_structure=base.attention_structure,
        position_ids=base.position_ids,
    )
    with torch.no_grad(), pytest.raises(IncompatibleComponentsError, match="subclass"):
        model.predict(state, cache=DynamicCache())


class _DDiTWithAStateInput(DDiTModel):
    state_inputs = {"extra": "x"}  # noqa: RUF012 - the declaration being tested

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Redeclared on the subclass, as the rule requires."""
        return super().capabilities

    def forward(self, *args: Any, extra: Any = None, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


def test_a_network_with_state_inputs_is_refused() -> None:
    model = _block_model()
    network = _DDiTWithAStateInput(cast(DDiTConfig, model.network.config))
    model = model.method.bind(network)
    with (
        torch.no_grad(),
        pytest.raises(IncompatibleComponentsError, match="state_inputs"),
    ):
        model.predict(_causal_state(6), cache=DynamicCache())


# --- failures and read-only calls leave the cache as it was -----------------------


class _Boom(Exception):
    pass


def _fail_in_block(index: int) -> Callable[[BoundMethod], Any]:
    def install(model: BoundMethod) -> Any:
        def hook(*_: Any) -> None:
            raise _Boom

        return _block(model, index).register_forward_hook(hook)

    return install


def _fail_in_parameterization(model: BoundMethod) -> Any:
    def hook(*_: Any) -> None:
        raise _Boom

    return model.parameterization.register_forward_pre_hook(hook)


def _interrupt_in_block(model: BoundMethod) -> Any:
    def hook(*_: Any) -> None:
        raise KeyboardInterrupt

    return _block(model, 1).register_forward_hook(hook)


def _drop_the_provided_field(model: BoundMethod) -> Any:
    return model.parameterization.register_forward_hook(lambda *_: Prediction())


FAILURES: dict[str, tuple[Callable[[BoundMethod], Any], type[BaseException]]] = {
    "first_layer": (_fail_in_block(0), _Boom),
    "middle_layer": (_fail_in_block(1), _Boom),
    "parameterization": (_fail_in_parameterization, _Boom),
    "missing_provided_field": (_drop_the_provided_field, IncompatibleComponentsError),
    "interrupt": (_interrupt_in_block, KeyboardInterrupt),
}


@pytest.mark.parametrize("prefix", [0, 4])
@pytest.mark.parametrize("name", list(FAILURES))
def test_a_failed_call_restores_the_cache_and_it_can_be_used_again(
    name: str, prefix: int
) -> None:
    model = _block_model(torch.float64)
    install, error = FAILURES[name]
    state = _block_state(_tokens(2, 12), 8, 12, 4, torch.tensor([0.4, 0.7]))
    cache = DynamicCache()
    reference = DynamicCache()
    with torch.no_grad():
        if prefix:
            for each in (cache, reference):
                model.predict(state, cache=each, commit_until=prefix)
        before = _layer_tensors(cache)
        handle = install(model)
        with pytest.raises(error):
            model.predict(state, cache=cache, commit_until=8)
        handle.remove()
        if prefix:
            _same(_layer_tensors(cache)[: len(before)], before)
            assert _lengths(cache) == [prefix] * SIZES["num_layers"]
        else:
            # The layers created by the call are left with no positions, and
            # with the batch size they were written with.
            assert all(length == 0 for length in _lengths(cache))
        after = model.predict(state, cache=cache, commit_until=8)
        expected = model.predict(state, cache=reference, commit_until=8)
    assert torch.equal(_log_probs(after), _log_probs(expected))
    _same(_layer_tensors(cache), _layer_tensors(reference))


def test_a_cache_emptied_by_a_failure_keeps_its_batch_size() -> None:
    model = _block_model()
    cache = DynamicCache()
    handle = _fail_in_parameterization(model)
    with torch.no_grad(), pytest.raises(_Boom):
        model.predict(_causal_state(6, batch=2), cache=cache, commit_until=3)
    handle.remove()
    with torch.no_grad(), pytest.raises(ValueError, match="batch"):
        model.predict(_causal_state(6, batch=3), cache=cache)
    with torch.no_grad():
        model.predict(_causal_state(6, batch=3), cache=DynamicCache())
        model.predict(_causal_state(6, batch=2), cache=cache)


@pytest.mark.parametrize("failure", [RuntimeError("cannot crop"), KeyboardInterrupt()])
def test_a_failed_restore_is_noted_on_the_error(
    monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    model = _block_model()
    cache = _cache_of(model, 2)
    handle = _fail_in_parameterization(model)

    def broken(self: DynamicLayer, tokens_to_remove: int) -> None:
        raise failure

    monkeypatch.setattr(DynamicLayer, "crop", broken)
    with torch.no_grad(), pytest.raises(_Boom) as info:
        model.predict(_causal_state(6), cache=cache)
    handle.remove()
    assert any("discard" in note for note in getattr(info.value, "__notes__", []))


def _crop_failing_at(
    monkeypatch: pytest.MonkeyPatch, calls: set[int], error: BaseException
) -> list[int]:
    """Make the calls of ``DynamicLayer.crop`` whose index (counted from 0)
    is in ``calls`` raise ``error`` before cutting; the others cut. Returns
    the record of the counts passed."""
    crop = DynamicLayer.crop
    record: list[int] = []

    def failing(self: DynamicLayer, tokens_to_remove: int) -> None:
        index = len(record)
        record.append(tokens_to_remove)
        if index in calls:
            raise error
        crop(self, tokens_to_remove)

    monkeypatch.setattr(DynamicLayer, "crop", failing)
    return record


# The cut after a successful computation can fail at its first layer, or
# after it has cut some layers (a partial cut); a KeyboardInterrupt too.
TRIM_FAILURES: dict[str, tuple[set[int], BaseException]] = {
    "first_layer": ({0}, RuntimeError("cannot crop")),
    "after_a_partial_cut": ({1}, RuntimeError("cannot crop")),
    "interrupt": ({1}, KeyboardInterrupt()),
}


@pytest.mark.parametrize("commit", [False, True])
@pytest.mark.parametrize("name", list(TRIM_FAILURES))
def test_a_failure_while_cutting_after_the_call_restores_the_cache(
    monkeypatch: pytest.MonkeyPatch, name: str, commit: bool
) -> None:
    model = _block_model(torch.float64)
    cache = _cache_of(model, 2)
    reference = _cache_of(model, 2)
    before = _layer_tensors(cache)
    calls, error = TRIM_FAILURES[name]
    record = _crop_failing_at(monkeypatch, calls, error)
    state = _causal_state(6)
    with torch.no_grad(), pytest.raises(type(error)) as info:
        model.predict(state, cache=cache, commit_until=4 if commit else None)
    assert record  # the cut was attempted
    # Cut back to the lengths at the start, so the cache is usable: no note.
    assert _lengths(cache) == [2] * SIZES["num_layers"]
    _same(_layer_tensors(cache), before)
    assert not getattr(info.value, "__notes__", [])
    monkeypatch.undo()
    with torch.no_grad():
        after = model.predict(state, cache=cache, commit_until=4)
        expected = model.predict(state, cache=reference, commit_until=4)
    assert torch.equal(_log_probs(after), _log_probs(expected))
    _same(_layer_tensors(cache), _layer_tensors(reference))


class _Unprintable(RuntimeError):
    """An error whose text cannot be formatted."""

    def __str__(self) -> str:
        raise RuntimeError("formatting failed")


def test_a_restore_error_that_cannot_be_formatted_keeps_the_original_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _block_model()
    cache = _cache_of(model, 2)
    handle = _fail_in_parameterization(model)
    _crop_failing_at(monkeypatch, set(range(100)), _Unprintable())
    with torch.no_grad(), pytest.raises(_Boom) as info:
        model.predict(_causal_state(6), cache=cache)
    handle.remove()
    assert any("discard" in note for note in getattr(info.value, "__notes__", []))


def test_a_failed_cut_after_the_call_that_cannot_be_restored_is_noted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _block_model()
    cache = _cache_of(model, 2)
    _crop_failing_at(monkeypatch, set(range(100)), RuntimeError("cannot crop"))
    with torch.no_grad(), pytest.raises(RuntimeError, match="cannot crop") as info:
        model.predict(_causal_state(6), cache=cache)
    assert any("discard" in note for note in getattr(info.value, "__notes__", []))


def test_read_only_calls_leave_the_cache_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _block_model(torch.float64)
    cache = _cache_of(model, 4)
    before = _layer_tensors(cache)
    removed: list[int] = []
    crop = DynamicLayer.crop

    def recording(self: DynamicLayer, tokens_to_remove: int) -> None:
        removed.append(tokens_to_remove)
        crop(self, tokens_to_remove)

    monkeypatch.setattr(DynamicLayer, "crop", recording)
    state = _causal_state(9)
    with torch.no_grad():
        first = model.predict(state, cache=cache)
        second = model.predict(state, cache=cache)
        # Committing every position removes nothing: crop is not called.
        calls = len(removed)
        model.predict(state, cache=_cache_of(model, 4), commit_until=9)
    _same(_layer_tensors(cache), before)
    assert torch.equal(_log_probs(first), _log_probs(second))
    assert calls == 2 * SIZES["num_layers"]
    assert removed and all(n <= -1 for n in removed)
    # The last call's own crops are those of the cache it built (_cache_of),
    # none for the call that committed everything.
    assert len(removed) == calls + SIZES["num_layers"]


# --- the committed positions must have been written ---------------------------------


class _DDiTWritingLess(DDiTModel):
    """A network that declares the cache but writes fewer positions than it
    is given: ``kept`` of the new positions in every layer (or, with
    ``layer``, in that layer only, the others keeping all), or, with ``kept``
    None, no layer at all (it computes over a cache of its own, so it takes
    only an empty one). Its output is the real network's."""

    def __init__(
        self, config: DDiTConfig, kept: int | None, layer: int | None = None
    ) -> None:
        super().__init__(config)
        self.kept = kept
        self.layer = layer

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Redeclared on the subclass, as the rule requires."""
        return super().capabilities

    def forward(self, *args: Any, cache: Any = None, **kwargs: Any) -> Any:
        if self.kept is None:
            assert len(cache.layers) == 0
            return super().forward(*args, cache=DynamicCache(), **kwargs)
        start = cache.get_seq_length()
        output = super().forward(*args, cache=cache, **kwargs)
        indices = range(len(cache.layers)) if self.layer is None else [self.layer]
        for index in indices:
            layer = _layer(cache, index)
            removed = layer.get_seq_length() - (start + self.kept)
            if removed >= 1:
                layer.crop(-removed)
        return output


def _writing_less(
    model: BoundMethod, kept: int | None, layer: int | None = None
) -> BoundMethod:
    """``model`` with its network replaced by a :class:`_DDiTWritingLess`
    holding the same weights."""
    network = _DDiTWritingLess(cast(DDiTConfig, model.network.config), kept, layer)
    network.load_state_dict(model.network.state_dict())
    return model.method.bind(network.to(model.network.dtype).eval())


@pytest.mark.parametrize("commit_until", [1, 4, 9])
def test_a_commit_into_a_cache_left_without_layers_is_refused(
    commit_until: int,
) -> None:
    model = _writing_less(_block_model(torch.float64), kept=None)
    cache = DynamicCache()
    with torch.no_grad(), pytest.raises(ValueError, match="no layer"):
        model.predict(_causal_state(9), cache=cache, commit_until=commit_until)
    assert len(cache.layers) == 0


@pytest.mark.parametrize("layer", [None, 0, SIZES["num_layers"] - 1])
@pytest.mark.parametrize("prefix", [0, 3])
def test_a_layer_shorter_than_the_commit_point_is_refused_and_rolled_back(
    prefix: int, layer: int | None
) -> None:
    model = _block_model(torch.float64)
    cache = _cache_of(model, prefix) if prefix else DynamicCache()
    before = _layer_tensors(cache) if prefix else []
    model = _writing_less(model, kept=2, layer=layer)
    with (
        torch.no_grad(),
        pytest.raises(ValueError, match=f"holds {prefix + 2} positions"),
    ):
        model.predict(_causal_state(9), cache=cache, commit_until=prefix + 3)
    if prefix:
        assert _lengths(cache) == [prefix] * SIZES["num_layers"]
        _same(_layer_tensors(cache), before)
    else:
        # The layers created by the call are left with no positions.
        assert _lengths(cache) == [0] * SIZES["num_layers"]


@pytest.mark.parametrize("prefix", [0, 3])
def test_a_commit_up_to_the_written_positions_passes(prefix: int) -> None:
    model = _block_model(torch.float64)
    cache = _cache_of(model, prefix) if prefix else DynamicCache()
    state = _causal_state(9)
    with torch.no_grad():
        expected = model.predict(state)
        model = _writing_less(model, kept=2)
        cached = model.predict(state, cache=cache, commit_until=prefix + 2)
    assert _lengths(cache) == [prefix + 2] * SIZES["num_layers"]
    _close(_log_probs(cached), _log_probs(expected)[:, prefix:], torch.float64)


@pytest.mark.parametrize("commit_until", [None, 0])
def test_a_call_that_commits_nothing_into_an_empty_cache_checks_nothing(
    commit_until: int | None,
) -> None:
    model = _block_model(torch.float64)
    state = _causal_state(9)
    with torch.no_grad():
        expected = model.predict(state)
        model = _writing_less(model, kept=None)
        cache = DynamicCache()
        cached = model.predict(state, cache=cache, commit_until=commit_until)
    assert len(cache.layers) == 0
    _close(_log_probs(cached), _log_probs(expected), torch.float64)


def test_a_call_that_commits_nothing_after_a_prefix_checks_nothing() -> None:
    model = _block_model(torch.float64)
    cache = _cache_of(model, 3)
    before = _layer_tensors(cache)
    state = _causal_state(9)
    with torch.no_grad():
        expected = model.predict(state)
        model = _writing_less(model, kept=0)
        cached = model.predict(state, cache=cache, commit_until=3)
    _same(_layer_tensors(cache), before)
    _close(_log_probs(cached), _log_probs(expected)[:, 3:], torch.float64)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_a_network_that_writes_every_position_commits_as_before(
    dtype: torch.dtype,
) -> None:
    model = _block_model(dtype)
    state = _causal_state(9)
    cache = DynamicCache()
    with torch.no_grad():
        expected = model.predict(state)
        for start, end in [(0, 0), (0, 4), (4, 4), (4, 7), (7, 9)]:
            cached = model.predict(state, cache=cache, commit_until=end)
            assert _lengths(cache) == [end] * SIZES["num_layers"]
            _close(_log_probs(cached), _log_probs(expected)[:, start:], dtype)


# --- the parameterizations -----------------------------------------------------------


def _ddit(time_conditioning: bool = False) -> DDiTModel:
    return DDiTModel(
        DDiTConfig(vocab_size=V, time_conditioning=time_conditioning, **SMALL)
    )


def _continuous(parameterization: Parameterization) -> BoundMethod:
    config = EmbeddingDiffusionConfig(
        network=DDiTConfig(vocab_size=None, embedding_dim=8, **SMALL),
        representation=EmbeddingRepresentationConfig(vocab_size=V, embedding_dim=8),
    )
    method = DiffusionMethod(
        GaussianDiffusion(CosineGaussianSchedule()),
        parameterization,
        GaussianX0Objective(),
    )
    return method.bind(EmbeddingDiffusionModel(config))


def _uniform_d3pm() -> BoundMethod:
    method = DiffusionMethod(
        UniformDiffusion(LogLinearInterpolatingSchedule(), V),
        SoftmaxParameterization(),
        D3PMObjective(),
    )
    return method.bind(_ddit())


def _log_score(scale_by_noise: bool) -> BoundMethod:
    method = sedd_method(mask_token_id=MASK, time_range=None)
    return method.swap(
        parameterization=LogScoreParameterization(scale_by_noise=scale_by_noise)
    ).bind(_ddit())


PARAMETERIZATIONS: dict[str, Callable[[], BoundMethod]] = {
    "subs": lambda: bd3lm_method(
        mask_token_id=MASK, block_size=4, time_range=None
    ).bind(_ddit()),
    "softmax": _uniform_d3pm,
    "log_score": lambda: _log_score(False),
    "log_score_scaled": lambda: _log_score(True),
    "x0": lambda: _continuous(X0Parameterization()),
    "velocity": lambda: _continuous(VelocityParameterization()),
}
FIELDS = {
    "subs": "log_probs",
    "softmax": "log_probs",
    "log_score": "log_score",
    "log_score_scaled": "log_score",
    "x0": "x0",
    "velocity": "x0",
}


def _reads_tokens(model: BoundMethod) -> bool:
    return not isinstance(model.network, EmbeddingDiffusionModel)


def _parameterization_state(model: BoundMethod, length: int) -> DiffusionState:
    generator = torch.Generator().manual_seed(4)
    batch = 2
    if _reads_tokens(model):
        x = torch.randint(0, MASK, (batch, length), generator=generator)
        x[:, 6:] = torch.where(
            torch.rand(batch, length - 6, generator=generator) < 0.6, MASK, x[:, 6:]
        )
    else:
        x = torch.randn(batch, length, 8, generator=generator, dtype=torch.float64)
    # A time per position that is not uniform along a row, and inside
    # (0, 1) everywhere after the cached prefix.
    t = torch.rand(batch, length, generator=generator, dtype=torch.float64) * 0.8 + 0.1
    t[:, :3] = 0.0
    return DiffusionState(
        x=x,
        t=t.float(),
        attention_structure=block_causal_structure(length, 3),
        position_ids=torch.arange(length)[None],
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("name", list(PARAMETERIZATIONS))
def test_every_built_in_parameterization_agrees_with_times_per_position(
    name: str, dtype: torch.dtype
) -> None:
    model = _ready(PARAMETERIZATIONS[name](), dtype, SMALL["hidden_size"])
    assert "positionwise" in declared_guarantees(model.parameterization)
    state = _parameterization_state(model, 9)
    if not _reads_tokens(model):
        state = DiffusionState(
            x=state.x.to(dtype),
            t=state.t,
            attention_structure=state.attention_structure,
            position_ids=state.position_ids,
        )
    field = FIELDS[name]
    reference = state
    if name == "log_score_scaled":
        # The scale needs 0 < alpha_t < 1, which the prefix's time 0 is not:
        # the uncached path reads it and raises, the cached one never passes
        # the cached positions to the parameterization. The comparison is
        # made on a state whose prefix time is inside (0, 1); the network
        # does not read the time, so the cache it writes is the same.
        t = state.t.clone()
        t[:, :3] = 0.5
        reference = DiffusionState(
            x=state.x,
            t=t,
            attention_structure=state.attention_structure,
            position_ids=state.position_ids,
        )
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(reference, cache=cache, commit_until=3)
        cached = getattr(model.predict(state, cache=cache, commit_until=6), field)
        if name == "log_score_scaled":
            with pytest.raises(ValueError, match="alpha_t"):
                model.predict(state)
        uncached = getattr(model.predict(reference), field)
    _close(cached, uncached[:, 3:], dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_the_plug_in_parameterization_agrees_with_a_time_per_row(
    dtype: torch.dtype,
) -> None:
    # PlugInParameterization takes a single time or one per row (its pure
    # functions do not take one per position), so it is compared on a time per
    # row; both of its fields read the time.
    model = _ready(
        sedd_uniform_method(vocab_size=V)
        .swap(parameterization=PlugInParameterization())
        .bind(_ddit()),
        dtype,
        SMALL["hidden_size"],
    )
    assert "positionwise" in declared_guarantees(model.parameterization)
    generator = torch.Generator().manual_seed(4)
    length = 9
    state = DiffusionState(
        x=torch.randint(0, V, (2, length), generator=generator),
        t=torch.tensor([0.3, 0.8]),
        attention_structure=block_causal_structure(length, 3),
        position_ids=torch.arange(length)[None],
    )
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=3)
        cached = model.predict(state, cache=cache, commit_until=6)
        uncached = model.predict(state)
    for field in ("log_probs", "log_score", "logits"):
        _close(getattr(cached, field), getattr(uncached, field)[:, 3:], dtype)


# --- reading the guarantee "positionwise" -----------------------------------------


class _Mean(SUBSParameterization):
    """Averages the logits over the positions: not positionwise, and it does
    not declare again."""

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        return super().forward(
            raw.mean(dim=1, keepdim=True).expand_as(raw), state, process=process
        )


@register("test_prefix_cache_mean")
class _RegisteredMean(_Mean):
    pass


class _Redeclared(_Mean):
    guarantees = ("zero_mask_probability", "positionwise")

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        return SUBSParameterization.forward(self, raw, state, process=process)


@register("test_prefix_cache_redeclared")
class _RegisteredRedeclared(_Redeclared):
    guarantees = ("zero_mask_probability", "positionwise")


class _ByProperty(SUBSParameterization):
    @property
    def guarantees(self) -> tuple[str, ...]:  # ty: ignore[incompatible-property-override] - a property declares on the class, as the rule allows
        return ("zero_mask_probability", "positionwise")

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        return super().forward(raw, state, process=process)


class _ForwardMixin:
    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        return super().forward(raw, state, process=process)  # ty: ignore[missing-attribute] - the mixin precedes a parameterization


class _MixedFirst(_ForwardMixin, SUBSParameterization):
    pass


class _Left(SUBSParameterization):
    pass


class _Right(SUBSParameterization):
    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        return super().forward(raw, state, process=process)


class _Diamond(_Left, _Right):
    pass


class _OnTheInstance(SUBSParameterization):
    def __init__(self) -> None:
        super().__init__()
        self.guarantees = ("zero_mask_probability", "positionwise")

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        return super().forward(raw, state, process=process)


class _OnlyOnTheInstance(Parameterization):
    """Declares only on the instance, with nothing declared on its class."""

    provides = ("log_probs",)

    def __init__(self) -> None:
        super().__init__()
        self.guarantees = ("positionwise",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        return Prediction(log_probs=raw.float().log_softmax(-1))


def test_built_in_parameterizations_guarantee_positionwise() -> None:
    for parameterization in (
        SUBSParameterization(),
        SoftmaxParameterization(),
        LogScoreParameterization(),
        LogScoreParameterization(scale_by_noise=True),
        X0Parameterization(),
        VelocityParameterization(),
    ):
        assert "positionwise" in declared_guarantees(parameterization)
    assert declared_guarantees(SUBSParameterization()) == (
        "zero_mask_probability",
        "positionwise",
    )


@pytest.mark.parametrize(
    ("parameterization", "positionwise"),
    [
        (_Mean(), False),
        (_Redeclared(), True),
        (_ByProperty(), True),
        (_MixedFirst(), False),
        (_Diamond(), False),
        (_OnTheInstance(), False),
        (_OnlyOnTheInstance(), False),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, bool) else "",
)
def test_positionwise_is_read_with_the_rule_of_the_capabilities(
    parameterization: Any, positionwise: bool
) -> None:
    assert ("positionwise" in declared_guarantees(parameterization)) is positionwise


@pytest.mark.parametrize(
    "parameterization",
    [_Mean(), _MixedFirst(), _Diamond(), _OnTheInstance()],
    ids=lambda value: type(value).__name__,
)
def test_zero_mask_probability_is_read_as_before(parameterization: Any) -> None:
    # Inherited also by a class that overrides forward; only positionwise
    # follows the rule of the capabilities.
    assert "zero_mask_probability" in declared_guarantees(parameterization)


def test_a_cross_position_parameterization_is_refused_unless_it_declares_again() -> (
    None
):
    model = _block_model()
    network, method = model.network, model.method
    model = method.swap(parameterization=_RegisteredMean()).bind(network)
    state = _block_state(_tokens(2, 8), 4, 8, 4, torch.tensor([0.5, 0.5]))
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state)  # Without the cache it runs as before.
        with pytest.raises(IncompatibleComponentsError, match="positionwise"):
            model.predict(state, cache=cache)
    assert len(cache.layers) == 0
    model = method.swap(parameterization=_RegisteredRedeclared()).bind(network)
    with torch.no_grad():
        model.predict(state, cache=cache)
