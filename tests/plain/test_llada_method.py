"""LLaDA through ``llada_method`` and ``llada_sampler`` bound to the
publisher-named ``LLaDAModelLM`` reproduces the composed LLaDA model, against
three references:

- the composed model in the same process
  (``DiffusionLanguageModel(llada_config(network=<a LLaDAConfig>))``) with the
  same weights under the mapped names (the published names and the port's
  Llama names, by the key mapping of the published format), bit for bit:
  every field of the prediction, with and without the cache of a clean
  prefix (the cases of ``tests/models/test_prefix_cache_llada.py``), with
  padding, structures and positions, in float64, float32 and bfloat16 on the
  CPU, with the exact attention kernel on and off; the cache's keys and
  values after every call; the loss, the metrics and the gradients (by the
  mapped name), also with gradient checkpointing; ``LLaDASampler``'s tokens,
  number of calls and the generator afterwards, with and without a prompt, in
  the loop form and the step form;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``llada``, ``llada_sampler`` and ``llada_sampler_more``, bit for bit,
  compared only where the environment is the recorded one (else skipped as
  not run);
- the samples recorded before LLaDA's confidence threshold existed
  (``SAMPLES`` of ``tests/samplers/test_llada_recorded.py``), exactly: they
  are integers.

Both the composed model and the bound object call the same prediction and
loss functions, so the same-process comparison does not catch a regression
of those functions; the baseline and the recorded samples do.
"""

import re
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import llada_method, llada_sampler
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import DiffusionLanguageModel, LLaDAModel, llada_config
from dlmkit.models import LLaDAConfig as PortConfig
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDABlock, LLaDAModelLM
from dlmkit.models.llada.modeling_llada import LLaDADecoderLayer
from dlmkit.models.llada.published import LLADA_KEY_MAPPING
from dlmkit.objectives import BlockDiffusionObjective, MDLMObjective
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import (
    BlockDiffusionSampler,
    LLaDASampler,
    Sampler,
    StepSampler,
)
from dlmkit.schedules import LogLinearInterpolatingSchedule, UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction
from tests.models import test_prefix_cache_llada as prefix_cache
from tests.plain.baseline import cases, record
from tests.plain.test_transformer_mdlm import _compare_with_baseline
from tests.samplers import test_published_samplers as published_samplers
from tests.samplers.test_llada_recorded import SAMPLES
from tests.support.bits import assert_same_bits

pytestmark = pytest.mark.filterwarnings("error")

FIELDS = ("log_probs", "x0", "log_score", "logits")


# --- the pair: the composed model and the bound plain model ---------------------


def plain_config(port: PortConfig) -> LLaDAConfig:
    """The publisher-named configuration of the network the port's
    configuration describes: the same sizes, options and token ids under the
    publishers' field names."""
    return LLaDAConfig(
        d_model=port.hidden_size,
        n_layers=port.num_hidden_layers,
        n_heads=port.num_attention_heads,
        n_kv_heads=port.num_key_value_heads,
        mlp_hidden_size=port.intermediate_size,
        embedding_size=port.vocab_size,
        vocab_size=port.vocab_size,
        max_sequence_length=port.max_position_embeddings,
        rms_norm_eps=port.rms_norm_eps,
        rope_theta=port.rope_theta,
        rope_full_precision=port.rope_full_precision,
        mask_token_id=port.mask_token_id,
        pad_token_id=port.pad_token_id,
        eos_token_id=port.eos_token_id,
        init_std=port.initializer_range,
        exact_attention_kernel=port.exact_attention_kernel,
    )


def port_name(name: str) -> str:
    """The port's name of a parameter of the plain network (the published
    name mapped as the published format's reading maps it)."""
    for pattern, target in LLADA_KEY_MAPPING.items():
        name = re.sub(pattern, target, name)
    return name


def plain_network(composed: DiffusionLanguageModel) -> LLaDAModelLM:
    """The plain network with the composed model's network weights under the
    published names, in the composed network's dtype and mode."""
    port = cast(LLaDAModel, composed.network)
    # Converted before loading, so that weights of a wider dtype are kept.
    network = LLaDAModelLM(plain_config(port.config)).to(next(port.parameters()).dtype)
    weights = port.state_dict()
    by_plain_name = {name: port_name(name) for name in network.state_dict()}
    assert sorted(by_plain_name.values()) == sorted(weights)
    network.load_state_dict(
        {name: weights[old] for name, old in by_plain_name.items()}, strict=True
    )
    for name, value in network.state_dict().items():
        assert_same(value, weights[by_plain_name[name]], name)
    return network.train(composed.training)


def bound_of(composed: DiffusionLanguageModel) -> BoundMethod:
    """The plain network with the composed model's weights, bound to
    ``llada_method`` with the composed model's mask token."""
    process = cast(MaskedDiffusion, composed.process)
    bound = llada_method(mask_token_id=process.mask_token_id).bind(
        plain_network(composed)
    )
    return bound.to(next(composed.parameters()).dtype).train(composed.training)


def plain_of(bound: BoundMethod) -> LLaDAModelLM:
    network = bound.network
    assert isinstance(network, LLaDAModelLM)
    return network


def pair(seed: int = 1) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The composed model of the baseline's LLaDA case and the bound plain
    model with the same weights."""
    composed = cases.llada(seed=seed)
    return composed, bound_of(composed)


def assert_same(actual: Tensor | None, expected: Tensor | None, what: str) -> None:
    if expected is None:
        assert actual is None, what
        return
    assert actual is not None, what
    assert_same_bits(actual, expected, what)
    # Equal bits let a NaN match a NaN with the same payload; none of these
    # comparisons expects a NaN, and the composed and the plain path share
    # the prediction and loss code, so a NaN on both sides must still fail.
    if expected.is_floating_point() or expected.is_complex():
        assert not bool(expected.isnan().any()), f"{what}: NaN"


def assert_same_prediction(actual: Prediction, expected: Prediction) -> None:
    for field in FIELDS:
        assert_same(getattr(actual, field), getattr(expected, field), field)


def test_the_pair_holds_the_same_weights_and_the_presets_components() -> None:
    composed, bound = pair()
    port = composed.network.state_dict()
    plain = bound.network.state_dict()
    assert len(plain) == len(port)
    for name, value in plain.items():
        assert torch.equal(value, port[port_name(name)]), name
    # llada_method has the components llada_config gives the composed model.
    for mine, theirs in (
        (bound.process, composed.process),
        (bound.parameterization, composed.parameterization),
        (bound.objective, composed.objective),
    ):
        assert type(mine) is type(theirs)
    assert isinstance(bound.process, MaskedDiffusion)
    assert isinstance(bound.process.schedule, LogLinearInterpolatingSchedule)
    assert bound.process.schedule.eps == 0.0
    assert bound.process.mask_token_id == cases.MASK
    assert isinstance(bound.parameterization, SoftmaxParameterization)
    assert isinstance(bound.objective, MDLMObjective)
    time_sampler = bound.objective.time_sampler
    assert isinstance(time_sampler, UniformTimeSampler)
    assert vars(time_sampler) == vars(cast(Any, composed.objective).time_sampler)
    assert to_config(llada_sampler()) == composed.config.sampler


# --- the declarations the samplers and the prediction read ----------------------


def test_the_new_class_declares_what_the_port_declares() -> None:
    composed, bound = pair()
    network, port = bound.network, composed.network
    assert type(network) is LLaDAModelLM
    assert network.capabilities == port.capabilities
    assert network.reads_time is port.reads_time is False
    assert network.vocab_size == port.vocab_size == cases.VOCAB
    assert network.config.max_position_embeddings == port.config.max_position_embeddings
    assert getattr(network, "state_type", None) == getattr(port, "state_type", None)
    assert getattr(network, "cache_layer_types", None) == getattr(
        port, "cache_layer_types", None
    )


def _outcome(call: Callable[[], Any]) -> tuple[str, str] | None:
    try:
        call()
    except Exception as error:  # compared between the two models
        return type(error).__name__, str(error)
    return None


SAMPLER_CHECKS: dict[str, tuple[Callable[[], Sampler], dict[str, Any]]] = {
    "llada": (lambda: LLaDASampler(num_steps=4, block_length=4), {}),
    "above_the_positions": (
        lambda: LLaDASampler(num_steps=1, block_length=161),
        {"batch_size": 1, "seq_len": 161},
    ),
    "prompt_outside_the_vocabulary": (
        lambda: LLaDASampler(num_steps=4, block_length=4),
        {"prompt_ids": torch.tensor([[3, cases.VOCAB]]), "seq_len": 6},
    ),
    "prompt_with_the_mask_token": (
        lambda: LLaDASampler(num_steps=4, block_length=4),
        {"prompt_ids": torch.tensor([[3, cases.MASK]]), "seq_len": 6},
    ),
}


@pytest.mark.parametrize("name", list(SAMPLER_CHECKS))
def test_the_samplers_checks_read_the_same_declarations(name: str) -> None:
    """The checks a sampler makes when sampling starts (the network's
    capabilities, ``config.max_position_embeddings``, ``vocab_size``) give
    the same outcome on both models."""
    composed, bound = pair()
    build, given = SAMPLER_CHECKS[name]
    options: dict[str, Any] = {"batch_size": 1, "seq_len": 8, **given}
    if "prompt_ids" in options:
        options.pop("batch_size")
    models: list[Any] = [composed, bound]
    outcomes = [
        _outcome(
            lambda model=model: build().sample(
                model, generator=torch.Generator().manual_seed(0), **options
            )
        )
        for model in models
    ]
    assert outcomes[0] == outcomes[1]
    assert (outcomes[0] is None) == (name == "llada"), outcomes[0]


def test_the_cached_block_sampler_accepts_both_through_the_cache_declaration() -> None:
    """``BlockDiffusionSampler(use_cache=True)`` requires ``"prefix_cache"``
    of the network: both models declare it and pass; a subclass of each
    that declares the other capabilities but not the cache is refused with
    the same error."""
    composed, bound = pair()
    components = {
        "objective": BlockDiffusionObjective(4),
        "parameterization": SUBSParameterization(),
    }
    composed.swap(**components)
    swapped = bound.method.swap(**components)
    sampler = BlockDiffusionSampler(4, use_cache=True)
    sampler.check(composed)
    sampler.check(swapped.bind(bound.model))
    without_cache = ("attention_structure", "position_ids", "positionwise_time")

    class Uncached(LLaDAModelLM):
        capabilities = without_cache

    class UncachedPort(LLaDAModel):
        capabilities = without_cache

    composed.network = UncachedPort(cast(PortConfig, composed.network.config))
    plain = swapped.bind(Uncached(cast(LLaDAConfig, bound.network.config)))
    outcomes = [
        _outcome(lambda: sampler.check(composed)),
        _outcome(lambda: sampler.check(plain)),
    ]
    assert outcomes[0] is not None and outcomes[1] is not None
    assert outcomes[0][0] == outcomes[1][0] == "IncompatibleComponentsError"
    assert "prefix_cache" in outcomes[1][1]
    assert outcomes[0][1].replace("UncachedPort", "Uncached") == outcomes[1][1]


# --- predictions without a cache -------------------------------------------------


def states(length: int = 12) -> dict[str, DiffusionState]:
    plain = cases.masked_state(cases.tokens(3, length, seed=20), seed=21)
    padding = torch.ones(3, length, dtype=torch.bool)
    padding[0, :3] = False  # left padding
    padding[1, -4:] = False  # right padding
    structure = block_causal_structure(length, 4)
    return {
        "plain": plain,
        "padded": DiffusionState(x=plain.x, t=plain.t, attention_mask=padding),
        "padded_positions": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_mask=padding,
            position_ids=(padding.long().cumsum(-1) - 1).clamp(min=0),
        ),
        "positionwise_time": DiffusionState(
            x=plain.x, t=plain.t[:, None].expand(3, length).contiguous()
        ),
        "structure": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_structure=structure,
            position_ids=torch.arange(length)[None],
        ),
        "structure_and_padding": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_mask=padding,
            attention_structure=structure,
        ),
        "positions_past_the_table": DiffusionState(
            x=plain.x,
            t=plain.t,
            position_ids=torch.stack(
                [
                    torch.arange(length) - 5,
                    torch.arange(length) + 155,
                    torch.arange(length) * 20,
                ]
            ),
        ),
    }


DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(states()))
def test_the_prediction_is_the_composed_models(name: str, dtype: str) -> None:
    composed, _ = pair()
    composed = composed.to(DTYPES[dtype]).eval()
    bound = bound_of(composed)
    state = states()[name]
    with torch.no_grad():
        assert_same_prediction(bound.predict(state), composed.predict(state))


@pytest.mark.parametrize("exact", [True, False], ids=["exact_kernel", "any_kernel"])
@pytest.mark.parametrize("name", ["plain", "padded", "structure"])
def test_the_exact_attention_kernel_option_gives_the_ports_result(
    name: str, exact: bool
) -> None:
    """With the option on and off, the plain network computes what the port
    computes with the same option; with it on, each attention call restricts
    torch's backends and restores them afterwards, as the port's does."""
    network = cases.llada_network()
    network.exact_attention_kernel = exact
    composed = DiffusionLanguageModel(llada_config(network=network))
    cases.randomize(composed, 1)
    composed.eval()
    bound = bound_of(composed)
    assert plain_of(bound).config.exact_attention_kernel is exact
    plain_blocks = [m for m in bound.network.modules() if isinstance(m, LLaDABlock)]
    port_layers = [
        m.self_attn for m in composed.modules() if isinstance(m, LLaDADecoderLayer)
    ]
    assert [b.backends for b in plain_blocks] == [a.backends for a in port_layers]
    assert (plain_blocks[0].backends is None) is not exact
    flags = (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )
    state = states()[name]
    with torch.no_grad():
        assert_same_prediction(bound.predict(state), composed.predict(state))
    assert flags == (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )


# --- predictions with the cache of a clean prefix --------------------------------
# The cases of tests/models/test_prefix_cache_llada.py, each run on the
# composed model and on the bound plain model with their own caches: every
# prediction and the cache's keys and values after every call are the same.


def _layer_tensors(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    layers = [cast(DynamicLayer, layer) for layer in cache.layers]
    return [
        (layer.keys.clone(), cast(Tensor, layer.values).clone())
        for layer in layers
        if layer.keys is not None
    ]


def _assert_same_caches(actual: DynamicCache, expected: DynamicCache) -> None:
    mine, theirs = _layer_tensors(actual), _layer_tensors(expected)
    assert len(mine) == len(theirs) == len(expected.layers)
    for index, ((k1, v1), (k2, v2)) in enumerate(zip(mine, theirs, strict=True)):
        assert_same(k1, k2, f"keys of layer {index}")
        assert_same(v1, v2, f"values of layer {index}")


Call = tuple[DiffusionState, bool, int | None]
"""A state, whether the call takes the cache, and ``commit_until``."""


def _run_alike(
    composed: DiffusionLanguageModel, bound: BoundMethod, calls: list[Call]
) -> None:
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


def _cache_pair(
    dtype: torch.dtype = torch.float32, layers: int = 2, **options: Any
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    composed = prefix_cache._model(layers=layers, dtype=dtype, **options)
    return composed, bound_of(composed)


CACHE_DTYPES = {"float64": torch.float64, "float32": torch.float32}


@pytest.mark.parametrize("dtype", list(CACHE_DTYPES))
@pytest.mark.parametrize("option", list(prefix_cache.OPTIONS))
def test_block_by_block_cached_predictions_are_the_composed_models(
    option: str, dtype: str
) -> None:
    """Block by block as the block sampler calls the model, with every
    option of the cache's cases, past the end of the rotary table; each
    cached call followed by the uncached call on the same state."""
    composed, bound = _cache_pair(CACHE_DTYPES[dtype], **prefix_cache.OPTIONS[option])
    block, length = 8, 40
    x = prefix_cache._tokens(2, length)
    calls: list[Call] = []
    for lo in range(0, length, block):
        for step in range(2):
            state = prefix_cache._block_state(x, lo, lo + block, block, step)
            calls += [(state, True, lo), (state, False, None)]
    _run_alike(composed, bound, calls)


@pytest.mark.parametrize("dtype", list(CACHE_DTYPES))
def test_a_causal_prefill_with_the_cache_is_the_composed_models(dtype: str) -> None:
    composed, bound = _cache_pair(CACHE_DTYPES[dtype])
    prompt, block, blocks = 6, 4, 3
    x = prefix_cache._tokens(2, prompt + block * blocks, seed=5)
    calls: list[Call] = []
    for index in range(blocks):
        start = prompt + index * block
        length = start + block
        for step in range(2):
            tokens = x[:, :length].clone()
            if step == 0:
                tokens[:, start:] = prefix_cache.MASK
            state = DiffusionState(
                x=tokens,
                t=torch.zeros(2, length),
                attention_structure=prefix_cache._prefill_structure(length, start),
                position_ids=torch.arange(length)[None],
            )
            calls += [(state, True, start), (state, False, None)]
    _run_alike(composed, bound, calls)


@pytest.mark.parametrize("dtype", list(CACHE_DTYPES))
def test_padding_and_own_positions_with_the_cache_are_the_composed_models(
    dtype: str,
) -> None:
    composed, bound = _cache_pair(CACHE_DTYPES[dtype])
    length = 14
    x = prefix_cache._tokens(2, length, seed=3)
    x[:, 10:] = prefix_cache.MASK
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[0, :2] = False
    valid[1, 3] = False
    positions = torch.stack(
        [(torch.arange(length) - 2).clamp(min=0), torch.arange(length) * 2 + 5]
    )
    t = torch.zeros(2, length)
    t[:, 10:] = torch.tensor([[0.8], [0.3]])
    state = DiffusionState(
        x=x,
        t=t,
        attention_mask=valid,
        attention_structure=torch.ones(length, length, dtype=torch.bool).tril()[
            None, None
        ],
        position_ids=positions,
    )
    calls: list[Call] = [
        (state, False, None),
        (state, True, 5),
        (state, True, 9),
        (state, True, None),
    ]
    _run_alike(composed, bound, calls)


@pytest.mark.parametrize("dtype", list(CACHE_DTYPES))
def test_negative_positions_with_the_cache_are_the_composed_models(
    dtype: str,
) -> None:
    composed, bound = _cache_pair(CACHE_DTYPES[dtype])
    length = 12
    x = prefix_cache._tokens(2, length, seed=8)
    x[:, 8:] = prefix_cache.MASK
    t = torch.zeros(2, length)
    t[:, 8:] = 0.5
    state = DiffusionState(
        x=x,
        t=t,
        attention_structure=block_causal_structure(length, 4),
        position_ids=torch.stack([torch.arange(length) - 5, torch.arange(length) + 30]),
    )
    calls: list[Call] = [
        (state, False, None),
        (state, True, 4),
        (state, True, 8),
        (state, True, None),
    ]
    _run_alike(composed, bound, calls)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("dtype", list(CACHE_DTYPES))
def test_padding_without_a_structure_with_the_cache_is_the_composed_models(
    dtype: str, side: str
) -> None:
    composed, bound = _cache_pair(CACHE_DTYPES[dtype])
    length = 10
    x = prefix_cache._tokens(2, length, seed=7)
    x[:, 6:] = prefix_cache.MASK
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
    calls: list[Call] = [
        (state, False, None),
        (state, True, None),
        (state, True, length),
    ]
    _run_alike(composed, bound, calls)


def _lengths(cache: DynamicCache) -> list[int]:
    return [cast(DynamicLayer, layer).get_seq_length() for layer in cache.layers]


Snapshot = tuple[list[int], list[tuple[Tensor, Tensor]]]


def _snapshot(cache: DynamicCache) -> Snapshot:
    return _lengths(cache), _layer_tensors(cache)


def _assert_unchanged(cache: DynamicCache, before: Snapshot) -> None:
    lengths, tensors = before
    assert _lengths(cache) == lengths
    after = _layer_tensors(cache)
    assert len(after) == len(tensors)
    for index, ((k1, v1), (k2, v2)) in enumerate(zip(after, tensors, strict=True)):
        assert_same(k1, k2, f"keys of layer {index}")
        assert_same(v1, v2, f"values of layer {index}")


def test_a_bidirectional_call_on_a_non_empty_cache_is_refused_alike() -> None:
    """The check of the structure that every cached call makes, on each
    model with its own cache: a commit short of a bidirectional state is
    refused and leaves the cache empty; a commit of the whole state fills
    it; a longer bidirectional call on that non-empty cache is refused and
    leaves the cache as it was. The errors and the caches are the same on
    both."""
    composed, bound = _cache_pair()
    layers = cast(LLaDAModel, composed.network).config.num_hidden_layers
    state = prefix_cache._bidirectional_state()
    longer = DiffusionState(
        x=torch.cat([state.x, prefix_cache._tokens(2, 4, seed=1)], dim=1),
        t=state.t,
        position_ids=torch.arange(12)[None],
    )
    caches = DynamicCache(), DynamicCache()
    errors: list[tuple[str, str]] = []
    with torch.no_grad():
        for model, cache in zip((composed, bound), caches, strict=True):
            with pytest.raises(ValueError, match=r"row 0 .* column 3") as short:
                model.predict(state, cache=cache, commit_until=3)
            assert all(length == 0 for length in _lengths(cache))
            model.predict(state, cache=cache, commit_until=8)
            assert _lengths(cache) == [8] * layers
            before = _snapshot(cache)
            with pytest.raises(ValueError, match=r"row 0 .* column 8") as refused:
                model.predict(longer, cache=cache)
            _assert_unchanged(cache, before)
            errors.append((str(short.value), str(refused.value)))
    assert errors[0] == errors[1]
    _assert_same_caches(caches[1], caches[0])


class _Boom(Exception):
    pass


def _raise(*_: Any) -> None:
    raise _Boom


def _fail_in_middle_layer(model: DiffusionLanguageModel | BoundMethod) -> Any:
    network = model.network
    if isinstance(network, LLaDAModelLM):
        return network.model.transformer.blocks[1].register_forward_hook(_raise)
    return cast(LLaDAModel, network).model.layers[1].register_forward_hook(_raise)


def _fail_in_parameterization(model: DiffusionLanguageModel | BoundMethod) -> Any:
    return model.parameterization.register_forward_pre_hook(_raise)


FAILURES: dict[str, Callable[[DiffusionLanguageModel | BoundMethod], Any]] = {
    "middle_layer": _fail_in_middle_layer,
    "parameterization": _fail_in_parameterization,
}


@pytest.mark.parametrize("prefix", [0, 4])
@pytest.mark.parametrize("failure", list(FAILURES))
def test_a_failed_cached_call_restores_the_cache_alike(
    failure: str, prefix: int
) -> None:
    """A failure in the middle layer or in the parameterization, on each
    model with its own cache: the cache is what it was before the call (no
    positions when it started empty), and the next call gives the
    prediction and the cache of a cache that never failed. Both models give
    the same."""
    composed, bound = _cache_pair(torch.float64, layers=3)
    x = prefix_cache._tokens(2, 12)
    state = prefix_cache._block_state(x, 8, 12, 4, 0)
    results: list[tuple[Prediction, DynamicCache]] = []
    with torch.no_grad():
        for model in (composed, bound):
            cache, reference = DynamicCache(), DynamicCache()
            if prefix:
                for each in (cache, reference):
                    model.predict(state, cache=each, commit_until=prefix)
            before = _snapshot(cache)
            handle = FAILURES[failure](model)
            with pytest.raises(_Boom):
                model.predict(state, cache=cache, commit_until=8)
            handle.remove()
            if prefix:
                assert _lengths(cache) == [prefix] * 3
                _assert_unchanged(cache, before)
            else:
                # The layers the call created are left with no positions.
                assert all(length == 0 for length in _lengths(cache))
            after = model.predict(state, cache=cache, commit_until=8)
            expected = model.predict(state, cache=reference, commit_until=8)
            assert_same_prediction(after, expected)
            _assert_same_caches(cache, reference)
            results.append((after, cache))
    assert_same_prediction(results[1][0], results[0][0])
    _assert_same_caches(results[1][1], results[0][1])


def test_read_only_cached_calls_leave_the_cache_unchanged_alike() -> None:
    composed, bound = _cache_pair(torch.float64)
    state = prefix_cache._block_state(prefix_cache._tokens(2, 12), 8, 12, 4, 0)
    outputs = []
    with torch.no_grad():
        for model in (composed, bound):
            cache = DynamicCache()
            model.predict(state, cache=cache, commit_until=8)
            before = _snapshot(cache)
            first = model.predict(state, cache=cache)
            second = model.predict(state, cache=cache)
            _assert_unchanged(cache, before)
            assert_same_prediction(second, first)
            outputs.append((first, cache))
    assert_same_prediction(outputs[1][0], outputs[0][0])
    _assert_same_caches(outputs[1][1], outputs[0][1])


# --- direct calls of the two networks with a cache --------------------------------


def _networks(
    dtype: torch.dtype = torch.float32, **options: Any
) -> tuple[LLaDAModel, LLaDAModelLM]:
    composed = prefix_cache._model(dtype=dtype, **options)
    return cast(LLaDAModel, composed.network), plain_network(composed).eval()


def test_a_direct_call_with_a_padding_mask_over_cached_and_new_keys_alike() -> None:
    """A ``[B, p + L]`` padding mask after ``p`` cached positions, and a mask
    without a padded key against no mask: the same logits and cache on the
    two networks."""
    port, plain = _networks(torch.float64)
    ids = prefix_cache._tokens(2, 12, seed=4)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, 2] = False
    positions = torch.arange(12)[None].expand(2, 12)
    results = []
    with torch.no_grad():
        for network in (port, plain):
            cache = DynamicCache()
            network(
                input_ids=ids[:, :7],
                attention_mask=valid[:, :7],
                position_ids=positions[:, :7],
                cache=cache,
            )
            rest = network(input_ids=ids[:, 7:], attention_mask=valid, cache=cache)
            unpadded = []
            for mask in (torch.ones(2, 12, dtype=torch.bool), None):
                each = DynamicCache()
                network(input_ids=ids[:, :7], cache=each)
                unpadded.append(
                    network(input_ids=ids[:, 7:], attention_mask=mask, cache=each)
                )
            assert torch.equal(unpadded[0].logits, unpadded[1].logits)
            results.append((rest.logits, unpadded[0].logits, cache))
    for mine, theirs in zip(results[1][:2], results[0][:2], strict=True):
        assert_same(mine, theirs, "logits")
    _assert_same_caches(results[1][2], results[0][2])


def test_the_cached_keys_have_the_ports_shape_and_values() -> None:
    """The cache holds each layer's keys after the rotation and before they
    are shared among the query heads, ``[B, key heads, p, head width]``, as
    the port's."""
    port, plain = _networks()
    caches = DynamicCache(), DynamicCache()
    with torch.no_grad():
        for network, cache in zip((port, plain), caches, strict=True):
            network(input_ids=prefix_cache._tokens(2, 5), cache=cache)
    keys = cast(Tensor, cast(DynamicLayer, caches[1].layers[0]).keys)
    assert tuple(keys.shape) == (2, 2, 5, 8)
    _assert_same_caches(caches[1], caches[0])


def test_a_square_mask_after_cached_positions_is_refused_alike() -> None:
    port, plain = _networks()
    errors = []
    with torch.no_grad():
        for network in (port, plain):
            cache = DynamicCache()
            network(input_ids=prefix_cache._tokens(2, 4), cache=cache)
            with pytest.raises(ValueError, match=r"p \+ L") as caught:
                network(
                    input_ids=prefix_cache._tokens(2, 3),
                    attention_mask=torch.ones(2, 1, 3, 3, dtype=torch.bool),
                    cache=cache,
                )
            errors.append(str(caught.value))
    assert errors[0] == errors[1]


@pytest.mark.parametrize("option", list(prefix_cache.OPTIONS))
def test_without_a_cache_the_direct_call_is_unchanged_and_the_ports(
    option: str,
) -> None:
    """``cache=None`` is the call without the keyword, with and without
    padding, a structure and positions; and both are the port's."""
    port, plain = _networks(**prefix_cache.OPTIONS[option])
    ids = prefix_cache._tokens(2, 10)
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
            without = plain(input_ids=ids, **inputs).logits
            explicit = plain(input_ids=ids, cache=None, **inputs).logits
            assert torch.equal(without, explicit)
            assert_same(without, port(input_ids=ids, **inputs).logits, "logits")


# --- the loss, the metrics and the gradients --------------------------------------


def _port_gradients(composed: DiffusionLanguageModel) -> dict[str, Tensor | None]:
    return {
        name.removeprefix("network."): parameter.grad
        for name, parameter in composed.named_parameters()
    }


def _plain_gradients(bound: BoundMethod) -> dict[str, Tensor | None]:
    return {
        port_name(name): parameter.grad
        for name, parameter in bound.network.named_parameters()
    }


def _loss_and_gradients(
    composed: DiffusionLanguageModel, bound: BoundMethod, index: int, seed: int
) -> None:
    batch = cases.batches()[index]
    composed.train()
    bound.train()
    expected = composed(**batch, generator=torch.Generator().manual_seed(seed))
    expected.loss.backward()
    actual = bound(**batch, generator=torch.Generator().manual_seed(seed))
    actual.loss.backward()
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    plain, port = _plain_gradients(bound), _port_gradients(composed)
    assert plain.keys() == port.keys()
    for name, gradient in port.items():
        assert_same(plain[name], gradient, name)
    assert all(gradient is not None for gradient in plain.values())


@pytest.mark.parametrize("index", [0, 1])
def test_the_loss_metrics_and_gradients_are_the_composed_models(index: int) -> None:
    composed, bound = pair()
    _loss_and_gradients(composed, bound, index, seed=12)


def test_the_loss_through_the_method_is_the_composed_models() -> None:
    composed, bound = pair()
    batch = cases.batches()[0]
    expected = composed(**batch, generator=torch.Generator().manual_seed(3))
    out = bound.method.loss(
        bound.model, batch, generator=torch.Generator().manual_seed(3)
    )
    assert_same(out.loss, expected.loss, "loss")


class _Calls:
    """Counts the calls of each module given (a forward hook)."""

    def __init__(self, modules: list[nn.Module]) -> None:
        self.counts = [0] * len(modules)
        self.handles = [
            module.register_forward_hook(self._hook(index))
            for index, module in enumerate(modules)
        ]

    def _hook(self, index: int) -> Callable[..., None]:
        def hook(*_: Any) -> None:
            self.counts[index] += 1

        return hook

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def _blocks(bound: BoundMethod) -> list[nn.Module]:
    return [m for m in bound.network.modules() if isinstance(m, LLaDABlock)]


def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients() -> None:
    """Enabled as the current tests enable it, without a warning: (a) every
    block checkpoints; (b) in one loss and its backward, the feed-forward
    normalisation inside each block runs once without checkpointing and
    twice with it, so the block is recomputed; (c) the gradients are those
    without checkpointing and those of the composed model with
    checkpointing.

    The count is taken on a module inside the block: the block checkpoints
    its ``forward``, not its ``__call__``, so the block's own hooks stay
    outside the checkpoint and run once either way. The normalisation's
    output is saved for the backward of the projections after it, so the
    recomputation reaches it."""
    composed, bound = pair()
    plain, _ = pair()
    plain_bound = bound_of(plain)
    composed.activation_checkpointing_enable()
    plain_of(bound).activation_checkpointing_enable()
    blocks, unchanged_blocks = _blocks(bound), _blocks(plain_bound)
    assert len(blocks) == plain_of(bound).config.n_layers
    assert all(block.gradient_checkpointing is True for block in blocks)
    assert not any(block.gradient_checkpointing for block in unchanged_blocks)
    checkpointed = _Calls([cast(LLaDABlock, b).ff_norm for b in blocks])
    unchanged = _Calls([cast(LLaDABlock, b).ff_norm for b in unchanged_blocks])
    _loss_and_gradients(composed, bound, 0, seed=24)
    plain_bound.train()
    batch = cases.batches()[0]
    plain_bound(**batch, generator=torch.Generator().manual_seed(24)).loss.backward()
    checkpointed.remove()
    unchanged.remove()
    assert checkpointed.counts == [2] * len(blocks)
    assert unchanged.counts == [1] * len(blocks)
    with_checkpointing = _plain_gradients(bound)
    for name, gradient in _plain_gradients(plain_bound).items():
        assert_same(with_checkpointing[name], gradient, name)


# --- the sampler -----------------------------------------------------------------


def _sample(
    form: str, sampler: Sampler, model: Any, seed: int, **options: Any
) -> tuple[Any, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    if form == "step":
        output = StepSampler(sampler.scheduler(model)).sample(
            model, generator=generator, **options
        )
    else:
        output = sampler.sample(model, generator=generator, **options)
    return output, generator.get_state()


SAMPLER_CALLS: dict[str, tuple[Callable[[], Sampler], dict[str, Any]]] = {
    "preset_unconditional": (llada_sampler, {"batch_size": 2, "seq_len": 128}),
    "preset_prompted": (
        llada_sampler,
        {"prompt_ids": cases.tokens(2, 2, seed=33), "seq_len": 130},
    ),
    "argmax_padded_prompt": (
        lambda: LLaDASampler(num_steps=4, block_length=4),
        {
            "prompt_ids": published_samplers.PROMPT % cases.MASK,
            "attention_mask": published_samplers.VALID,
            "seq_len": 13,
        },
    ),
    "random_unconditional": (
        lambda: LLaDASampler(
            num_steps=4, block_length=4, temperature=0.7, remasking="random"
        ),
        {"batch_size": 3, "seq_len": 8},
    ),
    "cfg_prompted": (
        lambda: LLaDASampler(num_steps=4, block_length=4, cfg_scale=1.5),
        {"prompt_ids": cases.tokens(2, 2, seed=33), "seq_len": 10},
    ),
}


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
def test_the_sampler_gives_the_composed_models_samples(call: str, form: str) -> None:
    composed, bound = pair()
    build, options = SAMPLER_CALLS[call]
    expected, expected_state = _sample(form, build(), composed, 30, **options)
    actual, actual_state = _sample(form, build(), bound, 30, **options)
    assert_same(actual.tokens, expected.tokens, "tokens")
    assert actual.nfe == expected.nfe
    assert_same(actual.num_masked, expected.num_masked, "num_masked")
    assert torch.equal(actual_state, expected_state)
    if call.startswith("preset"):
        assert actual.nfe == 128


# --- the samples recorded before the confidence threshold ------------------------


@pytest.mark.recorded_environment
@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", list(SAMPLES))
def test_the_recorded_samples(label: str, form: str) -> None:
    """The records of ``tests/samplers/test_llada_recorded.py`` (tokens, the
    number of calls, the generator's next draws), on the plain network with
    the weights of that file's model; and the composed model's run."""
    family, build = published_samplers.SAMPLERS[label]
    assert family == "llada"
    composed = published_samplers.MODELS[family]()
    bound = bound_of(composed)
    outputs = []
    for model in (composed, bound):
        sampler = build()
        runner: Any = (
            sampler if form == "loop" else StepSampler(sampler.scheduler(model))
        )
        generator = torch.Generator().manual_seed(5)
        out = runner.sample(
            model,
            generator=generator,
            prompt_ids=published_samplers.PROMPT,
            attention_mask=published_samplers.VALID,
            seq_len=13,
        )
        draws = torch.randint(0, 2**31, (4,), generator=generator).tolist()
        outputs.append((out, draws))
    (expected, expected_draws), (actual, actual_draws) = outputs
    nfe, tokens, draws = SAMPLES[label]
    assert actual.nfe == nfe
    assert actual.tokens[:, 5:].tolist() == tokens
    assert torch.equal(actual.tokens[:, :5], published_samplers.PROMPT)
    assert actual_draws == draws
    assert_same(actual.tokens, expected.tokens, "tokens")
    assert actual.nfe == expected.nfe and actual_draws == expected_draws


# --- the baseline recorded at the pinned commit -----------------------------------


def _add_plain_loss_and_gradients(
    outputs: record.Outputs, prefix: str, bound: BoundMethod, seed: int
) -> None:
    """``record.add_loss_and_gradients`` with the bound object; the
    gradients are named as the composed model's (``network.`` and the port's
    name)."""
    bound.train()
    bound.zero_grad(set_to_none=True)
    output = bound(**cases.batches()[0], generator=record.seeded(seed))
    outputs.add(f"{prefix}/output", {"loss": output.loss, "metrics": output.metrics})
    output.loss.backward()
    without = []
    for name, parameter in bound.network.named_parameters():
        named = f"network.{port_name(name)}"
        if parameter.grad is None:
            without.append(named)
        else:
            outputs.tensors[f"{prefix}/grad/{named}"] = parameter.grad.clone()
    outputs.values[f"{prefix}/without_gradient"] = without


@pytest.mark.recorded_environment
def test_the_bound_predictions_loss_and_gradients_match_the_baseline() -> None:
    # The procedure of record.llada, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=1)
        bound.eval()
        state = cases.masked_state(cases.tokens(2, 12, seed=20), seed=21)
        cache = DynamicCache()
        block = 4
        with torch.no_grad():
            record.add_prediction(outputs, "predict", bound.predict(state))
            states = cases.block_states(cases.tokens(2, 12, seed=22), block, seed=23)
            for index, each in enumerate(states):
                prefix = each.x.shape[1] - block
                cached = bound.predict(each, cache=cache, commit_until=prefix)
                record.add_prediction(outputs, f"cached/{index}", cached)
                record.add_prediction(outputs, f"uncached/{index}", bound.predict(each))
        _add_plain_loss_and_gradients(outputs, "train", bound, seed=24)
        _, checkpointed = pair(seed=1)
        plain_of(checkpointed).activation_checkpointing_enable()
        _add_plain_loss_and_gradients(outputs, "checkpointed", checkpointed, seed=24)
    _compare_with_baseline("llada", record.finish(outputs))


def _bound_samples(
    form: str, samplers: dict[str, Any], seed: int, seq_len: int
) -> record.Outputs:
    # The procedure of record._llada_samples, with the bound object.
    outputs = record.Outputs()
    _, bound = pair(seed=1)
    prompt = cases.tokens(2, 2, seed=33)
    for index, (name, sampler) in enumerate(samplers.items()):
        generator = record.seeded(seed + index)
        sample = (
            sampler.sample
            if form == "loop"
            else StepSampler(sampler.scheduler(bound)).sample
        )
        out = sample(bound, prompt_ids=prompt, seq_len=seq_len, generator=generator)
        record.add_sample(outputs, name, out, generator)
    return outputs


@pytest.mark.recorded_environment
@pytest.mark.parametrize("form", ["loop", "step"])
def test_the_bound_samples_match_the_baseline(form: str) -> None:
    with record.one_thread():
        outputs = _bound_samples(form, cases.llada_samplers(), seed=34, seq_len=10)
    _compare_with_baseline("llada_sampler", record.finish(outputs))


@pytest.mark.recorded_environment
@pytest.mark.parametrize("form", ["loop", "step"])
def test_the_bound_samples_with_the_defaults_and_guidance_match_the_baseline(
    form: str,
) -> None:
    # The procedure of record.llada_sampler_more: the preset sampler (the
    # routine's defaults) and classifier-free guidance.
    samplers = cases.more_llada_samplers()
    assert to_config(samplers["default"]) == to_config(llada_sampler())
    with record.one_thread():
        outputs = _bound_samples(form, {"cfg": samplers["cfg"]}, seed=36, seq_len=10)
        default = _bound_samples(
            form, {"default": llada_sampler()}, seed=37, seq_len=130
        )
    outputs.tensors.update(default.tensors)
    outputs.values.update(default.values)
    _compare_with_baseline("llada_sampler_more", record.finish(outputs))
