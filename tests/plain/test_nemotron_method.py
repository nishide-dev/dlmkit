"""Nemotron-Labs-Diffusion through ``nemotron_diffusion_method`` and
``nemotron_diffusion_sampler`` bound to the publisher-named
``NemotronLabsDiffusionModel`` reproduces the composed model, against
references that share different parts of the code with it:

- the composed model in the same process
  (``DiffusionLanguageModel(nemotron_diffusion_config(network=...))``) with
  the same weights under the mapped names, bit for bit: every field of the
  prediction for the calls of the block decoding, with and without the cache
  of a clean prefix, and what the cache holds; the loss, the metrics and the
  gradients (by the mapped name), also with gradient checkpointing;
  ``NemotronDiffusionSampler``'s output and the generator afterwards. The two
  networks share one implementation of the network call, and the two models
  one of the prediction and the loss, so a regression of that shared code does
  not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``), cases
  ``nemotron`` and ``nemotron_sampler``, bit for bit, compared only where the
  environment is the recorded one (else skipped as not run). The recorded side
  ran the code of that commit, before the network call was shared;
- the reference of the publisher's routine written from a description of it
  (``tests/support/nemotron_routine.py``), which calls transformers' backbone
  and the output layer itself and has its own loop, so it shares neither the
  network call, the prediction nor the sampler: the logits of every cached
  call bit for bit, the tokens and the number of calls. It is a specification,
  not the publisher's code or outputs;
- for the autoregressive mode, transformers' ``Ministral3ForCausalLM`` with
  the same weights, bit for bit, which does not share the network call either.

Both sides of every comparison have the same dtype (float32 unless a test
names another) and the same attention implementation (SDPA unless a test
names eager), on the CPU; :func:`bound_of` checks it.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import (
    nemotron_diffusion_method,
    nemotron_diffusion_sampler,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DiffusionLanguageModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
    nemotron_diffusion_config,
)
from dlmkit.models.nemotron_diffusion._plain_configuration import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from dlmkit.models.nemotron_diffusion.published import NEMOTRON_DIFFUSION_KEY_MAPPING
from dlmkit.objectives import D3PMObjective, MDLMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronDiffusionSampler, SamplerOutput
from dlmkit.schedules import LogLinearInterpolatingSchedule, UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction
from tests.models.ports.test_nemotron_diffusion import _write_published
from tests.plain.baseline import cases, record
from tests.plain.test_transformer_mdlm import _compare_with_baseline
from tests.support import nemotron_routine as routine
from tests.support.bits import assert_same_bits
from tests.support.causal_lm import ministral3_causal_lm
from tests.support.nemotron_routine import Bias, Rule

pytestmark = pytest.mark.filterwarnings("error")

FIELDS = ("log_probs", "x0", "log_score", "logits")
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the composed model and the bound plain model ---------------------


def port_of(composed: DiffusionLanguageModel) -> NemotronDiffusionModel:
    return cast(NemotronDiffusionModel, composed.network)


def plain_of(bound: BoundMethod) -> NemotronLabsDiffusionModel:
    network = bound.network
    assert isinstance(network, NemotronLabsDiffusionModel)
    return network


def port_config(port: NemotronDiffusionModel) -> NemotronDiffusionConfig:
    return cast(NemotronDiffusionConfig, port.config)


def plain_config(port: NemotronDiffusionConfig) -> NemotronLabsDiffusionConfig:
    """A configuration of its own (never the port's object, whose
    ``is_causal`` a causal call sets while it runs) with the port's sizes,
    options and token ids."""
    return NemotronLabsDiffusionConfig(
        vocab_size=port.vocab_size,
        hidden_size=port.hidden_size,
        intermediate_size=port.intermediate_size,
        num_hidden_layers=port.num_hidden_layers,
        num_attention_heads=port.num_attention_heads,
        num_key_value_heads=port.num_key_value_heads,
        head_dim=port.head_dim,
        max_position_embeddings=port.max_position_embeddings,
        rms_norm_eps=port.rms_norm_eps,
        rope_parameters=dict(cast(dict[str, Any], port.rope_parameters)),
        mask_token_id=port.mask_token_id,
        pad_token_id=port.pad_token_id,
        bos_token_id=port.bos_token_id,
        eos_token_id=port.eos_token_id,
    )


def port_name(name: str) -> str:
    """The port's name of a parameter of the plain network (the published
    name mapped as the published format's reading maps it)."""
    for pattern, target in NEMOTRON_DIFFUSION_KEY_MAPPING.items():
        name = re.sub(pattern, target, name)
    return name


def bound_of(composed: DiffusionLanguageModel) -> BoundMethod:
    """The plain network with the composed model's weights under the
    published names, in the composed network's dtype, attention
    implementation and mode, bound to ``nemotron_diffusion_method`` with the
    composed model's mask token."""
    port = port_of(composed)
    network = NemotronLabsDiffusionModel(plain_config(port_config(port)))
    network.set_attn_implementation(port.config._attn_implementation)
    # Converted before loading, so that weights of a wider dtype are kept.
    network = network.to(port.dtype)
    weights = port.state_dict()
    by_plain_name = {name: port_name(name) for name in network.state_dict()}
    assert sorted(by_plain_name.values()) == sorted(weights)
    network.load_state_dict(
        {name: weights[old] for name, old in by_plain_name.items()}, strict=True
    )
    for name, value in network.state_dict().items():
        assert_same(value, weights[by_plain_name[name]], name)
    assert network.dtype == port.dtype
    assert network.config is not port.config
    assert network.config._attn_implementation == port.config._attn_implementation
    process = cast(MaskedDiffusion, composed.process)
    bound = nemotron_diffusion_method(mask_token_id=process.mask_token_id).bind(network)
    return bound.to(port.dtype).train(composed.training)


def pair(
    seed: int = 1, dtype: torch.dtype = torch.float32, attention: str = "sdpa"
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The composed model of the baseline's Nemotron-Labs-Diffusion case and
    the bound plain model with the same weights."""
    composed = cases.nemotron(seed=seed).to(dtype)
    port_of(composed).set_attn_implementation(attention)
    return composed, bound_of(composed)


def assert_same(actual: Tensor | None, expected: Tensor | None, what: str) -> None:
    if expected is None:
        assert actual is None, what
        return
    assert actual is not None, what
    assert_same_bits(actual, expected, what)
    # Equal bits let a NaN match a NaN with the same payload; none of these
    # comparisons expects a NaN, so a NaN on both sides must still fail.
    if expected.is_floating_point():
        assert not bool(expected.isnan().any()), f"{what}: NaN"


def assert_same_prediction(actual: Prediction, expected: Prediction) -> None:
    for name in FIELDS:
        assert_same(getattr(actual, name), getattr(expected, name), name)


def test_the_pair_holds_the_same_weights_and_the_presets_components() -> None:
    composed, bound = pair()
    assert port_of(composed).dtype == plain_of(bound).dtype == torch.float32
    for network in (port_of(composed), plain_of(bound)):
        assert network.config._attn_implementation == "sdpa"
    for mine, theirs in (
        (bound.process, composed.process),
        (bound.parameterization, composed.parameterization),
        (bound.objective, composed.objective),
    ):
        assert type(mine) is type(theirs)
        assert to_config(mine) == to_config(theirs)
    assert isinstance(bound.process, MaskedDiffusion)
    assert isinstance(bound.process.schedule, LogLinearInterpolatingSchedule)
    assert bound.process.schedule.eps == 0.0
    assert bound.process.mask_token_id == cases.MASK
    assert isinstance(bound.parameterization, SoftmaxParameterization)
    assert isinstance(bound.objective, MDLMObjective)
    assert isinstance(bound.objective.time_sampler, UniformTimeSampler)


def test_the_methods_defaults_and_its_objective_argument() -> None:
    method = nemotron_diffusion_method()
    # The mask token of the published models, the configuration's default.
    assert cast(MaskedDiffusion, method.process).mask_token_id == 100
    assert NemotronLabsDiffusionConfig().mask_token_id == 100
    objective = MDLMObjective(UniformTimeSampler(eps=0.5))
    assert nemotron_diffusion_method(objective=objective).objective is objective
    # The combination is checked as in any method.
    with pytest.raises(IncompatibleComponentsError):
        nemotron_diffusion_method(objective=D3PMObjective())


def test_the_new_class_declares_what_the_port_declares() -> None:
    composed, bound = pair()
    network, port = plain_of(bound), port_of(composed)
    assert network.capabilities == port.capabilities
    assert "prefix_cache" in network.capabilities
    assert network.reads_time is port.reads_time is False
    assert network.vocab_size == port.vocab_size == cases.VOCAB
    assert network.config.max_position_embeddings == port.config.max_position_embeddings
    assert network.state_type == port.state_type
    assert network.cache_layer_types == port.cache_layer_types


# --- predictions without a cache -------------------------------------------------


def _valid(length: int) -> Tensor:
    padding = torch.ones(3, length, dtype=torch.bool)
    padding[0, :3] = False  # left padding
    padding[1, -4:] = False  # right padding
    return padding


def states(length: int = 12) -> dict[str, DiffusionState]:
    plain = cases.masked_state(cases.tokens(3, length, seed=20), seed=21)
    positions = torch.arange(length)[None]
    given: dict[str, dict[str, Any]] = {
        "bidirectional": {},
        "padded": {"attention_mask": _valid(length)},
        "causal": {
            "attention_structure": cases.causal(length),
            "position_ids": positions,
        },
        "causal_prefix_and_block": {
            "attention_structure": cases.prefix_block(8, length),
            "position_ids": positions,
        },
        "causal_and_padded": {
            "attention_mask": _valid(length),
            "attention_structure": cases.causal(length),
        },
        "far_positions": {"position_ids": positions * 9},
    }
    return {
        name: DiffusionState(x=plain.x, t=plain.t, **fields)
        for name, fields in given.items()
    }


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(states()))
def test_the_prediction_is_the_composed_models(
    name: str, dtype: str, attention: str
) -> None:
    composed, bound = pair(dtype=DTYPES[dtype], attention=attention)
    composed.eval()
    bound.eval()
    state = states()[name]
    with torch.no_grad():
        assert_same_prediction(bound.predict(state), composed.predict(state))


def test_a_checkpoint_in_the_published_layout_predicts_as_the_composed_model(
    tmp_path: Path,
) -> None:
    """Read from the publishers' names and bound with the method's own mask
    token argument. The file says bfloat16 but holds float32 tensors, so the
    dtype is given: float32 on both sides."""
    _, port = _write_published(tmp_path)
    network = NemotronLabsDiffusionModel.from_pretrained(
        tmp_path, dtype=torch.float32
    ).eval()
    assert network.dtype == port.dtype == torch.float32
    assert network.config._attn_implementation == "sdpa"
    assert port.config._attn_implementation == "sdpa"
    composed = DiffusionLanguageModel(
        nemotron_diffusion_config(network=port_config(port))
    )
    composed.network.load_state_dict(port.state_dict(), strict=True)
    mask = network.config.mask_token_id
    bound = nemotron_diffusion_method(mask_token_id=mask).bind(network)
    clean = cases.tokens(2, 12, seed=20)
    state = DiffusionState(
        x=clean.masked_fill(torch.arange(12) % 3 == 0, mask), t=torch.tensor([0.3, 0.6])
    )
    with torch.no_grad():
        assert_same_prediction(bound.predict(state), composed.eval().predict(state))


# --- the calls of the block decoding, in the order of a run ------------------------


def _layer_tensors(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    tensors = []
    for layer in cache.layers:
        assert isinstance(layer, DynamicLayer)
        assert layer.keys is not None and layer.values is not None
        tensors.append((layer.keys, layer.values))
    return tensors


def _assert_same_caches(actual: DynamicCache, expected: DynamicCache) -> None:
    mine, theirs = _layer_tensors(actual), _layer_tensors(expected)
    assert len(mine) == len(theirs)
    for index, ((k1, v1), (k2, v2)) in enumerate(zip(mine, theirs, strict=True)):
        assert_same(k1, k2, f"keys of layer {index}")
        assert_same(v1, v2, f"values of layer {index}")


@pytest.mark.parametrize("return_dict", [True, False])
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_three_calls_in_run_order_are_the_composed_models(
    dtype: str, return_dict: bool
) -> None:
    """The causal prompt call, the block calls and the causal calls after
    them, each without and with the cache kept as a run keeps it; the caches
    after every call. ``config.return_dict`` changes nothing, with a cache
    either: every prediction is also that of a pair that keeps the default."""
    composed, bound = pair(dtype=DTYPES[dtype])
    default = bound_of(composed)
    for network in (port_of(composed), plain_of(bound)):
        network.config.return_dict = return_dict
    assert plain_of(default).config.return_dict is True
    models = (composed.eval(), bound.eval(), default.eval())
    caches = tuple(DynamicCache() for _ in models)
    calls = cases.nemotron_states(
        cases.tokens(2, 15, seed=22), prompt=3, block=4, seed=23
    )
    assert [name for name, _, _ in calls] == [
        "prompt",
        *("block/3", "causal/7"),
        *("block/7", "causal/11"),
        "block/11",
    ]
    kept = 0
    with torch.no_grad():
        for _, state, keep in calls:
            options: dict[str, Any] = {} if keep is None else {"commit_until": keep}
            uncached = [model.predict(state) for model in models]
            cached = [
                model.predict(state, cache=cache, **options)
                for model, cache in zip(models, caches, strict=True)
            ]
            for predictions in (uncached, cached):
                assert_same_prediction(predictions[1], predictions[0])
                assert_same_prediction(predictions[2], predictions[0])
            logits = cast(Tensor, cached[1].logits)
            assert logits.shape[1] == state.x.shape[1] - kept
            kept = kept if keep is None else keep
            for cache in caches:
                assert cache.get_seq_length() == kept
            _assert_same_caches(caches[1], caches[0])
            _assert_same_caches(caches[2], caches[0])
    # The prompt and the two blocks that a causal call followed.
    assert kept == 11


@dataclass(frozen=True)
class _Recording(Bias):
    """A bias that keeps the logits of every call as the network gave them,
    before the bias."""

    seen: list[Tensor] = field(default_factory=list)

    def __call__(
        self, logits: Tensor, first_tokens: Tensor, offset: int, causal: bool
    ) -> Tensor:
        self.seen.append(logits.clone())
        return super().__call__(logits, first_tokens, offset, causal)


def _routine_state(kind: str, x: Tensor, block: int) -> DiffusionState:
    """The state of a call of the routine, from the tokens it stands for."""
    n = x.shape[1]
    return DiffusionState(
        x=x,
        t=torch.zeros(x.shape[0]),
        attention_structure=(
            cases.prefix_block(n - block, n) if kind == "block" else cases.causal(n)
        ),
        position_ids=torch.arange(n)[None],
    )


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_cached_calls_give_the_logits_of_the_routines_own_calls(dtype: str) -> None:
    """Every call of the routine's reference (transformers' backbone on its
    own cache, with ``is_causal`` as an argument) as a state given to the
    bound model with a cache: the same logits, bit for bit. Without the cache
    the call is computed in one pass of another shape, equal within
    rounding only (float64 to an absolute 1e-10)."""
    composed = routine.model(DTYPES[dtype])
    bound = bound_of(composed)
    prompt, block = cases.tokens(2, 5, seed=40), 4
    recorded = _Recording()
    reference = routine.reference(
        port_of(composed), prompt, 3 * block, block, bias=recorded
    )
    assert reference.calls.count("prompt") == 1
    assert reference.calls.count("commit") == 3
    assert reference.calls.count("block") > 3
    cache = DynamicCache()
    with torch.no_grad():
        for kind, x, expected in zip(
            reference.calls, reference.inputs, recorded.seen, strict=True
        ):
            state = _routine_state(kind, x, block)
            options = {} if kind == "block" else {"commit_until": x.shape[1]}
            logits = bound.predict(state, cache=cache, **options).logits
            assert_same(logits, expected, kind)
            if dtype == "float64":
                whole = cast(Tensor, bound.predict(state).logits)
                torch.testing.assert_close(
                    whole[:, -expected.shape[1] :], expected, rtol=0.0, atol=1e-10
                )


# --- the autoregressive mode: the causal structure ----------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_causal_structure_is_the_autoregressive_mode(dtype: str) -> None:
    """The logits of transformers' causal language model on the same weights
    (which does not go through DLMKit's network call), bit for bit; and the
    prediction is causal, which the bidirectional one is not."""
    composed, bound = pair(dtype=DTYPES[dtype])
    bound.eval()
    causal = ministral3_causal_lm(port_of(composed))
    assert causal.dtype == plain_of(bound).dtype
    assert causal.config._attn_implementation == "sdpa"
    x = cases.tokens(2, 12, seed=41)
    changed = x.clone()
    changed[:, -1] = (changed[:, -1] + 1) % cases.MASK
    structure = cases.causal(12)
    with torch.no_grad():
        logits, after = (
            cast(
                Tensor,
                bound.predict(
                    DiffusionState(x=each, t=torch.zeros(2), attention_structure=s)
                ).logits,
            )
            for each, s in ((x, structure), (changed, structure))
        )
        assert_same(logits, causal(input_ids=x).logits, "logits")
        bidirectional = [
            cast(Tensor, bound.predict(DiffusionState(x=each, t=torch.zeros(2))).logits)
            for each in (x, changed)
        ]
    assert_same(after[:, :-1], logits[:, :-1], "the positions before the change")
    assert not torch.equal(bidirectional[0][:, 0], bidirectional[1][:, 0])


class _Boom(Exception):
    pass


def test_a_causal_call_restores_the_configurations_is_causal() -> None:
    """A causal call sets the network's ``config.is_causal`` while its
    backbone runs, and restores it when the call returns and when it raises
    (the cache is then as it was before the call). Only this is claimed: while
    such a call runs, another user of the same configuration object would read
    True, so the two networks of a pair have a configuration each."""
    composed, bound = pair()
    bound.eval()
    network, port = plain_of(bound), port_of(composed)
    during: list[tuple[bool, bool]] = []

    def observe(*_: Any) -> None:
        during.append((network.config.is_causal, port.config.is_causal))

    handle = network.encoder.layers[1].register_forward_pre_hook(observe)
    _, prompt, keep = cases.nemotron_states(
        cases.tokens(2, 7, seed=42), prompt=3, block=4, seed=43
    )[0]
    longer = DiffusionState(
        x=cases.tokens(2, 7, seed=42),
        t=torch.zeros(2),
        attention_structure=cases.causal(7),
        position_ids=torch.arange(7)[None],
    )
    cache = DynamicCache()
    with torch.no_grad():
        bound.predict(prompt, cache=cache, commit_until=keep)
        assert during == [(True, False)]
        assert network.config.is_causal is False
        before = [(k.clone(), v.clone()) for k, v in _layer_tensors(cache)]

        def fail(*_: Any) -> None:
            raise _Boom

        failing = network.encoder.layers[1].register_forward_hook(fail)
        given: list[dict[str, Any]] = [{}, {"cache": cache, "commit_until": 7}]
        for options in given:
            with pytest.raises(_Boom):
                bound.predict(longer, **options)
            assert during[-1] == (True, False)
            assert network.config.is_causal is False
        failing.remove()
        handle.remove()
        after = _layer_tensors(cache)
        for (k1, v1), (k2, v2) in zip(after, before, strict=True):
            assert_same(k1, k2, "keys")
            assert_same(v1, v2, "values")
        # The next call is bidirectional again, as the composed model's.
        state = states()["bidirectional"]
        assert_same_prediction(bound.predict(state), composed.eval().predict(state))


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
    """The loss, the metrics, the set of parameters without a gradient and
    every gradient are the same; the plain loss through ``method.loss``."""
    batch = cases.batches()[index]
    composed.train()
    bound.train()
    expected = composed(**batch, generator=torch.Generator().manual_seed(seed))
    expected.loss.backward()
    actual = bound.method.loss(
        bound.model, batch, generator=torch.Generator().manual_seed(seed)
    )
    actual.loss.backward()
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    plain, port = _plain_gradients(bound), _port_gradients(composed)
    assert plain.keys() == port.keys()
    without = [{n for n, g in grads.items() if g is None} for grads in (plain, port)]
    assert without[0] == without[1]
    for name, gradient in port.items():
        assert_same(plain[name], gradient, name)


@pytest.mark.parametrize("index", [0, 1])
def test_the_loss_metrics_and_gradients_are_the_composed_models(index: int) -> None:
    composed, bound = pair()
    _loss_and_gradients(composed, bound, index, seed=12)
    assert all(gradient is not None for gradient in _plain_gradients(bound).values())


def test_the_parameters_without_a_gradient_are_the_composed_models() -> None:
    """With the embedding and one projection frozen, those two alone have no
    gradient, on both."""
    composed, bound = pair()
    frozen = {"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"}
    for name, parameter in port_of(composed).named_parameters():
        parameter.requires_grad_(name not in frozen)
    for name, parameter in plain_of(bound).named_parameters():
        parameter.requires_grad_(port_name(name) not in frozen)
    _loss_and_gradients(composed, bound, 0, seed=13)
    assert {n for n, g in _plain_gradients(bound).items() if g is None} == frozen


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


def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients() -> None:
    """In one loss and its backward, the feed-forward normalisation inside
    each layer runs once without checkpointing and twice with it, so the
    layer is recomputed; the loss and the gradients are those without
    checkpointing and those of the composed model with it. The normalisation's
    output is saved for the backward of the projections after it, so the
    recomputation reaches it."""
    composed, bound = pair()
    plain = bound_of(composed)
    composed.activation_checkpointing_enable()
    plain_of(bound).activation_checkpointing_enable()
    assert plain_of(bound).is_activation_checkpointing
    assert not plain_of(plain).is_activation_checkpointing
    counters = [
        _Calls(
            [
                cast(nn.Module, layer.post_attention_layernorm)
                for layer in network.encoder.layers
            ]
        )
        for network in (plain_of(bound), plain_of(plain))
    ]
    _loss_and_gradients(composed, bound, 0, seed=24)
    batch = cases.batches()[0]
    plain.train()
    loss = plain(**batch, generator=torch.Generator().manual_seed(24)).loss
    loss.backward()
    for counter in counters:
        counter.remove()
    assert counters[0].counts == [2, 2]
    assert counters[1].counts == [1, 1]
    again = bound(**batch, generator=torch.Generator().manual_seed(24)).loss
    assert_same(again, loss, "loss")
    with_checkpointing = _plain_gradients(bound)
    for name, gradient in _plain_gradients(plain).items():
        assert_same(with_checkpointing[name], gradient, name)


# --- the sampler against the composed model ------------------------------------------


def _sample(
    model: Any, sampler: NemotronDiffusionSampler, prompt: Tensor, new: int, seed: int
) -> tuple[SamplerOutput, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    out = sampler.sample(
        model,
        prompt_ids=prompt,
        seq_len=prompt.shape[1] + new,
        generator=generator,
    )
    return out, generator.get_state()


def _assert_same_samples(
    actual: tuple[SamplerOutput, Tensor], expected: tuple[SamplerOutput, Tensor]
) -> None:
    (mine, my_state), (theirs, their_state) = actual, expected
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert mine.nfe == theirs.nfe
    assert_same(mine.num_masked, theirs.num_masked, "num_masked")
    assert_same(mine.lengths, theirs.lengths, "lengths")
    assert torch.equal(my_state, their_state)


@pytest.mark.parametrize("seed", [50, 51, 52])
@pytest.mark.parametrize("name", list(cases.nemotron_samplers()))
def test_the_sampler_gives_the_composed_models_samples(name: str, seed: int) -> None:
    """By count at temperature 0, and with a threshold of 0.2, a temperature
    of 0.8 and three end-of-sequence ids; without and with the cache."""
    composed, bound = pair()
    sampler = cases.nemotron_samplers()[name]
    assert sampler.use_cache is name.endswith("/cached")
    prompt = cases.tokens(2, 3, seed=seed)
    expected = _sample(composed, sampler, prompt, 12, seed)
    actual = _sample(bound, sampler, prompt, 12, seed)
    _assert_same_samples(actual, expected)
    assert (actual[0].lengths is None) == name.startswith("count")


def test_a_network_without_the_cache_is_refused_alike() -> None:
    """Under a rotary embedding that changes with the call, neither network
    declares the cache, and the sampler with the cache refuses both with the
    same message but for the network's name."""
    config = cases.nemotron_network()
    config.rope_parameters = {
        "rope_type": "dynamic",
        "rope_theta": 10000.0,
        "factor": 2.0,
        "llama_4_scaling_beta": 0.1,
        "original_max_position_embeddings": config.max_position_embeddings,
    }
    composed = DiffusionLanguageModel(nemotron_diffusion_config(network=config))
    messages = []
    for model in (composed, bound_of(composed)):
        with pytest.raises(IncompatibleComponentsError, match="prefix_cache") as error:
            NemotronDiffusionSampler(4, use_cache=True).check(cast(Any, model))
        messages.append(str(error.value))
    assert messages[1] == messages[0].replace(
        "NemotronDiffusionModel", "NemotronLabsDiffusionModel"
    )


# --- the sampler against the routine's reference --------------------------------------


def _against_the_routine(
    prompt_length: int,
    block: int,
    *,
    use_cache: bool,
    rules: tuple[Rule, ...] = (),
    eos: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    **options: Any,
) -> tuple[SamplerOutput, routine.Reference]:
    """The sampler on the bound plain model and the reference of the routine
    on the same weights, one row and three blocks, with the same bias on both
    outputs and a generator of the same seed each. With the cache, the logits
    of the calls that both make are the same, bit for bit."""
    composed = routine.model(dtype)
    bound = bound_of(composed)
    prompt = torch.randint(
        3,
        routine.MASK,
        (1, prompt_length),
        generator=torch.Generator().manual_seed(seed),
    )
    theirs, mine = _Recording(rules), _Recording(rules)
    expected = routine.reference(
        port_of(composed),
        prompt,
        3 * block,
        block,
        eos_token_id=eos,
        generator=torch.Generator().manual_seed(seed),
        bias=theirs,
        **options,
    )
    sampler = NemotronDiffusionSampler(
        block,
        eos_token_id=eos,
        pad_token_id=None if eos is None else routine.PAD,
        use_cache=use_cache,
        **options,
    )
    handle = routine.install(plain_of(bound), mine)
    try:
        out, _ = _sample(bound, sampler, prompt, 3 * block, seed)
    finally:
        handle.remove()
    assert out.nfe == len(mine.seen)
    if use_cache:
        # The routine's calls after the sampler's last one: the causal call
        # after the last block, and the block call after a seed that is EOS.
        assert len(theirs.seen) - len(mine.seen) in (1, 2)
        for index, logits in enumerate(mine.seen):
            assert_same(logits, theirs.seen[index], f"call {index}")
    return out, expected


@pytest.mark.parametrize("use_cache", [False, True], ids=["uncached", "cached"])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("threshold", [None, 0.2, 0.9])
@pytest.mark.parametrize(("prompt_length", "block"), [(1, 4), (3, 1), (6, 2)])
def test_the_sampler_gives_the_routines_tokens_and_calls(
    prompt_length: int,
    block: int,
    threshold: float | None,
    temperature: float,
    use_cache: bool,
) -> None:
    """Without EOS both run to the last block; the sampler counts the prompt
    call and the routine the causal call after the last block."""
    out, expected = _against_the_routine(
        prompt_length,
        block,
        use_cache=use_cache,
        threshold=threshold,
        temperature=temperature,
    )
    assert_same(out.tokens, expected.tokens, "tokens")
    assert out.nfe == expected.nfe
    assert out.num_masked is not None and out.num_masked.tolist() == [0]
    assert out.lengths is None


@pytest.mark.parametrize("use_cache", [False, True], ids=["uncached", "cached"])
@pytest.mark.parametrize(
    ("offset", "fewer"), [(0, 1), (1, 0), (3, 0)], ids=["seed", "inside", "last"]
)
def test_an_eos_ends_the_row_where_the_routine_cuts_it(
    offset: int, fewer: int, use_cache: bool
) -> None:
    """An EOS in the second block, as its seed or revealed by a block call:
    the tokens up to the row's end are the routine's output, and the sampler
    makes one call fewer when the seed is the EOS (the routine still calls
    that block once). The sampler pads the rest; the routine returns nothing
    there."""
    lo = 3 + 4
    position = lo + offset
    rule = (
        Rule(causal=True, position=lo - 1, token=routine.EOS)
        if offset == 0
        else Rule(causal=False, position=position, token=routine.EOS)
    )
    out, expected = _against_the_routine(
        3, 4, use_cache=use_cache, rules=(rule,), eos=routine.EOS, seed=5
    )
    assert out.lengths is not None and out.lengths.tolist() == [position + 1]
    assert expected.tokens.shape == (1, position + 1)
    assert_same(out.tokens[:, : position + 1], expected.tokens, "tokens")
    assert bool((out.tokens[:, position + 1 :] == routine.PAD).all())
    assert out.nfe == expected.nfe - fewer


# --- the sampler's preset ------------------------------------------------------------


CARD: dict[str, Any] = {
    "block_length": 32,
    "threshold": 0.9,
    "eos_token_id": 11,
    "pad_token_id": 11,
    "use_cache": True,
}


def test_the_preset_sampler_has_exactly_the_decided_values() -> None:
    sampler = nemotron_diffusion_sampler()
    assert type(sampler) is NemotronDiffusionSampler
    assert {name: getattr(sampler, name) for name in CARD} == CARD
    # The one other option is the sampler's own default.
    assert sampler.temperature == 0.0
    assert to_config(sampler) == to_config(NemotronDiffusionSampler(**CARD))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("block_length", 8),
        ("threshold", None),
        ("eos_token_id", [2, 3]),
        ("eos_token_id", None),
        ("pad_token_id", 0),
        ("use_cache", False),
    ],
)
def test_each_value_of_the_preset_sampler_can_be_replaced(
    name: str, value: Any
) -> None:
    sampler = nemotron_diffusion_sampler(**{name: value})
    expected = NemotronDiffusionSampler(**{**CARD, name: value})
    assert to_config(sampler) == to_config(expected)


def test_the_preset_sampler_runs_and_gives_the_composed_models_samples() -> None:
    """With the defaults, one block of 32 on the tiny model: an EOS placed
    inside the block ends the row there, and the padding after it is the
    same id."""
    composed = routine.model(torch.float32)
    bound = bound_of(composed)
    prompt = cases.tokens(1, 3, seed=60)
    eos = CARD["eos_token_id"]
    bias = Bias(
        (Rule(causal=False, position=3 + 20, token=eos),),
        suppressed=(eos, routine.MASK),
    )
    outputs = []
    for model, network in ((composed, port_of(composed)), (bound, plain_of(bound))):
        handle = routine.install(network, bias)
        try:
            outputs.append(_sample(model, nemotron_diffusion_sampler(), prompt, 32, 61))
        finally:
            handle.remove()
    _assert_same_samples(outputs[1], outputs[0])
    out = outputs[1][0]
    assert out.lengths is not None and out.lengths.tolist() == [24]
    assert out.tokens[0, 23:].tolist() == [eos] * 12
    assert not bool((out.tokens[0, 3:23] == eos).any())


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
    # The procedure of record.nemotron, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=4)
        bound.eval()
        cache = DynamicCache()
        with torch.no_grad():
            state = cases.masked_state(cases.tokens(2, 12, seed=120), seed=121)
            record.add_prediction(outputs, "predict", bound.predict(state))
            calls = cases.nemotron_states(
                cases.tokens(2, 15, seed=122), prompt=3, block=4, seed=123
            )
            for name, each, keep in calls:
                record.add_prediction(outputs, f"uncached/{name}", bound.predict(each))
                options: dict[str, Any] = {} if keep is None else {"commit_until": keep}
                cached = bound.predict(each, cache=cache, **options)
                record.add_prediction(outputs, f"cached/{name}", cached)
            record.add_cache(outputs, "cache", cache)
        _add_plain_loss_and_gradients(outputs, "train", bound, seed=124)
        _, checkpointed = pair(seed=4)
        plain_of(checkpointed).activation_checkpointing_enable()
        _add_plain_loss_and_gradients(outputs, "checkpointed", checkpointed, seed=124)
    _compare_with_baseline("nemotron", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_samples_match_the_baseline() -> None:
    # The procedure of record.nemotron_sampler, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=5)
        prompt = cases.tokens(2, 3, seed=130)
        for index, (name, sampler) in enumerate(cases.nemotron_samplers().items()):
            generator = record.seeded(131 + index)
            out = sampler.sample(
                bound, prompt_ids=prompt, seq_len=15, generator=generator
            )
            record.add_sample(outputs, name, out, generator)
    _compare_with_baseline("nemotron_sampler", record.finish(outputs))
