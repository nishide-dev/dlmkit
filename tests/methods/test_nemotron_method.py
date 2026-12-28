"""Nemotron-Labs-Diffusion through ``nemotron_diffusion_method`` and
``nemotron_diffusion_sampler`` bound to the publisher-named
``NemotronLabsDiffusionModel``, against references that do not share the code
they check:

- the reference of the publisher's routine written from a description of it
  (``tests/support/nemotron_reference.py``), which calls transformers' backbone
  and the output layer itself and has its own loop, so it shares neither the
  network call, the prediction nor the sampler: the logits of every cached
  call bit for bit, the tokens and the number of calls. It is a specification,
  not the publisher's code or outputs;
- for the autoregressive mode, transformers' ``Ministral3ForCausalLM`` with
  the same weights, bit for bit, which does not share the network call either.

``tests/baseline/test_weighted_baseline.py`` compares the predictions of the calls
of the block decoding, the loss, the gradients (also with gradient
checkpointing) and the samples with the recorded baseline (cases ``nemotron``
and ``nemotron_sampler``). Everything here runs on the CPU with transformers'
SDPA attention, in float32 unless a test names another.

Beside the records, the predictions, the losses, the metrics and the gradients
are compared with those of the same model in float64 and with SDPA attention,
which is no reference for their values.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import (
    nemotron_diffusion_method,
    nemotron_diffusion_sampler,
)
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)
from dlmkit.objectives import D3PMObjective, MDLMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronDiffusionSampler, SamplerOutput
from dlmkit.schedules import LogLinearInterpolatingSchedule, UniformTimeSampler
from dlmkit.types import DiffusionState
from tests.baseline import inputs, weighted
from tests.models.ports.test_nemotron_diffusion import _causal_lm
from tests.support import nemotron_reference as routine
from tests.support.comparisons import (
    assert_same,
    assert_same_caches,
    assert_same_prediction,
    layer_tensors,
)
from tests.support.nemotron_reference import Bias, Rule
from tests.support.precision import (
    assert_predicts_alike,
    assert_trains_as_in_float64,
)
from tests.support.states import nemotron_states as states

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def network_of(bound: BoundMethod) -> NemotronLabsDiffusionModel:
    network = bound.network
    assert isinstance(network, NemotronLabsDiffusionModel)
    return network


def test_the_presets_components() -> None:
    bound = weighted.nemotron()
    assert network_of(bound).dtype == torch.float32
    assert network_of(bound).config._attn_implementation == "sdpa"
    assert isinstance(bound.process, MaskedDiffusion)
    assert isinstance(bound.process.schedule, LogLinearInterpolatingSchedule)
    assert bound.process.schedule.eps == 0.0
    assert bound.process.mask_token_id == inputs.MASK
    assert isinstance(bound.parameterization, SoftmaxParameterization)
    assert isinstance(bound.objective, MDLMObjective)
    assert isinstance(bound.objective.time_sampler, UniformTimeSampler)
    assert to_config(bound.objective) == to_config(
        MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))
    )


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


def test_the_declarations() -> None:
    network = network_of(weighted.nemotron())
    assert network.capabilities == (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
    )
    assert network.reads_time is False
    assert network.vocab_size == inputs.VOCAB
    assert network.config.max_position_embeddings == 160
    assert network.state_type is DiffusionState
    assert network.cache_layer_types == (DynamicLayer,)


# --- the calls of the block decoding, in the order of a run ------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_return_dict_changes_none_of_the_three_calls_in_run_order(dtype: str) -> None:
    """The causal prompt call, the block calls and the causal calls after
    them, each without and with the cache kept as a run keeps it, and the
    caches after every call: with ``config.return_dict`` false and true."""
    models = [weighted.nemotron().to(DTYPES[dtype]).eval() for _ in range(2)]
    network_of(models[0]).config.return_dict = False
    assert network_of(models[1]).config.return_dict is True
    caches = DynamicCache(), DynamicCache()
    calls = inputs.nemotron_states(
        inputs.tokens(2, 15, seed=22), prompt=3, block=4, seed=23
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
                assert_same_prediction(predictions[0], predictions[1])
            logits = cast(Tensor, cached[0].logits)
            assert logits.shape[1] == state.x.shape[1] - kept
            kept = kept if keep is None else keep
            for cache in caches:
                assert cache.get_seq_length() == kept
            assert_same_caches(caches[0], caches[1])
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
            inputs.prefix_block(n - block, n) if kind == "block" else inputs.causal(n)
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
    bound = routine.bound(DTYPES[dtype])
    prompt, block = inputs.tokens(2, 5, seed=40), 4
    recorded = _Recording()
    reference = routine.reference(
        network_of(bound), prompt, 3 * block, block, bias=recorded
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
    bound = weighted.nemotron().to(DTYPES[dtype]).eval()
    causal = _causal_lm(network_of(bound)).to(DTYPES[dtype])
    assert causal.dtype == network_of(bound).dtype
    assert causal.config._attn_implementation == "sdpa"
    x = inputs.tokens(2, 12, seed=41)
    changed = x.clone()
    changed[:, -1] = (changed[:, -1] + 1) % inputs.MASK
    structure = inputs.causal(12)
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
    True."""
    bound = weighted.nemotron().eval()
    network = network_of(bound)
    state = states()["bidirectional"]
    with torch.no_grad():
        first = bound.predict(state)
    during: list[bool] = []

    def observe(*_: Any) -> None:
        during.append(network.config.is_causal)

    handle = network.encoder.layers[1].register_forward_pre_hook(observe)
    _, prompt, keep = inputs.nemotron_states(
        inputs.tokens(2, 7, seed=42), prompt=3, block=4, seed=43
    )[0]
    longer = DiffusionState(
        x=inputs.tokens(2, 7, seed=42),
        t=torch.zeros(2),
        attention_structure=inputs.causal(7),
        position_ids=torch.arange(7)[None],
    )
    cache = DynamicCache()
    with torch.no_grad():
        bound.predict(prompt, cache=cache, commit_until=keep)
        assert during == [True]
        assert network.config.is_causal is False
        before = layer_tensors(cache)

        def fail(*_: Any) -> None:
            raise _Boom

        failing = network.encoder.layers[1].register_forward_hook(fail)
        given: list[dict[str, Any]] = [{}, {"cache": cache, "commit_until": 7}]
        for options in given:
            with pytest.raises(_Boom):
                bound.predict(longer, **options)
            assert during[-1] is True
            assert network.config.is_causal is False
        failing.remove()
        handle.remove()
        after = layer_tensors(cache)
        for (k1, v1), (k2, v2) in zip(after, before, strict=True):
            assert_same(k1, k2, "keys")
            assert_same(v1, v2, "values")
        # The next call is bidirectional again, as before the causal ones.
        assert_same_prediction(bound.predict(state), first)


# --- the loss, the metrics and the gradients --------------------------------------


def _gradients(bound: BoundMethod) -> dict[str, Tensor | None]:
    return {name: p.grad for name, p in bound.network.named_parameters()}


PRECISIONS = [
    ("float64", "eager"),
    ("float32", "sdpa"),
    ("float32", "eager"),
    ("bfloat16", "sdpa"),
    ("bfloat16", "eager"),
]
"""Each dtype and attention implementation, compared with float64 and SDPA."""


@pytest.mark.parametrize(("dtype", "attention"), PRECISIONS)
@pytest.mark.parametrize("name", list(states()))
def test_the_prediction_is_that_in_float64(
    name: str, dtype: str, attention: str
) -> None:
    """At every position with SDPA; the two implementations agree at the
    positions that are not padding."""
    bound, exact = weighted.nemotron().to(DTYPES[dtype]), weighted.nemotron().double()
    network_of(bound).set_attn_implementation(attention)
    assert network_of(exact).config._attn_implementation == "sdpa"
    state = states()[name]
    eager = attention == "eager"
    assert_predicts_alike(
        bound, exact, state, positions=state.attention_mask if eager else None
    )


@pytest.mark.parametrize("index", [0, 1])
def test_the_loss_metrics_and_gradients_are_those_in_float64(index: int) -> None:
    _, gradients = assert_trains_as_in_float64(
        lambda dtype: weighted.nemotron().to(dtype),
        torch.float32,
        inputs.batches()[index],
        seed=12,
    )
    assert all(gradient is not None for gradient in gradients.values())


def test_the_loss_through_the_method_and_the_parameters_without_a_gradient() -> None:
    """With the embedding and one projection frozen, those two alone have no
    gradient; the others have the gradient of the model with nothing frozen,
    whose loss is taken through the bound object."""
    bound, whole = weighted.nemotron().train(), weighted.nemotron().train()
    frozen = {"encoder.embed_tokens.weight", "encoder.layers.0.self_attn.q_proj.weight"}
    for name, parameter in network_of(bound).named_parameters():
        parameter.requires_grad_(name not in frozen)
    batch = inputs.batches()[0]
    actual = bound.method.loss(
        bound.model, batch, generator=torch.Generator().manual_seed(13)
    )
    expected = whole(**batch, generator=torch.Generator().manual_seed(13))
    assert_same(actual.loss, expected.loss, "loss")
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    actual.loss.backward()
    expected.loss.backward()
    gradients = _gradients(bound)
    assert {name for name, g in gradients.items() if g is None} == frozen
    for name, gradient in _gradients(whole).items():
        assert gradient is not None, name
        if name not in frozen:
            assert_same(gradients[name], gradient, name)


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


@pytest.mark.parametrize("index", [0, 1])
def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients(
    index: int,
) -> None:
    """In one loss and its backward, the feed-forward normalisation inside
    each layer runs once without checkpointing and twice with it, so the
    layer is recomputed; the loss and the gradients are those without
    checkpointing. The normalisation's output is saved for the backward of the
    projections after it, so the recomputation reaches it."""
    checkpointed, unchanged = weighted.nemotron(), weighted.nemotron()
    network_of(checkpointed).activation_checkpointing_enable()
    assert network_of(checkpointed).is_activation_checkpointing
    assert not network_of(unchanged).is_activation_checkpointing
    results = []
    for bound, times in ((checkpointed, 2), (unchanged, 1)):
        layers = network_of(bound).encoder.layers
        calls = _Calls([cast(nn.Module, x.post_attention_layernorm) for x in layers])
        generator = torch.Generator().manual_seed(24)
        out = bound.train()(**inputs.batches()[index], generator=generator)
        out.loss.backward()
        calls.remove()
        assert calls.counts == [times] * 2
        gradients = {name: p.grad for name, p in bound.network.named_parameters()}
        assert all(gradient is not None for gradient in gradients.values())
        results.append((out, gradients, generator.get_state()))
    (out, gradients, state), (expected, expected_gradients, expected_state) = results
    assert torch.equal(state, expected_state)
    assert_same(out.loss, expected.loss, "loss")
    assert out.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(out.metrics[name], value, name)
    for name, gradient in expected_gradients.items():
        assert_same(gradients[name], gradient, name)


# --- the sampler ---------------------------------------------------------------------


def _sample(
    model: Any, sampler: NemotronDiffusionSampler, prompt: Tensor, new: int, seed: int
) -> tuple[SamplerOutput, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    out = sampler.sample_bound(
        model,
        prompt_ids=prompt,
        seq_len=prompt.shape[1] + new,
        generator=generator,
    )
    return out, generator.get_state()


def test_a_network_without_the_cache_is_refused() -> None:
    """Under a rotary embedding that changes with the call, the network does
    not declare the cache, and the sampler with the cache refuses it."""
    given = weighted.nemotron()
    config = cast(NemotronLabsDiffusionConfig, copy.deepcopy(network_of(given).config))
    config.rope_parameters = {
        "rope_type": "dynamic",
        "rope_theta": 10000.0,
        "factor": 2.0,
        "llama_4_scaling_beta": 0.1,
        "original_max_position_embeddings": config.max_position_embeddings,
    }
    bound = given.method.bind(NemotronLabsDiffusionModel(config))
    sampler = NemotronDiffusionSampler(4, use_cache=True)
    with pytest.raises(IncompatibleComponentsError, match="prefix_cache") as error:
        sampler.check(cast(Any, bound))
    assert "NemotronLabsDiffusionModel" in str(error.value)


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
    """The sampler on the bound model and the reference of the routine
    on the same weights, one row and three blocks, with the same bias on both
    outputs and a generator of the same seed each. With the cache, the logits
    of the calls that both make are the same, bit for bit."""
    bound = routine.bound(dtype)
    prompt = torch.randint(
        3,
        routine.MASK,
        (1, prompt_length),
        generator=torch.Generator().manual_seed(seed),
    )
    theirs, mine = _Recording(rules), _Recording(rules)
    expected = routine.reference(
        network_of(bound),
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
    handle = routine.install(network_of(bound), mine)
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


def test_the_preset_sampler_runs() -> None:
    """With the defaults, one block of 32 on the tiny model: an EOS placed
    inside the block ends the row there, and the padding after it is the
    same id."""
    bound = routine.bound(torch.float32)
    prompt = inputs.tokens(1, 3, seed=60)
    eos = CARD["eos_token_id"]
    bias = Bias(
        (Rule(causal=False, position=3 + 20, token=eos),),
        suppressed=(eos, routine.MASK),
    )
    handle = routine.install(network_of(bound), bias)
    try:
        out, _ = _sample(bound, nemotron_diffusion_sampler(), prompt, 32, 61)
    finally:
        handle.remove()
    assert out.lengths is not None and out.lengths.tolist() == [24]
    assert out.tokens[0, 23:].tolist() == [eos] * 12
    assert not bool((out.tokens[0, 3:23] == eos).any())
