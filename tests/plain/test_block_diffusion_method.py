"""Block diffusion over the publisher-named LLaDA and Nemotron-Labs-Diffusion
networks: ``BlockDiffusionObjective`` (with Nemotron's causal clean stream and
autoregressive term too), ``BlockDiffusionSampler`` and the block likelihood
bound on a bound method reproduce the composed model, against two references:

- the composed model in the same process with the same weights under the
  mapped names, bit for bit: every field of the prediction for the two-stream
  input of the objective and for the block-by-block calls with and without the
  cache of the clean prefix, and what the cache holds; the loss, the metrics
  and the gradients, also with gradient checkpointing; the sampler's output,
  the generator afterwards and the lengths of the network's inputs, with and
  without the cache; the estimate of the likelihood bound. The two models
  share the prediction, the loss and the network's call, so a regression of
  that shared code does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``), cases
  ``llada_block*`` and ``nemotron_block*``, bit for bit, compared only where
  the environment is the recorded one (else skipped as not run). No recorded
  case enables gradient checkpointing; since it changes no value, the plain
  model with it is compared with the same recorded losses and gradients.

DLMKit's Transformer does not declare a time per position, so the objective
is refused over it when the model and the method are put together, composed or
bound.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import (
    llada_method,
    mdlm_method,
    nemotron_diffusion_method,
)
from dlmkit.evaluation import (
    LikelihoodBound,
    check_masked_bound,
    masked_diffusion_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import (
    block_diffusion_structure,
    two_stream_position_ids,
    two_stream_structure,
)
from dlmkit.models import (
    DiffusionLanguageModel,
    TransformerModel,
    bd3lm_config,
    llada_config,
)
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.registry import to_config
from dlmkit.samplers import BlockDiffusionSampler, StepSampler
from dlmkit.schedules import LogLinearInterpolatingSchedule, UniformTimeSampler
from dlmkit.types import DiffusionState
from tests.plain import test_llada_method as llada
from tests.plain import test_nemotron_method as nemotron
from tests.plain.baseline import cases, record
from tests.plain.test_llada_method import (
    _assert_same_caches,
    assert_same,
    assert_same_prediction,
)
from tests.plain.test_transformer_mdlm import _compare_with_baseline

pytestmark = pytest.mark.filterwarnings("error")

BLOCK = cases.BLOCK
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pairs: the composed model and the bound plain model ---------------------


def bd3lm_components() -> DiffusionMethod:
    """The components of ``bd3lm_config(block_size=4)`` outside a model:
    masked diffusion whose mask rate is the time, SUBS and the
    block-diffusion objective."""
    return mdlm_method(
        mask_token_id=cases.MASK,
        schedule=LogLinearInterpolatingSchedule(eps=0.0),
        objective=BlockDiffusionObjective(BLOCK),
    )


@dataclass(frozen=True)
class Family:
    """A composed model of block diffusion (by seed), the method that
    reproduces it, and the module of the tests of its network."""

    composed: Callable[[int], DiffusionLanguageModel]
    method: Callable[[], DiffusionMethod]
    tests: ModuleType


def _llada_preset(seed: int) -> DiffusionLanguageModel:
    model = DiffusionLanguageModel(
        llada_config(
            network=cases.llada_network(), objective=BlockDiffusionObjective(BLOCK)
        )
    )
    cases.randomize(model, seed)
    return model


FAMILIES = {
    "llada": Family(
        lambda seed: cases.block_model(cases.llada_network(), seed),
        bd3lm_components,
        llada,
    ),
    "llada_preset": Family(
        _llada_preset,
        lambda: llada_method(
            mask_token_id=cases.MASK, objective=BlockDiffusionObjective(BLOCK)
        ),
        llada,
    ),
    "nemotron": Family(
        lambda seed: cases.block_model(cases.nemotron_network(), seed),
        bd3lm_components,
        nemotron,
    ),
    "nemotron_causal": Family(
        cases.nemotron_causal_block,
        lambda: nemotron_diffusion_method(
            mask_token_id=cases.MASK,
            objective=BlockDiffusionObjective(
                BLOCK,
                UniformTimeSampler(eps=1e-3, low_discrepancy=False),
                clean_stream="causal",
                time_per="row",
                ar_weight=1.0,
                diffusion_weight=0.3,
            ),
        ),
        nemotron,
    ),
}
"""BD3-LM's components over each network, LLaDA's preset with the
block-diffusion objective, and Nemotron's preset with the objective of its
joint training (the clean stream causal token by token, a time per row and the
autoregressive term)."""
BOUNDED = [name for name in FAMILIES if name != "nemotron_causal"]


def pair(
    name: str, seed: int = 3, dtype: torch.dtype = torch.float32
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The composed model and the plain network with its weights, bound to
    the family's method, in one dtype and mode."""
    family = FAMILIES[name]
    composed = family.composed(seed).to(dtype)
    network = family.tests.bound_of(composed).network
    bound = family.method().bind(network).to(dtype)
    return composed, bound.train(composed.training)


def _refusal(call: Callable[[], Any]) -> str:
    with pytest.raises(IncompatibleComponentsError) as caught:
        call()
    return str(caught.value)


@pytest.mark.parametrize("name", list(FAMILIES))
def test_the_pair_has_the_same_components_and_a_plain_network(name: str) -> None:
    composed, bound = pair(name)
    for mine, theirs in (
        (bound.process, composed.process),
        (bound.parameterization, composed.parameterization),
        (bound.objective, composed.objective),
    ):
        assert mine is not theirs
        assert type(mine) is type(theirs)
        assert to_config(mine) == to_config(theirs)
    assert isinstance(bound.objective, BlockDiffusionObjective)
    causal = name == "nemotron_causal"
    assert bound.objective.clean_stream == ("causal" if causal else "block_causal")
    assert (bound.objective.ar_weight > 0) is causal
    assert type(bound.network) is not type(composed.network)
    assert type(bound.network).__name__ in (
        "LLaDAModelLM",
        "NemotronLabsDiffusionModel",
    )


# --- predictions -----------------------------------------------------------------


@pytest.mark.parametrize("clean_stream", ["block_causal", "causal"])
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_two_stream_prediction_is_the_composed_models(
    name: str, dtype: str, clean_stream: str
) -> None:
    """The input of the objective: the noisy tokens and then the clean ones,
    each half at the positions ``0 .. L - 1``, with padding, under the
    structure of each kind of clean stream."""
    composed, bound = pair(name, dtype=DTYPES[dtype])
    length = 12
    clean = cases.tokens(2, length, seed=60)
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[1, -3:] = False
    clean = clean.masked_fill(~valid, cases.PAD)
    noisy = torch.where(valid, cases.masked_state(clean, seed=61).x, clean)
    times = torch.tensor([[0.2, 0.5, 0.9], [0.7, 0.1, 0.4]])
    blocks = torch.arange(length)[None] // BLOCK
    state = DiffusionState(
        x=torch.cat([noisy, clean], dim=1),
        t=torch.cat(
            [times.repeat_interleave(BLOCK, dim=1), torch.zeros(2, length)], dim=1
        ),
        attention_mask=torch.cat([valid, valid], dim=1),
        attention_structure=(
            block_diffusion_structure(length, BLOCK)
            if clean_stream == "block_causal"
            else two_stream_structure(blocks, torch.arange(length)[None])
        ),
        position_ids=two_stream_position_ids(length),
    )
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), composed.eval().predict(state)
        )


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_block_by_block_predictions_are_the_composed_models(
    name: str, dtype: str
) -> None:
    composed, bound = pair(name, dtype=DTYPES[dtype])
    models = (composed.eval(), bound.eval())
    caches = (DynamicCache(), DynamicCache())
    with torch.no_grad():
        for state in cases.block_states(cases.tokens(2, 12, seed=62), BLOCK, seed=63):
            prefix = state.x.shape[1] - BLOCK
            expected, actual = (model.predict(state) for model in models)
            assert_same_prediction(actual, expected)
            expected, actual = (
                model.predict(state, cache=cache, commit_until=prefix)
                for model, cache in zip(models, caches, strict=True)
            )
            assert_same_prediction(actual, expected)
            assert caches[1].get_seq_length() == prefix
            _assert_same_caches(caches[1], caches[0])


# --- the loss, the metrics and the gradients --------------------------------------


def _gradients(name: str, bound: BoundMethod) -> dict[str, Tensor | None]:
    """The gradients of the plain network by the composed network's names."""
    port_name = FAMILIES[name].tests.port_name
    return {port_name(n): p.grad for n, p in bound.network.named_parameters()}


def _compare_losses(
    name: str, composed: DiffusionLanguageModel, bound: BoundMethod, index: int
) -> None:
    batch = cases.block_batches()[index]
    composed.train()
    bound.train()
    before = record.seeded(70).get_state()
    generators = (record.seeded(70), record.seeded(70))
    expected = composed(**batch, generator=generators[0])
    expected.loss.backward()
    actual = bound.method.loss(bound.model, batch, generator=generators[1])
    actual.loss.backward()
    states = [generator.get_state() for generator in generators]
    assert torch.equal(states[1], states[0]) and not torch.equal(states[0], before)
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None and actual.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    assert ("ar_loss" in expected.metrics) == (name == "nemotron_causal")
    for key, value in expected.metrics.items():
        assert_same(actual.metrics[key], value, key)
    mine = _gradients(name, bound)
    theirs = {n: p.grad for n, p in composed.network.named_parameters()}
    assert mine.keys() == theirs.keys()
    for key, gradient in theirs.items():
        assert gradient is not None, key
        assert_same(mine[key], gradient, key)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(FAMILIES))
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    name: str, dtype: str, index: int
) -> None:
    composed, bound = pair(name, dtype=DTYPES[dtype])
    _compare_losses(name, composed, bound, index)


def _inner_modules(name: str, bound: BoundMethod) -> list[nn.Module]:
    """A module inside each checkpointed layer whose output the backward
    pass needs, so that a recomputed layer calls it a second time."""
    if FAMILIES[name].tests is llada:
        return [cast(Any, block).ff_norm for block in llada._blocks(bound)]
    layers = nemotron.plain_of(bound).encoder.layers
    return [cast(Any, layer).post_attention_layernorm for layer in layers]


@pytest.mark.parametrize("name", list(FAMILIES))
def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients(
    name: str,
) -> None:
    """With it every layer runs twice in a loss and its backward, once
    without it; the loss and the gradients are those of the composed model
    with it and of the plain model without it."""
    composed, bound = pair(name)
    _, unchanged = pair(name)
    cast(Any, composed).activation_checkpointing_enable()
    cast(Any, bound.network).activation_checkpointing_enable()
    counters = [
        nemotron._Calls(_inner_modules(name, model)) for model in (bound, unchanged)
    ]
    _compare_losses(name, composed, bound, index=0)
    unchanged.train()
    batch = cases.block_batches()[0]
    loss = unchanged(**batch, generator=record.seeded(70)).loss
    loss.backward()
    for counter in counters:
        counter.remove()
    assert [counter.counts for counter in counters] == [[2, 2], [1, 1]]
    assert_same(bound(**batch, generator=record.seeded(70)).loss, loss, "loss")
    with_checkpointing = _gradients(name, bound)
    for key, gradient in _gradients(name, unchanged).items():
        assert_same(with_checkpointing[key], gradient, key)


# --- the sampler ------------------------------------------------------------------

SAMPLER_CALLS: dict[str, dict[str, Any]] = {
    "unconditional": {"batch_size": 2, "seq_len": 16},
    # The prompt ends inside a block.
    "prompted": {"prompt_ids": cases.tokens(2, 6, seed=64), "seq_len": 16},
}


def _sample(
    sampler: BlockDiffusionSampler, model: Any, call: str, step: bool = False
) -> tuple[Any, Tensor, list[int]]:
    """The output, the generator afterwards and the number of positions that
    each call gave the network."""
    lengths: list[int] = []
    handle = model.network.register_forward_pre_hook(
        lambda module, args, kwargs: lengths.append(kwargs["input_ids"].shape[1]),
        with_kwargs=True,
    )
    sample = StepSampler(sampler.scheduler(model)).sample if step else sampler.sample
    generator = record.seeded(65)
    try:
        out = sample(model, generator=generator, **SAMPLER_CALLS[call])
    finally:
        handle.remove()
    return out, generator.get_state(), lengths


def _assert_same_samples(actual: Any, expected: Any) -> None:
    (mine, my_state, my_lengths), (theirs, their_state, their_lengths) = (
        actual,
        expected,
    )
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert_same(mine.num_masked, theirs.num_masked, "num_masked")
    assert mine.nfe == theirs.nfe
    assert torch.equal(my_state, their_state)
    assert my_lengths == their_lengths


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", list(cases.block_samplers()))
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_sampler_gives_the_composed_models_samples(
    name: str, label: str, call: str
) -> None:
    """Each way to reveal a block, without and with the cache. With the
    cache the network is not given the kept prefix again, on both models."""
    composed, bound = pair(name)
    sampler = cases.block_samplers()[label]
    expected = _sample(sampler, composed, call)
    actual = _sample(sampler, bound, call)
    _assert_same_samples(actual, expected)
    assert expected[2]
    assert (expected[2][-1] == 16) is not sampler.use_cache


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", ["first_hitting", "ancestral"])
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_step_form_gives_the_same_samples(name: str, label: str, call: str) -> None:
    """The step form exists without the cache only."""
    composed, bound = pair(name)
    sampler = cases.block_samplers()[label]
    actual = _sample(sampler, bound, call, step=True)
    _assert_same_samples(actual, _sample(sampler, composed, call, step=True))
    _assert_same_samples(actual, _sample(sampler, bound, call))


@pytest.mark.parametrize("name", ["llada_preset", "nemotron_causal"])
def test_the_sampler_refuses_the_softmax_presets_alike(name: str) -> None:
    """The sampler counts every drawn token as revealed; the softmax of the
    two presets can give the mask token, so both models are refused."""
    composed, bound = pair(name)
    messages = {
        _refusal(lambda m=model: BlockDiffusionSampler(BLOCK).check(m))
        for model in (composed, bound)
    }
    (message,) = messages
    assert "zero_mask_probability" in message


# --- the likelihood bound ---------------------------------------------------------


def _likelihood(model: Any, seed: int) -> tuple[LikelihoodBound, Tensor]:
    ids, valid, target = cases.bound_batch()
    generator = record.seeded(seed)
    bound = masked_diffusion_nelbo(
        model,
        ids,
        valid,
        target_mask=target,
        num_time_samples=3,
        num_replicates=2,
        generator=generator,
        block_size=BLOCK,
    )
    return bound, generator.get_state()


LIKELIHOOD_TENSORS = (
    "replicates",
    "sequence_nll",
    "per_sequence",
    "tokens_per_sequence",
)


@pytest.mark.parametrize("name", BOUNDED)
def test_the_likelihood_bound_is_the_composed_models(name: str) -> None:
    composed, bound = pair(name)
    expected, expected_state = _likelihood(composed, seed=66)
    actual, actual_state = _likelihood(bound, seed=66)
    assert actual.to_dict() == expected.to_dict()
    assert expected.block_size == BLOCK
    for key in LIKELIHOOD_TENSORS:
        assert_same(getattr(actual, key), getattr(expected, key), key)
    assert torch.equal(actual_state, expected_state)


def test_the_likelihood_bound_refuses_the_causal_clean_stream_alike() -> None:
    """The bound predicts with a block-causal prefix, so it refuses a model
    trained with a causal one, before the generator is used and before the
    network runs."""
    composed, bound = pair("nemotron_causal")
    calls = nemotron._Calls([bound.network, composed.network])
    ids, valid, target = cases.bound_batch()
    messages = set()
    for model in (composed, bound):
        messages.add(_refusal(lambda m=model: check_masked_bound(m, block_size=BLOCK)))
        generator = record.seeded(67)
        messages.add(
            _refusal(
                lambda m=model, g=generator: masked_diffusion_nelbo(
                    m,
                    ids,
                    valid,
                    target_mask=target,
                    num_time_samples=1,
                    num_replicates=2,
                    generator=g,
                    block_size=BLOCK,
                )
            )
        )
        assert torch.equal(generator.get_state(), record.seeded(67).get_state())
    calls.remove()
    assert calls.counts == [0, 0]
    (message,) = messages
    assert "clean_stream='causal'" in message


# --- the Transformer: refused when the parts are put together ----------------------


def test_the_objective_is_refused_over_the_transformer_composed_and_bound() -> None:
    """The objective needs a time per position, which the Transformer does
    not declare: building the composed model, replacing the objective of one,
    binding the method and the method's loss are refused with one message."""
    network = cases.transformer_network()
    config = bd3lm_config(block_size=BLOCK, network=network)
    composed = cases.transformer_mdlm()
    plain = TransformerModel(network)
    calls = nemotron._Calls([plain])
    method = bd3lm_components()
    messages = {
        _refusal(lambda: DiffusionLanguageModel(config)),
        _refusal(lambda: composed.swap(objective=BlockDiffusionObjective(BLOCK))),
        _refusal(lambda: method.bind(plain)),
        _refusal(lambda: method.loss(plain, cases.block_batches()[0])),
    }
    calls.remove()
    assert calls.counts == [0]
    (message,) = messages
    assert "BlockDiffusionObjective" in message
    assert "positionwise_time" in message
    assert "TransformerModel" in message


# --- the baseline recorded at the pinned commit -----------------------------------


def _add_plain_training(
    outputs: record.Outputs, name: str, bound: BoundMethod, seed: int
) -> None:
    """``record.add_training`` of the block batches with the bound object;
    the gradients are named as the composed model's (``network.`` and the
    port's name)."""
    bound.train()
    for index, batch in enumerate(cases.block_batches()):
        bound.zero_grad(set_to_none=True)
        output = bound(**batch, generator=record.seeded(seed + index))
        outputs.add(
            f"train/{index}/output", {"loss": output.loss, "metrics": output.metrics}
        )
        output.loss.backward()
        gradients = _gradients(name, bound)
        for key, gradient in gradients.items():
            if gradient is not None:
                outputs.tensors[f"train/{index}/grad/network.{key}"] = gradient.clone()
        outputs.values[f"train/{index}/without_gradient"] = [
            f"network.{key}" for key, gradient in gradients.items() if gradient is None
        ]


RECORDED_SEEDS = {"llada": (13, 14), "nemotron": (15, 16), "nemotron_causal": (17, 0)}
"""By family, the seeds of the recorded weights: of the predictions and the
losses, and of the samples and the bound (the causal clean stream has none)."""


@pytest.mark.recorded_environment
@pytest.mark.parametrize("checkpointing", [False, True], ids=["direct", "checkpointed"])
@pytest.mark.parametrize("name", list(RECORDED_SEEDS))
def test_the_bound_predictions_losses_and_gradients_match_the_baseline(
    name: str, checkpointing: bool
) -> None:
    # The procedures of record._block and record.nemotron_block_causal, with
    # the bound object. The records were made without gradient checkpointing;
    # enabled for the losses here, it must give the same values.
    causal = name == "nemotron_causal"
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(name, seed=RECORDED_SEEDS[name][0])
        if not causal:
            bound.eval()
            with torch.no_grad():
                record.add_block_predictions(outputs, cast(Any, bound), seed=200)
        if checkpointing:
            cast(Any, bound.network).activation_checkpointing_enable()
        _add_plain_training(outputs, name, bound, seed=206 if causal else 202)
    case = "nemotron_block_causal" if causal else f"{name}_block"
    _compare_with_baseline(case, record.finish(outputs))


@pytest.mark.recorded_environment
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_bound_samples_match_the_baseline(name: str) -> None:
    # The procedure of record._block_samples, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(name, seed=RECORDED_SEEDS[name][1])
        samplers: dict[str, Any] = dict(cases.block_samplers())
        prompt = cases.tokens(2, 6, seed=204)
        record.add_canvas_samples(
            outputs, cast(Any, bound), samplers, prompt, seq_len=16, seed=210
        )
    _compare_with_baseline(f"{name}_block_sampler", record.finish(outputs))


@pytest.mark.recorded_environment
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_bound_likelihood_matches_the_baseline(name: str) -> None:
    # The procedure of record._block_bound, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(name, seed=RECORDED_SEEDS[name][1])
        likelihood, _ = _likelihood(bound, seed=220)
    outputs.values["bound"] = likelihood.to_dict()
    for key in LIKELIHOOD_TENSORS:
        outputs.tensors[key] = getattr(likelihood, key)
    _compare_with_baseline(f"{name}_block_bound", record.finish(outputs))
