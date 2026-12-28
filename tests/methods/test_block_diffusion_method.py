"""Block diffusion over the publisher-named LLaDA and Nemotron-Labs-Diffusion
networks: ``BlockDiffusionObjective`` (with Nemotron's causal clean stream and
autoregressive term too), ``BlockDiffusionSampler`` and the block likelihood
bound on a bound method.

``tests/baseline/test_weighted_baseline.py`` compares the block-by-block
predictions with and without the cache and what the cache holds, the loss, the
metrics and the gradients (with gradient checkpointing too, which changes no
value), the samples and the bound with the recorded baseline, cases
``llada_block*`` and ``nemotron_block*``. Here each result is compared with
another way to compute the same thing: the two-stream prediction with that of
the clean prefix and the block, the cached call with the uncached one, the loss,
the metrics and the gradients in float32 and bfloat16 with those in float64, and
with gradient checkpointing with those without it, the bound in float32 with
that in float64, and the sampler's step form with its loop form and the cached
sampler with the uncached one. These tell two paths apart; a mistake that both
share is for the records to find.

DLMKit's Transformer does not declare a time per position, so the objective
is refused over it when the model and the method are put together.
"""

from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache

from dlmkit.evaluation import (
    LikelihoodBound,
    check_masked_bound,
    masked_diffusion_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import (
    block_causal_structure,
    block_diffusion_structure,
    two_stream_position_ids,
    two_stream_structure,
)
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import llada_method
from dlmkit.models import TransformerModel
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.registry import to_config
from dlmkit.samplers import BlockDiffusionSampler, StepSampler
from dlmkit.types import DiffusionState
from tests.baseline import inputs, procedures, weighted
from tests.methods import test_llada_method as llada
from tests.methods import test_nemotron_method as nemotron
from tests.support.comparisons import assert_same, layer_tensors
from tests.support.precision import (
    assert_bound_as_in_float64,
    assert_trains_as_in_float64,
)

pytestmark = pytest.mark.filterwarnings("error")

BLOCK = inputs.BLOCK
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the models -------------------------------------------------------------------


def _llada_preset(seed: int) -> BoundMethod:
    objective = BlockDiffusionObjective(BLOCK)
    method = llada_method(mask_token_id=inputs.MASK, objective=objective)
    return method.bind(weighted.block_model("llada", seed).network)


FAMILIES: dict[str, Callable[[int], BoundMethod]] = {
    "llada": lambda seed: weighted.block_model("llada", seed),
    "llada_preset": _llada_preset,
    "nemotron": lambda seed: weighted.block_model("nemotron", seed),
    "nemotron_causal": weighted.nemotron_causal_block,
}
"""BD3-LM's components over each network, LLaDA's preset with the
block-diffusion objective, and Nemotron's preset with the objective of its
joint training (the clean stream causal token by token, a time per row and the
autoregressive term)."""


def bound_model(
    name: str, seed: int = 3, dtype: torch.dtype = torch.float32
) -> BoundMethod:
    return FAMILIES[name](seed).to(dtype)


def _refusal(call: Callable[[], Any]) -> str:
    with pytest.raises(IncompatibleComponentsError) as caught:
        call()
    return str(caught.value)


@pytest.mark.parametrize("name", list(FAMILIES))
def test_the_components(name: str) -> None:
    bound = bound_model(name)
    causal = name == "nemotron_causal"
    preset = name in ("llada_preset", "nemotron_causal")
    assert to_config(bound.process) == {
        "type": "masked",
        "schedule": {"type": "log_linear", "eps": 0.0},
        "mask_token_id": inputs.MASK,
    }
    assert to_config(bound.parameterization) == {
        "type": "softmax" if preset else "subs"
    }
    stratified = not causal
    expected: dict[str, Any] = {
        "type": "block_diffusion",
        "block_size": BLOCK,
        "time_sampler": {
            "type": "uniform",
            "eps": 1e-3,
            "low_discrepancy": stratified,
            "independent_strata": stratified,
        },
        "resample": False,
    }
    if causal:
        expected |= {
            "clean_stream": "causal",
            "time_per": "row",
            "ar_weight": 1.0,
            "diffusion_weight": 0.3,
        }
    assert to_config(bound.objective) == expected
    assert type(bound.network).__name__ == (
        "LLaDAModelLM" if name.startswith("llada") else "NemotronLabsDiffusionModel"
    )


# --- predictions -----------------------------------------------------------------


TOLERANCES: dict[str, dict[str, Any]] = {
    "float64": {"rtol": 1e-10, "atol": 1e-10},
    "float32": {"rtol": 1e-5, "atol": 1e-5},
    "bfloat16": {"rtol": 0.02, "atol": 0.02},
}
"""Of two ways to compute one prediction, whose sums differ in their order."""


def _outputs(bound: BoundMethod, state: DiffusionState) -> dict[str, Tensor]:
    """The prediction, and the network's logits that it is read from."""
    seen: list[Tensor] = []
    handle = bound.network.register_forward_hook(
        lambda module, args, output: seen.append(output.logits)
    )
    with torch.no_grad():
        log_probs = bound.predict(state).log_probs
    handle.remove()
    (logits,) = seen
    assert log_probs is not None
    return {"log_probs": log_probs, "logits": logits}


@pytest.mark.parametrize("clean_stream", ["block_causal", "causal"])
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_two_stream_prediction_is_that_of_each_block_after_its_clean_prefix(
    name: str, dtype: str, clean_stream: str
) -> None:
    """The input of the objective: the noisy tokens and then the clean ones,
    each half at the positions ``0 .. L - 1``, with padding, under the
    structure of each kind of clean stream. A noisy block sees itself and the
    clean blocks before it, so it is predicted as in the sequence of these
    alone; the clean stream is predicted as that sequence by itself. The network's
    logits are compared too: the prediction at a token that is not the mask does
    not depend on them. The padded positions are not compared."""
    bound = bound_model(name, dtype=DTYPES[dtype]).eval()
    length = 12
    clean = inputs.tokens(2, length, seed=60)
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[1, -3:] = False
    clean = clean.masked_fill(~valid, inputs.PAD)
    noisy = torch.where(valid, inputs.masked_state(clean, seed=61).x, clean)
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
    prefixes = (
        block_causal_structure(length, BLOCK)
        if clean_stream == "block_causal"
        else torch.ones(1, 1, length, length, dtype=torch.bool).tril()
    )
    whole = _outputs(bound, state)
    # The clean stream sees itself only.
    alone = _outputs(
        bound,
        DiffusionState(
            x=clean,
            t=torch.zeros(2, length),
            attention_mask=valid,
            attention_structure=prefixes,
            position_ids=torch.arange(length)[None],
        ),
    )
    for field, value in alone.items():
        torch.testing.assert_close(
            whole[field][:, length:][valid], value[valid], **TOLERANCES[dtype]
        )
    for block, start in enumerate(range(0, length, BLOCK)):
        end = start + BLOCK
        structure = prefixes[..., :end, :end].clone()
        structure[..., start:, :] = True
        t = torch.zeros(2, end)
        t[:, start:] = times[:, block : block + 1]
        single = _outputs(
            bound,
            DiffusionState(
                x=torch.cat([clean[:, :start], noisy[:, start:end]], dim=1),
                t=t,
                attention_mask=valid[:, :end],
                attention_structure=structure,
                position_ids=torch.arange(end)[None],
            ),
        )
        scored = valid[:, start:end]
        assert bool(scored.any())
        for field, value in single.items():
            torch.testing.assert_close(
                whole[field][:, start:end][scored],
                value[:, start:][scored],
                **TOLERANCES[dtype],
            )


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_block_by_block_predictions_with_the_cache_are_those_without_it(
    name: str, dtype: str
) -> None:
    """A call with the cache returns the positions that it computes, which are
    those after what it held, and leaves the keys and values that one call
    writes for the whole prefix."""
    bound = bound_model(name, dtype=DTYPES[dtype]).eval()
    cache = DynamicCache()
    with torch.no_grad():
        for state in inputs.block_states(inputs.tokens(2, 12, seed=62), BLOCK, seed=63):
            prefix = state.x.shape[1] - BLOCK
            held = cache.get_seq_length()
            uncached = bound.predict(state).log_probs
            cached = bound.predict(state, cache=cache, commit_until=prefix).log_probs
            assert uncached is not None and cached is not None
            assert cached.shape[1] == state.x.shape[1] - held
            torch.testing.assert_close(cached, uncached[:, held:], **TOLERANCES[dtype])
            assert cache.get_seq_length() == prefix
            whole = DynamicCache()
            bound.predict(state, cache=whole, commit_until=prefix)
            for mine, theirs in zip(
                layer_tensors(cache), layer_tensors(whole), strict=True
            ):
                torch.testing.assert_close(mine, theirs, **TOLERANCES[dtype])
    assert len(layer_tensors(cache)) == 2


# --- the loss, the metrics and the gradients --------------------------------------


def _train(bound: BoundMethod, index: int) -> tuple[Any, dict[str, Tensor | None]]:
    generator = procedures.seeded(70)
    before = generator.get_state()
    bound.train()
    output = bound(**inputs.block_batches()[index], generator=generator)
    output.loss.backward()
    assert not torch.equal(generator.get_state(), before)
    return output, {name: p.grad for name, p in bound.network.named_parameters()}


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("name", list(FAMILIES))
def test_the_loss_metrics_and_gradients_are_those_in_float64(
    name: str, dtype: str, index: int
) -> None:
    values, gradients = assert_trains_as_in_float64(
        lambda each: bound_model(name, dtype=each),
        DTYPES[dtype],
        inputs.block_batches()[index],
        seed=70,
    )
    assert ("ar_loss" in values) == (name == "nemotron_causal")
    assert all(gradient is not None for gradient in gradients.values())


def _inner_modules(name: str, bound: BoundMethod) -> list[nn.Module]:
    """A module inside each checkpointed layer whose output the backward
    pass needs, so that a recomputed layer calls it a second time."""
    if name.startswith("llada"):
        return [cast(Any, block).ff_norm for block in llada._blocks(bound)]
    layers = nemotron.network_of(bound).encoder.layers
    return [cast(Any, layer).post_attention_layernorm for layer in layers]


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("name", list(FAMILIES))
def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients(
    name: str, index: int
) -> None:
    """With it every layer runs twice in a loss and its backward, once
    without it; the loss, the metrics and the gradients are those without
    it."""
    checkpointed, unchanged = bound_model(name), bound_model(name)
    cast(Any, checkpointed.network).activation_checkpointing_enable()
    results = []
    for bound, times in ((checkpointed, 2), (unchanged, 1)):
        counter = nemotron._Calls(_inner_modules(name, bound))
        results.append(_train(bound, index))
        counter.remove()
        assert counter.counts == [times] * 2
    (output, gradients), (expected, expected_gradients) = results
    assert_same(output.loss, expected.loss, "loss")
    assert output.metrics.keys() == expected.metrics.keys()
    for key, value in expected.metrics.items():
        assert_same(output.metrics[key], value, key)
    for key, gradient in expected_gradients.items():
        assert gradient is not None, key
        assert_same(gradients[key], gradient, key)


# --- the sampler ------------------------------------------------------------------

SAMPLER_CALLS: dict[str, dict[str, Any]] = {
    "unconditional": {"batch_size": 2, "seq_len": 16},
    # The prompt ends inside a block.
    "prompted": {"prompt_ids": inputs.tokens(2, 6, seed=64), "seq_len": 16},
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
    sample = (
        StepSampler(sampler.scheduler_bound(model)).sample_bound
        if step
        else sampler.sample_bound
    )
    generator = procedures.seeded(65)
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", ["first_hitting", "ancestral"])
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_sampler_with_the_cache_gives_the_samples_without_it(
    name: str, label: str, call: str, dtype: torch.dtype
) -> None:
    """The two predictions differ by rounding, too little to change a draw
    here. With the cache the network is not given the kept prefix again."""
    bound = bound_model(name, dtype=dtype)
    (plain, plain_state, plain_lengths), (cached, cached_state, cached_lengths) = (
        _sample(inputs.block_samplers()[label + suffix], bound, call)
        for suffix in ("", "/cached")
    )
    assert cached.keys() == plain.keys()
    assert_same(cached.tokens, plain.tokens, "tokens")
    assert_same(cached.num_masked, plain.num_masked, "num_masked")
    assert cached.nfe == plain.nfe
    assert torch.equal(cached_state, plain_state)
    assert plain_lengths[-1] == 16 and cached_lengths[-1] == BLOCK


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", ["first_hitting", "ancestral"])
@pytest.mark.parametrize("name", ["llada", "nemotron"])
def test_the_step_form_gives_the_same_samples(name: str, label: str, call: str) -> None:
    """The step form exists without the cache only."""
    bound = bound_model(name)
    sampler = inputs.block_samplers()[label]
    actual = _sample(sampler, bound, call, step=True)
    _assert_same_samples(actual, _sample(sampler, bound, call))


@pytest.mark.parametrize("name", ["llada_preset", "nemotron_causal"])
def test_the_sampler_refuses_the_softmax_presets(name: str) -> None:
    """The sampler counts every drawn token as revealed; the softmax of the
    two presets can give the mask token."""
    bound = bound_model(name)
    message = _refusal(lambda: BlockDiffusionSampler(BLOCK).check(bound))
    assert "zero_mask_probability" in message


# --- the likelihood bound ---------------------------------------------------------


def _likelihood(model: Any, seed: int) -> tuple[LikelihoodBound, Tensor]:
    ids, valid, target = inputs.bound_batch()
    generator = procedures.seeded(seed)
    bound = masked_diffusion_nelbo(
        model.model,
        ids,
        valid,
        method=model.method,
        target_mask=target,
        num_time_samples=3,
        num_replicates=2,
        generator=generator,
        block_size=BLOCK,
    )
    return bound, generator.get_state()


@pytest.mark.parametrize("name", ["llada", "llada_preset", "nemotron"])
def test_the_likelihood_bound_scores_whole_blocks_in_every_dtype(name: str) -> None:
    """The estimate in float32 is that in float64 with the same draws, and
    counts the scored positions."""
    (found, state), (exact, exact_state) = (
        _likelihood(bound_model(name, dtype=dtype), seed=66)
        for dtype in (torch.float32, torch.float64)
    )
    assert found.block_size == exact.block_size == BLOCK
    assert torch.equal(state, exact_state)
    _, _, target = inputs.bound_batch()
    assert found.tokens_per_sequence.tolist() == target.sum(1).tolist()
    assert_bound_as_in_float64(found, exact)


def test_the_likelihood_bound_refuses_the_causal_clean_stream() -> None:
    """The bound predicts with a block-causal prefix, so it refuses a model
    trained with a causal one, before the generator is used and before the
    network runs."""
    bound = bound_model("nemotron_causal")
    calls = nemotron._Calls([bound.network])
    ids, valid, target = inputs.bound_batch()
    generator = procedures.seeded(67)
    messages = {
        _refusal(
            lambda: check_masked_bound(
                bound.model, method=bound.method, block_size=BLOCK
            )
        ),
        _refusal(
            lambda: masked_diffusion_nelbo(
                bound.model,
                ids,
                valid,
                method=bound.method,
                target_mask=target,
                num_time_samples=1,
                num_replicates=2,
                generator=generator,
                block_size=BLOCK,
            )
        ),
    }
    assert torch.equal(generator.get_state(), procedures.seeded(67).get_state())
    calls.remove()
    assert calls.counts == [0]
    (message,) = messages
    assert "clean_stream='causal'" in message


# --- the Transformer: refused when the parts are put together ----------------------


def test_the_objective_is_refused_over_the_transformer() -> None:
    """The objective needs a time per position, which the Transformer does
    not declare: binding the method, binding another method with the objective
    swapped in, and the method's loss are refused with one message."""
    network = TransformerModel(inputs.transformer_network())
    calls = nemotron._Calls([network])
    method = bound_model("llada").method
    mdlm = weighted.transformer_mdlm().method
    swapped = mdlm.swap(objective=BlockDiffusionObjective(BLOCK))
    messages = {
        _refusal(lambda: swapped.bind(network)),
        _refusal(lambda: method.bind(network)),
        _refusal(lambda: method.loss(network, inputs.block_batches()[0])),
    }
    calls.remove()
    assert calls.counts == [0]
    (message,) = messages
    assert "BlockDiffusionObjective" in message
    assert "positionwise_time" in message
    assert "TransformerModel" in message
