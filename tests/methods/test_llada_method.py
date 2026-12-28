"""LLaDA through ``llada_method`` and ``llada_sampler`` bound to the
publisher-named ``LLaDAModelLM``: the components of the presets, what the
network declares and the samplers' checks read, the exact attention kernel's
option, gradient checkpointing, and ``LLaDASampler`` in its two forms, also
against the samples recorded before LLaDA's confidence threshold existed
(``SAMPLES`` of ``tests/samplers/test_llada_recorded.py``), exactly: they are
integers.

The values are compared elsewhere: the prediction, with and without the cache
of a clean prefix, the loss, the gradients and the samples (in both forms) with
the recorded baseline in ``tests/baseline/test_weighted_baseline.py`` (cases
``llada``, ``llada_sampler`` and ``llada_sampler_more``), and the cached
predictions with the uncached ones in
``tests/models/test_prefix_cache_llada.py``.

Beside the records, the predictions, the losses, the metrics and the gradients
are compared with those of the same model in float64,
which is no reference for their values.
"""

import copy
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers.cache_utils import DynamicLayer

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import llada_method, llada_sampler
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.llada.modeling_llada import LLaDABlock, LLaDAModelLM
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
from dlmkit.types import DiffusionState
from tests.baseline import inputs, weighted
from tests.samplers import test_published_samplers as published_samplers
from tests.samplers.test_llada_recorded import SAMPLES
from tests.support.comparisons import assert_same, assert_same_samples
from tests.support.precision import (
    assert_predicts_alike,
    assert_trains_as_in_float64,
)
from tests.support.states import llada_states as states

pytestmark = pytest.mark.filterwarnings("error")


def network_of(bound: BoundMethod) -> LLaDAModelLM:
    network = bound.network
    assert isinstance(network, LLaDAModelLM)
    return network


def test_the_presets_components() -> None:
    bound = llada_method(mask_token_id=inputs.MASK).bind(weighted.llada().model)
    assert isinstance(bound.process, MaskedDiffusion)
    assert isinstance(bound.process.schedule, LogLinearInterpolatingSchedule)
    assert bound.process.schedule.eps == 0.0
    assert bound.process.mask_token_id == inputs.MASK
    assert isinstance(bound.parameterization, SoftmaxParameterization)
    assert isinstance(bound.objective, MDLMObjective)
    time_sampler = bound.objective.time_sampler
    assert isinstance(time_sampler, UniformTimeSampler)
    assert vars(time_sampler) == {
        "eps": 1e-3,
        "low_discrepancy": False,
        "independent_strata": False,
        "permute_strata": False,
    }
    # The routine's defaults, which the baseline's sampler states.
    assert to_config(llada_sampler()) == {
        "type": "llada",
        "num_steps": 128,
        "block_length": None,
        "temperature": 0.0,
        "remasking": "low_confidence",
        "cfg_scale": 0.0,
    }
    assert to_config(inputs.more_llada_samplers()["default"]) == to_config(
        llada_sampler()
    )


# --- the declarations the samplers and the prediction read ----------------------


def test_the_declarations() -> None:
    network = network_of(weighted.llada())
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


SAMPLER_CHECKS: dict[str, tuple[Callable[[], Sampler], dict[str, Any], str | None]] = {
    "llada": (lambda: LLaDASampler(num_steps=4, block_length=4), {}, None),
    "above_the_positions": (
        lambda: LLaDASampler(num_steps=1, block_length=161),
        {"batch_size": 1, "seq_len": 161},
        "seq_len 161 is above the 160 positions the model's network takes "
        "(max_position_embeddings)",
    ),
    "prompt_outside_the_vocabulary": (
        lambda: LLaDASampler(num_steps=4, block_length=4),
        {"prompt_ids": torch.tensor([[3, inputs.VOCAB]]), "seq_len": 6},
        "the prompt holds a token outside the network's vocabulary [0, 32)",
    ),
    "prompt_with_the_mask_token": (
        lambda: LLaDASampler(num_steps=4, block_length=4),
        {"prompt_ids": torch.tensor([[3, inputs.MASK]]), "seq_len": 6},
        "the prompt holds the mask token 31 at a fixed position; fixed positions "
        "hold clean tokens",
    ),
}


@pytest.mark.parametrize("name", list(SAMPLER_CHECKS))
def test_the_samplers_checks_read_the_declarations(name: str) -> None:
    """The checks a sampler makes when sampling starts read the network's
    capabilities, ``config.max_position_embeddings`` and ``vocab_size``."""
    bound = weighted.llada()
    build, given, refusal = SAMPLER_CHECKS[name]
    options: dict[str, Any] = {"batch_size": 1, "seq_len": 8, **given}
    if "prompt_ids" in options:
        options.pop("batch_size")

    def sample() -> Any:
        generator = torch.Generator().manual_seed(0)
        return build().sample_bound(bound, generator=generator, **options)

    if refusal is None:
        sample()
        return
    with pytest.raises(ValueError) as caught:
        sample()
    assert str(caught.value) == refusal


def test_the_cached_block_sampler_reads_the_cache_declaration() -> None:
    """``BlockDiffusionSampler(use_cache=True)`` requires ``"prefix_cache"``
    of the network: the model declares it and passes; a subclass that
    declares the other capabilities but not the cache is refused."""
    bound = weighted.llada()
    swapped = bound.method.swap(
        objective=BlockDiffusionObjective(4), parameterization=SUBSParameterization()
    )
    sampler = BlockDiffusionSampler(4, use_cache=True)
    sampler.check(swapped.bind(bound.model))

    class Uncached(LLaDAModelLM):
        capabilities = ("attention_structure", "position_ids", "positionwise_time")

    uncached = swapped.bind(Uncached(cast(LLaDAConfig, bound.network.config)))
    with pytest.raises(IncompatibleComponentsError, match="prefix_cache"):
        sampler.check(uncached)


# --- the precisions ----------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("name", list(states()))
def test_the_prediction_is_that_in_float64(name: str, dtype: torch.dtype) -> None:
    bound, exact = weighted.llada().to(dtype), weighted.llada().double()
    assert_predicts_alike(bound, exact, states()[name])


@pytest.mark.parametrize("index", [0, 1])
def test_the_loss_metrics_and_gradients_are_those_in_float64(index: int) -> None:
    _, gradients = assert_trains_as_in_float64(
        lambda dtype: weighted.llada().to(dtype),
        torch.float32,
        inputs.batches()[index],
        seed=12,
    )
    assert all(gradient is not None for gradient in gradients.values())


# --- the attention kernel ----------------------------------------------------------


@pytest.mark.parametrize("exact", [True, False], ids=["exact_kernel", "any_kernel"])
@pytest.mark.parametrize("name", ["plain", "padded", "structure"])
def test_the_exact_attention_kernel_option_restores_the_backends(
    name: str, exact: bool
) -> None:
    """With the option on, each attention call restricts torch's backends and
    restores them afterwards; the option's two values give the same prediction
    to ``assert_close``'s defaults."""
    given = weighted.llada().eval()
    config = copy.deepcopy(network_of(given).config)
    config.exact_attention_kernel = exact
    network = LLaDAModelLM(config)
    network.load_state_dict(given.network.state_dict())
    bound = given.method.bind(network).eval()
    blocks = [m for m in network.modules() if isinstance(m, LLaDABlock)]
    assert len(blocks) == config.n_layers
    assert all((block.backends is None) is not exact for block in blocks)

    def flags() -> tuple[bool, bool, bool]:
        return (
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(),
        )

    before = flags()
    state = states()[name]
    with torch.no_grad():
        actual, expected = bound.predict(state), given.predict(state)
    assert actual.log_probs is not None and expected.log_probs is not None
    torch.testing.assert_close(actual.log_probs, expected.log_probs)
    assert flags() == before


# --- the loss and the gradients -----------------------------------------------------


def test_the_loss_through_the_method_is_the_bound_objects() -> None:
    bound = weighted.llada()
    batch = inputs.batches()[0]
    expected = bound(**batch, generator=torch.Generator().manual_seed(3))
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


def _blocks(bound: BoundMethod) -> list[LLaDABlock]:
    return [m for m in bound.network.modules() if isinstance(m, LLaDABlock)]


@pytest.mark.parametrize("index", [0, 1])
def test_gradient_checkpointing_recomputes_and_gives_the_same_gradients(
    index: int,
) -> None:
    """Enabled as the current tests enable it, without a warning: (a) every
    block checkpoints; (b) in one loss and its backward, the feed-forward
    normalisation inside each block runs once without checkpointing and
    twice with it, so the block is recomputed; (c) the loss and the gradients
    are those without checkpointing.

    The count is taken on a module inside the block: the block checkpoints
    its ``forward``, not its ``__call__``, so the block's own hooks stay
    outside the checkpoint and run once either way. The normalisation's
    output is saved for the backward of the projections after it, so the
    recomputation reaches it."""
    checkpointed, unchanged = weighted.llada(), weighted.llada()
    network_of(checkpointed).activation_checkpointing_enable()
    assert len(_blocks(checkpointed)) == network_of(checkpointed).config.n_layers
    assert all(b.gradient_checkpointing is True for b in _blocks(checkpointed))
    assert not any(b.gradient_checkpointing for b in _blocks(unchanged))
    results = []
    for bound, times in ((checkpointed, 2), (unchanged, 1)):
        calls = _Calls([block.ff_norm for block in _blocks(bound)])
        generator = torch.Generator().manual_seed(24)
        out = bound.train()(**inputs.batches()[index], generator=generator)
        out.loss.backward()
        calls.remove()
        assert calls.counts == [times] * len(_blocks(bound))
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


# --- the sampler -----------------------------------------------------------------


def _sample(
    form: str, sampler: Sampler, model: Any, seed: int, **options: Any
) -> tuple[Any, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    if form == "step":
        output = StepSampler(sampler.scheduler_bound(model)).sample_bound(
            model, generator=generator, **options
        )
    else:
        output = sampler.sample_bound(model, generator=generator, **options)
    return output, generator.get_state()


SAMPLER_CALLS: dict[str, tuple[Callable[[], Sampler], dict[str, Any]]] = {
    "preset_unconditional": (llada_sampler, {"batch_size": 2, "seq_len": 128}),
    "preset_prompted": (
        llada_sampler,
        {"prompt_ids": inputs.tokens(2, 2, seed=33), "seq_len": 130},
    ),
    "argmax_padded_prompt": (
        lambda: LLaDASampler(num_steps=4, block_length=4),
        {
            "prompt_ids": published_samplers.PROMPT % inputs.MASK,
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
        {"prompt_ids": inputs.tokens(2, 2, seed=33), "seq_len": 10},
    ),
}


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
def test_the_two_forms_of_the_sampler_give_the_same_samples(call: str) -> None:
    bound = weighted.llada()
    build, options = SAMPLER_CALLS[call]
    loop, step = (
        _sample(form, build(), bound, 30, **options) for form in ("loop", "step")
    )
    assert_same_samples(step, loop)
    if call.startswith("preset"):
        assert loop[0].nfe == 128


# --- the samples recorded before the confidence threshold ------------------------


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", list(SAMPLES))
def test_the_recorded_samples(label: str, form: str) -> None:
    """The records of ``tests/samplers/test_llada_recorded.py`` (tokens, the
    number of calls, the generator's next draws), on that file's model."""
    family, build = published_samplers.SAMPLERS[label]
    assert family == "llada"
    model, sampler = published_samplers.MODELS[family](), build()
    runner: Any = (
        sampler if form == "loop" else StepSampler(sampler.scheduler_bound(model))
    )
    generator = torch.Generator().manual_seed(5)
    out = runner.sample_bound(
        model,
        generator=generator,
        prompt_ids=published_samplers.PROMPT,
        attention_mask=published_samplers.VALID,
        seq_len=13,
    )
    nfe, tokens, draws = SAMPLES[label]
    assert out.nfe == nfe
    assert out.tokens[:, 5:].tolist() == tokens
    assert torch.equal(out.tokens[:, :5], published_samplers.PROMPT)
    assert torch.randint(0, 2**31, (4,), generator=generator).tolist() == draws
