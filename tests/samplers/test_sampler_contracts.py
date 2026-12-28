"""The samplers' contracts for a bound method: the checks when sampling starts
(``Sampler.check`` and ``check_canvas``), the fields of ``SamplerOutput``, one
step of a step form (``StepScheduler``, ``StepOutput``), the generic loop, and
the ``SamplingModel`` protocol (by the type checker and at run time).

The step form of a sampler is compared with its loop, and the cached path with
the uncached one. The cached path is shown with the block-diffusion sampler on
DDiT without time conditioning: DLMKit's Transformer declares neither
``prefix_cache`` nor a time per position, which that sampler requires.
"""

from typing import Any

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import bd3lm_method, llada_method
from dlmkit.models import DDiTConfig, DDiTModel, TransformerModel
from dlmkit.samplers import (
    BlockDiffusionSampler,
    ConfidenceUnmaskingSampler,
    InterpolatingAncestralSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    Sampler,
    SamplerOutput,
    SamplingModel,
    StepOutput,
    StepSampler,
    StepScheduler,
)
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.baseline import inputs, weighted


def mdlm() -> BoundMethod:
    return weighted.transformer_mdlm(seed=0)


def llada_on_a_transformer() -> BoundMethod:
    """LLaDA's method (whose softmax parameterization gives the logits that
    LLaDA's sampler reads) on the Transformer."""
    network = weighted.transformer_mdlm(seed=3).network
    return llada_method(mask_token_id=inputs.MASK).bind(network)


def _uses(model: SamplingModel) -> SamplingModel:
    """Typed: a bound method is accepted where a ``SamplingModel`` is."""
    return model


def test_the_bound_object_satisfies_the_sampling_protocol() -> None:
    bound = mdlm()
    assert _uses(bound) is bound
    for name in ("process", "representation", "parameterization", "predict"):
        assert hasattr(bound, name), name
    assert callable(bound.predict)
    # What a sampler reads when the model has it.
    assert bound.device == torch.device("cpu")
    assert bound.network.vocab_size == inputs.VOCAB
    network = bound.network
    assert isinstance(network, TransformerModel)
    assert bound.get_input_embeddings() is network.get_input_embeddings()


def _raised(call: Any) -> tuple[type, str]:
    with pytest.raises(Exception) as caught:
        call()
    return type(caught.value), str(caught.value)


def test_check_refuses_a_network_without_the_required_capabilities() -> None:
    # The block-diffusion sampler needs a time per position, which the
    # Transformer does not declare.
    bound = mdlm()
    sampler = BlockDiffusionSampler(2)
    expected = _raised(lambda: sampler.check(bound))
    assert expected[0] is IncompatibleComponentsError
    assert "positionwise_time" in expected[1]
    assert (
        _raised(lambda: sampler.sample_bound(bound, batch_size=1, seq_len=4))
        == expected
    )


def _blocks(seed: int = 7) -> BoundMethod:
    """Block diffusion (BD3-LM's method) on DDiT without time conditioning,
    with random weights."""
    network = DDiTModel(
        DDiTConfig(
            vocab_size=16,
            hidden_size=16,
            num_layers=2,
            num_heads=2,
            cond_dim=8,
            dropout=0.0,
            time_conditioning=False,
        )
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)
    method = bd3lm_method(mask_token_id=15, block_size=4, time_range=None)
    return method.bind(network).eval()


def test_check_refuses_a_sampler_without_the_structure_the_objective_needs() -> None:
    bound = _blocks()
    sampler = MaskedAncestralSampler(LinearTimeGrid(4))
    expected = _raised(lambda: sampler.check(bound))
    assert expected[0] is IncompatibleComponentsError
    assert "attention_structure" in expected[1]
    assert _raised(lambda: sampler.scheduler_bound(bound)) == expected


CANVASES: dict[str, tuple[Any, dict[str, Any], str]] = {
    "mask_in_prompt": (
        lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
        {"prompt_ids": torch.tensor([[1, inputs.MASK]]), "seq_len": 6},
        "the prompt holds the mask token 31 at a fixed position; fixed positions "
        "hold clean tokens",
    ),
    "outside_vocabulary": (
        lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
        {"prompt_ids": torch.tensor([[1, inputs.VOCAB]]), "seq_len": 6},
        "the prompt holds a token outside the network's vocabulary [0, 32)",
    ),
    "mask_token_as_padding": (
        lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
        {
            "prompt_ids": torch.tensor([[inputs.MASK, 2]]),
            "attention_mask": torch.tensor([[0, 1]]),
            "seq_len": 6,
        },
        "the padding holds the mask token 31, which MaskedAncestralSampler would "
        "generate: it finds the positions to generate by the mask token. Pad with "
        "another token, or use a sampler that declares fixed_by_position "
        "(LLaDASampler, DreamSampler)",
    ),
    "uneven_free_positions": (
        lambda: ConfidenceUnmaskingSampler(4),
        {
            "prompt_ids": torch.tensor([[1, 2, 0, 0], [1, 2, 3, 0]]),
            "prompt_mask": torch.tensor(
                [[True, True, False, False], [True, True, True, False]]
            ),
        },
        "this sampler needs the same number of free positions in every sequence, "
        "but the prompt leaves [2, 1]",
    ),
}


@pytest.mark.parametrize("name", list(CANVASES))
def test_check_canvas_refuses(name: str) -> None:
    make, options, message = CANVASES[name]
    assert _raised(lambda: make().sample_bound(mdlm(), **options)) == (
        ValueError,
        message,
    )


SAMPLERS: dict[str, Any] = {
    "ancestral": lambda: MaskedAncestralSampler(LinearTimeGrid(5)),
    "confidence": lambda: ConfidenceUnmaskingSampler(4),
    "interpolating": lambda: InterpolatingAncestralSampler(LinearTimeGrid(5)),
    "llada": lambda: LLaDASampler(num_steps=4, block_length=4),
}
CALLS: dict[str, dict[str, Any]] = {
    "unconditional": {"batch_size": 2, "seq_len": 8},
    "prompted": {"prompt_ids": inputs.tokens(2, 4, seed=32), "seq_len": 8},
}


def _output(sample: Any, model: Any, call: str) -> tuple[SamplerOutput, Tensor]:
    generator = torch.Generator().manual_seed(9)
    output = sample(model, generator=generator, **CALLS[call])
    return output, generator.get_state()


NFE = {"ancestral": 5, "confidence": 4, "interpolating": 5, "llada": 4}

CASES = [
    (label, form, call)
    for label in SAMPLERS
    for form in ("loop", "step")
    for call in CALLS
]


@pytest.mark.parametrize(("label", "form", "call"), CASES)
def test_the_output_fields(label: str, form: str, call: str) -> None:
    """In each form; the values are those of the other form."""
    bound = llada_on_a_transformer() if label == "llada" else mdlm()
    sampler: Sampler = SAMPLERS[label]()
    samples = {
        "loop": sampler.sample_bound,
        "step": StepSampler(sampler.scheduler_bound(bound)).sample_bound,
    }
    actual, state = _output(samples.pop(form), bound, call)
    ((_, other),) = samples.items()
    expected, expected_state = _output(other, bound, call)
    assert isinstance(actual, SamplerOutput)
    assert torch.equal(actual.tokens, expected.tokens)
    assert actual.tokens.dtype == torch.long
    assert actual.tokens.shape == (2, 8)
    assert not bool((actual.tokens == inputs.MASK).any())
    if call == "prompted":
        assert torch.equal(actual.tokens[:, :4], CALLS[call]["prompt_ids"])
    assert actual.nfe == expected.nfe == NFE[label]
    assert actual.final_state is None
    assert (label == "llada") == (actual.num_masked is not None)
    if actual.num_masked is not None:
        assert expected.num_masked is not None
        assert torch.equal(actual.num_masked, expected.num_masked)
    assert actual.lengths is None
    assert torch.equal(state, expected_state)


def test_one_step_with_names_and_without() -> None:
    """One step from the canvas of masks, in both forms of the output: the
    same tokens, of which some are still masked and some are not."""
    bound = mdlm()
    results = []
    for return_dict in (True, False):
        scheduler: StepScheduler = MaskedAncestralSampler(
            LinearTimeGrid(4)
        ).scheduler_bound(bound)
        scheduler.set_timesteps(None, device="cpu")
        assert scheduler.timesteps.shape == (4,)
        sample = torch.full((2, 6), inputs.MASK)
        timestep = scheduler.timesteps[0]
        with torch.no_grad():
            prediction = bound.predict(
                DiffusionState(x=sample, t=timestep.expand(sample.shape[0]))
            )
        assert prediction.log_probs is not None
        out = scheduler.step(
            prediction.log_probs,
            timestep,
            sample,
            generator=torch.Generator().manual_seed(1),
            return_dict=return_dict,
        )
        if return_dict:
            assert isinstance(out, StepOutput)
            assert out.prev_sample is not None
            results.append(out.prev_sample)
        else:
            assert isinstance(out, tuple) and len(out) == 1
            results.append(out[0])
    assert results[0].shape == results[1].shape == (2, 6)
    assert torch.equal(results[0], results[1])
    masked = results[0] == inputs.MASK
    assert bool(masked.any()) and not bool(masked.all())


def test_a_step_form_is_bound_to_its_model() -> None:
    bound, separate = mdlm(), mdlm()
    loop = StepSampler(MaskedAncestralSampler(LinearTimeGrid(4)).scheduler_bound(bound))
    with pytest.raises(ValueError, match="built for another model"):
        loop.sample_bound(separate, batch_size=1, seq_len=4)
    other = bound.method.bind(bound.model)
    with pytest.raises(ValueError, match="built for another model"):
        loop.sample_bound(other, batch_size=1, seq_len=4)


PROMPT = torch.tensor([[1, 2, 3, 4, 5]] * 2)


@pytest.mark.parametrize("prompted", [False, True], ids=["no_prompt", "prompt"])
def test_the_block_sampler_with_and_without_the_cache(prompted: bool) -> None:
    """The two paths round alike enough to draw the same tokens."""
    bound = _blocks()
    options: dict[str, Any] = (
        {"prompt_ids": PROMPT, "seq_len": 12}
        if prompted
        else {"batch_size": 2, "seq_len": 12}
    )
    outputs = []
    for use_cache in (True, False):
        generator = torch.Generator().manual_seed(3)
        sampler = BlockDiffusionSampler(4, use_cache=use_cache)
        out = sampler.sample_bound(bound, generator=generator, **options)
        outputs.append((out, generator.get_state()))
    (cached, cached_state), (uncached, state) = outputs
    assert torch.equal(cached.tokens, uncached.tokens)
    assert not bool((cached.tokens == 15).any())
    if prompted:
        assert torch.equal(cached.tokens[:, :5], PROMPT)
    assert cached.nfe == uncached.nfe
    assert torch.equal(cached_state, state)


def test_the_block_sampler_step_form() -> None:
    bound = _blocks()
    sampler = BlockDiffusionSampler(4)
    outputs = [
        sample(
            bound, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(4)
        )
        for sample in (
            sampler.sample_bound,
            StepSampler(sampler.scheduler_bound(bound)).sample_bound,
        )
    ]
    assert torch.equal(outputs[1].tokens, outputs[0].tokens)
    assert outputs[1].nfe == outputs[0].nfe


def test_a_cached_prediction_is_the_uncached_one() -> None:
    # The block-by-block calls with a cache of the clean prefix, committing
    # each block before the next, as the cached sampler makes them. The cached
    # call returns the positions after the prefix that the cache held.
    bound = _blocks()
    clean = torch.randint(0, 15, (2, 12), generator=torch.Generator().manual_seed(5))
    cache = DynamicCache()
    block = 4
    for end in range(block, 13, block):
        x = clean[:, :end].clone()
        x[:, end - block :: 2] = 15
        t = torch.zeros(2, end)
        t[:, end - block :] = 0.5
        state = DiffusionState(
            x=x,
            t=t,
            attention_structure=block_causal_structure(end, block),
            position_ids=torch.arange(end)[None],
        )
        with torch.no_grad():
            expected = bound.predict(state).log_probs
            actual = bound.predict(
                state, cache=cache, commit_until=end - block
            ).log_probs
        assert actual is not None and expected is not None
        torch.testing.assert_close(actual, expected[:, -actual.shape[1] :])
        lengths = [cache.get_seq_length(i) for i in range(len(cache.layers))]
        assert set(lengths) <= {end - block}
    assert lengths and set(lengths) == {8}
