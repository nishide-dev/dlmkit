"""The samplers' contracts hold for a bound method as for the composed model,
with the same results: the checks when sampling starts (``Sampler.check``
and ``check_canvas``), the fields of ``SamplerOutput``, one step of a step
form (``StepScheduler``, ``StepOutput``), the generic loop, and the
``SamplingModel`` protocol (by the type checker and at run time).

The cached path is shown with the block-diffusion sampler on DDiT without
time conditioning: DLMKit's Transformer declares neither ``prefix_cache``
nor a time per position, which that sampler requires.
"""

import copy
from typing import Any

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import llada_method, mdlm_method
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    TransformerModel,
    bd3lm_config,
)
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
from tests.plain.baseline import cases


def pair() -> tuple[DiffusionLanguageModel, BoundMethod]:
    composed = cases.transformer_mdlm(seed=0)
    network = TransformerModel(cases.transformer_network())
    network.load_state_dict(
        {k.removeprefix("network."): v for k, v in composed.state_dict().items()}
    )
    return composed, mdlm_method(mask_token_id=cases.MASK).bind(network)


def llada_pair() -> tuple[DiffusionLanguageModel, BoundMethod]:
    """LLaDA's method (whose softmax parameterization gives the logits that
    LLaDA's sampler reads) on the Transformer, composed and bound."""
    method = llada_method(mask_token_id=cases.MASK)
    composed = DiffusionLanguageModel(
        DiffusionLanguageModelConfig(
            network=cases.transformer_network(),
            process=copy.deepcopy(method.process),
            parameterization=copy.deepcopy(method.parameterization),
            objective=copy.deepcopy(method.objective),
        )
    )
    cases.randomize(composed, seed=3)
    network = TransformerModel(cases.transformer_network())
    network.load_state_dict(
        {k.removeprefix("network."): v for k, v in composed.state_dict().items()}
    )
    return composed, method.bind(network)


def _uses(model: SamplingModel) -> SamplingModel:
    """Typed: a bound method is accepted where a ``SamplingModel`` is."""
    return model


def test_the_bound_object_satisfies_the_sampling_protocol() -> None:
    _, bound = pair()
    assert _uses(bound) is bound
    for name in ("process", "representation", "parameterization", "predict"):
        assert hasattr(bound, name), name
    assert callable(bound.predict)
    # What a sampler reads when the model has it.
    assert bound.device == torch.device("cpu")
    assert bound.network.vocab_size == cases.VOCAB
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
    composed, bound = pair()
    sampler = BlockDiffusionSampler(2)
    expected = _raised(lambda: sampler.check(composed))
    assert expected[0] is IncompatibleComponentsError
    assert "positionwise_time" in expected[1]
    assert _raised(lambda: sampler.check(bound)) == expected
    assert _raised(lambda: sampler.sample(bound, batch_size=1, seq_len=4)) == expected


def _block_pair(seed: int = 7) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """Block diffusion (BD3-LM's components) on DDiT without time
    conditioning, composed and bound, with the same random weights."""
    config = bd3lm_config(
        block_size=4,
        vocab_size=16,
        hidden_size=16,
        num_layers=2,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    composed = DiffusionLanguageModel(config).eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in composed.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)
    assert isinstance(config.network, DDiTConfig)
    network = DDiTModel(config.network)
    network.load_state_dict(
        {k.removeprefix("network."): v for k, v in composed.state_dict().items()}
    )
    method = DiffusionMethod(
        copy.deepcopy(composed.process),
        copy.deepcopy(composed.parameterization),
        copy.deepcopy(composed.objective),
        time_input=config.time_input,
    )
    return composed, method.bind(network).eval()


def test_check_refuses_a_sampler_without_the_structure_the_objective_needs() -> None:
    composed, bound = _block_pair()
    sampler = MaskedAncestralSampler(LinearTimeGrid(4))
    expected = _raised(lambda: sampler.check(composed))
    assert expected[0] is IncompatibleComponentsError
    assert "attention_structure" in expected[1]
    assert _raised(lambda: sampler.check(bound)) == expected
    assert _raised(lambda: sampler.scheduler(bound)) == expected


CANVASES: dict[str, tuple[Any, dict[str, Any]]] = {
    "mask_in_prompt": (
        lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
        {"prompt_ids": torch.tensor([[1, cases.MASK]]), "seq_len": 6},
    ),
    "outside_vocabulary": (
        lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
        {"prompt_ids": torch.tensor([[1, cases.VOCAB]]), "seq_len": 6},
    ),
    "mask_token_as_padding": (
        lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
        {
            "prompt_ids": torch.tensor([[cases.MASK, 2]]),
            "attention_mask": torch.tensor([[0, 1]]),
            "seq_len": 6,
        },
    ),
    "uneven_free_positions": (
        lambda: ConfidenceUnmaskingSampler(4),
        {
            "prompt_ids": torch.tensor([[1, 2, 0, 0], [1, 2, 3, 0]]),
            "prompt_mask": torch.tensor(
                [[True, True, False, False], [True, True, True, False]]
            ),
        },
    ),
}


@pytest.mark.parametrize("name", list(CANVASES))
def test_check_canvas_refuses_alike(name: str) -> None:
    composed, bound = pair()
    make, options = CANVASES[name]
    expected = _raised(lambda: make().sample(composed, **options))
    assert _raised(lambda: make().sample(bound, **options)) == expected


SAMPLERS: dict[str, Any] = {
    "ancestral": lambda: MaskedAncestralSampler(LinearTimeGrid(5)),
    "confidence": lambda: ConfidenceUnmaskingSampler(4),
    "interpolating": lambda: InterpolatingAncestralSampler(LinearTimeGrid(5)),
    "llada": lambda: LLaDASampler(num_steps=4, block_length=4),
}
CALLS = {
    "unconditional": {"batch_size": 2, "seq_len": 8},
    "prompted": {"prompt_ids": cases.tokens(2, 4, seed=32), "seq_len": 8},
}


def _output(sample: Any, model: Any, call: str) -> tuple[SamplerOutput, Tensor]:
    generator = torch.Generator().manual_seed(9)
    output = sample(model, generator=generator, **CALLS[call])
    return output, generator.get_state()


CASES = [
    (label, form, call)
    for label in SAMPLERS
    for form in ("loop", "step")
    for call in CALLS
]


@pytest.mark.parametrize(("label", "form", "call"), CASES)
def test_the_output_fields_are_the_composed_models(
    label: str, form: str, call: str
) -> None:
    composed, bound = llada_pair() if label == "llada" else pair()
    outputs = []
    for model in (composed, bound):
        sampler: Sampler = SAMPLERS[label]()
        sample = sampler.sample
        if form == "step":
            sample = StepSampler(sampler.scheduler(model)).sample
        outputs.append(_output(sample, model, call))
    (expected, expected_state), (actual, actual_state) = outputs
    assert isinstance(actual, SamplerOutput)
    assert torch.equal(actual.tokens, expected.tokens)
    assert actual.tokens.dtype == torch.long
    assert actual.tokens.shape == (2, 8)
    assert actual.nfe == expected.nfe
    assert actual.final_state is None and expected.final_state is None
    if expected.num_masked is None:
        assert actual.num_masked is None
    else:
        assert actual.num_masked is not None
        assert torch.equal(actual.num_masked, expected.num_masked)
    assert (label == "llada") == (actual.num_masked is not None)
    assert actual.lengths is None
    assert torch.equal(actual_state, expected_state)


@pytest.mark.parametrize("return_dict", [True, False])
def test_one_step_is_the_composed_models(return_dict: bool) -> None:
    composed, bound = pair()
    results = []
    for model in (composed, bound):
        scheduler: StepScheduler = MaskedAncestralSampler(LinearTimeGrid(4)).scheduler(
            model
        )
        scheduler.set_timesteps(None, device="cpu")
        assert scheduler.timesteps.shape == (4,)
        sample = torch.full((2, 6), cases.MASK)
        timestep = scheduler.timesteps[0]
        with torch.no_grad():
            prediction = model.predict(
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


def test_a_step_form_is_bound_to_its_model() -> None:
    composed, bound = pair()
    loop = StepSampler(MaskedAncestralSampler(LinearTimeGrid(4)).scheduler(bound))
    with pytest.raises(ValueError, match="built for another model"):
        loop.sample(composed, batch_size=1, seq_len=4)
    other = bound.method.bind(bound.model)
    with pytest.raises(ValueError, match="built for another model"):
        loop.sample(other, batch_size=1, seq_len=4)


@pytest.mark.parametrize("prompted", [False, True], ids=["no_prompt", "prompt"])
@pytest.mark.parametrize("use_cache", [False, True], ids=["uncached", "cached"])
def test_the_block_sampler_with_and_without_the_cache(
    use_cache: bool, prompted: bool
) -> None:
    composed, bound = _block_pair()
    options: dict[str, Any] = (
        {"prompt_ids": torch.tensor([[1, 2, 3, 4, 5]] * 2), "seq_len": 12}
        if prompted
        else {"batch_size": 2, "seq_len": 12}
    )
    outputs = []
    for model in (composed, bound):
        generator = torch.Generator().manual_seed(3)
        out = BlockDiffusionSampler(4, use_cache=use_cache).sample(
            model, generator=generator, **options
        )
        outputs.append((out, generator.get_state()))
    (expected, expected_state), (actual, actual_state) = outputs
    assert torch.equal(actual.tokens, expected.tokens)
    assert actual.nfe == expected.nfe
    assert torch.equal(actual_state, expected_state)


def test_the_block_sampler_step_form() -> None:
    composed, bound = _block_pair()
    outputs = []
    for model in (composed, bound):
        generator = torch.Generator().manual_seed(4)
        loop = StepSampler(BlockDiffusionSampler(4).scheduler(model))
        outputs.append(loop.sample(model, batch_size=2, seq_len=8, generator=generator))
    assert torch.equal(outputs[1].tokens, outputs[0].tokens)
    assert outputs[1].nfe == outputs[0].nfe


def test_a_cached_prediction_is_the_composed_models() -> None:
    # The block-by-block calls with a cache of the clean prefix, committing
    # each block before the next, as the cached sampler makes them.
    composed, bound = _block_pair()
    clean = torch.randint(0, 15, (2, 12), generator=torch.Generator().manual_seed(5))
    caches = {"composed": DynamicCache(), "bound": DynamicCache()}
    models = {"composed": composed, "bound": bound}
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
        predictions = {}
        for name, model in models.items():
            with torch.no_grad():
                predictions[name] = model.predict(
                    state, cache=caches[name], commit_until=end - block
                )
        actual, expected = (predictions[k].log_probs for k in ("bound", "composed"))
        assert actual is not None and expected is not None
        assert torch.equal(actual, expected)
        lengths = [
            [cache.get_seq_length(i) for i in range(len(cache.layers))]
            for cache in caches.values()
        ]
        assert lengths[0] == lengths[1]
        assert set(lengths[0]) <= {end - block}
    assert lengths[0] and set(lengths[0]) == {8}
