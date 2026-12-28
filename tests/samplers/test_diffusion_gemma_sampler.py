"""``DiffusionGemmaSampler`` against transformers' own generation routine
(``DiffusionGemmaForBlockDiffusion.generate``) on the tiny random
DiffusionGemma of ``tests/support/small_diffusion_gemma.py`` (vocabulary 97,
a window of 8, canvases of 6), with the same weights.

The routine draws from torch's global generator and the sampler from the
generator it is given, in the same order, shapes and operations (the first
canvas's tokens, then per step the multinomial draw and the new tokens);
on the CPU a generator seeded as the global one was gives the same
numbers. So for the same weights, prompt and seed the tokens are compared
for equality.

Precision: what is asserted holds for this fixed tiny configuration and
these seeds. In float64 the network's logits are the routine's bit for bit
for every call shape compared here
(``tests/models/test_diffusion_gemma_upstream.py``), so the tokens are the
routine's. In bfloat16 the cached calls are also the routine's bit for bit
(the same file), so the tokens of one canvas and of three canvases, with
the prompt inside and beyond the window, are compared too. Without the
cache every call computes the whole state, with matrices of other shapes
than the routine's: those tokens are compared in float64, where they were
observed to be equal on this configuration.
"""

import copy
from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest
import torch
from doubles import Backbone, ComposedModel, TokenDenoiser
from torch import Tensor, nn
from transformers.models.diffusion_gemma import (
    DiffusionGemmaConfig,
    DiffusionGemmaForBlockDiffusion,
)
from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
    DiffusionGemmaGenerationConfig,
    EntropyBoundSamplerConfig,
)

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import BoundMethod, DiffusionMethod
from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma
from dlmkit.objectives import D3PMObjective, MDLMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.registry import from_config, register, to_config
from dlmkit.samplers import Canvas, DiffusionGemmaSampler, Sampler, SamplerOutput
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from tests.samplers.networks import swapped
from tests.support import small_diffusion_gemma
from tests.support.small_diffusion_gemma import C, V, W
from tests.support.small_diffusion_gemma import tokens as _tokens

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

PAD = 0
NO_EOS = 10**6
"""An id outside the vocabulary: the routine's end-of-sequence criterion
then never ends a row, as the sampler without the rule."""


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _model(dtype: torch.dtype = torch.float64) -> BoundMethod:
    """The tiny model, its weights from a fixed seed (the cases below depend
    on them)."""
    return small_diffusion_gemma.bound(dtype)


def _routines_model(model: BoundMethod) -> DiffusionGemmaForBlockDiffusion:
    """transformers' model that ``model`` runs, apart from it."""
    network = model.network
    assert isinstance(network, OwnDiffusionGemma)
    return copy.deepcopy(network)


def _options(steps: int, **options: Any) -> dict[str, Any]:
    """The sampler's arguments for a run of ``steps`` steps per canvas."""
    return {
        "num_steps": steps,
        "canvas_length": C,
        "eos_token_id": None,
        "pad_token_id": PAD,
        **options,
    }


def _routine(
    publisher: DiffusionGemmaForBlockDiffusion,
    prompt: Tensor,
    canvases: int,
    seed: int,
    options: dict[str, Any],
) -> tuple[Tensor, int, Tensor]:
    """transformers' routine with the sampler's arguments, seeded globally:
    its sequences padded to the full width, its number of decoder calls and
    its tokens per decoder call of each row (which counts only the calls
    before the row stopped)."""
    eos = options["eos_token_id"]
    calls = 0

    def count(*_: object) -> None:
        nonlocal calls
        calls += 1

    handle = publisher.model.decoder.register_forward_pre_hook(count)
    torch.manual_seed(seed)
    try:
        out = publisher.generate(
            prompt,
            max_new_tokens=canvases * C,
            max_denoising_steps=options["num_steps"],
            t_min=options.get("t_min", 0.4),
            t_max=options.get("t_max", 0.8),
            sampler_config=EntropyBoundSamplerConfig(
                entropy_bound=options.get("entropy_bound", 0.1)
            ),
            stability_threshold=options.get("stability_threshold", 1),
            confidence_threshold=options.get("confidence_threshold", 0.005),
            eos_token_id=NO_EOS if eos is None else eos,
            # Without a rule nothing is padded; no padding id also makes the
            # routine count every generated token per decoder call.
            pad_token_id=None if eos is None else options["pad_token_id"],
        )
    finally:
        handle.remove()
    sequences = out.sequences
    width = prompt.shape[1] + canvases * C
    padded = torch.full((prompt.shape[0], width), PAD, dtype=sequences.dtype)
    padded[:, : sequences.shape[1]] = sequences
    return padded, calls, cast(Tensor, out.tokens_per_forward)


def _sample(
    model: BoundMethod,
    prompt: Tensor,
    canvases: int,
    seed: int,
    options: dict[str, Any],
) -> SamplerOutput:
    return DiffusionGemmaSampler(**options).sample_bound(
        model,
        prompt_ids=prompt,
        seq_len=prompt.shape[1] + canvases * C,
        generator=torch.Generator().manual_seed(seed),
    )


def _compare(
    model: BoundMethod,
    prompt: Tensor,
    canvases: int,
    seed: int,
    options: dict[str, Any],
    experts: str = "eager",
) -> tuple[SamplerOutput, Tensor]:
    """The sampler's output, after asserting that its tokens and its number
    of calls are the routine's, both running the experts implementation
    ``experts``; also the routine's tokens per decoder call of each row."""
    publisher = _routines_model(model)
    network = cast(OwnDiffusionGemma, model.network)
    for each in (network, publisher):
        each.set_experts_implementation(experts)
    expected, calls, per_call = _routine(publisher, prompt, canvases, seed, options)
    output = _sample(model, prompt, canvases, seed, options)
    assert torch.equal(output.tokens, expected)
    assert output.nfe == calls
    return output, per_call


# -- the routine's tokens --------------------------------------------------


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
def test_one_canvas_is_the_routines(use_cache: bool) -> None:
    model = _model()
    options = _options(8, use_cache=use_cache)
    output, _ = _compare(model, _tokens(2, 5, seed=11), 1, 3, options)
    assert output.nfe == 8
    assert output.lengths is None


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
@pytest.mark.parametrize("prompt", [5, 13], ids=["inside-window", "beyond-window"])
def test_several_canvases_are_the_routines(prompt: int, use_cache: bool) -> None:
    """Three canvases: the clean prefix grows past the window of 8 after the
    first one; a prompt of 13 is beyond it from the start."""
    assert prompt + C > W - 1
    model = _model()
    output, _ = _compare(
        model, _tokens(2, prompt, seed=12), 3, 4, _options(6, use_cache=use_cache)
    )
    assert output.nfe == 3 * 6


def test_the_cache_and_no_cache_give_the_same_tokens() -> None:
    model = _model()
    prompt = _tokens(3, 13, seed=13)
    cached = _sample(model, prompt, 3, 5, _options(6, use_cache=True))
    uncached = _sample(model, prompt, 3, 5, _options(6, use_cache=False))
    assert torch.equal(cached.tokens, uncached.tokens)


@pytest.mark.parametrize("experts", ["grouped_mm", "eager"])
@pytest.mark.parametrize("prompt", [5, 13], ids=["inside-window", "beyond-window"])
def test_several_canvases_are_the_routines_in_bfloat16(
    prompt: int, experts: str
) -> None:
    """Three canvases in bfloat16 with the cache, the prefix growing past
    the window of 8 or beyond it from the start, with transformers' default
    experts implementation and the eager one."""
    model = _model(torch.bfloat16)
    output, _ = _compare(
        model, _tokens(2, prompt, seed=12), 3, 4, _options(6), experts=experts
    )
    assert output.nfe == 3 * 6


def test_one_canvas_is_the_routines_in_bfloat16() -> None:
    """The estimate is fed back in the embedding's dtype, as the routine
    does: in bfloat16 that rounding enters the next step's input."""
    model = _model(torch.bfloat16)
    _compare(model, _tokens(2, 5, seed=11), 1, 3, _options(8))


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
def test_rows_stop_at_different_steps_as_the_routines(use_cache: bool) -> None:
    """Stability 0 and a confidence that the mean entropy crosses at
    different steps in different rows: the stopped rows keep their canvas
    while the others go on, and the steps end once every row has
    stopped."""
    model = _model()
    options = _options(
        16, stability_threshold=0, confidence_threshold=4.4, use_cache=use_cache
    )
    output, per_call = _compare(model, _tokens(3, 5, seed=11), 2, 0, options)
    assert output.nfe is not None and output.nfe < 2 * 16
    # The routine's calls per row, before each row stopped.
    calls = torch.round(2 * C / per_call).tolist()
    assert len(set(calls)) > 1, calls


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
def test_a_row_that_is_stable_stops_while_others_do_not(use_cache: bool) -> None:
    """Stability 1 at low temperatures, with a confidence every row meets:
    in this case one row's argmax canvas stays the same for two steps and
    it stops, the others never do (so every canvas takes all its steps)."""
    model = _model()
    options = _options(
        16,
        t_min=0.02,
        t_max=0.05,
        stability_threshold=1,
        confidence_threshold=100.0,
        use_cache=use_cache,
    )
    output, per_call = _compare(model, _tokens(3, 5, seed=11), 2, 0, options)
    assert output.nfe == 2 * 16
    calls = torch.round(2 * C / per_call).tolist()
    assert min(calls) < 2 * 16 and calls.count(2 * 16) == 2, calls


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
def test_rows_end_at_an_eos_as_the_routines(use_cache: bool) -> None:
    """An EOS id that the first row generates in its first canvas and the
    second row never generates: the first row ends there (pad after it,
    also in the clean prefix that the later canvases read), the second
    goes on to the last canvas."""
    model = _model()
    prompt = _tokens(2, 5, seed=11)
    free_run = _sample(model, prompt, 3, 4, _options(6, use_cache=use_cache))
    first, second = free_run.tokens[0, 5 : 5 + C], free_run.tokens[1, 5:]
    candidates = [int(t) for t in first if int(t) not in second.tolist()]
    assert candidates
    eos = candidates[0]
    end = 5 + first.tolist().index(eos) + 1
    output, _ = _compare(
        model,
        prompt,
        3,
        4,
        _options(6, eos_token_id=[eos, NO_EOS - 1], use_cache=use_cache),
    )
    assert output.lengths is not None
    assert output.lengths.tolist() == [end, 5 + 3 * C]
    assert bool((output.tokens[0, end:] == PAD).all())


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
def test_when_every_row_has_ended_no_further_canvas_is_generated(
    use_cache: bool,
) -> None:
    model = _model()
    prompt = _tokens(2, 5, seed=11)
    free_run = _sample(model, prompt, 3, 4, _options(6, use_cache=use_cache))
    # Every token of each row's first canvas is an EOS id.
    eos = sorted({int(t) for t in free_run.tokens[:, 5 : 5 + C].flatten()})
    options = _options(6, eos_token_id=eos, use_cache=use_cache)
    output, _ = _compare(model, prompt, 3, 4, options)
    assert output.nfe == 6
    assert output.lengths is not None
    assert output.lengths.tolist() == [6, 6]
    assert bool((output.tokens[:, 6:] == PAD).all())


# -- the defaults ----------------------------------------------------------


def test_the_defaults_are_the_published_generation_configuration() -> None:
    """The values of the publisher's ``generation_config.json`` of
    ``google/diffusiongemma-26B-A4B-it`` and the canvas of its
    configuration, as recorded when the port was designed; those of them
    that transformers also uses as its defaults agree with those."""
    sampler = DiffusionGemmaSampler()
    assert sampler.num_steps == 48
    assert (sampler.t_min, sampler.t_max) == (0.4, 0.8)
    assert sampler.entropy_bound == 0.1
    assert sampler.stability_threshold == 1
    assert sampler.confidence_threshold == 0.005
    assert sampler.eos_token_id == [1, 106, 50]
    assert sampler.pad_token_id == 0
    assert sampler.canvas_length == 256
    assert sampler.use_cache is True
    assert sampler.variable_length is True
    defaults = DiffusionGemmaGenerationConfig._get_default_generation_params()
    assert defaults["max_denoising_steps"] == sampler.num_steps
    assert defaults["t_min"] == sampler.t_min
    assert defaults["t_max"] == sampler.t_max
    assert defaults["sampler_config"].entropy_bound == sampler.entropy_bound
    assert defaults["stability_threshold"] == sampler.stability_threshold
    assert defaults["confidence_threshold"] == sampler.confidence_threshold
    assert DiffusionGemmaConfig().canvas_length == sampler.canvas_length


def test_the_configuration_round_trips() -> None:
    sampler = DiffusionGemmaSampler(
        12,
        t_min=0.1,
        t_max=0.9,
        entropy_bound=0.5,
        stability_threshold=2,
        confidence_threshold=0.25,
        canvas_length=32,
        eos_token_id=7,
        pad_token_id=3,
        use_cache=False,
    )
    config = to_config(sampler)
    assert config["type"] == "diffusion_gemma"
    rebuilt = cast(DiffusionGemmaSampler, from_config(config, kind=Sampler))
    assert to_config(rebuilt) == config
    assert "prefix_cache" not in rebuilt.requires_network
    assert "prefix_cache" in DiffusionGemmaSampler().requires_network


# -- randomness ------------------------------------------------------------


def test_every_draw_comes_from_the_generator() -> None:
    model = _model(torch.float32)
    prompt = _tokens(2, 5, seed=11)
    torch.manual_seed(1)
    before = torch.get_rng_state()
    first = _sample(model, prompt, 2, 7, _options(4))
    assert torch.equal(torch.get_rng_state(), before)
    torch.manual_seed(12345)
    again = _sample(model, prompt, 2, 7, _options(4))
    assert torch.equal(again.tokens, first.tokens)
    other = _sample(model, prompt, 2, 8, _options(4))
    assert not torch.equal(other.tokens, first.tokens)


# -- refusals --------------------------------------------------------------


class _Counted:
    """Counts the model's predictions."""

    def __init__(self, model: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls = 0
        predict = model.predict

        def counted(state: DiffusionState, **options: Any) -> Prediction:
            self.calls += 1
            return predict(state, **options)

        monkeypatch.setattr(model, "predict", counted)


def _refused(
    model: Any,
    monkeypatch: pytest.MonkeyPatch,
    run: Callable[[torch.Generator], object],
    error: type[Exception],
    match: str,
) -> None:
    """``run`` raises before any draw from its generator or the global one,
    and before any prediction."""
    counted = _Counted(model, monkeypatch)
    generator = torch.Generator().manual_seed(3)
    before, global_before = generator.get_state(), torch.get_rng_state()
    with pytest.raises(error, match=match):
        run(generator)
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.get_rng_state(), global_before)
    assert counted.calls == 0


PROMPT = torch.tensor([[5, 6, 7], [8, 9, 10]])


def _canvas_case(name: str) -> dict[str, Any]:
    """Arguments of ``sample`` that the sampler refuses."""
    length = 3 + C
    if name == "padding":
        mask = torch.ones_like(PROMPT)
        mask[1, 0] = 0
        return {"prompt_ids": PROMPT, "attention_mask": mask, "seq_len": length}
    if name == "unequal_prompts":
        ids = torch.full((2, length), 5)
        fixed = torch.zeros(2, length, dtype=torch.bool)
        fixed[0, :3] = True
        fixed[1, :2] = True
        return {"prompt_ids": ids, "prompt_mask": fixed}
    if name == "not_a_prefix":
        ids = torch.full((2, length), 5)
        fixed = torch.zeros(2, length, dtype=torch.bool)
        fixed[:, :2] = True
        fixed[:, 4] = True
        return {"prompt_ids": ids, "prompt_mask": fixed}
    if name == "no_prompt":
        return {"batch_size": 2, "seq_len": length}
    if name == "empty_prompt":
        return {"prompt_ids": torch.zeros(2, 0, dtype=torch.long), "seq_len": C}
    if name == "outside_the_vocabulary":
        return {"prompt_ids": PROMPT + V, "seq_len": length}
    assert name == "canvases_do_not_divide"
    return {"prompt_ids": PROMPT, "seq_len": 3 + C + 1}


CANVASES = {
    "padding": (IncompatibleComponentsError, "padding"),
    "unequal_prompts": (ValueError, "same length"),
    "not_a_prefix": (ValueError, "prefix"),
    "no_prompt": (ValueError, "prompt"),
    "empty_prompt": (ValueError, "prompt"),
    "outside_the_vocabulary": (ValueError, "vocabulary"),
    "canvases_do_not_divide": (ValueError, "canvas_length"),
}


@pytest.mark.parametrize("name", list(CANVASES))
def test_a_canvas_it_cannot_fill_is_refused_before_any_draw_or_call(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(torch.float32)
    error, match = CANVASES[name]
    sampler = DiffusionGemmaSampler(**_options(2))
    _refused(
        model,
        monkeypatch,
        lambda generator: sampler.sample_bound(
            model, generator=generator, **_canvas_case(name)
        ),
        error,
        match,
    )


def _masked() -> BoundMethod:
    method = DiffusionMethod(
        MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), V - 1),
        SoftmaxParameterization(),
        MDLMObjective(),
    )
    return method.bind(_model(torch.float32).model)


def _without_structure() -> Any:
    return ComposedModel(
        UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), V),
        TokenDenoiser(Backbone(hidden_size=8), V),
        SoftmaxParameterization(),
        D3PMObjective(),
    )


class _Mean(SoftmaxParameterization):
    """Averages the logits over the positions, and does not declare again
    that it is positionwise."""

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        mean = raw.mean(dim=1, keepdim=True).expand_as(raw)
        return super().forward(mean, state, process=process)


@register("test_diffusion_gemma_sampler_mean")
class _RegisteredMean(_Mean):
    pass


def _not_positionwise() -> BoundMethod:
    return swapped(_model(torch.float32), parameterization=_RegisteredMean())


class _NoEmbedding(nn.Module):
    weight = None


def _without_an_embedding() -> BoundMethod:
    model = _model(torch.float32)
    # The input embedding the estimates' dtype is read from.
    model.get_input_embeddings = lambda: _NoEmbedding()
    return model


class _OtherProcess:
    """A model whose process has another vocabulary than its network: ``bind``
    refuses that combination, so this stands in for a model that does not."""

    def __init__(self, model: BoundMethod, vocab_size: int) -> None:
        self.model = model
        self.process = UniformDiffusion(
            LogLinearInterpolatingSchedule(eps=0.0), vocab_size
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)


def _larger_process() -> Any:
    return _OtherProcess(_model(torch.float32), V + 3)


def _smaller_process() -> Any:
    return _OtherProcess(_model(torch.float32), V - 3)


MODELS = {
    "masked_diffusion": (_masked, "UniformDiffusion"),
    "a_larger_process_vocabulary": (_larger_process, "vocabulary"),
    "a_smaller_process_vocabulary": (_smaller_process, "vocabulary"),
    "a_network_without_structures": (_without_structure, "attention_structure"),
    "a_parameterization_that_is_not_positionwise": (_not_positionwise, "positionwise"),
    "no_input_embedding": (_without_an_embedding, "input embedding"),
}


@pytest.mark.parametrize("name", list(MODELS))
def test_a_model_it_cannot_drive_is_refused_before_any_draw_or_call(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, match = MODELS[name]
    model = build()
    sampler = DiffusionGemmaSampler(**_options(2))
    _refused(
        model,
        monkeypatch,
        lambda generator: sampler.sample_bound(
            model, prompt_ids=PROMPT, seq_len=3 + C, generator=generator
        ),
        IncompatibleComponentsError,
        match,
    )


def test_a_prompt_outside_the_networks_vocabulary_is_refused() -> None:
    # The base prompt check reads the network's vocabulary as well as the
    # range of ids; the canvas check keeps that, also for a process whose
    # vocabulary is larger.
    model = _larger_process()
    prompt = PROMPT.clone()
    prompt[1, 2] = V + 1
    length = 3 + C
    ids = torch.zeros(2, length, dtype=torch.long)
    ids[:, :3] = prompt
    fixed = torch.zeros(2, length, dtype=torch.bool)
    fixed[:, :3] = True
    canvas = Canvas(2, length, torch.device("cpu"), ids, fixed)
    with pytest.raises(ValueError, match="network's vocabulary"):
        DiffusionGemmaSampler(**_options(2)).check_canvas(model, canvas)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"num_steps": 0}, ValueError, "num_steps"),
        ({"t_min": -0.1}, ValueError, "t_min"),
        ({"t_min": 0.8, "t_max": 0.8}, ValueError, "above t_min"),
        ({"t_max": float("inf")}, ValueError, "t_max"),
        ({"t_min": True}, TypeError, "t_min"),
        ({"entropy_bound": 0.0}, ValueError, "entropy_bound"),
        ({"entropy_bound": float("nan")}, ValueError, "entropy_bound"),
        ({"stability_threshold": -1}, ValueError, "stability_threshold"),
        ({"stability_threshold": 1.0}, TypeError, "stability_threshold"),
        ({"confidence_threshold": 0.0}, ValueError, "confidence_threshold"),
        ({"canvas_length": 0}, ValueError, "canvas_length"),
        ({"eos_token_id": []}, ValueError, "eos_token_id"),
        ({"eos_token_id": 1, "pad_token_id": None}, ValueError, "pad_token_id"),
        ({"pad_token_id": -1}, ValueError, "pad_token_id"),
        ({"use_cache": 1}, TypeError, "use_cache"),
    ],
)
def test_the_constructor_checks_its_arguments(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        DiffusionGemmaSampler(**options)


def test_there_is_no_step_form(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(torch.float32)
    counted = _Counted(model, monkeypatch)
    with pytest.raises(ValueError, match="step form"):
        DiffusionGemmaSampler().scheduler_bound(model)
    assert counted.calls == 0
