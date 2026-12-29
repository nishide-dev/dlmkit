"""DLMKit's ``DiffusionGemmaForBlockDiffusion`` as a subclass of transformers'
class of the same name, at a tiny size with random weights on the CPU.

Without ``timestep`` the class is transformers': its calls, its ``generate``, its
files and its answers about the implementations are compared with those of an
object of transformers' own class with the same weights. With ``timestep`` it is
DLMKit's network, whose computation is compared in
``tests/models/ports/test_diffusion_gemma.py`` and
``tests/methods/test_diffusion_gemma_method.py``; here are its hooks, its
declarations and the refusals of a call that mixes the two.
"""

import copy
import inspect
import json
import pickle
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.distributed.distributed_c10d import (
    destroy_process_group,
    init_process_group,
)
from transformers import (
    AutoModel,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    DiffusionGemmaForBlockDiffusion,
    DynamicCache,
)
from transformers.modeling_outputs import ModelOutput

from dlmkit.evaluation import (
    GenerationRequest,
    GenerationTask,
    TaskScores,
    UnconditionalGeneration,
    evaluate,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import diffusion_gemma_method, diffusion_gemma_sampler
from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma
from dlmkit.models import DiffusionModelOutput
from dlmkit.protocols import _effective_capabilities, _effective_declaration
from dlmkit.registry import to_config
from dlmkit.samplers import DiffusionGemmaSampler
from tests.samplers import test_diffusion_gemma_sampler as port_sampler
from tests.support import small_diffusion_gemma as small
from tests.support.bits import assert_same_bits
from tests.support.published_checkpoints import CHECKPOINTS, made
from tests.support.small_diffusion_gemma import C, V

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

NAME = "DiffusionGemmaForBlockDiffusion"


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


def pair(
    dtype: torch.dtype = torch.float32,
) -> tuple[DiffusionGemmaForBlockDiffusion, OwnDiffusionGemma]:
    """transformers' model and DLMKit's, of the same weights and no shared
    tensor."""
    upstream = small.upstream(dtype)
    return upstream, small.own(upstream)


def assert_same_output(mine: Any, theirs: Any, what: str = "output") -> None:
    """The same classes, fields and bits, through tuples, dictionaries and
    caches."""
    assert type(mine) is type(theirs), what
    if isinstance(theirs, Tensor):
        assert_same_bits(mine, theirs, what)
    elif isinstance(theirs, DynamicCache):
        assert len(mine.layers) == len(theirs.layers), what
        for index, (one, other) in enumerate(
            zip(mine.layers, theirs.layers, strict=True)
        ):
            assert type(one) is type(other), what
            for name in ("keys", "values"):
                assert_same_output(
                    getattr(one, name), getattr(other, name), f"{what} {index} {name}"
                )
    elif isinstance(theirs, dict):  # an output with names is one
        assert mine.keys() == theirs.keys(), what
        for key, value in theirs.items():
            assert_same_output(mine[key], value, f"{what}.{key}")
    elif isinstance(theirs, (tuple, list)):
        assert len(mine) == len(theirs), what
        for index, value in enumerate(theirs):
            assert_same_output(mine[index], value, f"{what}[{index}]")
    else:
        assert mine == theirs, what


# --- the class -------------------------------------------------------------------


def test_the_class_extends_transformers_class_of_its_name() -> None:
    assert OwnDiffusionGemma.__bases__ == (DiffusionGemmaForBlockDiffusion,)
    assert OwnDiffusionGemma.__name__ == NAME
    assert (
        OwnDiffusionGemma.config_class is DiffusionGemmaForBlockDiffusion.config_class
    )
    for name in ("generate", "save_pretrained", "_init_weights", "_tied_weights_keys"):
        inherited = inspect.getattr_static(OwnDiffusionGemma, name)
        assert inherited is inspect.getattr_static(
            DiffusionGemmaForBlockDiffusion, name
        ), name


UPSTREAM_ARGUMENTS = [
    "self",
    "input_ids",
    "attention_mask",
    "cache",
    "position_ids",
    "decoder_input_ids",
    "self_conditioning_logits",
    "self_conditioning_mask",
    "decoder_attention_mask",
    "decoder_position_ids",
    "mm_encoder_outputs",
    "kwargs",
]


def test_the_arguments_of_transformers_call() -> None:
    """The class writes transformers' arguments out in its own ``forward``. A
    release that adds, removes or moves one fails here first."""
    theirs = list(inspect.signature(DiffusionGemmaForBlockDiffusion.forward).parameters)
    assert theirs == UPSTREAM_ARGUMENTS
    mine = inspect.signature(OwnDiffusionGemma.forward).parameters
    own = ["timestep", "latents", "self_condition"]
    assert list(mine) == [*UPSTREAM_ARGUMENTS[:-1], *own, "kwargs"]
    for name in own:
        assert mine[name].kind is inspect.Parameter.KEYWORD_ONLY, name


def test_the_initial_values_are_those_of_transformers_class() -> None:
    models = []
    for model_class in (DiffusionGemmaForBlockDiffusion, OwnDiffusionGemma):
        torch.manual_seed(3)
        models.append(model_class(copy.deepcopy(small.upstream().config)))
    theirs, mine = models
    assert_same_output(dict(mine.state_dict()), dict(theirs.state_dict()))
    assert_same_output(dict(mine.named_buffers()), dict(theirs.named_buffers()))


CAN_SET = """
import json, sys
import dlmkit.models, transformers
answers = {}
for module in sys.argv[1:]:
    model_class = sys.modules[module].DiffusionGemmaForBlockDiffusion
    answers[module] = [
        model_class._can_set_attn_implementation(),
        model_class._can_set_experts_implementation(),
    ]
print(json.dumps(answers))
"""


def _can_set(*modules: str) -> dict[str, list[bool]]:
    """The answers of the classes of ``modules``, asked in this order in a new
    interpreter: transformers keeps the answer on the class."""
    done = subprocess.run(
        [sys.executable, "-c", CAN_SET, *modules],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(done.stdout)


def test_the_implementations_can_be_set_whichever_class_is_asked_first() -> None:
    """transformers answers from the source of the module that defines the
    class. The reference is its own class, asked when nothing else was."""
    theirs, own = "transformers", "dlmkit.models"
    expected = _can_set(theirs)[theirs]
    assert _can_set(own) == {own: expected}
    assert _can_set(own, theirs) == {own: expected, theirs: expected}
    assert _can_set(theirs, own) == {theirs: expected, own: expected}


# --- transformers' call ----------------------------------------------------------


def _all_arguments(dtype: torch.dtype) -> dict[str, Any]:
    """A value for each argument of transformers' call but the cache and the
    encoder's image features."""
    prompt, generator = 5, torch.Generator().manual_seed(12)
    return {
        "input_ids": small.tokens(2, prompt, seed=10),
        "attention_mask": torch.ones(2, prompt, dtype=torch.long),
        "cache": None,
        "position_ids": torch.arange(prompt)[None],
        "decoder_input_ids": small.tokens(2, C, seed=11),
        "self_conditioning_logits": torch.randn(2, C, V, generator=generator).to(dtype),
        "self_conditioning_mask": torch.tensor([True, False]),
        "decoder_attention_mask": torch.ones(2, prompt + C, dtype=torch.long),
        "decoder_position_ids": torch.arange(prompt, prompt + C)[None],
        "mm_encoder_outputs": None,
    }


@pytest.mark.parametrize("form", ["positional", "keyword", "required", "cache"])
@pytest.mark.parametrize("return_dict", [None, True, False])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16], ids=str)
def test_without_a_timestep_the_call_is_transformers(
    form: str, return_dict: bool | None, dtype: torch.dtype
) -> None:
    """Every field of the output, its class and the cache in it."""
    upstream, own = pair(dtype)
    arguments = _all_arguments(dtype)
    options: dict[str, Any] = (
        {} if return_dict is None else {"return_dict": return_dict}
    )
    outputs = []
    for model in (upstream, own):
        given = dict(arguments)
        with torch.no_grad():
            if form == "positional":
                assert list(given) == UPSTREAM_ARGUMENTS[1:-1]
                out = model(*given.values(), **options)
            elif form == "required":
                names = ("input_ids", "decoder_input_ids")
                out = model(**{name: given[name] for name in names}, **options)
            else:
                if form == "cache":
                    text = model.config.get_text_config(decoder=True)
                    given["cache"] = DynamicCache(config=text)
                out = model(
                    **given, output_hidden_states=True, use_cache=True, **options
                )
        assert isinstance(out, tuple if return_dict is False else ModelOutput)
        outputs.append(out)
    theirs, mine = outputs
    assert_same_output(mine, theirs)


def _filled_cache(model: DiffusionGemmaForBlockDiffusion, seed: int) -> DynamicCache:
    """A cache that transformers' encoder has written three positions into."""
    cache = DynamicCache(config=model.config.get_text_config(decoder=True))
    with torch.no_grad():
        model.model.encoder(input_ids=small.tokens(2, 3, seed=seed), cache=cache)
    assert cache.get_seq_length() == 3
    return cache


@pytest.mark.parametrize("earlier", [False, True], ids=["alone", "with-earlier-name"])
@pytest.mark.parametrize(
    "given", ["omitted", "none", "cache", "positional-none", "positional-cache"]
)
def test_what_the_caller_gave_of_the_cache_reaches_transformers(
    given: str, earlier: bool
) -> None:
    """transformers takes ``past_key_values`` for ``cache`` only when the call
    has no ``cache``, and an explicit ``None`` is one. The output or the error,
    the warnings and both caches afterwards are those of transformers' class."""
    found = []
    for model in pair():
        cache = None if given.endswith("none") else _filled_cache(model, seed=30)
        old = _filled_cache(model, seed=31)
        inputs = small.tokens(2, 5, seed=10)
        arguments: list[Any] = [inputs]
        options: dict[str, Any] = {"decoder_input_ids": small.tokens(2, C, seed=11)}
        if given.startswith("positional"):
            arguments += [None, cache]
        elif given != "omitted":
            options["cache"] = cache
        if earlier:
            options["past_key_values"] = old
        error, out = None, None
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                out = model(*arguments, **options)
            except TypeError as raised:
                error = str(raised)
        messages = [(warning.category, str(warning.message)) for warning in caught]
        found.append((out, error, messages, cache, old))
    theirs, mine = found
    # What transformers does, so that the comparison is of different cases.
    twice = given.startswith("positional") and earlier
    assert (theirs[1] is not None) is twice
    assert [category for category, _ in theirs[2]] == [FutureWarning] * earlier
    used = theirs[4].get_seq_length() == 8
    assert used is (given == "omitted" and earlier)
    for name, one, other in zip(
        ("output", "error", "warnings", "cache", "past_key_values"),
        mine,
        theirs,
        strict=True,
    ):
        assert_same_output(one, other, name)


def test_the_function_of_the_class_takes_the_model_by_keyword() -> None:
    """``forward`` of the class, not of an object, with ``self=``: transformers'
    call, and DLMKit's, whose output is that of the model."""
    upstream, own = pair()
    arguments = {
        "input_ids": small.tokens(2, 5, seed=10),
        "decoder_input_ids": small.tokens(2, C, seed=11),
    }
    theirs_forward = cast(Any, DiffusionGemmaForBlockDiffusion.forward)
    own_forward = cast(Any, OwnDiffusionGemma.forward)
    with torch.no_grad():
        theirs = theirs_forward(self=upstream, **arguments)
        assert_same_output(own_forward(self=own, **arguments), theirs)
        assert_same_output(
            own_forward(self=own, **_dlmkit_call()), own(**_dlmkit_call())
        )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"max_new_tokens": 3 * C},
        {"do_sample": False},
        {"max_denoising_steps": 2, "eos_token_id": [1, 2, 3], "pad_token_id": 0},
    ],
    ids=["default", "three-canvases", "no-sampling", "eos"],
)
@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
@pytest.mark.parametrize(
    "dtype", [torch.float64, torch.float32, torch.bfloat16], ids=str
)
def test_generate_is_transformers(
    dtype: torch.dtype, prompt: int, options: dict[str, Any]
) -> None:
    upstream, own = pair(dtype)
    settings = {
        "max_new_tokens": 2 * C,
        "max_denoising_steps": 4,
        "eos_token_id": port_sampler.NO_EOS,
        "pad_token_id": None,
        **options,
    }
    outputs, states = [], []
    for model in (upstream, own):
        torch.manual_seed(40)
        outputs.append(
            cast(Any, model).generate(small.tokens(2, prompt, seed=9), **settings)
        )
        states.append(torch.get_rng_state())
    assert torch.equal(outputs[1].sequences, outputs[0].sequences)
    assert torch.equal(*states)


# --- the two calls ---------------------------------------------------------------


def _dlmkit_call() -> dict[str, Any]:
    clean, length = 5, 5 + C
    return {
        "input_ids": small.tokens(2, length, seed=20),
        "timestep": small.time(clean, length),
        "attention_mask": small.structure(clean, length).expand(2, 1, length, length),
        "position_ids": torch.arange(length)[None],
    }


@pytest.mark.parametrize(
    "extra",
    [*UPSTREAM_ARGUMENTS[5:-1], "output_hidden_states", "use_cache", "return_dict"],
)
def test_with_a_timestep_an_argument_of_transformers_call_is_refused(
    extra: str,
) -> None:
    _, own = pair()
    calls: list[str] = []
    for part in (own.model.encoder.language_model, own.model.decoder):
        part.register_forward_pre_hook(lambda *_: calls.append("ran"))
    value = {"mm_encoder_outputs": {}}.get(extra, torch.ones(1))
    with pytest.raises(TypeError, match=rf"does not take {extra}; without a timestep"):
        own(**_dlmkit_call(), **{extra: value})
    assert calls == []


@pytest.mark.parametrize("extra", ["latents", "self_condition"])
def test_without_a_timestep_an_argument_of_dlmkits_call_is_refused(extra: str) -> None:
    _, own = pair()
    with pytest.raises(ValueError, match=rf"^{extra} belongs to the DLMKit call of"):
        own(input_ids=small.tokens(2, 5, seed=20), **{extra: torch.zeros(2, 5, V)})


def test_a_hook_on_the_model_runs_once_in_a_prediction() -> None:
    """``predict`` calls the model, so its own hooks run, before and after."""
    _, own = pair()
    bound = own.default_method().bind(own)
    seen: list[object] = []
    own.register_forward_pre_hook(lambda *_: seen.append("before"))
    own.register_forward_hook(lambda _module, _args, out: seen.append(type(out)))
    with torch.no_grad():
        bound.predict(small.state(small.tokens(2, 5 + C, seed=20), 5))
    assert seen == ["before", DiffusionModelOutput]


def _logits_in_one_expression(model: nn.Module, hidden: Tensor) -> Tensor:
    """The output path as it was written before: one expression, with the soft
    cap read from the configuration."""
    network = cast(Any, model)
    cap = network.config.text_config.final_logit_softcapping
    return torch.tanh(network.lm_head(hidden).to(torch.float32) / cap) * cap


@pytest.mark.parametrize(
    "dtype", [torch.float64, torch.float32, torch.bfloat16], ids=str
)
def test_the_soft_cap_in_steps_has_the_value_and_gradient_of_one_expression(
    dtype: torch.dtype,
) -> None:
    """The steps are those of transformers' ``forward``; the values and the
    gradients of the input and of the output layer's weight are those of the
    one expression, bit for bit, with large logits among them."""
    _, own = pair(dtype)
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn(2, C, small.TEXT["hidden_size"], generator=generator)
    hidden = (hidden * torch.logspace(-2, 3, C)[None, :, None]).to(dtype)
    direction = torch.randn(2, C, V, generator=generator)
    found = []
    for path in (own._logits, lambda value: _logits_in_one_expression(own, value)):
        given = hidden.clone().requires_grad_()
        logits = path(given)
        assert logits.dtype == torch.float32
        weight = own.lm_head.weight
        found.append(
            (logits, *torch.autograd.grad((logits * direction).sum(), (given, weight)))
        )
    assert float(found[0][0].detach().abs().max()) == own.final_logit_softcapping
    assert bool((found[0][1] != 0).any()) and bool((found[0][2] != 0).any())
    for name, mine, before in zip(("value", "input", "weight"), *found, strict=True):
        assert_same_bits(mine.detach(), before.detach(), name)


@pytest.mark.parametrize(
    "dtype", [torch.float64, torch.float32, torch.bfloat16], ids=str
)
def test_the_soft_cap_at_its_boundary_is_that_of_one_expression(
    dtype: torch.dtype,
) -> None:
    """Logits before the cap that are exactly ``-cap`` and ``cap``, the nearest
    values of the dtype on both sides of each, and values far beyond."""
    _, own = pair(dtype)
    cap = torch.tensor(own.final_logit_softcapping, dtype=dtype)
    up, down = torch.tensor(torch.inf, dtype=dtype), torch.tensor(0.0, dtype=dtype)
    inside, beyond = torch.nextafter(cap, down), torch.nextafter(cap, up)
    assert inside < cap < beyond
    half = torch.stack([inside, cap, beyond, 4 * cap, 1000 * cap])
    before_cap = torch.cat([-half, half])
    # The output layer gives the logit ``hidden[0]`` for every token.
    with torch.no_grad():
        own.lm_head.weight.zero_()
        own.lm_head.weight[:, 0] = 1
    hidden = torch.zeros(1, len(before_cap), small.TEXT["hidden_size"], dtype=dtype)
    hidden[0, :, 0] = before_cap
    assert torch.equal(own.lm_head(hidden)[0, :, 0], before_cap)
    found = []
    for path in (own._logits, lambda value: _logits_in_one_expression(own, value)):
        given = hidden.clone().requires_grad_()
        logits = path(given)
        weight = own.lm_head.weight
        found.append((logits, *torch.autograd.grad(logits.sum(), (given, weight))))
    for name, mine, before in zip(("value", "input", "weight"), *found, strict=True):
        assert_same_bits(mine.detach(), before.detach(), name)
    # tanh(1) of the cap at the boundary, the cap far beyond it.
    values = found[0][0].detach()[0, :, 0]
    limit = torch.tensor(float(cap))
    assert_same_bits(values[6], torch.tanh(torch.tensor(1.0)) * limit, "cap")
    assert_same_bits(values[1], -values[6], "-cap")
    assert values[9] == limit and values[4] == -limit


# --- the declarations ------------------------------------------------------------


def test_the_default_method_is_the_preset_for_the_vocabulary() -> None:
    _, own = pair()
    declared, preset = own.default_method(), diffusion_gemma_method(vocab_size=V)
    for name in ("process", "parameterization", "objective"):
        assert to_config(getattr(declared, name)) == to_config(getattr(preset, name))
    assert declared.time_input == preset.time_input


def test_the_default_sampler_is_the_preset_for_the_configured_canvas() -> None:
    """The canvas is read from the configuration, as transformers' ``generate``
    reads it; every other setting is the preset's. With the published canvas it
    is the sampler of the checkpoint's row."""
    _, own = pair()
    assert list(inspect.signature(own.default_sampler).parameters) == []
    assert own.config.canvas_length == C != 256
    preset = DiffusionGemmaSampler(canvas_length=C)
    assert to_config(own.default_sampler()) == to_config(preset)
    assert to_config(diffusion_gemma_sampler(canvas_length=C)) == to_config(preset)
    own.config.canvas_length = 256
    (row,) = [row for row in CHECKPOINTS if row["model"] == NAME]
    published = to_config(made(row["sampler"], own))
    assert to_config(own.default_sampler()) == published
    assert published == to_config(DiffusionGemmaSampler())


def test_a_sampler_given_with_another_canvas_is_used_as_it_is() -> None:
    _, own = pair()
    sampler = DiffusionGemmaSampler(2, canvas_length=C - 2)
    out = sampler.sample(
        own,
        prompt_ids=small.tokens(1, 5, seed=1),
        seq_len=5 + C - 2,
        generator=torch.Generator().manual_seed(0),
    )
    assert out.tokens.shape == (1, 5 + C - 2)


class _OnePrompt(GenerationTask):
    """One prompt of five tokens and ``free`` positions after it."""

    def __init__(self, free: int) -> None:
        self.free = free

    def examples(self) -> Sequence[Mapping[str, Any]]:
        return [{"prompt": small.tokens(1, 5, seed=1)[0].tolist()}]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        length = 5 + self.free
        ids = torch.tensor(example["prompt"] + example["prompt"][:1] * self.free)
        return GenerationRequest(length, ids, torch.arange(length) < 5)

    def score(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokens: Tensor,
        *,
        lengths: Tensor | None = None,
    ) -> TaskScores:
        return TaskScores([{"length": float(tokens.shape[1])} for _ in examples])


def test_evaluate_uses_a_sampler_given_with_another_canvas_as_it_is() -> None:
    """The tokens are those of the same sampler called directly, on a length
    that its canvas divides and the configured one does not; the record holds
    its settings."""
    _, own = pair()
    sampler = DiffusionGemmaSampler(2, canvas_length=C - 2)
    task = _OnePrompt(free=C - 2)
    result = evaluate(
        own,
        task,
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        keep_tokens=True,
    )
    request = task.request(task.examples()[0])
    assert request.prompt_ids is not None and request.prompt_mask is not None
    direct = sampler.sample(
        own,
        prompt_ids=request.prompt_ids[None],
        prompt_mask=request.prompt_mask[None],
        seq_len=5 + C - 2,
        generator=torch.Generator().manual_seed(0),
    )
    assert result.tokens == direct.tokens.tolist()
    assert result.conditions["sampler"]["config"] == to_config(sampler)
    assert to_config(sampler) != to_config(own.default_sampler())


def test_a_configuration_without_a_canvas_is_refused_before_a_model_call() -> None:
    """transformers' configuration may leave ``canvas_length`` at ``None``; the
    default sampler does not put another length in its place."""
    _, own = pair()
    own.config.canvas_length = None

    def stop(*_: Any) -> None:
        raise AssertionError("the model was called")

    for module in own.modules():
        module.register_forward_pre_hook(stop)
    with pytest.raises(TypeError, match="canvas_length"):
        own.default_sampler()
    with pytest.raises(TypeError, match="canvas_length"):
        evaluate(own, _OnePrompt(free=C), generator=torch.Generator().manual_seed(0))


def test_the_default_sampler_agrees_with_the_recorded_published_settings() -> None:
    """Against the values recorded in the table, which were read once, by hand,
    from local copies of the pinned files; neither the files nor their digests
    are checked here. Every setting recorded of the generation configuration is
    the sampler's, but for the number of new tokens, which a sampler is given at
    each call and which is one canvas."""
    (row,) = [row for row in CHECKPOINTS if row["model"] == NAME]
    files = row["files"]
    assert all(len(files[name]["sha256"]) == 64 for name in files)
    config = files["config.json"]["values"]
    _, own = pair()
    own.config.canvas_length = config["canvas_length"]
    sampler = own.default_sampler()
    assert config["canvas_length"] == sampler.canvas_length == 256
    assert to_config(sampler) == to_config(diffusion_gemma_sampler())
    process: Any = diffusion_gemma_method().process
    assert config["text_config.vocab_size"] == process.vocab_size
    generation = dict(files["generation_config.json"]["values"])
    assert generation.pop("max_new_tokens") == sampler.canvas_length
    del generation["transformers_version"]
    assert generation == {
        "max_denoising_steps": sampler.num_steps,
        "t_min": sampler.t_min,
        "t_max": sampler.t_max,
        "sampler_config": {
            "_cls_name": "EntropyBoundSamplerConfig",
            "entropy_bound": sampler.entropy_bound,
        },
        "stability_threshold": sampler.stability_threshold,
        "confidence_threshold": sampler.confidence_threshold,
        "eos_token_id": sampler.eos_token_id,
        "pad_token_id": sampler.pad_token_id,
    }


def _itself(model: nn.Module) -> nn.Module:
    return model


def _data_parallel(model: nn.Module) -> nn.Module:
    """``DistributedDataParallel`` with one process, on the CPU."""
    return nn.parallel.DistributedDataParallel(model)


@pytest.mark.parametrize("wrap", [_itself, _data_parallel])
def test_the_model_alone_samples_as_with_the_method(
    wrap: Callable[[nn.Module], nn.Module], tmp_path: Path
) -> None:
    _, own = pair()
    prompt = small.tokens(2, 5, seed=21)
    sampler = DiffusionGemmaSampler(**port_sampler._options(3))

    def sample(model: nn.Module, **options: Any) -> tuple[Tensor, int | None, Tensor]:
        generator = torch.Generator().manual_seed(22)
        out = sampler.sample(
            model,
            prompt_ids=prompt,
            seq_len=5 + 2 * C,
            generator=generator,
            **options,
        )
        return out.tokens, out.nfe, generator.get_state()

    expected = sample(own, method=diffusion_gemma_method(vocab_size=V))
    if wrap is _data_parallel:
        init_process_group(
            "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
        )
    try:
        tokens, nfe, state = sample(wrap(own))
    finally:
        if wrap is _data_parallel:
            destroy_process_group()
    assert torch.equal(tokens, expected[0]) and nfe == expected[1]
    assert torch.equal(state, expected[2])


def test_a_subclass_that_overrides_forward_is_told_the_declaring_class() -> None:
    class Overriding(OwnDiffusionGemma):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return super().forward(*args, **kwargs)

    network = Overriding(small.upstream().config)
    declaration, why = _effective_capabilities(network, "forward")
    assert declaration == ()
    assert why == (
        f"Overriding overrides forward after {NAME} declared capabilities, so they "
        "do not hold for Overriding; declare capabilities on the overriding class to "
        "opt in."
    )
    for name in ("default_method", "default_sampler"):
        assert _effective_declaration(network, "forward", name)[0] == ()


def test_a_subclass_that_overrides_forward_is_not_evaluated_with_the_defaults() -> None:
    """Until it declares them again: each is refused by name, before the model
    is called."""

    class Overriding(OwnDiffusionGemma):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return super().forward(*args, **kwargs)

    class DeclaringTheMethod(Overriding):
        capabilities = OwnDiffusionGemma.capabilities

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return super().forward(*args, **kwargs)

        def default_method(self) -> Any:
            return super().default_method()

    class DeclaringBoth(DeclaringTheMethod):
        capabilities = OwnDiffusionGemma.capabilities

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return super().forward(*args, **kwargs)

        def default_method(self) -> Any:
            return super().default_method()

        def default_sampler(self) -> Any:
            return super().default_sampler()

    class Reached(Exception):
        pass

    def stop(*_: Any) -> None:
        raise Reached

    # A generation without a prompt: the sampler refuses it, once there is one.
    task = UnconditionalGeneration(num_samples=1, seq_len=256)
    for cls, error, reason in (
        (Overriding, TypeError, r"^evaluate needs method=.*Overriding overrides"),
        (
            DeclaringTheMethod,
            TypeError,
            r"^evaluate needs sampler=.*DeclaringTheMethod overrides forward",
        ),
        (DeclaringBoth, ValueError, r"^DiffusionGemmaSampler needs a prompt"),
    ):
        network = cls(small.upstream().config)
        network.register_forward_pre_hook(stop)
        with pytest.raises(error, match=reason):
            evaluate(network, task, generator=torch.Generator().manual_seed(0))


def test_transformers_class_is_told_to_load_dlmkits() -> None:
    """The two have one name, so the error says which one was given and where
    the other is."""
    upstream, _ = pair()
    with pytest.raises(TypeError) as raised:
        DiffusionGemmaSampler().sample(upstream, prompt_ids=small.tokens(1, 5, seed=1))
    message = str(raised.value)
    module = "transformers.models.diffusion_gemma.modeling_diffusion_gemma"
    assert (
        f"This {NAME} is the class of {module}; load the model with its subclass of "
        f"the same name, dlmkit.models.{NAME}.from_pretrained."
    ) in message


def test_another_class_without_declarations_gets_no_such_advice() -> None:
    class DDiTModel(nn.Module):
        """The name of a class of ``dlmkit.models``, which does not extend it."""

        def forward(self) -> None: ...

    for network in (DDiTModel(), nn.Linear(2, 2)):
        _, why = _effective_declaration(network, "forward", "default_method")
        assert "same name" not in why and "from_pretrained" not in why


# --- saving and loading ----------------------------------------------------------


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def test_the_two_classes_write_the_same_files_and_read_each_others(
    tmp_path: Path,
) -> None:
    """The configuration names the class of that name, so a file does not tell
    which of the two wrote it."""
    upstream, own = pair()
    upstream.save_pretrained(tmp_path / "theirs")
    own.save_pretrained(tmp_path / "own")
    mine, theirs = _files(tmp_path / "own"), _files(tmp_path / "theirs")
    assert mine == theirs
    assert "model.safetensors" in mine
    assert json.loads(mine["config.json"])["architectures"] == [NAME]
    with safe_open(tmp_path / "own" / "model.safetensors", framework="pt") as file:
        assert file.metadata() == {"format": "pt"}
    for model_class, source in (
        (OwnDiffusionGemma, "theirs"),
        (DiffusionGemmaForBlockDiffusion, "own"),
    ):
        read: Any = model_class.from_pretrained(
            tmp_path / source, output_loading_info=True
        )
        model, info = read
        assert type(model) is model_class
        assert not any(info.values()), info
        assert_same_output(dict(model.state_dict()), dict(own.state_dict()))


AUTO = """
import sys
from pathlib import Path
import transformers
if sys.argv[2] == "imported":
    import dlmkit.models
names = {
    "AutoModel": "DiffusionGemmaModel",
    "AutoModelForImageTextToText": "DiffusionGemmaForBlockDiffusion",
    "AutoModelForMultimodalLM": "DiffusionGemmaForBlockDiffusion",
}
for auto, name in names.items():
    model = getattr(transformers, auto).from_pretrained(sys.argv[1])
    assert type(model) is getattr(transformers, name), (auto, type(model))
assert ("dlmkit" in sys.modules) is (sys.argv[2] == "imported")
"""


@pytest.mark.parametrize("dlmkit", ["imported", "not-imported"])
def test_the_auto_classes_give_transformers_classes(
    dlmkit: str, tmp_path: Path
) -> None:
    """For a checkpoint DLMKit's class saved, whether DLMKit is imported or
    not."""
    pair()[1].save_pretrained(tmp_path)
    subprocess.run([sys.executable, "-c", AUTO, str(tmp_path), dlmkit], check=True)


def test_the_ways_to_the_class(tmp_path: Path) -> None:
    """``from_pretrained`` of DLMKit's class gives it; the three Auto classes of
    this model do not, in this process, where DLMKit is imported, and the
    samplers refuse what they give."""
    pair()[1].save_pretrained(tmp_path)
    assert type(OwnDiffusionGemma.from_pretrained(tmp_path)) is OwnDiffusionGemma
    for auto in (AutoModel, AutoModelForImageTextToText, AutoModelForMultimodalLM):
        model = auto.from_pretrained(tmp_path)
        assert not isinstance(model, OwnDiffusionGemma)
        for options in ({}, {"method": diffusion_gemma_method(vocab_size=V)}):
            with pytest.raises((TypeError, IncompatibleComponentsError)):
                DiffusionGemmaSampler(**port_sampler._options(3)).sample(
                    model,
                    prompt_ids=small.tokens(1, 5, seed=1),
                    seq_len=5 + C,
                    **cast(Any, options),
                )


def test_a_pickled_model_and_a_copy_keep_the_class_and_the_values() -> None:
    _, own = pair()
    for again in (pickle.loads(pickle.dumps(own)), copy.deepcopy(own)):
        assert type(again) is OwnDiffusionGemma
        assert again.lm_head.weight is again.model.decoder.embed_tokens.weight
        assert_same_output(dict(again.state_dict()), dict(own.state_dict()))
        state = small.state(small.tokens(2, 5 + C, seed=20), 5)
        method = own.default_method()
        with torch.no_grad():
            mine = method.bind(again).predict(state).logits
            before = method.bind(own).predict(state).logits
        assert_same_bits(cast(Tensor, mine), cast(Tensor, before), "logits")


def test_another_number_of_tokens_is_the_methods_too() -> None:
    """transformers' ``resize_token_embeddings`` sets ``vocab_size`` on the
    model, which the default method is built from."""
    _, own = pair()
    own.resize_token_embeddings(V + 3)
    assert own.vocab_size == V + 3
    assert own.config.get_text_config(decoder=True).vocab_size == V + 3
    bound = own.default_method().bind(own)
    with torch.no_grad():
        logits = bound.predict(small.state(small.tokens(2, 5 + C, seed=20), 5)).logits
    assert cast(Tensor, logits).shape == (2, 5 + C, V + 3)


def test_training_with_transformers_gradient_checkpointing() -> None:
    """transformers' call and its gradients in training mode, checkpointed."""
    upstream, own = pair()
    gradients = []
    for model in (upstream, own):
        model.train()
        model.activation_checkpointing_enable()
        out = model(
            input_ids=small.tokens(2, 5, seed=10),
            decoder_input_ids=small.tokens(2, C, seed=11),
            use_cache=True,
        )
        out.logits.square().sum().backward()
        gradients.append(
            {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        )
    assert len(gradients[0]) > 0
    assert_same_output(gradients[1], gradients[0])
