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
from collections.abc import Callable, Iterator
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

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import diffusion_gemma_method
from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma
from dlmkit.models import DiffusionModelOutput
from dlmkit.protocols import _effective_capabilities, _effective_declaration
from dlmkit.registry import to_config
from dlmkit.samplers import DiffusionGemmaSampler
from tests.samplers import test_diffusion_gemma_sampler as port_sampler
from tests.support import small_diffusion_gemma as small
from tests.support.bits import assert_same_bits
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
import sys
from transformers import DiffusionGemmaForBlockDiffusion as Theirs
from dlmkit.models import DiffusionGemmaForBlockDiffusion as Own
for model_class in (Own, Theirs) if sys.argv[1] == "own" else (Theirs, Own):
    assert model_class._can_set_attn_implementation()
    assert model_class._can_set_experts_implementation()
"""


@pytest.mark.parametrize("first", ["own", "transformers"])
def test_the_implementations_can_be_set_whichever_class_is_asked_first(
    first: str,
) -> None:
    """transformers answers from the source of the module that defines the
    class, and keeps the answer on the class: a new interpreter has none."""
    subprocess.run([sys.executable, "-c", CAN_SET, first], check=True)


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


def test_the_earlier_name_of_the_cache_is_taken_as_transformers_takes_it() -> None:
    """transformers renames ``past_key_values`` when ``cache`` is not given."""
    upstream, own = pair()
    written = []
    for model in (upstream, own):
        cache = DynamicCache(config=model.config.get_text_config(decoder=True))
        with torch.no_grad(), pytest.warns(FutureWarning, match="past_key_values"):
            model(
                input_ids=small.tokens(2, 5, seed=10),
                decoder_input_ids=small.tokens(2, C, seed=11),
                past_key_values=cache,
            )
        assert cache.get_seq_length() == 5
        written.append(cache)
    assert_same_output(written[1], written[0])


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
def test_generate_is_transformers(prompt: int, options: dict[str, Any]) -> None:
    upstream, own = pair()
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


# --- the declarations ------------------------------------------------------------


def test_the_default_method_is_the_preset_for_the_vocabulary() -> None:
    _, own = pair()
    declared, preset = own.default_method(), diffusion_gemma_method(vocab_size=V)
    for name in ("process", "parameterization", "objective"):
        assert to_config(getattr(declared, name)) == to_config(getattr(preset, name))
    assert declared.time_input == preset.time_input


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
    assert _effective_declaration(network, "forward", "default_method")[0] == ()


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
