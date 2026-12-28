"""The entries that take the model: ``sampler.sample(model, method=method,
...)``, ``sampler.scheduler(model, method=method)`` and
``StepSampler.sample(model, method=method, ...)``. They give, bit for bit, what
the entries for extensions give with the same model and method bound; a class
may declare a default method, and one that does not is refused; the step form is
bound to the pair of the model and the method."""

import copy
import gc
import os
import pickle
import subprocess
import sys
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from torch.nn.parallel import DataParallel

import dlmkit.samplers
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    mdlm_method,
)
from dlmkit.models import (
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerModel,
)
from dlmkit.samplers import (
    ConfidenceUnmaskingSampler,
    GaussianAncestralSampler,
    MaskedAncestralSampler,
    Sampler,
    SamplerOutput,
    StepSampler,
)
from dlmkit.schedules import LinearTimeGrid
from tests.baseline import inputs, weighted
from tests.support.bound_families import FAMILIES
from tests.support.bound_methods import Counter
from tests.support.comparisons import assert_same, assert_same_samples

# --- every sampler on every family ------------------------------------------------


def _masked() -> dict[str, Sampler]:
    return {
        **inputs.ddit_mdlm_samplers(),
        "confidence": ConfidenceUnmaskingSampler(5),
        "interpolating": inputs.bound_sampler(),
    }


def _uniform() -> dict[str, Sampler]:
    return {
        **{f"analytic/{k}": s for k, s in inputs.analytic_samplers().items()},
        **{f"dtype/{k}": s for k, s in inputs.interpolating_samplers(None).items()},
        **{
            f"float64/{k}": s
            for k, s in inputs.interpolating_samplers("float64").items()
        },
    }


SAMPLERS: dict[str, Callable[[], dict[str, Any]]] = {
    "transformer": _masked,
    "mdlm": _masked,
    "bd3lm": inputs.block_samplers,
    "llada": lambda: {**inputs.llada_samplers(), "ancestral": _masked()["ancestral"]},
    "dream": lambda: {
        name: sampler
        for name, sampler in inputs.dream_samplers().items()
        if name not in ("default", "diffucoder")  # 512 steps each
    },
    "nemotron": inputs.nemotron_samplers,
    "diffusion_gemma": inputs.diffusion_gemma_samplers,
    "flung": lambda: {
        name: sampler for name, (sampler, _) in inputs.flung_samplers().items()
    },
    "sigma": inputs.sigma_samplers,
    "sedd": inputs.analytic_samplers,
    "sedd_uniform": inputs.analytic_samplers,
    "sedd_noeos": inputs.analytic_samplers,
    "udlm": _uniform,
    "duo": _uniform,
    "gaussian": inputs.gaussian_samplers,
    "gaussian_velocity": inputs.gaussian_samplers,
    "embedding_flow": inputs.embedding_flow_samplers,
    "elf": inputs.elf_samplers,
    # The other two last steps are refused for an absorbing process.
    "d3pm": lambda: {
        name: sampler
        for name, sampler in inputs.interpolating_samplers(None).items()
        if name in ("to_zero", "denoise")
    },
    "d3pm_uniform": lambda: inputs.interpolating_samplers(None),
}
NO_STEP_FORM = ("diffusion_gemma", "flung", "nemotron", "sigma")
CASES = [(family, name) for family in SAMPLERS for name in SAMPLERS[family]()]


def test_the_cases_cover_every_family_and_every_built_in_sampler() -> None:
    assert SAMPLERS.keys() == FAMILIES.keys()
    public = {
        value
        for name in dlmkit.samplers.__all__
        if isinstance(value := getattr(dlmkit.samplers, name), type)
        and issubclass(value, Sampler)
        and value is not Sampler
    }
    assert {type(SAMPLERS[f]()[name]) for f, name in CASES} == public


def _canvas(family: str, name: str) -> dict[str, Any]:
    if family == "flung":
        length = inputs.flung_samplers()[name][1]
        rows: dict[str, Any] = {"batch_size": 1}
        if length:
            rows = {"prompt_ids": inputs.tokens(1, length, seed=1)}
        new = SAMPLERS[family]()[name].max_new_tokens
        return {**rows, "seq_len": length + new}
    if family == "sigma":
        new = inputs.SIGMA_NEW_TOKENS
        return {"prompt_ids": inputs.tokens(1, 3, seed=1), "seq_len": 3 + new}
    if family == "diffusion_gemma":
        length = 5 + 2 * inputs.CANVAS
        return {"prompt_ids": inputs.tokens(2, 5, seed=1), "seq_len": length}
    if family in ("bd3lm", "nemotron"):
        length = 4 if family == "bd3lm" else 3
        prompt = inputs.tokens(2, length, seed=1)
        return {"prompt_ids": prompt, "seq_len": length + 8}
    if FAMILIES[family].takes_a_prompt:
        return {"prompt_ids": inputs.tokens(2, 2, seed=1), "seq_len": 10}
    return {"batch_size": 2, "seq_len": 10}


def _drawn(
    call: Callable[..., SamplerOutput], *given: Any, **options: Any
) -> tuple[SamplerOutput, Tensor]:
    generator = torch.Generator().manual_seed(7)
    return call(*given, generator=generator, **options), generator.get_state()


@pytest.mark.parametrize(
    ("family", "name"), CASES, ids=[f"{family}-{name}" for family, name in CASES]
)
def test_the_entry_gives_what_the_bound_entry_gives(family: str, name: str) -> None:
    """The tokens, the final state, the counts, the lengths and the generator's
    state, bit for bit, with the same number of calls of the model; the models
    are two of the same seed, in training mode, which is restored."""
    sampler = SAMPLERS[family]()[name]
    mine, theirs = FAMILIES[family].build(3), FAMILIES[family].build(3)
    canvas = _canvas(family, name)
    network, method = mine.model.train(), mine.method
    counted, reference = Counter(network), Counter(theirs.model)

    actual = _drawn(sampler.sample, network, method=method, **copy.deepcopy(canvas))
    expected = _drawn(sampler.sample_bound, theirs, **copy.deepcopy(canvas))

    assert_same_samples(actual, expected)
    assert_same(actual[0].final_state, expected[0].final_state, "final_state")
    assert counted.calls == reference.calls == actual[0].nfe
    assert network.training


def _has_a_step_form(family: str, name: str) -> bool:
    return not (family in NO_STEP_FORM or name.endswith(("/cached", "greedy")))


STEP_CASES = [case for case in CASES if _has_a_step_form(*case)]


@pytest.mark.parametrize(
    ("family", "name"),
    STEP_CASES,
    ids=[f"{family}-{name}" for family, name in STEP_CASES],
)
def test_the_step_form_of_the_pair_gives_what_the_bound_one_gives(
    family: str, name: str
) -> None:
    sampler = SAMPLERS[family]()[name]
    mine, theirs = FAMILIES[family].build(3), FAMILIES[family].build(3)
    canvas = _canvas(family, name)
    network, method = mine.model, mine.method
    counters = (Counter(network), Counter(theirs.model))

    def run(call: Callable[..., SamplerOutput], *given: Any, **options: Any) -> Any:
        """The sample, and how often the model was called for it."""
        before = sum(counter.calls for counter in counters)
        drawn = _drawn(call, *given, **copy.deepcopy(canvas), **options)
        return drawn, sum(counter.calls for counter in counters) - before

    loop = StepSampler(sampler.scheduler(network, method=method))
    actual = run(loop.sample, network, method=method)
    without = run(loop.sample, network)
    bound = StepSampler(sampler.scheduler_bound(theirs))
    expected, calls = run(bound.sample_bound, theirs)
    own_loop = run(sampler.sample_bound, theirs)

    assert calls == expected[0].nfe
    for found, found_calls in (actual, without, own_loop):
        assert_same_samples(found, expected)
        assert_same(found[0].final_state, expected[0].final_state, "final_state")
        assert found_calls == calls


@pytest.mark.parametrize("family", NO_STEP_FORM)
def test_a_sampler_without_a_step_form_says_so_through_the_entry(family: str) -> None:
    bound = FAMILIES[family].build(3)
    sampler = next(iter(SAMPLERS[family]().values()))
    with pytest.raises(ValueError, match="has no step form"):
        sampler.scheduler(bound.model, method=bound.method)


# --- the default method of a class ------------------------------------------------


class Declaring(TransformerModel):
    """A class that declares MDLM's method."""

    built = 0

    def default_method(self) -> DiffusionMethod:
        type(self).built += 1
        return mdlm_method(mask_token_id=inputs.MASK)


class Inheriting(Declaring):
    """The same computation: the declaration holds."""


class Overriding(Declaring):
    """Another ``forward`` than the one the declaration was made for."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


class DeclaringAgain(Overriding):
    def default_method(self) -> DiffusionMethod:
        return super().default_method()


class OptingOut(Declaring):
    default_method = None  # the opt-out


class Misdeclaring(TransformerModel):
    def default_method(self) -> Any:
        return "mdlm"


def _small(cls: type[TransformerModel], seed: int = 0) -> TransformerModel:
    torch.manual_seed(seed)
    return cls(inputs.transformer_network()).eval()


def _sampler() -> MaskedAncestralSampler:
    return MaskedAncestralSampler(LinearTimeGrid(4))


def _method() -> DiffusionMethod:
    return mdlm_method(mask_token_id=inputs.MASK)


CANVAS: dict[str, Any] = {"batch_size": 2, "seq_len": 6}


@pytest.mark.parametrize("cls", [Declaring, Inheriting, DeclaringAgain])
@pytest.mark.parametrize("wrap", [lambda model: model, DataParallel])
def test_the_default_of_the_class_is_used_when_method_is_left_out(
    cls: type[Declaring], wrap: Callable[[nn.Module], nn.Module]
) -> None:
    """Read from the model inside its wrapper, while the calls go through the
    wrapper; built anew for each call and not kept by the model."""
    inner = _small(cls)
    model = wrap(inner)
    names = set(vars(inner)) | set(inner.state_dict())
    expected = _drawn(_sampler().sample, model, method=_method(), **CANVAS)
    counted = Counter(model)

    assert_same_samples(_drawn(_sampler().sample, model, **CANVAS), expected)
    assert counted.calls == expected[0].nfe
    loop = StepSampler(_sampler().scheduler(model))
    assert_same_samples(_drawn(loop.sample, model, **CANVAS), expected)
    assert set(vars(inner)) | set(inner.state_dict()) == names


def test_a_given_method_is_used_and_no_default_is_built() -> None:
    model = _small(Declaring)
    before = Declaring.built
    method = mdlm_method(mask_token_id=3)
    output, _ = _drawn(_sampler().sample, model, method=method, **CANVAS)
    assert not bool((output.tokens == 3).any())  # the mask token of the method given
    StepSampler(_sampler().scheduler(model, method=method)).sample(model, **CANVAS)
    assert Declaring.built == before


ENTRIES: dict[str, Callable[..., Any]] = {
    "sample": lambda model, **method: _sampler().sample(model, **method, **CANVAS),
    "scheduler": lambda model, **method: _sampler().scheduler(model, **method),
    "step sample": lambda model, **method: StepSampler(FromScratch()).sample(
        model, **method, **CANVAS
    ),
}


READS_A_DEFAULT = ["sample", "scheduler"]
"""The entries that read the default of the class; the loop does not (it uses
the method that its step form was built with)."""


class FromScratch:
    """A scheduler with the required members only, built for no model."""

    def __init__(self) -> None:
        self.timesteps = torch.empty(0)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.timesteps = torch.tensor([1.0, 0.5], device=device)

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> Any:
        return dlmkit.samplers.StepOutput(prev_sample=model_output.argmax(-1))


@pytest.mark.parametrize("entry", READS_A_DEFAULT)
@pytest.mark.parametrize(
    ("cls", "why"),
    [
        (TransformerModel, "TransformerModel declares no default_method on its class"),
        (Overriding, "Overriding overrides forward after Declaring declared"),
        (OptingOut, "OptingOut has no default method"),
    ],
)
def test_a_class_without_a_default_is_refused_before_the_model_is_called(
    entry: str, cls: type[TransformerModel], why: str
) -> None:
    model = _small(cls)
    counted = Counter(model)
    generator = torch.random.get_rng_state()
    with pytest.raises(TypeError, match=r"needs method=\.\.\.: ") as raised:
        ENTRIES[entry](model)
    assert why in str(raised.value)
    assert "none is guessed from the configuration or the checkpoint" in str(
        raised.value
    )
    assert counted.calls == 0
    assert torch.equal(torch.random.get_rng_state(), generator)
    # With a method, from the same state of the default generator.
    found = ENTRIES[entry](model, method=_method())
    if entry == "scheduler":
        assert found.model.model is model
        return
    torch.random.set_rng_state(generator)
    expected = _sampler().sample_bound(_method().bind(model), **CANVAS)
    assert_same(found.tokens, expected.tokens, "tokens")


@pytest.mark.parametrize("entry", READS_A_DEFAULT)
def test_a_default_on_the_instance_declares_nothing(entry: str) -> None:
    model = _small(TransformerModel)
    model.__dict__["default_method"] = _method
    with pytest.raises(TypeError, match="attribute on the instance"):
        ENTRIES[entry](model)


@pytest.mark.parametrize("entry", READS_A_DEFAULT)
def test_a_compiled_wrapper_has_no_default(entry: str) -> None:
    """The wrapper is not removed."""
    compiled = cast(nn.Module, torch.compile(_small(Declaring), backend="eager"))
    with pytest.raises(TypeError, match=r"needs method=.*OptimizedModule"):
        ENTRIES[entry](compiled)


COMPILED = """
import torch

from dlmkit.methods import mdlm_method
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from tests.baseline import inputs, weighted

model = weighted.transformer_mdlm(seed=0).network.eval()
compiled = torch.compile(model, backend="eager")
calls = []
model.head.register_forward_hook(lambda *_: calls.append(None))
method = mdlm_method(mask_token_id=inputs.MASK)
sampler = MaskedAncestralSampler(LinearTimeGrid(4))


def tokens(call, *given, **options):
    generator = torch.Generator().manual_seed(7)
    return call(
        *given, batch_size=2, seq_len=6, generator=generator, **options
    ).tokens


expected = tokens(sampler.sample_bound, method.bind(compiled))
assert torch.equal(tokens(sampler.sample, compiled, method=method), expected)
assert torch.equal(tokens(sampler.sample, model, method=method), expected)
assert calls
"""


def test_a_compiled_model_samples_with_a_method() -> None:
    """In a process of its own: the first call of a compiled module replaces
    ``nn.Module.__init__`` for the rest of the process."""
    root = Path(__file__).parents[2]
    path = os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])
    run = subprocess.run(
        [sys.executable, "-c", COMPILED],
        env={**os.environ, "PYTHONPATH": path.rstrip(os.pathsep)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("entry", READS_A_DEFAULT)
def test_a_default_that_is_not_a_method_is_refused(entry: str) -> None:
    with pytest.raises(TypeError, match=r"default_method\(\) must return a Diffusion"):
        ENTRIES[entry](_small(Misdeclaring))


# --- what the entries refuse ------------------------------------------------------


class HandMade:
    """The four members of ``SamplingModel`` and nothing else."""

    def __init__(self, bound: BoundMethod) -> None:
        self.process = bound.process
        self.representation = bound.representation
        self.parameterization = bound.parameterization
        self.predict = bound.predict


class HandMadeModule(nn.Module):
    def __init__(self, bound: BoundMethod) -> None:
        super().__init__()
        self.process = bound.process
        self.representation = bound.representation
        self.parameterization = bound.parameterization

    def predict(self, state: Any) -> Any:
        raise AssertionError("not called")


@pytest.mark.parametrize("entry", list(ENTRIES))
@pytest.mark.parametrize("given", [True, False], ids=["method", "no method"])
@pytest.mark.parametrize(
    "make",
    [
        lambda bound: bound,
        DataParallel,
        lambda bound: torch.compile(bound, backend="eager"),
        lambda bound: torch.compile(DataParallel(bound), backend="eager"),
        HandMade,
        lambda bound: "llada",
    ],
    ids=["bound", "wrapped", "compiled", "both", "hand-made", "name"],
)
def test_what_is_not_a_model_is_sent_to_the_bound_entry(
    entry: str, given: bool, make: Callable[[BoundMethod], Any]
) -> None:
    bound = _method().bind(_small(Declaring))
    name = f"{entry.split()[-1]}_bound"
    options = {"method": _method()} if given else {}
    with pytest.raises(TypeError, match=name):
        ENTRIES[entry](make(bound), **options)


@pytest.mark.parametrize("entry", READS_A_DEFAULT)
def test_a_hand_made_module_without_a_method_is_sent_to_the_bound_entry(
    entry: str,
) -> None:
    made = HandMadeModule(_method().bind(_small(Declaring)))
    with pytest.raises(TypeError, match=f"needs method=.*{entry}_bound"):
        ENTRIES[entry](made)


class Coinciding(TransformerModel):
    """A model that happens to have the names of ``SamplingModel``'s members."""

    process = parameterization = representation = None

    def predict(self, state: Any) -> Any:
        raise AssertionError("the method predicts, not the model")


class CoincidingAndDeclaring(Coinciding):
    def default_method(self) -> DiffusionMethod:
        return _method()


def test_a_model_with_a_sampling_models_names_is_bound_to_the_method_given() -> None:
    """The names alone do not make it a hand-made sampling model: a method
    given for it, or declared by its class, says that it is a network."""
    expected = _drawn(
        _sampler().sample, _small(TransformerModel), method=_method(), **CANVAS
    )
    model = _small(Coinciding)
    found = _drawn(_sampler().sample, model, method=_method(), **CANVAS)
    assert_same_samples(found, expected)
    loop = StepSampler(_sampler().scheduler(model, method=_method()))
    assert_same_samples(_drawn(loop.sample, model, **CANVAS), expected)
    declaring = _small(CoincidingAndDeclaring)
    assert_same_samples(_drawn(_sampler().sample, declaring, **CANVAS), expected)


class Holding(TransformerModel):
    """A user's module with a child under the name that ``torch.compile``
    gives to the module inside its wrapper."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._orig_mod = _method().bind(_small(TransformerModel))


def test_a_child_named_as_in_a_compiled_wrapper_does_not_make_a_model_bound() -> None:
    model = _small(Holding)
    assert _method().bind(model).model is model
    expected = _drawn(_sampler().sample_bound, _method().bind(model), **CANVAS)
    found = _drawn(_sampler().sample, model, method=_method(), **CANVAS)
    assert_same_samples(found, expected)


RAW = r"call .*sample\(model, method=method\).*scheduler\(model, method=method\)"


@pytest.mark.parametrize(
    ("family", "name"), CASES, ids=[f"{family}-{name}" for family, name in CASES]
)
def test_a_raw_model_is_sent_from_the_bound_entries_to_the_others(
    family: str, name: str
) -> None:
    bound, sampler = FAMILIES[family].build(3), SAMPLERS[family]()[name]
    counted = Counter(bound.model)
    canvas = _canvas(family, name)
    with pytest.raises(TypeError, match=RAW):
        sampler.sample_bound(cast(Any, bound.model), **canvas)
    with pytest.raises(TypeError, match=RAW):
        sampler.check(cast(Any, bound.model))
    if family in NO_STEP_FORM or name.endswith("/cached"):
        # Nothing to guard: the refusal of the step form itself, for any model.
        with pytest.raises(ValueError, match="step form") as raw:
            sampler.scheduler_bound(cast(Any, bound.model))
        with pytest.raises(ValueError, match="step form") as given:
            sampler.scheduler_bound(bound)
        assert str(raw.value) == str(given.value)
    else:
        with pytest.raises(TypeError, match=RAW):
            sampler.scheduler_bound(cast(Any, bound.model))
    if _has_a_step_form(family, name):
        loop = StepSampler(sampler.scheduler(bound.model, method=bound.method))
        with pytest.raises(TypeError, match=RAW):
            loop.sample_bound(cast(Any, bound.model), **canvas)
    assert counted.calls == 0


@pytest.mark.parametrize("name", ["sample", "scheduler"])
def test_a_sampler_that_defines_an_entry_is_refused_when_its_class_is_made(
    name: str,
) -> None:
    """The evaluation calls ``sample_bound`` and an extension's caller
    ``scheduler_bound``; both would pass by the override."""

    def own(self: Any, model: Any, **options: Any) -> Any:
        raise AssertionError("not called")

    with pytest.raises(TypeError, match=f"Old defines {name}.*{name}_bound"):
        type("Old", (MaskedAncestralSampler,), {name: own})
    mixin = type("Mixin", (), {name: own})
    with pytest.raises(TypeError, match=f"Mixed defines {name}.*{name}_bound"):
        type("Mixed", (mixin, MaskedAncestralSampler), {})
    assert type("New", (MaskedAncestralSampler,), {f"{name}_bound": own})


@pytest.mark.parametrize("wrap", [lambda bound: bound, DataParallel])
def test_a_bound_model_is_not_bound_again(wrap: Callable[..., nn.Module]) -> None:
    bound = _method().bind(_small(TransformerModel))
    with pytest.raises(TypeError, match="already bound to a method"):
        _method().bind(wrap(bound))


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_the_method_is_a_method_given_by_keyword(entry: str) -> None:
    model = _small(Declaring)
    with pytest.raises(TypeError, match="method must be a DiffusionMethod, got str"):
        ENTRIES[entry](model, method="mdlm")
    with pytest.raises(TypeError, match="positional argument"):
        cast(Any, _sampler().sample)(model, _method(), **CANVAS)
    with pytest.raises(TypeError, match="positional argument"):
        cast(Any, _sampler().scheduler)(model, _method())
    with pytest.raises(TypeError, match="positional argument"):
        cast(Any, StepSampler(FromScratch()).sample)(model, _method(), **CANVAS)


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_the_checks_of_bind_and_of_the_sampler_are_the_entrys(entry: str) -> None:
    """The errors that ``bind`` and the bound entry raise, with their
    messages."""
    model = _small(TransformerModel)
    wrong = mdlm_method(mask_token_id=inputs.VOCAB + 5)
    with pytest.raises(IncompatibleComponentsError) as expected:
        wrong.bind(model)
    with pytest.raises(IncompatibleComponentsError) as found:
        ENTRIES[entry](model, method=wrong)
    assert str(found.value) == str(expected.value)

    family = FAMILIES["gaussian"].build(3)
    if entry == "step sample":
        return
    with pytest.raises(IncompatibleComponentsError) as expected:
        _sampler().check(family)
    with pytest.raises(IncompatibleComponentsError) as found:
        ENTRIES[entry](family.model, method=family.method)
    assert str(found.value) == str(expected.value)


# --- a model made by hand ---------------------------------------------------------


@pytest.mark.parametrize("family", ["transformer", "gaussian", "sedd"])
def test_a_hand_made_model_passes_the_bound_entries(family: str) -> None:
    """An object with neither ``model`` nor ``method``, through the sampler and
    its step form, gives what the bound object gives."""
    bound = FAMILIES[family].build(3)
    made = HandMade(bound)
    sampler = next(iter(SAMPLERS[family]().values()))
    canvas = {"batch_size": 2, "seq_len": 10}
    bound.eval()
    expected = _drawn(sampler.sample_bound, bound, **canvas)
    assert_same_samples(_drawn(sampler.sample_bound, made, **canvas), expected)
    loop = StepSampler(sampler.scheduler_bound(made))
    assert_same_samples(_drawn(loop.sample_bound, made, **canvas), expected)


# --- how often the model is bound -------------------------------------------------


@pytest.mark.parametrize("steps", [2, 9])
def test_the_loop_form_binds_once_and_the_step_form_twice_for_any_steps(
    steps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Sampler.sample`` binds in the call. ``StepSampler.sample`` binds in the
    call, and its step form once more when the run starts. Neither binds in a
    step."""
    model, method = _small(TransformerModel), _method()
    sampler = MaskedAncestralSampler(LinearTimeGrid(steps))
    loop = StepSampler(sampler.scheduler(model, method=method))
    bindings = []
    original = DiffusionMethod.bind

    def bind(self: DiffusionMethod, given: nn.Module) -> BoundMethod:
        bindings.append(given)
        return original(self, given)

    monkeypatch.setattr(DiffusionMethod, "bind", bind)
    assert sampler.sample(model, method=method, **CANVAS).nfe == steps
    assert len(bindings) == 1
    bindings.clear()
    assert loop.sample(model, method=method, **CANVAS).nfe == steps
    assert len(bindings) == 2


# --- the step form and its pair ---------------------------------------------------


def test_a_method_written_in_the_call_is_held_by_the_step_form() -> None:
    model = _small(TransformerModel)
    loop = StepSampler(_sampler().scheduler(model, method=_method()))
    gc.collect()
    expected = _drawn(_sampler().sample, model, method=_method(), **CANVAS)
    assert_same_samples(_drawn(loop.sample, model, **CANVAS), expected)


def test_the_loop_uses_the_method_of_the_step_form_over_the_default() -> None:
    model, method = _small(Declaring), mdlm_method(mask_token_id=3)
    loop = StepSampler(_sampler().scheduler(model, method=method))
    before = Declaring.built
    expected = _drawn(_sampler().sample, model, method=method, **CANVAS)
    assert_same_samples(_drawn(loop.sample, model, **CANVAS), expected)
    assert Declaring.built == before


def test_the_step_form_refuses_another_model_or_method() -> None:
    model, method = _small(TransformerModel), _method()
    loop = StepSampler(_sampler().scheduler(model, method=method))
    counted = Counter(model)
    other = _small(TransformerModel)
    counted_other = Counter(other)
    with pytest.raises(ValueError, match="built for another model"):
        loop.sample(other, **CANVAS)
    with pytest.raises(ValueError, match="built for another model"):
        loop.sample(DataParallel(model), **CANVAS)
    with pytest.raises(ValueError, match="built with another method"):
        loop.sample(model, method=_method(), **CANVAS)
    with pytest.raises(ValueError, match="built with another method"):
        loop.sample(model, method=method.swap(), **CANVAS)
    assert counted.calls == counted_other.calls == 0
    # The same pair, bound by the caller, is the same pair.
    expected = _drawn(_sampler().sample, model, method=method, **CANVAS)
    found = _drawn(loop.sample_bound, method.bind(model), **CANVAS)
    assert_same_samples(found, expected)


def test_the_step_form_of_a_bound_object_needs_that_object() -> None:
    model, method = _small(Declaring), _method()
    bound = method.bind(model)
    loop = StepSampler(_sampler().scheduler_bound(bound))
    expected = _drawn(_sampler().sample_bound, bound, **CANVAS)
    assert_same_samples(_drawn(loop.sample_bound, bound, **CANVAS), expected)
    with pytest.raises(ValueError, match="built for another model"):
        loop.sample_bound(method.bind(model), **CANVAS)
    with pytest.raises(ValueError, match=r"scheduler_bound\(bound\)"):
        loop.sample(model, **CANVAS)
    with pytest.raises(ValueError, match="built for another model"):
        loop.sample(model, method=method, **CANVAS)


def test_the_step_form_of_a_pair_does_not_keep_the_model_alive() -> None:
    model = _small(TransformerModel)
    method = _method()
    scheduler = _sampler().scheduler(model, method=method)
    StepSampler(scheduler).sample(model, **CANVAS)
    alive = weakref.ref(model)
    del model
    gc.collect()
    assert alive() is None
    with pytest.raises(RuntimeError, match="no longer exists"):
        scheduler.set_timesteps()
    with pytest.raises(RuntimeError, match="no longer exists"):
        StepSampler(scheduler).sample(_small(TransformerModel), **CANVAS)


@pytest.mark.parametrize("copied", [copy.copy, copy.deepcopy])
def test_a_copied_step_form_is_of_the_same_pair(copied: Callable[..., Any]) -> None:
    model, method = _small(TransformerModel), _method()
    scheduler = cast(Any, _sampler().scheduler(model, method=method))
    other = copied(scheduler)
    assert other.diffusion_method is method
    assert other.model.model is model
    expected = _drawn(StepSampler(scheduler).sample, model, **CANVAS)
    assert_same_samples(
        _drawn(StepSampler(other).sample, model, method=method, **CANVAS), expected
    )
    with pytest.raises(TypeError, match="cannot be pickled"):
        pickle.dumps(scheduler)


def test_a_representation_replaced_on_the_model_is_read_at_the_next_run() -> None:
    bound = weighted.gaussian(3, "x0")
    model, method = cast(Any, bound.model), bound.method
    sampler = GaussianAncestralSampler(LinearTimeGrid(4))
    loop = StepSampler(sampler.scheduler(model, method=method))
    before = _drawn(loop.sample, model, **CANVAS)
    torch.manual_seed(1)
    width = model.representation.embedding_dim
    model.representation = EmbeddingRepresentation(
        EmbeddingRepresentationConfig(model.representation.vocab_size, width)
    )
    after = _drawn(loop.sample, model, **CANVAS)
    assert_same_samples(after, _drawn(sampler.sample, model, method=method, **CANVAS))
    final_state = after[0].final_state
    assert final_state is not None
    with torch.no_grad():
        decoded = model.representation.decode(final_state)
    assert torch.equal(after[0].tokens, decoded)
    assert not torch.equal(after[0].tokens, before[0].tokens)


def test_a_model_that_stops_fitting_is_refused_at_the_next_run() -> None:
    bound = weighted.gaussian(3, "x0")
    model, method = cast(Any, bound.model), bound.method
    sampler = GaussianAncestralSampler(LinearTimeGrid(4))
    scheduler = sampler.scheduler(model, method=method)
    model.representation = nn.Identity()
    with pytest.raises(IncompatibleComponentsError):
        scheduler.set_timesteps()


class Slotted(FromScratch):
    """An extension's step form that takes no new attribute."""

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        if name != "timesteps":
            raise AttributeError(name)
        super().__setattr__(name, value)


class Carrying(FromScratch):
    def __init__(self, method: DiffusionMethod) -> None:
        super().__init__()
        self.diffusion_method = method


class OwnStepForm(MaskedAncestralSampler):
    """A sampler of one's own whose step form is not a ``BoundScheduler``."""

    carries = False

    def scheduler_bound(self, bound: Any) -> Any:
        self.check(bound)
        return Carrying(bound.method) if self.carries else Slotted()


class CarryingStepForm(OwnStepForm):
    carries = True


def test_a_step_form_of_ones_own_is_returned_as_it_is_and_needs_the_method() -> None:
    """Nothing is written to it, and the loop does not use the default of the
    class in its place: the form may have been built with another method."""
    model, method = _small(Declaring), mdlm_method(mask_token_id=3)
    form = OwnStepForm(LinearTimeGrid(2)).scheduler(model, method=method)
    assert type(form) is Slotted
    assert not hasattr(form, "diffusion_method")
    before = Declaring.built
    counted = Counter(model)
    with pytest.raises(TypeError, match=r"needs method=.*Slotted.*diffusion_method"):
        StepSampler(form).sample(model, **CANVAS)
    assert counted.calls == 0
    found = _drawn(StepSampler(form).sample, model, method=method, **CANVAS)
    assert Declaring.built == before
    expected = _drawn(
        StepSampler(FromScratch()).sample_bound, method.bind(model), **CANVAS
    )
    assert_same_samples(found, expected)


def test_a_step_form_of_ones_own_may_carry_its_method() -> None:
    model, method = _small(Declaring), mdlm_method(mask_token_id=3)
    form = CarryingStepForm(LinearTimeGrid(2)).scheduler(model, method=method)
    before = Declaring.built
    found = _drawn(StepSampler(form).sample, model, **CANVAS)
    assert Declaring.built == before
    expected = _drawn(StepSampler(form).sample, model, method=method, **CANVAS)
    assert_same_samples(found, expected)
