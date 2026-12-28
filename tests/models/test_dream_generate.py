"""``DreamModel.generate``, and the method and the sampler that the class
declares (``default_method()``, ``default_sampler()``).

``DreamModel`` reads the Dream and the DiffuCoder checkpoints, whose published
routines end their time grids at different values, and their configurations do
not tell which: ``eps`` is asked for wherever a sampler would be chosen, and never
filled in. With it, ``generate`` gives, bit for bit, what the sampler gives.
What every class with a ``generate`` shares (a declaration of something else, a
sampler of a user's own) is in ``test_llada_generate.py``. Small random models
on the CPU: nothing here says what the published weights generate."""

import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from torch.distributed.distributed_c10d import (
    destroy_process_group,
    init_process_group,
)
from torch.nn.parallel import DataParallel, DistributedDataParallel
from transformers import AutoModel, PreTrainedModel
from transformers.utils import ModelOutput

from dlmkit.evaluation import (
    HeldOutBatchOneLoss,
    MaskedLikelihoodBound,
    ScoreEntropyLikelihoodBound,
    UnconditionalGeneration,
    check_masked_bound,
    evaluate,
    masked_diffusion_nelbo,
    sweep_samplers,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    DiffusionMethod,
    diffucoder_sampler,
    dream_method,
    dream_sampler,
)
from dlmkit.models import DiffusionGenerateOutput, DreamConfig, DreamModel
from dlmkit.registry import to_config
from dlmkit.samplers import DreamSampler, StepSampler
from tests.baseline import inputs, weighted
from tests.support.bits import assert_same_bits, same_values
from tests.support.bound_methods import Counter
from tests.support.published_checkpoints import CHECKPOINTS, made

pytestmark = pytest.mark.filterwarnings("error")

MASK, PAD = inputs.MASK, inputs.PAD
DREAM, DIFFUCODER = 1e-3, 1e-12  # where the publishers' routines end the grid
PROMPT = torch.tensor([[5, 6, 7, 8, 9], [0, 0, 11, 12, 13], [0, 14, 15, 16, 17]])
VALID = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
NEW = 8

# The settings of generate, by the names of the sampler's arguments.
NAMES = {
    "eps": "eps",
    "steps": "num_steps",
    "algorithm": "algorithm",
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "algorithm_temperature": "algorithm_temperature",
}
# The settings of generate, and the sampler that they stand for, written out.
SETTINGS: dict[str, tuple[dict[str, Any], DreamSampler]] = {
    "dream": ({"eps": DREAM}, DreamSampler()),
    "diffucoder": ({"eps": DIFFUCODER}, DreamSampler(eps=1e-12)),
    "steps": ({"eps": DREAM, "steps": 4}, DreamSampler(4)),
    "few steps to a late end": ({"eps": 0.4, "steps": 4}, DreamSampler(4, eps=0.4)),
    "entropy": (
        {
            "eps": DIFFUCODER,
            "steps": 4,
            "algorithm": "entropy",
            "algorithm_temperature": 0.5,
            "temperature": 0.4,
            "top_p": 0.95,
        },
        DreamSampler(
            4,
            eps=1e-12,
            algorithm="entropy",
            algorithm_temperature=0.5,
            temperature=0.4,
            top_p=0.95,
        ),
    ),
    "a few tokens": (
        {"eps": DREAM, "steps": 4, "algorithm": "topk_margin", "top_k": 2},
        DreamSampler(4, algorithm="topk_margin", top_k=2),
    ),
    "every token": (
        {"eps": DREAM, "steps": 4, "temperature": 3.0, "top_k": 0},
        DreamSampler(4, temperature=3.0, top_k=None),
    ),
    "zeros": (
        {
            "eps": DREAM,
            "steps": 4,
            "algorithm": "maskgit_plus",
            "temperature": 0.0,
            "algorithm_temperature": 0.0,
        },
        DreamSampler(
            4,
            algorithm="maskgit_plus",
            temperature=0.0,
            algorithm_temperature=0.0,
        ),
    ),
}


def _model(cls: type[DreamModel] = DreamModel, shift: bool = True) -> DreamModel:
    """The baseline's small Dream as an instance of ``cls``."""
    network = weighted.dream(shift=shift).network
    assert isinstance(network, DreamModel)
    model = cls(cast(DreamConfig, network.config))
    model.load_state_dict(network.state_dict())
    return model.eval()


def _method() -> DiffusionMethod:
    return dream_method(mask_token_id=MASK)


def _generator(seed: int = 5) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _assert_same_output(actual: Any, expected: Any) -> None:
    """A result of ``generate`` against the sampler's."""
    assert_same_bits(actual.sequences, expected.tokens, "tokens")
    assert actual.nfe == expected.nfe
    assert_same_bits(actual.num_masked, expected.num_masked, "num_masked")
    assert actual.lengths is None and expected.lengths is None


# --- generate is the sampler's sample ---------------------------------------------


@pytest.mark.parametrize("shift", [True, False], ids=["shifted", "unshifted"])
@pytest.mark.parametrize("padded", [True, False], ids=["padded", "no mask"])
@pytest.mark.parametrize("name", list(SETTINGS))
def test_generate_gives_what_the_sampler_gives(
    name: str, padded: bool, shift: bool
) -> None:
    """The tokens, the counts and the state of the generator, with the method
    left out and written."""
    model, (settings, sampler) = _model(shift=shift), SETTINGS[name]
    mask = VALID if padded else None
    counted = Counter(model)
    mine = _generator()
    actual = model.generate(
        PROMPT,
        mask,
        max_new_tokens=NEW,
        generator=mine,
        return_dict_in_generate=True,
        **settings,
    )
    assert not isinstance(actual, Tensor)
    assert counted.calls == actual.nfe == sampler.num_steps
    cases: list[dict[str, Any]] = [{}, {"method": _method()}]
    for given in cases:
        theirs = _generator()
        expected = sampler.sample(
            model,
            prompt_ids=PROMPT,
            attention_mask=mask,
            seq_len=PROMPT.shape[1] + NEW,
            generator=theirs,
            **given,
        )
        _assert_same_output(actual, expected)
        assert torch.equal(mine.get_state(), theirs.get_state())


def test_the_settings_and_the_mask_reach_the_tokens() -> None:
    """The comparisons above are of different samplings: each setting alone
    changes the tokens, and so does leaving the padding's mask out."""
    model = _model()

    def tokens(mask: Tensor | None = VALID, **settings: Any) -> Tensor:
        settings = {"eps": DREAM, "steps": 4, "temperature": 0.02, **settings}
        ids = model.generate(
            PROMPT, mask, max_new_tokens=32, generator=_generator(), **settings
        )
        assert isinstance(ids, Tensor)
        return ids

    confident = {"algorithm": "entropy"}
    pairs: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        "eps": ({}, {"eps": 0.4}),
        "steps": ({}, {"steps": 5}),
        "algorithm": ({}, confident),
        "temperature": ({}, {"temperature": 0.5}),
        "top_p": ({}, {"top_p": 0.5}),
        "top_k": ({}, {"top_k": 2}),
        "algorithm_temperature": (
            confident,
            {**confident, "algorithm_temperature": 1.0},
        ),
        "mask": ({}, {"mask": None}),
    }
    for name, (one, other) in pairs.items():
        assert not torch.equal(tokens(**one), tokens(**other)), name


def test_a_top_k_of_zero_keeps_every_token_and_none_keeps_fifty() -> None:
    """On a vocabulary of more than 50 tokens, with nearly uniform
    probabilities."""
    model = _published_vocabulary()

    def tokens(**settings: Any) -> Tensor:
        options: dict[str, Any] = {"eps": DREAM, "steps": 2, **settings}
        ids = model.generate(
            PROMPT, VALID, max_new_tokens=NEW, generator=_generator(), **options
        )
        assert isinstance(ids, Tensor)
        return ids

    fifty = tokens()
    assert_same_bits(tokens(top_k=None), fifty, "tokens")
    assert_same_bits(tokens(top_k=50), fifty, "tokens")
    every = tokens(top_k=0)
    assert not torch.equal(every, fifty)
    expected = DreamSampler(2, top_k=None).sample(
        model,
        prompt_ids=PROMPT,
        attention_mask=VALID,
        seq_len=PROMPT.shape[1] + NEW,
        generator=_generator(),
    )
    assert_same_bits(every, expected.tokens, "tokens")


def test_the_ends_of_dream_and_of_diffucoder_are_different_grids() -> None:
    """The two values give different transfer probabilities, so a wrong one is
    another sampler, though few tokens show it."""
    device = torch.device("cpu")
    grids = [
        _model().default_sampler(eps=eps)._times(512, device)
        for eps in (DREAM, DIFFUCODER)
    ]
    assert not torch.equal(*grids)


def test_without_a_generator_torchs_default_one_is_drawn_from() -> None:
    model = _model()
    state = torch.get_rng_state()
    try:
        torch.manual_seed(3)
        actual = model.generate(PROMPT, max_new_tokens=4, eps=DREAM, steps=2)
        after = torch.get_rng_state()
        torch.manual_seed(3)
        expected = DreamSampler(2).sample(model, prompt_ids=PROMPT, seq_len=9)
        assert isinstance(actual, Tensor)
        assert_same_bits(actual, expected.tokens, "tokens")
        assert torch.equal(torch.get_rng_state(), after)
    finally:
        torch.set_rng_state(state)


def test_the_ids_alone_are_returned_unless_asked() -> None:
    """The prompt and the generated positions, at the full length."""
    model = _model()
    options: dict[str, Any] = {"max_new_tokens": NEW, "eps": DREAM, "steps": 4}
    ids = model.generate(PROMPT, VALID, generator=_generator(), **options)
    assert type(ids) is Tensor
    assert ids.shape == (3, PROMPT.shape[1] + NEW)
    assert torch.equal(ids[:, : PROMPT.shape[1]], PROMPT)
    output = model.generate(
        PROMPT, VALID, generator=_generator(), return_dict_in_generate=True, **options
    )
    assert type(output) is DiffusionGenerateOutput and isinstance(output, ModelOutput)
    assert_same_bits(output["sequences"], ids, "sequences")
    assert list(output.keys()) == ["sequences", "nfe", "num_masked"]
    assert output.lengths is None


def test_the_masks_left_are_counted() -> None:
    """A model that always prefers the mask token leaves every generated
    position masked, as the sampler does."""
    model = _model()

    def prefer_the_mask(module: object, args: object, output: Any) -> Any:
        output.logits = output.logits.clone()
        output.logits[..., MASK] = 100.0
        return output

    model.register_forward_hook(prefer_the_mask)
    options: dict[str, Any] = {"max_new_tokens": 4, "eps": DREAM, "steps": 2}
    output = model.generate(
        PROMPT, VALID, generator=_generator(), return_dict_in_generate=True, **options
    )
    assert not isinstance(output, Tensor)
    assert output.num_masked is not None
    assert output.num_masked.tolist() == [4, 4, 4]
    expected = DreamSampler(2).sample(
        model,
        prompt_ids=PROMPT,
        attention_mask=VALID,
        seq_len=9,
        generator=_generator(),
    )
    _assert_same_output(output, expected)


def test_the_model_is_bound_once(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model()
    bindings: list[Any] = []
    bind = DiffusionMethod.bind

    def recorded_bind(self: DiffusionMethod, given: nn.Module) -> Any:
        bindings.append(given)
        return bind(self, given)

    monkeypatch.setattr(DiffusionMethod, "bind", recorded_bind)
    model.generate(PROMPT, VALID, max_new_tokens=4, eps=DREAM, steps=2)
    assert len(bindings) == 1 and bindings[0] is model


def test_the_modes_are_restored_and_no_gradient_is_kept() -> None:
    model = _model()
    model.train()
    model.model.norm.eval()
    modes = [module.training for module in model.modules()]
    ids = model.generate(PROMPT, max_new_tokens=4, eps=DREAM, steps=2)
    assert isinstance(ids, Tensor) and not ids.requires_grad
    assert [module.training for module in model.modules()] == modes


# --- the end of the grid is asked for ------------------------------------------------


IDS = inputs.tokens(2, 8, seed=2)
GENERATION = UnconditionalGeneration(num_samples=3, seq_len=6)


def _refusal(call: Callable[[], object]) -> str:
    with pytest.raises(TypeError) as raised:
        call()
    return str(raised.value)


def test_a_sampler_is_never_chosen_between_the_two_publishers() -> None:
    """Left out or ``None``, in ``generate``, in the declaration and in the
    evaluation: the same message, which says which model has which value and
    names the two samplers, before the model is called or a number is drawn."""
    model = _model()
    counted = Counter(model)
    generator = _generator()
    before = generator.get_state()
    call = model.generate
    given: dict[str, Any] = {"max_new_tokens": 4, "generator": generator}
    messages = [
        _refusal(lambda: call(PROMPT, **given)),
        _refusal(lambda: call(PROMPT, eps=None, **given)),
        _refusal(lambda: call(PROMPT, steps=4, algorithm="entropy", **given)),
        _refusal(lambda: model.default_sampler()),
        _refusal(lambda: evaluate(model, GENERATION, generator=generator)),
        _refusal(
            lambda: evaluate(model, GENERATION, method=_method(), generator=generator)
        ),
    ]
    assert len(set(messages)) == 1
    for part in (
        "eps=0.001 for Dream",
        "eps=1e-12 for DiffuCoder",
        "sampler=dream_sampler()",
        "sampler=diffucoder_sampler()",
    ):
        assert part in messages[0], part
    assert counted.calls == 0
    assert torch.equal(generator.get_state(), before)


def test_the_length_is_asked_for() -> None:
    """Neither publisher's routine has a length of its own."""
    model = cast(Any, _model())
    counted = Counter(model)
    with pytest.raises(TypeError, match=r"missing 1 .* argument: 'max_new_tokens'"):
        model.generate(PROMPT, eps=DREAM)
    parameter = inspect.signature(model.generate).parameters["max_new_tokens"]
    assert parameter.default is parameter.empty
    assert counted.calls == 0


# --- the settings are those of the published checkpoints ----------------------------


ROWS = [row for row in CHECKPOINTS if row["model"] == "DreamModel"]
each_row = pytest.mark.parametrize("row", ROWS, ids=lambda row: row["name"])


def _eps(row: dict[str, Any]) -> float:
    """What the caller writes for the checkpoint, by its name."""
    return DIFFUCODER if row["name"].startswith("diffucoder") else DREAM


def _published_vocabulary() -> DreamModel:
    """A small random model whose other fields are the published ones."""
    torch.manual_seed(0)
    config = DreamConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    return cast(DreamModel, AutoModel.from_config(config))


@each_row
def test_with_its_eps_generate_runs_the_checkpoints_row(
    row: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The method and the sampler that ``generate`` runs, against the table of
    the known checkpoints. That the table agrees with the publisher is not
    shown here."""
    model = _published_vocabulary()
    ran: list[tuple[Any, Any]] = []

    class Stopped(Exception):
        pass

    def generate(self: DreamSampler, bound: Any, *args: Any, **options: Any) -> Any:
        ran.append((bound.method, self))
        raise Stopped

    monkeypatch.setattr(DreamSampler, "generate", generate)
    with pytest.raises(Stopped):
        model.generate(torch.tensor([[5, 6]]), max_new_tokens=2, eps=_eps(row))
    ((method, sampler),) = ran
    expected = made(row["method"], model)
    for part in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, part)) == to_config(getattr(expected, part))
    assert method.time_input == expected.time_input
    assert to_config(sampler) == to_config(made(row["sampler"], model))


@each_row
def test_the_recorded_published_files_do_not_tell_the_sampler(
    row: dict[str, Any],
) -> None:
    """Against the values recorded in the table, which were read once, by hand,
    from local copies of the pinned files; neither the files nor their digests
    are checked here. The mask token is the one the method uses. The recorded
    generation configurations, where they hold settings at all, hold the same
    ones for Dream and for DiffuCoder, other than the rows' samplers have: no
    default is read from them."""
    files = row["files"]
    assert all(len(files[name]["sha256"]) == 64 for name in files)
    config = files["config.json"]["values"]
    model = _published_vocabulary()
    assert config["mask_token_id"] == model.config.mask_token_id
    assert config["mask_token_id"] == made(row["method"], model).process.mask_token_id
    generation = files["generation_config.json"]["values"]
    assert not {"max_length", "max_new_tokens"} & set(generation)
    settings = {
        name: generation[name]
        for name in ("eps", "steps", "alg", "alg_temp", "temperature", "top_k", "top_p")
        if name in generation
    }
    if row["name"] == "dream-v0-base-7b":
        assert settings == {}
    else:
        assert settings == {
            "eps": 0.001,
            "steps": 512,
            "alg": "origin",
            "alg_temp": None,
            "temperature": 0.0,
            "top_k": None,
            "top_p": None,
        }


def test_the_declared_sampler_takes_generates_settings() -> None:
    model = _model()
    declared = model.default_sampler
    assert to_config(declared(eps=DREAM)) == to_config(dream_sampler())
    assert to_config(declared(eps=DIFFUCODER)) == to_config(diffucoder_sampler())
    for settings, sampler in SETTINGS.values():
        assert to_config(declared(**settings)) == to_config(sampler)
    parameters = inspect.signature(declared).parameters
    assert list(parameters) == list(NAMES)
    assert all(parameter.default is None for parameter in parameters.values())
    assert set(NAMES) < set(inspect.signature(model.generate).parameters)


def test_the_mask_token_is_read_from_the_configuration() -> None:
    model = _model()
    assert model.config.mask_token_id == MASK
    assert to_config(model.default_method().process) == to_config(_method().process)
    model.config.mask_token_id = 7
    assert cast(Any, model.default_method().process).mask_token_id == 7


# --- the entries with the method left out --------------------------------------------


def _small_sampler() -> DreamSampler:
    """At temperature 0, so that what the model is given shows in the tokens."""
    return DreamSampler(4, algorithm="entropy", temperature=0.0)


EVALUATIONS: dict[str, Callable[..., Any]] = {
    "generation": lambda model, **given: evaluate(
        model,
        GENERATION,
        sampler=diffucoder_sampler(),
        generator=_generator(),
        batch_size=2,
        keep_tokens=True,
        weights_sha256=True,
        **given,
    ),
    "held-out loss": lambda model, **given: evaluate(
        model,
        HeldOutBatchOneLoss(IDS.tolist(), num_replicates=2),
        generator=_generator(),
        **given,
    ),
    "likelihood": lambda model, **given: evaluate(
        model,
        MaskedLikelihoodBound(IDS.tolist(), num_time_samples=2),
        generator=_generator(),
        **given,
    ),
}


@pytest.mark.parametrize("name", list(EVALUATIONS))
def test_the_record_is_that_of_the_method_written(name: str) -> None:
    run, model = EVALUATIONS[name], _model()
    expected = run(model, method=_method()).to_json()
    assert run(model).to_json() == expected
    conditions = json.loads(expected)["conditions"]
    components = conditions["model"]["components"]
    assert components["process"]["config"]["mask_token_id"] == MASK
    if name == "generation":
        assert "1e-12" in json.dumps(conditions["sampler"])


def test_the_other_entries_give_what_they_give_with_the_method() -> None:
    model = _model()

    def swept(**given: Any) -> Any:
        samplers = {"a": _small_sampler()}
        result = sweep_samplers(model, GENERATION, samplers, seed=3, **given)
        return result.results["a"].to_json()

    def bound(**given: Any) -> Any:
        return vars(
            masked_diffusion_nelbo(
                model, IDS, num_time_samples=2, generator=_generator(), **given
            )
        )

    assert swept() == swept(method=_method())
    assert same_values(bound(), bound(method=_method()))
    check_masked_bound(model)


def test_an_entry_that_the_family_cannot_use_refuses_alike() -> None:
    """Dream predicts no score, whichever way the method comes."""
    model = _model()
    task = ScoreEntropyLikelihoodBound(IDS.tolist(), num_time_samples=2)
    counted = Counter(model)
    messages = []
    cases: list[dict[str, Any]] = [{}, {"method": _method()}]
    for given in cases:
        with pytest.raises(IncompatibleComponentsError) as raised:
            evaluate(model, task, generator=_generator(), **given)
        messages.append(str(raised.value))
    assert messages[0] == messages[1]
    assert counted.calls == 0


def test_the_step_form_keeps_its_method_when_it_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``StepSampler.sample`` without a method builds no default: it binds the
    very object that ``scheduler`` holds, the default or one with another mask
    token, which gives other tokens."""
    built: list[Any] = []
    bound: list[Any] = []
    declared, bind = DreamModel.default_method, DiffusionMethod.bind

    def default_method(self: DreamModel) -> DiffusionMethod:
        built.append(declared(self))
        return built[-1]

    def recorded_bind(self: DiffusionMethod, model: nn.Module) -> Any:
        bound.append(self)
        return bind(self, model)

    model = _model()
    options: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": 13}
    other = dream_method(mask_token_id=20)
    expected = [
        _small_sampler().sample(model, method=m, generator=_generator(), **options)
        for m in (_method(), other)
    ]
    assert not torch.equal(expected[0].tokens, expected[1].tokens)
    monkeypatch.setattr(DreamModel, "default_method", default_method)
    monkeypatch.setattr(DiffusionMethod, "bind", recorded_bind)
    cases: list[dict[str, Any]] = [{}, {"method": other}]
    for given, wanted in zip(cases, expected, strict=True):
        built.clear()
        scheduler = _small_sampler().scheduler(model, **given)
        assert len(built) == (0 if given else 1)
        held = other if given else built[0]
        bound.clear()
        output = StepSampler(scheduler).sample(model, generator=_generator(), **options)
        assert len(built) == (0 if given else 1)
        assert bound and all(method is held for method in bound)
        assert_same_bits(output.tokens, wanted.tokens, "tokens")
        assert output.num_masked is not None and wanted.num_masked is not None
        assert_same_bits(output.num_masked, wanted.num_masked, "num_masked")


# --- wrapped models ------------------------------------------------------------------


@pytest.fixture
def process_group(tmp_path: Path) -> Iterator[None]:
    """A one-process gloo group, destroyed afterwards."""
    init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        yield
    finally:
        destroy_process_group()


@pytest.mark.usefixtures("process_group")
@pytest.mark.parametrize("wrap", [DataParallel, DistributedDataParallel])
def test_the_method_is_read_inside_a_wrapper_and_the_calls_go_through_it(
    wrap: Callable[[nn.Module], nn.Module],
) -> None:
    inner = _model()
    wrapper = wrap(inner)
    counted = Counter(wrapper)
    options: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": 13}
    expected = _small_sampler().sample(inner, generator=_generator(), **options)
    assert counted.calls == 0
    actual = _small_sampler().sample(wrapper, generator=_generator(), **options)
    assert_same_bits(actual.tokens, expected.tokens, "tokens")
    assert counted.calls == expected.nfe == 4

    record = EVALUATIONS["generation"](wrapper).to_json()
    assert record == EVALUATIONS["generation"](wrapper, method=_method()).to_json()
    calls = counted.calls
    assert calls > 4
    # The sampler is not chosen inside a wrapper either.
    refused = _refusal(lambda: evaluate(wrapper, GENERATION, generator=_generator()))
    assert refused == _refusal(lambda: inner.default_sampler())
    assert counted.calls == calls
    # These wrappers pass no method on, as for any transformers model.
    assert not hasattr(wrapper, "generate")


# --- subclasses ----------------------------------------------------------------------


class Inheriting(DreamModel):
    """The same computation: the defaults hold."""


class Overriding(DreamModel):
    """Another ``forward`` than the one the defaults were declared for."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


class DeclaringTheMethod(Overriding):
    def default_method(self) -> Any:
        return super().default_method()


class DeclaringBoth(DeclaringTheMethod):
    # A class of one publisher's models: it knows the end of its grid.
    def default_sampler(self) -> Any:  # ty: ignore[incompatible-method-override]
        return DreamSampler(4, eps=DIFFUCODER)


def test_a_subclass_with_the_same_computation_has_the_defaults() -> None:
    ids = [
        _model(cls).generate(
            PROMPT, max_new_tokens=4, eps=DREAM, steps=2, generator=_generator()
        )
        for cls in (DreamModel, Inheriting)
    ]
    assert isinstance(ids[0], Tensor) and isinstance(ids[1], Tensor)
    assert_same_bits(ids[1], ids[0], "tokens")


@pytest.mark.parametrize(
    ("cls", "reason"),
    [
        (Overriding, r"Overriding has no default_method.*Overriding overrides forward"),
        (
            DeclaringTheMethod,
            r"DeclaringTheMethod has no default_sampler.*Overriding overrides forward",
        ),
    ],
)
def test_a_subclass_that_computes_something_else_does_not_generate(
    cls: type[DreamModel], reason: str
) -> None:
    """Its parent's defaults are not used without a word; the sampler takes the
    model with a method."""
    model = _model(cls)
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"^generate uses .*{reason}") as raised:
        model.generate(PROMPT, max_new_tokens=4, eps=DREAM)
    assert "sampler.sample(model, method=method, ...)" in str(raised.value)
    with pytest.raises(TypeError, match=r"^evaluate needs sampler="):
        evaluate(model, GENERATION, method=_method(), generator=_generator())
    assert counted.calls == 0
    options: dict[str, Any] = {"method": _method(), "prompt_ids": PROMPT}
    _small_sampler().sample(model, seq_len=9, **options)
    assert counted.calls == 4


def test_the_entries_refuse_a_subclass_that_computes_something_else() -> None:
    model = _model(Overriding)
    counted = Counter(model)
    with pytest.raises(TypeError, match=r"^sample needs method="):
        _small_sampler().sample(model, prompt_ids=PROMPT, seq_len=9)
    assert counted.calls == 0


def test_a_subclass_of_one_publishers_models_can_declare_its_sampler() -> None:
    """It then needs no ``eps``, in ``generate`` and in the evaluation."""
    model = _model(DeclaringBoth)
    output = model.generate(PROMPT, max_new_tokens=4, return_dict_in_generate=True)
    assert not isinstance(output, Tensor)
    assert output.nfe == 4
    record = evaluate(model, GENERATION, generator=_generator()).to_json()
    assert "1e-12" in json.dumps(json.loads(record)["conditions"]["sampler"])


# --- what is refused -----------------------------------------------------------------


REFUSED: dict[str, tuple[dict[str, Any], type[Exception], str]] = {
    "a length of None": ({"max_new_tokens": None}, TypeError, "max_new_tokens"),
    "zero": ({"max_new_tokens": 0}, ValueError, "max_new_tokens"),
    "not an integer": ({"max_new_tokens": 2.0}, TypeError, "max_new_tokens"),
    "too long": (
        {"max_new_tokens": 100_000},
        ValueError,
        "longer than|max_position_embeddings",
    ),
    "an end of zero": ({"eps": 0.0}, ValueError, r"^eps must be in \(0, 1\)"),
    "an end of one": ({"eps": 1}, ValueError, r"^eps must be in \(0, 1\)"),
    "an end in words": ({"eps": "dream"}, TypeError, "eps"),
    "steps": ({"steps": 0}, ValueError, "num_steps"),
    "algorithm": ({"algorithm": "random"}, ValueError, "algorithm must be one of"),
    "temperature": ({"temperature": -1.0}, ValueError, "temperature"),
    "top_p": ({"top_p": 0.0}, ValueError, "top_p"),
    "top_k": ({"top_k": -1}, ValueError, "top_k"),
    "a false top_k": ({"top_k": False}, TypeError, "top_k"),
    "a real top_k": ({"top_k": 0.0}, TypeError, "top_k"),
    "algorithm_temperature": (
        {"algorithm_temperature": -1.0},
        ValueError,
        "algorithm_temperature",
    ),
    "one row's ids": ({"input_ids": PROMPT[0]}, ValueError, "^input_ids must be"),
    "a list": ({"input_ids": PROMPT.tolist()}, TypeError, "^input_ids must be"),
    "a mask token": ({"input_ids": torch.full((1, 3), MASK)}, ValueError, "mask token"),
    "a mask's shape": ({"attention_mask": VALID[:, 1:]}, ValueError, "attention_mask"),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_a_wrong_value_is_refused_before_the_model_runs(name: str) -> None:
    given, error, message = REFUSED[name]
    model = _model()
    counted = Counter(model)
    generator = _generator()
    before = generator.get_state()
    options: dict[str, Any] = {
        "input_ids": PROMPT,
        "max_new_tokens": 4,
        "eps": DREAM,
        "generator": generator,
        **given,
    }
    with pytest.raises(error, match=message):
        model.generate(**options)
    assert counted.calls == 0
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize(
    "name",
    [
        "eos_token_id",
        "pad_token_id",
        "generation_config",
        "max_length",
        "logits_processor",
        "stopping_criteria",
        "streamer",
        "num_beams",
        "num_return_sequences",
        "do_sample",
        "method",
        "sampler",
        "num_steps",
        "alg",
        "alg_temp",
    ],
)
def test_an_argument_that_is_not_taken_is_a_type_error(name: str) -> None:
    """Also with the value that would change nothing."""
    model = _model()
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        model.generate(PROMPT, max_new_tokens=4, eps=DREAM, **cast(Any, {name: None}))
    assert counted.calls == 0


def test_the_length_and_the_settings_are_keywords() -> None:
    model = cast(Any, _model())
    with pytest.raises(TypeError, match="positional"):
        model.generate(PROMPT, VALID, 4, eps=DREAM)
    with pytest.raises(TypeError, match="positional"):
        model.default_sampler(DREAM)


# --- transformers' side ---------------------------------------------------------------


def test_the_model_is_not_one_of_transformers_generation(tmp_path: Path) -> None:
    """No ``GenerationMixin``: no generation configuration is attached, saved or
    read, also not the end of the grid that the published files hold, and the
    model that is read back generates the same."""
    assert not [c for c in DreamModel.__mro__ if "GenerationMixin" in c.__name__]
    model = _model()
    assert not model.can_generate()
    assert getattr(model, "generation_config", None) is None
    names = set(vars(model))
    options: dict[str, Any] = {"max_new_tokens": NEW, "eps": DIFFUCODER, "steps": 4}
    ids = model.generate(PROMPT, VALID, generator=_generator(), **options)
    assert set(vars(model)) == names
    model.save_pretrained(tmp_path)
    assert not (tmp_path / "generation_config.json").exists()
    saved = (tmp_path / "config.json").read_text(encoding="utf-8")
    assert not {"steps", "eps", "sampler"} & set(json.loads(saved))

    # A file beside the weights changes nothing.
    settings = {"max_new_tokens": 1, "temperature": 0.0, "eps": 0.001}
    (tmp_path / "generation_config.json").write_text(json.dumps(settings))
    again = AutoModel.from_pretrained(tmp_path)
    assert type(again) is DreamModel and isinstance(again, PreTrainedModel)
    read = again.generate(PROMPT, VALID, generator=_generator(), **options)
    assert isinstance(ids, Tensor) and isinstance(read, Tensor)
    assert_same_bits(read, ids, "tokens")
    with pytest.raises(TypeError, match="for DiffuCoder"):
        again.generate(PROMPT, VALID, max_new_tokens=NEW)


IMPORTS = """
{first}
import torch
from dlmkit.models import DreamConfig, DreamModel

config = DreamConfig(
    vocab_size=16, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
    num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=16,
    mask_token_id=15, pad_token_id=0, bos_token_id=0, eos_token_id=0,
)
ids = DreamModel(config).generate(
    torch.tensor([[1, 2]]), max_new_tokens=2, eps=1e-3, steps=1
)
assert ids.shape == (1, 4)
"""


@pytest.mark.parametrize(
    "first",
    ["import dlmkit.models.dream.modeling_dream", "import dlmkit.methods"],
)
def test_no_order_of_the_imports_makes_a_circle(first: str) -> None:
    """The model's module and that of the presets need each other."""
    run = subprocess.run(
        [sys.executable, "-c", IMPORTS.format(first=first)],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
