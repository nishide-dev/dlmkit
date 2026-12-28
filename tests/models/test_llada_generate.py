"""``LLaDAModelLM.generate``, and the method and the sampler that the class
declares as its defaults (``default_method()``, ``default_sampler()``).

``generate`` gives, bit for bit, what the sampler gives with the declared
defaults; the entries of the samplers and of the evaluation give the same with
the defaults left out as with them written; a subclass that computes something
else does not get them; what ``generate`` does not take is refused before the
model runs. Small random models on the CPU: nothing here says what the
published weights generate."""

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
from dlmkit.methods import DiffusionMethod, llada_method, llada_sampler
from dlmkit.models import DiffusionGenerateOutput, LLaDAConfig, LLaDAModelLM
from dlmkit.registry import to_config
from dlmkit.samplers import LLaDASampler, StepSampler
from tests.baseline import inputs, weighted
from tests.support.bits import assert_same_bits, same_values
from tests.support.bound_methods import Counter
from tests.support.published_checkpoints import CHECKPOINTS, made

pytestmark = pytest.mark.filterwarnings("error")

MASK, PAD = inputs.MASK, inputs.PAD
PROMPT = torch.tensor([[5, 6, 7, 8, 9], [0, 0, 11, 12, 13], [0, 14, 15, 16, 17]])
VALID = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
NEW = 8

# The settings of generate, by the names of the sampler's arguments.
NAMES = {
    "steps": "num_steps",
    "block_length": "block_length",
    "temperature": "temperature",
    "remasking": "remasking",
    "cfg_scale": "cfg_scale",
    "confidence_eos_token_id": "confidence_eos_token_id",
}
SETTINGS: dict[str, dict[str, Any]] = {
    "defaults": {},
    "steps": {"steps": 4},
    "blocks": {"steps": 8, "block_length": 2, "temperature": 0.7},
    "random": {"steps": 4, "remasking": "random"},
    "guidance": {"steps": 4, "cfg_scale": 1.5, "temperature": 0.5},
    "eos confidence": {"steps": 4, "confidence_eos_token_id": [1, 2]},
    "zeros": {"steps": 4, "temperature": 0.0, "cfg_scale": 0.0},
}


def _model(cls: type[LLaDAModelLM] = LLaDAModelLM) -> LLaDAModelLM:
    """The baseline's small LLaDA as an instance of ``cls``."""
    network = weighted.llada().network
    assert isinstance(network, LLaDAModelLM)
    model = cls(network.config)
    model.load_state_dict(network.state_dict())
    return model.eval()


def _method() -> Any:
    return llada_method(mask_token_id=MASK)


def _sampler(settings: dict[str, Any]) -> LLaDASampler:
    """The sampler that ``settings`` of generate stand for, written out."""
    return LLaDASampler(**{NAMES[name]: value for name, value in settings.items()})


def _generator(seed: int = 5) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _assert_same_output(actual: Any, expected: Any) -> None:
    """A result of ``generate`` against the sampler's."""
    assert_same_bits(actual.sequences, expected.tokens, "tokens")
    assert actual.nfe == expected.nfe
    assert_same_bits(actual.num_masked, expected.num_masked, "num_masked")
    assert actual.lengths is None and expected.lengths is None


# --- generate is the sampler's sample ---------------------------------------------


@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("name", list(SETTINGS))
def test_generate_gives_what_the_sampler_gives(name: str, padded: bool) -> None:
    """The tokens, the counts and the state of the generator, with the method
    left out and written."""
    model, settings = _model(), SETTINGS[name]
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
    assert counted.calls == actual.nfe
    for given in ({}, {"method": _method()}):
        theirs = _generator()
        expected = _sampler(settings).sample(
            model,
            prompt_ids=PROMPT,
            attention_mask=mask,
            seq_len=PROMPT.shape[1] + NEW,
            generator=theirs,
            **given,
        )
        _assert_same_output(actual, expected)
        assert torch.equal(mine.get_state(), theirs.get_state())


def test_the_settings_reach_the_tokens() -> None:
    """The comparisons above are of different samplings, also from the
    default's."""
    model = _model()

    def tokens(**settings: Any) -> Tensor:
        ids = model.generate(
            PROMPT, VALID, max_new_tokens=NEW, generator=_generator(), **settings
        )
        assert isinstance(ids, Tensor)
        return ids

    default = tokens()
    for name in ("steps", "blocks", "random", "guidance"):
        assert not torch.equal(tokens(**SETTINGS[name]), default), name


def test_without_a_generator_torchs_default_one_is_drawn_from() -> None:
    model = _model()
    state = torch.get_rng_state()
    try:
        torch.manual_seed(3)
        actual = model.generate(PROMPT, max_new_tokens=4, steps=2, temperature=0.8)
        after = torch.get_rng_state()
        torch.manual_seed(3)
        expected = LLaDASampler(2, temperature=0.8).sample(
            model, prompt_ids=PROMPT, seq_len=9
        )
        assert isinstance(actual, Tensor)
        assert_same_bits(actual, expected.tokens, "tokens")
        assert torch.equal(torch.get_rng_state(), after)
    finally:
        torch.set_rng_state(state)


def test_the_ids_alone_are_returned_unless_asked() -> None:
    """The prompt and the generated positions, at the full length."""
    model = _model()
    options: dict[str, Any] = {"max_new_tokens": NEW, "steps": 4}
    ids = model.generate(PROMPT, VALID, **options)
    assert type(ids) is Tensor
    assert ids.shape == (3, PROMPT.shape[1] + NEW)
    assert torch.equal(ids[:, : PROMPT.shape[1]], PROMPT)
    output = model.generate(PROMPT, VALID, return_dict_in_generate=True, **options)
    assert type(output) is DiffusionGenerateOutput and isinstance(output, ModelOutput)
    assert_same_bits(output["sequences"], ids, "sequences")


def test_the_output_has_every_attribute_and_leaves_none_out_of_the_mapping() -> None:
    output = _model().generate(
        PROMPT, max_new_tokens=4, steps=2, return_dict_in_generate=True
    )
    assert not isinstance(output, Tensor)
    assert list(output.keys()) == ["sequences", "nfe", "num_masked"]
    assert output.lengths is None
    assert output.nfe == 2
    assert output.num_masked is not None and output.num_masked.shape == (3,)
    assert len(output.to_tuple()) == 3


def test_the_masks_left_are_counted() -> None:
    """A model that always prefers the mask token leaves every position
    masked, as the sampler does."""
    model = _model()

    def prefer_the_mask(module: object, args: object, output: Any) -> Any:
        output.logits = output.logits.clone()
        output.logits[..., MASK] = 100.0
        return output

    model.register_forward_hook(prefer_the_mask)
    options: dict[str, Any] = {"max_new_tokens": 4, "steps": 2}
    output = model.generate(PROMPT, VALID, return_dict_in_generate=True, **options)
    assert not isinstance(output, Tensor)
    assert output.num_masked is not None
    assert output.num_masked.tolist() == [4, 4, 4]
    expected = LLaDASampler(2).sample(
        model, prompt_ids=PROMPT, attention_mask=VALID, seq_len=9
    )
    _assert_same_output(output, expected)


def test_the_modes_are_restored_and_no_gradient_is_kept() -> None:
    model = _model()
    model.train()
    model.model.transformer.ln_f.eval()
    modes = [module.training for module in model.modules()]
    ids = model.generate(PROMPT, max_new_tokens=4, steps=2)
    assert isinstance(ids, Tensor) and not ids.requires_grad
    assert [module.training for module in model.modules()] == modes


# --- the settings are those of the published checkpoints ----------------------------


ROWS = [row for row in CHECKPOINTS if row["model"] == "LLaDAModelLM"]


def _published_vocabulary() -> LLaDAModelLM:
    """A small random model whose other fields are the published ones."""
    torch.manual_seed(0)
    config = LLaDAConfig(d_model=32, n_layers=1, n_heads=4, mlp_hidden_size=48)
    return cast(LLaDAModelLM, AutoModel.from_config(config))


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["name"])
def test_the_defaults_are_those_of_the_checkpoints_row(
    row: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The method and the sampler that ``generate`` runs, against the table of
    the known checkpoints. That the table agrees with the publisher is not
    shown here."""
    model = _published_vocabulary()
    ran: list[tuple[Any, Any]] = []
    original = LLaDASampler.generate

    def generate(self: LLaDASampler, bound: Any, *args: Any, **options: Any) -> Any:
        ran.append((bound.method, self))
        return original(self, bound, *args, **options)

    monkeypatch.setattr(LLaDASampler, "generate", generate)
    model.generate(torch.tensor([[5, 6]]), max_new_tokens=2)
    ((method, sampler),) = ran
    expected = made(row["method"], model)
    for part in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, part)) == to_config(getattr(expected, part))
    assert method.time_input == expected.time_input
    assert to_config(sampler) == to_config(made(row["sampler"], model))


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["name"])
def test_the_recorded_published_settings_do_not_conflict_with_the_defaults(
    row: dict[str, Any],
) -> None:
    """Against the values recorded in the table, which were read once, by hand,
    from local copies of the pinned files. Neither the files nor their digests
    are checked here, nor that the record is complete. The recorded mask token
    is the one the method uses, and the values recorded of the generation
    configuration are none of generate's settings."""
    files = row["files"]
    assert all(len(files[name]["sha256"]) == 64 for name in files)
    config = files["config.json"]["values"]
    model = _published_vocabulary()
    assert config["mask_token_id"] == model.config.mask_token_id
    assert config["mask_token_id"] == made(row["method"], model).process.mask_token_id
    generation = files["generation_config.json"]["values"]
    assert set(generation) == {
        "_from_model_config",
        "bos_token_id",
        "eos_token_id",
        "transformers_version",
    }


def test_the_declared_sampler_takes_generates_settings() -> None:
    model = _model()
    assert to_config(model.default_sampler()) == to_config(llada_sampler())
    for settings in SETTINGS.values():
        declared = model.default_sampler(**settings)
        assert to_config(declared) == to_config(_sampler(settings))
    parameters = inspect.signature(model.default_sampler).parameters
    assert list(parameters) == list(NAMES)
    assert set(NAMES) < set(inspect.signature(model.generate).parameters)


def test_the_mask_token_is_read_from_the_configuration() -> None:
    model = _model()
    assert model.config.mask_token_id == MASK
    assert to_config(model.default_method().process) == to_config(_method().process)
    model.config.mask_token_id = 7
    assert cast(Any, model.default_method().process).mask_token_id == 7


# --- the entries with the defaults left out ------------------------------------------


IDS = inputs.tokens(2, 8, seed=2)


def _small_sampler() -> LLaDASampler:
    return LLaDASampler(4)


EVALUATIONS: dict[str, Callable[..., Any]] = {
    "generation": lambda model, **given: evaluate(
        model,
        UnconditionalGeneration(num_samples=3, seq_len=6),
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
def test_the_record_is_that_of_the_defaults_written(name: str) -> None:
    run, model = EVALUATIONS[name], _model()
    given: dict[str, Any] = {"method": _method()}
    if name == "generation":
        given["sampler"] = llada_sampler()
    expected = run(model, **given).to_json()
    assert run(model).to_json() == expected
    record = json.loads(expected)
    components = record["conditions"]["model"]["components"]
    assert components["process"]["config"]["mask_token_id"] == MASK
    if name == "generation":
        assert "llada" in json.dumps(record["conditions"]["sampler"])


def test_the_other_entries_give_what_they_give_with_the_method() -> None:
    model = _model()

    def swept(**given: Any) -> Any:
        task = UnconditionalGeneration(num_samples=2, seq_len=6)
        result = sweep_samplers(model, task, {"a": _small_sampler()}, seed=3, **given)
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
    """LLaDA predicts no score, whichever way the method comes."""
    model = _model()
    task = ScoreEntropyLikelihoodBound(IDS.tolist(), num_time_samples=2)
    counted = Counter(model)
    messages = []
    for given in ({}, {"method": _method()}):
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
    declared, bind = LLaDAModelLM.default_method, DiffusionMethod.bind

    def default_method(self: LLaDAModelLM) -> DiffusionMethod:
        built.append(declared(self))
        return built[-1]

    def recorded_bind(self: DiffusionMethod, model: nn.Module) -> Any:
        bound.append(self)
        return bind(self, model)

    model = _model()
    options: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": 13}
    other = llada_method(mask_token_id=20)
    expected = [
        _small_sampler().sample(model, method=m, generator=_generator(), **options)
        for m in (_method(), other)
    ]
    assert not torch.equal(expected[0].tokens, expected[1].tokens)
    monkeypatch.setattr(LLaDAModelLM, "default_method", default_method)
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
def test_the_defaults_are_read_inside_a_wrapper_and_the_calls_go_through_it(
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

    record = EVALUATIONS["generation"](wrapper)
    given = {"method": _method(), "sampler": llada_sampler()}
    assert record.to_json() == EVALUATIONS["generation"](wrapper, **given).to_json()
    assert counted.calls > 4
    # These wrappers pass no method on, as for any transformers model.
    assert not hasattr(wrapper, "generate")


def test_a_compiled_model_needs_the_method() -> None:
    """The wrapper of ``torch.compile`` is not removed, so nothing is declared."""
    model = _model()
    counted = Counter(model)
    compiled = cast(nn.Module, torch.compile(model, backend="eager"))
    with pytest.raises(TypeError, match=r"^sample needs method=.*OptimizedModule"):
        _small_sampler().sample(compiled, prompt_ids=PROMPT, seq_len=13)
    with pytest.raises(TypeError, match=r"^evaluate needs sampler=.*OptimizedModule"):
        EVALUATIONS["generation"](compiled, method=_method())
    assert counted.calls == 0


# --- subclasses ----------------------------------------------------------------------


class Inheriting(LLaDAModelLM):
    """The same computation: the defaults hold."""


class Overriding(LLaDAModelLM):
    """Another ``forward`` than the one the defaults were declared for."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


class DeclaringTheMethod(Overriding):
    def default_method(self) -> Any:
        return super().default_method()


class DeclaringBoth(DeclaringTheMethod):
    # Without generate's settings, as a class of a user's may be.
    def default_sampler(self) -> Any:  # ty: ignore[incompatible-method-override]
        return LLaDASampler(4)


class WithoutAMethod(LLaDAModelLM):
    default_method = None  # the opt-out


class WithoutASampler(LLaDAModelLM):
    default_sampler = None  # the opt-out


class Misdeclaring(LLaDAModelLM):
    def default_method(self) -> Any:
        return "llada"


class MisdeclaringTheSampler(LLaDAModelLM):
    def default_sampler(self, **settings: Any) -> Any:
        return "llada"


def test_a_subclass_with_the_same_computation_has_the_defaults() -> None:
    ids = _model().generate(PROMPT, max_new_tokens=4, steps=2)
    again = _model(Inheriting).generate(PROMPT, max_new_tokens=4, steps=2)
    assert isinstance(ids, Tensor) and isinstance(again, Tensor)
    assert_same_bits(again, ids, "tokens")


@pytest.mark.parametrize(
    ("cls", "reason"),
    [
        (Overriding, r"Overriding has no default_method.*Overriding overrides forward"),
        (
            DeclaringTheMethod,
            r"DeclaringTheMethod has no default_sampler.*Overriding overrides forward",
        ),
        (WithoutAMethod, "WithoutAMethod has no default_method"),
        (WithoutASampler, "WithoutASampler has no default_sampler"),
    ],
)
def test_a_subclass_that_computes_something_else_does_not_generate(
    cls: type[LLaDAModelLM], reason: str
) -> None:
    """Its parent's defaults are not used without a word; the sampler takes the
    model with a method."""
    model = _model(cls)
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"^generate uses .*{reason}") as raised:
        model.generate(PROMPT, max_new_tokens=4)
    assert "sampler.sample(model, method=method, ...)" in str(raised.value)
    assert counted.calls == 0
    options: dict[str, Any] = {"method": _method(), "prompt_ids": PROMPT}
    _small_sampler().sample(model, seq_len=9, **options)
    assert counted.calls == 4


def test_the_entries_refuse_a_subclass_that_computes_something_else() -> None:
    model = _model(Overriding)
    counted = Counter(model)
    with pytest.raises(TypeError, match=r"^sample needs method="):
        _small_sampler().sample(model, prompt_ids=PROMPT, seq_len=9)
    with pytest.raises(TypeError, match=r"^evaluate needs sampler="):
        EVALUATIONS["generation"](model, method=_method())
    assert counted.calls == 0


def test_a_subclass_that_declares_again_generates_with_what_it_declares() -> None:
    model = _model(DeclaringBoth)
    output = model.generate(PROMPT, max_new_tokens=4, return_dict_in_generate=True)
    assert not isinstance(output, Tensor)
    assert output.nfe == 4
    with pytest.raises(TypeError, match="steps"):  # its sampler takes none
        model.generate(PROMPT, max_new_tokens=4, steps=2)


class OnlySampleBound:
    """A sampler of a user's own, with no more than the declaration asks for;
    it knows no ``attention_mask`` either."""

    def sample_bound(
        self,
        bound: Any,
        *,
        prompt_ids: Tensor,
        seq_len: int,
        generator: torch.Generator | None = None,
        **options: Any,
    ) -> Any:
        assert "attention_mask" not in options
        return LLaDASampler(4).sample_bound(
            bound, prompt_ids=prompt_ids, seq_len=seq_len, generator=generator
        )


class DeclaringOnlySampleBound(LLaDAModelLM):
    def default_sampler(self, **settings: Any) -> Any:
        return OnlySampleBound()


def test_a_declared_sampler_needs_only_sample_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``generate`` takes the samplers that the evaluation takes, and binds the
    model once."""
    model = _model(DeclaringOnlySampleBound)
    bindings: list[Any] = []
    bind = DiffusionMethod.bind

    def recorded_bind(self: DiffusionMethod, given: nn.Module) -> Any:
        bindings.append(given)
        return bind(self, given)

    expected = LLaDASampler(4).sample(
        model, prompt_ids=PROMPT, seq_len=9, generator=_generator()
    )
    monkeypatch.setattr(DiffusionMethod, "bind", recorded_bind)
    output = model.generate(
        PROMPT, max_new_tokens=4, generator=_generator(), return_dict_in_generate=True
    )
    _assert_same_output(output, expected)
    assert len(bindings) == 1 and bindings[0] is model


@pytest.mark.parametrize(
    ("cls", "reason"),
    [
        (Misdeclaring, r"default_method\(\) must return a DiffusionMethod, got str"),
        (
            MisdeclaringTheSampler,
            r"default_sampler\(\) must return a sampler .*got str",
        ),
    ],
)
def test_a_declaration_of_something_else_is_refused(
    cls: type[LLaDAModelLM], reason: str
) -> None:
    with pytest.raises(TypeError, match=reason):
        _model(cls).generate(PROMPT, max_new_tokens=4)


# --- what is refused -----------------------------------------------------------------


OVER = "longer than|max_position_embeddings"
REFUSED: dict[str, tuple[dict[str, Any], type[Exception], str]] = {
    "a length of None": ({"max_new_tokens": None}, TypeError, "max_new_tokens"),
    "zero": ({"max_new_tokens": 0}, ValueError, "max_new_tokens"),
    "not an integer": ({"max_new_tokens": 2.0}, TypeError, "max_new_tokens"),
    "too long": ({"max_new_tokens": 100_000}, ValueError, OVER),
    "steps": ({"steps": 0}, ValueError, "num_steps"),
    "blocks": ({"block_length": 3}, ValueError, "block_length"),
    "steps per block": ({"block_length": 2, "steps": 3}, ValueError, "num_steps"),
    "remasking": ({"remasking": "entropy"}, ValueError, "remasking"),
    "temperature": ({"temperature": -1.0}, ValueError, "temperature"),
    "one row's ids": ({"input_ids": PROMPT[0]}, ValueError, "^input_ids must be"),
    "a list": ({"input_ids": PROMPT.tolist()}, TypeError, "^input_ids must be"),
    "a mapping": ({"input_ids": {"input_ids": PROMPT}}, TypeError, "^input_ids"),
    "real ids": ({"input_ids": PROMPT.float()}, TypeError, "^input_ids must be"),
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
        "generator": generator,
        "temperature": 0.5,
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
    ],
)
def test_an_argument_that_is_not_taken_is_a_type_error(name: str) -> None:
    """Also with the value that would change nothing."""
    model = _model()
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        model.generate(PROMPT, max_new_tokens=4, **cast(Any, {name: None}))
    assert counted.calls == 0


@pytest.mark.parametrize(
    "settings",
    [{}, {"block_length": 32}, {"block_length": 32, "steps": 8, "temperature": 0.5}],
    ids=["defaults", "blocks", "blocks and steps"],
)
def test_the_length_left_out_is_128(settings: dict[str, Any]) -> None:
    """The publisher's default length: a whole number of the default block and
    of shorter ones, with the default steps too."""
    model = _model()
    lengths: list[dict[str, Any]] = [{}, {"max_new_tokens": 128}]
    outputs = [
        model.generate(
            PROMPT,
            VALID,
            generator=_generator(),
            return_dict_in_generate=True,
            **length,
            **settings,
        )
        for length in lengths
    ]
    omitted, given = outputs
    assert isinstance(omitted, DiffusionGenerateOutput)
    assert isinstance(given, DiffusionGenerateOutput)
    assert omitted.sequences is not None and given.sequences is not None
    assert omitted.num_masked is not None and given.num_masked is not None
    assert omitted.sequences.shape == (3, PROMPT.shape[1] + 128)
    assert_same_bits(omitted.sequences, given.sequences, "sequences")
    assert_same_bits(omitted.num_masked, given.num_masked, "num_masked")
    assert omitted.nfe == given.nfe == settings.get("steps", 128)


def test_a_block_that_does_not_divide_the_length_left_out_is_refused() -> None:
    model = _model()
    counted = Counter(model)
    with pytest.raises(ValueError, match=r"128 positions .* block_length 3"):
        model.generate(PROMPT, block_length=3)
    assert counted.calls == 0


def test_the_length_and_the_settings_are_keywords() -> None:
    model = cast(Any, _model())
    with pytest.raises(TypeError, match="positional"):
        model.generate(PROMPT, VALID, 4)


# --- transformers' side ---------------------------------------------------------------


def test_the_model_is_not_one_of_transformers_generation(tmp_path: Path) -> None:
    """No ``GenerationMixin``: no generation configuration is attached, saved or
    read, and the model that is read back generates the same."""
    assert not [c for c in LLaDAModelLM.__mro__ if "GenerationMixin" in c.__name__]
    model = _model()
    assert not model.can_generate()
    assert getattr(model, "generation_config", None) is None
    names = set(vars(model))
    options: dict[str, Any] = {"max_new_tokens": NEW, "steps": 4}
    ids = model.generate(PROMPT, VALID, **options)
    assert set(vars(model)) == names
    model.save_pretrained(tmp_path)
    assert not (tmp_path / "generation_config.json").exists()
    saved = (tmp_path / "config.json").read_text(encoding="utf-8")
    assert "steps" not in json.loads(saved) and "sampler" not in saved

    # A file beside the weights changes nothing.
    settings = {"max_new_tokens": 1, "temperature": 5.0, "do_sample": True}
    (tmp_path / "generation_config.json").write_text(json.dumps(settings))
    again = AutoModel.from_pretrained(tmp_path)
    assert type(again) is LLaDAModelLM and isinstance(again, PreTrainedModel)
    read = again.generate(PROMPT, VALID, **options)
    assert isinstance(ids, Tensor) and isinstance(read, Tensor)
    assert_same_bits(read, ids, "tokens")


IMPORTS = """
{first}
import torch
from dlmkit.models import LLaDAConfig, LLaDAModelLM

config = LLaDAConfig(
    vocab_size=16, d_model=16, mlp_hidden_size=16, n_layers=1, n_heads=2,
    max_sequence_length=16, mask_token_id=15, pad_token_id=0, eos_token_id=0,
)
model = LLaDAModelLM(config)
assert model.generate(torch.tensor([[1, 2]]), max_new_tokens=2, steps=1).shape == (1, 4)
"""


@pytest.mark.parametrize(
    "first",
    [
        "import dlmkit.models.llada.modeling_llada",
        "import dlmkit.models",
        "import dlmkit.methods",
        "import dlmkit.samplers",
        "import dlmkit.evaluation",
    ],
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
