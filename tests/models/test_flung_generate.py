"""``FlungModel.generate``, and the method and the sampler that the class declares
(``default_method()``, ``default_sampler()``).

``generate`` gives, bit for bit, what the sampler gives, but for the width: the
tokens end where the row ends. Its tokens are also compared with those recorded
from the publisher's routine on small models, where the environment is the
recorded one. What every class with a ``generate`` shares (a declaration of
something else, a sampler of a user's own) is in ``test_llada_generate.py``. The
models are small and random, on the CPU, and a bias on the logits places the
tokens that a case needs."""

import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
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
from transformers.utils import ModelOutput

from dlmkit.evaluation import (
    GenerationRequest,
    GenerationTask,
    HeldOutBatchOneLoss,
    MaskedLikelihoodBound,
    TaskScores,
    evaluate,
    sweep_samplers,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import DiffusionMethod, flung_method, flung_sampler
from dlmkit.models import DiffusionGenerateOutput, FlungConfig, FlungModel
from dlmkit.registry import to_config
from dlmkit.samplers import FLUNGBlockSampler, flung_block
from dlmkit.types import DiffusionState
from tests.baseline import inputs, weighted
from tests.baseline.inputs import ABSENT, VOCAB
from tests.baseline.procedures import one_thread as single_threaded
from tests.models.ports import flung_cases
from tests.models.ports import test_flung_generation as generation
from tests.models.ports.test_flung_published import write_published
from tests.models.test_flung_network import _skip_in_another_environment
from tests.support.bits import assert_same_bits
from tests.support.bound_methods import Counter
from tests.support.comparisons import assert_same_prediction
from tests.support.published_checkpoints import (
    CHECKPOINTS,
    generate_arguments,
    made,
)

pytestmark = pytest.mark.filterwarnings("error")

EOS, PAD = 1, 0
BLOCK = 128  # the routine's
GENERATED = 2  # a token that the small model generates within six steps
PROMPT = torch.tensor([[20, 21, 22, 23, 24]])
P = PROMPT.shape[1]
NAMES = ["steps", "stable_stop", "temperature", "top_p", "eos_token_id", "pad_token_id"]
PUBLISHED: dict[str, Any] = {"eos_token_id": 151645, "pad_token_id": 151643}

# The settings of generate with a length, and the sampler that they stand for,
# written out.
SETTINGS: dict[str, tuple[dict[str, Any], FLUNGBlockSampler]] = {
    "defaults": (
        {"max_new_tokens": 12},
        FLUNGBlockSampler(
            64,
            stable_stop=4,
            temperature=0.3,
            top_p=0.9,
            max_new_tokens=12,
            **PUBLISHED,
        ),
    ),
    "steps": (
        {"max_new_tokens": 12, "steps": 5},
        FLUNGBlockSampler(5, max_new_tokens=12, **PUBLISHED),
    ),
    "no early stop": (
        {"max_new_tokens": 12, "steps": 8, "stable_stop": 0},
        FLUNGBlockSampler(8, stable_stop=0, max_new_tokens=12, **PUBLISHED),
    ),
    "every token": (
        {"max_new_tokens": 12, "steps": 6, "temperature": 1.0, "top_p": 1.0},
        FLUNGBlockSampler(
            6, temperature=1.0, top_p=1.0, max_new_tokens=12, **PUBLISHED
        ),
    ),
    "an end": (
        {
            "max_new_tokens": 12,
            "steps": 6,
            "stable_stop": 0,
            "eos_token_id": GENERATED,
            "pad_token_id": 7,
        },
        FLUNGBlockSampler(
            6, stable_stop=0, max_new_tokens=12, eos_token_id=GENERATED, pad_token_id=7
        ),
    ),
    "two blocks": (
        {"max_new_tokens": BLOCK + 5, "steps": 4},
        FLUNGBlockSampler(4, max_new_tokens=BLOCK + 5, **PUBLISHED),
    ),
}


def _model(
    cls: type[FlungModel] = FlungModel, dtype: torch.dtype = torch.float32
) -> FlungModel:
    """The small network of the recorded cases as an instance of ``cls``."""
    source = weighted.flung(seed=1).model
    model = cls(cast(FlungModel, source).config)
    model.load_state_dict(source.state_dict(), strict=True)
    return model.to(dtype).eval()


def _settled(cls: type[FlungModel] = FlungModel) -> FlungModel:
    """A model whose argmax settles at once, so that the early stop ends each
    of the 16 blocks after five steps."""
    model = _model(cls)
    with torch.no_grad():
        model.output_head.proj.weight.mul_(0.01)
        model.output_head.proj.bias.zero_()
        model.output_head.proj.bias[9] = 5.0
    return model


def _generator(seed: int = 5) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _place(
    model: nn.Module, tokens: Mapping[int, int], every: int | None = None
) -> None:
    """Make the argmax ``tokens[offset]`` at those generated positions (counted
    from 0 after ``PROMPT``), and ``every`` at the others if it is given."""
    first = P + (-P) % BLOCK  # the network's position of the reply's start

    def bias(module: nn.Module, args: Any, kwargs: Any, output: Any) -> None:
        positions = kwargs["position_ids"][0].tolist()
        for index, position in enumerate(positions):
            token = tokens.get(position - first, every)
            if token is not None:
                output.logits[:, index, token] += 1000.0

    model.register_forward_hook(bias, with_kwargs=True)


def _assert_the_samplers(actual: Any, expected: Any) -> None:
    """A result of ``generate`` against the sampler's: everything is equal, the
    tokens up to the end of the row, after which the sampler's hold only
    padding."""
    assert expected.lengths is not None
    end = int(expected.lengths[0])
    assert_same_bits(actual.sequences, expected.tokens[:, :end], "tokens")
    assert actual.nfe == expected.nfe
    assert_same_bits(actual.lengths, expected.lengths, "lengths")
    assert actual.num_masked is None and expected.num_masked is None


def _output(model: FlungModel, *args: Any, **options: Any) -> Any:
    output = model.generate(*args, return_dict_in_generate=True, **options)
    assert not isinstance(output, Tensor)
    return output


# --- generate is the sampler's sample ---------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", list(SETTINGS))
def test_generate_gives_what_the_sampler_gives(name: str, dtype: torch.dtype) -> None:
    """The tokens, the counts and the state of the generator, with the method
    left out and written."""
    model, (settings, sampler) = _model(dtype=dtype), SETTINGS[name]
    counted = Counter(model)
    mine = _generator()
    actual = _output(model, PROMPT, generator=mine, **settings)
    assert counted.calls == actual.nfe > 1
    cases: list[dict[str, Any]] = [{}, {"method": flung_method()}]
    for given in cases:
        theirs = _generator()
        expected = sampler.sample(
            model,
            prompt_ids=PROMPT,
            seq_len=P + settings["max_new_tokens"],
            generator=theirs,
            **given,
        )
        _assert_the_samplers(actual, expected)
        assert torch.equal(mine.get_state(), theirs.get_state())
    assert not torch.equal(mine.get_state(), _generator().get_state())
    if name == "an end":
        assert int(actual.lengths[0]) < P + 12


# The generated position of the end token, and where the row ends.
ENDINGS: dict[str, tuple[dict[int, int], int]] = {
    "no end": ({}, P + BLOCK + 5),
    "at the first token": ({0: EOS}, P + 1),
    "inside a block": ({6: EOS}, P + 7),
    "at the last position of a block": ({BLOCK - 1: EOS}, P + BLOCK),
    "at the first position of the next block": ({BLOCK: EOS}, P + BLOCK + 1),
    "at the last position": ({BLOCK + 4: EOS}, P + BLOCK + 5),
    "twice in a block": ({3: EOS, 9: EOS}, P + 4),
}


@pytest.mark.parametrize("name", list(ENDINGS))
def test_the_row_ends_where_the_sampler_ends_it(name: str) -> None:
    """The output is as wide as its row, whose last token is the end token
    unless the budget ended it. No block follows the one with the end token."""
    placed, end = ENDINGS[name]
    model = _model()
    _place(model, placed, every=9)
    options: dict[str, Any] = {"stable_stop": 0, "eos_token_id": EOS}
    options |= {"pad_token_id": PAD, "max_new_tokens": BLOCK + 5}
    mine, theirs = _generator(), _generator()
    actual = _output(model, PROMPT, steps=3, generator=mine, **options)
    expected = FLUNGBlockSampler(3, **options).sample(
        model, prompt_ids=PROMPT, seq_len=P + BLOCK + 5, generator=theirs
    )
    _assert_the_samplers(actual, expected)
    assert torch.equal(mine.get_state(), theirs.get_state())
    assert actual.lengths.tolist() == [end]
    assert actual.sequences.shape == (1, end)
    reply = actual.sequences[0, P:].tolist()
    ended = name != "no end"
    assert reply == [9] * (end - P - ended) + [EOS] * ended
    # The prompt, then three steps a block and the write of the first.
    assert actual.nfe == (1 + 3 if end <= P + BLOCK and ended else 1 + 3 + 1 + 3)


def test_the_settings_reach_the_tokens_or_the_calls() -> None:
    """The comparisons above are of different samplings: each setting alone
    changes the tokens or the number of calls."""
    model = _model()

    def ran(**settings: Any) -> tuple[list[list[int]], int]:
        settings = {"steps": 6, "stable_stop": 0, "max_new_tokens": 12, **settings}
        output = _output(model, PROMPT, generator=_generator(), **settings)
        return output.sequences.tolist(), output.nfe

    plain = ran()
    others: dict[str, dict[str, Any]] = {
        "steps": {"steps": 7},
        "temperature": {"temperature": 3.0},
        "top_p": {"top_p": 0.01, "temperature": 3.0},
        "eos_token_id": {"eos_token_id": GENERATED},
        "max_new_tokens": {"max_new_tokens": 13},
    }
    for name, settings in others.items():
        against = ran(temperature=3.0) if name == "top_p" else plain
        assert ran(**settings) != against, name


@pytest.mark.parametrize(("stable_stop", "calls"), [(None, 5), (2, 3), (0, 64)])
def test_the_early_stop_ends_a_block(stable_stop: int | None, calls: int) -> None:
    """On a model whose argmax is one token from the first step on: as many
    steps after the first as the setting, 4 by default."""
    model = _settled()
    given = {} if stable_stop is None else {"stable_stop": stable_stop}
    actual = _output(
        model,
        PROMPT,
        max_new_tokens=BLOCK + 1,
        stable_stop=stable_stop,
        generator=_generator(),
    )
    expected = FLUNGBlockSampler(max_new_tokens=BLOCK + 1, **given, **PUBLISHED).sample(
        model, prompt_ids=PROMPT, seq_len=P + BLOCK + 1, generator=_generator()
    )
    _assert_the_samplers(actual, expected)
    assert actual.nfe == 1 + calls + 1 + calls


def test_the_padding_after_the_end_is_cut_off() -> None:
    """One row is cut at its own end, so the padding token changes nothing in
    the output."""
    model = _model()
    _place(model, {2: EOS}, every=9)
    options: dict[str, Any] = {"max_new_tokens": 8, "steps": 2, "stable_stop": 0}
    options["eos_token_id"] = EOS
    ids = [model.generate(PROMPT, pad_token_id=pad, **options) for pad in (0, 7)]
    assert isinstance(ids[0], Tensor) and isinstance(ids[1], Tensor)
    assert_same_bits(ids[0], ids[1], "tokens")


def test_without_a_generator_torchs_default_one_is_drawn_from() -> None:
    """The publisher's fixed seed is not used."""
    model = _model()
    state = torch.get_rng_state()
    options: dict[str, Any] = {"max_new_tokens": 12, "steps": 4}
    try:
        torch.manual_seed(3)
        before = torch.get_rng_state()
        actual = model.generate(PROMPT, **options)
        assert not torch.equal(torch.get_rng_state(), before)
        expected = model.generate(PROMPT, generator=_generator(3), **options)
        assert isinstance(actual, Tensor) and isinstance(expected, Tensor)
        assert_same_bits(actual, expected, "tokens")
    finally:
        torch.set_rng_state(state)


def test_the_ids_alone_are_returned_unless_asked() -> None:
    model = _model()
    _place(model, {6: EOS})
    options: dict[str, Any] = {"max_new_tokens": 12, "steps": 4, "eos_token_id": EOS}
    ids = model.generate(PROMPT, generator=_generator(), **options)
    assert type(ids) is Tensor
    assert ids.shape[0] == 1 and ids.shape[1] <= P + 7
    assert torch.equal(ids[:, :P], PROMPT)
    output = _output(model, PROMPT, generator=_generator(), **options)
    assert type(output) is DiffusionGenerateOutput and isinstance(output, ModelOutput)
    assert_same_bits(output["sequences"], ids, "sequences")
    # The method has no mask token to count.
    assert list(output.keys()) == ["sequences", "nfe", "lengths"]
    assert output.num_masked is None


def test_a_mask_without_padding_is_taken_and_changes_nothing() -> None:
    """What a tokenizer returns for one prompt."""
    model = _model()
    options: dict[str, Any] = {"max_new_tokens": 12, "steps": 4}
    ids = model.generate(PROMPT, generator=_generator(), **options)
    mask = torch.ones_like(PROMPT)
    masked = model.generate(PROMPT, mask, generator=_generator(), **options)
    assert isinstance(ids, Tensor) and isinstance(masked, Tensor)
    assert_same_bits(masked, ids, "tokens")


def test_an_empty_prompt_is_the_samplers_run_without_a_prompt() -> None:
    model = _model()
    options: dict[str, Any] = {"max_new_tokens": 12, "eos_token_id": ABSENT}
    options["pad_token_id"] = PAD
    actual = _output(model, PROMPT[:, :0], steps=4, generator=_generator(), **options)
    expected = FLUNGBlockSampler(4, **options).sample(
        model, batch_size=1, seq_len=12, generator=_generator()
    )
    _assert_the_samplers(actual, expected)


def test_an_end_token_in_the_prompt_ends_nothing() -> None:
    model = _model()
    prompt = torch.tensor([[EOS, 20, EOS, 21, EOS]])
    _place(model, {}, every=9)
    ids = model.generate(prompt, max_new_tokens=12, steps=4, eos_token_id=EOS)
    assert isinstance(ids, Tensor)
    assert ids.tolist() == [[*prompt[0].tolist(), *[9] * 12]]


def test_the_model_is_bound_once(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model()
    bindings: list[Any] = []
    bind = DiffusionMethod.bind

    def recorded_bind(self: DiffusionMethod, given: nn.Module) -> Any:
        bindings.append(given)
        return bind(self, given)

    monkeypatch.setattr(DiffusionMethod, "bind", recorded_bind)
    model.generate(PROMPT, max_new_tokens=2, steps=4)
    assert len(bindings) == 1 and bindings[0] is model


def _raise(*_: Any) -> None:
    raise RuntimeError("stopped")


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_generate_leaves_the_model_as_it_was(fails: bool) -> None:
    """Its modes, weights, configuration, attributes and hooks; and a second
    generation gives the first's tokens."""
    model = _model()
    options: dict[str, Any] = {"max_new_tokens": 12, "steps": 4}
    first = model.generate(PROMPT, generator=_generator(), **options)
    model.train()
    model.blocks[0].eval()
    modes = [module.training for module in model.modules()]
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    config, attributes = model.config.to_dict(), set(vars(model))
    if fails:
        handle = model.blocks[1].register_forward_hook(_raise)
        with pytest.raises(RuntimeError, match="stopped"):
            model.generate(PROMPT, **options)
        handle.remove()
    again = model.generate(PROMPT, generator=_generator(), **options)
    assert isinstance(first, Tensor) and isinstance(again, Tensor)
    assert_same_bits(again, first, "tokens")
    assert [module.training for module in model.modules()] == modes
    assert model.config.to_dict() == config
    assert set(vars(model)) == attributes
    assert not model._forward_hooks and not model._forward_pre_hooks
    for name, value in model.state_dict().items():
        assert_same_bits(value, weights[name], name)
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_the_predictions_are_the_same_before_and_after(fails: bool) -> None:
    """Of a method bound before the generation and of one bound after it, bit
    for bit, also when the generation raised."""
    model = _model()
    bound = flung_method().bind(model)
    state = DiffusionState(
        x=torch.randn(1, 6, model.embedding_dim, generator=_generator()),
        t=torch.tensor([0.5]),
        target_time=torch.tensor([0.4]),
    )
    options: dict[str, Any] = {"max_new_tokens": BLOCK + 5, "steps": 4}
    with torch.no_grad():
        before = bound.predict(state)
        if fails:
            handle = model.blocks[1].register_forward_hook(_raise)
            with pytest.raises(RuntimeError, match="stopped"):
                model.generate(PROMPT, **options)
            handle.remove()
        else:
            model.generate(PROMPT, **options)
        assert_same_prediction(bound.predict(state), before)
        assert_same_prediction(flung_method().bind(model).predict(state), before)


# --- the length ---------------------------------------------------------------------


class _Stopped(Exception):
    """The sampler has passed its checks."""


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any, Any]]:
    """The bound model, the sampler and the canvas of each run, which stops
    there."""
    runs: list[tuple[Any, Any, Any]] = []

    def generate(self: Any, bound: Any, canvas: Any, **options: Any) -> Any:
        runs.append((bound, self, canvas))
        raise _Stopped

    monkeypatch.setattr(FLUNGBlockSampler, "generate", generate)
    return runs


@pytest.mark.parametrize(
    ("prompt", "given", "new"),
    [
        (5, {}, 2048),
        (14336, {}, 2048),
        (14337, {}, 2047),
        (16383, {}, 1),
        (16000, {"max_new_tokens": 384}, 384),
        (16000, {"max_new_tokens": 385}, 384),
        (5, {"max_new_tokens": 20000}, 16379),
    ],
)
def test_the_length_is_the_publishers_default_within_the_context(
    prompt: int,
    given: dict[str, Any],
    new: int,
    started: list[tuple[Any, Any, Any]],
) -> None:
    """2048 new tokens, and no more than the context of 16,384 leaves."""
    model = _model()
    ids = torch.full((1, prompt), 5)
    with pytest.raises(_Stopped):
        model.generate(ids, **given)
    ((_, sampler, canvas),) = started
    assert canvas.seq_len == prompt + new
    assert sampler.max_new_tokens == new


@pytest.mark.parametrize(("given", "pad"), [({}, 151643), ({"pad_token_id": 7}, 7)])
def test_the_padding_token_reaches_the_sampler(
    given: dict[str, Any], pad: int, started: list[tuple[Any, Any, Any]]
) -> None:
    """The output does not show it, so it is read from the sampler that runs."""
    with pytest.raises(_Stopped):
        _model().generate(PROMPT, max_new_tokens=8, **given)
    ((_, sampler, _),) = started
    assert sampler.pad_token_id == pad


def test_a_run_that_the_context_ends_is_the_samplers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a context of 16 positions in the place of 16,384."""
    monkeypatch.setattr(flung_block, "CONTEXT", 16)
    model = _model()
    actual = _output(model, PROMPT, steps=4, generator=_generator())
    expected = FLUNGBlockSampler(4, **PUBLISHED).sample(
        model, prompt_ids=PROMPT, seq_len=16, generator=_generator()
    )
    _assert_the_samplers(actual, expected)
    assert actual.lengths.tolist() == [16]


# --- the settings are the publisher's ------------------------------------------------


(ROW,) = [row for row in CHECKPOINTS if row["model"] == "FlungModel"]


def test_generate_runs_the_checkpoints_row(
    started: list[tuple[Any, Any, Any]],
) -> None:
    """The method and the sampler that ``generate`` runs, against the table of
    the known checkpoints. That the table agrees with the publisher is not
    shown here."""
    model = _model()
    with pytest.raises(_Stopped):
        model.generate(PROMPT, **generate_arguments(ROW, 2048))
    ((bound, sampler, _),) = started
    expected = made(ROW["method"], model)
    for part in ("process", "parameterization", "objective"):
        assert to_config(getattr(bound.method, part)) == to_config(
            getattr(expected, part)
        )
    assert bound.method.time_input == expected.time_input
    assert to_config(sampler) == to_config(made(ROW["sampler"], model))


def test_the_recorded_published_files_hold_the_settings_of_the_row() -> None:
    """Against the values recorded in the table, which were read once, by hand,
    from local copies of the pinned files; neither the files nor their digests
    are checked here. The end token of the row is the tokenizer's ``<|im_end|>``
    and not the ``eos_token_id`` of the configuration."""
    files = ROW["files"]
    assert all(len(files[name]["sha256"]) == 64 for name in files)
    sampler = made(ROW["sampler"], None)
    settings = {
        name: getattr(sampler, name)
        for name in ("steps", "stable_stop", "temperature", "top_p", "max_new_tokens")
    }
    config = files["config.json"]["values"]
    assert files["generation_config.json"]["values"] == {**settings, "seed": 1973}
    assert config["generation_defaults"] == {**settings, "seed": 1973}
    assert sampler.pad_token_id == config["pad_token_id"] == 151643
    assert sampler.eos_token_id != config["eos_token_id"] == 151643
    tokens = files["tokenizer_config.json"]["values"]
    name = f"added_tokens_decoder.{sampler.eos_token_id}.content"
    assert tokens[name] == "<|im_end|>"


@pytest.mark.parametrize(
    ("token", "ends"), [(151645, True), (151643, False)], ids=["im_end", "endoftext"]
)
def test_the_end_token_is_the_presets_and_not_the_configurations(
    token: int, ends: bool
) -> None:
    """With the published vocabulary and the ``eos_token_id`` of the published
    configuration."""
    torch.manual_seed(0)
    config = FlungConfig(d_model=8, depth=1, n_heads=1, eos_token_id=151643)
    model = FlungModel(config).eval()
    assert model.vocab_size == 151936
    _place(model, {1: token}, every=9)
    output = _output(model, PROMPT, max_new_tokens=4, steps=4)
    reply = [9, token] if ends else [9, token, 9, 9]
    assert output.sequences[0, P:].tolist() == reply
    assert output.lengths.tolist() == [P + len(reply)]


def test_the_ids_of_a_changed_configuration_are_not_read() -> None:
    model = _model()
    model.config.eos_token_id = EOS
    model.config.pad_token_id = PAD
    assert to_config(model.default_sampler(max_new_tokens=2048)) == to_config(
        flung_sampler()
    )


def test_the_declared_defaults_take_generates_settings() -> None:
    model = _model()
    method = model.default_method()
    for part in ("process", "parameterization", "objective"):
        expected = getattr(flung_method(), part)
        assert to_config(getattr(method, part)) == to_config(expected)
    declared = model.default_sampler
    assert to_config(declared(max_new_tokens=2048)) == to_config(flung_sampler())
    for settings, sampler in SETTINGS.values():
        assert to_config(declared(**settings)) == to_config(sampler)
    parameters = inspect.signature(declared).parameters
    assert set(parameters) == {*NAMES, "max_new_tokens"}
    assert all(parameter.default is None for parameter in parameters.values())
    signature = inspect.signature(FlungModel.generate).parameters
    assert list(signature) == [
        "self",
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "generator",
        "return_dict_in_generate",
        *NAMES,
    ]
    assert signature["max_new_tokens"].default == flung_sampler().max_new_tokens == 2048


# --- the publisher's recorded runs ----------------------------------------------------


@pytest.fixture
def one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    with single_threaded():
        yield


@pytest.mark.recorded_environment
@pytest.mark.parametrize("dtype", sorted(generation.DTYPES))
@pytest.mark.parametrize("name", sorted(generation.CASES))
def test_the_tokens_are_those_recorded_from_the_publishers_routine(
    name: str, dtype: str, tmp_path: Path, one_thread: None
) -> None:
    """On a model read from a file in the published layout: the reply, with the
    end token when the routine stopped at one, and the number of calls."""
    case = generation.CASES[name]
    recorded = generation._reference(case)
    _skip_in_another_environment(recorded["environment"])
    write_published(tmp_path, generation.DTYPES[dtype], case.setting)
    model = FlungModel.from_pretrained(tmp_path).eval()
    output = _output(
        model,
        flung_cases.prompt(case)[None],
        max_new_tokens=case.max_new_tokens,
        steps=case.steps,
        stable_stop=case.stable_stop,
        temperature=case.temperature,
        top_p=case.top_p,
        eos_token_id=case.end_id,
        pad_token_id=case.pad_id,
        generator=_generator(case.seed),
    )
    run = recorded["runs"][dtype]["generation"]
    end = [case.end_id] if case.end_id in run["result"]["ids"] else []
    expected = [*recorded["prompt"]["ids"], *run["result"]["reply_ids"], *end]
    assert output.sequences.tolist() == [expected]
    assert output.nfe == len(run["calls"])


# --- the entries with the method and the sampler left out ----------------------------


class Prompted(GenerationTask):
    """Two prompts of two tokens, ``new`` tokens after each: the sampler fills
    its whole budget, and a run can end at its end token, so the task takes the
    lengths."""

    def __init__(self, new: int = 12) -> None:
        self.new = new

    def examples(self) -> list[dict[str, Any]]:
        return [{"prompt": [first, first + 1]} for first in (10, 20)]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        length = 2 + self.new
        return GenerationRequest(
            seq_len=length,
            prompt_ids=torch.tensor(example["prompt"] + [1] * self.new),
            prompt_mask=torch.arange(length) < 2,
        )

    def score(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokens: Tensor,
        *,
        lengths: Tensor | None = None,
    ) -> TaskScores:
        assert lengths is not None and len(lengths) == len(examples)
        return TaskScores([{"length": float(length)} for length in lengths])


def _evaluated(model: nn.Module, **given: Any) -> tuple[Any, list[int]]:
    generator = _generator()
    result = evaluate(
        model,
        Prompted(),
        generator=generator,
        batch_size=1,
        keep_tokens=True,
        **given,
    )
    return result.to_json(), generator.get_state().tolist()


def _written() -> dict[str, Any]:
    return {
        "method": flung_method(),
        "sampler": FLUNGBlockSampler(64, max_new_tokens=12, **PUBLISHED),
    }


def test_the_record_is_that_of_the_defaults_written() -> None:
    """The whole record, with the tokens, and the generator's state, with the
    declared sampler built with the task's length."""
    model, written = _model(), _written()
    expected = _evaluated(model, **written)
    declared = model.default_sampler(max_new_tokens=12)
    assert _evaluated(model, sampler=declared) == expected
    assert _evaluated(model, sampler=written["sampler"]) == expected
    assert _evaluated(model, method=written["method"], sampler=declared) == expected
    conditions = json.loads(expected[0])["conditions"]
    recorded = json.dumps(conditions["sampler"])
    assert "flung_block" in recorded and "151645" in recorded


@pytest.mark.parametrize("new", [12, 2048])
def test_evaluation_asks_for_the_length_where_no_sampler_is_given(new: int) -> None:
    """The sampler generates one number of tokens, which ``evaluate`` does not
    tell the class: it refuses in the words of ``default_sampler()``, before the
    model is called, also when the task has the length of ``generate``."""
    model = _model()
    counted = Counter(model)
    with pytest.raises(TypeError) as wanted:
        model.default_sampler()
    assert "FlungModel needs max_new_tokens" in str(wanted.value)
    assert "sampler=model.default_sampler(max_new_tokens=N)" in str(wanted.value)
    cases: list[dict[str, Any]] = [{}, {"method": flung_method()}]
    for given in cases:
        with pytest.raises(TypeError) as raised:
            evaluate(
                model, Prompted(new), batch_size=1, generator=_generator(), **given
            )
        assert str(raised.value) == str(wanted.value)
    # A setting of its own does not stand for the length.
    with pytest.raises(TypeError, match="FlungModel needs max_new_tokens"):
        model.default_sampler(steps=8)
    assert counted.calls == 0


def test_the_declared_sampler_is_limited_by_the_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a context of 16 positions in the place of 16,384, prompts of two
    tokens leave 14. A sampler built for more generates those 14 and is refused
    for a task that asks for the number it was built with."""
    monkeypatch.setattr(flung_block, "CONTEXT", 16)
    model = _model()
    sampler = model.default_sampler(max_new_tokens=20)
    assert sampler.max_new_tokens == 20
    counted = Counter(model)
    options: dict[str, Any] = {"sampler": sampler, "batch_size": 1}
    with pytest.raises(ValueError, match="give seq_len 16 for a prompt of 2 tokens"):
        evaluate(model, Prompted(20), generator=_generator(), **options)
    assert counted.calls == 0
    record = evaluate(model, Prompted(14), generator=_generator(), **options)
    assert counted.calls > 0
    exact = {**options, "sampler": model.default_sampler(max_new_tokens=14)}
    again = evaluate(model, Prompted(14), generator=_generator(), **exact)
    assert record.metrics == again.metrics


def test_the_sweep_gives_what_it_gives_with_the_method() -> None:
    model = _model()
    samplers = {
        "a": FLUNGBlockSampler(2, stable_stop=0, max_new_tokens=12, **PUBLISHED)
    }

    def swept(**given: Any) -> Any:
        result = sweep_samplers(
            model, Prompted(12), samplers, seed=3, batch_size=1, **given
        )
        return result.results["a"].to_json()

    assert swept() == swept(method=flung_method())


def test_an_entry_that_the_family_cannot_use_refuses_alike() -> None:
    """The method computes no loss and no masked bound, whichever way it comes,
    and the sampler has no step form."""
    model = _model()
    ids = inputs.tokens(2, 8, seed=2).tolist()
    counted = Counter(model)
    entries: list[tuple[type[Exception], Callable[..., Any]]] = [
        (
            ValueError,
            lambda **given: evaluate(
                model, HeldOutBatchOneLoss(ids), generator=_generator(), **given
            ),
        ),
        (
            IncompatibleComponentsError,
            lambda **given: evaluate(
                model,
                MaskedLikelihoodBound(ids, num_time_samples=2),
                generator=_generator(),
                **given,
            ),
        ),
        (ValueError, lambda **given: flung_sampler().scheduler(model, **given)),
    ]
    for error, entry in entries:
        messages = []
        for given in ({}, {"method": flung_method()}):
            with pytest.raises(error) as raised:
                entry(**given)
            messages.append(str(raised.value))
        assert messages[0] == messages[1]
    assert counted.calls == 0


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
    inner = _settled()
    wrapper = wrap(inner)
    counted = Counter(wrapper)
    sampler = SETTINGS["defaults"][1]
    options: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": P + 12}
    expected = sampler.sample(inner, generator=_generator(), **options)
    assert counted.calls == 0
    actual = sampler.sample(wrapper, generator=_generator(), **options)
    assert_same_bits(actual.tokens, expected.tokens, "tokens")
    assert counted.calls == expected.nfe
    record = _evaluated(wrapper, sampler=inner.default_sampler(max_new_tokens=12))
    assert counted.calls > cast(int, expected.nfe)
    assert record == _evaluated(wrapper, **_written())
    # The declaration inside the wrapper is found, and asks for the length.
    with pytest.raises(TypeError, match="FlungModel needs max_new_tokens"):
        _evaluated(wrapper)
    # These wrappers pass no method on, as for any transformers model.
    assert not hasattr(wrapper, "generate")


# --- subclasses ----------------------------------------------------------------------


class Inheriting(FlungModel):
    """The same computation: the defaults hold."""


class Overriding(FlungModel):
    """Another ``forward`` than the one the defaults were declared for."""

    # A capability goes with ``forward`` too.
    capabilities = FlungModel.capabilities

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


class DeclaringTheMethod(Overriding):
    def default_method(self) -> Any:
        return super().default_method()


class DeclaringBoth(DeclaringTheMethod):
    def default_sampler(self, *, max_new_tokens: int = 2048) -> Any:  # ty: ignore[incompatible-method-override]  # generate passes the settings that are given, and here none but the length is
        return FLUNGBlockSampler(
            2, stable_stop=0, max_new_tokens=max_new_tokens, **PUBLISHED
        )


def test_a_subclass_with_the_same_computation_has_the_defaults() -> None:
    ids = [
        _model(cls).generate(PROMPT, max_new_tokens=12, generator=_generator())
        for cls in (FlungModel, Inheriting)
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
    cls: type[FlungModel], reason: str
) -> None:
    """Its parent's defaults are not used without a word; a sampler takes the
    model with a method."""
    model = _model(cls)
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"^generate uses .*{reason}") as raised:
        model.generate(PROMPT)
    assert "sampler.sample(model, method=method, ...)" in str(raised.value)
    with pytest.raises(TypeError, match=r"^evaluate needs sampler="):
        evaluate(model, Prompted(), method=flung_method(), generator=_generator())
    sampler = FLUNGBlockSampler(2, stable_stop=0, max_new_tokens=4, **PUBLISHED)
    options: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": P + 4}
    if cls is Overriding:
        with pytest.raises(TypeError, match=r"^sample needs method="):
            sampler.sample(model, **options)
    assert counted.calls == 0
    sampler.sample(model, method=flung_method(), **options)
    assert counted.calls == 3


def test_a_subclass_that_declares_its_own_generates_with_them() -> None:
    output = _output(_model(DeclaringBoth), PROMPT, max_new_tokens=8)
    assert output.nfe == 3  # the prompt and the two steps of its sampler
    with pytest.raises(TypeError, match="steps"):
        _model(DeclaringBoth).generate(PROMPT, max_new_tokens=8, steps=4)


# --- what is refused -----------------------------------------------------------------


REFUSED: dict[str, tuple[dict[str, Any], type[Exception], str]] = {
    "a length of None": ({"max_new_tokens": None}, TypeError, "max_new_tokens"),
    "zero": ({"max_new_tokens": 0}, ValueError, "max_new_tokens"),
    "not an integer": ({"max_new_tokens": 4.0}, TypeError, "max_new_tokens"),
    "no room": (
        {"input_ids": torch.full((1, 16384), 5)},
        ValueError,
        "the prompt of 16384 tokens leaves no room in the context of 16384",
    ),
    "steps": ({"steps": 1}, ValueError, "steps must be at least 2"),
    "fewer steps than the early stop": (
        {"steps": 3},
        ValueError,
        r"stable_stop must be between 0 and steps \(3\), got 4",
    ),
    "stable_stop": ({"stable_stop": 65}, ValueError, "stable_stop"),
    "temperature": ({"temperature": 0.0}, ValueError, "temperature"),
    "top_p": ({"top_p": 0.0}, ValueError, "top_p"),
    "several end tokens": ({"eos_token_id": [1, 2]}, TypeError, "eos_token_id"),
    "no end token": ({"eos_token_id": False}, TypeError, "eos_token_id"),
    "pad_token_id": ({"pad_token_id": -1}, ValueError, "pad_token_id"),
    "one row's ids": ({"input_ids": PROMPT[0]}, ValueError, "^input_ids must be"),
    "a list": ({"input_ids": PROMPT.tolist()}, TypeError, "^input_ids must be"),
    "integers of 32 bits": ({"input_ids": PROMPT.int()}, TypeError, "torch.long"),
    "no row": ({"input_ids": PROMPT[:0]}, ValueError, "no sequence"),
    "two rows": (
        {"input_ids": PROMPT.expand(2, -1)},
        ValueError,
        "generates one row.*got 2 rows",
    ),
    "a token outside the vocabulary": (
        {"input_ids": torch.tensor([[5, VOCAB]])},
        ValueError,
        "outside the vocabulary",
    ),
    "a mask's shape": (
        {"attention_mask": torch.ones(1, 2, dtype=torch.long)},
        ValueError,
        "attention_mask",
    ),
    "padding": (
        {"attention_mask": torch.tensor([[0, 1, 1, 1, 1]])},
        IncompatibleComponentsError,
        "padding",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_a_wrong_value_is_refused_before_the_model_runs(name: str) -> None:
    given, error, message = REFUSED[name]
    model = _model()
    counted = Counter(model)
    generator = _generator()
    before = generator.get_state()
    options: dict[str, Any] = {"input_ids": PROMPT, "generator": generator, **given}
    with pytest.raises(error, match=message):
        model.generate(**options)
    assert counted.calls == 0
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize(
    "name",
    [
        # Arguments of the publisher's routine.
        "end_id",
        "seed",
        # Arguments of transformers' generate.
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
    ],
)
def test_an_argument_that_is_not_taken_is_a_type_error(name: str) -> None:
    """Also with the value that would change nothing."""
    model = _model()
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        model.generate(PROMPT, **cast(Any, {name: None}))
    assert counted.calls == 0


def test_the_length_and_the_settings_are_given_by_name() -> None:
    model = cast(Any, _model())
    with pytest.raises(TypeError, match="positional"):
        model.generate(PROMPT, None, 12)
    with pytest.raises(TypeError, match="positional"):
        model.default_sampler(32)


# --- the imports ----------------------------------------------------------------------


IMPORTS = """
{first}
import torch
from dlmkit.models import FlungConfig, FlungModel

model = FlungModel(FlungConfig(vocab_size=16, d_model=16, depth=1, n_heads=2))
ids = model.generate(torch.tensor([[1, 2]]), max_new_tokens=2, steps=4)
assert ids.shape == (1, 4)
"""


@pytest.mark.parametrize(
    "first",
    [
        "import dlmkit.models.flung.modeling_flung",
        "import dlmkit.methods.presets",
        "import dlmkit.samplers",
        "import dlmkit.models",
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
