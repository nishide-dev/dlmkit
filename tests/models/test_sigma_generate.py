"""``NemotronLabsSigmaModel.generate``, and the method and the sampler that the
class declares (``default_method()``, ``default_sampler()``).

``generate`` gives, bit for bit, what the sampler gives; the sampler that the
class declares is chosen by the configuration (distilled or not, and for how
many steps); the entries of the samplers and of the evaluation give the same
with the defaults left out as with them written; what the generation does not
take is refused before the model runs. That the sampler gives the publisher's
tokens is tested apart
(``tests/models/ports/test_nemotron_sigma_generation.py``), and what every class
with a ``generate`` shares (a declaration of something else, a sampler of a
user's own) in ``test_llada_generate.py``. The models are small and random, on
the CPU: nothing here says what the published weights generate."""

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
from transformers import AutoModel, PreTrainedModel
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
from dlmkit.methods import (
    DiffusionMethod,
    nemotron_sigma_distilled_sampler,
    nemotron_sigma_method,
    nemotron_sigma_sampler,
)
from dlmkit.models import (
    DiffusionGenerateOutput,
    NemotronLabsSigmaConfig,
    NemotronLabsSigmaModel,
)
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronSigmaSampler
from dlmkit.types import DiffusionState
from tests.support.bits import assert_same_bits
from tests.support.bound_methods import Counter
from tests.support.comparisons import assert_same_prediction
from tests.support.published_checkpoints import (
    CHECKPOINTS,
    generate_arguments,
    made,
)

pytestmark = pytest.mark.filterwarnings("error")

VOCAB, EOS = 50, 2
PROMPT = torch.tensor([[20, 21, 22, 23, 24]])
P = PROMPT.shape[1]
NEW = 6
DISTILLED: dict[str, Any] = {
    "native_family": "phased_dmd",
    "native_nfe": 2,
    "sampling_gamma_bounds": [-3.0, 6.0],
}
NAMES = [
    "steps",
    "transition",
    "block_length",
    "score_temp",
    "guidance_scale",
    "sampling_gamma_bounds",
]

# The settings of generate on a model that is not distilled and on a distilled
# one, and the sampler that they stand for, written out.
SETTINGS: dict[str, tuple[bool, dict[str, Any], NemotronSigmaSampler]] = {
    "defaults": (
        False,
        {},
        NemotronSigmaSampler(
            32, method="ddpm", block_length=64, score_temp=0.75, max_new_tokens=NEW
        ),
    ),
    "steps and blocks": (
        False,
        {"steps": 3, "block_length": 4},
        NemotronSigmaSampler(
            3, method="ddpm", block_length=4, score_temp=0.75, max_new_tokens=NEW
        ),
    ),
    "the model card's": (
        False,
        {
            "transition": "ddim",
            "steps": 32,
            "block_length": 32,
            "guidance_scale": 3.0,
            "score_temp": 0.3,
        },
        NemotronSigmaSampler(
            32,
            method="ddim",
            block_length=32,
            guidance_scale=3.0,
            score_temp=0.3,
            max_new_tokens=NEW,
        ),
    ),
    "ends": (
        False,
        {"steps": 3, "block_length": 4, "sampling_gamma_bounds": (-2.0, 3.0)},
        NemotronSigmaSampler(
            3,
            method="ddpm",
            block_length=4,
            score_temp=0.75,
            sampling_gamma_bounds=(-2.0, 3.0),
            max_new_tokens=NEW,
        ),
    ),
    "zeros": (
        False,
        {"steps": 0, "block_length": 4, "guidance_scale": 0.0},
        NemotronSigmaSampler(
            0,
            method="ddpm",
            block_length=4,
            score_temp=0.75,
            guidance_scale=0.0,
            max_new_tokens=NEW,
        ),
    ),
    "distilled": (
        True,
        {},
        NemotronSigmaSampler(
            2, method="fresh_x0", block_length=32, score_temp=1.0, max_new_tokens=NEW
        ),
    ),
    "distilled, blocks": (
        True,
        {"steps": 2, "block_length": 4, "score_temp": 0.5},
        NemotronSigmaSampler(
            2, method="fresh_x0", block_length=4, score_temp=0.5, max_new_tokens=NEW
        ),
    ),
    "distilled, another transition": (
        True,
        {"transition": "ddim", "block_length": 4, "guidance_scale": 1.5},
        NemotronSigmaSampler(
            2,
            method="ddim",
            block_length=4,
            score_temp=1.0,
            guidance_scale=1.5,
            max_new_tokens=NEW,
        ),
    ),
}


def _config(**fields: Any) -> NemotronLabsSigmaConfig:
    sizes: dict[str, Any] = {
        "vocab_size": VOCAB,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
    }
    return NemotronLabsSigmaConfig(**(sizes | fields))


def _model(
    cls: type[NemotronLabsSigmaModel] = NemotronLabsSigmaModel, **fields: Any
) -> NemotronLabsSigmaModel:
    """A small seeded random model of ``cls``, with ``fields`` in its
    configuration."""
    torch.manual_seed(0)
    return cls(_config(**fields)).eval()


def _generator(seed: int = 5) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _output(model: NemotronLabsSigmaModel, *args: Any, **options: Any) -> Any:
    return model.generate(*args, return_dict_in_generate=True, **options)


def _ids(model: NemotronLabsSigmaModel, **options: Any) -> Tensor:
    ids = model.generate(PROMPT, generator=_generator(), **options)
    assert isinstance(ids, Tensor)
    return ids


def _assert_the_samplers(actual: Any, expected: Any) -> None:
    """A result of ``generate`` against the sampler's."""
    assert_same_bits(actual.sequences, expected.tokens, "tokens")
    assert actual.nfe == expected.nfe
    assert actual.lengths is None and expected.lengths is None
    assert actual.num_masked is None and expected.num_masked is None


# --- generate is the sampler's sample ---------------------------------------------


@pytest.mark.parametrize("name", list(SETTINGS))
def test_generate_gives_what_the_sampler_gives(name: str) -> None:
    """The tokens, the count and the state of the generator, with the method
    left out and written."""
    distilled, settings, sampler = SETTINGS[name]
    model = _model(**(DISTILLED if distilled else {}))
    counted = Counter(model)
    mine = _generator()
    before = mine.get_state()
    actual = _output(model, PROMPT, max_new_tokens=NEW, generator=mine, **settings)
    assert counted.calls == actual.nfe
    assert not torch.equal(mine.get_state(), before)
    for method in (None, nemotron_sigma_method()):
        theirs = _generator()
        expected = sampler.sample(
            model,
            method=method,
            prompt_ids=PROMPT,
            seq_len=P + NEW,
            generator=theirs,
        )
        _assert_the_samplers(actual, expected)
        assert torch.equal(mine.get_state(), theirs.get_state())


def test_the_settings_reach_the_tokens() -> None:
    """The comparisons above are of different samplings, also from the
    default's."""
    for distilled in (False, True):
        model = _model(**(DISTILLED if distilled else {}))
        tokens = {
            name: _ids(model, max_new_tokens=NEW, **settings)
            for name, (kind, settings, _) in SETTINGS.items()
            if kind is distilled
        }
        assert len({tuple(ids[0].tolist()) for ids in tokens.values()}) == len(tokens)


def test_without_a_generator_torchs_default_one_is_drawn_from() -> None:
    model, sampler = _model(), SETTINGS["steps and blocks"][2]
    state = torch.get_rng_state()
    try:
        torch.manual_seed(3)
        actual = model.generate(PROMPT, max_new_tokens=NEW, steps=3, block_length=4)
        after = torch.get_rng_state()
        torch.manual_seed(3)
        expected = sampler.sample(model, prompt_ids=PROMPT, seq_len=P + NEW)
        assert isinstance(actual, Tensor)
        assert_same_bits(actual, expected.tokens, "tokens")
        assert torch.equal(torch.get_rng_state(), after)
    finally:
        torch.set_rng_state(state)


def test_the_ids_alone_are_returned_unless_asked() -> None:
    """The prompt and the generated positions; the output has every attribute,
    and leaves the two that are ``None`` here out of the mapping."""
    model = _model()
    options: dict[str, Any] = {"max_new_tokens": NEW, "steps": 2, "block_length": 4}
    ids = _ids(model, **options)
    assert type(ids) is Tensor and ids.shape == (1, P + NEW)
    assert torch.equal(ids[:, :P], PROMPT)
    output = _output(model, PROMPT, generator=_generator(), **options)
    assert type(output) is DiffusionGenerateOutput and isinstance(output, ModelOutput)
    assert_same_bits(output["sequences"], ids, "sequences")
    assert list(output.keys()) == ["sequences", "nfe"]
    assert output.lengths is None and output.num_masked is None
    # The prompt's write, 2 + 1 calls on each of two blocks, the first's write.
    assert output.nfe == 1 + 2 * 3 + 1


@pytest.mark.parametrize("dtype", [torch.long, torch.bool])
def test_a_mask_without_padding_is_taken_and_changes_nothing(
    dtype: torch.dtype,
) -> None:
    model = _model()
    options: dict[str, Any] = {"max_new_tokens": NEW, "steps": 2, "block_length": 4}
    mask = torch.ones_like(PROMPT, dtype=dtype)
    ids = model.generate(PROMPT, mask, generator=_generator(), **options)
    assert isinstance(ids, Tensor)
    assert_same_bits(ids, _ids(model, **options), "tokens")


def test_the_model_is_bound_once(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model()
    bindings: list[Any] = []
    bind = DiffusionMethod.bind

    def recorded_bind(self: DiffusionMethod, given: nn.Module) -> Any:
        bindings.append(given)
        return bind(self, given)

    monkeypatch.setattr(DiffusionMethod, "bind", recorded_bind)
    model.generate(PROMPT, max_new_tokens=NEW, steps=2, block_length=4)
    assert len(bindings) == 1 and bindings[0] is model


def _raise(*_: Any) -> None:
    raise RuntimeError("stopped")


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_generate_leaves_the_model_as_it_was(fails: bool) -> None:
    """Its modes, weights, configurations and attributes; and a second
    generation gives the first's tokens."""
    model = _model()
    model.train()
    model.encoder.layers[0].eval()
    modes = [module.training for module in model.modules()]
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    config, inner = model.config.to_dict(), model.encoder.config.to_dict()
    attributes = set(vars(model))
    options: dict[str, Any] = {"max_new_tokens": NEW, "steps": 2, "block_length": 4}
    first = _ids(model, **options)
    assert not first.requires_grad
    if fails:
        handle = model.encoder.layers[0].register_forward_hook(_raise)
        with pytest.raises(RuntimeError, match="stopped"):
            model.generate(PROMPT, **options)
        handle.remove()
    assert_same_bits(_ids(model, **options), first, "tokens")
    assert [module.training for module in model.modules()] == modes
    assert model.config.to_dict() == config
    assert model.encoder.config.to_dict() == inner
    assert set(vars(model)) == attributes
    assert not model._forward_hooks and not model._forward_pre_hooks
    for name, value in model.state_dict().items():
        assert_same_bits(value, weights[name], name)
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
@pytest.mark.parametrize("distilled", [False, True])
def test_the_predictions_are_the_same_before_and_after(
    distilled: bool, fails: bool
) -> None:
    """Of a method bound before the generation and of one bound after it, also
    when the generation raised."""
    model = _model(**(DISTILLED if distilled else {}))
    bound = nemotron_sigma_method().bind(model)
    width = model.config.embed_dim
    state = DiffusionState(  # a block of noisy positions alone
        x=torch.randn(1, 4, width, generator=_generator(), dtype=torch.float64),
        t=torch.full((1, 4), 0.5, dtype=torch.float64),
        position_ids=torch.arange(P, P + 4)[None],
        log_snr=torch.tensor([-1.0], dtype=torch.float64),
    )
    with torch.no_grad():
        before = bound.predict(state)
        if fails:
            handle = model.encoder.layers[0].register_forward_hook(_raise)
            with pytest.raises(RuntimeError, match="stopped"):
                model.generate(PROMPT, max_new_tokens=NEW)
            handle.remove()
        else:
            model.generate(PROMPT, max_new_tokens=NEW)
        assert_same_prediction(bound.predict(state), before)
        again = nemotron_sigma_method().bind(model)
        assert_same_prediction(again.predict(state), before)


def test_an_eos_ends_nothing() -> None:
    """A model that prefers the end-of-sequence id of its configuration fills
    the whole length with it."""
    model = _model(eos_token_id=EOS)

    def prefer_the_eos(module: object, args: object, output: Any) -> Any:
        output.logits = output.logits.clone()
        output.logits[..., EOS] = 1000.0
        return output

    model.register_forward_hook(prefer_the_eos)
    output = _output(model, PROMPT, max_new_tokens=NEW, steps=2, block_length=4)
    assert output.sequences[0, P:].tolist() == [EOS] * NEW
    assert output.lengths is None


# --- the configuration chooses the sampler -------------------------------------------


@pytest.mark.parametrize("steps", [None, 2, 4, 8, 16])
def test_the_configuration_chooses_the_sampler(steps: int | None) -> None:
    """The settings of the sampler declared, written out: those of the
    publisher's signature without ``native_family``, and those of a distilled
    checkpoint, for its number of steps, with it."""
    settings: dict[str, Any] = {"steps": 32, "method": "ddpm", "block_length": 64}
    settings["score_temp"] = 0.75
    fields: dict[str, Any] = {}
    if steps is not None:
        settings = {"steps": steps, "method": "fresh_x0", "block_length": 32}
        settings["score_temp"] = 1.0
        fields = DISTILLED | {"native_nfe": steps}
    model = _model(**fields)
    assert to_config(model.default_sampler(max_new_tokens=9)) == {
        "type": "nemotron_sigma",
        **settings,
        "guidance_scale": 1.0,
        # None: the sampler reads the configuration's, or the learned ends.
        "sampling_gamma_bounds": None,
        "max_new_tokens": 9,
    }
    assert not vars(model).keys() & {"default_sampler", "default_method"}


def test_the_declared_sampler_takes_generates_settings() -> None:
    declared = _model().default_sampler
    assert to_config(declared(max_new_tokens=128)) == to_config(
        nemotron_sigma_sampler()
    )
    distilled = _model(**DISTILLED).default_sampler
    assert to_config(distilled(max_new_tokens=128)) == to_config(
        nemotron_sigma_distilled_sampler(2)
    )
    for kind, settings, sampler in SETTINGS.values():
        build = distilled if kind else declared
        assert to_config(build(max_new_tokens=NEW, **settings)) == to_config(sampler)
    parameters = inspect.signature(declared).parameters
    assert list(parameters) == [*NAMES, "max_new_tokens"]
    assert all(parameter.default is None for parameter in parameters.values())
    signature = inspect.signature(NemotronLabsSigmaModel.generate).parameters
    assert list(signature) == [
        "self",
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "generator",
        "return_dict_in_generate",
        *NAMES,
    ]


def test_the_configuration_is_read_at_each_call() -> None:
    """The three values that the publisher's routine reads: one changed on the
    built model is the one used, by ``generate`` too."""
    model = _model()
    model.config.native_family, model.config.native_nfe = "phased_dmd", 4
    model.config.block_size = 4
    sampler = model.default_sampler(max_new_tokens=NEW)
    assert (sampler.steps, sampler.block_length) == (4, 4)
    # The prompt's write, 4 + 1 calls on each of two blocks, the first's write.
    assert _output(model, PROMPT, max_new_tokens=NEW).nfe == 1 + 2 * 5 + 1


CHANGED: dict[str, tuple[dict[str, Any], type[Exception], str]] = {
    "another family": ({"native_family": "other"}, ValueError, "native_family .*other"),
    "a family that is no string": ({"native_family": 1}, ValueError, "native_family"),
    "no steps": ({"native_nfe": None}, ValueError, "needs native_nfe"),
    "zero steps": ({"native_nfe": 0}, ValueError, "^native_nfe"),
    "negative steps": ({"native_nfe": -2}, ValueError, "^native_nfe"),
    "real steps": ({"native_nfe": 2.0}, TypeError, "^native_nfe"),
    "a bool": ({"native_nfe": True}, TypeError, "^native_nfe"),
    "steps without a family": ({"native_family": None}, ValueError, "native_nfe only"),
}


@pytest.mark.parametrize("name", list(CHANGED))
def test_a_changed_configuration_is_checked_before_a_sampler_is_chosen(
    name: str,
) -> None:
    """No family and no number of steps is guessed, also when ``steps`` is given.
    A configuration cannot be built so; one changed afterwards can be."""
    values, error, message = CHANGED[name]
    model = _model(**DISTILLED)
    for key, value in values.items():
        setattr(model.config, key, value)
    counted, generator = Counter(model), _generator()
    before = generator.get_state()
    options: dict[str, Any] = {"max_new_tokens": NEW, "generator": generator}
    for call in (
        lambda: model.default_sampler(max_new_tokens=NEW),
        lambda: model.generate(PROMPT, **options),
        lambda: model.generate(PROMPT, steps=2, **options),
        lambda: _evaluated(model, method=nemotron_sigma_method()),
    ):
        with pytest.raises(error, match=message):
            call()
    assert counted.calls == 0
    assert torch.equal(generator.get_state(), before)


def test_the_ends_of_the_configuration_are_used() -> None:
    """The sampler declared names no ends: the configuration's are read when it
    runs, and ends that are given take their place."""
    options: dict[str, Any] = {"max_new_tokens": NEW, "steps": 2, "block_length": 4}
    model = _model(**DISTILLED)
    model.config.sampling_gamma_bounds = [-1.0, 2.0]
    ids = _ids(model, **options)
    given = _ids(_model(**DISTILLED), sampling_gamma_bounds=(-1.0, 2.0), **options)
    assert_same_bits(ids, given, "tokens")
    assert not torch.equal(ids, _ids(_model(**DISTILLED), **options))


# --- the settings are those of the published checkpoints ----------------------------


ROWS = [row for row in CHECKPOINTS if row["model"] == "NemotronLabsSigmaModel"]
each_row = pytest.mark.parametrize("row", ROWS, ids=lambda row: row["name"])
UNREAD = {
    f"nemotron-labs-sigma-distill-{size}-nfe{steps}"
    for size in ("8b", "3b")
    for steps in (2, 16)
}
"""The rows whose ``generation_config.json`` was not read: there was no local
copy."""
CODE = "modeling_nemotron_labs_sigma.py"
WITH_CODE = {"nemotron-labs-sigma-8b-instruct", "nemotron-labs-sigma-distill-8b-nfe4"}
"""The rows of whose repository there was a local copy of the publisher's code."""


@each_row
def test_generate_runs_the_checkpoints_row(
    row: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The method and the sampler that ``generate`` runs on a small model with
    the values recorded of the checkpoint's configuration, against the table of
    the known checkpoints. That the table agrees with the publisher is not
    shown here."""
    values = row["files"]["config.json"]["values"]
    torch.manual_seed(0)
    model = cast(
        NemotronLabsSigmaModel, AutoModel.from_config(_config(**values)).eval()
    )
    ran: list[tuple[Any, Any]] = []

    class Stopped(Exception):
        pass

    def generate(self: Any, bound: Any, *args: Any, **options: Any) -> Any:
        ran.append((bound.method, self))
        raise Stopped

    monkeypatch.setattr(NemotronSigmaSampler, "generate", generate)
    with pytest.raises(Stopped):
        model.generate(PROMPT, **generate_arguments(row, 128))
    ((method, sampler),) = ran
    expected = made(row["method"], model)
    for part in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, part)) == to_config(getattr(expected, part))
    assert method.time_input == expected.time_input
    assert to_config(sampler) == to_config(made(row["sampler"], model))


@each_row
def test_the_recorded_published_files_fit_the_row(row: dict[str, Any]) -> None:
    """Against the values recorded in the table, which were read once, by hand,
    from local copies of the pinned files; neither the files nor their digests
    are checked here. The generation configuration of a distilled checkpoint
    repeats the settings of the row's sampler; that of another holds token ids
    only, and the Instruct models' end-of-sequence id is not the configuration's
    (``generate`` reads neither)."""
    files, name = row["files"], row["name"]
    assert all(len(files[file]["sha256"]) == 64 for file in files)
    sampler = made(row["sampler"], None)
    config = files["config.json"]["values"]
    common = {"block_size": 32, "eos_token_id": EOS, "pad_token_id": None}
    distilled = "distill" in name
    if distilled:
        assert config == common | DISTILLED | {"native_nfe": sampler.steps}
        assert name.endswith(f"-nfe{sampler.steps}")
    else:
        assert config == common
    assert (CODE in files) is (name in WITH_CODE)
    if CODE in files:
        defaults = files[CODE]["values"]["generate"]
        mine = inspect.signature(NemotronLabsSigmaModel.generate).parameters
        assert defaults["max_new_tokens"] == mine["max_new_tokens"].default == 128
        assert defaults["guidance_scale"] == sampler.guidance_scale
        others = ("steps", "block_length", "sampler", "score_temp")
        assert all(defaults[other] is None for other in others)
    assert ("generation_config.json" not in files) is (name in UNREAD)
    assert row.get("not_read", []) == (
        ["generation_config.json"] if name in UNREAD else []
    )
    if name in UNREAD:
        return
    generation = files["generation_config.json"]["values"]
    if distilled:
        assert generation == {
            "bos_token_id": 1,
            "eos_token_id": EOS,
            "native_nfe": sampler.steps,
            "block_length": sampler.block_length,
            "precision": "BF16",
            "decoding": "blockwise_diffusion",
            "sampler": sampler.method,
            "guidance_scale": sampler.guidance_scale,
            "score_temp": sampler.score_temp,
            "self_conditioning": "carry",
            "calls_per_block": sampler.steps + 1,
            "time_schedule": "log_snr",
            "sampling_gamma_bounds": config["sampling_gamma_bounds"],
        }
    else:
        instruct = name.endswith("-instruct")
        assert ("_note" in generation) is instruct
        ids = {key: value for key, value in generation.items() if key != "_note"}
        assert ids == {"bos_token_id": 1, "eos_token_id": 11 if instruct else 2}


# --- the entries with the method and the sampler left out ----------------------------


class Prompted(GenerationTask):
    """Three prompts, 128 tokens after each, the default sampler's number."""

    def examples(self) -> list[dict[str, Any]]:
        return [{"prompt": [first, first + 1]} for first in (20, 30, 40)]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        ids = torch.tensor(example["prompt"] + [1] * 128)
        return GenerationRequest(
            seq_len=130, prompt_ids=ids, prompt_mask=torch.arange(130) < 2
        )

    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        return TaskScores([{"sum": float(row.sum())} for row in tokens])


def _written(model: NemotronLabsSigmaModel) -> dict[str, Any]:
    """The defaults of ``model``, written out."""
    if model.config.native_family is None:
        sampler = NemotronSigmaSampler(
            32, method="ddpm", block_length=64, score_temp=0.75, max_new_tokens=128
        )
    else:
        sampler = NemotronSigmaSampler(
            2, method="fresh_x0", block_length=32, score_temp=1.0, max_new_tokens=128
        )
    return {"method": nemotron_sigma_method(), "sampler": sampler}


def _evaluated(model: nn.Module, batch_size: int = 1, **given: Any) -> str:
    return evaluate(
        model,
        Prompted(),
        generator=_generator(),
        batch_size=batch_size,
        keep_tokens=True,
        weights_sha256=True,
        **given,
    ).to_json()


@pytest.mark.parametrize("distilled", [False, True])
def test_the_record_is_that_of_the_defaults_written(distilled: bool) -> None:
    model = _model(**(DISTILLED if distilled else {}))
    written = _written(model)
    expected = _evaluated(model, **written)
    declared = model.default_sampler(max_new_tokens=128)
    assert _evaluated(model, sampler=declared) == expected
    assert _evaluated(model, method=written["method"], sampler=declared) == expected
    sampler = json.dumps(json.loads(expected)["conditions"]["sampler"])
    assert "nemotron_sigma" in sampler
    assert ("fresh_x0" in sampler) is distilled

    def swept(**given: Any) -> Any:
        samplers = {"a": written["sampler"]}
        options: dict[str, Any] = {"seed": 3, "batch_size": 1}
        result = sweep_samplers(model, Prompted(), samplers, **options, **given)
        return result.results["a"].to_json()

    assert swept() == swept(method=written["method"])


@pytest.mark.parametrize("distilled", [False, True])
def test_the_length_is_asked_for_where_no_sampler_is_given(distilled: bool) -> None:
    """The sampler generates one number of tokens, which these entries do not
    tell the class: ``evaluate`` refuses in the words of ``default_sampler()``,
    which name the way out, also for the length that ``generate`` has by
    default; ``generate`` has its own."""
    model = _model(**(DISTILLED if distilled else {}))
    counted = Counter(model)
    with pytest.raises(TypeError) as wanted:
        model.default_sampler()
    message = str(wanted.value)
    assert message.startswith("NemotronLabsSigmaModel needs max_new_tokens")
    assert "sampler=model.default_sampler(max_new_tokens=N)" in message
    with pytest.raises(TypeError) as settings:  # no other setting stands for it
        model.default_sampler(steps=2, block_length=4)
    assert str(settings.value) == message
    omitted: list[dict[str, Any]] = [{}, {"method": nemotron_sigma_method()}]
    for given in omitted:
        with pytest.raises(TypeError) as raised:
            _evaluated(model, **given)
        assert str(raised.value) == message
    assert counted.calls == 0
    assert _output(model, PROMPT).sequences.shape == (1, P + 128)


IDS = [[5, 6, 7, 8], [9, 10, 11, 12]]


def test_an_entry_that_the_family_cannot_use_refuses_alike() -> None:
    """Whichever way the defaults come: several rows, the loss and the bound of
    masked diffusion, which the method has not, and the step form, which the
    sampler has not."""
    model = _model()
    written = _written(model)
    method = {"method": written["method"]}
    counted = Counter(model)

    def scored(task: Any) -> Callable[..., Any]:
        return lambda **given: evaluate(model, task, generator=_generator(), **given)

    loss = HeldOutBatchOneLoss(IDS, num_replicates=1)
    bound = MaskedLikelihoodBound(IDS, num_time_samples=1)
    entries: list[tuple[type[Exception], str, dict[str, Any], Callable[..., Any]]] = [
        (
            ValueError,
            "generates one row",
            method,
            lambda **given: _evaluated(model, 2, sampler=written["sampler"], **given),
        ),
        (ValueError, "for inference only", method, scored(loss)),
        (IncompatibleComponentsError, "HasMaskingSchedule", method, scored(bound)),
        (
            ValueError,
            "no step form",
            method,
            lambda **given: written["sampler"].scheduler(model, **given),
        ),
    ]
    for error, match, given, entry in entries:
        messages = []
        for options in ({}, given):
            with pytest.raises(error, match=match) as raised:
                entry(**options)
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
    wrap: Callable[..., nn.Module],
) -> None:
    inner = _model(**DISTILLED)
    wrapper = wrap(inner)
    counted = Counter(wrapper)
    options: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": P + NEW}
    sampler = SETTINGS["distilled, blocks"][2]
    expected = sampler.sample(inner, generator=_generator(), **options)
    assert counted.calls == 0
    actual = sampler.sample(wrapper, generator=_generator(), **options)
    assert_same_bits(actual.tokens, expected.tokens, "tokens")
    assert counted.calls == expected.nfe

    sampler = inner.default_sampler(max_new_tokens=128)
    record = _evaluated(wrapper, sampler=sampler)
    assert counted.calls > cast(int, expected.nfe)
    assert record == _evaluated(wrapper, **_written(inner))
    # These wrappers pass no method on, as for any transformers model.
    assert not hasattr(wrapper, "generate")


def test_a_compiled_model_needs_the_method() -> None:
    """The wrapper of ``torch.compile`` is not removed, so nothing is declared."""
    model = _model()
    counted = Counter(model)
    compiled = cast(nn.Module, torch.compile(model, backend="eager"))
    with pytest.raises(TypeError, match=r"^sample needs method=.*OptimizedModule"):
        _written(model)["sampler"].sample(compiled, prompt_ids=PROMPT, seq_len=P + 128)
    with pytest.raises(TypeError, match=r"^evaluate needs sampler=.*OptimizedModule"):
        _evaluated(compiled, method=nemotron_sigma_method())
    assert counted.calls == 0


# --- subclasses ----------------------------------------------------------------------


class Inheriting(NemotronLabsSigmaModel):
    """The same computation: the defaults hold."""


class Overriding(NemotronLabsSigmaModel):
    """Another ``forward`` than the one the defaults were declared for."""

    capabilities = NemotronLabsSigmaModel.capabilities

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


class DeclaringTheMethod(Overriding):
    def default_method(self) -> Any:
        return super().default_method()


class DeclaringBoth(DeclaringTheMethod):
    # Without generate's settings but for the length, which is always given.
    def default_sampler(self, *, max_new_tokens: int = 128) -> Any:  # ty: ignore[incompatible-method-override]
        return NemotronSigmaSampler(1, block_length=4, max_new_tokens=max_new_tokens)


def test_a_subclass_with_the_same_computation_has_the_defaults() -> None:
    options: dict[str, Any] = {"max_new_tokens": NEW, "steps": 2, "block_length": 4}
    ids = _ids(_model(), **options)
    assert_same_bits(_ids(_model(Inheriting), **options), ids, "tokens")


@pytest.mark.parametrize(
    ("cls", "missing"),
    [(Overriding, "default_method"), (DeclaringTheMethod, "default_sampler")],
)
def test_a_subclass_that_computes_something_else_does_not_generate(
    cls: type[NemotronLabsSigmaModel], missing: str
) -> None:
    """Its parent's defaults are not used without a word, by ``generate`` or by
    the entries; the sampler takes the model with a method."""
    model = _model(cls)
    counted = Counter(model)
    reason = f"{cls.__name__} has no {missing}.*Overriding overrides forward"
    with pytest.raises(TypeError, match=f"^generate uses .*{reason}") as raised:
        model.generate(PROMPT, max_new_tokens=NEW)
    assert "sampler.sample(model, method=method, ...)" in str(raised.value)
    with pytest.raises(TypeError, match=r"^evaluate needs sampler="):
        _evaluated(model, method=nemotron_sigma_method())
    assert counted.calls == 0
    output = SETTINGS["steps and blocks"][2].sample(
        model, method=nemotron_sigma_method(), prompt_ids=PROMPT, seq_len=P + NEW
    )
    assert counted.calls == output.nfe


def test_a_subclass_that_declares_its_own_generates_with_them() -> None:
    model = _model(DeclaringBoth)
    # The prompt's write, 1 + 1 calls on each of two blocks, the first's write.
    assert _output(model, PROMPT, max_new_tokens=NEW).nfe == 1 + 2 * 2 + 1
    with pytest.raises(TypeError, match="steps"):  # its sampler takes none
        model.generate(PROMPT, max_new_tokens=NEW, steps=2)


# --- what is refused -----------------------------------------------------------------


OUTSIDE = torch.tensor([[5, VOCAB]])
PADDED = torch.tensor([[0, 1, 1, 1, 1]])
Refusal = tuple[dict[str, Any], type[Exception], str]
REFUSED: dict[str, Refusal] = {
    "a length of None": ({"max_new_tokens": None}, TypeError, "max_new_tokens"),
    "zero": ({"max_new_tokens": 0}, ValueError, "max_new_tokens"),
    "not an integer": ({"max_new_tokens": 2.0}, TypeError, "max_new_tokens"),
    "too long": ({"max_new_tokens": 16384}, ValueError, "original context"),
    "steps": ({"steps": -1}, ValueError, "^steps must be"),
    "transition": ({"transition": "euler"}, ValueError, "'ddpm', 'ddim', 'fresh_x0'"),
    "blocks": ({"block_length": 0}, ValueError, "^block_length"),
    "score_temp": ({"score_temp": 0.0}, ValueError, "^score_temp"),
    "guidance": ({"guidance_scale": float("inf")}, ValueError, "guidance_scale"),
    "ends": ({"sampling_gamma_bounds": (3.0, -3.0)}, ValueError, "clean end below"),
    "two rows": ({"input_ids": PROMPT.repeat(2, 1)}, ValueError, "generates one row"),
    "no prompt": ({"input_ids": PROMPT[:, :0]}, ValueError, "at least one token"),
    "an id outside": ({"input_ids": OUTSIDE}, ValueError, "vocabulary"),
    "one row's ids": ({"input_ids": PROMPT[0]}, ValueError, "^input_ids must be"),
    "a list": ({"input_ids": PROMPT.tolist()}, TypeError, "^input_ids must be"),
    "real ids": ({"input_ids": PROMPT.float()}, TypeError, "^input_ids must be"),
    "a mask's shape": (
        {"attention_mask": torch.ones(1, P - 1, dtype=torch.long)},
        ValueError,
        "^attention_mask .* must have the shape",
    ),
    "padding": (
        {"attention_mask": PADDED},
        IncompatibleComponentsError,
        "does not take padding",
    ),
    "fresh_x0": (
        {"transition": "fresh_x0"},
        IncompatibleComponentsError,
        "no native_family",
    ),
}
REFUSED_BY_A_DISTILLED: dict[str, Refusal] = {
    "other steps": ({"steps": 4}, IncompatibleComponentsError, "exactly 2 steps"),
    "the other steps": ({"steps": 32}, IncompatibleComponentsError, "exactly 2 steps"),
}


@pytest.mark.parametrize(
    ("distilled", "name"),
    [(False, name) for name in REFUSED] + [(True, n) for n in REFUSED_BY_A_DISTILLED],
)
def test_a_wrong_value_is_refused_before_the_model_runs(
    distilled: bool, name: str
) -> None:
    given, error, message = (REFUSED_BY_A_DISTILLED if distilled else REFUSED)[name]
    model = _model(**(DISTILLED if distilled else {}))
    counted = Counter(model)
    generator = _generator()
    before, default = generator.get_state(), torch.get_rng_state()
    options: dict[str, Any] = {
        "input_ids": PROMPT,
        "max_new_tokens": NEW,
        "generator": generator,
        **given,
    }
    with pytest.raises(error, match=message):
        model.generate(**options)
    assert counted.calls == 0
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.get_rng_state(), default)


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
        # The publisher's other arguments.
        "sampler",
        "time_schedule",
        "time_rho",
        "last_step_sampling",
        "stop_strings",
        "tokenizer",
        "method",
    ],
)
def test_an_argument_that_is_not_taken_is_a_type_error(name: str) -> None:
    """Also with the value that would change nothing."""
    model = _model()
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        model.generate(PROMPT, max_new_tokens=NEW, **cast(Any, {name: None}))
    assert counted.calls == 0


@pytest.mark.parametrize("distilled", [False, True])
def test_the_length_left_out_is_128(distilled: bool) -> None:
    """The default of the publisher's routine, for both kinds of checkpoint."""
    model = _model(**(DISTILLED if distilled else {}))
    omitted = _output(model, PROMPT, generator=_generator())
    given = _output(model, PROMPT, max_new_tokens=128, generator=_generator())
    assert omitted.sequences.shape == (1, P + 128)
    _assert_the_samplers(
        omitted,
        _written(model)["sampler"].sample(
            model, prompt_ids=PROMPT, seq_len=P + 128, generator=_generator()
        ),
    )
    assert_same_bits(omitted.sequences, given.sequences, "sequences")
    assert omitted.nfe == given.nfe


def test_the_length_and_the_settings_are_keywords() -> None:
    model = cast(Any, _model())
    with pytest.raises(TypeError, match="positional"):
        model.generate(PROMPT, None, 4)


# --- transformers' side ---------------------------------------------------------------


def test_the_model_is_not_one_of_transformers_generation(tmp_path: Path) -> None:
    """No ``GenerationMixin``: no generation configuration is attached, saved or
    read, and the model that is read back is of the same kind and generates the
    same."""
    names = [base.__name__ for base in NemotronLabsSigmaModel.__mro__]
    assert not [name for name in names if "GenerationMixin" in name]
    model = _model(**DISTILLED)
    assert not model.can_generate()
    assert getattr(model, "generation_config", None) is None
    expected = _ids(model, max_new_tokens=NEW)
    model.save_pretrained(tmp_path)
    assert not (tmp_path / "generation_config.json").exists()

    # A file beside the weights changes nothing.
    settings = {"eos_token_id": int(expected[0, P]), "steps": 1, "max_new_tokens": 1}
    (tmp_path / "generation_config.json").write_text(json.dumps(settings))
    again = AutoModel.from_pretrained(tmp_path)
    assert type(again) is NemotronLabsSigmaModel and isinstance(again, PreTrainedModel)
    samplers = [m.default_sampler(max_new_tokens=NEW) for m in (again, model)]
    assert to_config(samplers[0]) == to_config(samplers[1])
    assert_same_bits(_ids(again, max_new_tokens=NEW), expected, "tokens")


IMPORTS = """
{first}
import torch
from dlmkit.models import NemotronLabsSigmaConfig, NemotronLabsSigmaModel

config = NemotronLabsSigmaConfig(
    vocab_size=16, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
    num_attention_heads=2, num_key_value_heads=1, head_dim=8,
)
model = NemotronLabsSigmaModel(config)
ids = model.generate(torch.tensor([[1, 2]]), max_new_tokens=2, steps=1)
assert ids.shape == (1, 4)
"""


@pytest.mark.parametrize(
    "first",
    [
        "import dlmkit.models.nemotron_sigma.modeling_nemotron_sigma",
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
