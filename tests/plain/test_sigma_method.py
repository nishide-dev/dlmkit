"""Nemotron-Labs-Sigma through ``nemotron_sigma_method`` and
``NemotronSigmaSampler`` bound to the publisher-named
``NemotronLabsSigmaModel``, at small sizes with seeded random weights, on the
CPU with one intra-op thread. Every comparison is bit for bit:

- with the composed model of ``nemotron_sigma_config`` in the same process,
  with the same weights: the predictions of the calls of a generation and what
  the cache holds, and whole runs of the sampler (every step's state, logits
  and estimates, the backbone's inputs and outputs, the cache after each
  write, the tokens, the number of calls and the generator afterwards). The
  two networks share one implementation of the call, and the two models one of
  the prediction and one sampler, so a regression of that shared code does not
  show here;
- with the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``sigma`` and ``sigma_sampler``;
- with the references recorded from the publisher's own ``generate``
  (``tests/models/ports/test_nemotron_sigma_generation.py`` describes them).

The last two are compared only where the environment is the recorded one (else
skipped as not run). The method computes no loss: the refusal is tested.
"""

import re
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import (
    llada_method,
    nemotron_sigma_distilled_sampler,
    nemotron_sigma_method,
    nemotron_sigma_sampler,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DiffusionLanguageModel,
    NemotronSigmaConfig,
    NemotronSigmaModel,
    nemotron_sigma_config,
)
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from dlmkit.models.nemotron_sigma.published import nemotron_sigma_method_options
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronSigmaSampler, nemotron_sigma
from tests.models.ports import sigma_cases
from tests.models.ports import test_nemotron_sigma_generation as generation
from tests.models.ports.test_nemotron_sigma_published import DISTILLED, write_published
from tests.plain.baseline import cases, inputs, record
from tests.plain.test_sigma_network import _skip_in_another_environment
from tests.plain.test_transformer_mdlm import _compare_with_baseline
from tests.support.bits import assert_same_bits

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
READ = ("vocab_size", "embed_dim", "native_family", "native_nfe")
"""The fields of the network's configuration that the sampler reads, but for
``sampling_gamma_bounds`` and the rotary embedding's original context."""


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    with record.one_thread():
        yield


# --- the pair: the composed model and the bound plain model ---------------------


def plain_config(port: NemotronSigmaConfig) -> NemotronLabsSigmaConfig:
    """The port's sizes, token ids and distilled settings under the
    publisher's names (``sampling_gamma_bounds`` apart: the publisher's
    configuration takes only the published pair)."""
    names = (
        *READ,
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        "rms_norm_eps",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    )
    return NemotronLabsSigmaConfig(**{name: getattr(port, name) for name in names})


def bound_of(composed: DiffusionLanguageModel) -> BoundMethod:
    """The plain network with the composed model's weights under the
    published names, in its dtype and mode, bound to the preset's method."""
    port = cast(NemotronSigmaModel, composed.network)
    config = cast(NemotronSigmaConfig, port.config)
    network = NemotronLabsSigmaModel(plain_config(config))
    # Set on the built network, where nothing refuses the recorded case's pair.
    network.config.sampling_gamma_bounds = config.sampling_gamma_bounds
    cast(nn.Module, network).to(port.dtype)
    network.load_state_dict(
        {sigma_cases.published_name(k): v for k, v in port.state_dict().items()},
        strict=True,
    )
    return nemotron_sigma_method().bind(network).train(composed.training)


def assert_same_outputs(mine: record.Outputs, theirs: record.Outputs) -> None:
    assert mine.tensors and sorted(mine.tensors) == sorted(theirs.tensors)
    for key, value in theirs.tensors.items():
        assert_same_bits(mine.tensors[key], value, key)
        # Equal bits let a NaN match a NaN; none is expected here.
        assert not bool(value.isnan().any()), key
    assert mine.values == theirs.values


# --- the method and the samplers -------------------------------------------------


def test_the_method_and_the_sampler_are_the_composed_presets() -> None:
    method, config = nemotron_sigma_method(), nemotron_sigma_config()
    for name in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, name)) == getattr(config, name), name
    assert method.time_input == config.time_input == "t"
    assert to_config(nemotron_sigma_sampler()) == config.sampler


@pytest.mark.parametrize("steps", [2, 4, 8, 16])
def test_the_distilled_sampler_is_the_one_a_distilled_checkpoint_sets(
    steps: int,
) -> None:
    published = {
        **sigma_cases.published_config(sigma_cases.BASE),
        **DISTILLED,
        "native_nfe": steps,
    }
    stored = nemotron_sigma_method_options(published, {})["sampler"]
    assert to_config(nemotron_sigma_distilled_sampler(steps)) == to_config(stored)


@pytest.mark.parametrize("distilled", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_what_the_sampler_reads_is_the_same_on_both_classes(
    tmp_path: Path, distilled: bool, dtype: str
) -> None:
    """Of the same published file: the fields of the configuration (the last
    three None when the file lacks them) and the two methods."""
    composed, bound = _loaded(tmp_path, dtype, distilled=distilled)
    port, plain = cast(Any, composed.network), cast(Any, bound.network)
    for name in (*READ, "sampling_gamma_bounds"):
        assert getattr(plain.config, name) == getattr(port.config, name), name
    expected = ("phased_dmd", 4, [-3.0, 6.0]) if distilled else (None, None, None)
    assert (
        plain.config.native_family,
        plain.config.native_nfe,
        plain.config.sampling_gamma_bounds,
    ) == expected
    key = "original_max_position_embeddings"
    assert plain.config.rope_parameters[key] == port.config.rope_parameters[key]
    assert plain.config.rope_parameters[key] == 16384
    assert_same_bits(
        plain.normalized_embedding_matrix(), port.normalized_embedding_matrix(), "table"
    )
    for mine, theirs in zip(
        plain.gamma_endpoints(), port.gamma_endpoints(), strict=True
    ):
        assert_same_bits(mine, theirs, "end")


# --- a published file, read by both classes ---------------------------------------


def _loaded(
    directory: Path, dtype: str, *, distilled: bool = False, convert: bool = False
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """Both classes from one file in the published layout and mix of dtypes,
    without a dtype argument; with ``convert``, ``.to(dtype)`` afterwards."""
    write_published(directory, DTYPES[dtype], distilled=distilled)
    composed = DiffusionLanguageModel.from_pretrained(directory).eval()
    network = NemotronLabsSigmaModel.from_pretrained(directory).eval()
    if convert:
        composed = composed.to(DTYPES[dtype])
        cast(nn.Module, network).to(DTYPES[dtype])
    for model in (composed.network, network):
        assert {p.dtype for p in model.parameters()} == {DTYPES[dtype]}
    return composed, nemotron_sigma_method().bind(network)


def _calls(model: Any) -> record.Outputs:
    """The predictions of the calls of a generation at the published width of
    the state, without and with a cache, and the cache."""
    outputs = record.Outputs()
    clean = cases.tokens(2, 11, seed=250)
    calls = cases.sigma_states(clean, prompt=3, block=cases.BLOCK, seed=251)
    record.add_call_predictions(outputs, model, calls)
    return outputs


@pytest.mark.parametrize("distilled", [False, True])
@pytest.mark.parametrize("convert", [False, True], ids=["as-loaded", "converted"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_published_file_predicts_and_generates_as_the_composed_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dtype: str,
    convert: bool,
    distilled: bool,
) -> None:
    for module in (cases, inputs):
        monkeypatch.setattr(module, "SIGMA_WIDTH", sigma_cases.EMBED_DIM)
    composed, bound = _loaded(tmp_path, dtype, distilled=distilled, convert=convert)
    with torch.no_grad():
        assert_same_outputs(_calls(bound), _calls(composed))
    sampler = NemotronSigmaSampler(
        4,
        method="fresh_x0" if distilled else "ddpm",
        block_length=4,
        max_new_tokens=10,
    )
    assert_same_outputs(_sample(bound, sampler), _sample(composed, sampler))


def _sample(model: Any, sampler: NemotronSigmaSampler) -> record.Outputs:
    outputs, generator = record.Outputs(), record.seeded(5)
    sample = sampler.sample(
        model,
        prompt_ids=cases.tokens(1, 3, seed=260),
        seq_len=3 + sampler.max_new_tokens,
        generator=generator,
    )
    record.add_sample(outputs, "sample", sample, generator)
    return outputs


# --- the baseline's procedures ------------------------------------------------------


def _predictions(side: Callable[[DiffusionLanguageModel], Any], dtype: torch.dtype):
    """The procedure of ``record.sigma`` on ``side`` of its model."""
    outputs = record.Outputs()
    model = side(cases.sigma(seed=20).to(dtype).eval())
    with torch.no_grad():
        clean = cases.tokens(2, 11, seed=250)
        calls = cases.sigma_states(clean, prompt=3, block=cases.BLOCK, seed=251)
        record.add_call_predictions(outputs, model, calls)
        alone = cases.sigma_block_state(2, first=7, block=cases.BLOCK, seed=252)
        record.add_prediction(outputs, "alone", model.predict(alone))
    return outputs


def _samples(side: Callable[[DiffusionLanguageModel], Any], dtype: torch.dtype):
    """The procedure of ``record.sigma_sampler`` on ``side`` of its models."""
    outputs = record.Outputs()
    prompt = cases.tokens(1, 3, seed=260)
    model = side(cases.sigma(seed=21).to(dtype))
    distilled = side(cases.sigma(seed=21, distilled=True).to(dtype))
    runs = [(name, model, each) for name, each in cases.sigma_samplers().items()]
    runs.append(("fresh_x0", distilled, cases.distilled_sigma_sampler()))
    for index, (name, network, sampler) in enumerate(runs):
        generator = record.seeded(261 + index)
        sample = sampler.sample(
            network,
            prompt_ids=prompt,
            seq_len=3 + cases.SIGMA_NEW_TOKENS,
            generator=generator,
        )
        record.add_sample(outputs, name, sample, generator)
    return outputs


PROCEDURES = {"sigma": _predictions, "sigma_sampler": _samples}


def _composed(model: DiffusionLanguageModel) -> DiffusionLanguageModel:
    return model


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("case", list(PROCEDURES))
def test_the_bound_procedures_give_the_composed_models_bits(
    case: str, dtype: str
) -> None:
    """The predictions, and ``ddpm`` and ``ddim`` without and with guidance
    and ``fresh_x0``: tokens, number of calls, generator."""
    procedure = PROCEDURES[case]
    mine = procedure(bound_of, DTYPES[dtype])
    assert_same_outputs(mine, procedure(_composed, DTYPES[dtype]))
    if case == "sigma_sampler":
        # 3 blocks of 5 calls (10 with guidance), and 3 writes.
        assert {k: v for k, v in mine.values.items() if k.endswith("nfe")} == {
            "ddpm/nfe": 18,
            "ddpm/guided/nfe": 33,
            "ddim/nfe": 18,
            "ddim/guided/nfe": 33,
            "fresh_x0/nfe": 18,
        }


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", list(PROCEDURES))
def test_the_bound_procedures_match_the_baseline(case: str) -> None:
    outputs = record.finish(PROCEDURES[case](bound_of, torch.float32))
    _compare_with_baseline(case, outputs)


# --- the publisher's generation ------------------------------------------------------

EVERY_RUN = pytest.mark.parametrize("name", sorted(generation.CASES))
EVERY_DTYPE = pytest.mark.parametrize("dtype", sorted(generation.DTYPES))


def _plain_model(dtype: torch.dtype, case: sigma_cases.GenerationCase) -> BoundMethod:
    """What ``generation._model`` builds, with the plain class: from the
    case's ``config.json``."""
    config = NemotronLabsSigmaConfig.from_dict(sigma_cases.generation_config(case))
    network = NemotronLabsSigmaModel(config)
    weights = sigma_cases.weights(torch.float32, case.setting)
    network.load_state_dict(
        {sigma_cases.published_name(name): value for name, value in weights.items()},
        strict=True,
    )
    cast(nn.Module, network).to(dtype).eval()
    return nemotron_sigma_method().bind(network)


def _plain_network(model: BoundMethod) -> Any:
    """What the port's probes read of a network, by the port's names."""
    network = model.network
    assert isinstance(network, NemotronLabsSigmaModel)
    return SimpleNamespace(
        model=network.encoder,
        lm_head=network.diffusion_head,
        normalized_embedding_matrix=network.normalized_embedding_matrix,
        gamma_endpoints=network.gamma_endpoints,
    )


@pytest.fixture
def on_the_plain_class(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Makes the port's own comparison (``generation``) build, probe and
    sample the plain class."""
    composed_sampler = generation._sampler

    def sampler(case: sigma_cases.GenerationCase, model: Any) -> NemotronSigmaSampler:
        if not case.distilled:
            return composed_sampler(case, model)
        stored = to_config(nemotron_sigma_distilled_sampler(case.steps))
        return NemotronSigmaSampler.from_config(
            {**stored, "max_new_tokens": case.max_new_tokens}
        )

    def switch() -> None:
        monkeypatch.setattr(generation, "_model", _plain_model)
        monkeypatch.setattr(generation, "_network", _plain_network)
        monkeypatch.setattr(generation, "_sampler", sampler)

    return switch


@EVERY_DTYPE
@EVERY_RUN
def test_the_generation_gives_the_composed_models_bits(
    name: str, dtype: str, on_the_plain_class: Callable[[], None]
) -> None:
    case = generation.CASES[name]
    theirs, expected, composed = generation._run(case, generation.DTYPES[dtype])
    on_the_plain_class()
    mine, probes, plain = generation._run(case, generation.DTYPES[dtype])
    assert isinstance(composed.network, NemotronSigmaModel)
    assert isinstance(plain.network, NemotronLabsSigmaModel)
    assert torch.equal(mine.tokens, theirs.tokens)
    assert mine.nfe == theirs.nfe == len(probes["calls"])
    assert mine.lengths is None and theirs.lengths is None
    assert len(probes["steps"]) == case.blocks * (case.steps + 1)
    for part in ("steps", "backbone", "writes"):
        assert probes[part] and probes[part] == expected[part], part


@pytest.mark.recorded_environment
@EVERY_DTYPE
@EVERY_RUN
def test_the_generation_gives_the_publishers_bits(
    name: str, dtype: str, on_the_plain_class: Callable[[], None]
) -> None:
    """The port's comparison itself, with the plain class: the tokens, the
    number of calls, every step, the backbone's inputs and outputs, the cache
    after each write, the table and the ends."""
    recorded = generation._reference(generation.CASES[name])
    _skip_in_another_environment(recorded["environment"])
    on_the_plain_class()
    generation.test_the_run_gives_the_publishers_bits(name, dtype, None)


# --- the refusals ---------------------------------------------------------------------


def _pair() -> tuple[DiffusionLanguageModel, BoundMethod]:
    composed = cases.sigma(seed=20).eval()
    return composed, bound_of(composed)


def _watch(model: nn.Module) -> list[str]:
    """The names of the modules that run, as they start."""
    ran: list[str] = []
    for name, module in model.named_modules():
        module.register_forward_pre_hook(lambda *_, name=name: ran.append(name))
    return ran


def _message(error: type[Exception], call: Callable[[], object]) -> str:
    with pytest.raises(error) as raised:
        call()
    return str(raised.value)


def test_the_loss_is_refused_before_any_computation() -> None:
    """With the composed model's message, from both entries: no module of the
    network runs and nothing is drawn."""
    composed, bound = _pair()
    composed.train()
    bound.train()
    ran = _watch(bound.model)
    batch = {"input_ids": cases.tokens(2, 11, seed=1)}
    generator = record.seeded(2)
    before, default = generator.get_state(), torch.random.get_rng_state()
    messages = {
        _message(ValueError, call)
        for call in (
            lambda: composed(**batch, generator=generator),
            lambda: bound(**batch, generator=generator),
            lambda: bound.method.loss(bound.model, batch, generator),
        )
    }
    assert len(messages) == 1 and "for inference only" in messages.pop()
    assert ran == []
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.random.get_rng_state(), default)


@pytest.mark.parametrize(
    ("distilled", "sampler", "match"),
    [
        (False, {"steps": 2, "method": "fresh_x0"}, "native_family 'phased_dmd'"),
        (True, {"steps": 2, "method": "fresh_x0"}, "exactly 4 steps"),
        (True, {"steps": 32}, "exactly 4 steps"),
    ],
)
def test_what_the_configuration_refuses_is_refused_as_for_the_composed_model(
    distilled: bool, sampler: dict[str, Any], match: str
) -> None:
    composed = cases.sigma(seed=21, distilled=distilled).eval()
    bound = bound_of(composed)
    ran = _watch(bound.model)
    built = NemotronSigmaSampler(block_length=4, max_new_tokens=4, **sampler)
    messages = {
        _message(IncompatibleComponentsError, lambda m=model: _sample(m, built))
        for model in (composed, bound)
    }
    assert len(messages) == 1 and re.search(match, messages.pop())
    assert ran == []


class _OtherNetwork(nn.Module):
    """A network that declares every capability the sampler uses, but is not
    a Sigma network."""

    capabilities = nemotron_sigma._REQUIRED_NETWORK
    vocab_size = cases.VOCAB
    state_type = NemotronLabsSigmaModel.state_type

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        **fields: Any,
    ) -> None:
        raise AssertionError("called")


def test_another_network_is_refused_with_the_message_of_before() -> None:
    bound = nemotron_sigma_method().bind(_OtherNetwork())
    message = _message(
        IncompatibleComponentsError,
        lambda: nemotron_sigma_sampler().check(cast(Any, bound)),
    )
    assert message == (
        "NemotronSigmaSampler is the generation of the Nemotron-Labs-Sigma "
        "network and reads its embedding table and noise-level ends; the model's "
        "network is _OtherNetwork"
    )


def test_another_method_is_refused_by_the_sampler() -> None:
    """``bind`` compares declarations, and those of a masked method fit; the
    sampler refuses its process before the network runs."""
    _, bound = _pair()
    ran = _watch(bound.model)
    other = llada_method(mask_token_id=cases.MASK).bind(bound.model)
    with pytest.raises(IncompatibleComponentsError, match="process is MaskedDiffusion"):
        _sample(other, NemotronSigmaSampler(2, block_length=4, max_new_tokens=4))
    assert ran == []
