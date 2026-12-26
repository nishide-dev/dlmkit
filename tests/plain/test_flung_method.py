"""FLUNG 8B through ``flung_8b_method`` bound to the publisher-named
``FlungModel``, which holds the embedding table and declares how it is read,
reproduces the composed model of ``flung_8b_config``, at small sizes with
random weights on the CPU, against:

- the composed model in the same process with the same weights under the
  mapped names, bit for bit: every field of the prediction for the calls of
  the block generation (with a target time, a self-conditioning input,
  without and with the cache of a clean prefix) and what the cache holds;
  the tokens, the number of calls and the generator of
  ``FLUNGBlockSampler``; on the runs recorded from the publisher's routine,
  also every call and every estimate. The two share one implementation of the
  network call, of the prediction and of the sampler, so a regression of that
  shared code does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``), cases
  ``flung`` and ``flung_sampler``, bit for bit;
- the references recorded from the publisher's generation routine
  (``tests/models/ports/test_flung_generation.py`` describes them), bit for
  bit, the model read from a file in the published layout.

The two comparisons with records are made only where the environment is the
recorded one (else skipped as not run).

The method does not train: its objective refuses the loss before anything is
computed.
"""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import flung_8b_method, flung_8b_sampler
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DiffusionLanguageModel,
    EmbeddingRepresentation,
    FLUNGConfig,
    flung_8b_config,
)
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.models.flung.published import FLUNG_KEY_MAPPING
from dlmkit.objectives import GaussianCrossEntropyObjective, InferenceOnlyObjective
from dlmkit.registry import to_config
from dlmkit.samplers import FLUNGBlockSampler, SamplerOutput
from dlmkit.types import DiffusionState
from tests.models.ports import flung_cases
from tests.models.ports import test_flung_generation as generation
from tests.models.ports.test_flung_published import write_published
from tests.plain.baseline import cases, record
from tests.plain.test_flung_network import _skip_in_another_environment
from tests.plain.test_nemotron_method import (
    _assert_same_caches,
    _assert_same_samples,
    assert_same,
    assert_same_prediction,
)
from tests.plain.test_transformer_mdlm import _compare_with_baseline

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the composed model and the bound plain model ---------------------


class _NarrowConfig(FlungConfig):
    """The sizes of the baseline's small network. Its MLP width (24) is not a
    multiple of 64, which the published rule cannot give, so the property is
    replaced."""

    # Stated: transformers would generate one with the base fields only.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    @property
    def intermediate_size(self) -> int:
        return 24


def composed_name(name: str) -> str:
    """The composed model's name of a tensor of the plain model."""
    for pattern, target in FLUNG_KEY_MAPPING.items():
        name = re.sub(pattern, target, name)
    return name


def plain_of(composed: DiffusionLanguageModel) -> FlungModel:
    """The plain model with the composed model's weights, dtype and mode (the
    sizes of ``cases.flung``)."""
    port = cast(FLUNGConfig, composed.network.config)
    model = FlungModel(
        _NarrowConfig(
            vocab_size=port.vocab_size,
            d_model=port.hidden_size,
            depth=port.num_layers,
            n_heads=port.num_heads,
        )
    ).to(composed.dtype)
    weights = composed.state_dict()
    names = {name: composed_name(name) for name in model.state_dict()}
    assert sorted(names.values()) == sorted(weights)
    model.load_state_dict({name: weights[old] for name, old in names.items()})
    for name, value in model.state_dict().items():
        assert_same(value, weights[names[name]], name)
    return model.train(composed.training)


def pair(
    seed: int = 1, dtype: torch.dtype = torch.float32
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    composed = cases.flung(seed=seed).to(dtype)
    return composed, flung_8b_method().bind(plain_of(composed))


def network_of(bound: BoundMethod) -> FlungModel:
    assert isinstance(bound.network, FlungModel)
    return bound.network


# --- the method and the sampler ---------------------------------------------------


def test_the_components_are_the_composed_presets_but_for_the_objective() -> None:
    config = flung_8b_config()
    method = flung_8b_method()
    assert to_config(method.process) == config.process
    assert to_config(method.parameterization) == config.parameterization
    assert isinstance(method.objective, InferenceOnlyObjective)
    assert method.time_input == config.time_input == "t"
    assert to_config(flung_8b_sampler()) == config.sampler


def test_the_composed_presets_objective_is_refused_at_bind() -> None:
    """It needs a representation that rounds (``decode_logits``), which the
    model's declaration does not have: the method is built, and bind
    refuses."""
    method = flung_8b_method()
    swapped = method.swap(objective=GaussianCrossEntropyObjective())
    built = DiffusionMethod(
        method.process, method.parameterization, GaussianCrossEntropyObjective()
    )
    model = FlungModel(FlungConfig(vocab_size=16, d_model=16, depth=1, n_heads=2))
    for other in (swapped, built):
        with pytest.raises(
            IncompatibleComponentsError,
            match=r"^GaussianCrossEntropyObjective requires a representation "
            r"satisfying HasTokenEncoding, but FlungTokenRepresentation does not: "
            r".*method 'decode_logits' is missing",
        ):
            other.bind(model)


# --- the table --------------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_bound_representation_reads_the_models_table_as_the_composed_one(
    dtype: str,
) -> None:
    composed, bound = pair(dtype=DTYPES[dtype])
    theirs = composed.representation
    assert isinstance(theirs, EmbeddingRepresentation)
    mine = cast(Any, bound.representation)
    assert mine.embedding is network_of(bound).embed_table
    for name in ("vocab_size", "embedding_dim", "normalize"):
        assert getattr(mine, name) == getattr(theirs, name), name
    assert mine._row_scale() == theirs._row_scale() == 1.2
    ids = cases.tokens(2, 7, seed=3)
    device = torch.device("cpu")
    with torch.no_grad():
        assert_same(mine.encode(ids), theirs.encode(ids), "encode")
        assert_same(mine._rows(device), theirs._rows(device), "rows")


def test_the_row_norm_is_the_one_value_that_a_configuration_can_have() -> None:
    norm = cast(Any, pair()[1].representation)._row_scale()
    assert FlungConfig(embed_scale=norm).embed_scale == norm
    with pytest.raises(ValueError, match="embed_scale"):
        FlungConfig(embed_scale=2 * norm)


def test_the_declaration_adds_nothing_to_the_model() -> None:
    _, bound = pair()
    model = network_of(bound)
    names, modules = list(model.state_dict()), dict(model.named_modules())
    assert bound.representation is not None
    assert list(model.state_dict()) == names
    assert dict(model.named_modules()) == modules
    assert set(bound._modules) == {"model", "method"}


def test_the_table_is_read_through_the_embedding_modules_call() -> None:
    """So that the hooks and adapters on it apply, and a change of the
    weights is seen."""
    _, bound = pair()
    table = network_of(bound).embed_table
    calls: list[int] = []
    handle = table.register_forward_hook(lambda *_: calls.append(1))
    representation = cast(Any, bound.representation)
    with torch.no_grad():
        before = representation.encode(torch.arange(4)[None])
        rows = representation._rows(torch.device("cpu"))
        assert len(calls) == 2
        handle.remove()
        table.weight.mul_(-1)
        assert_same(representation.encode(torch.arange(4)[None]), -before, "encode")
        assert_same(representation._rows(torch.device("cpu")), -rows, "rows")


class _WithoutTable(FlungModel):
    """A network that does not declare its table."""

    token_representation = None


def test_a_model_without_the_declaration_is_refused_by_the_sampler() -> None:
    model = _WithoutTable(FlungConfig(vocab_size=16, d_model=16, depth=1, n_heads=2))
    bound = flung_8b_method().bind(model)
    assert bound.representation is None
    with pytest.raises(IncompatibleComponentsError, match="the model has NoneType"):
        flung_8b_sampler().check(bound)


# --- predictions ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_calls_of_the_block_generation_are_the_composed_models(dtype: str) -> None:
    """In the order of a run, each without and with the cache kept as a run
    keeps it, and what the caches hold after every call."""
    composed, bound = pair(dtype=DTYPES[dtype])
    composed.eval()
    bound.eval()
    clean = cast(Any, composed.representation).encode(cases.tokens(2, 12, seed=30))
    calls = cases.flung_states(clean.detach(), cases.BLOCK, seed=31)
    states = [state for _, state, _ in calls]
    assert {state.target_time is None for state in states} == {True, False}
    caches = DynamicCache(), DynamicCache()
    with torch.no_grad():
        for _, state, keep in calls:
            assert_same_prediction(bound.predict(state), composed.predict(state))
            mine, theirs = (
                model.predict(state, cache=cache, commit_until=keep)
                for model, cache in zip((bound, composed), caches, strict=True)
            )
            assert_same_prediction(mine, theirs)
            _assert_same_caches(*caches)
    assert caches[0].get_seq_length() > 0


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_target_time_and_the_estimate_enter_as_in_the_composed_model(
    dtype: str,
) -> None:
    composed, bound = pair(dtype=DTYPES[dtype])
    composed.eval()
    bound.eval()
    logits: list[Tensor] = []
    with torch.no_grad():
        for state in cases.flung_row_states(2, 6, 16, seed=32).values():
            mine = bound.predict(state)
            assert_same_prediction(mine, composed.predict(state))
            logits.append(cast(Tensor, mine.logits))
    # No estimate, an estimate, and another target time: three results.
    assert not torch.equal(logits[0], logits[1])
    assert not torch.equal(logits[1], logits[2])


# --- the sampler --------------------------------------------------------------------


def _sample(
    model: Any, sampler: FLUNGBlockSampler, length: int, seed: int
) -> tuple[tuple[SamplerOutput, Tensor], int]:
    """The output with the generator's state afterwards, and the number of
    calls of the network."""
    calls: list[int] = []
    handle = model.network.register_forward_hook(lambda *_: calls.append(1))
    generator = torch.Generator().manual_seed(seed)
    out = sampler.sample(
        model,
        prompt_ids=cases.tokens(1, length, seed=seed) if length else None,
        batch_size=None if length else 1,
        seq_len=length + sampler.max_new_tokens,
        generator=generator,
    )
    handle.remove()
    return (out, generator.get_state()), len(calls)


SAMPLERS = {
    **cases.flung_samplers(),
    # The preset's settings (64 steps at most), but for a short reply.
    "defaults": (
        FLUNGBlockSampler(
            max_new_tokens=3, eos_token_id=cases.ABSENT, pad_token_id=cases.PAD
        ),
        5,
    ),
}


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("name", list(SAMPLERS))
def test_the_sampler_gives_the_composed_models_samples(name: str, dtype: str) -> None:
    sampler, length = SAMPLERS[name]
    composed, bound = pair(dtype=DTYPES[dtype])
    for seed in (40, 41):
        expected, their_calls = _sample(composed, sampler, length, seed)
        actual, my_calls = _sample(bound, sampler, length, seed)
        _assert_same_samples(actual, expected)
        assert actual[0].nfe == my_calls == their_calls > 0


@pytest.fixture
def one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    with record.one_thread():
        yield


def _published(
    directory: Path, dtype: torch.dtype, setting: flung_cases.Setting
) -> BoundMethod:
    """The bound model read from a file in the published layout with the
    weights of the recorded runs."""
    write_published(directory, dtype, setting)
    model = FlungModel.from_pretrained(directory).eval()
    assert model.dtype == dtype
    return flung_8b_method().bind(model)


@pytest.mark.parametrize("dtype", sorted(generation.DTYPES))
@pytest.mark.parametrize("name", sorted(generation.CASES))
def test_the_runs_of_the_routine_are_the_composed_models(
    name: str,
    dtype: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    one_thread: None,
) -> None:
    """The recorded runs' settings, in any environment: the output, and for
    every call and estimate what the comparison with the references reads."""
    case, torch_dtype = generation.CASES[name], generation.DTYPES[dtype]
    theirs, their_probes = generation._run(case, torch_dtype)
    monkeypatch.setattr(
        generation, "_model", lambda *given: _published(tmp_path, *given)
    )
    mine, my_probes = generation._run(case, torch_dtype)
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert_same(mine.lengths, theirs.lengths, "lengths")
    assert mine.nfe == theirs.nfe == len(my_probes["calls"])
    for kind in ("estimates", "tables"):
        assert my_probes[kind] == their_probes[kind], kind
    for my_call, their_call in zip(
        my_probes["calls"], their_probes["calls"], strict=True
    ):
        states: list[DiffusionState] = [my_call.pop("state"), their_call.pop("state")]
        assert my_call == their_call
        for field in ("x", "t", "self_condition", "target_time", "position_ids"):
            assert_same(getattr(states[0], field), getattr(states[1], field), field)


@pytest.mark.recorded_environment
@pytest.mark.parametrize("dtype", sorted(generation.DTYPES))
@pytest.mark.parametrize("name", sorted(generation.CASES))
def test_the_tokens_and_calls_are_the_publishers(
    name: str,
    dtype: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    one_thread: None,
) -> None:
    """The composed model's comparison with the publisher's routine, on the
    bound model."""
    _skip_in_another_environment(
        generation._reference(generation.CASES[name])["environment"]
    )
    built: list[BoundMethod] = []

    def model(*given: Any) -> BoundMethod:
        built.append(_published(tmp_path, *given))
        return built[-1]

    monkeypatch.setattr(generation, "_model", model)
    generation.test_the_tokens_and_calls_are_the_publishers(name, dtype, None)
    assert len(built) == 1


# --- the loss is refused ------------------------------------------------------------


def _refusal(model: nn.Module, **options: Any) -> str:
    """The message with which the loss is refused, after checking that no
    module but the model itself and its objective was called and that nothing
    was drawn."""
    calls: list[str] = []
    handles = [
        module.register_forward_pre_hook(lambda *_, name=name: calls.append(name))
        for name, module in model.named_modules()
        if name and not isinstance(module, InferenceOnlyObjective)
    ]
    generator = torch.Generator().manual_seed(0)
    before, default = generator.get_state(), torch.get_rng_state()
    with pytest.raises(ValueError, match="for inference only") as error:
        model(
            input_ids=cases.tokens(2, 6, seed=50),
            generator=generator,
            **options,
        )
    for handle in handles:
        handle.remove()
    assert calls == []
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.get_rng_state(), default)
    return str(error.value)


def test_the_loss_is_refused_before_any_computation() -> None:
    """With the message of the composed model that has the same objective."""
    _, bound = pair()
    network = cast(FLUNGConfig, cases.flung(seed=1).network.config)
    composed = DiffusionLanguageModel(
        flung_8b_config(network=network, objective=InferenceOnlyObjective())
    )
    padding = torch.ones(2, 6, dtype=torch.long)
    padding[0, :2] = 0
    for options in ({}, {"attention_mask": padding}):
        assert _refusal(bound, **options) == _refusal(composed, **options)
    with pytest.raises(ValueError, match="for inference only"):
        bound.method.loss(bound.model, {"input_ids": cases.tokens(2, 6, seed=50)})


# --- the baseline recorded at the pinned commit -----------------------------------


@pytest.mark.recorded_environment
def test_the_bound_predictions_match_the_baseline() -> None:
    # The procedure of record.flung, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=18)
        bound.eval()
        with torch.no_grad():
            clean = cast(Any, bound.representation).encode(
                cases.tokens(2, 12, seed=230)
            )
            calls = cases.flung_states(clean, cases.BLOCK, seed=231)
            record.add_call_predictions(outputs, cast(Any, bound), calls)
            for name, state in cases.flung_row_states(2, 6, 16, seed=232).items():
                record.add_prediction(outputs, f"row/{name}", bound.predict(state))
    _compare_with_baseline("flung", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_samples_match_the_baseline() -> None:
    # The procedure of record.flung_sampler, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=19)
        for index, (name, (sampler, length)) in enumerate(
            cases.flung_samplers().items()
        ):
            generator = record.seeded(240 + index)
            out = sampler.sample(
                bound,
                prompt_ids=cases.tokens(1, length, seed=236) if length else None,
                batch_size=None if length else 1,
                seq_len=length + sampler.max_new_tokens,
                generator=generator,
            )
            record.add_sample(outputs, name, out, generator)
    _compare_with_baseline("flung_sampler", record.finish(outputs))
