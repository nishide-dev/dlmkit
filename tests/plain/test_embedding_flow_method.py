"""The method and the sampler of ``flung_config`` (a flow over a learned
embedding, trained with the cross-entropy of the clean tokens and
self-conditioning) bound to the plain ``EmbeddingDiffusionModel`` reproduce
the composed model, against two references:

- the composed model in the same process with the same weights, bit for bit
  (equal dtype, shape and bit patterns, and no NaN): the predictions without
  and with a self-conditioning input, in float64, float32 and bfloat16; the
  loss, the metrics and the gradients, the table's among them, with the
  preset's probability of self-conditioning (0.5) and with 0 and 1, also with
  dropout; the tokens, the number of steps and the generator afterwards of
  ``FLUNGSampler``, in the loop and the step forms. In the loss and in
  sampling, every input of every network call is compared, the time and the
  self-conditioning input among them, not only the results. The two models
  share the prediction, the loss, the network and the table, so a regression
  of that shared code does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``embedding_flow`` and ``embedding_flow_sampler``, bit for bit,
  compared only where the environment is the recorded one (else skipped as
  not run).

There are no golden outputs of the earlier implementation for this method
(``tests/golden/tiny`` has none), no published weights, and nothing here is
compared with the publisher's code. The published FLUNG 8B network is another
model (``test_flung_method.py``).

The save check is here too: the names and values written, and reading them
back. The refusals of the configuration are the class's
(``test_embedding_diffusion_config.py``).
"""

import copy
import itertools
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, cast

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import flung_method, flung_sampler
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    flung_config,
)
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel
from dlmkit.objectives import GaussianCrossEntropyObjective
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import FLUNGSampler, Sampler, StepSampler
from dlmkit.schedules import LinearTimeGrid, LogitNormalMixtureTimeSampler
from dlmkit.types import DiffusionState
from tests.plain.baseline import cases, record
from tests.plain.test_embedding_diffusion_loading import (
    assert_same_tensors,
    load,
)
from tests.plain.test_embedding_diffusion_method import (
    DTYPES,
    _assert_same_gradients,
    _enable,
    _enable_by_the_older_name,
    _enable_non_reentrant,
    plain_config,
    plain_of,
)
from tests.plain.test_transformer_mdlm import (
    _compare_with_baseline,
    assert_same,
    assert_same_prediction,
)
from tests.support.copies import on_copies

pytestmark = pytest.mark.filterwarnings("error")

# The probabilities of self-conditioning compared: the preset's, no row, and
# every row (the baseline's names).
PROBABILITIES = {"preset": None, "never": 0.0, "always": 1.0}


# --- the pair: the composed model and the bound plain model ---------------------------


def method_of(
    model: EmbeddingDiffusionModel, probability: float | None = None
) -> DiffusionMethod:
    """``flung_method`` with the values the model's table holds; with
    ``probability``, the preset's objective with that probability of
    self-conditioning and the preset's own distribution of times."""
    table = model.config.representation
    assert table is not None and table.row_norm is not None
    method = flung_method(
        vocab_size=table.vocab_size,
        embedding_dim=table.embedding_dim,
        row_norm=table.row_norm,
    )
    if probability is None:
        return method
    preset = cast(GaussianCrossEntropyObjective, method.objective)
    return method.swap(
        objective=GaussianCrossEntropyObjective(probability, preset.time_sampler)
    )


def pair(
    probability: str = "preset",
    seed: int = 38,
    dtype: str = "float32",
    dropout: float = 0.0,
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The baseline's composed model, and the plain model with a copy of its
    weights bound to the preset."""
    composed = cases.embedding_flow(seed, PROBABILITIES[probability])
    if dropout:
        assert composed.config.network is not None
        composed.config.network.dropout = dropout
        weights = composed.state_dict()
        composed = DiffusionLanguageModel(composed.config)
        composed.load_state_dict(weights, strict=True)
    composed = composed.to(DTYPES[dtype])
    model = plain_of(composed)
    return composed, method_of(model, PROBABILITIES[probability]).bind(model)


class Call(NamedTuple):
    """One call of the network: its inputs, whether gradients were recorded,
    and its output."""

    inputs: dict[str, Any]
    with_gradient: bool
    logits: Tensor


def recorded(model: Any, run: Callable[[], Any]) -> tuple[Any, list[Call]]:
    """The result of ``run``, and the calls that it made of the DDiT inside
    ``model`` (composed or bound)."""
    network = model.network
    if isinstance(network, EmbeddingDiffusionModel):
        network = network.network
    assert type(network) is DDiTModel
    calls: list[Call] = []

    def hook(_module: Any, args: tuple[Any, ...], given: Any, output: Any) -> None:
        assert args == ()
        inputs = {
            name: value.detach().clone() if isinstance(value, Tensor) else value
            for name, value in given.items()
        }
        calls.append(Call(inputs, torch.is_grad_enabled(), output.logits.detach()))

    handle = network.register_forward_hook(hook, with_kwargs=True)
    try:
        return run(), calls
    finally:
        handle.remove()


def assert_same_calls(mine: list[Call], theirs: list[Call]) -> None:
    """The same calls with the same inputs (the state, the time, the
    self-conditioning input, the mask)."""
    assert len(mine) == len(theirs)
    for index, (call, expected) in enumerate(zip(mine, theirs, strict=True)):
        assert call.with_gradient == expected.with_gradient, index
        assert call.inputs.keys() == expected.inputs.keys(), index
        assert isinstance(expected.inputs["timestep"], Tensor)
        for name, value in expected.inputs.items():
            what = f"{name} of call {index}"
            if isinstance(value, Tensor):
                assert_same(call.inputs[name], value, what)
            else:
                assert call.inputs[name] == value, what


# --- the components -------------------------------------------------------------------


def _assert_same_components(method: Any, composed: Any) -> None:
    for part in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, part)) == getattr(composed, part), part
    assert method.time_input == composed.time_input


@pytest.mark.parametrize("probability", list(PROBABILITIES))
def test_the_method_has_the_composed_models_components(probability: str) -> None:
    composed, bound = pair(probability)
    _assert_same_components(bound, composed.config)
    for part in ("process", "parameterization", "objective"):
        assert getattr(bound, part) is not getattr(composed, part)
        assert type(getattr(bound, part)) is type(getattr(composed, part))
    network = cast(EmbeddingDiffusionModel, bound.network)
    assert type(network) is EmbeddingDiffusionModel
    assert bound.representation is network.representation


@pytest.mark.parametrize(
    "sizes",
    [
        pytest.param((151936, 768, 1.2), id="defaults"),
        pytest.param((64, 24, 2.5), id="small"),
    ],
)
def test_the_mean_of_the_times_follows_the_table_as_in_the_preset(
    sizes: tuple[int, int, float],
) -> None:
    """Without ``time_mean`` the times are centred at the logit of the
    decodability boundary of the table's three values; each of them changes
    the mean to the boundary of the new values."""

    def build(vocab_size: int, embedding_dim: int, row_norm: float) -> DiffusionMethod:
        return flung_method(
            vocab_size=vocab_size, embedding_dim=embedding_dim, row_norm=row_norm
        )

    vocab_size, embedding_dim, row_norm = sizes
    config = flung_config(
        vocab_size=vocab_size, embedding_dim=embedding_dim, row_norm=row_norm
    )
    method = build(*sizes)
    _assert_same_components(method, config)
    assert _time_mean(method) == pytest.approx(_boundary_logit(*sizes), rel=1e-12)
    for other in (
        (vocab_size * 2, embedding_dim, row_norm),
        (vocab_size, embedding_dim * 2, row_norm),
        (vocab_size, embedding_dim, row_norm * 2),
    ):
        mean = _time_mean(build(*other))
        assert mean != _time_mean(method)
        assert mean == pytest.approx(_boundary_logit(*other), rel=1e-12)


def _time_mean(method: DiffusionMethod) -> float:
    objective = cast(GaussianCrossEntropyObjective, method.objective)
    return cast(LogitNormalMixtureTimeSampler, objective.time_sampler).mean


def _boundary_logit(vocab_size: int, embedding_dim: int, row_norm: float) -> float:
    """``logit(t*)``, ``t* = 1 / (1 + r / c)``, ``r = sqrt(2 ln V) (1 - 2 ln V
    / D)^(-1/2)`` (FLUNG eq. 10), written out here."""
    two_log_v = 2 * math.log(vocab_size)
    radius = math.sqrt(two_log_v / (1 - two_log_v / embedding_dim))
    boundary = 1 / (1 + radius / row_norm)
    return math.log(boundary / (1 - boundary))


def test_the_defaults_of_the_composed_preset_are_these_values() -> None:
    method = flung_method(vocab_size=151936, embedding_dim=768, row_norm=1.2)
    _assert_same_components(method, flung_config())
    sampler = flung_sampler()
    assert type(sampler) is FLUNGSampler
    assert to_config(sampler) == flung_config().sampler
    # The values themselves, so that one change to both presets still fails.
    assert to_config(method.process) == {
        "type": "gaussian",
        "schedule": {"type": "linear_gaussian", "noise_scale": 1.0},
    }
    assert to_config(method.parameterization) == {"type": "softmax"}
    assert method.time_input == "t"
    assert to_config(method.objective) == {
        "type": "gaussian_cross_entropy",
        "self_condition_probability": 0.5,
        "time_sampler": {
            "type": "logit_normal_mixture",
            "mean": _boundary_logit(151936, 768, 1.2),
            "std": 0.4,
            "noisy_tail_weight": 0.05,
            "noisy_tail_start": 0.55,
            "clean_tail_weight": 0.05,
            "clean_tail_end": 0.2,
            "eps": 0.001,
            "low_discrepancy": True,
        },
    }
    assert _time_mean(method) == pytest.approx(-1.4196, abs=1e-4)
    assert to_config(sampler) == {
        "type": "flung",
        "time_grid": {
            "type": "linear_time_grid",
            "num_steps": 128,
            "t_start": 1.0,
            "t_end": 0.01,
        },
        "gamma": 5.0,
        "temperature": 1.0,
        "top_p": 1.0,
    }


def test_a_given_mean_is_the_composed_presets() -> None:
    # 2 ln(32) >= 4: the boundary does not exist, and a given mean needs none.
    sizes: dict[str, Any] = {"vocab_size": 32, "embedding_dim": 4, "row_norm": 0.7}
    method = flung_method(**sizes, time_mean=-0.35)
    _assert_same_components(method, flung_config(**sizes, time_mean=-0.35))
    messages = []
    for build in (flung_method, flung_config):
        with pytest.raises(ValueError) as refused:
            build(**sizes)
        messages.append(str(refused.value))
    assert messages[0] == messages[1]
    assert messages[0].startswith("the boundary needs 2 ln(vocab_size) < embedding_dim")


# --- the table's values are not checked ---------------------------------------------


@pytest.mark.parametrize(
    "wrong",
    [
        pytest.param({"vocab_size": 64}, id="vocab_size"),
        pytest.param({"embedding_dim": 40}, id="embedding_dim"),
        pytest.param({"row_norm": 2.5}, id="row_norm"),
    ],
)
def test_values_that_are_not_the_tables_bind_and_only_move_the_times(
    wrong: dict[str, Any],
) -> None:
    """The method keeps none of the three values, and the process declares no
    vocabulary or width, so ``bind`` cannot compare them with the model's
    table (32 tokens, width 16, row norm 1.2): the method binds, the loss is
    computed, and the only difference is the time mean, which is the
    boundary of the values given."""
    _, bound = pair()
    model = cast(EmbeddingDiffusionModel, bound.network)
    table = {"vocab_size": cases.VOCAB, "embedding_dim": cases.FLOW_WIDTH}
    given: dict[str, Any] = {**table, "row_norm": 1.2, **wrong}
    method = flung_method(**given)
    other = method.bind(model)
    loss = other(**cases.whole_batches()[0], generator=record.seeded(1)).loss
    assert bool(loss.isfinite())
    assert _time_mean(method) != _time_mean(bound.method)
    assert _time_mean(method) == pytest.approx(
        _boundary_logit(given["vocab_size"], given["embedding_dim"], given["row_norm"]),
        rel=1e-12,
    )
    mine, theirs = to_config(method.objective), to_config(bound.objective)
    assert isinstance(mine, dict) and isinstance(theirs, dict)
    for config in (mine, theirs):
        sampler = config["time_sampler"]
        assert isinstance(sampler, dict)
        del sampler["mean"]
    assert mine == theirs
    for part in ("process", "parameterization"):
        assert to_config(getattr(method, part)) == to_config(getattr(bound, part))
    assert method.time_input == bound.time_input


def test_the_tables_values_are_not_used_with_a_mean_or_an_objective() -> None:
    """With ``time_mean`` or ``objective`` given, the three values (here
    arbitrary, the boundary of the second undefined) change nothing."""
    sizes: list[dict[str, Any]] = [
        {"vocab_size": 32, "embedding_dim": 16, "row_norm": 1.2},
        {"vocab_size": 5000, "embedding_dim": 2, "row_norm": 9.0},
    ]
    with_mean = [flung_method(**each, time_mean=0.3) for each in sizes]
    objective = GaussianCrossEntropyObjective(0.25)
    with_objective = [flung_method(**each, objective=objective) for each in sizes]
    for first, second in (with_mean, with_objective):
        for part in ("process", "parameterization", "objective"):
            assert to_config(getattr(first, part)) == to_config(getattr(second, part))
    assert _time_mean(with_mean[0]) == 0.3
    assert all(method.objective is objective for method in with_objective)


# --- what bind refuses ----------------------------------------------------------------


def _without_self_conditioning() -> EmbeddingDiffusionModel:
    config = plain_config(cases.embedding_flow(38))
    assert isinstance(config.network, DDiTConfig)
    config.network.self_condition = False
    return EmbeddingDiffusionModel(config)


def test_a_network_without_self_conditioning_is_refused_as_composed() -> None:
    """At ``bind`` and at the loss, with the message the composed model gives
    when it is built; with a probability of 0 the network needs no such
    input, and the sampler still refuses it."""
    model = _without_self_conditioning()
    method = method_of(model)
    composed = copy.deepcopy(cases.embedding_flow(38).config)
    assert isinstance(composed.network, DDiTConfig)
    composed.network.self_condition = False
    with pytest.raises(IncompatibleComponentsError) as expected:
        DiffusionLanguageModel(composed)
    assert "self_condition" in str(expected.value)
    expected_message = str(expected.value).replace(
        "DDiTModel", "EmbeddingDiffusionModel"
    )
    batch = cases.whole_batches()[0]
    for refuse in (lambda: method.bind(model), lambda: method.loss(model, batch)):
        with pytest.raises(IncompatibleComponentsError) as refused:
            refuse()
        assert str(refused.value) == expected_message
    bound = method_of(model, 0.0).bind(model)
    assert bool(bound(**batch, generator=record.seeded(1)).loss.isfinite())
    with pytest.raises(
        IncompatibleComponentsError, match=r"^FLUNGSampler requires .*self_condition"
    ):
        flung_sampler().sample(bound, batch_size=1, seq_len=2)


def test_a_model_without_the_table_is_refused() -> None:
    _, bound = pair()
    network = cast(EmbeddingDiffusionModel, bound.network).network
    with pytest.raises(IncompatibleComponentsError) as refused:
        bound.method.bind(network)
    assert str(refused.value) == (
        "GaussianCrossEntropyObjective requires a representation satisfying "
        "HasTokenEncoding, but the model has none"
    )


# --- predictions ----------------------------------------------------------------------

STATES = ("whole", "padded", "estimate", "padded_estimate", "structure")


def state_of(name: str) -> DiffusionState:
    states = cases.continuous_states(3, 10, cases.FLOW_WIDTH, seed=70)
    if name != "structure":
        return states[name]
    given = states["estimate"]
    causal = torch.ones(10, 10, dtype=torch.bool).tril()
    return DiffusionState(
        x=given.x,
        t=given.t,
        self_condition=given.self_condition,
        attention_structure=causal[None, None],
        position_ids=torch.arange(10)[None] + 2,
    )


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", STATES)
def test_the_prediction_is_the_composed_models(name: str, dtype: str) -> None:
    composed, bound = pair(dtype=dtype)
    state = state_of(name)
    with torch.no_grad():
        (actual, mine), (expected, theirs) = on_copies(
            state,
            lambda own: recorded(bound, lambda: bound.eval().predict(own)),
            lambda own: recorded(composed, lambda: composed.eval().predict(own)),
        )
    assert_same_prediction(actual, expected)
    assert actual.log_probs is not None and bool(actual.log_probs.std() > 0)
    assert_same_calls(mine, theirs)
    assert next(bound.network.parameters()).dtype == DTYPES[dtype]


def test_the_prediction_reads_the_self_conditioning_input() -> None:
    _, bound = pair()
    with torch.no_grad():
        without = bound.eval().predict(state_of("whole")).log_probs
        given = bound.predict(state_of("estimate")).log_probs
    assert without is not None and given is not None
    assert not torch.equal(without, given)


# --- the loss, the metrics and the gradients ------------------------------------------


def _train(model: Any, batch: Any, seed: int) -> tuple[Any, Tensor, list[Call]]:
    """The training output on a copy of ``batch`` with its gradients computed,
    the generator afterwards and the calls of the network. Dropout draws from the global
    generator, seeded alike."""
    model.train()
    torch.manual_seed(5)
    generator = record.seeded(seed)
    ((output, calls),) = on_copies(
        batch,
        lambda own: recorded(model, lambda: model(**own, generator=generator)),
    )
    output.loss.backward()
    return output, generator.get_state(), calls


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("probability", list(PROBABILITIES))
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    probability: str, dtype: str, index: int, dropout: float
) -> None:
    """On two padded batches. The preset's random choice takes some rows of
    each and leaves others; 0 takes none and makes one call, without a
    self-conditioning input; 1 takes every row."""
    composed, bound = pair(probability, dtype=dtype, dropout=dropout)
    batch = cases.whole_batches()[index]
    seed = ROW_SEEDS[index]
    expected, their_state, theirs = _train(composed, batch, seed)
    actual, my_state, mine = _train(bound, batch, seed)
    assert torch.equal(my_state, their_state)
    assert_same(actual.loss, expected.loss, "loss")
    assert set(expected.metrics) == {"cross_entropy", "self_conditioned_rows"}
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    _assert_same_gradients(bound.network, composed)
    assert_same_calls(mine, theirs)
    rows = float(actual.metrics["self_conditioned_rows"])
    if probability == "never":
        assert rows == 0 and [call.with_gradient for call in mine] == [True]
        assert mine[0].inputs.get("self_condition") is None
        return
    assert rows == 1 if probability == "always" else 0 < rows < 1
    assert [call.with_gradient for call in mine] == [False, True]


ROW_SEEDS = (12, 13)
"""The generator's seeds of the two batches."""


@pytest.mark.parametrize("probability", ["preset", "always"])
def test_the_second_pass_reads_the_estimate_of_the_first(probability: str) -> None:
    """The training pass gets, at the rows chosen, the mean of the table's
    rows under the first pass's probabilities (recomputed here), and zeros at
    the others; the first pass has the chosen rows alone, and no
    self-conditioning input."""
    _, bound = pair(probability)
    batch = cases.whole_batches()[0]
    output, _, (first, second) = _train(bound, batch, ROW_SEEDS[0])
    assert first.inputs.get("self_condition") is None
    given = second.inputs["self_condition"]
    chosen = given.flatten(1).any(dim=1)
    assert float(output.metrics["self_conditioned_rows"]) == chosen.float().mean()
    assert_same(first.inputs["latents"], second.inputs["latents"][chosen], "state")
    assert_same(first.inputs["timestep"], second.inputs["timestep"][chosen], "time")
    table = _table(bound)
    torch.testing.assert_close(given[chosen], first.logits.softmax(-1) @ table)


def _table(bound: BoundMethod) -> Tensor:
    representation = cast(EmbeddingRepresentation, bound.representation)
    with torch.no_grad():
        table = representation.encode(torch.arange(cases.VOCAB)[None])[0]
    torch.testing.assert_close(table.norm(dim=-1), torch.full((cases.VOCAB,), 1.2))
    return table


# --- the sampler ----------------------------------------------------------------------


def _short(**options: Any) -> FLUNGSampler:
    """The preset's sampler at the baseline's 8 steps, with ``options`` in
    place of its own."""
    preset = flung_sampler()
    grid = preset.time_grid
    assert isinstance(grid, LinearTimeGrid)
    settings = {name: getattr(preset, name) for name in ("gamma", "temperature")}
    return FLUNGSampler(
        LinearTimeGrid(8, t_start=grid.t_start, t_end=grid.t_end),
        **{**settings, "top_p": preset.top_p, **options},
    )


SHORT_SAMPLERS: dict[str, Callable[[], FLUNGSampler]] = {
    "preset": _short,
    "nucleus": lambda: _short(temperature=0.7, top_p=0.9),
    "no_backtrack": lambda: _short(gamma=0.0),
}


def test_the_short_samplers_are_the_baselines() -> None:
    recorded_samplers = cases.embedding_flow_samplers()
    assert recorded_samplers.keys() == SHORT_SAMPLERS.keys()
    for name, sampler in recorded_samplers.items():
        assert to_config(SHORT_SAMPLERS[name]()) == to_config(sampler), name


def _sample(sampler: Sampler, model: Any, form: str) -> tuple[Any, Tensor, list[Call]]:
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(model)).sample
    generator = record.seeded(71)
    output, calls = recorded(
        model, lambda: sample(model, batch_size=2, seq_len=10, generator=generator)
    )
    return output, generator.get_state(), calls


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("name", ["stored", *SHORT_SAMPLERS])
def test_the_sampler_gives_the_composed_models_samples(name: str, form: str) -> None:
    """``stored`` is ``flung_sampler()`` as it is, on the composed side the
    sampler rebuilt from the composed model's own configuration; the others
    are the baseline's, built there without the preset."""
    composed, bound = pair(seed=39)
    if name == "stored":
        assert composed.config.sampler is not None
        steps, sampler = 128, flung_sampler()
        reference = cast(Sampler, from_config(composed.config.sampler, kind=Sampler))
    else:
        steps, sampler = 8, SHORT_SAMPLERS[name]()
        reference = cases.embedding_flow_samplers()[name]
    assert sampler is not reference
    mine, my_state, my_calls = _sample(sampler, bound, form)
    theirs, their_state, their_calls = _sample(reference, composed, form)
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert mine.final_state is None and theirs.final_state is None
    assert torch.equal(my_state, their_state)
    assert_same_calls(my_calls, their_calls)
    assert len(my_calls) == mine.nfe == theirs.nfe == steps


def test_each_step_reads_the_estimate_of_the_step_before() -> None:
    """The self-conditioning input is zero at the first call, then the mean of
    the table's rows under the probabilities of the call before (recomputed
    here, at the preset's temperature 1 and nucleus 1)."""
    _, bound = pair(seed=39)
    _, _, calls = _sample(SHORT_SAMPLERS["preset"](), bound, "loop")
    table = _table(bound)
    assert not bool(calls[0].inputs["self_condition"].any())
    for before, call in itertools.pairwise(calls):
        given = call.inputs["self_condition"]
        assert bool(given.any())
        torch.testing.assert_close(given, before.logits.softmax(-1) @ table)


# --- saving and reading back ----------------------------------------------------------


def assert_same_model(model: Any, reference: BoundMethod | DiffusionLanguageModel):
    """The predictions with and without a self-conditioning input, and the
    loss and every parameter's gradient of the preset, are those of the
    reference (bit for bit, under the same names)."""
    bound = method_of(model).bind(model)
    for name in ("padded", "padded_estimate"):
        with torch.no_grad():
            actual = bound.eval().predict(state_of(name))
            expected = reference.eval().predict(state_of(name))
        assert_same_prediction(actual, expected)
    batch = cases.whole_batches()[0]
    bound.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)
    actual_loss, _, _ = _train(bound, batch, ROW_SEEDS[0])
    expected_loss, _, _ = _train(reference, batch, ROW_SEEDS[0])
    assert_same(actual_loss.loss, expected_loss.loss, "loss")
    theirs = reference.network if isinstance(reference, BoundMethod) else reference
    mine = {name: p.grad for name, p in model.named_parameters()}
    expected = {name: p.grad for name, p in theirs.named_parameters()}
    assert mine.keys() == expected.keys()
    for name, gradient in expected.items():
        assert gradient is not None, name
        assert_same(mine[name], gradient, f"the gradient of {name}")


def test_the_model_is_saved_under_the_composed_names_and_read_back(
    tmp_path: Path,
) -> None:
    composed, bound = pair()
    model = cast(EmbeddingDiffusionModel, bound.network)
    model.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    assert_same_tensors(saved, composed.state_dict())
    assert {
        "representation.embedding.weight",
        "network.self_condition_proj.weight",
    } <= set(saved)
    again = cast(EmbeddingDiffusionModel, load(EmbeddingDiffusionModel, tmp_path))
    assert_same_tensors(again.state_dict(), model.state_dict())
    assert again.config.to_dict() == {
        **model.config.to_dict(),
        "_name_or_path": str(tmp_path),
    }
    network, table = again.config.network, again.config.representation
    assert isinstance(network, DDiTConfig) and table is not None
    assert (network.output, network.self_condition) == ("logits", True)
    assert table.row_norm == 1.2
    _assert_same_components(method_of(again), composed.config)
    assert_same_model(again, bound)
    assert_same_model(again, composed)


def test_a_composed_models_weights_load_by_their_names(tmp_path: Path) -> None:
    composed, _ = pair()
    composed.save_pretrained(tmp_path / "composed")
    model = load(
        EmbeddingDiffusionModel, tmp_path / "composed", config=plain_config(composed)
    )
    assert_same_tensors(model.state_dict(), composed.state_dict())
    assert_same_model(model, composed)
    model.save_pretrained(tmp_path / "plain")
    back = load(
        DiffusionLanguageModel,
        tmp_path / "plain",
        config=copy.deepcopy(composed.config),
    )
    assert_same_tensors(back.state_dict(), composed.state_dict())


@pytest.mark.parametrize("unit_norm_init", [False, True])
def test_a_new_model_draws_the_composed_models_weights(unit_norm_init: bool) -> None:
    config = cases.embedding_flow(38).config
    assert isinstance(config.representation, EmbeddingRepresentationConfig)
    config.representation.unit_norm_init = unit_norm_init
    torch.manual_seed(7)
    composed = DiffusionLanguageModel(copy.deepcopy(config))
    torch.manual_seed(7)
    model = EmbeddingDiffusionModel(plain_config(composed))
    assert_same_tensors(model.state_dict(), composed.state_dict())
    norms = model.representation.embedding.weight.norm(dim=-1)
    assert unit_norm_init == bool(torch.allclose(norms, torch.ones(())))


# --- gradient checkpointing: refused --------------------------------------------------


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
def test_enabling_gradient_checkpointing_is_refused(
    enable: Callable[[EmbeddingDiffusionModel], None],
) -> None:
    """The model declares no support, because the DDiT has no checkpointed
    layer. Nothing is enabled: the loss and the gradients of the two passes
    afterwards are the composed model's."""
    composed, bound = pair("always")
    model = cast(EmbeddingDiffusionModel, bound.network)
    assert type(model.network).supports_gradient_checkpointing is False
    with pytest.raises(
        ValueError,
        match=r"^EmbeddingDiffusionModel does not support activation checkpointing",
    ):
        enable(model)
    assert not model.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in model.modules())
    batch = cases.whole_batches()[0]
    expected, _, theirs = _train(composed, batch, ROW_SEEDS[0])
    actual, _, mine = _train(bound, batch, ROW_SEEDS[0])
    assert_same(actual.loss, expected.loss, "loss")
    _assert_same_gradients(model, composed)
    assert_same_calls(mine, theirs)
    assert len(mine) == 2


# --- the baseline recorded at the pinned commit ---------------------------------------


def _add_training(outputs: record.Outputs, name: str, bound: BoundMethod) -> None:
    """``record.add_training`` with the bound object. The plain model's
    parameters have the composed model's names."""
    bound.train()
    for index, batch in enumerate(cases.whole_batches()):
        prefix = f"train/{name}/{index}"
        bound.zero_grad(set_to_none=True)
        output = bound(**batch, generator=record.seeded(442 + index))
        outputs.add(
            f"{prefix}/output", {"loss": output.loss, "metrics": output.metrics}
        )
        output.loss.backward()
        without = []
        for parameter_name, parameter in bound.network.named_parameters():
            if parameter.grad is None:
                without.append(parameter_name)
            else:
                outputs.tensors[f"{prefix}/grad/{parameter_name}"] = (
                    parameter.grad.clone()
                )
        outputs.values[f"{prefix}/without_gradient"] = without


@pytest.mark.recorded_environment
def test_the_bound_predictions_losses_and_gradients_match_the_baseline() -> None:
    # The procedure of record.embedding_flow, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair()
        bound.eval()
        states = cases.continuous_states(2, 10, cases.FLOW_WIDTH, seed=440)
        representation = cast(EmbeddingRepresentation, bound.representation)
        with torch.no_grad():
            ids = cases.tokens(2, 10, seed=441)
            outputs.tensors["encoded"] = representation.encode(ids)
            for name, state in states.items():
                record.add_prediction(outputs, f"predict/{name}", bound.predict(state))
        for name in PROBABILITIES:
            _add_training(outputs, name, pair(name)[1])
    _compare_with_baseline("embedding_flow", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_samples_match_the_baseline() -> None:
    # The procedure of record.embedding_flow_sampler, with the bound object
    # and the preset's sampler at 8 steps.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=39)
        samplers: dict[str, Any] = {
            name: build() for name, build in SHORT_SAMPLERS.items()
        }
        record.add_samples(outputs, cast(Any, bound), samplers, seq_len=10, seed=446)
    _compare_with_baseline("embedding_flow_sampler", record.finish(outputs))
