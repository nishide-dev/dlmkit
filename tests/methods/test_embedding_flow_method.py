"""FLUNG's method with its training objective, ``flung_method(objective=
flung_objective(...))`` (a flow over a learned embedding, trained with the
cross-entropy of the clean tokens and self-conditioning), and ``FLUNGSampler``,
which generates a whole sequence at once, bound to ``EmbeddingDiffusionModel``,
against two references:

- the same method over the model's two children held apart
  (``tests/support/embedding_reference.py``) with the same weights, bit for
  bit (equal dtype, shape and bit patterns, and no NaN): the predictions without
  and with a self-conditioning input, in float64, float32 and bfloat16; the
  loss, the metrics and the gradients, the table's among them, with the
  preset's probability of self-conditioning (0.5) and with 0 and 1, also with
  dropout; the tokens, the number of steps and the generator afterwards of
  ``FLUNGSampler``, in the loop and the step forms. In the loss and in
  sampling, every input of every network call is compared, the time and the
  self-conditioning input among them, not only the results. The two share the
  method and the children, so a regression of that shared code does not show
  here;
- the recorded baseline, cases ``embedding_flow`` and
  ``embedding_flow_sampler``, which ``tests/baseline/test_weighted_baseline.py``
  compares.

There are no golden outputs of the earlier implementation for this method
(``tests/golden/tiny`` has none), no published weights, and nothing here is
compared with the publisher's code. The published network is another model,
``FlungModel`` (``test_flung_method.py``).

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

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.methods.presets import flung_method, flung_objective
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
)
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
from dlmkit.objectives import GaussianCrossEntropyObjective
from dlmkit.registry import to_config
from dlmkit.samplers import FLUNGSampler, Sampler, StepSampler
from dlmkit.schedules import LinearTimeGrid, LogitNormalMixtureTimeSampler
from tests.baseline import inputs, weighted
from tests.baseline.procedures import seeded
from tests.methods.test_embedding_diffusion_method import (
    DTYPES,
    _assert_same_gradients,
    _enable,
    _enable_by_the_older_name,
    _enable_non_reentrant,
)
from tests.models.test_embedding_diffusion_loading import (
    assert_same_tensors,
    load,
)
from tests.support.bound_families import with_dropout
from tests.support.comparisons import assert_same, assert_same_prediction
from tests.support.copies import on_copies
from tests.support.embedding_reference import Parts, over_parts
from tests.support.states import FLOW_STATES as STATES
from tests.support.states import flow_state as state_of

pytestmark = pytest.mark.filterwarnings("error")

# The probabilities of self-conditioning compared: the preset's, no row, and
# every row (the baseline's names).
PROBABILITIES = {"preset": None, "never": 0.0, "always": 1.0}


# --- the pair: the children held apart, and the model that holds them -----------------


def whole_sequence_sampler() -> FLUNGSampler:
    """The sampler of the whole sequence with the settings that the documentation
    shows for this method."""
    return FLUNGSampler(LinearTimeGrid(128, t_end=0.01))


def method_of(
    model: EmbeddingDiffusionModel, probability: float | None = None
) -> DiffusionMethod:
    """``flung_method`` with the objective for the values the model's table
    holds; with ``probability``, the preset's objective with that probability of
    self-conditioning and the preset's own distribution of times."""
    table = model.config.representation
    assert table is not None and table.row_norm is not None
    method = flung_method(
        objective=flung_objective(
            vocab_size=table.vocab_size,
            embedding_dim=table.embedding_dim,
            row_norm=table.row_norm,
        )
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
) -> tuple[BoundMethod, BoundMethod]:
    """The method over the two children of the baseline's model, and over the
    model."""
    model = cast(EmbeddingDiffusionModel, weighted.embedding_flow(seed).network)
    bound = method_of(model, PROBABILITIES[probability]).bind(model)
    if dropout:
        bound = with_dropout(bound, dropout)
    bound.network.to(DTYPES[dtype])
    return over_parts(bound), bound


class Call(NamedTuple):
    """One call of the network: its inputs, whether gradients were recorded,
    and its output."""

    inputs: dict[str, Any]
    with_gradient: bool
    logits: Tensor


def recorded(model: Any, run: Callable[[], Any]) -> tuple[Any, list[Call]]:
    """The result of ``run``, and the calls that it made of the DDiT inside
    the network of ``model`` (a bound method)."""
    network = model.network.network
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


def test_the_model_declares_its_representation() -> None:
    _, bound = pair()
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
def test_the_mean_of_the_times_follows_the_table(
    sizes: tuple[int, int, float],
) -> None:
    """Without ``time_mean`` the times are centred at the logit of the
    decodability boundary of the table's three values; each of them changes
    the mean to the boundary of the new values."""

    def build(vocab_size: int, embedding_dim: int, row_norm: float) -> DiffusionMethod:
        objective = flung_objective(
            vocab_size=vocab_size, embedding_dim=embedding_dim, row_norm=row_norm
        )
        return flung_method(objective=objective)

    vocab_size, embedding_dim, row_norm = sizes
    method = build(*sizes)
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


def test_the_presets_have_these_values() -> None:
    objective = flung_objective(vocab_size=151936, embedding_dim=768, row_norm=1.2)
    method = flung_method(objective=objective)
    assert method.objective is objective
    sampler = whole_sequence_sampler()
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


def test_a_given_mean_needs_no_boundary() -> None:
    # 2 ln(32) >= 4: the boundary does not exist, and a given mean needs none.
    sizes: dict[str, Any] = {"vocab_size": 32, "embedding_dim": 4, "row_norm": 0.7}
    method = flung_method(objective=flung_objective(time_mean=-0.35))
    assert _time_mean(method) == -0.35
    with pytest.raises(
        ValueError, match=r"^the boundary needs 2 ln\(vocab_size\) < embedding_dim"
    ):
        flung_objective(**sizes)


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
    """The objective keeps none of the three values, and the process declares no
    vocabulary or width, so ``bind`` cannot compare them with the model's
    table (32 tokens, width 16, row norm 1.2): the method binds, the loss is
    computed, and the only difference is the time mean, which is the
    boundary of the values given."""
    _, bound = pair()
    model = cast(EmbeddingDiffusionModel, bound.network)
    table = {"vocab_size": inputs.VOCAB, "embedding_dim": inputs.FLOW_WIDTH}
    given: dict[str, Any] = {**table, "row_norm": 1.2, **wrong}
    method = flung_method(objective=flung_objective(**given))
    other = method.bind(model)
    loss = other(**inputs.whole_batches()[0], generator=seeded(1)).loss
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


def test_the_methods_parts_are_those_of_the_method_without_an_objective() -> None:
    """There is one method: the training objective is all that differs."""
    mine, default = (
        flung_method(objective=flung_objective(time_mean=0.3)),
        flung_method(),
    )
    for part in ("process", "parameterization"):
        assert to_config(getattr(mine, part)) == to_config(getattr(default, part))
    assert mine.time_input == default.time_input == "t"


# --- what bind refuses ----------------------------------------------------------------


def _without_self_conditioning() -> EmbeddingDiffusionModel:
    network = weighted.embedding_flow(38).network
    config = copy.deepcopy(cast(EmbeddingDiffusionModel, network).config)
    assert isinstance(config.network, DDiTConfig)
    config.network.self_condition = False
    return EmbeddingDiffusionModel(config)


def test_a_network_without_self_conditioning_is_refused() -> None:
    """At ``bind`` and at the loss; with a probability of 0 the network needs no such
    input, and the sampler still refuses it."""
    model = _without_self_conditioning()
    method = method_of(model)
    message = (
        "GaussianCrossEntropyObjective requires a network with self_condition "
        "(requires_network), but EmbeddingDiffusionModel declares "
    )
    batch = inputs.whole_batches()[0]
    for refuse in (lambda: method.bind(model), lambda: method.loss(model, batch)):
        with pytest.raises(IncompatibleComponentsError) as refused:
            refuse()
        assert str(refused.value).startswith(message)
    bound = method_of(model, 0.0).bind(model)
    assert bool(bound(**batch, generator=seeded(1)).loss.isfinite())
    with pytest.raises(
        IncompatibleComponentsError, match=r"^FLUNGSampler requires .*self_condition"
    ):
        whole_sequence_sampler().sample_bound(bound, batch_size=1, seq_len=2)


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


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", STATES)
def test_the_prediction_is_that_over_the_children(name: str, dtype: str) -> None:
    children, bound = pair(dtype=dtype)
    state = state_of(name)
    with torch.no_grad():
        (actual, mine), (expected, theirs) = on_copies(
            state,
            lambda own: recorded(bound, lambda: bound.eval().predict(own)),
            lambda own: recorded(children, lambda: children.eval().predict(own)),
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
    generator = seeded(seed)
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
def test_the_loss_metrics_and_gradients_are_those_over_the_children(
    probability: str, dtype: str, index: int, dropout: float
) -> None:
    """On two padded batches. The preset's random choice takes some rows of
    each and leaves others; 0 takes none and makes one call, without a
    self-conditioning input; 1 takes every row."""
    children, bound = pair(probability, dtype=dtype, dropout=dropout)
    batch = inputs.whole_batches()[index]
    seed = ROW_SEEDS[index]
    expected, their_state, theirs = _train(children, batch, seed)
    actual, my_state, mine = _train(bound, batch, seed)
    assert torch.equal(my_state, their_state)
    assert_same(actual.loss, expected.loss, "loss")
    assert set(expected.metrics) == {"cross_entropy", "self_conditioned_rows"}
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    _assert_same_gradients(bound.network, children)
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
    batch = inputs.whole_batches()[0]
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
        table = representation.encode(torch.arange(inputs.VOCAB)[None])[0]
    torch.testing.assert_close(table.norm(dim=-1), torch.full((inputs.VOCAB,), 1.2))
    return table


# --- the sampler ----------------------------------------------------------------------


def _short(**options: Any) -> FLUNGSampler:
    """The preset's sampler at the baseline's 8 steps, with ``options`` in
    place of its own."""
    preset = whole_sequence_sampler()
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
    recorded_samplers = inputs.embedding_flow_samplers()
    assert recorded_samplers.keys() == SHORT_SAMPLERS.keys()
    for name, sampler in recorded_samplers.items():
        assert to_config(SHORT_SAMPLERS[name]()) == to_config(sampler), name


def _sample(sampler: Sampler, model: Any, form: str) -> tuple[Any, Tensor, list[Call]]:
    sample = sampler.sample_bound
    if form == "step":
        sample = StepSampler(sampler.scheduler_bound(model)).sample_bound
    generator = seeded(71)
    output, calls = recorded(
        model, lambda: sample(model, batch_size=2, seq_len=10, generator=generator)
    )
    return output, generator.get_state(), calls


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("name", ["stored", *SHORT_SAMPLERS])
def test_the_sampler_gives_the_samples_over_the_children(name: str, form: str) -> None:
    """``stored`` is ``whole_sequence_sampler()`` as it is, over the children in the
    other form; the others are the baseline's, built there without the
    preset."""
    children, bound = pair(seed=39)
    if name == "stored":
        steps, sampler, reference = (
            128,
            whole_sequence_sampler(),
            whole_sequence_sampler(),
        )
    else:
        steps, sampler = 8, SHORT_SAMPLERS[name]()
        reference = inputs.embedding_flow_samplers()[name]
    assert sampler is not reference
    mine, my_state, my_calls = _sample(sampler, bound, form)
    other = form if name != "stored" else {"loop": "step", "step": "loop"}[form]
    theirs, their_state, their_calls = _sample(reference, children, other)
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


def assert_same_model(model: Any, reference: BoundMethod) -> None:
    """The predictions with and without a self-conditioning input, and the
    loss and every parameter's gradient of the preset, are those of the
    reference (bit for bit, under the same names)."""
    bound = method_of(model).bind(model)
    for name in ("padded", "padded_estimate"):
        with torch.no_grad():
            actual = bound.eval().predict(state_of(name))
            expected = reference.eval().predict(state_of(name))
        assert_same_prediction(actual, expected)
    batch = inputs.whole_batches()[0]
    bound.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)
    actual_loss, _, _ = _train(bound, batch, ROW_SEEDS[0])
    expected_loss, _, _ = _train(reference, batch, ROW_SEEDS[0])
    assert_same(actual_loss.loss, expected_loss.loss, "loss")
    theirs = reference.network
    mine = {name: p.grad for name, p in model.named_parameters()}
    expected = {name: p.grad for name, p in theirs.named_parameters()}
    assert mine.keys() == expected.keys()
    for name, gradient in expected.items():
        assert gradient is not None, name
        assert_same(mine[name], gradient, f"the gradient of {name}")


def test_the_model_is_saved_under_its_childrens_names_and_read_back(
    tmp_path: Path,
) -> None:
    children, bound = pair()
    model = cast(EmbeddingDiffusionModel, bound.network)
    model.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    expected = {name: p.detach() for name, p in children.network.named_parameters()}
    assert_same_tensors(saved, expected)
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
    for part in ("process", "parameterization", "objective"):
        mine, theirs = (getattr(m, part) for m in (method_of(again), bound))
        assert to_config(mine) == to_config(theirs), part
    assert_same_model(again, bound)
    assert_same_model(again, children)


@pytest.mark.parametrize("unit_norm_init", [False, True])
def test_a_new_model_draws_its_childrens_weights(unit_norm_init: bool) -> None:
    network = weighted.embedding_flow(38).network
    config = copy.deepcopy(cast(EmbeddingDiffusionModel, network).config)
    assert isinstance(config.representation, EmbeddingRepresentationConfig)
    config.representation.unit_norm_init = unit_norm_init
    torch.manual_seed(7)
    parts = Parts(config)
    torch.manual_seed(7)
    model = EmbeddingDiffusionModel(config)
    assert_same_tensors(dict(model.named_parameters()), dict(parts.named_parameters()))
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
    afterwards are those over the children, on which it was not tried."""
    children, bound = pair("always")
    model = cast(EmbeddingDiffusionModel, bound.network)
    assert type(model.network).supports_gradient_checkpointing is False
    with pytest.raises(
        ValueError,
        match=r"^EmbeddingDiffusionModel does not support activation checkpointing",
    ):
        enable(model)
    assert not model.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in model.modules())
    batch = inputs.whole_batches()[0]
    expected, _, theirs = _train(children, batch, ROW_SEEDS[0])
    actual, _, mine = _train(bound, batch, ROW_SEEDS[0])
    assert_same(actual.loss, expected.loss, "loss")
    _assert_same_gradients(model, children)
    assert_same_calls(mine, theirs)
    assert len(mine) == 2
