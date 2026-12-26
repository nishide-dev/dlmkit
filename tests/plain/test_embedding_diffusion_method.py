"""Gaussian embedding diffusion as a method bound to the plain
``EmbeddingDiffusionModel`` (an embedding table and a network over continuous
states) reproduces the composed model, against three references:

- the composed model in the same process with the same weights, bit for bit
  (equal dtype, shape and bit patterns, and no NaN): the prediction of the
  clean state with DLMKit's Transformer (cosine schedule) and of the velocity
  with a time-conditioned DDiT (straight path), with the networks in float64,
  float32 and bfloat16 on the CPU; the loss, the metrics and the gradients,
  the table's among them, on two batches, also with dropout; and the tokens,
  the final state, the number of network calls and the generator afterwards
  of ``GaussianAncestralSampler`` (float32 and float64 posterior) and
  ``GaussianODESampler`` (Euler and Heun), in the loop and the step forms.
  The two models share the prediction, the loss, the network and the table,
  so a regression of that shared code does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``gaussian_x0`` and ``gaussian_velocity`` with their ``_sampler``,
  bit for bit, compared only where the environment is the recorded one (else
  skipped as not run);
- the golden outputs of the earlier implementation (``tests/golden/tiny``,
  ``gaussian_transformer`` and ``gaussian_velocity_ddit``), compared by the
  goldens' own rule: the network's output and the predictions, the table's
  maps, the losses and metrics of the four recorded objectives, and the four
  recorded samplers. The goldens hold no gradients.

The method is ``gaussian_embedding_method``, the samplers those of
``gaussian_ancestral_sampler`` and ``gaussian_ode_sampler``; the tests check
that they are the components of the composed models compared.
"""

import copy
from collections.abc import Callable
from functools import partial
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import (
    gaussian_ancestral_sampler,
    gaussian_embedding_method,
    gaussian_ode_sampler,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerModel,
)
from dlmkit.models.embedding._plain_configuration import EmbeddingDiffusionConfig
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel
from dlmkit.objectives import GaussianCrossEntropyObjective, GaussianX0Objective
from dlmkit.parameterizations import (
    SoftmaxParameterization,
    VelocityParameterization,
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import Sampler, StepSampler
from dlmkit.schedules import CosineGaussianSchedule, LinearGaussianSchedule
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.models.test_golden_tiny import OBJECTIVES, _collated_labels
from tests.plain.baseline import cases, record
from tests.plain.test_transformer_mdlm import (
    _compare_with_baseline,
    assert_same,
    assert_same_prediction,
)
from tests.support.copies import on_copies
from tests.support.golden_models import golden_model
from tests.support.golden_samplers import SAMPLERS, run

pytestmark = pytest.mark.filterwarnings("error")

PREDICTIONS = ("x0", "velocity")
NETWORKS = {"x0": TransformerModel, "velocity": DDiTModel}
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the composed model and the bound plain model ---------------------


def plain_config(composed: DiffusionLanguageModel) -> EmbeddingDiffusionConfig:
    """The plain model's configuration: copies of the composed model's
    network and representation configurations."""
    return EmbeddingDiffusionConfig(
        network=copy.deepcopy(composed.config.network),
        representation=copy.deepcopy(composed.config.representation),
    )


def plain_of(composed: DiffusionLanguageModel) -> EmbeddingDiffusionModel:
    """The plain model with the composed model's weights (by their names, as
    they are), dtype and mode."""
    dtype = next(composed.parameters()).dtype
    model = EmbeddingDiffusionModel(plain_config(composed)).to(dtype)
    model.load_state_dict(composed.state_dict(), strict=True)
    return model.train(composed.training)


def pair(
    prediction: str, seed: int = 34, dtype: str = "float32", dropout: float = 0.0
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The baseline's composed model and the plain model with the same
    weights, bound to ``gaussian_embedding_method``."""
    composed = cases.gaussian(seed, prediction)
    if dropout:
        assert composed.config.network is not None
        composed.config.network.dropout = dropout
        weights = composed.state_dict()
        composed = DiffusionLanguageModel(composed.config)
        composed.load_state_dict(weights, strict=True)
    composed = composed.to(DTYPES[dtype])
    method = gaussian_embedding_method(prediction=prediction)
    return composed, method.bind(plain_of(composed))


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_method_has_the_composed_models_components(prediction: str) -> None:
    composed, bound = pair(prediction)
    for mine, theirs in (
        (bound.process, composed.process),
        (bound.parameterization, composed.parameterization),
        (bound.objective, composed.objective),
    ):
        assert mine is not theirs
        assert type(mine) is type(theirs)
        assert to_config(mine) == to_config(theirs)
    assert bound.time_input == composed.config.time_input
    network = cast(EmbeddingDiffusionModel, bound.network)
    assert type(network) is EmbeddingDiffusionModel
    assert type(network.network) is NETWORKS[prediction]
    assert bound.representation is network.representation


def test_the_two_combinations_are_the_documented_ones() -> None:
    x0 = gaussian_embedding_method()
    assert to_config(x0.process) == to_config(
        GaussianDiffusion(CosineGaussianSchedule())
    )
    assert type(x0.parameterization) is X0Parameterization
    assert to_config(x0.objective) == to_config(GaussianX0Objective())
    velocity = gaussian_embedding_method(prediction="velocity")
    assert to_config(velocity.process) == to_config(
        GaussianDiffusion(LinearGaussianSchedule())
    )
    assert type(velocity.parameterization) is VelocityParameterization
    assert to_config(velocity.objective) == to_config(
        GaussianX0Objective(weighting="velocity")
    )
    objective = GaussianX0Objective(rounding_weight=0.5)
    assert gaussian_embedding_method(objective=objective).objective is objective
    with pytest.raises(
        ValueError, match=r"^prediction must be one of \('x0', 'velocity'\), got 'eps'"
    ):
        gaussian_embedding_method(prediction="eps")


def test_a_model_without_the_table_is_refused_with_the_composed_message() -> None:
    # The network alone declares no representation.
    _, bound = pair("x0")
    network = cast(EmbeddingDiffusionModel, bound.network).network
    with pytest.raises(IncompatibleComponentsError) as refused:
        gaussian_embedding_method().bind(network)
    assert str(refused.value) == (
        "GaussianX0Objective requires a representation satisfying "
        "HasTokenEncoding, but the model has none"
    )


# --- predictions -----------------------------------------------------------------

STATES = ("whole", "padded", "structure")


def state_of(name: str, seed: int = 40) -> DiffusionState:
    states = cases.continuous_states(3, 10, cases.EMBEDDING_WIDTH, seed=seed)
    if name == "structure":
        whole = states["whole"]
        causal = torch.ones(10, 10, dtype=torch.bool).tril()
        return DiffusionState(
            x=whole.x,
            t=whole.t,
            attention_structure=causal[None, None],
            position_ids=torch.arange(10)[None] + 2,
        )
    return states[name]


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", STATES)
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_prediction_is_the_composed_models(
    prediction: str, name: str, dtype: str
) -> None:
    composed, bound = pair(prediction, dtype=dtype)
    state = state_of(name)
    with torch.no_grad():
        actual, expected = on_copies(
            state, bound.eval().predict, composed.eval().predict
        )
    assert_same_prediction(actual, expected)
    assert actual.x0 is not None and bool(actual.x0.std() > 0)
    assert next(bound.network.parameters()).dtype == DTYPES[dtype]


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_a_self_conditioning_input_is_refused_for_want_of_the_capability(
    prediction: str,
) -> None:
    _, bound = pair(prediction)
    state = cases.continuous_states(2, 10, cases.EMBEDDING_WIDTH, seed=41)["estimate"]
    with pytest.raises(IncompatibleComponentsError) as refused:
        bound.predict(state)
    assert str(refused.value).startswith(
        "the state needs a network with self_condition, but "
        "EmbeddingDiffusionModel declares attention_structure, position_ids"
    )


# --- the loss, the metrics and the gradients --------------------------------------


def _assert_same_gradients(
    network: torch.nn.Module, composed: DiffusionLanguageModel
) -> None:
    """Every parameter's gradient, under the same names (the plain model's
    children are the composed model's), and the table's is not zero."""
    mine = {name: p.grad for name, p in network.named_parameters()}
    theirs = {name: p.grad for name, p in composed.named_parameters()}
    assert mine.keys() == theirs.keys()
    for name, gradient in theirs.items():
        assert gradient is not None, name
        assert_same(mine[name], gradient, name)
    table = theirs["representation.embedding.weight"]
    assert table is not None and bool(table.any())


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    prediction: str, dtype: str, index: int, dropout: float
) -> None:
    composed, bound = pair(prediction, dtype=dtype, dropout=dropout)
    batch = cases.whole_batches()[index]
    composed.train()
    bound.train()
    generators = (record.seeded(12), record.seeded(12))

    # Dropout draws from the global generator, seeded alike.
    def theirs_on(own: dict[str, Tensor]) -> Any:
        torch.manual_seed(5)
        output = composed(**own, generator=generators[0])
        output.loss.backward()
        return output

    def mine_on(own: dict[str, Tensor]) -> Any:
        torch.manual_seed(5)
        output = bound.method.loss(bound.model, own, generator=generators[1])
        output.loss.backward()
        return output

    expected, actual = on_copies(batch, theirs_on, mine_on)
    assert torch.equal(generators[1].get_state(), generators[0].get_state())
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None
    assert {"mse", "rounding_ce"} <= set(expected.metrics)
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    _assert_same_gradients(bound.network, composed)


# --- the samplers -----------------------------------------------------------------

SAMPLER_PRESETS: dict[str, Callable[[], Sampler]] = {
    "ancestral": lambda: gaussian_ancestral_sampler(8),
    "ancestral/float64": lambda: gaussian_ancestral_sampler(8, float64_posterior=True),
    "ode/euler": lambda: gaussian_ode_sampler(8),
    "ode/heun": lambda: gaussian_ode_sampler(4, method="heun"),
}


def test_the_sampler_presets_are_the_baselines_samplers() -> None:
    recorded = cases.gaussian_samplers()
    assert recorded.keys() == SAMPLER_PRESETS.keys()
    for name, sampler in recorded.items():
        assert to_config(SAMPLER_PRESETS[name]()) == to_config(sampler), name


def _sample(
    sampler: Sampler, model: Any, form: str
) -> tuple[Any, Tensor, list[Tensor]]:
    """The output, the generator afterwards and the time given to the network
    at each of its calls."""
    times: list[Tensor] = []
    network = model.network
    if isinstance(network, EmbeddingDiffusionModel):
        network = network.network
    handle = network.register_forward_pre_hook(
        lambda _module, _args, given: times.append(given["timestep"].clone()),
        with_kwargs=True,
    )
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(model)).sample
    generator = record.seeded(51)
    try:
        output = sample(model, batch_size=2, seq_len=10, generator=generator)
    finally:
        handle.remove()
    return output, generator.get_state(), times


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("name", list(SAMPLER_PRESETS))
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_samplers_give_the_composed_models_samples(
    prediction: str, name: str, form: str
) -> None:
    """The preset's sampler on the bound model, and on the composed model the
    baseline's sampler, which is built without the presets."""
    composed, bound = pair(prediction, seed=35)
    mine, my_state, my_times = _sample(SAMPLER_PRESETS[name](), bound, form)
    theirs, their_state, their_times = _sample(
        cases.gaussian_samplers()[name], composed, form
    )
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert_same(mine.final_state, theirs.final_state, "final_state")
    assert torch.equal(my_state, their_state)
    expected = 7 if name == "ode/heun" else 8
    assert len(my_times) == len(their_times) == mine.nfe == theirs.nfe == expected
    for index, (time, their_time) in enumerate(zip(my_times, their_times, strict=True)):
        assert_same(time, their_time, f"the time of call {index}")


# --- gradient checkpointing: refused ----------------------------------------------


def _enable(model: EmbeddingDiffusionModel) -> None:
    model.activation_checkpointing_enable()


def _enable_non_reentrant(model: EmbeddingDiffusionModel) -> None:
    # transformers' default mode, stated: the reentrant mode is not tried.
    model.activation_checkpointing_enable({"use_reentrant": False})


def _enable_by_the_older_name(model: EmbeddingDiffusionModel) -> None:
    with pytest.warns(FutureWarning, match="gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_enabling_gradient_checkpointing_is_refused(
    prediction: str, enable: Callable[[EmbeddingDiffusionModel], None]
) -> None:
    """The model declares no support, because neither network has
    checkpointed layers: transformers refuses with ``ValueError`` naming this
    class (over the composed model it refuses with another message, for
    finding no checkpointed layer). Nothing is enabled, and the loss and the
    gradients afterwards are those of the composed model."""
    composed, bound = pair(prediction)
    model = cast(EmbeddingDiffusionModel, bound.network)
    assert EmbeddingDiffusionModel.supports_gradient_checkpointing is False
    assert type(model.network).supports_gradient_checkpointing is False
    with pytest.raises(
        ValueError,
        match=r"^EmbeddingDiffusionModel does not support activation checkpointing",
    ):
        enable(model)
    with pytest.raises(
        ValueError,
        match=r"^DiffusionLanguageModel is not compatible with gradient checkpointing",
    ):
        composed.activation_checkpointing_enable()
    assert not model.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in model.modules())
    composed.train()
    bound.train()

    def trained(own: dict[str, Tensor], each: Any) -> Any:
        output = each(**own, generator=record.seeded(3))
        output.loss.backward()
        return output

    expected, actual = on_copies(
        cases.whole_batches()[0],
        partial(trained, each=composed),
        partial(trained, each=bound),
    )
    assert_same(actual.loss, expected.loss, "loss")
    _assert_same_gradients(model, composed)


# --- the baseline recorded at the pinned commit -----------------------------------


def _add_training(
    outputs: record.Outputs,
    bound: BoundMethod,
    batches: list[dict[str, Tensor]],
    seed: int,
) -> None:
    """``record.add_training`` with the bound object. The plain model's
    parameters have the composed model's names."""
    bound.train()
    for index, batch in enumerate(batches):
        bound.zero_grad(set_to_none=True)
        output = bound(**batch, generator=record.seeded(seed + index))
        outputs.add(
            f"train/{index}/output", {"loss": output.loss, "metrics": output.metrics}
        )
        output.loss.backward()
        without = []
        for name, parameter in bound.network.named_parameters():
            if parameter.grad is None:
                without.append(name)
            else:
                outputs.tensors[f"train/{index}/grad/{name}"] = parameter.grad.clone()
        outputs.values[f"train/{index}/without_gradient"] = without


def _bound_gaussian(prediction: str, model_seed: int, seed: int) -> record.Outputs:
    """The procedure of ``record._gaussian``, with the bound object."""
    outputs = record.Outputs()
    _, bound = pair(prediction, seed=model_seed)
    bound.eval()
    states = cases.continuous_states(2, 10, cases.EMBEDDING_WIDTH, seed=seed)
    representation = cast(EmbeddingRepresentation, bound.representation)
    with torch.no_grad():
        ids = cases.tokens(2, 10, seed=seed + 1)
        outputs.tensors["encoded"] = representation.encode(ids)
        for name in ("whole", "padded"):
            record.add_prediction(
                outputs, f"predict/{name}", bound.predict(states[name])
            )
    _add_training(outputs, bound, cases.whole_batches(), seed=seed + 2)
    return outputs


@pytest.mark.recorded_environment
def test_the_bound_x0_outputs_match_the_baseline() -> None:
    # The procedure of record.gaussian_x0, with the bound object.
    with record.one_thread():
        outputs = _bound_gaussian("x0", model_seed=34, seed=420)
    _compare_with_baseline("gaussian_x0", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_velocity_outputs_match_the_baseline() -> None:
    # The procedure of record.gaussian_velocity, with the bound object.
    with record.one_thread():
        outputs = _bound_gaussian("velocity", model_seed=36, seed=430)
    _compare_with_baseline("gaussian_velocity", record.finish(outputs))


@pytest.mark.recorded_environment
@pytest.mark.parametrize(
    ("prediction", "model_seed", "seed"),
    [
        pytest.param("x0", 35, 425, id="x0"),
        pytest.param("velocity", 37, 435, id="velocity"),
    ],
)
def test_the_bound_samples_match_the_baseline(
    prediction: str, model_seed: int, seed: int
) -> None:
    # The procedures of record.gaussian_x0_sampler and
    # record.gaussian_velocity_sampler, with the bound object and the presets.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(prediction, seed=model_seed)
        samplers: dict[str, Any] = {
            name: preset() for name, preset in SAMPLER_PRESETS.items()
        }
        record.add_samples(outputs, cast(Any, bound), samplers, seq_len=10, seed=seed)
    _compare_with_baseline(f"gaussian_{prediction}_sampler", record.finish(outputs))


# --- the goldens of the earlier implementation ------------------------------------

GOLDENS = {"x0": "gaussian_transformer", "velocity": "gaussian_velocity_ddit"}
GOLDEN_LOSSES = ("model", "x0", "velocity", "logit_normal")
GOLDEN_SAMPLERS: dict[str, Callable[[], Sampler]] = {
    "ancestral": SAMPLER_PRESETS["ancestral"],
    "ancestral_float64": SAMPLER_PRESETS["ancestral/float64"],
    "ode_euler": SAMPLER_PRESETS["ode/euler"],
    "ode_heun": SAMPLER_PRESETS["ode/heun"],
}


def golden_bound(prediction: str, case: GoldenCase) -> BoundMethod:
    """The plain model with the case's recorded weights, bound to
    ``gaussian_embedding_method``, in eval mode."""
    method = gaussian_embedding_method(prediction=prediction)
    return method.bind(plain_of(golden_model(case))).eval()


def test_the_golden_scope_is_the_recorded_one() -> None:
    """Every recorded loss and sample of the two cases is compared, with the
    presets' components and samplers."""
    for prediction, name in GOLDENS.items():
        case = golden.load_tiny_case(name)
        meta = case.meta
        assert set(meta["losses"]) == set(GOLDEN_LOSSES)
        assert set(meta["samples"]) == set(GOLDEN_SAMPLERS)
        for entry in (*meta["losses"].values(), *meta["samples"].values()):
            assert "incompatible" not in entry
        composed = golden_model(case)
        method = gaussian_embedding_method(prediction=prediction)
        for part in ("process", "parameterization", "objective"):
            assert to_config(getattr(method, part)) == to_config(
                getattr(composed, part)
            ), part
        for label, preset in GOLDEN_SAMPLERS.items():
            assert to_config(preset()) == to_config(SAMPLERS[label]()), label


@pytest.mark.parametrize("key", ["a", "b", "c"])
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_golden_predictions(golden_case, prediction: str, key: str) -> None:
    case = golden_case(GOLDENS[prediction])
    bound = golden_bound(prediction, case)
    fields = case.with_prefix(f"predict/{key}/state")
    state = DiffusionState(
        x=fields["x"], t=fields["t"], attention_mask=fields.get("attention_mask")
    )
    seen: list[Any] = []
    network = cast(EmbeddingDiffusionModel, bound.network).network
    handle = network.register_forward_hook(lambda *args: seen.append(args[-1]))
    try:
        with torch.no_grad():
            prediction_out = bound.predict(state)
    finally:
        handle.remove()
    prefix = f"predict/{key}"
    (output,) = seen
    golden.assert_matches(
        output.logits, case.tensor(f"{prefix}/denoiser/output"), what="network output"
    )
    recorded = case.with_prefix(f"{prefix}/prediction")
    assert "x0" in recorded
    for field in ("log_probs", "x0", "log_score"):
        value = getattr(prediction_out, field)
        if field in recorded:
            golden.assert_matches(value, recorded[field], what=f"prediction {field}")
        else:
            assert value is None, field


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_golden_representation(golden_case, prediction: str) -> None:
    case = golden_case(GOLDENS[prediction])
    representation = cast(
        EmbeddingRepresentation, golden_bound(prediction, case).representation
    )
    ids = case.tensor("representation/input_ids")
    y = case.tensor("representation/y")
    with torch.no_grad():
        actual = {
            "encode": representation.encode(ids),
            "decode_logits": representation.decode_logits(y),
            "decode": representation.decode(y),
        }
    for what, value in actual.items():
        golden.assert_matches(value, case.tensor(f"representation/{what}"), what=what)


@pytest.mark.parametrize("labelled", [False, True], ids=["no_labels", "labels"])
@pytest.mark.parametrize("label", GOLDEN_LOSSES)
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_golden_losses(
    golden_case, prediction: str, label: str, labelled: bool
) -> None:
    case = golden_case(GOLDENS[prediction])
    entry = case.meta["losses"][label]
    objective = None if label == "model" else OBJECTIVES[label]()
    method = gaussian_embedding_method(prediction=prediction, objective=objective)
    bound = method.bind(plain_of(golden_model(case)))
    assert type(bound.objective).__name__ == entry["class"]
    bound.train()
    for key in ("plain", "padded"):
        batch = case.with_prefix(f"batch/{key}")
        input_ids, attention_mask = batch["input_ids"], batch.get("attention_mask")
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(3)
        out = bound(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=_collated_labels(input_ids, attention_mask) if labelled else None,
            generator=generator,
        )
        prefix = f"loss/{label}/{key}"
        golden.assert_matches(out.loss, case.tensor(f"{prefix}/loss"), what=prefix)
        assert sorted(out.metrics) == entry[key]["metric_names"]
        for metric, value in out.metrics.items():
            golden.assert_matches(
                value, case.tensor(f"{prefix}/metrics/{metric}"), what=metric
            )
        following = torch.cat(
            [torch.rand(4, generator=generator), torch.randn(4, generator=generator)]
        )
        golden.assert_matches(following, case.tensor(f"{prefix}/generator_next"))


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", list(GOLDEN_SAMPLERS))
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_golden_samples(
    golden_case, prediction: str, label: str, form: str
) -> None:
    case = golden_case(GOLDENS[prediction])
    bound = golden_bound(prediction, case)
    sampler = GOLDEN_SAMPLERS[label]()
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(bound)).sample
    result = run(sample, bound)
    entry = case.meta["samples"][label]
    prefix = f"sample/{label}"
    output = result.output
    golden.assert_matches(output.tokens, case.tensor(f"{prefix}/tokens"), what="tokens")
    golden.assert_matches(
        output.final_state, case.tensor(f"{prefix}/final_state"), what="final state"
    )
    assert output.nfe == entry["nfe"]
    assert len(result.calls) == entry["model_calls"]
    golden.assert_matches(
        result.call_times, case.tensor(f"{prefix}/call_times"), what="call times"
    )
    golden.assert_matches(
        result.generator_next, case.tensor(f"{prefix}/generator_next"), what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]


# --- the shape of FLUNG's embedding flow ------------------------------------------


def test_a_network_with_logits_and_self_conditioning_binds_with_the_table() -> None:
    """The class takes the network of ``flung_config`` (DDiT with logits over
    the table's tokens and a self-conditioning input): the declarations are
    the network's, and the components of that preset bind it with the
    table. Nothing of that method is computed or compared here."""
    width, vocab = 16, cases.VOCAB
    config = EmbeddingDiffusionConfig(
        network=DDiTConfig(
            vocab,
            embedding_dim=width,
            output="logits",
            self_condition=True,
            hidden_size=32,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            time_conditioning=True,
        ),
        representation=EmbeddingRepresentationConfig(vocab, width, row_norm=1.2),
    )
    model = EmbeddingDiffusionModel(config)
    assert model.capabilities == model.network.capabilities
    assert "self_condition" in model.capabilities
    assert model.vocab_size == vocab and model.embedding_dim == width
    method = DiffusionMethod(
        GaussianDiffusion(LinearGaussianSchedule()),
        SoftmaxParameterization(),
        GaussianCrossEntropyObjective(),
    )
    assert method.bind(model).representation is model.representation
