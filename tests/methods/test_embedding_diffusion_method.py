"""Gaussian embedding diffusion as a method bound to
``EmbeddingDiffusionModel`` (an embedding table and a network over continuous
states), against three references:

- the same method over the model's two children held apart
  (``tests/support/embedding_reference.py``) with the same weights, bit for
  bit (equal dtype, shape and bit patterns, and no NaN): the prediction of the
  clean state with DLMKit's Transformer (cosine schedule) and of the velocity
  with a time-conditioned DDiT (straight path), with the networks in float64,
  float32 and bfloat16 on the CPU; the loss, the metrics and the gradients,
  the table's among them, on two batches, also with dropout; and the tokens,
  the final state, the number of network calls and the generator afterwards
  of ``GaussianAncestralSampler`` (float32 and float64 posterior) and
  ``GaussianODESampler`` (Euler and Heun), in the loop and the step forms.
  The two share the method and the children, so a regression of that shared
  code does not show here;
- the recorded baseline, cases ``gaussian_x0`` and ``gaussian_velocity`` with
  their ``_sampler``, which ``tests/baseline/test_weighted_baseline.py``
  compares;
- the golden outputs of the earlier implementation (``tests/golden/tiny``,
  ``gaussian_transformer`` and ``gaussian_velocity_ddit``), compared by the
  goldens' own rule: the network's output and the predictions, the table's
  maps, the losses and metrics of the four recorded objectives, and the four
  recorded samplers. The goldens hold no gradients.

The method is ``gaussian_embedding_method``, the samplers those of
``gaussian_ancestral_sampler`` and ``gaussian_ode_sampler``.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.methods.presets import (
    gaussian_ancestral_sampler,
    gaussian_embedding_method,
    gaussian_ode_sampler,
)
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerModel,
)
from dlmkit.models.embedding.configuration_embedding_diffusion import (
    EmbeddingDiffusionConfig,
)
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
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
from tests.baseline import inputs, weighted
from tests.baseline.procedures import seeded
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.models.test_golden_tiny import OBJECTIVES, _collated_labels
from tests.support.bound_families import with_dropout
from tests.support.comparisons import assert_same, assert_same_prediction
from tests.support.copies import on_copies
from tests.support.embedding_reference import over_parts
from tests.support.golden_methods import golden_method
from tests.support.golden_samplers import SAMPLERS, run
from tests.support.states import GAUSSIAN_STATES as STATES
from tests.support.states import gaussian_state as state_of

pytestmark = pytest.mark.filterwarnings("error")

PREDICTIONS = ("x0", "velocity")
NETWORKS = {"x0": TransformerModel, "velocity": DDiTModel}
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the children held apart, and the model that holds them -------------


def pair(
    prediction: str, seed: int = 34, dtype: str = "float32", dropout: float = 0.0
) -> tuple[BoundMethod, BoundMethod]:
    """The method over the two children of the baseline's model, and over the
    model."""
    bound = weighted.gaussian(seed, prediction)
    if dropout:
        bound = with_dropout(bound, dropout)
    bound.network.to(DTYPES[dtype])
    return over_parts(bound), bound


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_model_declares_its_representation(prediction: str) -> None:
    _, bound = pair(prediction)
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


def test_a_model_without_the_table_is_refused() -> None:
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


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", STATES)
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_prediction_is_that_over_the_children(
    prediction: str, name: str, dtype: str
) -> None:
    reference, bound = pair(prediction, dtype=dtype)
    state = state_of(name)
    with torch.no_grad():
        actual, expected = on_copies(
            state, bound.eval().predict, reference.eval().predict
        )
    assert_same_prediction(actual, expected)
    assert actual.x0 is not None and bool(actual.x0.std() > 0)
    assert next(bound.network.parameters()).dtype == DTYPES[dtype]


@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_a_self_conditioning_input_is_refused_for_want_of_the_capability(
    prediction: str,
) -> None:
    _, bound = pair(prediction)
    state = inputs.continuous_states(2, 10, inputs.EMBEDDING_WIDTH, seed=41)["estimate"]
    with pytest.raises(IncompatibleComponentsError) as refused:
        bound.predict(state)
    assert str(refused.value).startswith(
        "the state needs a network with self_condition, but "
        "EmbeddingDiffusionModel declares attention_structure, position_ids"
    )


# --- the loss, the metrics and the gradients --------------------------------------


def _assert_same_gradients(network: nn.Module, reference: BoundMethod) -> None:
    """Every parameter's gradient, under the same names, and the table's is not
    zero."""
    mine = {name: p.grad for name, p in network.named_parameters()}
    theirs = {name: p.grad for name, p in reference.network.named_parameters()}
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
def test_the_loss_metrics_and_gradients_are_those_over_the_children(
    prediction: str, dtype: str, index: int, dropout: float
) -> None:
    reference, bound = pair(prediction, dtype=dtype, dropout=dropout)
    batch = inputs.whole_batches()[index]
    reference.train()
    bound.train()
    generators = (seeded(12), seeded(12))

    # Dropout draws from the global generator, seeded alike.
    def theirs_on(own: dict[str, Tensor]) -> Any:
        torch.manual_seed(5)
        output = reference(**own, generator=generators[0])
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
    _assert_same_gradients(bound.network, reference)


# --- the samplers -----------------------------------------------------------------

SAMPLER_PRESETS: dict[str, Callable[[], Sampler]] = {
    "ancestral": lambda: gaussian_ancestral_sampler(8),
    "ancestral/float64": lambda: gaussian_ancestral_sampler(8, float64_posterior=True),
    "ode/euler": lambda: gaussian_ode_sampler(8),
    "ode/heun": lambda: gaussian_ode_sampler(4, method="heun"),
}


def test_the_sampler_presets_are_the_baselines_samplers() -> None:
    recorded = inputs.gaussian_samplers()
    assert recorded.keys() == SAMPLER_PRESETS.keys()
    for name, sampler in recorded.items():
        assert to_config(SAMPLER_PRESETS[name]()) == to_config(sampler), name


def _sample(
    sampler: Sampler, model: Any, form: str
) -> tuple[Any, Tensor, list[Tensor]]:
    """The output, the generator afterwards and the time given to the network
    at each of its calls."""
    times: list[Tensor] = []
    network = model.network.network
    handle = network.register_forward_pre_hook(
        lambda _module, _args, given: times.append(given["timestep"].clone()),
        with_kwargs=True,
    )
    sample = sampler.sample_bound
    if form == "step":
        sample = StepSampler(sampler.scheduler_bound(model)).sample_bound
    generator = seeded(51)
    try:
        output = sample(model, batch_size=2, seq_len=10, generator=generator)
    finally:
        handle.remove()
    return output, generator.get_state(), times


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("name", list(SAMPLER_PRESETS))
@pytest.mark.parametrize("prediction", PREDICTIONS)
def test_the_samplers_give_the_samples_over_the_children(
    prediction: str, name: str, form: str
) -> None:
    """The preset's sampler on the bound model, and the baseline's sampler,
    which is built without the presets, over the children."""
    reference, bound = pair(prediction, seed=35)
    mine, my_state, my_times = _sample(SAMPLER_PRESETS[name](), bound, form)
    theirs, their_state, their_times = _sample(
        inputs.gaussian_samplers()[name], reference, form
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
    class. Nothing is enabled, and the loss and the gradients afterwards are
    those over the children, on which it was not tried."""
    reference, bound = pair(prediction)
    model = cast(EmbeddingDiffusionModel, bound.network)
    assert EmbeddingDiffusionModel.supports_gradient_checkpointing is False
    assert type(model.network).supports_gradient_checkpointing is False
    with pytest.raises(
        ValueError,
        match=r"^EmbeddingDiffusionModel does not support activation checkpointing",
    ):
        enable(model)
    assert not model.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in model.modules())
    reference.train()
    bound.train()

    def trained(own: dict[str, Tensor], each: Any) -> Any:
        output = each(**own, generator=seeded(3))
        output.loss.backward()
        return output

    expected, actual = on_copies(
        inputs.whole_batches()[0],
        partial(trained, each=reference),
        partial(trained, each=bound),
    )
    assert_same(actual.loss, expected.loss, "loss")
    _assert_same_gradients(model, reference)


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
    """The model with the case's recorded weights, bound to
    ``gaussian_embedding_method``, in eval mode."""
    method = gaussian_embedding_method(prediction=prediction)
    return method.bind(golden_method(case).network).eval()


def test_the_golden_scope_is_the_recorded_one() -> None:
    """Every recorded loss and sample of the two cases is compared, with the
    presets' samplers."""
    for name in GOLDENS.values():
        case = golden.load_tiny_case(name)
        meta = case.meta
        assert set(meta["losses"]) == set(GOLDEN_LOSSES)
        assert set(meta["samples"]) == set(GOLDEN_SAMPLERS)
        for entry in (*meta["losses"].values(), *meta["samples"].values()):
            assert "incompatible" not in entry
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
    bound = method.bind(golden_method(case).network)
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
    sample = sampler.sample_bound
    if form == "step":
        sample = StepSampler(sampler.scheduler_bound(bound)).sample_bound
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
    """The class takes the network of ``flung_method`` (DDiT with logits over
    the table's tokens and a self-conditioning input): the declarations are
    the network's, and the components of that preset bind it with the
    table. Nothing of that method is computed or compared here."""
    width, vocab = 16, inputs.VOCAB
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
