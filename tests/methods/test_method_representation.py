"""A method whose objective requires a representation: built from its
components alone, refused or accepted when it is bound, by what the model
declares (its ``token_representation``).

A method holds no representation; the embedding table is the model's. So
construction (and ``swap``) checks the components among themselves, with the
objective's representation requirement left out, and ``bind`` checks that
requirement against the representation the model declares.

The messages are written out here. The loss and the gradients of the
baseline's Gaussian embedding diffusion through a test-only network that holds
the table and declares it (not a model of the library) are, bit for bit, those
of ``EmbeddingDiffusionModel`` with the same weights.
"""

from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from torch.nn import DataParallel

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import DiffusionMethod
from dlmkit.methods.presets import flung_8b_method, gaussian_embedding_method
from dlmkit.models import (
    DDiTModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
from dlmkit.models.flung.configuration_flung import FlungConfig
from dlmkit.models.flung.modeling_flung import FlungModel
from dlmkit.objectives import (
    ELFObjective,
    GaussianCrossEntropyObjective,
    GaussianX0Objective,
    InferenceOnlyObjective,
    Objective,
)
from dlmkit.parameterizations import (
    Parameterization,
    SoftmaxParameterization,
    X0Parameterization,
)
from dlmkit.processes import GaussianDiffusion, GenerativeProcess, MaskedDiffusion
from dlmkit.protocols import HasEncodingWithMask, HasTokenEncoding, HasUnembedding
from dlmkit.schedules import CosineGaussianSchedule, LinearGaussianSchedule
from tests.baseline import inputs, weighted
from tests.support.bound_methods import TableSchedule
from tests.support.comparisons import assert_same
from tests.support.copies import on_copies

pytestmark = pytest.mark.filterwarnings("error")

WIDTH = inputs.EMBEDDING_WIDTH


Parts = tuple[GenerativeProcess, Parameterization, Objective]


def gaussian_x0_parts() -> Parts:
    return (
        GaussianDiffusion(CosineGaussianSchedule()),
        X0Parameterization(),
        GaussianX0Objective(),
    )


def gaussian_cross_entropy_parts() -> Parts:
    return (
        GaussianDiffusion(LinearGaussianSchedule()),
        SoftmaxParameterization(),
        GaussianCrossEntropyObjective(),
    )


def elf_parts() -> Parts:
    return (
        GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        X0Parameterization(),
        ELFObjective(),
    )


PARTS = {
    "gaussian_x0": gaussian_x0_parts,
    "gaussian_cross_entropy": gaussian_cross_entropy_parts,
    "elf": elf_parts,
}

REQUIRED = {
    "gaussian_x0": (HasTokenEncoding,),
    "gaussian_cross_entropy": (HasTokenEncoding,),
    "elf": (HasUnembedding, HasEncodingWithMask),
}


def method_of(name: str) -> DiffusionMethod:
    return DiffusionMethod(*PARTS[name]())


# The refusal of a model without a representation, by objective: the message
# with which ``bind`` refuses it.
WITHOUT = {
    "gaussian_x0": "GaussianX0Objective requires a representation satisfying "
    "HasTokenEncoding, but the model has none",
    "gaussian_cross_entropy": "GaussianCrossEntropyObjective requires a "
    "representation satisfying HasTokenEncoding, but the model has none",
    "elf": "ELFObjective requires a representation satisfying HasUnembedding, "
    "but the model has none",
}


def state_config() -> TransformerConfig:
    return TransformerConfig(
        embedding_dim=WIDTH, hidden_size=16, num_layers=1, num_heads=2
    )


def state_network() -> TransformerModel:
    """A Transformer over continuous states that declares no representation."""
    torch.manual_seed(0)
    return TransformerModel(state_config())


def small_flung() -> FlungModel:
    torch.manual_seed(0)
    return FlungModel(FlungConfig(vocab_size=16, d_model=16, depth=1, n_heads=2))


class _TransformerWithTable(TransformerModel):
    """Test-only, not a model of the library: DLMKit's Transformer holding an
    embedding table as its child ``table`` (set after it is built), which it
    declares as its ``token_representation``."""

    table: nn.Module

    @property
    def token_representation(self) -> nn.Module:
        return self.table


class _DDiTWithTable(DDiTModel):
    """As :class:`_TransformerWithTable`, for DDiT."""

    table: nn.Module

    @property
    def token_representation(self) -> nn.Module:
        return self.table


class _TransformerDeclaringNone(_TransformerWithTable):
    """Holds a table, and declares none."""

    token_representation = None


def with_table(
    table: nn.Module, cls: type[TransformerModel] = _TransformerWithTable
) -> TransformerModel:
    torch.manual_seed(0)
    model = cls(state_config())
    model.table = table
    return model


def representation(embedding_dim: int = WIDTH) -> EmbeddingRepresentation:
    torch.manual_seed(1)
    return EmbeddingRepresentation(
        EmbeddingRepresentationConfig(inputs.VOCAB, embedding_dim)
    )


def refusal(call: Any) -> str:
    with pytest.raises(IncompatibleComponentsError) as error:
        call()
    return str(error.value)


def refused(method: DiffusionMethod, model: nn.Module) -> str:
    """The message with which ``bind`` refuses ``model``, the same as
    ``loss``'s."""
    message = refusal(lambda: method.bind(model))
    batch = {"input_ids": inputs.tokens(2, 6, seed=0)}
    assert refusal(lambda: method.loss(model, batch)) == message
    return message


# --- construction ---------------------------------------------------------------


@pytest.mark.parametrize("name", list(PARTS))
def test_a_method_whose_objective_requires_a_representation_is_built(
    name: str,
) -> None:
    method = method_of(name)
    assert not hasattr(method, "representation")
    # And swapped in, into a method whose objective requires none.
    base = DiffusionMethod(
        method.process, method.parameterization, InferenceOnlyObjective()
    )
    swapped = base.swap(objective=method.objective)
    assert type(swapped.objective) is type(method.objective)


def _attributes(objective: Objective) -> list[dict[str, int]]:
    """The identity of every attribute of the objective, of its children and
    of its classes up to ``Objective`` (without the names in double
    underscores, some of which Python fills in when they are read)."""
    classes = [each for each in type(objective).__mro__ if issubclass(each, Objective)]
    held = [vars(objective), objective._modules, *map(vars, classes)]
    return [
        {key: id(value) for key, value in each.items() if not key.startswith("__")}
        for each in held
    ]


@pytest.mark.parametrize("name", list(PARTS))
def test_construction_and_bind_leave_the_objective_and_its_class_unchanged(
    name: str,
) -> None:
    process, parameterization, objective = PARTS[name]()
    before = _attributes(objective)
    method = DiffusionMethod(process, parameterization, objective)
    assert method.objective is objective
    assert _attributes(objective) == before
    refused(method, state_network())
    assert _attributes(objective) == before
    # And the declarations are the ones the classes are written with.
    assert type(objective).requires_representation == REQUIRED[name]
    assert objective.requires_representation == REQUIRED[name]


def test_the_other_checks_of_the_components_still_run_at_construction() -> None:
    # The checks after the representation's, in the objective's own check
    # and in the declarations: a schedule ELF refuses, and a parameterization
    # that does not provide what the Gaussian objective requires.
    with pytest.raises(IncompatibleComponentsError, match="LinearGaussianSchedule"):
        DiffusionMethod(
            GaussianDiffusion(CosineGaussianSchedule()),
            X0Parameterization(),
            ELFObjective(),
        )
    with pytest.raises(IncompatibleComponentsError, match="prediction with x0"):
        DiffusionMethod(
            GaussianDiffusion(CosineGaussianSchedule()),
            SoftmaxParameterization(),
            GaussianX0Objective(),
        )


class _Malformed(GaussianX0Objective):
    # A protocol, not a tuple of protocols.
    requires_representation = HasTokenEncoding  # ty: ignore[invalid-assignment] - malformed on purpose


def test_a_malformed_representation_requirement_is_refused_at_construction() -> None:
    with pytest.raises(TypeError, match="requires_representation must be a tuple"):
        DiffusionMethod(
            GaussianDiffusion(CosineGaussianSchedule()),
            X0Parameterization(),
            _Malformed(),
        )


# --- bind: a model that declares no representation --------------------------------


@pytest.mark.parametrize("name", list(PARTS))
def test_bind_refuses_a_model_that_declares_no_representation(name: str) -> None:
    method = method_of(name)
    model = state_network()
    message = refused(method, model)
    assert message == WITHOUT[name]
    # Through a wrapper, the declarations of the model inside.
    assert refused(method, DataParallel(model)) == message


def test_a_declaration_of_none_is_no_representation() -> None:
    model = with_table(representation(), _TransformerDeclaringNone)
    assert refused(method_of("gaussian_x0"), model) == WITHOUT["gaussian_x0"]


# --- bind: a declared representation ----------------------------------------------


def test_bind_refuses_a_declared_representation_that_lacks_what_is_required() -> None:
    # FLUNG 8B's declaration reads the table (encode) and does not round
    # (no decode_logits), which this objective needs.
    method = flung_8b_method().swap(objective=GaussianCrossEntropyObjective())
    model = small_flung()
    message = refused(method, model)
    assert message.startswith(
        "GaussianCrossEntropyObjective requires a representation satisfying "
        "HasTokenEncoding, but FlungTokenRepresentation does not: "
    )
    assert "method 'decode_logits' is missing" in message


def test_elf_refuses_a_representation_without_its_unembedding() -> None:
    method = method_of("elf")
    table = representation()
    model = with_table(table)
    message = refused(method, model)
    assert message.startswith(
        "ELFObjective requires a representation satisfying HasUnembedding, "
        "but EmbeddingRepresentation does not: "
    )


def test_bind_checks_the_declared_representation_against_the_network() -> None:
    # The network's width against the table's.
    method = method_of("gaussian_x0")
    table = representation(embedding_dim=4)
    model = with_table(table)
    message = refused(method, model)
    assert message == (
        f"_TransformerWithTable has embedding_dim {WIDTH} but "
        "EmbeddingRepresentation has embedding_dim 4; they must be equal"
    )


def test_bind_accepts_a_model_that_declares_the_representation() -> None:
    method = method_of("gaussian_x0")
    table = representation()
    model = with_table(table)
    bound = method.bind(model)
    assert bound.representation is table
    assert method.bind(DataParallel(model)).representation is table


class _RefusesATable(InferenceOnlyObjective):
    """Test-only: requires no representation, and refuses one that is there.
    Records what its check was given, and the default device then."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[object, torch.device]] = []

    def check(
        self, *, process: object, representation: object, parameterization: object
    ) -> None:
        super().check(
            process=process,
            representation=representation,
            parameterization=parameterization,
        )
        self.seen.append((representation, torch.ones(()).device))
        if representation is not None:
            raise IncompatibleComponentsError(
                f"_RefusesATable refuses {type(representation).__name__}"
            )


def test_bind_refuses_what_an_undeclared_check_refuses() -> None:
    objective = _RefusesATable()
    assert objective.requires_representation == ()
    method = DiffusionMethod(
        GaussianDiffusion(CosineGaussianSchedule()), X0Parameterization(), objective
    )
    table = representation()
    model = with_table(table)
    message = refused(method, model)
    assert message == "_RefusesATable refuses EmbeddingRepresentation"
    # Without a declaration, construction has made the same check already: it
    # is not made again.
    seen = len(objective.seen)
    assert objective.seen[0][0] is None
    assert method.bind(state_network()).representation is None
    assert len(objective.seen) == seen


def test_the_check_at_bind_runs_on_the_schedules_device() -> None:
    # As at construction: an objective's check may evaluate the schedule. The
    # meta device stands in for an accelerator.
    objective = _RefusesATable()
    method = DiffusionMethod(
        MaskedDiffusion(TableSchedule().to("meta"), inputs.MASK),
        SoftmaxParameterization(),
        objective,
    )
    refusal(lambda: method.bind(with_table(representation())))
    assert [device.type for _, device in objective.seen] == ["meta", "meta"]


def test_the_declaration_is_read_through_a_compiled_wrapper() -> None:
    # The wrapper is not removed; it passes attribute reads on to the model.
    method = method_of("gaussian_x0")
    table = representation()
    compiled = cast(nn.Module, torch.compile(with_table(table)))
    bound = method.bind(compiled)
    assert bound.network is compiled
    assert bound.representation is table
    without = cast(nn.Module, torch.compile(state_network()))
    assert refused(method, without) == WITHOUT["gaussian_x0"]


# --- the loss, against the library's model with a table -----------------------------


def holding(model: EmbeddingDiffusionModel) -> nn.Module:
    """The network and the table of ``model``, copied, with the table
    declared."""
    network = model.network
    copied: TransformerModel | DDiTModel
    if isinstance(network, TransformerModel):
        copied = _TransformerWithTable(network.config)
    else:
        assert isinstance(network, DDiTModel)
        copied = _DDiTWithTable(network.config)
    copied.load_state_dict(network.state_dict())
    table = EmbeddingRepresentation(model.representation.config)
    table.load_state_dict(model.representation.state_dict())
    copied.table = table
    return copied.train(model.training)


@pytest.mark.parametrize("prediction", ["x0", "velocity"])
def test_the_loss_and_its_gradients_are_those_of_the_embedding_model(
    prediction: str,
) -> None:
    bound = weighted.gaussian(34, prediction)
    model = cast(EmbeddingDiffusionModel, bound.network)
    method = gaussian_embedding_method(prediction=prediction)
    copied = holding(model)
    network_class = TransformerModel if prediction == "x0" else DDiTModel
    assert isinstance(copied, network_class)
    expected, actual = on_copies(
        inputs.whole_batches()[0],
        lambda own: bound(**own, generator=torch.Generator().manual_seed(5)),
        lambda own: method.loss(copied, own, torch.Generator().manual_seed(5)),
    )
    assert_same(actual.loss, expected.loss, "loss")
    assert actual.metrics.keys() == expected.metrics.keys()
    for key, value in expected.metrics.items():
        assert_same(actual.metrics[key], value, key)
    expected.loss.backward()
    actual.loss.backward()
    theirs = dict(model.named_parameters())
    mine = dict(copied.named_parameters())
    names = {
        name: "representation." + name.removeprefix("table.")
        if name.startswith("table.")
        else f"network.{name}"
        for name in mine
    }
    assert sorted(names.values()) == sorted(theirs)
    table_gradient = cast(Tensor, cast(Any, copied).table.embedding.weight.grad)
    assert bool(table_gradient.abs().sum() > 0)
    for name, other in names.items():
        assert_same(mine[name].grad, theirs[other].grad, name)


# --- a method whose objective requires nothing --------------------------------------


def test_a_method_whose_objective_requires_nothing_binds_either_model() -> None:
    method = DiffusionMethod(
        GaussianDiffusion(CosineGaussianSchedule()),
        X0Parameterization(),
        InferenceOnlyObjective(),
    )
    assert method.bind(state_network()).representation is None
    table = representation()
    assert method.bind(with_table(table)).representation is table
