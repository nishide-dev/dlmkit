"""A method whose objective requires a representation: built from its
components alone, refused or accepted when it is bound, by what the model
declares (its ``token_representation``).

A method holds no representation; the embedding table is the model's. So
construction (and ``swap``) checks the components among themselves, with the
objective's representation requirement left out, and ``bind`` checks that
requirement against the representation the model declares, with the
composed model's check and message. Compared against:

- the composed model's check in the same process (``check_parts``, which a
  method ran at construction before, and ``check_assembly``): the same
  message for the same objective and representation;
- the composed model of the baseline's Gaussian embedding diffusion in the
  same process, with the same weights: the loss and the gradients, bit for
  bit, through a test-only network that holds the table and declares it (not
  a model of the library).
"""

import copy
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from torch.nn import DataParallel

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import flung_8b_method
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTModel,
    DiffusionLanguageModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
    _prediction,
)
from dlmkit.models.diffusion_language_model import (
    modeling_diffusion_language_model as composed_module,
)
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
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
from tests.plain.baseline import cases
from tests.plain.test_nemotron_method import assert_same
from tests.support.bound_methods import TableSchedule
from tests.support.copies import on_copies

pytestmark = pytest.mark.filterwarnings("error")

WIDTH = cases.EMBEDDING_WIDTH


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
# that construction raised before the check moved to bind.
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
        EmbeddingRepresentationConfig(cases.VOCAB, embedding_dim)
    )


def refusal(call: Any) -> str:
    with pytest.raises(IncompatibleComponentsError) as error:
        call()
    return str(error.value)


def refused(method: DiffusionMethod, model: nn.Module) -> str:
    """The message with which ``bind`` refuses ``model``, the same as
    ``loss``'s."""
    message = refusal(lambda: method.bind(model))
    batch = {"input_ids": cases.tokens(2, 6, seed=0)}
    assert refusal(lambda: method.loss(model, batch)) == message
    return message


def composed_refusal(
    method: DiffusionMethod, network: nn.Module, table: nn.Module | None
) -> str:
    """The message of the composed model's check of the same parts."""
    return refusal(
        lambda: composed_module.check_assembly(
            network=network,
            representation=table,
            process=method.process,
            parameterization=method.parameterization,
            objective=method.objective,
            time_input=method.time_input,
        )
    )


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
    # The message of the composed model's check of the parts without a
    # representation, which construction ran before.
    assert message == refusal(
        lambda: _prediction.check_parts(
            representation=None,
            process=method.process,
            parameterization=method.parameterization,
            objective=method.objective,
            time_input=method.time_input,
        )
    )
    # Through a wrapper, the declarations of the model inside.
    assert refused(method, DataParallel(model)) == message


def test_a_declaration_of_none_is_no_representation() -> None:
    model = with_table(representation(), _TransformerDeclaringNone)
    assert refused(method_of("gaussian_x0"), model) == WITHOUT["gaussian_x0"]


# --- bind: a declared representation ----------------------------------------------


def test_bind_refuses_a_declared_representation_that_lacks_what_is_required() -> None:
    # FLUNG 8B's declaration reads the table (encode) and does not round
    # (no decode_logits), which the composed preset's objective needs; its
    # representation in the composed model has both.
    method = flung_8b_method().swap(objective=GaussianCrossEntropyObjective())
    model = small_flung()
    message = refused(method, model)
    assert message.startswith(
        "GaussianCrossEntropyObjective requires a representation satisfying "
        "HasTokenEncoding, but FlungTokenRepresentation does not: "
    )
    assert "method 'decode_logits' is missing" in message
    assert message == composed_refusal(method, model, model.token_representation)


def test_elf_refuses_a_representation_without_its_unembedding() -> None:
    method = method_of("elf")
    table = representation()
    model = with_table(table)
    message = refused(method, model)
    assert message.startswith(
        "ELFObjective requires a representation satisfying HasUnembedding, "
        "but EmbeddingRepresentation does not: "
    )
    assert message == composed_refusal(method, model, table)


def test_bind_checks_the_declared_representation_against_the_network() -> None:
    # The network's width against the table's, as the composed model does.
    method = method_of("gaussian_x0")
    table = representation(embedding_dim=4)
    model = with_table(table)
    message = refused(method, model)
    assert message == (
        f"_TransformerWithTable has embedding_dim {WIDTH} but "
        "EmbeddingRepresentation has embedding_dim 4; they must be equal"
    )
    assert message == composed_refusal(method, model, table)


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
    assert message == composed_refusal(method, model, table)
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
        MaskedDiffusion(TableSchedule().to("meta"), cases.MASK),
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


# --- the loss, against the composed model -------------------------------------------


def plain_of(composed: DiffusionLanguageModel) -> nn.Module:
    """The composed model's network and representation, copied, with the
    table declared."""
    network = composed.network
    plain: TransformerModel | DDiTModel
    if isinstance(network, TransformerModel):
        plain = _TransformerWithTable(network.config)
    else:
        assert isinstance(network, DDiTModel)
        plain = _DDiTWithTable(network.config)
    plain.load_state_dict(network.state_dict())
    assert composed.representation is not None
    config = cast(EmbeddingRepresentationConfig, composed.representation.config)
    table = EmbeddingRepresentation(config)
    table.load_state_dict(composed.representation.state_dict())
    plain.table = table
    return plain.train(composed.training)


@pytest.mark.parametrize("prediction", ["x0", "velocity"])
def test_the_loss_and_its_gradients_are_the_composed_models(prediction: str) -> None:
    composed = cases.gaussian(34, prediction)
    components = (composed.process, composed.parameterization, composed.objective)
    method = DiffusionMethod(*copy.deepcopy(components))
    plain = plain_of(composed)
    network_class = TransformerModel if prediction == "x0" else DDiTModel
    assert isinstance(plain, network_class)
    expected, actual = on_copies(
        cases.whole_batches()[0],
        lambda own: composed(**own, generator=torch.Generator().manual_seed(5)),
        lambda own: method.loss(plain, own, torch.Generator().manual_seed(5)),
    )
    assert_same(actual.loss, expected.loss, "loss")
    assert actual.metrics.keys() == expected.metrics.keys()
    for key, value in expected.metrics.items():
        assert_same(actual.metrics[key], value, key)
    expected.loss.backward()
    actual.loss.backward()
    theirs = dict(composed.named_parameters())
    mine = dict(plain.named_parameters())
    names = {name: f"network.{name}" for name in mine if not name.startswith("table.")}
    names.update(
        {
            name: "representation." + name.removeprefix("table.")
            for name in mine
            if name.startswith("table.")
        }
    )
    assert sorted(names.values()) == sorted(theirs)
    table_gradient = cast(Tensor, cast(Any, plain).table.embedding.weight.grad)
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
