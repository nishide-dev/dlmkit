"""Tests for the capability protocols and the requirement check (rule 3)."""

from collections.abc import Callable
from typing import Protocol

import pytest
import torch
from doubles import Backbone, ComposedModel, TokenDenoiser
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.objectives.base import DenoisingModel, Objective
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.parameterizations.x0 import X0Parameterization
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.protocols import (
    HasGaussianSchedule,
    HasInterpolatingMarginal,
    HasMaskingSchedule,
    HasTokenDecoding,
    HasTokenEncoding,
    HasUnembedding,
    check_requirements,
    declared_guarantees,
    satisfies,
    unsatisfied,
)
from dlmkit.schedules.gaussian import CosineGaussianSchedule
from dlmkit.schedules.interpolating import (
    InterpolatingSchedule,
    LogLinearInterpolatingSchedule,
)
from dlmkit.types import LossOutput

VOCAB_SIZE = 8
MASK_ID = VOCAB_SIZE - 1


def _backbone() -> Backbone:
    return Backbone(hidden_size=16, num_layers=1, num_heads=2)


class _DuckMaskingSchedule(nn.Module):
    """Has the methods of a masking schedule, but does not subclass it."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -torch.ones_like(t)


class _Process(nn.Module):
    def __init__(self, schedule: nn.Module, mask_token_id: object) -> None:
        super().__init__()
        self.schedule = schedule
        self.mask_token_id = mask_token_id


def test_schedule_is_checked_by_class() -> None:
    # Both kinds of schedule have an `alpha(t)` of different meaning, so only
    # the class tells a masking schedule from a Gaussian one.
    assert satisfies(_Process(LogLinearInterpolatingSchedule(), 3), HasMaskingSchedule)
    for schedule in [_DuckMaskingSchedule(), CosineGaussianSchedule()]:
        problems = unsatisfied(_Process(schedule, 3), HasMaskingSchedule)
        assert problems == [
            f"attribute 'schedule' has type {type(schedule).__name__}, "
            "expected InterpolatingSchedule"
        ]


def test_int_attribute_must_be_an_int() -> None:
    process = _Process(LogLinearInterpolatingSchedule(), torch.tensor(3))

    assert unsatisfied(process, HasMaskingSchedule) == [
        "attribute 'mask_token_id' has type Tensor, expected int"
    ]


def test_library_components_store_integer_like_ids_as_int() -> None:
    # Tensors instead of the annotated ints on purpose: the integer-like ids are
    # what the test is about.
    mask_id = torch.tensor(MASK_ID)
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), mask_id)  # ty: ignore[invalid-argument-type]

    assert type(process.mask_token_id) is int
    assert satisfies(process, HasMaskingSchedule)


def test_missing_members_are_named() -> None:
    assert unsatisfied(nn.Module(), HasMaskingSchedule) == [
        "attribute 'schedule' is missing",
        "attribute 'mask_token_id' is missing",
    ]


class _HasOptionalId(Protocol):
    token_id: int | None

    def method(self) -> None: ...


class _HasCallable(Protocol):
    fn: Callable[[], int]


def test_union_annotation_and_methods() -> None:
    class Component:
        def __init__(self, token_id: object) -> None:
            self.token_id = token_id

        def method(self) -> None:
            pass

    assert satisfies(Component(None), _HasOptionalId)
    assert satisfies(Component(3), _HasOptionalId)
    assert unsatisfied(Component("3"), _HasOptionalId) == [
        "attribute 'token_id' has type str, expected int | None"
    ]
    assert unsatisfied(object(), _HasOptionalId) == [
        "attribute 'token_id' is missing",
        "method 'method' is missing",
    ]


def test_annotation_that_cannot_be_checked_raises() -> None:
    class Component:
        fn = int

    with pytest.raises(TypeError, match=r"_HasCallable\.fn"):
        satisfies(Component(), _HasCallable)


def test_objective_error_names_the_missing_member() -> None:
    process = _Process(CosineGaussianSchedule(), MASK_ID)

    with pytest.raises(IncompatibleComponentsError) as info:
        # An incompatible process on purpose: the test checks the error message.
        ComposedModel(
            process=process,  # ty: ignore[invalid-argument-type]
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
            parameterization=SUBSParameterization(),
            objective=MDLMObjective(),
        )

    assert str(info.value) == (
        "MDLMObjective requires a process satisfying HasMaskingSchedule, but "
        "_Process does not: attribute 'schedule' has type "
        "CosineGaussianSchedule, expected InterpolatingSchedule"
    )


def test_objective_rejects_parameterization_without_its_prediction() -> None:
    with pytest.raises(IncompatibleComponentsError) as info:
        ComposedModel(
            process=MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID),
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
            parameterization=X0Parameterization(),
            objective=MDLMObjective(),
        )

    assert str(info.value) == (
        "MDLMObjective requires a prediction with log_probs, but X0Parameterization "
        "provides x0"
    )


def test_gaussian_process_is_not_a_masking_process() -> None:
    process = GaussianDiffusion(CosineGaussianSchedule())

    assert not satisfies(process, HasMaskingSchedule)


class _Consumer:
    """Holds whatever declarations a test gives it."""

    def __init__(self, **declarations: object) -> None:
        for name, value in declarations.items():
            setattr(self, name, value)


class _Provider:
    def __init__(self, provides: object, guarantees: object = ()) -> None:
        self.provides = provides
        self.guarantees = guarantees


def _check(
    consumer: object,
    provides: object = ("log_probs",),
    guarantees: object = (),
    process: object | None = None,
) -> None:
    check_requirements(
        consumer,
        process=MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)
        if process is None
        else process,
        representation=None,
        parameterization=_Provider(provides, guarantees),
    )


@pytest.mark.parametrize(
    ("declarations", "provides", "message"),
    [
        (
            # A forgotten comma: a class, not a tuple of classes.
            {"requires": HasMaskingSchedule},
            ("log_probs",),
            "_Consumer.requires must be a tuple of protocol classes, got "
            "<class 'dlmkit.protocols.HasMaskingSchedule'>; write "
            "(X,) for a single entry",
        ),
        (
            {"requires_representation": ("HasTokenEncoding",)},
            ("log_probs",),
            "_Consumer.requires_representation must be a tuple of protocol "
            "classes, got ('HasTokenEncoding',)",
        ),
        (
            # A list of the right elements: no single-entry hint.
            {"requires": [HasMaskingSchedule]},
            ("log_probs",),
            "_Consumer.requires must be a tuple of protocol classes, got "
            "[<class 'dlmkit.protocols.HasMaskingSchedule'>]",
        ),
        (
            {"requires_prediction": ["log_probs"]},
            ("log_probs",),
            "_Consumer.requires_prediction must be a tuple of Prediction field "
            "names, got ['log_probs']",
        ),
        (
            # A forgotten comma: a string, not a tuple of strings.
            {"requires_prediction": "log_probs"},
            ("log_probs",),
            "_Consumer.requires_prediction must be a tuple of Prediction field "
            "names, got 'log_probs'; write (X,) for a single entry",
        ),
        (
            {},
            "log_probs",
            "_Provider.provides must be a tuple of Prediction field names, got "
            "'log_probs'; write (X,) for a single entry",
        ),
    ],
)
def test_malformed_declarations_are_rejected(
    declarations: dict[str, object], provides: object, message: str
) -> None:
    with pytest.raises(TypeError) as info:
        _check(_Consumer(**declarations), provides)

    assert not isinstance(info.value, IncompatibleComponentsError)
    assert str(info.value) == message


@pytest.mark.parametrize(
    ("declarations", "provides", "message"),
    [
        (
            {"requires_prediction": ("logprobs",)},
            ("log_probs",),
            "_Consumer.requires_prediction names logprobs, which is not a field "
            "of Prediction (log_probs, x0, log_score, logits)",
        ),
        (
            {},
            ("x_0",),
            "_Provider.provides names x_0, which is not a field of Prediction "
            "(log_probs, x0, log_score, logits)",
        ),
    ],
)
def test_unknown_prediction_fields_are_rejected(
    declarations: dict[str, object], provides: object, message: str
) -> None:
    with pytest.raises(ValueError) as info:
        _check(_Consumer(**declarations), provides)

    assert str(info.value) == message


class _OptionalRounding(Objective):
    """Needs the x0 prediction only when it is configured to use it."""

    def __init__(self, use_x0: bool) -> None:
        super().__init__()
        if use_x0:
            self.requires_prediction = ("x0",)

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        raise NotImplementedError


def test_declarations_may_be_set_per_instance() -> None:
    def build(objective: Objective) -> ComposedModel:
        return ComposedModel(
            process=MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID),
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
            parameterization=SUBSParameterization(),
            objective=objective,
        )

    build(_OptionalRounding(use_x0=False))
    with pytest.raises(IncompatibleComponentsError, match="prediction with x0"):
        build(_OptionalRounding(use_x0=True))


@pytest.mark.parametrize(
    "protocol",
    [
        HasMaskingSchedule,
        HasGaussianSchedule,
        HasInterpolatingMarginal,
        HasTokenEncoding,
        HasTokenDecoding,
    ],
)
def test_isinstance_on_a_capability_protocol_raises(protocol: type) -> None:
    # A structural isinstance would call a masked process a Gaussian one (both
    # have a `schedule`); the protocols refuse it and `satisfies` answers.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)

    with pytest.raises(TypeError):
        isinstance(process, protocol)
    assert satisfies(process, HasMaskingSchedule)
    assert not satisfies(process, HasGaussianSchedule)


# --- HasInterpolatingMarginal -------------------------------------------------------


class _LinearMaskingSchedule(InterpolatingSchedule):
    """A masking schedule that is not ``LogLinearInterpolatingSchedule``."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -torch.ones_like(t)


def test_masked_diffusion_satisfies_both_discrete_protocols() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)

    assert satisfies(process, HasInterpolatingMarginal)
    assert satisfies(process, HasMaskingSchedule)
    assert satisfies(
        MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK_ID),
        HasInterpolatingMarginal,
    )


def test_interpolating_marginal_needs_the_log_linear_schedule() -> None:
    # The guarantees of the family hold for the log-linear schedule only, so
    # another masking schedule satisfies HasMaskingSchedule but not this one.
    process = MaskedDiffusion(_LinearMaskingSchedule(), MASK_ID)

    assert satisfies(process, HasMaskingSchedule)
    assert unsatisfied(process, HasInterpolatingMarginal) == [
        "attribute 'schedule' has type _LinearMaskingSchedule, "
        "expected LogLinearInterpolatingSchedule"
    ]


def test_interpolating_marginal_needs_prior_log_probs() -> None:
    # A custom masked process without the method: still a masked process for
    # the MDLM components, not a process of the family.
    process = _Process(LogLinearInterpolatingSchedule(), MASK_ID)

    assert satisfies(process, HasMaskingSchedule)
    assert unsatisfied(process, HasInterpolatingMarginal) == [
        "method 'prior_log_probs' is missing"
    ]


def test_gaussian_process_is_not_an_interpolating_process() -> None:
    assert unsatisfied(
        GaussianDiffusion(CosineGaussianSchedule()), HasInterpolatingMarginal
    ) == [
        "attribute 'schedule' has type CosineGaussianSchedule, "
        "expected LogLinearInterpolatingSchedule",
        "method 'prior_log_probs' is missing",
    ]


def test_the_two_discrete_protocols_are_independent() -> None:
    # Neither extends the other: a uniform process has no mask token, and an
    # existing masked process need not have prior_log_probs.
    assert HasMaskingSchedule not in HasInterpolatingMarginal.__mro__
    assert HasInterpolatingMarginal not in HasMaskingSchedule.__mro__


# --- The parameterization's guarantees ---------------------------------------------


@pytest.mark.parametrize(
    ("guarantees", "error", "message"),
    [
        (
            # A forgotten comma: a string, not a tuple of strings.
            "zero_mask_probability",
            TypeError,
            "_Provider.guarantees must be a tuple of guarantee names, got "
            "'zero_mask_probability'; write (X,) for a single entry",
        ),
        (
            ["zero_mask_probability"],
            TypeError,
            "_Provider.guarantees must be a tuple of guarantee names, got "
            "['zero_mask_probability']",
        ),
        (
            (HasMaskingSchedule,),
            TypeError,
            "_Provider.guarantees must be a tuple of guarantee names, got "
            "(<class 'dlmkit.protocols.HasMaskingSchedule'>,)",
        ),
        (
            ("zero_mask_prob",),
            ValueError,
            "_Provider.guarantees names zero_mask_prob, which is not a known "
            "guarantee (zero_mask_probability, positionwise)",
        ),
    ],
)
def test_malformed_guarantees_are_rejected(
    guarantees: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error) as info:
        _check(_Consumer(), guarantees=guarantees)

    assert not isinstance(info.value, IncompatibleComponentsError)
    assert str(info.value) == message


def test_known_guarantees_are_accepted() -> None:
    _check(_Consumer(), guarantees=())
    _check(_Consumer(), guarantees=("zero_mask_probability",))
    # Absent means none, like the other declarations.
    check_requirements(
        _Consumer(),
        process=MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID),
        representation=None,
        parameterization=object(),
    )


def test_guarantees_are_read_after_provides_and_before_the_protocols() -> None:
    # The shapes of the declarations come first: the consumer's three, then
    # the parameterization's provides, then its guarantees; the protocols of
    # the process after them.
    gaussian = GaussianDiffusion(CosineGaussianSchedule())
    wants_masking = _Consumer(requires=(HasMaskingSchedule,))

    with pytest.raises(ValueError, match="guarantees names unknown"):
        _check(wants_masking, guarantees=("unknown",), process=gaussian)
    with pytest.raises(TypeError, match="provides must be a tuple"):
        _check(wants_masking, provides="log_probs", guarantees=("unknown",))
    with pytest.raises(TypeError, match="requires_prediction must be a tuple"):
        _check(
            _Consumer(requires_prediction="log_probs"),
            provides="log_probs",
            guarantees=("unknown",),
        )


class _Unembedding:
    """Turns a decoder output into logits with a learned unembedding."""

    embedding_dim = 4

    def unembed_logits(self, y: Tensor) -> Tensor:
        return y

    def unembed(self, y: Tensor) -> Tensor:
        return y.argmax(dim=-1)


def test_an_unembedding_satisfies_has_unembedding_only() -> None:
    unembedding = _Unembedding()

    assert satisfies(unembedding, HasUnembedding)
    # The methods of the existing representation protocols are other names,
    # so a representation that only unembeds satisfies neither of them.
    assert not satisfies(unembedding, HasTokenEncoding)
    assert not satisfies(unembedding, HasTokenDecoding)


def test_has_unembedding_names_what_is_missing() -> None:
    class _NoWidth:
        def unembed_logits(self, y: Tensor) -> Tensor:
            return y

    assert sorted(unsatisfied(_NoWidth(), HasUnembedding)) == [
        "attribute 'embedding_dim' is missing",
        "method 'unembed' is missing",
    ]


def test_the_embedding_representation_does_not_unembed() -> None:
    from doubles import EmbeddingRepresentation

    representation = EmbeddingRepresentation(vocab_size=8, embedding_dim=4)
    assert unsatisfied(representation, HasUnembedding) == [
        "method 'unembed_logits' is missing",
        "method 'unembed' is missing",
    ]


class _OneArgument:
    def encode(self, input_ids: Tensor) -> Tensor:
        return input_ids


class _TwoArguments:
    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        return input_ids


class _KeywordMask:
    def encode(
        self, input_ids: Tensor, *, attention_mask: Tensor | None = None
    ) -> Tensor:
        return input_ids


def test_a_protocol_method_needs_its_positional_arguments() -> None:
    from dlmkit.protocols import HasEncodingWithMask

    assert satisfies(_TwoArguments(), HasEncodingWithMask)
    assert unsatisfied(_OneArgument(), HasEncodingWithMask) == [
        "method 'encode' cannot be called as the protocol calls it "
        "(2 positional argument(s))"
    ]
    assert not satisfies(_KeywordMask(), HasEncodingWithMask)


def _encoders() -> dict[str, object]:
    import functools

    class RequiredKeyword:
        def encode(self, ids: Tensor, mask: Tensor | None, *, scale: float) -> Tensor:
            return ids

    class ExtraPositional:
        def encode(self, ids: Tensor, mask: Tensor | None, extra: int) -> Tensor:
            return ids

    class OptionalExtras:
        def encode(
            self, ids: Tensor, mask: Tensor | None = None, extra: int = 0, *, k: int = 1
        ) -> Tensor:
            return ids

    class Variadic:
        def encode(self, *args: Tensor) -> Tensor:
            return args[0]

    def free(prefix: str, ids: Tensor, mask: Tensor | None) -> Tensor:
        return ids

    class Partial:
        encode = staticmethod(functools.partial(free, "x"))

    class Bound:
        def __init__(self) -> None:
            self.encode = _TwoArguments().encode

    return {
        "required keyword": RequiredKeyword(),
        "extra positional": ExtraPositional(),
        "optional extras": OptionalExtras(),
        "variadic": Variadic(),
        "partial": Partial(),
        "bound method": Bound(),
    }


@pytest.mark.parametrize(
    ("name", "accepted"),
    [
        ("required keyword", False),
        ("extra positional", False),
        ("optional extras", True),
        ("variadic", True),
        ("partial", True),
        ("bound method", True),
    ],
)
def test_the_protocols_call_must_bind(name: str, accepted: bool) -> None:
    from dlmkit.protocols import HasEncodingWithMask

    assert satisfies(_encoders()[name], HasEncodingWithMask) is accepted


def test_keyword_only_arguments_of_the_protocol_are_passed_by_keyword() -> None:
    # prior_log_probs(vocab_size, *, dtype, device): the built-in processes
    # take dtype and device as required keyword-only arguments.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)
    assert satisfies(process, HasInterpolatingMarginal)


def test_declared_guarantees_returns_the_checked_declaration() -> None:
    class Guaranteeing:
        guarantees = ("zero_mask_probability",)

    class Malformed:
        # A string where a tuple is meant: `in` would match a substring.
        guarantees = "zero_mask_probability"

    class Unknown:
        guarantees = ("zero_mask_prob",)

    assert declared_guarantees(Guaranteeing()) == ("zero_mask_probability",)
    # Absent means none, like the other declarations.
    assert declared_guarantees(object()) == ()
    with pytest.raises(TypeError, match=r"Malformed\.guarantees must be a tuple"):
        declared_guarantees(Malformed())
    with pytest.raises(ValueError, match="not a known guarantee"):
        declared_guarantees(Unknown())
