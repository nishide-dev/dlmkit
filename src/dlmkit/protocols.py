"""Capability protocols, and the checks that components fit together.

An objective declares what it needs of the model's components in three
attributes (a sampler will declare the same):

- ``requires``: protocols the process must satisfy,
- ``requires_representation``: protocols the representation must satisfy,
- ``requires_prediction``: fields of ``Prediction`` the parameterization must
  fill, as declared in its ``provides``.

Each is a tuple, usually set on the class; a component whose needs depend on
its configuration sets them on the instance in ``__init__``.

Two more declarations name *capabilities* rather than protocols, because
they describe how a part can be called rather than what it holds:

- ``requires_network``: names from :data:`NETWORK_CAPABILITIES` that the
  model's network must list in its ``capabilities``;
- ``requires_process``: names from :data:`PROCESS_CAPABILITIES` that the
  process must list in its ``capabilities``.

:func:`check_capabilities` checks them; ``bind`` calls it for the objective, and
a sampler calls it when sampling starts.

A parameterization declares the protocols the process must satisfy in
``requires``, the fields it fills in ``provides`` and the properties its
prediction has in ``guarantees``; the other two are reserved.

:func:`check_components` checks an objective and a parameterization against the
other components. It is called when a method is built and when it is bound to a
model, so an incompatible combination fails before training starts.

A component satisfies a protocol when it has every method of the protocol and
every annotated attribute, each an instance of its annotation. The check is
nominal for attribute types: a schedule must subclass ``InterpolatingSchedule`` or
``GaussianSchedule``, since both kinds have an ``alpha(t)`` of different
meaning and only the class tells them apart, and an ``int`` attribute must be
a Python ``int`` (not a NumPy integer or a tensor). An annotation that is
neither a class nor a union of classes cannot be checked and raises
``TypeError``.

The protocols are not ``runtime_checkable``: ``isinstance`` checks only that
the members exist, so it would call a masked process a Gaussian one (both have
a ``schedule``). ``isinstance`` on them raises ``TypeError``; use
:func:`satisfies` or :func:`unsatisfied`.
"""

import dataclasses
import inspect
import sys
import types
import typing
from typing import Any, Protocol, TypeGuard, TypeVar, get_type_hints

import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.schedules.gaussian import (
    DifferentiableGaussianSchedule,
    GaussianSchedule,
)
from dlmkit.schedules.interpolating import (
    InterpolatingSchedule,
    LogLinearInterpolatingSchedule,
)
from dlmkit.types import Prediction

__all__ = [
    "NETWORK_CAPABILITIES",
    "PROCESS_CAPABILITIES",
    "HasDifferentiableGaussianSchedule",
    "HasEncodingWithMask",
    "HasGaussianSchedule",
    "HasInterpolatingMarginal",
    "HasMaskingSchedule",
    "HasTokenDecoding",
    "HasTokenEncoding",
    "HasUnembedding",
    "check_capabilities",
    "check_components",
    "check_required_structure",
    "check_requirements",
    "declared_guarantees",
    "requires_structure",
    "satisfies",
    "unsatisfied",
]


class HasMaskingSchedule(Protocol):
    """A process that masks tokens: absorbing-state diffusion with a mask token.

    The protocol names a capability of the process, not a class of schedule:
    it has a ``mask_token_id`` and noises tokens by replacing them with it.
    ``schedule`` is the family's schedule (``InterpolatingSchedule``), whose
    ``alpha(t)`` is here the probability that a token is not masked at time
    ``t``. Uniform diffusion has the same kind of schedule but no mask token,
    so it does not satisfy this protocol.
    """

    schedule: InterpolatingSchedule
    mask_token_id: int


class HasInterpolatingMarginal(Protocol):
    """A process whose marginal interpolates between the data and a prior.

    The discrete diffusion family: masked (absorbing-state) and
    uniform diffusion. Each position is noised independently with the marginal

        q(x_t = j | x_0 = v) = alpha_t delta(j, v) + (1 - alpha_t) pi_j     (M)

    where ``alpha_t = schedule.alpha(t)`` and ``pi = exp(prior_log_probs(V,
    ...))``. The components of the family (the math of
    :mod:`dlmkit.functional.interpolating` and the components built on
    it) read only these two members. ``1 - alpha_t`` is read from
    ``schedule.one_minus_alpha(t)`` rather than computed by subtraction.

    The schedule must be a ``LogLinearInterpolatingSchedule``: the guarantees of
    the family are derived for ``alpha_t = 1 - (1 - eps) t`` only, and the check
    of this protocol is nominal, so another schedule fails it. The
    components of the family also reject a subclass that overrides ``alpha``,
    ``alpha_prime`` or ``one_minus_alpha`` in its class.

    ``prior_log_probs(vocab_size, *, dtype, device)`` returns ``log pi`` as a
    ``[vocab_size]`` tensor of the given dtype (float32 or float64) on the given
    device. The states are the token ids ``0, ..., V - 1`` that the last
    dimension of the denoiser's output lists; ``V`` is the number of token
    ids (it includes the mask token of a masked process),
    and the components pass the size of the prediction's last dimension. A
    masked process returns the point mass on its mask token (``0`` there and
    ``-inf`` elsewhere); a uniform process returns ``-log V`` everywhere.
    ``vocab_size`` is read with ``operator.index``: ``bool`` and non-integers
    raise ``TypeError``; a size below two, an unsupported dtype, or a size that
    does not fit the process raise ``ValueError``. ``pi`` is computed on each
    call, not stored, so that the state dict does not change.

    A process that satisfies this protocol also promises what the code does not
    check, and the components of the family rely on it:

    1. ``corrupt`` draws each position independently from (M) and leaves the
       positions where ``attention_mask`` is False unchanged.
    2. The transition between two times is ``q(x_t | x_s)`` of the same form
       with ``alpha_t / alpha_s``: the process is a Markov chain.
    3. ``sample_prior`` draws each position independently from ``pi``. This is
       the distribution of ``x_1`` only when ``alpha_1 = 0``.
    4. The form of ``pi`` follows from ``HasMaskingSchedule``: a process that
       also satisfies ``HasMaskingSchedule`` has ``pi`` the point mass on its
       ``mask_token_id`` (absorbing; the mask token never occurs in clean
       data); one that does not has ``pi`` uniform over all ``V`` states.

    Promise 4 lets a component tell an absorbing process from a uniform one
    before it knows ``V``, and the components check at run time that
    ``prior_log_probs`` agrees with it. The classification is structural: a
    custom process that exposes an ``InterpolatingSchedule`` as ``schedule`` and an
    ``int`` ``mask_token_id`` for another purpose is classified as absorbing,
    and unless its ``pi`` is the point mass on that id it breaks promise 4 and
    is not a correct process of the family. The run-time check catches a
    disagreement with ``prior_log_probs``; it cannot check the distribution
    that ``corrupt`` draws from or the Markov property.

    Independent of ``HasMaskingSchedule``: neither extends the other.
    """

    schedule: LogLinearInterpolatingSchedule

    def prior_log_probs(
        self, vocab_size: int, *, dtype: torch.dtype, device: torch.device
    ) -> Tensor:
        """``log pi`` over ``vocab_size`` states, ``[vocab_size]``."""
        ...


class HasGaussianSchedule(Protocol):
    """A process that adds Gaussian noise according to a Gaussian schedule."""

    schedule: GaussianSchedule


class HasDifferentiableGaussianSchedule(Protocol):
    """A Gaussian process whose schedule also gives ``alpha'`` and ``sigma'``.

    What the probability-flow ODE sampler needs to turn a prediction of
    ``x_0`` into the velocity ``dx_t / dt``. A process that satisfies it also
    satisfies ``HasGaussianSchedule``.
    """

    schedule: DifferentiableGaussianSchedule


class HasTokenEncoding(Protocol):
    """A representation that embeds tokens and scores states against them.

    What training needs: the objective embeds the data with ``encode`` and
    computes the rounding loss from ``decode_logits``.
    """

    def encode(self, input_ids: Tensor) -> Tensor:
        """Embed tokens, ``[B, L]`` long -> ``[B, L, D]``."""
        ...

    def decode_logits(self, x: Tensor) -> Tensor:
        """Rounding logits over tokens, ``[B, L, D]`` -> ``[B, L, V]``."""
        ...


class HasTokenDecoding(Protocol):
    """A representation that rounds continuous states to tokens.

    What sampling needs: the sampler draws its prior in ``embedding_dim``
    dimensions and turns its final state into tokens with ``decode``.

    ``embedding_dim`` is the width ``D`` of the continuous state, the size of
    its last dimension. A representation that exposes it promises that
    meaning, and ``bind`` checks that it equals the network's
    ``embedding_dim``.
    """

    embedding_dim: int

    def decode(self, x: Tensor) -> Tensor:
        """Round to tokens, ``[B, L, D]`` -> ``[B, L]`` long."""
        ...


class HasEncodingWithMask(Protocol):
    """A representation whose encoder takes the validity mask.

    What ``ELFObjective`` calls: ``encode(input_ids, attention_mask)``, with
    the mask as the second positional argument (``None`` when every position
    is valid), so that an encoder that attends can leave padding out. The
    encoder must accept two positional arguments; an ``encode(input_ids)``
    that takes the ids alone does not satisfy the protocol and is refused when
    the method is bound.
    """

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Embed tokens, ``[B, L]`` long (and ``[B, L]`` bool) -> ``[B, L, D]``."""
        ...


class HasUnembedding(Protocol):
    """A representation that turns a decoder output into token logits.

    What a method whose denoiser has a decoding head needs (ELF): the head
    returns ``y`` of width ``embedding_dim``, and the representation maps it to
    logits over tokens with a learned unembedding. ``y`` need not lie in the
    space the representation encodes tokens into, which is why the methods
    are not ``decode_logits`` and ``decode``: a representation that only
    unembeds satisfies neither ``HasTokenEncoding`` nor ``HasTokenDecoding``,
    so the components that round a denoising output with them reject it.

    ``embedding_dim`` is the width ``D`` of ``y``, the size of its last
    dimension.
    """

    embedding_dim: int

    def unembed_logits(self, y: Tensor) -> Tensor:
        """Logits over tokens, ``[B, L, D]`` -> ``[B, L, V]``."""
        ...

    def unembed(self, y: Tensor) -> Tensor:
        """The most likely tokens, ``[B, L, D]`` -> ``[B, L]`` long."""
        ...


def _methods(protocol: type) -> list[str]:
    names: list[str] = []
    for base in protocol.__mro__:
        if base in (object, Protocol, typing.Generic):
            continue
        names.extend(
            name
            for name, value in vars(base).items()
            if not name.startswith("_") and callable(value) and name not in names
        )
    return names


def _accepts(hint: Any, value: object, where: str) -> bool:
    if isinstance(hint, type):
        return isinstance(value, hint)
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        return any(_accepts(arg, value, where) for arg in typing.get_args(hint))
    raise TypeError(f"cannot check the annotation {hint!r} of {where}")


def _type_name(hint: Any) -> str:
    return hint.__name__ if isinstance(hint, type) else str(hint)


def unsatisfied(component: object, protocol: type) -> list[str]:
    """Describe each member of ``protocol`` that ``component`` lacks.

    Tells, without raising, why a custom component does not satisfy a
    protocol: ``unsatisfied(MyProcess(), HasInterpolatingMarginal)`` gives,
    for instance, ``["method 'prior_log_probs' is missing"]``.

    Returns:
        A ``list[str]`` with one entry per missing method, missing attribute,
        or attribute whose value is not an instance of its annotation; empty
        if and only if ``component`` satisfies ``protocol``. The number of
        entries and their being empty are stable; the wording of an entry is
        not.

    Raises:
        TypeError: If an attribute annotation of ``protocol`` is neither a class
            nor a union of classes.
    """
    problems: list[str] = []
    for name, hint in get_type_hints(protocol).items():
        if not hasattr(component, name):
            problems.append(f"attribute '{name}' is missing")
            continue
        value = getattr(component, name)
        if not _accepts(hint, value, f"{protocol.__name__}.{name}"):
            problems.append(
                f"attribute '{name}' has type {type(value).__name__}, "
                f"expected {_type_name(hint)}"
            )
    for name in _methods(protocol):
        method = getattr(component, name, None)
        if not callable(method):
            problems.append(f"method '{name}' is missing")
            continue
        if not _binds(method, getattr(protocol, name)):
            problems.append(
                f"method '{name}' cannot be called as the protocol calls it "
                f"({_call_description(getattr(protocol, name))})"
            )
    return problems


def _intended_call(declared: object) -> tuple[int, tuple[str, ...]] | None:
    """How the protocol calls ``declared``: the number of positional arguments
    (``self`` excluded) and the names passed by keyword (the keyword-only
    parameters of the declaration)."""
    try:
        signature = inspect.signature(declared)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError):
        return None
    parameters = list(signature.parameters.values())[1:]  # without `self`
    positional = sum(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters
    )
    keywords = tuple(p.name for p in parameters if p.kind is p.KEYWORD_ONLY)
    return positional, keywords


def _call_description(declared: object) -> str:
    call = _intended_call(declared)
    if call is None:
        return "unknown call"
    positional, keywords = call
    words = [f"{positional} positional argument(s)"]
    if keywords:
        words.append(f"keywords {', '.join(keywords)}")
    return " and ".join(words)


def _binds(method: object, declared: object) -> bool:
    """Whether ``method`` accepts the call the protocol makes to ``declared``.

    The call is bound to the method's signature with placeholders, so that a
    method that needs more (an extra required positional or keyword-only
    argument) or takes fewer arguments fails, and one with optional extras or
    ``*args`` passes. A signature that cannot be read (a builtin, for
    instance) is not held against the component.
    """
    call = _intended_call(declared)
    if call is None:
        return True
    try:
        signature = inspect.signature(method)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError):
        return True
    positional, keywords = call
    try:
        signature.bind(*([None] * positional), **dict.fromkeys(keywords))
    except TypeError:
        return False
    return True


_T = TypeVar("_T")


def satisfies(component: object, protocol: type[_T]) -> TypeGuard[_T]:
    """Whether ``component`` satisfies ``protocol`` (see :func:`unsatisfied`)."""
    return not unsatisfied(component, protocol)


_PREDICTION_FIELDS = tuple(field.name for field in dataclasses.fields(Prediction))

_GUARANTEES = ("zero_mask_probability", "positionwise")
"""The names a parameterization may list in ``guarantees``.

``"zero_mask_probability"``: when the process satisfies ``HasMaskingSchedule``,
at every position where ``state.x`` is ``process.mask_token_id`` (a masked
position) the prediction's ``log_probs[..., mask_token_id]`` is exactly
``-inf``, and the distribution there is float32 or float64, has no NaN and is
normalized within rounding. Nothing is promised at the other positions.

``"positionwise"``: the prediction at position ``i`` is computed only from
the network's raw output at ``i``, the state's values at ``i`` (``x``, the
time, the validity) and values read from the process that are either
constants (the mask token, the vocabulary size) or functions applied to the
time element by element (the schedule's ``alpha``, ``sigma``, ...); the
attention structure, the position ids, ``self_condition``,
``target_time``, ``clean_tokens`` and ``log_snr`` are not read (a cached
prediction passes a state without them). Cutting the state to
a range of positions and predicting then gives the prediction of those
positions. It holds only for the class that declares it on itself: a class
that overrides ``forward`` after the declaration does not have it unless it
declares it again (:func:`declared_guarantees`).
"""


def _not_a_tuple(
    owner: str, name: str, what: str, value: object, entry: type
) -> TypeError:
    """The error for a declaration ``<owner>.<name>`` (``owner`` a class
    name) that is not a tuple of ``entry``.

    A bare entry is most likely a forgotten trailing comma, so the message
    says how to write a single entry.
    """
    hint = "; write (X,) for a single entry" if isinstance(value, entry) else ""
    return TypeError(f"{owner}.{name} must be a tuple of {what}, got {value!r}{hint}")


def _protocols(owner: object, name: str) -> tuple[type, ...]:
    value = getattr(owner, name, ())
    if not isinstance(value, tuple) or not all(isinstance(p, type) for p in value):
        raise _not_a_tuple(type(owner).__name__, name, "protocol classes", value, type)
    return value


def _fields(owner: object, name: str) -> tuple[str, ...]:
    value = getattr(owner, name, ())
    if not isinstance(value, tuple) or not all(isinstance(f, str) for f in value):
        raise _not_a_tuple(
            type(owner).__name__, name, "Prediction field names", value, str
        )
    for field in value:
        if field not in _PREDICTION_FIELDS:
            raise ValueError(
                f"{type(owner).__name__}.{name} names {field}, which is not a "
                f"field of Prediction ({', '.join(_PREDICTION_FIELDS)})"
            )
    return value


def declared_guarantees(parameterization: object) -> tuple[str, ...]:
    """The guarantees a parameterization declares, after checking their shape.

    A component that needs a property of the prediction (an objective or a
    sampler that counts every drawn token at a masked position as revealed
    needs ``"zero_mask_probability"``) tests for it in its ``check`` with
    ``"zero_mask_probability" in declared_guarantees(parameterization)``,
    and raises ``IncompatibleComponentsError`` when it is missing. Reading
    the attribute directly would accept a malformed declaration: a string
    written for a one-element tuple, in which ``in`` finds a substring.

    ``"zero_mask_probability"`` is read as the attribute ``guarantees`` is
    (from the instance or its class, inherited by subclasses).
    ``"positionwise"`` is kept only when it also holds under the rule of the
    capabilities (``docs/concepts/attention-structure.md``): it is declared
    on the class (a class attribute or a property named ``guarantees``), and
    no class earlier in the MRO than the declaring one defines ``forward``.
    A subclass that overrides ``forward`` may compute across positions, so it
    does not inherit ``"positionwise"``; it declares it again on its own class
    to have it.

    Args:
        parameterization: The parameterization; its ``guarantees`` attribute
            is read (absent means none).

    Returns:
        The declared guarantee names (empty when the attribute is absent).

    Raises:
        TypeError: If ``guarantees`` is not a tuple of strings.
        ValueError: If it names a guarantee that is not known
            (``"zero_mask_probability"``, ``"positionwise"``).
    """
    value = getattr(parameterization, "guarantees", ())
    if not isinstance(value, tuple) or not all(isinstance(g, str) for g in value):
        raise _not_a_tuple(
            type(parameterization).__name__, "guarantees", "guarantee names", value, str
        )
    for name in value:
        if name not in _GUARANTEES:
            raise ValueError(
                f"{type(parameterization).__name__}.guarantees names {name}, which "
                f"is not a known guarantee ({', '.join(_GUARANTEES)})"
            )
    if "positionwise" in value and not _positionwise_holds(parameterization)[0]:
        value = tuple(name for name in value if name != "positionwise")
    return value


def _positionwise_holds(parameterization: object) -> tuple[bool, str]:
    """Whether the class of ``parameterization`` declares ``"positionwise"``
    for its own ``forward`` (the rule of the capabilities), and, when it does
    not, why."""
    declaration, why = _effective_declaration(parameterization, "forward", "guarantees")
    if isinstance(declaration, tuple) and "positionwise" in declaration:
        return True, ""
    name = type(parameterization).__name__
    return False, why or f"{name} does not declare positionwise on its class."


def check_requirements(
    consumer: object,
    *,
    process: object,
    representation: object | None,
    parameterization: object,
) -> None:
    """Check that the components provide what ``consumer`` declares it requires.

    Args:
        consumer: An objective, a sampler or a parameterization, with the
            attributes ``requires``, ``requires_representation`` and
            ``requires_prediction`` (each empty when absent; a parameterization
            has only ``requires``).
        process: The model's process.
        representation: The model's representation, or ``None``.
        parameterization: The model's parameterization; its ``provides`` lists
            the prediction fields it fills and its ``guarantees`` the
            properties of its prediction (each empty when absent).

    The shapes of all declarations are checked first, in this order: the
    consumer's three, the parameterization's ``provides``, its
    ``guarantees``. Then a ``PlugInParameterization`` (or a subclass) with an absorbing
    process (one that satisfies ``HasMaskingSchedule``): it reads the output
    under the marginal of uniform diffusion. Then the process's protocols,
    the representation's protocols and the prediction fields.

    Raises:
        IncompatibleComponentsError: Naming the consumer, the component, the
            protocol or prediction field it lacks, and what is missing.
        TypeError: If a declaration is not a tuple of protocol classes, of
            field names or of guarantee names (such as ``("log_probs")``, a
            string, for ``("log_probs",)``).
        ValueError: If a declaration names a field that ``Prediction`` does
            not have, or a guarantee that is not known (the known ones are
            ``"zero_mask_probability"`` and ``"positionwise"``).
    """
    name = type(consumer).__name__
    requires = _protocols(consumer, "requires")
    requires_representation = _protocols(consumer, "requires_representation")
    requires_prediction = _fields(consumer, "requires_prediction")
    provides = _fields(parameterization, "provides")
    declared_guarantees(parameterization)
    _check_reading(name, process=process, parameterization=parameterization)
    for protocol in requires:
        problems = unsatisfied(process, protocol)
        if problems:
            raise IncompatibleComponentsError(
                f"{name} requires a process satisfying {protocol.__name__}, "
                f"but {type(process).__name__} does not: {'; '.join(problems)}"
            )
    for protocol in requires_representation:
        if representation is None:
            raise IncompatibleComponentsError(
                f"{name} requires a representation satisfying "
                f"{protocol.__name__}, but the model has none"
            )
        problems = unsatisfied(representation, protocol)
        if problems:
            raise IncompatibleComponentsError(
                f"{name} requires a representation satisfying "
                f"{protocol.__name__}, but {type(representation).__name__} "
                f"does not: {'; '.join(problems)}"
            )
    missing = [field for field in requires_prediction if field not in provides]
    if missing:
        raise IncompatibleComponentsError(
            f"{name} requires a prediction with {', '.join(missing)}, but "
            f"{type(parameterization).__name__} provides "
            f"{', '.join(provides) if provides else 'no field'}"
        )


def _check_reading(name: str, *, process: object, parameterization: object) -> None:
    """Refuse a parameterization whose reading of the output holds for one
    kind of process only, with a process of another kind.

    ``PlugInParameterization`` reads the output under the marginal of uniform
    diffusion, so it is refused with an absorbing process (one that satisfies
    ``HasMaskingSchedule``). Every objective's and sampler's check comes here,
    so the combination is refused when a method is built or a sampler starts,
    whatever the consumer.
    """
    # Imported here: the parameterizations import this module.
    from dlmkit.parameterizations.plug_in import (
        PlugInParameterization,
        _absorbing_refusal,
    )

    if isinstance(parameterization, PlugInParameterization) and satisfies(
        process, HasMaskingSchedule
    ):
        raise _absorbing_refusal(name, process)


_RESERVED = ("requires_representation", "requires_prediction")
"""Declarations of objectives that a parameterization may not have."""


class _ChecksComponents(Protocol):
    """An objective, as :func:`check_components` sees it."""

    def check(
        self, *, process: object, representation: object, parameterization: object
    ) -> None: ...


def check_components(
    *,
    process: object,
    parameterization: object,
    objective: _ChecksComponents,
    representation: object | None = None,
) -> None:
    """Check that an objective and a parameterization fit the other components.

    In this order: the objective, with ``objective.check(process=...,
    representation=..., parameterization=...)`` (its declarations, and
    whatever its override adds); the parameterization's declarations (it may
    not define ``requires_representation`` or ``requires_prediction``, which
    mean nothing for it); the parameterization's ``requires`` against the
    process, with :func:`check_requirements`. The components are not
    changed.

    Args:
        process: The process.
        parameterization: The parameterization.
        objective: The objective (anything with the ``check`` method of
            ``Objective``).
        representation: The representation, or ``None``.

    Raises:
        IncompatibleComponentsError: If a component lacks what another
            requires.
        TypeError: If a declaration is malformed, or the parameterization
            defines a reserved declaration.
        ValueError: If a declaration names an unknown field or guarantee.
    """
    objective.check(
        process=process,
        representation=representation,
        parameterization=parameterization,
    )
    for name in _RESERVED:
        if hasattr(parameterization, name):
            raise TypeError(
                f"{type(parameterization).__name__} defines {name}, but a "
                "Parameterization declares only `requires`, `provides` and "
                "`guarantees`"
            )
    check_requirements(
        parameterization,
        process=process,
        representation=representation,
        parameterization=parameterization,
    )


NETWORK_CAPABILITIES = (
    "attention_structure",
    "clean_tokens",
    "log_snr",
    "position_ids",
    "positionwise_time",
    "prefix_cache",
    "self_condition",
    "target_time",
)
"""The capabilities a network may declare in ``capabilities``:

- ``"attention_structure"``: its call takes a ``[B, 1, L, L]`` boolean
  ``attention_mask`` (True where the query may attend to the key) besides
  the ``[B, L]`` padding mask, and applies it as given;
- ``"clean_tokens"``: its call takes a keyword ``clean_tokens``, the
  state's field of that name: the token ids of the clean positions of a
  network that reads them besides the state ``x``, ``[B, L]`` integers of
  the dtype they were given in. The field has a meaning only at the
  positions whose time is 0, and the network promises the rule stated for
  ``"target_time"`` below with the kinds of positions exchanged: **nothing
  it computes depends on ``clean_tokens`` at a position whose time is
  positive**, whatever id stands there (one out of the vocabulary's range,
  or negative, included), and for a state without a position of time 0
  nothing depends on whether the keyword is given. How a network keeps
  this is its own choice (one way: replace those ids by a valid one before
  the lookup and choose per position afterwards); an id that would make
  the lookup fail there breaks the rule. With ``"prefix_cache"``, the caller's
  rule of showing a cached position with the input it was written with
  binds this field at the cached positions of time 0 (the id there, by
  dtype and value) and nothing at those of positive time. Each declaring
  network's tests check the rule; a wrong declaration is not detected;
- ``"log_snr"``: its call takes a keyword ``log_snr``, the state's field of
  that name: the noise level of a network conditioned on the log
  signal-to-noise ratio, a single value, one per row or one per position
  (``[B, L]``), in the forms in which ``timestep`` arrives and in the dtype
  it was given in (a float64 value stays float64). The field has a meaning
  only at the positions whose time is positive, and the network promises the
  rule stated for ``"target_time"`` below: **nothing it computes depends on
  ``log_snr`` at a position whose time is 0**, NaN and infinities included.
  It also promises that the form does not count: a single value, or one per
  row, gives the results of the same value spread to every position of the
  state, or of its row (``[B, L]``). With ``"prefix_cache"``, the caller's
  rule of showing a cached position with the input it was written with
  binds this field at the cached
  positions of positive time by the value that stands there (a single
  value, or one per row, spread to the position), in dtype and value,
  whatever the form it was given in, and binds nothing at those of time 0.
  Each declaring network's tests check the rule; a wrong declaration is not
  detected;
- ``"position_ids"``: its call takes ``position_ids`` (``[B, L]`` integers)
  and encodes those positions instead of its own;
- ``"positionwise_time"``: its call takes a ``timestep`` of one time per
  position, ``[B, L]`` (a network that does not read the time declares it
  when it accepts and ignores such a time);
- ``"prefix_cache"``: its call takes a keyword ``cache``, a transformers
  ``DynamicCache`` holding the keys and values of the positions before the
  ``q`` positions it is given (``p`` of them, the same in every layer), with
  an ``attention_mask`` of ``[B, 1, q, p + q]`` booleans and ``position_ids``
  of ``[B, q]``; each attention layer appends the keys and values of the new
  positions with ``cache.update(keys, values, layer_index)`` and attends to
  all of them; it checks, when ``p > 0``, that the cache has one layer per
  attention layer. Outside the attention it computes each position from that
  position's token, position, validity, time (if it reads it) and
  self-conditioning input (if it also declares ``"self_condition"``: the
  entry ``self_condition[:, i]``, or its absence), target time (if it also
  declares ``"target_time"``, and only when that position's time is
  positive), clean token (if it also declares ``"clean_tokens"``, and only
  when that position's time is 0) and log-SNR (if it also declares
  ``"log_snr"``, and only when that position's time is positive) alone,
  encodes positions with frequencies that do not depend on
  the call, has no conditioning per row that changes between calls, and
  takes the output at position ``i`` from the hidden state at ``i``.
  Declared only when this
  holds (``docs/concepts/attention-structure.md``, "The cache of a clean
  prefix"); a wrong declaration is not detected;
- ``"self_condition"``: its call takes a keyword ``self_condition``, the
  state's field of that name (``[B, L, ...]``, the previous estimate of the
  clean data, one entry per position; see
  :class:`dlmkit.types.DiffusionState`), and computes each position's use of
  it from that position's entry alone. A wrong declaration is not detected;
- ``"target_time"``: its call takes a keyword ``target_time``, the state's
  field of that name: the target time of a network that takes two times (a
  flow map, which jumps from the time ``timestep`` to this one), a single
  time, one per row or one per position (``[B, L]``), in the forms in which
  ``timestep`` arrives. The field has a meaning only at the positions whose
  time is positive, and the network promises one rule: **nothing it computes
  depends on ``target_time`` at a position whose time is 0**. Neither the
  output at any position nor the keys and values it writes to a cache
  depends on the value there (NaN and infinities included), and for a state
  without a position of positive time neither depends on whether the
  keyword is given. A single target time, or one per row, stands at every
  position of the state, or of its row, and is the value at each of them:
  it may change the results only through the positions of positive time
  where it stands, and a row (or a state) without a position of positive
  time does not depend on it at all. So a network that leaves the term out
  at the positions of time 0 chooses per position (multiplying the term by
  0 keeps NaN and infinities). With ``"prefix_cache"``, the caller's rule of
  showing a cached position with the input it was written with binds this
  field at the cached positions of positive time, as it binds the other
  inputs; at a cached position whose time is 0 it binds nothing, so such a
  position (a clean prefix) may be written without the field and read later
  with any value of the field there. Each declaring network's tests check
  the rule; a wrong declaration is not detected.
"""

PROCESS_CAPABILITIES = ("positionwise_time",)
"""The capabilities a process may declare in ``capabilities``:

- ``"positionwise_time"``: its ``corrupt`` takes a time per position,
  ``t`` of shape ``[B, L]``, and corrupts each position at its own time.
"""


def _capabilities(
    owner: object, name: str, known: tuple[str, ...], kind: str
) -> tuple[str, ...]:
    """The names declared in ``owner.<name>`` (empty when absent), after
    checking their shape and that each is a known ``kind`` capability."""
    return _capability_names(
        type(owner).__name__, name, getattr(owner, name, ()), known, kind
    )


def _capability_names(
    owner: str, name: str, value: object, known: tuple[str, ...], kind: str
) -> tuple[str, ...]:
    """``value``, the declaration ``<owner>.<name>`` (``owner`` a class name),
    after checking that it is a tuple of known ``kind`` capability names."""
    if not isinstance(value, tuple) or not all(isinstance(v, str) for v in value):
        raise _not_a_tuple(owner, name, "capability names", value, str)
    for entry in value:
        if entry not in known:
            raise ValueError(
                f"{owner}.{name} names {entry!r}, which is not a known {kind} "
                f"capability ({', '.join(known)})"
            )
    return value


def _subclass_of_the_same_name(klass: type) -> str:
    """For an error message, where to find the declarations that ``klass`` does
    not make: DLMKit's model class of the same name, when it is a subclass of
    ``klass`` (transformers has a class of that name, which the Auto classes
    give). Otherwise nothing."""
    own = getattr(sys.modules.get("dlmkit.models"), klass.__name__, None)
    if not isinstance(own, type) or own is klass or not issubclass(own, klass):
        return ""
    return (
        f" This {klass.__name__} is the class of {klass.__module__}; load the model "
        f"with its subclass of the same name, dlmkit.models.{own.__name__}."
        "from_pretrained."
    )


def _effective_declaration(
    component: object, method: str, attribute: str
) -> tuple[object, str]:
    """The declaration ``attribute`` that the class of ``component`` makes
    for its implementation of ``method``, and, when there is none, why.

    The capabilities of networks (``"capabilities"`` for ``"forward"``) and
    processes (``"capabilities"`` for ``"corrupt"``) and the guarantee
    ``"positionwise"`` of parameterizations (``"guarantees"`` for
    ``"forward"``) are read with this rule, and the default method and the
    default sampler that a model's class declares (``"default_method"`` and
    ``"default_sampler"`` for ``"forward"``).

    The rule fails closed. A declaration is a class-level statement: a class
    attribute or a property named ``attribute``, the first one found through
    ``type(component).__mro__``; instance attributes are ignored. It is valid
    only if no class earlier in the MRO defines ``method`` (positions are
    compared, so an overriding mixin or a diamond also invalidates it);
    otherwise the class has none. A wrapper (a compiled module, a proxy)
    declares nothing on its own class and so has none.

    Returns:
        ``(declaration, why)``: the declaration (unchecked; possibly ``()``),
        and an empty string, or a sentence for an error message when the
        class has no valid declaration.
    """
    klass = type(component)
    mro = klass.__mro__
    declaring = next((i for i, c in enumerate(mro) if attribute in vars(c)), None)
    implementing = next((i for i, c in enumerate(mro) if method in vars(c)), None)
    on_instance = attribute in getattr(component, "__dict__", {})
    note = (
        f" {klass.__name__} has a {attribute} attribute on the instance, which "
        f"declares nothing: {attribute} are declared on the class (a class "
        "attribute or a property)."
        if on_instance
        else ""
    )
    if declaring is None:
        note += _subclass_of_the_same_name(klass)
        return (), f"{klass.__name__} declares no {attribute} on its class.{note}"
    if implementing is not None and implementing < declaring:
        return (), (
            f"{mro[implementing].__name__} overrides {method} after "
            f"{mro[declaring].__name__} declared {attribute}, so they do not hold "
            f"for {klass.__name__}; declare {attribute} on the overriding class to "
            f"opt in.{note}"
        )
    declaration = vars(mro[declaring])[attribute]
    if isinstance(declaration, property):
        declaration = declaration.__get__(component, klass)
    return declaration, note.strip()


def _effective_capabilities(component: object, method: str) -> tuple[object, str]:
    """The capabilities that the class of ``component`` declares for its
    implementation of ``method`` (``"corrupt"`` for a process, ``"forward"``
    for a network), and, when there are none, why
    (:func:`_effective_declaration` with ``"capabilities"``)."""
    return _effective_declaration(component, method, "capabilities")


def _declared(
    component: object, method: str, known: tuple[str, ...], kind: str
) -> tuple[tuple[str, ...], str]:
    """The effective capabilities of ``component`` after checking the shape of
    its class-level declaration, and the explanation when it has none."""
    declaration, why = _effective_capabilities(component, method)
    names = _capability_names(
        type(component).__name__, "capabilities", declaration, known, kind
    )
    return names, why


def check_capabilities(
    consumer: object, *, network: object | None, process: object
) -> None:
    """Check that the network and the process declare the capabilities that
    ``consumer`` requires.

    ``consumer`` is an objective, a sampler or a step-form scheduler, with
    ``requires_network`` and ``requires_process`` (each empty when absent). The
    network's and the process's capabilities are class-level declarations (a
    class attribute or a property named ``capabilities``); instance attributes
    declare nothing, and a declaration does not hold for a class that overrides
    the implementing method (``forward`` for a network, ``corrupt`` for a
    process) after it, unless that class redeclares it
    (``docs/concepts/attention-structure.md``). A wrapper declares nothing, and
    a network that is ``None`` (a model without one) declares nothing. A part is
    read only when the consumer requires something of it (so a network whose
    attribute named ``capabilities`` means something else keeps working with
    consumers that require nothing of it); ``bind`` checks the process's
    declaration in any case. The declarations' shapes are checked first, then
    the requirements.

    Args:
        consumer: The component whose requirements are checked.
        network: The model's network, or ``None``.
        process: The model's process.

    Raises:
        IncompatibleComponentsError: Naming the consumer, the part and the
            capabilities it lacks.
        TypeError: If a declaration is not a tuple of strings (such as
            ``"position_ids"`` for ``("position_ids",)``).
        ValueError: If a declaration names an unknown capability.
    """
    name = type(consumer).__name__
    needs_network = _capabilities(
        consumer, "requires_network", NETWORK_CAPABILITIES, "network"
    )
    needs_process = _capabilities(
        consumer, "requires_process", PROCESS_CAPABILITIES, "process"
    )
    # A part is read only when something is required of it, so a component
    # whose own attribute named capabilities means something else keeps
    # working with every consumer that requires nothing of it.
    has_network, network_why = (
        ((), "")
        if network is None or not needs_network
        else _declared(network, "forward", NETWORK_CAPABILITIES, "network")
    )
    has_process, process_why = (
        _declared(process, "corrupt", PROCESS_CAPABILITIES, "process")
        if needs_process
        else ((), "")
    )
    missing = [c for c in needs_network if c not in has_network]
    if missing:
        if network is None:
            raise IncompatibleComponentsError(
                f"{name} requires a network with {', '.join(missing)} "
                "(requires_network), but the model has no network"
            )
        declared = ", ".join(has_network) if has_network else "none"
        raise IncompatibleComponentsError(
            f"{name} requires a network with {', '.join(missing)} "
            f"(requires_network), but {type(network).__name__} declares "
            f"{declared} in its capabilities. {network_why}".rstrip()
        )
    missing = [c for c in needs_process if c not in has_process]
    if missing:
        declared = ", ".join(has_process) if has_process else "none"
        raise IncompatibleComponentsError(
            f"{name} requires a process with {', '.join(missing)} "
            f"(requires_process), but {type(process).__name__} declares "
            f"{declared} in its capabilities. {process_why}".rstrip()
        )


def requires_structure(model: object) -> bool:
    """Whether the model's current objective requires an attention structure
    of the network (declares ``"attention_structure"`` in
    ``requires_network``): the objective reads the network's predictions
    under the structure it builds. False for a model without an
    ``objective`` attribute.

    Raises:
        TypeError: If the objective's ``requires_network`` is not a tuple of
            strings.
        ValueError: If it names an unknown capability.
    """
    objective = getattr(model, "objective", None)
    if objective is None:
        return False
    required = _capabilities(
        objective, "requires_network", NETWORK_CAPABILITIES, "network"
    )
    return "attention_structure" in required


def check_required_structure(consumer: object, model: object) -> None:
    """Refuse a consumer that predicts without an attention structure for a
    model whose current objective requires one.

    An objective that declares ``"attention_structure"`` in
    ``requires_network`` (``BlockDiffusionObjective``, and any user objective
    that does) builds states that carry a structure and reads the network's
    predictions under it, so those are the model's predictions only under
    such a structure. A consumer that predicts on states without one (the
    masked-diffusion likelihood bound, the built-in samplers) would compute
    from other predictions, so it is refused. A
    consumer that declares ``"attention_structure"`` in its own
    ``requires_network`` builds the structure itself and is accepted. A
    model without an ``objective`` attribute, or whose objective requires no
    structure, is accepted.

    What is inspected is the model's current objective
    (:func:`requires_structure`), the declaration of how its predictions are to
    be read, not how its weights were trained: after
    ``method.swap(objective=...)`` the check follows the new objective, whether
    or not it matches the training.

    Args:
        consumer: The component that would predict (its ``requires_network``
            is read), or a description of a consumer that declares nothing,
            such as ``"the masked-diffusion likelihood bound"``.
        model: The model, whose ``objective`` is read.

    Raises:
        IncompatibleComponentsError: If the objective requires a structure
            and the consumer does not.
        TypeError: If a ``requires_network`` is not a tuple of strings.
        ValueError: If it names an unknown capability.
    """
    if not requires_structure(model):
        return
    objective = getattr(model, "objective", None)
    if isinstance(consumer, str):
        name, kind = consumer, "consumer"
    else:
        builds = _capabilities(
            consumer, "requires_network", NETWORK_CAPABILITIES, "network"
        )
        if "attention_structure" in builds:
            return
        name, kind = type(consumer).__name__, "component"
    reader = type(objective).__name__
    raise IncompatibleComponentsError(
        f"the model's objective {reader} requires an attention structure (its "
        "requires_network names 'attention_structure'): it reads the network's "
        f"predictions under the structure it builds. {name} predicts on states "
        "without one, and would compute from other predictions. Use a "
        f"{kind} that builds the structure (one that declares "
        "'attention_structure' in requires_network), or swap the objective if "
        "the network's predictions are meant to be read without a structure"
    )
