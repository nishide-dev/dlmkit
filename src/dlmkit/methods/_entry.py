"""How an entry that samples or evaluates takes a model (private): it binds the
model to the method it is given, or to the default its class declares, and an
entry that generates with a sampler left out takes the class's default too.

A class declares its defaults with the methods ``default_method(self)``, which
builds a :class:`~dlmkit.methods.DiffusionMethod`, and ``default_sampler(self)``,
which builds a sampler. Nothing else is read to choose one: not the
configuration's name, not the checkpoint. A class that declares none is refused.
"""

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from torch import nn

from dlmkit.methods.method import (
    BoundMethod,
    DiffusionMethod,
    holds_bound_method,
    unwrapped,
)
from dlmkit.protocols import _effective_declaration
from dlmkit.samplers.base import SAMPLING_MODEL, has_sampling_members

_LIKELIHOOD = "evaluate_bound with the task {}"

ENTRIES: dict[str, tuple[str, str | None]] = {
    "sample": ("model", "sample_bound"),
    "scheduler": ("model", "scheduler_bound"),
    "evaluate": ("model, task", "evaluate_bound"),
    "sweep_samplers": ("model, task, samplers", "evaluate_bound, once per setting"),
    "masked_diffusion_nelbo": (
        "model, input_ids",
        _LIKELIHOOD.format("MaskedLikelihoodBound"),
    ),
    "check_masked_bound": ("model", _LIKELIHOOD.format("MaskedLikelihoodBound")),
    "score_entropy_nelbo": (
        "model, input_ids",
        _LIKELIHOOD.format("ScoreEntropyLikelihoodBound"),
    ),
    "check_score_entropy_bound": (
        "model",
        _LIKELIHOOD.format("ScoreEntropyLikelihoodBound"),
    ),
    "discrete_time_nelbo": (
        "model, input_ids, sampler=sampler",
        _LIKELIHOOD.format("DiscreteTimeLikelihoodBound"),
    ),
    "check_discrete_time_bound": (
        "model, sampler=sampler",
        _LIKELIHOOD.format("DiscreteTimeLikelihoodBound"),
    ),
    "HarnessLM": ("model, tokenizer", None),
}
"""The entries that take the model, by name, for their error messages: the
arguments that a call has beside ``method=``, and what takes a bound object or
a :class:`~dlmkit.samplers.SamplingModel` made by hand instead (``None``:
nothing does)."""


def _declared(
    model: nn.Module, attribute: str
) -> tuple[Callable[..., Any] | None, str]:
    """The method ``attribute`` that the class of ``model``, inside its
    wrappers, declares for its own ``forward``, bound to that model, or
    ``None``, and then why there is none."""
    network = unwrapped(model)
    declaration, why = _effective_declaration(network, "forward", attribute)
    if declaration is None or declaration == ():
        return None, why
    build: Any = declaration
    if hasattr(build, "__get__"):  # a function, a classmethod or a staticmethod
        build = build.__get__(network, type(network))
    return build, why


def _built_method(build: Callable[..., Any], name: str) -> DiffusionMethod:
    """What the declaration of the class ``name`` builds, checked."""
    method = build()
    if not isinstance(method, DiffusionMethod):
        raise TypeError(
            f"{name}.default_method() must return a DiffusionMethod, got "
            f"{type(method).__name__}"
        )
    return method


def _built_sampler(
    build: Callable[..., Any], name: str, settings: Mapping[str, Any] | None = None
) -> Any:
    """As :func:`_built_method`, for the sampler with ``settings``."""
    sampler = build(**(settings or {}))
    if not callable(getattr(sampler, "sample_bound", None)):
        raise TypeError(
            f"{name}.default_sampler() must return a sampler (an object with "
            f"sample_bound), got {type(sampler).__name__}"
        )
    return sampler


def default_method_of(model: nn.Module, *, entry: str) -> DiffusionMethod:
    """The default method that the class of ``model``, inside its wrappers
    (:func:`~dlmkit.methods.method.unwrapped`), declares for its own
    ``forward``.

    The declaration follows the rule of ``capabilities``: it is made on the
    class, and a class that overrides ``forward`` after the declaring class
    must declare it again, so that a subclass that computes something else
    does not get its parent's default. A subclass that changes the
    computation without overriding ``forward`` is not noticed; it opts out
    with ``default_method = None``. A ``torch.compile`` wrapper is not removed,
    and its class declares none.

    ``entry`` names the entry in the error (:data:`ENTRIES`). Without a
    declaration, a module with the four members of a
    :class:`~dlmkit.samplers.SamplingModel` is taken for one made by hand, and
    the error names what takes these too.

    Raises:
        TypeError: If the class declares no default, or its declaration
            returns something else than a method.
    """
    name = type(unwrapped(model)).__name__
    arguments, extension = ENTRIES[entry]
    build, why = _declared(model, "default_method")
    if build is None:
        if extension is not None and has_sampling_members(model):
            why = (
                f"{why} An object with {', '.join(SAMPLING_MODEL)} of its own goes "
                f"to {extension}"
            )
        raise TypeError(
            f"{entry} needs method=...: {name} has no default method, and none is "
            "guessed from the configuration or the checkpoint. Pass the method "
            f"the model was trained with: {entry}({arguments}, method=method). "
            f"{why}".rstrip()
        )
    return _built_method(build, name)


def default_sampler_of(model: nn.Module, *, entry: str) -> Any:
    """The default sampler that the class of ``model`` declares, found by the
    rule of :func:`default_method_of` and built by ``default_sampler(self)``,
    called without arguments. A parameter without a default in that method is
    a setting that the model cannot tell: it is refused here, by name.

    The sampler is the class's whatever the method is. The sampler's own checks
    decide whether it can sample the model bound to another method.

    Raises:
        TypeError: If the class declares no default, or its declaration needs
            an argument or returns something without ``sample_bound``. What the
            declaration raises itself is passed on.
    """
    name = type(unwrapped(model)).__name__
    call = f"{entry}({ENTRIES[entry][0]}, sampler=sampler)"
    build, why = _declared(model, "default_sampler")
    if build is None:
        raise TypeError(
            f"{entry} needs sampler=... to generate: {name} has no default sampler, "
            "and none is guessed from the configuration or the checkpoint. Pass "
            f"it: {call}. {why}".rstrip()
        )
    needed = [
        parameter.name
        for parameter in inspect.signature(build).parameters.values()
        if parameter.default is parameter.empty
        and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    ]
    if needed:
        raise TypeError(
            f"{entry} needs sampler=... to generate: {name}.default_sampler needs "
            f"{', '.join(needed)}, which {entry} does not take. Build the sampler "
            f"and pass it: {call}"
        )
    return _built_sampler(build, name)


def defaults_for_generate(
    model: nn.Module, settings: Mapping[str, Any]
) -> tuple[DiffusionMethod, Any]:
    """The method and the sampler that ``model.generate`` runs: the defaults
    that the class declares, found by the rule of :func:`default_method_of`, so
    that a subclass that computes something else does not generate with its
    parent's. ``settings`` go to ``default_sampler`` by name.

    Raises:
        TypeError: If the class does not declare one of them, or a declaration
            returns something else. What a declaration raises itself is passed on.
    """
    name = type(unwrapped(model)).__name__
    found = []
    for attribute in ("default_method", "default_sampler"):
        build, why = _declared(model, attribute)
        if build is None:
            raise TypeError(
                "generate uses the default method and the default sampler of the "
                f"model's class, and {name} has no {attribute}. Pass the method the "
                "model was trained with to a sampler: "
                f"sampler.sample(model, method=method, ...). {why}".rstrip()
            )
        found.append(build)
    build_method, build_sampler = found
    return _built_method(build_method, name), _built_sampler(
        build_sampler, name, settings
    )


def check_model(model: object, *, entry: str) -> None:
    """Refuse, for the entry named ``entry``, what is not a model to bind: an
    object already bound to a method, and one that is not an ``nn.Module``.

    Raises:
        TypeError: With what takes these (:data:`ENTRIES`), if anything does.
    """
    arguments, extension = ENTRIES[entry]
    if isinstance(model, nn.Module) and holds_bound_method(model):
        instead = (
            "" if extension is None else f", or give the bound object to {extension}"
        )
        raise TypeError(
            f"{entry} takes the model, not a model bound to a method: call "
            f"{entry}({arguments}, method=method){instead}"
        )
    if not isinstance(model, nn.Module):
        instead = (
            ""
            if extension is None
            else f"; an object with {', '.join(SAMPLING_MODEL)} of its own goes to "
            f"{extension}"
        )
        raise TypeError(
            f"{entry} takes the model as an nn.Module, got "
            f"{type(model).__name__}{instead}"
        )


def bind_for(
    model: nn.Module, method: DiffusionMethod | None, *, entry: str
) -> BoundMethod:
    """``method.bind(model)`` for the entry named ``entry``, with the default
    of the model's class when ``method`` is ``None``.

    A method given is bound to any ``nn.Module`` that is not bound yet, also
    to one that happens to have the members of a
    :class:`~dlmkit.samplers.SamplingModel` (a ``predict`` of its own, say):
    the caller has said that it is a network, so it is called as one, as by
    ``method.bind(model)``, and its own ``predict`` is not used. Without a
    method and a default, such a module is taken for a sampling model made by
    hand, and the error names what takes these (:data:`ENTRIES`).

    Raises:
        TypeError: As :func:`check_model`; if ``method`` is not a
            ``DiffusionMethod``; or as :func:`default_method_of`.
        IncompatibleComponentsError: As
            :meth:`~dlmkit.methods.DiffusionMethod.bind`.
    """
    check_model(model, entry=entry)
    if method is None:
        method = default_method_of(model, entry=entry)
    elif not isinstance(method, DiffusionMethod):
        raise TypeError(
            f"method must be a DiffusionMethod, got {type(method).__name__}"
        )
    return method.bind(model)
