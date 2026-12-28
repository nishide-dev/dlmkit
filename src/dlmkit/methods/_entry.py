"""How an entry that samples takes a model (private): it binds the model to the
method it is given, or to the default its class declares.

A class declares its default with a method ``default_method(self)`` that builds
a :class:`~dlmkit.methods.DiffusionMethod`. Nothing else is read to choose one:
not the configuration's name, not the checkpoint. A class that declares none is
refused.
"""

from typing import Any

from torch import nn

from dlmkit.methods.method import (
    BoundMethod,
    DiffusionMethod,
    holds_bound_method,
    unwrapped,
)
from dlmkit.protocols import _effective_declaration

_SAMPLING_MODEL = ("process", "parameterization", "representation", "predict")
"""The members of :class:`~dlmkit.samplers.SamplingModel`."""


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

    Raises:
        TypeError: If the class declares no default, or its declaration
            returns something else than a method.
    """
    network = unwrapped(model)
    name = type(network).__name__
    declaration, why = _effective_declaration(network, "forward", "default_method")
    if declaration is None or declaration == ():
        raise TypeError(
            f"{entry} needs method=...: {name} has no default method, and none is "
            "guessed from the configuration or the checkpoint. Pass the method "
            f"the model was trained with: {entry}(model, method=method). {why}".rstrip()
        )
    build: Any = declaration
    if hasattr(build, "__get__"):  # a function, a classmethod or a staticmethod
        build = build.__get__(network, type(network))
    method = build()
    if not isinstance(method, DiffusionMethod):
        raise TypeError(
            f"{name}.default_method() must return a DiffusionMethod, got "
            f"{type(method).__name__}"
        )
    return method


def bind_for(
    model: nn.Module, method: DiffusionMethod | None, *, entry: str
) -> BoundMethod:
    """``method.bind(model)`` for the entry named ``entry``, with the default
    of the model's class when ``method`` is ``None``.

    Raises:
        TypeError: If ``model`` is already bound, or is a sampling model made
            by hand (the message names ``<entry>_bound``, which takes these);
            if it is not an ``nn.Module``; if ``method`` is not a
            ``DiffusionMethod``; or as :func:`default_method_of`.
        IncompatibleComponentsError: As
            :meth:`~dlmkit.methods.DiffusionMethod.bind`.
    """
    if isinstance(model, nn.Module) and holds_bound_method(model):
        raise TypeError(
            f"{entry} takes the model, not a model bound to a method: call "
            f"{entry}(model, method=method), or give the bound object to "
            f"{entry}_bound"
        )
    if not isinstance(model, nn.Module) or all(
        hasattr(model, name) for name in _SAMPLING_MODEL
    ):
        raise TypeError(
            f"{entry} takes the model as an nn.Module, got {type(model).__name__}; "
            f"an object with {', '.join(_SAMPLING_MODEL)} of its own goes to "
            f"{entry}_bound"
        )
    if method is None:
        method = default_method_of(model, entry=entry)
    elif not isinstance(method, DiffusionMethod):
        raise TypeError(
            f"method must be a DiffusionMethod, got {type(method).__name__}"
        )
    return method.bind(model)
