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
from dlmkit.samplers.base import SAMPLING_MODEL, has_sampling_members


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

    ``entry`` names the entry in the error. Without a declaration, a module
    with the four members of a :class:`~dlmkit.samplers.SamplingModel` is
    taken for one made by hand, and the error names ``<entry>_bound`` too.

    Raises:
        TypeError: If the class declares no default, or its declaration
            returns something else than a method.
    """
    network = unwrapped(model)
    name = type(network).__name__
    declaration, why = _effective_declaration(network, "forward", "default_method")
    if declaration is None or declaration == ():
        if has_sampling_members(model):
            why = (
                f"{why} An object with {', '.join(SAMPLING_MODEL)} of its own goes "
                f"to {entry}_bound"
            )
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


def check_model(model: object, *, entry: str) -> None:
    """Refuse, for the entry named ``entry``, what is not a model to bind: an
    object already bound to a method, and one that is not an ``nn.Module``.

    Raises:
        TypeError: With the name ``<entry>_bound``, which takes these.
    """
    if isinstance(model, nn.Module) and holds_bound_method(model):
        raise TypeError(
            f"{entry} takes the model, not a model bound to a method: call "
            f"{entry}(model, method=method), or give the bound object to "
            f"{entry}_bound"
        )
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"{entry} takes the model as an nn.Module, got {type(model).__name__}; "
            f"an object with {', '.join(SAMPLING_MODEL)} of its own goes to "
            f"{entry}_bound"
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
    hand, and the error names ``<entry>_bound``.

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
