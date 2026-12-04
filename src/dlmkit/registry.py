"""The component registry: components to and from plain configuration dicts.

The format
----------

A component (a process, a schedule, a time distribution, a parameterization,
an objective) is written to a configuration as ``{"type": <registered name>,
**constructor arguments}``. The rules are recursive and unambiguous:

- A mapping with a ``"type"`` key is always a component configuration, at any
  depth. A plain mapping argument may therefore not have a ``"type"`` key:
  writing one raises ``ComponentConfigError``, and so does registering a class
  whose default argument contains one.
- A component may appear as an argument, or inside the lists, tuples and
  plain mappings of an argument, at any depth; it is written as a nested
  configuration and rebuilt from it.
- Every other value must be JSON: ``None``, ``bool``, ``int``, a finite
  ``float``, ``str``, a list, or a mapping with ``str`` keys. Anything else
  (a tensor, an infinite or NaN float, bytes) is refused both when a
  configuration is written and when it is read.
- Sequences (lists and tuples) are written as lists and rebuilt as lists.

The configurations are plain dicts, so they can be stored in any
configuration file, a ``PretrainedConfig`` included.

What a component author guarantees
----------------------------------

:func:`to_config` reads the arguments back from attributes: for each
parameter of the constructor it writes the attribute of the same name. A
registered class must therefore keep, under each parameter's name, a value
from which the constructor rebuilds the same behaviour: the argument as given,
or a normalised form that the constructor accepts again with the same meaning
(an ``int`` for an integer-like value, the default component for ``None``).
What is written is the component as it is now, defaults filled in, so a
later change of a library default does not change a saved component. The
constructor's parameters must all be nameable by keyword: positional-only
parameters, ``*args`` and ``**kwargs`` are refused at registration, and so is
a parameter named ``type``.

Names
-----

The built-in components register themselves when their subpackages are
imported. Their names are known in advance (a static table), so they are
reserved from the start: registering another class under a built-in name fails
whether or not the built-ins have been imported, and :func:`from_config`
imports the subpackage of a built-in name on first use. A component defined
elsewhere is known once the module that registers it has been imported.
Registration and resolution hold a lock; the import of a built-in subpackage
runs outside it, so that the registrations made by that import can take it.

This module imports neither torch nor any other dlmkit module at import time.
"""

import importlib
import inspect
import math
import threading
from collections.abc import Callable, Mapping
from typing import Self, TypeGuard, TypeVar

__all__ = [
    "Component",
    "ComponentConfigError",
    "JSONValue",
    "from_config",
    "register",
    "registered",
    "to_config",
]

JSONValue = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
"""A value that a configuration may hold."""

_T = TypeVar("_T", bound=type)

_LOCK = threading.RLock()
_BY_NAME: dict[str, type] = {}
_BY_CLASS: dict[type, str] = {}

_BUILTIN_NAMES = {
    "log_linear": "dlmkit.schedules",
    "cosine_gaussian": "dlmkit.schedules",
    "linear_gaussian": "dlmkit.schedules",
    "uniform_time": "dlmkit.schedules",
    "logit_normal_time": "dlmkit.schedules",
    "discrete_time": "dlmkit.schedules",
    "linear_time_grid": "dlmkit.schedules",
    "masked": "dlmkit.processes",
    "uniform": "dlmkit.processes",
    "gaussian": "dlmkit.processes",
    "subs": "dlmkit.parameterizations",
    "softmax": "dlmkit.parameterizations",
    "log_score": "dlmkit.parameterizations",
    "x0": "dlmkit.parameterizations",
    "velocity": "dlmkit.parameterizations",
    "mdlm": "dlmkit.objectives",
    "d3pm": "dlmkit.objectives",
    "score_entropy": "dlmkit.objectives",
    "gaussian_x0": "dlmkit.objectives",
    "elf": "dlmkit.objectives",
    "masked_ancestral": "dlmkit.samplers",
    "confidence_unmasking": "dlmkit.samplers",
    "interpolating_ancestral": "dlmkit.samplers",
    "analytic_score": "dlmkit.samplers",
    "gaussian_ancestral": "dlmkit.samplers",
    "gaussian_ode": "dlmkit.samplers",
    "elf_sampler": "dlmkit.samplers",
    "llada_sampler": "dlmkit.samplers",
    "dream_sampler": "dlmkit.samplers",
}
"""The built-in names, each with the subpackage whose import registers it."""


class ComponentConfigError(ValueError):
    """A component cannot be written to, or built from, a configuration."""


def register(name: str) -> Callable[[_T], _T]:
    """Register a component class under ``name``; use as a class decorator.

    The class must keep each constructor argument as an attribute of the same
    name, from which the constructor rebuilds the same behaviour (see the
    module). Registering the same class under the same name again does
    nothing.

    Raises:
        TypeError: If ``name`` is not a non-empty string; or the constructor
            takes a positional-only parameter, ``*args``, ``**kwargs`` or a
            parameter named ``type``; or a default argument contains a mapping
            with a ``"type"`` key.
        ValueError: If ``name`` is a built-in name (for a class outside its
            subpackage) or registered for another class, or the class is
            registered under another name.
    """
    if not isinstance(name, str) or not name:
        raise TypeError(f"a component name must be a non-empty str, got {name!r}")

    def apply(cls: _T) -> _T:
        _check_constructor(cls)
        package = _BUILTIN_NAMES.get(name)
        if package is not None and not cls.__module__.startswith(package + "."):
            raise ValueError(
                f"the component name {name!r} is reserved for a built-in "
                f"component of {package}; register {_qualified(cls)} under "
                "another name"
            )
        with _LOCK:
            if _BY_NAME.get(name) is cls:
                return cls
            if name in _BY_NAME:
                raise ValueError(
                    f"the component name {name!r} is already registered for "
                    f"{_qualified(_BY_NAME[name])}"
                )
            if cls in _BY_CLASS:
                raise ValueError(
                    f"{_qualified(cls)} is already registered as {_BY_CLASS[cls]!r}"
                )
            _BY_NAME[name] = cls
            _BY_CLASS[cls] = name
        return cls

    return apply


def registered() -> dict[str, type]:
    """The registered names and their classes, the built-in ones included."""
    for package in sorted(set(_BUILTIN_NAMES.values())):
        importlib.import_module(package)
    with _LOCK:
        return dict(_BY_NAME)


def to_config(component: object) -> dict[str, JSONValue]:
    """The configuration of a registered component: ``{"type": ..., **args}``.

    Raises:
        ComponentConfigError: If the component's class (exactly; a subclass of
            a registered class is not covered) is not registered, an argument
            is not kept as an attribute, or a value breaks the format (see the
            module).
    """
    return _to_config(component, path=type(component).__name__)


def from_config(config: Mapping[str, object]) -> object:
    """Build the component that ``config`` describes (nested ones included).

    Raises:
        ComponentConfigError: If ``config`` has no string ``type``, the type
            is not registered, an argument is unknown or missing, a value
            breaks the format (see the module), or the constructor rejects an
            argument (the constructor's error is chained as the cause).
    """
    return _from_config(config, path="config")


class Component:
    """The base of every registered kind of component.

    Adds :meth:`to_config` and :meth:`from_config` as methods, which call the
    module's functions; ``from_config`` called on a base class also checks
    the kind of what it builds (``GenerativeProcess.from_config`` returns a
    process or raises).
    """

    def to_config(self) -> dict[str, JSONValue]:
        """The configuration of this component (see :func:`to_config`)."""
        return to_config(self)

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Self:
        """Build a component from ``config`` and check that it is a ``cls``.

        Raises:
            ComponentConfigError: As :func:`from_config`, or if the component
                built is not an instance of ``cls``.
        """
        component = from_config(config)
        if not isinstance(component, cls):
            raise ComponentConfigError(
                f"the configuration of type {config.get('type')!r} builds a "
                f"{type(component).__name__}, not a {cls.__name__}"
            )
        return component


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


_ARGUMENTLESS_INITS = (
    # torch.nn.Module.__init__ takes *args and **kwargs only to reject them
    # with a message of its own; a module that does not define __init__ takes
    # no argument. Named rather than imported, so this module stays free of
    # torch.
    ("torch.nn.modules.module", "Module.__init__"),
)


def _parameters(cls: type) -> list[inspect.Parameter]:
    init = cls.__init__
    where = (getattr(init, "__module__", None), getattr(init, "__qualname__", None))
    if init is object.__init__ or where in _ARGUMENTLESS_INITS:
        return []
    # The signature of the class, which omits `self`.
    return list(inspect.signature(cls).parameters.values())


def _check_constructor(cls: type) -> None:
    for parameter in _parameters(cls):
        where = f"{_qualified(cls)} cannot be registered: its constructor"
        if parameter.kind is parameter.VAR_POSITIONAL:
            raise TypeError(
                f"{where} takes *{parameter.name}, which a configuration cannot name"
            )
        if parameter.kind is parameter.VAR_KEYWORD:
            raise TypeError(
                f"{where} takes **{parameter.name}, whose arguments the "
                "component cannot report back"
            )
        if parameter.kind is parameter.POSITIONAL_ONLY:
            raise TypeError(
                f"{where} takes the positional-only parameter {parameter.name!r}; "
                "a configuration passes every argument by keyword"
            )
        if parameter.name == "type":
            raise TypeError(
                f"{where} takes a parameter named 'type', which a configuration "
                "uses for the registered name"
            )
        if parameter.default is not parameter.empty and _has_type_mapping(
            parameter.default
        ):
            raise TypeError(
                f"{where} has a default for {parameter.name!r} that contains a "
                "mapping with a 'type' key, which a configuration would read as "
                "a component"
            )


def _has_type_mapping(value: object) -> bool:
    if isinstance(value, Mapping):
        return "type" in value or any(_has_type_mapping(v) for v in value.values())
    if isinstance(value, list | tuple):
        return any(_has_type_mapping(item) for item in value)
    return False


def _lookup(name: str) -> type | None:
    with _LOCK:
        cls = _BY_NAME.get(name)
    if cls is None and name in _BUILTIN_NAMES:
        # Outside the lock: the import registers the package's components,
        # and a thread that holds the import lock may be waiting for ours.
        importlib.import_module(_BUILTIN_NAMES[name])
        with _LOCK:
            cls = _BY_NAME.get(name)
    return cls


def _to_config(component: object, *, path: str) -> dict[str, JSONValue]:
    cls = type(component)
    with _LOCK:
        name = _BY_CLASS.get(cls)
    if name is None:
        raise ComponentConfigError(
            f"{path}: {_qualified(cls)} is not a registered component, so it "
            "cannot be written to a configuration; register it with "
            "dlmkit.registry.register(<name>)"
        )
    config: dict[str, JSONValue] = {"type": name}
    for parameter in _parameters(cls):
        if not hasattr(component, parameter.name):
            raise ComponentConfigError(
                f"{path}: {_qualified(cls)} keeps no attribute "
                f"{parameter.name!r}; a registered component keeps each "
                "constructor argument as an attribute of the same name"
            )
        config[parameter.name] = _to_json(
            getattr(component, parameter.name), path=f"{path}.{parameter.name}"
        )
    return config


def _leaf(value: object, *, path: str) -> TypeGuard[bool | int | float | str | None]:
    """Whether ``value`` is a JSON leaf; a non-finite float raises."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ComponentConfigError(
            f"{path}: a configuration's floats must be finite, got {value!r}"
        )
    return value is None or isinstance(value, bool | int | float | str)


def _to_json(value: object, *, path: str) -> JSONValue:
    if _leaf(value, path=path):
        return value
    if isinstance(value, list | tuple):
        return [_to_json(item, path=f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        if "type" in value:
            raise ComponentConfigError(
                f"{path}: a plain mapping argument may not have a 'type' key, "
                "since a mapping with 'type' is read as a component "
                "configuration"
            )
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ComponentConfigError(
                    f"{path}: a configuration's dict keys must be str, got {key!r}"
                )
            result[key] = _to_json(item, path=f"{path}[{key!r}]")
        return result
    with _LOCK:
        known = type(value) in _BY_CLASS
    if known:
        return _to_config(value, path=path)
    raise ComponentConfigError(
        f"{path}: a value of type {type(value).__name__} is neither a JSON value "
        "nor a registered component"
    )


def _from_config(config: object, *, path: str) -> object:
    if not isinstance(config, Mapping):
        raise ComponentConfigError(
            f"{path}: a component configuration must be a mapping, got "
            f"{type(config).__name__}"
        )
    name = config.get("type")
    if not isinstance(name, str):
        raise ComponentConfigError(
            f"{path}: a component configuration needs a str 'type', got {name!r}"
        )
    cls = _lookup(name)
    if cls is None:
        with _LOCK:
            known = sorted(set(_BY_NAME) | set(_BUILTIN_NAMES))
        raise ComponentConfigError(
            f"{path}: no component is registered as {name!r} (known: "
            f"{', '.join(known)}); import the module that registers it first"
        )
    parameters = {parameter.name: parameter for parameter in _parameters(cls)}
    arguments = {key: value for key, value in config.items() if key != "type"}
    unknown = sorted(set(arguments) - set(parameters), key=str)
    if unknown:
        raise ComponentConfigError(
            f"{path}: {name!r} takes no argument {', '.join(map(repr, unknown))} "
            f"(its arguments: {', '.join(parameters) or 'none'})"
        )
    missing = [
        key
        for key, parameter in parameters.items()
        if parameter.default is parameter.empty and key not in arguments
    ]
    if missing:
        raise ComponentConfigError(
            f"{path}: {name!r} needs the argument(s) {', '.join(map(repr, missing))}"
        )
    built = {
        key: _build_value(value, path=f"{path}.{key}")
        for key, value in arguments.items()
    }
    try:
        return cls(**built)
    except (TypeError, ValueError) as error:
        raise ComponentConfigError(
            f"{path}: {name!r} rejected its arguments: {error}"
        ) from error


def _build_value(value: object, *, path: str) -> object:
    if _leaf(value, path=path):
        return value
    if isinstance(value, Mapping):
        if "type" in value:
            return _from_config(value, path=path)
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ComponentConfigError(
                    f"{path}: a configuration's dict keys must be str, got {key!r}"
                )
            result[key] = _build_value(item, path=f"{path}[{key!r}]")
        return result
    if isinstance(value, list | tuple):
        return [_build_value(item, path=f"{path}[{i}]") for i, item in enumerate(value)]
    raise ComponentConfigError(
        f"{path}: a value of type {type(value).__name__} is not a JSON value"
    )
