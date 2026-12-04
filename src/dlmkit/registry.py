"""The component registry: components to and from plain configuration dicts.

A component (a process, a schedule, a time distribution, a parameterization,
an objective) is written to a configuration as ``{"type": <registered name>,
**constructor arguments}``. The arguments are JSON values (``None``, ``bool``,
``int``, ``float``, ``str``, lists, dicts with string keys); an argument that
is itself a component is written as a nested configuration of the same form,
so a process holds its schedule's configuration. The dicts are plain, so they
can be stored in any configuration file, a ``PretrainedConfig`` included.

The rule that makes this work without a writer per class: a registered class
keeps each argument of its constructor as an attribute of the same name, and
:func:`to_config` reads the arguments back from those attributes. What it
writes is therefore the component as it is now, defaults filled in: an
argument given as ``None`` and replaced by a default component in the
constructor is written as that component.

This module imports neither torch nor any other dlmkit module at import
time. The built-in components register themselves when their subpackages are
imported; :func:`from_config` and :func:`registered` import those
subpackages first, so a built-in name is always known. A component defined
elsewhere is known once the module that registers it has been imported.
"""

import importlib
import inspect
from collections.abc import Callable, Mapping
from typing import Self, TypeVar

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

_BY_NAME: dict[str, type] = {}
_BY_CLASS: dict[type, str] = {}

_BUILTIN_PACKAGES = (
    "dlmkit.schedules",
    "dlmkit.processes",
    "dlmkit.parameterizations",
    "dlmkit.objectives",
)
"""The subpackages whose import registers the built-in components."""


class ComponentConfigError(ValueError):
    """A component cannot be written to, or built from, a configuration."""


def register(name: str) -> Callable[[_T], _T]:
    """Register a component class under ``name``; use as a class decorator.

    The class must keep each argument of its constructor as an attribute of
    the same name (see the module). Its constructor may not take ``*args`` or
    ``**kwargs``, nor an argument named ``type``, since the configuration
    names every argument and uses ``type`` for the registered name.

    Registering the same class under the same name again does nothing.

    Raises:
        TypeError: If ``name`` is not a non-empty string, or the constructor
            takes ``*args``, ``**kwargs`` or an argument named ``type``.
        ValueError: If ``name`` is registered for another class, or the class
            is registered under another name.
    """
    if not isinstance(name, str) or not name:
        raise TypeError(f"a component name must be a non-empty str, got {name!r}")

    def apply(cls: _T) -> _T:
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
        for parameter in _parameters(cls):
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                raise TypeError(
                    f"{_qualified(cls)} cannot be registered: its constructor takes "
                    f"*{parameter.name} or **{parameter.name}, which a configuration "
                    "cannot name"
                )
            if parameter.name == "type":
                raise TypeError(
                    f"{_qualified(cls)} cannot be registered: its constructor takes "
                    "an argument named 'type', which a configuration uses for the "
                    "registered name"
                )
        _BY_NAME[name] = cls
        _BY_CLASS[cls] = name
        return cls

    return apply


def registered() -> dict[str, type]:
    """The registered names and their classes, the built-in ones included."""
    _import_builtins()
    return dict(_BY_NAME)


def to_config(component: object) -> dict[str, JSONValue]:
    """The configuration of a registered component: ``{"type": ..., **args}``.

    Raises:
        ComponentConfigError: If the component's class (exactly; a subclass of
            a registered class is not covered) is not registered, an argument
            is not kept as an attribute, or an argument's value is neither a
            JSON value nor a registered component.
    """
    return _to_config(component, path=type(component).__name__)


def from_config(config: Mapping[str, object]) -> object:
    """Build the component that ``config`` describes (nested ones included).

    Raises:
        ComponentConfigError: If ``config`` has no string ``type``, the type
            is not registered, an argument is unknown or missing, or the
            constructor rejects an argument (the constructor's error is
            chained as the cause).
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
    ("builtins", "object.__init__"),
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


def _import_builtins() -> None:
    for package in _BUILTIN_PACKAGES:
        importlib.import_module(package)


def _to_config(component: object, *, path: str) -> dict[str, JSONValue]:
    cls = type(component)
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


def _to_json(value: object, *, path: str) -> JSONValue:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_to_json(item, path=f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, dict):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ComponentConfigError(
                    f"{path}: a configuration's dict keys must be str, got {key!r}"
                )
            result[key] = _to_json(item, path=f"{path}[{key!r}]")
        return result
    if type(value) in _BY_CLASS:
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
    if name not in _BY_NAME:
        _import_builtins()
    cls = _BY_NAME.get(name)
    if cls is None:
        raise ComponentConfigError(
            f"{path}: no component is registered as {name!r} (known: "
            f"{', '.join(sorted(_BY_NAME))}); import the module that registers "
            "it first"
        )
    parameters = {parameter.name: parameter for parameter in _parameters(cls)}
    arguments = {key: value for key, value in config.items() if key != "type"}
    unknown = sorted(set(arguments) - set(parameters))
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
    if isinstance(value, Mapping) and "type" in value:
        return _from_config(value, path=path)
    if isinstance(value, list):
        return [_build_value(item, path=f"{path}[{i}]") for i, item in enumerate(value)]
    return value
