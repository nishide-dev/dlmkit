"""The component registry: components to and from plain configuration dicts.

The format
----------

A component (a process, a schedule, a time distribution, a time grid, a
parameterization, an objective, a sampler) is written to a configuration as
``{"type": <registered name>, **constructor arguments}``. The rules are
recursive and unambiguous:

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
later change of a library default does not change a saved component. One
exception keeps configurations written before an argument existed unchanged:
a class may list, in a class attribute ``_config_omitted_defaults`` (a tuple
of names, read from the class itself, not from its bases), arguments added
later whose default keeps the earlier behaviour. Such an argument is left
out while it has its default (the same value of the same type), and a
configuration without it is read with that default; its default must
therefore never change, or every configuration that omits it would
silently change meaning. The names must be parameters whose default is
``None``, a ``bool``, an ``int`` or a ``str``. The
constructor's parameters must all be nameable by keyword: positional-only
parameters, ``*args`` and ``**kwargs`` are refused at registration, and so is
a parameter named ``type``.

Kinds and names
---------------

Every registered class is a component of one kind: a process, a noise
schedule, a time distribution, a time grid, a parameterization, an objective,
a sampler. The kind is derived from the class: it is the class's base that
subclasses :class:`Component` directly (``GenerativeProcess``,
``InterpolatingSchedule``, ``GaussianSchedule``, ``TimeSampler``,
``TimeGrid``, ``Parameterization``, ``Objective``, ``Sampler``; a user's
class that subclasses ``Component`` directly starts a kind of its own). A
subclass at any depth belongs to the kind of its base. A class with no such
base, or with two, cannot be registered.

Names are unique within a kind, not across kinds: the objective ``elf`` and
the sampler ``elf`` are two names. The configuration does not record the
kind (``{"type": name, ...}``), since the position of a configuration
decides it: :meth:`Component.from_config` called on a kind's base looks the
name up in that kind, and so does :func:`from_config` given ``kind``. A
configuration nested in an argument is looked up in the kinds that the
constructor's annotation of that argument names (a component class, or a
union of them, ``None`` aside): a name of another kind is refused, and a name
that several of those kinds have is refused as ambiguous. Where no kind is
known (top level without ``kind``, or an argument whose annotation is
missing, cannot be resolved or names no kind of component, such as ``Any``),
a name is looked up in every kind: a name that one kind has is built (its
constructor decides whether it fits), and a name that several kinds have is
refused. The retired built-in names (see ``_RENAMED``) cannot be registered
again in their kind, so a saved configuration that holds one always stops
with an error that names the current name.

The built-in components register themselves when their subpackages are
imported. Their names are known in advance (a static table of kind and
name), so they are reserved from the start: registering another class of the
same kind under a built-in name fails whether or not the built-ins have been
imported, and :func:`from_config` imports the subpackage of a built-in name
on first use. A component defined elsewhere is known once the module that
registers it has been imported.

A new definition of a registered class (another class with the same
``__module__`` and ``__qualname__``, as re-running a notebook cell, reloading a
module with ``importlib.reload`` or calling again a function that defines a
class makes) replaces the registration: the name then builds the new class, and
the old class is no longer registered, so :func:`to_config` refuses its
components (a configuration written from one would be read back as the new
class, which may take other arguments). Build the component again from the
current class (and pass it to ``method.swap(...)`` if a method holds the old
one). A function that defines and registers a class makes a redefinition each
time it is called, so an instance from an earlier call is refused in the same
way. Any other class that claims a taken name is refused. Registration and
resolution hold a lock; the lock protects the registry's tables, not a check
followed by a write, so do not register components while another thread writes a
configuration. The import of a built-in subpackage runs outside the lock, so
that the registrations made by that import can take it.

This module imports neither torch nor any other dlmkit module at import time.
"""

import importlib
import inspect
import math
import sys
import threading
import types
import typing
from collections.abc import Callable, Mapping
from typing import Self, TypeGuard, TypeVar, Union

from dlmkit.exceptions import ComponentConfigError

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

_SHARING_HINT = (
    "share the model together with that module (see 'Share a model that holds "
    "your components' in the guide 'Try a new method from training')"
)
"""The end of the errors for a name that the loading process does not know:
the other way to make it known than importing the module."""
_BY_KIND: dict[type, dict[str, type]] = {}
_BY_CLASS: dict[type, str] = {}

# The kinds of the built-in components, by qualified name, so that this
# module names them without importing them (and torch).
_PROCESS = "dlmkit.processes.base.GenerativeProcess"
_INTERPOLATING_SCHEDULE = "dlmkit.schedules.interpolating.InterpolatingSchedule"
_GAUSSIAN_SCHEDULE = "dlmkit.schedules.gaussian.GaussianSchedule"
_TIME_SAMPLER = "dlmkit.schedules.time_samplers.TimeSampler"
_TIME_GRID = "dlmkit.schedules.time_grids.TimeGrid"
_PARAMETERIZATION = "dlmkit.parameterizations.base.Parameterization"
_OBJECTIVE = "dlmkit.objectives.base.Objective"
_SAMPLER = "dlmkit.samplers.base.Sampler"

_BUILTIN_NAMES = {
    (_INTERPOLATING_SCHEDULE, "log_linear"): "dlmkit.schedules",
    (_GAUSSIAN_SCHEDULE, "cosine_gaussian"): "dlmkit.schedules",
    (_GAUSSIAN_SCHEDULE, "linear_gaussian"): "dlmkit.schedules",
    (_TIME_SAMPLER, "uniform"): "dlmkit.schedules",
    (_TIME_SAMPLER, "logit_normal"): "dlmkit.schedules",
    (_TIME_SAMPLER, "logit_normal_mixture"): "dlmkit.schedules",
    (_TIME_SAMPLER, "discrete"): "dlmkit.schedules",
    (_TIME_SAMPLER, "clipped_uniform"): "dlmkit.schedules",
    (_TIME_GRID, "linear_time_grid"): "dlmkit.schedules",
    (_PROCESS, "masked"): "dlmkit.processes",
    (_PROCESS, "uniform"): "dlmkit.processes",
    (_PROCESS, "gaussian"): "dlmkit.processes",
    (_PARAMETERIZATION, "subs"): "dlmkit.parameterizations",
    (_PARAMETERIZATION, "softmax"): "dlmkit.parameterizations",
    (_PARAMETERIZATION, "log_score"): "dlmkit.parameterizations",
    (_PARAMETERIZATION, "plug_in"): "dlmkit.parameterizations",
    (_PARAMETERIZATION, "x0"): "dlmkit.parameterizations",
    (_PARAMETERIZATION, "velocity"): "dlmkit.parameterizations",
    (_OBJECTIVE, "mdlm"): "dlmkit.objectives",
    (_OBJECTIVE, "d3pm"): "dlmkit.objectives",
    (_OBJECTIVE, "score_entropy"): "dlmkit.objectives",
    (_OBJECTIVE, "gaussian_x0"): "dlmkit.objectives",
    (_OBJECTIVE, "gaussian_cross_entropy"): "dlmkit.objectives",
    (_OBJECTIVE, "elf"): "dlmkit.objectives",
    (_OBJECTIVE, "block_diffusion"): "dlmkit.objectives",
    (_OBJECTIVE, "inference_only"): "dlmkit.objectives",
    (_SAMPLER, "masked_ancestral"): "dlmkit.samplers",
    (_SAMPLER, "confidence_unmasking"): "dlmkit.samplers",
    (_SAMPLER, "interpolating_ancestral"): "dlmkit.samplers",
    (_SAMPLER, "analytic_score"): "dlmkit.samplers",
    (_SAMPLER, "gaussian_ancestral"): "dlmkit.samplers",
    (_SAMPLER, "gaussian_ode"): "dlmkit.samplers",
    (_SAMPLER, "elf"): "dlmkit.samplers",
    (_SAMPLER, "flung"): "dlmkit.samplers",
    (_SAMPLER, "flung_block"): "dlmkit.samplers",
    (_SAMPLER, "llada"): "dlmkit.samplers",
    (_SAMPLER, "dream"): "dlmkit.samplers",
    (_SAMPLER, "block_diffusion"): "dlmkit.samplers",
    (_SAMPLER, "nemotron_diffusion"): "dlmkit.samplers",
    (_SAMPLER, "nemotron_sigma"): "dlmkit.samplers",
    (_SAMPLER, "diffusion_gemma"): "dlmkit.samplers",
    (_SAMPLER, "remdm"): "dlmkit.samplers",
}
"""The built-in names, by kind, each with the subpackage whose import
registers it."""

_RENAMED = {
    (_SAMPLER, "elf_sampler"): "elf",
    (_SAMPLER, "llada_sampler"): "llada",
    (_SAMPLER, "dream_sampler"): "dream",
    (_TIME_SAMPLER, "uniform_time"): "uniform",
    (_TIME_SAMPLER, "logit_normal_time"): "logit_normal",
    (_TIME_SAMPLER, "discrete_time"): "discrete",
}
"""Built-in names that were renamed, by kind, with the current name. They are
not accepted and cannot be registered again within their kind; the error
names the current one. They carried a suffix of their kind while all kinds
shared one set of names: the samplers to keep apart the sampler and the
objective of the same method, the time samplers to keep apart the time
sampler ``uniform`` and the process ``uniform``."""


def register(name: str) -> Callable[[_T], _T]:
    """Register a component class under ``name`` in its kind; use as a class
    decorator.

    The kind is the class's base that subclasses :class:`Component` directly
    (see the module). The class must keep each constructor argument as an
    attribute of the same name, from which the constructor rebuilds the same
    behaviour. Registering the same class under the same name again does
    nothing. A new definition of the class registered under ``name``
    (another class with the same ``__module__`` and ``__qualname__``)
    replaces it, and the old class is no longer registered (see the module).

    Raises:
        TypeError: If ``name`` is not a non-empty string; or the class is not
            a subclass of :class:`Component`, or of two kinds; or the
            constructor takes a positional-only parameter, ``*args``,
            ``**kwargs`` or a parameter named ``type``; or a default argument
            contains a mapping with a ``"type"`` key; or the class's
            ``_config_omitted_defaults`` is not a tuple of names of parameters
            whose default is ``None``, a ``bool``, an ``int`` or a ``str``.
        ValueError: If ``name`` is a built-in name of the class's kind (for a
            class outside its subpackage) or registered in that kind for
            another class that this one does not redefine, or the class is
            registered under another name.
    """
    if not isinstance(name, str) or not name:
        raise TypeError(f"a component name must be a non-empty str, got {name!r}")

    def apply(cls: _T) -> _T:
        kind = _kind_of(cls)
        _check_constructor(cls)
        renamed = _RENAMED.get((_qualified(kind), name))
        if renamed is not None:
            raise ValueError(
                f"the {kind.__name__} name {name!r} was renamed {renamed!r} and is "
                "retired, so that a saved configuration that holds it stops with "
                f"that message; register {_qualified(cls)} under another name"
            )
        package = _BUILTIN_NAMES.get((_qualified(kind), name))
        if package is not None and not cls.__module__.startswith(package + "."):
            raise ValueError(
                f"the {kind.__name__} name {name!r} is reserved for a built-in "
                f"component of {package}; register {_qualified(cls)} under "
                "another name"
            )
        with _LOCK:
            names = _BY_KIND.setdefault(kind, {})
            current = names.get(name)
            if current is cls:
                return cls
            if current is not None and not _is_redefinition(current, cls):
                raise ValueError(
                    f"the {kind.__name__} name {name!r} is already registered "
                    f"for {_qualified(current)}"
                )
            if cls in _BY_CLASS:
                raise ValueError(
                    f"{_qualified(cls)} is already registered as {_BY_CLASS[cls]!r}"
                )
            if current is not None:
                del _BY_CLASS[current]
            names[name] = cls
            _BY_CLASS[cls] = name
        return cls

    return apply


def registered() -> dict[type, dict[str, type]]:
    """The registered names and their classes, by kind (the kind's base
    class: ``registered()[Sampler]["elf"]``), the built-in ones included."""
    for package in sorted(set(_BUILTIN_NAMES.values())):
        importlib.import_module(package)
    with _LOCK:
        return {kind: dict(names) for kind, names in _BY_KIND.items()}


def to_config(component: object) -> dict[str, JSONValue]:
    """The configuration of a registered component: ``{"type": ..., **args}``.

    Raises:
        ComponentConfigError: If the component's class (exactly; a subclass of
            a registered class is not covered) is not registered (or was
            replaced by a new definition), an argument
            is not kept as an attribute, or a value breaks the format (see the
            module).
    """
    return _to_config(component, path=type(component).__name__)


def from_config(config: Mapping[str, object], *, kind: type | None = None) -> object:
    """Build the component that ``config`` describes (nested ones included).

    Args:
        config: ``{"type": <registered name>, **arguments}``.
        kind: The kind to look the name up in (a kind's base class, such as
            ``Sampler``, or any subclass of it). Without it the name is looked
            up in every kind, and a name that several kinds have is refused.

    Raises:
        ComponentConfigError: If ``config`` has no string ``type``, the type
            is not registered (in ``kind``) or is registered in several kinds
            and no kind is given, an argument is unknown or missing, a value
            breaks the format (see the module), or the constructor rejects an
            argument (the constructor's error is chained as the cause).
        TypeError: If ``kind`` is not a kind of component or a subclass of
            one.
    """
    kinds = None if kind is None else (_kind_of(kind),)
    return _from_config(config, path="config", kinds=kinds)


class Component:
    """The base of every registered kind of component.

    A class that subclasses ``Component`` directly is a kind of component;
    its subclasses are components of that kind (see the module). Adds
    :meth:`to_config` and :meth:`from_config` as methods, which call the
    module's functions; ``from_config`` called on a kind (or a subclass)
    looks the name up in that kind and checks the class of what it builds
    (``GenerativeProcess.from_config`` returns a process or raises).
    """

    def to_config(self) -> dict[str, JSONValue]:
        """The configuration of this component (see :func:`to_config`)."""
        return to_config(self)

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Self:
        """Build a component from ``config`` and check that it is a ``cls``.

        Raises:
            ComponentConfigError: As :func:`from_config` given the kind of
                ``cls``, or if the component built is not an instance of
                ``cls``.
        """
        component = from_config(config, kind=None if cls is Component else cls)
        if not isinstance(component, cls):
            if _is_redefinition(type(component), cls):
                raise ComponentConfigError(
                    f"{_qualified(cls)} was redefined, and the configuration of "
                    f"type {config.get('type')!r} builds the new definition; call "
                    "from_config on the current class"
                )
            raise ComponentConfigError(
                f"the configuration of type {config.get('type')!r} builds a "
                f"{type(component).__name__}, not a {cls.__name__}"
            )
        return component


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _is_redefinition(registered_class: type, cls: type) -> bool:
    """Whether ``cls`` is a new definition of ``registered_class``: another
    class with the same module and the same qualified name (compared as a
    pair, so ``pkg.sub`` + ``C`` is not ``pkg`` + ``sub.C``). Shared with the
    task registry."""
    return cls is not registered_class and (cls.__module__, cls.__qualname__) == (
        registered_class.__module__,
        registered_class.__qualname__,
    )


def _redefined_as(cls: type) -> str | None:
    """The name under which a redefinition of ``cls`` replaced it, or None
    when ``cls`` was not replaced by a redefinition."""
    try:
        kind = _kind_of(cls)
    except TypeError:
        return None
    with _LOCK:
        for name, registered_class in _BY_KIND.get(kind, {}).items():
            if _is_redefinition(registered_class, cls):
                return name
    return None


def _replaced_error(cls: type, name: str, *, path: str) -> ComponentConfigError:
    return ComponentConfigError(
        f"{path}: {_qualified(cls)} was redefined and the name {name!r} now "
        "builds the new definition, so a component of the old class is not "
        "written to a configuration (it would be read back as the new class); "
        "build the component again from the current class and pass it to "
        "method.swap(...), or rebuild the method"
    )


_ARGUMENTLESS_INITS = (
    # A class whose __init__ is one of these takes no argument, though the
    # function's own signature is variadic (torch.nn.Module.__init__ takes
    # *args and **kwargs only to reject them with a message of its own). Named
    # rather than imported, so this module stays free of torch. The class that
    # defines __init__ is named, not the function: torch puts another function
    # in nn.Module.__init__ when a compiled module is first called.
    ("builtins", "object"),
    ("torch.nn.modules.module", "Module"),
)


def _parameters(cls: type) -> list[inspect.Parameter]:
    definer = next(base for base in cls.__mro__ if "__init__" in vars(base))
    if (definer.__module__, definer.__qualname__) in _ARGUMENTLESS_INITS:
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
    _check_omitted_defaults(cls)


def _omitted_defaults(cls: type) -> tuple[str, ...]:
    """The arguments that ``cls`` itself (not a base) leaves out of its
    configuration while they have their default."""
    return cls.__dict__.get("_config_omitted_defaults", ())


def _check_omitted_defaults(cls: type) -> None:
    names = _omitted_defaults(cls)
    where = f"{_qualified(cls)} cannot be registered: _config_omitted_defaults"
    if not isinstance(names, tuple) or not all(isinstance(n, str) for n in names):
        raise TypeError(f"{where} must be a tuple of argument names, got {names!r}")
    parameters = {parameter.name: parameter for parameter in _parameters(cls)}
    for name in names:
        parameter = parameters.get(name)
        if parameter is None:
            raise TypeError(f"{where} names {name!r}, which is not a parameter")
        if parameter.default is parameter.empty:
            raise TypeError(f"{where} names {name!r}, which has no default")
        if not (parameter.default is None or type(parameter.default) in _PLAIN):
            raise TypeError(
                f"{where} names {name!r}, whose default {parameter.default!r} is "
                "not None, a bool, an int or a str"
            )


# The types of the defaults that an omitted argument may have (compared with
# their type, so that False is not taken for 0).
_PLAIN = (bool, int, str)


def _has_type_mapping(value: object) -> bool:
    if isinstance(value, Mapping):
        return "type" in value or any(_has_type_mapping(v) for v in value.values())
    if isinstance(value, list | tuple):
        return any(_has_type_mapping(item) for item in value)
    return False


def _kind_of(cls: type) -> type:
    """The kind of ``cls``: its base that subclasses ``Component`` directly.

    Raises:
        TypeError: If ``cls`` is not a subclass of ``Component``, is
            ``Component`` itself, or has two such bases.
    """
    if not isinstance(cls, type) or not issubclass(cls, Component):
        raise TypeError(
            f"{_qualified(cls) if isinstance(cls, type) else repr(cls)} is not a "
            "component: a registered class subclasses a kind of component, a "
            "class that subclasses dlmkit.registry.Component directly"
        )
    kinds = [base for base in cls.__mro__ if Component in base.__bases__]
    if not kinds:
        raise TypeError(
            "dlmkit.registry.Component is not a kind of component; subclass it"
        )
    if len(kinds) > 1:
        raise TypeError(
            f"{_qualified(cls)} belongs to several kinds of component "
            f"({', '.join(kind.__name__ for kind in kinds)}); a component has one"
        )
    return kinds[0]


def _candidates(name: str, kinds: tuple[type, ...] | None) -> list[type]:
    """The classes registered as ``name`` in ``kinds`` (every kind if None),
    after importing the subpackages of the built-in names among them."""
    wanted = None if kinds is None else {_qualified(kind) for kind in kinds}
    packages = sorted(
        {
            package
            for (kind_name, builtin), package in _BUILTIN_NAMES.items()
            if builtin == name and (wanted is None or kind_name in wanted)
        }
    )
    for package in packages:
        # Outside the lock: the import registers the package's components,
        # and a thread that holds the import lock may be waiting for ours.
        importlib.import_module(package)
    with _LOCK:
        return [
            names[name]
            for kind, names in _BY_KIND.items()
            if name in names and (kinds is None or kind in kinds)
        ]


def _annotation(cls: type, parameter: str) -> object:
    """The constructor's annotation of ``parameter``, evaluated alone (an
    unresolvable annotation of another parameter does not matter); ``None``
    when it is missing or cannot be resolved."""
    for each in _parameters(cls):
        if each.name == parameter:
            annotation = each.annotation
            break
    else:
        return None
    if annotation is inspect.Parameter.empty:
        return None
    if isinstance(annotation, str | typing.ForwardRef):
        module = sys.modules.get(getattr(cls.__init__, "__module__", ""), None)
        holder = types.SimpleNamespace(__annotations__={parameter: annotation})
        try:
            return typing.get_type_hints(
                holder, globalns=vars(module) if module is not None else {}
            )[parameter]
        except Exception:
            # Any failure to evaluate this annotation (a name imported only
            # for type checking, a forward reference) leaves the kind unknown.
            return None
    return annotation


def _parameter_kinds(cls: type, parameter: str) -> tuple[type, ...]:
    """The kinds that the constructor's annotation of ``parameter`` names: a
    component class, or a union of them (``None`` and other types left out).
    Empty when there is no such annotation or it cannot be resolved."""
    hint = _annotation(cls, parameter)
    if typing.get_origin(hint) in (Union, types.UnionType):
        members: tuple[object, ...] = typing.get_args(hint)
    else:
        members = (hint,)
    kinds: list[type] = []
    for member in members:
        if isinstance(member, type) and issubclass(member, Component):
            try:
                kind = _kind_of(member)
            except TypeError:
                continue
            if kind not in kinds:
                kinds.append(kind)
    return tuple(kinds)


def _lookup(
    name: str, *, path: str, kinds: tuple[type, ...] | None, hint: tuple[type, ...]
) -> type:
    """The class registered as ``name``: in ``kinds`` when given; otherwise
    in the kinds of ``hint`` (the kinds that a nested argument's annotation
    names) when there are any, or else in the one kind that has it."""
    found = _candidates(name, kinds)
    if hint and found:
        matching = [cls for cls in found if _kind_of(cls) in hint]
        if not matching:
            have = ", ".join(sorted(_kind_of(cls).__name__ for cls in found))
            expected = " or ".join(kind.__name__ for kind in hint)
            raise ComponentConfigError(
                f"{path}: {name!r} is a {have}, but this argument takes a "
                f"{expected} (its annotation)"
            )
        found = matching
    if len(found) == 1:
        return found[0]
    if found:
        kind_names = sorted(_kind_of(cls).__name__ for cls in found)
        calls = " or ".join(f"{kind}.from_config(...)" for kind in kind_names)
        raise ComponentConfigError(
            f"{path}: {name!r} names a component of several kinds "
            f"({', '.join(kind_names)}); build it from its kind ({calls}) or "
            "pass kind= to dlmkit.registry.from_config, or, for a configuration "
            "nested in an argument, annotate that argument with its kind"
        )
    wanted = None if kinds is None else {_qualified(kind) for kind in kinds}
    for (kind_name, old), new in _RENAMED.items():
        if old == name and (wanted is None or kind_name in wanted):
            kind_label = kind_name.rpartition(".")[2]
            raise ComponentConfigError(
                f"{path}: the {kind_label} name {name!r} was renamed {new!r}; "
                f"write {{'type': {new!r}, ...}}"
            )
    with _LOCK:
        known = sorted(
            {
                known_name
                for kind, names in _BY_KIND.items()
                if kinds is None or kind in kinds
                for known_name in names
            }
            | {
                builtin
                for kind_name, builtin in _BUILTIN_NAMES
                if wanted is None or kind_name in wanted
            }
        )
    what = (
        "component" if kinds is None else " or ".join(kind.__name__ for kind in kinds)
    )
    raise ComponentConfigError(
        f"{path}: no {what} is registered as {name!r} (known: "
        f"{', '.join(known)}); import the module that registers it first, "
        f"or {_SHARING_HINT}"
    )


def _to_config(component: object, *, path: str) -> dict[str, JSONValue]:
    cls = type(component)
    with _LOCK:
        name = _BY_CLASS.get(cls)
    if name is None:
        replaced = _redefined_as(cls)
        if replaced is not None:
            raise _replaced_error(cls, replaced, path=path)
        raise ComponentConfigError(
            f"{path}: {_qualified(cls)} is not a registered component, so it "
            "cannot be written to a configuration; register it with "
            "dlmkit.registry.register(<name>)"
        )
    config: dict[str, JSONValue] = {"type": name}
    omitted = _omitted_defaults(cls)
    for parameter in _parameters(cls):
        if not hasattr(component, parameter.name):
            raise ComponentConfigError(
                f"{path}: {_qualified(cls)} keeps no attribute "
                f"{parameter.name!r}; a registered component keeps each "
                "constructor argument as an attribute of the same name"
            )
        value = getattr(component, parameter.name)
        if (
            parameter.name in omitted
            and type(value) is type(parameter.default)
            and value == parameter.default
        ):
            continue
        config[parameter.name] = _to_json(value, path=f"{path}.{parameter.name}")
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
    if known or _redefined_as(type(value)) is not None:
        return _to_config(value, path=path)
    raise ComponentConfigError(
        f"{path}: a value of type {type(value).__name__} is neither a JSON value "
        "nor a registered component"
    )


def _from_config(
    config: object,
    *,
    path: str,
    kinds: tuple[type, ...] | None = None,
    hint: tuple[type, ...] = (),
) -> object:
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
    cls = _lookup(name, path=path, kinds=kinds, hint=hint)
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
        key: _build_value(
            value, path=f"{path}.{key}", hint=_parameter_kinds(cls, str(key))
        )
        for key, value in arguments.items()
    }
    try:
        return cls(**built)
    except (TypeError, ValueError) as error:
        raise ComponentConfigError(
            f"{path}: {name!r} rejected its arguments: {error}"
        ) from error


def _build_value(value: object, *, path: str, hint: tuple[type, ...] = ()) -> object:
    if _leaf(value, path=path):
        return value
    if isinstance(value, Mapping):
        if "type" in value:
            return _from_config(value, path=path, hint=hint)
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ComponentConfigError(
                    f"{path}: a configuration's dict keys must be str, got {key!r}"
                )
            result[key] = _build_value(item, path=f"{path}[{key!r}]", hint=hint)
        return result
    if isinstance(value, list | tuple):
        return [
            _build_value(item, path=f"{path}[{i}]", hint=hint)
            for i, item in enumerate(value)
        ]
    raise ComponentConfigError(
        f"{path}: a value of type {type(value).__name__} is not a JSON value"
    )
