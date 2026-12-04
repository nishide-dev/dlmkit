"""Exceptions raised by dlmkit components."""

__all__ = [
    "ComponentConfigError",
    "IncompatibleComponentsError",
]


class IncompatibleComponentsError(TypeError):
    """Components that cannot work together were combined."""


class ComponentConfigError(ValueError):
    """A component cannot be written to, or built from, a configuration.

    :mod:`dlmkit.registry` raises it and gives the same class under the same
    name.
    """
