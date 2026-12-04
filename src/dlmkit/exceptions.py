"""Exceptions raised by dlmkit components."""

__all__ = [
    "IncompatibleComponentsError",
]


class IncompatibleComponentsError(TypeError):
    """Components that cannot work together were combined."""
