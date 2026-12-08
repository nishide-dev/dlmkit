"""Exceptions raised by dlmkit components."""

__all__ = [
    "ComponentConfigError",
    "EvaluationContractError",
    "IncompatibleComponentsError",
]


class IncompatibleComponentsError(TypeError):
    """Components that cannot work together were combined."""


class ComponentConfigError(ValueError):
    """A component cannot be written to, or built from, a configuration.

    :mod:`dlmkit.registry` raises it and gives the same class under the same
    name.
    """


class EvaluationContractError(RuntimeError):
    """An evaluation during training changed what the training holds.

    The evaluation callbacks raise it after their tasks ran, when a tracked
    write or replacement touched the model's parameters, gradients or
    buffers, a module's hooks, the optimizer's state tensors or one of
    torch's process-wide settings. It is a tripwire, not a proof that
    nothing changed: see the callbacks for what it cannot see.
    """
