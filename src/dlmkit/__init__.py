"""DLMKit: discrete and continuous diffusion language models on the Hugging Face
ecosystem.

``import dlmkit`` is cheap: it imports neither torch nor transformers, nor any
optional library. Each subpackage is imported the first time it is accessed as
an attribute (``dlmkit.samplers``), or directly (``import dlmkit.samplers``);
so is each top-level module of shared names (``dlmkit.registry``).
"""

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

__version__ = "0.5.3"

SUBPACKAGES = (
    "data",
    "evaluation",
    "functional",
    "integrations",
    "methods",
    "models",
    "objectives",
    "parameterizations",
    "processes",
    "rl",
    "samplers",
    "schedules",
    "training",
)
"""The subpackages that attribute access imports on first use."""

MODULES = ("exceptions", "protocols", "registry", "types")
"""The top-level modules that attribute access imports on first use: the
names shared by the subpackages (the exception for incompatible components,
the capability protocols, the component registry, the data containers)."""

if TYPE_CHECKING:
    # The redundant aliases mark the names as re-exported.
    from dlmkit import data as data
    from dlmkit import evaluation as evaluation
    from dlmkit import exceptions as exceptions
    from dlmkit import functional as functional
    from dlmkit import integrations as integrations
    from dlmkit import methods as methods
    from dlmkit import models as models
    from dlmkit import objectives as objectives
    from dlmkit import parameterizations as parameterizations
    from dlmkit import processes as processes
    from dlmkit import protocols as protocols
    from dlmkit import registry as registry
    from dlmkit import rl as rl
    from dlmkit import samplers as samplers
    from dlmkit import schedules as schedules
    from dlmkit import training as training
    from dlmkit import types as types

__all__ = ["MODULES", "SUBPACKAGES", "__version__", *SUBPACKAGES, *MODULES]


def __getattr__(name: str) -> ModuleType:
    if name in SUBPACKAGES or name in MODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *SUBPACKAGES, *MODULES})
