"""DLMKit: discrete and continuous diffusion language models on the Hugging Face
ecosystem.

``import dlmkit`` is cheap: it imports neither torch nor transformers, nor any
optional library. Each subpackage is imported the first time it is accessed as
an attribute (``dlmkit.samplers``), or directly (``import dlmkit.samplers``).
"""

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

__version__ = "0.1.0.dev0"

SUBPACKAGES = (
    "data",
    "evaluation",
    "functional",
    "integrations",
    "models",
    "objectives",
    "parameterizations",
    "processes",
    "samplers",
    "schedules",
    "training",
)
"""The subpackages that attribute access imports on first use."""

if TYPE_CHECKING:
    # The redundant aliases mark the names as re-exported.
    from dlmkit import data as data
    from dlmkit import evaluation as evaluation
    from dlmkit import functional as functional
    from dlmkit import integrations as integrations
    from dlmkit import models as models
    from dlmkit import objectives as objectives
    from dlmkit import parameterizations as parameterizations
    from dlmkit import processes as processes
    from dlmkit import samplers as samplers
    from dlmkit import schedules as schedules
    from dlmkit import training as training

__all__ = ["SUBPACKAGES", "__version__", *SUBPACKAGES]


def __getattr__(name: str) -> ModuleType:
    if name in SUBPACKAGES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *SUBPACKAGES})
