"""The exit to lm-evaluation-harness (extra ``lm-eval``).

DLMKit's own evaluation is :mod:`dlmkit.evaluation` (its tasks keep the
generation settings, NFE and fixed positions in the record). This package
is only an exit to the harness's general LLM benchmarks: :class:`HarnessLM`
answers the harness's requests with a DLMKit model, a sampler and the
masked-diffusion likelihood bound. It imports the harness only when one of
its names is first used. Tested with lm-eval 0.4.13.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # The redundant alias marks the name as re-exported.
    from dlmkit.integrations.lm_eval._harness import HarnessLM as HarnessLM

_DEFINED_IN = {"HarnessLM": "dlmkit.integrations.lm_eval._harness"}
"""The module that defines each public name, imported on first use."""

__all__ = sorted(_DEFINED_IN)


def __getattr__(name: str) -> Any:
    module = _DEFINED_IN.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
