"""The bridge to Diffusers' text diffusion (extra ``diffusers``).

Diffusers is a bridge, not a foundation: ``import dlmkit`` and the samplers
never import it, and this package imports it only when one of its names is
first used. Tested with Diffusers 0.43 (the first release with text
pipelines; its text pipelines and schedulers follow conventions that each
pipeline fixes for itself and that are still changing).

- :class:`DLMKitScheduler`: a DLMKit step form (any
  :class:`~dlmkit.samplers.StepScheduler`) as a Diffusers scheduler
  (``SchedulerMixin``, ``ConfigMixin``) that ``LLaDA2Pipeline`` accepts.
- :class:`DiffusersSchedulerSampler`: a DLMKit sampler that drives a
  built-in Diffusers text scheduler (``BlockRefinementScheduler``,
  ``DiscreteDDIMScheduler``, ``EntropyBoundScheduler``) with a DLMKit model,
  choosing the model's time.
- :class:`PipelineModel`: a DLMKit model in the call shape that
  ``LLaDA2Pipeline`` expects of its network, for models that do not read
  the time (the pipeline passes none).
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # The redundant aliases mark the names as re-exported.
    from dlmkit.integrations.diffusers._pipeline_model import (
        PipelineModel as PipelineModel,
    )
    from dlmkit.integrations.diffusers._pipeline_model import (
        PipelineModelOutput as PipelineModelOutput,
    )
    from dlmkit.integrations.diffusers._sampler import (
        DiffusersSchedulerSampler as DiffusersSchedulerSampler,
    )
    from dlmkit.integrations.diffusers._scheduler import (
        DLMKitScheduler as DLMKitScheduler,
    )
    from dlmkit.integrations.diffusers._scheduler import (
        DLMKitSchedulerOutput as DLMKitSchedulerOutput,
    )

_DEFINED_IN = {
    "DLMKitScheduler": "dlmkit.integrations.diffusers._scheduler",
    "DLMKitSchedulerOutput": "dlmkit.integrations.diffusers._scheduler",
    "DiffusersSchedulerSampler": "dlmkit.integrations.diffusers._sampler",
    "PipelineModel": "dlmkit.integrations.diffusers._pipeline_model",
    "PipelineModelOutput": "dlmkit.integrations.diffusers._pipeline_model",
}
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
