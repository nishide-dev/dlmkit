"""Training with Lightning or with transformers' ``Trainer``.

- :class:`DiffusionLanguageModule` (extra ``lightning``): the Lightning module, with
  per-step seeds derived from ``(seed, step, rank)``, AdamW or Muon, warmup,
  for a composed model; :class:`DiffusionModule` is the one for a model with a
  :class:`dlmkit.methods.DiffusionMethod`;
  :class:`EMACallback` keeps an exponential moving average of the weights;
  :class:`EvaluationCallback` evaluates tasks on a schedule of optimizer
  steps.
- :class:`DiffusionTrainer` (extra ``accelerate``): transformers' ``Trainer``
  for a model with a :class:`dlmkit.methods.DiffusionMethod`.
- :class:`DiffusionCollator` (defined in :mod:`dlmkit.data`, also
  reachable here): pads examples into a batch of ``input_ids``,
  ``attention_mask`` and, for prompt-completion data, ``labels`` with ``-100``
  on the prompt; for ``Trainer`` and for Lightning alike.
- :class:`StepSeedCallback`: a ``Trainer`` callback that seeds torch's default
  generators at every step from ``(seed, step, rank)``.
- :class:`EMATrainerCallback`: a ``Trainer`` callback that keeps the moving
  average of the weights.
- :class:`EvaluationTrainerCallback`: a ``Trainer`` callback that evaluates
  tasks on a schedule of optimizer steps.
- :class:`Muon` and :func:`muon_param_groups`: Muon for matrices with a
  Nesterov Adam for the other parameters.
- :func:`derive_seed`: the seeds of a step.

Each name is imported when it is first used, so ``import dlmkit.training``
needs neither Lightning nor transformers.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # The redundant aliases mark the names as re-exported.
    from dlmkit.data._collator import (
        DiffusionCollator as DiffusionCollator,
    )
    from dlmkit.training._lightning import (
        DiffusionLanguageModule as DiffusionLanguageModule,
    )
    from dlmkit.training._lightning import DiffusionModule as DiffusionModule
    from dlmkit.training._lightning import EMACallback as EMACallback
    from dlmkit.training._lightning import (
        EvaluationCallback as EvaluationCallback,
    )
    from dlmkit.training._muon import Muon as Muon
    from dlmkit.training._muon import muon_param_groups as muon_param_groups
    from dlmkit.training._plain_trainer import DiffusionTrainer as DiffusionTrainer
    from dlmkit.training._seeds import derive_seed as derive_seed
    from dlmkit.training._trainer import EMATrainerCallback as EMATrainerCallback
    from dlmkit.training._trainer import (
        EvaluationTrainerCallback as EvaluationTrainerCallback,
    )
    from dlmkit.training._trainer import StepSeedCallback as StepSeedCallback

_DEFINED_IN = {
    "DiffusionCollator": "dlmkit.data._collator",
    "DiffusionLanguageModule": "dlmkit.training._lightning",
    "DiffusionModule": "dlmkit.training._lightning",
    "DiffusionTrainer": "dlmkit.training._plain_trainer",
    "EMACallback": "dlmkit.training._lightning",
    "EMATrainerCallback": "dlmkit.training._trainer",
    "EvaluationCallback": "dlmkit.training._lightning",
    "EvaluationTrainerCallback": "dlmkit.training._trainer",
    "Muon": "dlmkit.training._muon",
    "StepSeedCallback": "dlmkit.training._trainer",
    "derive_seed": "dlmkit.training._seeds",
    "muon_param_groups": "dlmkit.training._muon",
}
"""The module that defines each public name, imported on first use."""

__all__ = [
    "DiffusionCollator",
    "DiffusionLanguageModule",
    "DiffusionModule",
    "DiffusionTrainer",
    "EMACallback",
    "EMATrainerCallback",
    "EvaluationCallback",
    "EvaluationTrainerCallback",
    "Muon",
    "StepSeedCallback",
    "derive_seed",
    "muon_param_groups",
]


def __getattr__(name: str) -> Any:
    module = _DEFINED_IN.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
