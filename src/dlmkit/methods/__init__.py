"""Diffusion methods held outside the model, the model bound to one, and the
methods and samplers of the supported models.

- :class:`DiffusionMethod`: a process, a parameterization and an objective.
  ``method.loss(model, batch)`` is the training loss and ``method.bind(model)``
  a :class:`BoundMethod`, which predicts and which the evaluation and the
  samplers' entries for extensions take. ``sampler.sample(model,
  method=method, ...)`` binds by itself.
- ``*_method`` functions return the :class:`DiffusionMethod` of a model family,
  ``*_sampler`` functions its sampler (``mdlm_method``, ``mdlm_sampler``);
  ``flung_objective`` returns the objective that trains ``flung_method``.
  Neither is saved with a model nor chosen from its checkpoint: the caller
  builds both, or leaves out what the model's class declares a default for
  (``default_method()``, ``default_sampler()``). Of DLMKit's classes,
  :class:`~dlmkit.models.LLaDAModelLM`,
  :class:`~dlmkit.models.DreamModel` (whose sampler needs ``eps``),
  :class:`~dlmkit.models.NemotronLabsDiffusionModel`,
  :class:`~dlmkit.models.NemotronLabsSigmaModel` and
  :class:`~dlmkit.models.FlungModel` (whose samplers need
  ``max_new_tokens``) and
  :class:`~dlmkit.models.DiffusionGemmaForBlockDiffusion` declare both.

The public names are imported from this package; its modules are internal.
"""

from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.methods.presets import (
    bd3lm_method,
    bd3lm_sampler,
    diffucoder_sampler,
    diffusion_gemma_method,
    diffusion_gemma_sampler,
    dream_method,
    dream_sampler,
    duo_distilled_sampler,
    duo_method,
    duo_sampler,
    elf_method,
    elf_sampler,
    flung_method,
    flung_objective,
    flung_sampler,
    gaussian_ancestral_sampler,
    gaussian_embedding_method,
    gaussian_ode_sampler,
    llada_method,
    llada_sampler,
    mdlm_method,
    mdlm_sampler,
    nemotron_diffusion_method,
    nemotron_diffusion_sampler,
    nemotron_sigma_distilled_sampler,
    nemotron_sigma_method,
    nemotron_sigma_sampler,
    sedd_method,
    sedd_sampler,
    sedd_uniform_method,
    udlm_method,
    udlm_sampler,
)

__all__ = [
    "BoundMethod",
    "DiffusionMethod",
    "bd3lm_method",
    "bd3lm_sampler",
    "diffucoder_sampler",
    "diffusion_gemma_method",
    "diffusion_gemma_sampler",
    "dream_method",
    "dream_sampler",
    "duo_distilled_sampler",
    "duo_method",
    "duo_sampler",
    "elf_method",
    "elf_sampler",
    "flung_method",
    "flung_objective",
    "flung_sampler",
    "gaussian_ancestral_sampler",
    "gaussian_embedding_method",
    "gaussian_ode_sampler",
    "llada_method",
    "llada_sampler",
    "mdlm_method",
    "mdlm_sampler",
    "nemotron_diffusion_method",
    "nemotron_diffusion_sampler",
    "nemotron_sigma_distilled_sampler",
    "nemotron_sigma_method",
    "nemotron_sigma_sampler",
    "sedd_method",
    "sedd_sampler",
    "sedd_uniform_method",
    "udlm_method",
    "udlm_sampler",
]
