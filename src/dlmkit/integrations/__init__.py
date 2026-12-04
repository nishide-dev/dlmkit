"""Bridges to optional libraries, each installed with its extra and imported
only when used.

- :mod:`dlmkit.integrations.diffusers` (extra ``diffusers``): DLMKit step
  forms as Diffusers schedulers, Diffusers' text schedulers as a DLMKit
  sampler, and DLMKit models in the network call of ``LLaDA2Pipeline``.
- :mod:`dlmkit.integrations.lm_eval` (extra ``lm-eval``): a DLMKit model as a
  model of lm-evaluation-harness.
"""
