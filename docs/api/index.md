# API reference

These pages are generated from the docstrings of the source code. They cover
the entry points most code starts from; the [concepts](../concepts/index.md)
and [models](../models/index.md) pages describe every public name and how the parts fit together.

- [Models](models.md): the models under the publishers' names with their
  configurations, the model of an embedding table and a network, DLMKit's own
  DDiT and Transformer networks, the base class of a network, and
  `convert_checkpoint`.
- [Methods](methods.md): `DiffusionMethod` and `BoundMethod`, and the
  functions that return the method or the sampler of each family.
- [Samplers](samplers.md): the sampler base class and its call, the output,
  two masked samplers, the sampler of uniform diffusion, ReMDM's, the
  samplers that follow the generation routines of Nemotron-Labs-Diffusion,
  DiffusionGemma, FLUNG 8B and Nemotron-Labs-Sigma, FLUNG's, and the step
  form with its generic loop.
- [Objectives](objectives.md): the objective base class, the helpers an
  objective uses for its target mask, and the objectives of MDLM, D3PM, score
  entropy, block diffusion and FLUNG.
- [Training](training.md): the collator, `DiffusionModule` for Lightning and
  `DiffusionTrainer` for transformers' `Trainer`.

Where a docstring says "composed model" or "composed module", it means the
`DiffusionLanguageModel` of 0.3.0 and its Lightning module, which are being
removed; "plain" there means the models of these pages.
