# API reference

These pages are generated from the docstrings of the source code. They cover
the entry points most code starts from; the [concepts](../concepts/index.md)
and [models](../models/index.md) pages describe every public name and how the parts fit together.

- [Models](models.md): the composed model `DiffusionLanguageModel` (including
  `generate`), its configuration and output, a preset, the embedding
  representation of Gaussian embedding diffusion, the configurations of the
  DDiT and Transformer networks and loading published models by name.
- [Samplers](samplers.md): the sampler base class and its call, the output,
  the default sampler of a model, two masked samplers, the sampler that
  follows Nemotron-Labs-Diffusion's generation routine (since 0.3.0), the
  sampler that follows DiffusionGemma's generation routine, and the step form
  with its generic loop.
- [Objectives](objectives.md): the objective base class, the helpers an
  objective uses for its target mask, and the objectives of MDLM, D3PM, score
  entropy and block diffusion.
