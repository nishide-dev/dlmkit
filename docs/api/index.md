# API reference

These pages are generated from the docstrings of the source code. They cover
the entry points most code starts from; the [concepts](../concepts/index.md)
and [models](../models/index.md) pages describe every public name and how the parts fit together.

- [Models](models.md): the models under the publishers' names with their
  configurations, the model of an embedding table and a network, DLMKit's own
  DDiT and Transformer networks, the base class of a model, and
  `convert_checkpoint`.
- [Methods](methods.md): `DiffusionMethod` and `BoundMethod`, and the
  functions that return the method or the sampler of each family.
- [Samplers](samplers.md): the sampler base class and its call, the output,
  two masked samplers, the sampler of uniform diffusion, ReMDM's, the
  samplers that follow the generation routines of Nemotron-Labs-Diffusion,
  DiffusionGemma, FLUNG and Nemotron-Labs-Sigma, FLUNG's for a whole sequence
  at once, and the step form with its generic loop.
- [Objectives](objectives.md): the objective base class, the helpers an
  objective uses for its target mask, and the objectives of MDLM, D3PM, score
  entropy, block diffusion and FLUNG.
- [Training](training.md): the collator, `DiffusionModule` for Lightning,
  `DiffusionTrainer` for transformers' `Trainer` and `DiffusionRLTrainer` for
  training with a reward.
- [Reward-based training](rl.md): the views and the log-probability estimates
  of masked diffusion and the trainer's algorithms (`dlmkit.rl`), and the advantages and losses
  (`dlmkit.functional.policy`).
