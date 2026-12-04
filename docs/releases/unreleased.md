Changes on `main` since DLMKit 0.1.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `DiffusionLanguageModelOutput.logits`: in prediction (`forward` with `timesteps`), the network's raw logits when the parameterization provides them (`SoftmaxParameterization`, as in the LLaDA and Dream presets), `None` otherwise, so that `out.logits` reads as it does for transformers' models. The other fields are unchanged.
- The extra `lm-eval`, which installs lm-evaluation-harness for `dlmkit.integrations.lm_eval`. The extra `eval` stays as an alias of it.
- `ComponentConfigError` can be imported from `dlmkit.exceptions`; `dlmkit.registry.ComponentConfigError` is the same class.
- A section of `docs/architecture.md` on how DLMKit's names and shapes correspond to transformers, Diffusers, Lightning and torch (in Japanese).

## Changed

- `DiffusionLanguageModelCollator` always gives `labels`: an example without labels or a prompt is labelled with its own tokens, `-100` at padding. Such labels train exactly as a batch without labels (the loss, metrics and random draws are bitwise the same). A custom collator should do the same for `Trainer.evaluate` to report a loss (see Fixed).
- The error for a missing lm-evaluation-harness names the extra `lm-eval`.
- Typing only: `set_timesteps` of the step forms takes `device: str | torch.device | None`; `dlmkit.evaluation.evaluate` takes a `SamplingModel`; the model protocols and `DiffusionLanguageModelConfig`'s component arguments name the component classes (or their registry configurations) instead of `object` or `Any`.

## Fixed

- `transformers.Trainer.evaluate` reported no `eval_loss` for batches from `DiffusionLanguageModelCollator` without labels: `Trainer` computes an evaluation loss only when the batch holds every name of `TrainingArguments.label_names` (`labels`).
- `DiffusionLanguageModel.forward(..., return_dict=False)` failed with a `TypeError` about the state's fields. It now returns the output's fields that are not `None` as a tuple, as transformers' models do; without `return_dict`, `config.return_dict` decides.
