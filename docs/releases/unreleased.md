Changes on `main` that no release contains yet. DLMKit has not been released; the first release will be 0.1.0, and at that release this file becomes its note.

## Added

- The repository skeleton: the `dlmkit` package with its subpackages (empty for now), imported lazily so that `import dlmkit` loads neither torch, transformers nor any optional library; the extras `lightning`, `diffusers`, `peft`, `datasets` and `eval`; and an `ImportError` that names the extra to install when an optional library is missing.
- The mathematics of discrete and continuous diffusion as pure functions in `dlmkit.functional` (`masked`, `interpolating`, `uniform`, `gaussian`, and categorical sampling), with their mathematical tests and tests of recorded values.
- The components without weights: forward processes (`dlmkit.processes`: `MaskedDiffusion`, `UniformDiffusion`, `GaussianDiffusion`), noise schedules, training time distributions and inference time grids (`dlmkit.schedules`), parameterizations (`dlmkit.parameterizations`: SUBS, softmax, log-score, `x_0`, velocity) and objectives (`dlmkit.objectives`: MDLM, D3PM, score entropy, Gaussian `x_0`, ELF). They give the same values and gradients as the earlier implementation they were moved from, bit for bit on the CPU.
- An objective takes any object with `process`, `representation` and `predict(state)` (`dlmkit.objectives.DenoisingModel`) and is called as `objective(model, input_ids, attention_mask, generator=...)`; `dlmkit.protocols.check_components` rejects an incompatible combination with `IncompatibleComponentsError`.
- The component registry `dlmkit.registry`: `register(name)`, `to_config(component)` (`{"type": name, **arguments}`, JSON values only, nested components nested) and `from_config(config)`, with clear errors for unknown names and bad arguments. Every built-in component is registered.
- The shared names `dlmkit.types`, `dlmkit.protocols`, `dlmkit.exceptions` and `dlmkit.registry`, imported on first access like the subpackages.
- The document of the mathematics of discrete diffusion, `docs/discrete-diffusion.md` (in Japanese).
