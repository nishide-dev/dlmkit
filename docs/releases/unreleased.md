Changes on `main` since DLMKit 0.2.2 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `dlmkit.functional.masked.all_mask_conditioned_mask_probability(one_minus_alpha_t, one_minus_alpha_one)`: the mask probability `(1 - alpha(t)) / (1 - alpha(1))` of the absorbing process conditioned on every position being masked at `t = 1`, computed as a quotient of the schedule's `one_minus_alpha` values (no difference with 1); it refuses `alpha(1) = 1`.
- `LikelihoodBound.alpha_one`, the `alpha(1)` of the model's schedule, also written by `LikelihoodBound.to_dict()`.

## Changed

- **The masked-diffusion likelihood bound accepts `alpha(1) > 0`.** `masked_diffusion_nelbo`, `check_masked_bound` and the task `MaskedLikelihoodBound` accept any `alpha(1)` in `[0, 1)`. With `alpha(1) > 0` the masks are drawn from the forward process conditioned on every position being masked at `t = 1`, whose prior term is zero, and the weight and the time given to the network are unchanged. The value is reported as `nelbo` (or `truncated_nelbo` with `t_min > 0`): the NELBO of the model that starts from all masks at `t = 1` and reveals by the continuous-time ancestral process of its schedule, not of a finite-step sampler. The MDLM preset (`eps = 1e-3`) is evaluated as trained; for the log-linear schedule the estimate equals, bit for bit, the estimate after swapping in `eps = 0`, also for a network that reads the time. The guide "Try a new method from training" no longer swaps the schedule before estimating the NELBO. With `alpha(1) = 0` the estimator gives the same values and draws the same random numbers as before.
- `check_masked_bound` also requires the process to be `MaskedDiffusion` or a subclass (which must keep its forward process): `HasMaskingSchedule` does not promise that positions are masked independently with probability `1 - alpha(t)`. It refuses `alpha(1)` outside `[0, 1)`.
- A draw of the likelihood bound that masks no target, or whose weight is 0 (a schedule with a plateau at `alpha = 1`), contributes 0 instead of NaN. A prediction with probability 0 on a target gives an infinite bound (`inf`), with a NaN standard error.

## Compatibility

- The record of `MaskedLikelihoodBound` has two additional fields: the metric `alpha_one`, and `estimand` in the task's arguments (`conditions.task.arguments`), which says what is estimated. The other fields and their values are unchanged for `alpha(1) = 0`, and the model's `config_sha256` is computed as before. `LikelihoodBound.to_dict()` has the additional key `alpha_one`.
- A model whose process satisfies `HasMaskingSchedule` without being a `MaskedDiffusion` is now refused by the likelihood bound (`IncompatibleComponentsError`); no process of the library is affected.
- Models with `alpha(1) > 0` (the MDLM preset, for example) that were refused before are now accepted; code that relied on that refusal changes behaviour.
