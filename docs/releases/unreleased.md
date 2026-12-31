Changes on `main` since DLMKit 0.5.2 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- **Estimates and losses for reward-based training of masked-diffusion models.** `dlmkit.rl` estimates the log-probability of a generated response from corrupted copies of it, differentiably and on the same copies for several policies: `full_mask_views` (d1, wd1), `coupled_views` (coupled-GRPO), `MaskedView` and `response_log_probs`. `dlmkit.functional.policy` has `group_advantages`, `grpo_loss` and `wd1_loss`. There is no trainer for them. On a small random network, on the CPU in float32, they agree with the published implementations of the three methods up to float32 rounding ([the criteria](https://github.com/nishide-dev/dlmkit/blob/main/docs/validation/training.md#estimates-for-reward-based-training)); published weights, GPUs, lower precision and training were not checked. See [Log-probabilities for reward-based training](https://github.com/nishide-dev/dlmkit/blob/main/docs/concepts/reward-based-training.md).

