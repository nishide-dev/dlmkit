Changes on `main` since DLMKit 0.2.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `LLaDAModel` declares and takes a structured attention mask (`[B, 1, L, L]`, applied as given, as a float32 additive bias like its padding bias) and `position_ids` (the rows of its rotary table at those positions; a table for positions beyond it or below 0 is computed for the call and not kept), so components that need them, such as `BlockDiffusionObjective`, can be assembled with it. Explicit positions `0 .. L - 1` and a structure that allows every key give the output without them bit for bit (tested on the CPU).
- `DreamModel` declares and takes them as well when `config.shift_logits` is off (a structured mask needs the SDPA or eager attention, as for `NemotronDiffusionModel`; `position_ids` are used as given, also with padding). The published weights were not trained with a structure or explicit positions: outputs under them are meaningful only after training with them (`docs/validation.md`).

## Changed

- `DreamModel.capabilities` is now a property of the configuration: `("positionwise_time",)` with `shift_logits` (the published configuration, as before) and all three network capabilities without it. With `shift_logits`, the output at a position is the network's output at the position before it, which a structure or positions given for each position would not describe, so a structured `attention_mask` or `position_ids` in the shifting call raise `ValueError`.
- `NemotronDiffusionModel` turns a structured mask into an additive bias through a helper it now shares with `DreamModel`; its outputs are unchanged.

## Compatibility

- Calls without a structured mask and without `position_ids` give the same outputs as in 0.2.0 for both ports (the comparisons with the publishers' networks and the existing tests are unchanged).
- Assemblies refused in 0.2.0 are now accepted: any component that requires `"attention_structure"` or `"position_ids"` (for example `BlockDiffusionObjective`) with `LLaDAModel`, and with `DreamModel` when `shift_logits` is off. With `shift_logits` on, Dream refuses them at assembly as before.
- An `attention_mask` with other than 2 dimensions given directly to `LLaDAModel` or `DreamModel` is now checked as a structured mask: a shape other than `[B, 1, L, L]`, or values other than 0 and 1, raise `ValueError`. In 0.2.0 such a mask failed inside the network, or was ignored when all its values were true; a `[B, 1, L, L]` mask is now applied as a structure (by Dream only without `shift_logits`; with it, `ValueError`). A 2-dimensional mask is converted to booleans as before, without a check of its shape.
