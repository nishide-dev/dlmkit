Changes on `main` since DLMKit 0.1.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `dlmkit.data`: the text8 convention as pure functions and constants. `text8_sequences(corpus, split, seq_len=256)` cuts the training, validation or test split (the corpus in order, 90M/5M/5M characters) into non-overlapping sequences with `pack_documents`; `encode_text8` and `decode_text8` map the 27 characters to ids 0-26 (the mask, id 27, decodes as `?`); `TEXT8_VOCAB_SIZE`, `TEXT8_MASK_TOKEN_ID`, `TEXT8_SPLITS`, `TEXT8_SHA256` and the other `TEXT8_*` constants.
- `dlmkit.training.EMATrainerCallback`: an exponential moving average of the weights for transformers' `Trainer`, kept in float32 like the Lightning `EMACallback`; `ema_weights(model)` swaps it in to evaluate or save. The average is not part of `Trainer`'s checkpoints, so a resumed run is refused.
- `experiments/validation_training/`: training of the text8 MDLM validation configuration with the Lightning module and with `Trainer`, with checks of resuming, EMA and bf16; results in `docs/results/validation-training.md`.

## Changed

- `EMACallback` no longer copies the whole average at every training step (it converted the average to the model's device and dtype even when nothing changed). The values are unchanged.

## Validation

- The text8 MDLM validation configuration of the earlier implementation (a 38.9M-parameter Transformer, 8,000 steps, EMA 0.999, `bf16-mixed`) was trained from scratch with DLMKit on one GPU, through `DiffusionLanguageModule` and through `Trainer` with `EMATrainerCallback`. The validation `diffusion_loss_bits` of the EMA weights (mean over five validation seeds) was 1.86964 and 1.87227, against 1.86707 for the earlier runs and a tolerance of ±0.03 fixed before the runs. A run resumed from a mid-epoch checkpoint reached the uninterrupted run's training and EMA weights bit for bit (deterministic algorithms), and 1,000 steps in `bf16-true` stayed finite and within 0.018 of `32-true`. Details, and what was not checked, are in `docs/results/validation-training.md`.
