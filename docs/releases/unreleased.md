Changes on `main` since DLMKit 0.1.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `dlmkit.data`: the text8 convention as pure functions and constants. `text8_sequences(corpus, split, seq_len=256)` cuts the training, validation or test split (the corpus in order, 90M/5M/5M characters) into non-overlapping sequences with `pack_documents`; `encode_text8` and `decode_text8` map the 27 characters to ids 0-26 (the mask, id 27, decodes as `?`); `TEXT8_VOCAB_SIZE`, `TEXT8_MASK_TOKEN_ID`, `TEXT8_SPLITS`, `TEXT8_SHA256` and the other `TEXT8_*` constants.
- `dlmkit.training.EMATrainerCallback`: an exponential moving average of the weights for transformers' `Trainer`, kept in float32 like the Lightning `EMACallback`; `ema_weights(model)` swaps it in to evaluate or save. The average is not part of `Trainer`'s checkpoints, so a resumed run is refused.
- `experiments/validation_training/`: training of the text8 MDLM validation configuration with the Lightning module and with `Trainer`, with checks of resuming, EMA and bf16; results in `docs/results/validation-training.md`.

## Changed

- `EMACallback` no longer copies the whole average at every training step (it converted the average to the model's device and dtype even when nothing changed). The values are unchanged.
