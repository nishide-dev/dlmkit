Changes on `main` since DLMKit 0.1.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- A port of the Nemotron-Labs-Diffusion network (`NemotronDiffusionModel`,
  `NemotronDiffusionConfig`): transformers' own `Ministral3Model` with
  bidirectional attention and the untied output layer, reading the published
  safetensors without the publishers' code. `load_published` names the six
  published models, `"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"`,
  pinned to the revisions read. The network takes a padding mask `[B, L]` or
  a structured attention mask `[B, 1, L, L]` (for instance a causal prefix
  followed by a block that attends to every position; SDPA or eager attention
  only). Masks of other shapes, or with values other than 0 and 1, are
  refused.
- `load_published_causal_lm` reads the same files into transformers'
  `Ministral3ForCausalLM`: the autoregressive mode of the same weights.
- `nemotron_diffusion_config()`, a preset with masked diffusion
  (`alpha(t) = 1 - t`, mask token 100), the softmax parameterization and the
  masked-diffusion loss of the published code's bidirectional paradigm. It
  names no default sampler.

## Validation

- The Nemotron-Labs-Diffusion port, on the published 8B Instruct weights:
  the diffusion-mode network call and `Ministral3ForCausalLM` from
  `load_published_causal_lm` give the publisher's logits bit for bit, and so
  does the publisher's block call computed with transformers' cache on the
  port's backbone; the one-pass structured mask gives the same argmax with
  differences within rounding (float32 on the CPU; the bfloat16
  comparison on a GPU is not yet run). Recorded in
  `docs/validation.md`.

## Known limitations

- Generation with the publishers' routines for Nemotron-Labs-Diffusion (block
  decoding with a causal cache of the prefix, a first token per block
  predicted autoregressively, threshold unmasking, an early stop at the
  end-of-sequence token, self-speculation and its LoRA adapter) is not
  available. DLMKit's masked samplers run on the port over the whole canvas,
  but that is not the publishers' routine and the quality of its outputs is
  unverified.
- The publishers' joint training loss (an autoregressive loss plus a weighted
  block-diffusion loss in one pass over the noisy and the clean sequence) is
  not implemented; the preset's loss is the diffusion loss over the whole
  sequence, normalised by the number of scored tokens rather than of masked
  tokens.
- Only the 8B Instruct weights were compared with the publisher's network;
  the 3B and 14B models and the three Base models are unverified.
