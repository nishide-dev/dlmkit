Changes on `main` since DLMKit 0.4.0 that no release contains yet. At the next release this file becomes the note of that version.

## Fixed

- **`EmbeddingDiffusionModel` accepts an explicit `attn_implementation="sdpa"`.** Building it, loading it with `from_pretrained` and `set_attn_implementation` raised `ValueError` for `"sdpa"`, the implementation it uses by default, because its embedding table did not declare it. The outputs are those of the default, and other implementations are still refused.
