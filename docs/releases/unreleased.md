Changes on `main` since DLMKit 0.2.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `DiffusionLanguageModel.generate(*, sampler=None, batch_size=None, seq_len=None, prompt_ids=None, prompt_mask=None, attention_mask=None, generator=None, device=None)`: a shortcut that returns `sampler.sample(model, ...)`, with the model's default sampler (`default_sampler(model)`, from `config.sampler`) when no sampler is given. It gives the same output as calling the sampler, bit for bit; the sampling stays in the sampler. The arguments are those of `Sampler.sample`, not those of transformers' `GenerationMixin.generate` (`max_new_tokens` and the like are not taken), and transformers still does not treat the model as a generative model (`can_generate()` is False, and `save_pretrained` writes no generation configuration) (`docs/architecture.md`, "`model.generate`").
