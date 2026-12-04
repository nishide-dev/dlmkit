Changes on `main` since DLMKit 0.1.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `load_published` reads four more published models into the existing ports: `llada-1.5` (`GSAI-ML/LLaDA-1.5`, LLaDA's network) and `diffucoder-7b-base`, `diffucoder-7b-instruct`, `diffucoder-7b-cpgrpo` (`apple/DiffuCoder-7B-*`, Dream's network), each pinned to a full commit of its repository. Their network code is the same file as that of the port's sibling and their `config.json` differs from the sibling's only in fields the converter ignores.
- The preset `diffucoder_config()`: the model of `dream_config()` with the default sampler `DreamSampler(eps=1e-12)`. DiffuCoder's copy of Dream's routine `diffusion_generate` ends its time grid at `1e-12` whatever `eps` it is given; this is the only change of behaviour from Dream's routine.
- Three evaluation tasks, each tied to a named convention of the literature (`docs/architecture.md`, section 7):
  - `sudoku_4x4_prompted` (`Sudoku4x4Prompted`): 4 x 4 Sudoku as zero-shot prompt completion in the convention of d1 (Zhao et al., 2025, arXiv:2504.12216): the puzzle in a fixed instruction through the chat template, the answer string read from the generated text, and the share of empty cells filled correctly, pooled over puzzles. `training_pairs(exclude=...)` gives prompt and completion texts for fine-tuning without the test puzzles.
  - `countdown_prompted` (`CountdownPrompted`): Countdown with three numbers in the same convention; the last `\boxed{...}` expression must use each number once and equal the target. The expression is evaluated without `eval`.
  - `humaneval_infilling` (`HumanEvalInfilling`): HumanEval single-line infilling (Fried et al., 2022; the set of Bavarian et al., 2022) on a fixed canvas, the prefix and suffix fixed and the oracle number of middle positions free, scored by exact match. `HumanEvalInfilling.from_hub()` reads a pinned Hub copy of the set (extra `datasets`). The pass rate, which needs the generated code to be executed, is not computed.
- The prompted tasks share `PromptedTask`; the d1 scorers reproduce the paper's LLaDA-8B-Instruct numbers when applied to d1's published generations.
- `sweep_samplers(model, task, samplers, seed=...)` runs one generation task over several sampler settings with the same examples and seed and returns a `SamplerSweep` (one record per setting and a table of NFE and metrics).
- The evaluation record of a generation task gives `examples_per_batch` and `nfe_per_example`, the mean number of model calls that generated an example.
- `SudokuInfilling.from_dataset` and `from_hub` take `blank`, the character of an empty cell (`"."` in Sudoku-Extreme).
- `experiments/model_comparison.py` evaluates published models on these tasks under fixed, recorded settings; the results are in `docs/results/model-comparison.md`.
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
- `DiffusionLanguageModelOutput.logits`: in prediction (`forward` with `timesteps`), the network's raw logits when the parameterization provides them (`SoftmaxParameterization`, as in the LLaDA and Dream presets), `None` otherwise, so that `out.logits` reads as it does for transformers' models. The other fields are unchanged.
- The extra `lm-eval`, which installs lm-evaluation-harness for `dlmkit.integrations.lm_eval`. The extra `eval` stays as an alias of it.
- `ComponentConfigError` can be imported from `dlmkit.exceptions`; `dlmkit.registry.ComponentConfigError` is the same class.
- A section of `docs/architecture.md` on how DLMKit's names and shapes correspond to transformers, Diffusers, Lightning and torch (in Japanese).
- `ConfidenceUnmaskingSampler(num_steps, confidence=...)`: `"margin"` ranks the masked positions by the gap between their two largest probabilities (the top-probability margin of Kim et al., 2025); `"max_probability"` (the default) is the previous rule. The step form has the same option. `dlmkit.functional.masked.confidence_unmask_step` takes `confidence` and `CONFIDENCE_RULES` names the rules.
- Sudoku training data in `dlmkit.data`: `sudoku_symmetry` (a random Sudoku symmetry applied to a puzzle and its solution together), `balanced_subset` (rows drawn equally from rating buckets, the difficulty-balanced subsets used on Sudoku-Extreme) and `SudokuCollator` (batches whose givens are context, labelled `-100`, with optional symmetry augmentation).
- `SudokuInfilling` reads `.` as an empty cell; `from_dataset` and `from_hub` take `rows` (the rows to use, recorded in the provenance) and `from_hub` takes `dataset_options` for `datasets.load_dataset` (Sudoku-Extreme's CSV files need `features` that read the answers as strings).


## Changed

- `SoftmaxParameterization` computes `log_probs` when it is first read (`SoftmaxPrediction`); `LLaDASampler` and `DreamSampler`, which read only `logits`, no longer allocate a float32 tensor of the batch, the length and the vocabulary at every step (9 GiB for LLaDA at 32 rows of about 600 tokens, which ran out of memory on a 48 GiB GPU). `Prediction.has(field)` tells whether a field is available without computing it; `model.predict` checks `provides` with it.
- The documentation of `SudokuInfilling` no longer presents it as the Sudoku benchmark of the literature: its form (the grid as the canvas, the clues fixed, the share solved) is that of the small-model reasoning line (Sudoku-Extreme, Sudoku-Shah); `docs/architecture.md` compares the four Sudoku conventions.
- `DiffusionLanguageModelCollator` always gives `labels`: an example without labels or a prompt is labelled with its own tokens, `-100` at padding. With the model's own loss (the Lightning module, or `Trainer` with its default settings), such labels train exactly as a batch without labels: the loss, metrics and random draws are bitwise the same. A custom collator should do the same for `Trainer.evaluate` to report a loss (see Fixed).
- The error for `labels` in a prediction call (`forward` with `timesteps`) says what a prediction takes: `input_ids` or `latents`, `timesteps`, an optional `attention_mask` and the state fields the network reads, without `labels` and `generator`.
- `DiffusionLanguageModule` asks the model for its output object when the model's configuration has `return_dict=False`, so such a saved configuration still trains.
- The error for a missing lm-evaluation-harness names the extra `lm-eval`.
- Typing only: `set_timesteps` of the step forms takes `device: str | torch.device | None`; `dlmkit.evaluation.evaluate` takes a `SamplingModel`; the model protocols and `DiffusionLanguageModelConfig`'s component arguments name the component classes (or their registry configurations) instead of `object` or `Any`.

## Fixed

- `transformers.Trainer.evaluate` reported no `eval_loss` for batches from `DiffusionLanguageModelCollator` without labels: `Trainer` computes an evaluation loss only when the batch holds every name of `TrainingArguments.label_names` (`labels`).
- `DiffusionLanguageModel.forward(..., return_dict=False)` failed with a `TypeError` about the state's fields. It now returns the output's fields that are not `None` as a tuple, as transformers' models do; without `return_dict`, `config.return_dict` decides.

## Validation

- Against published numbers: a 28.6M masked diffusion model (MDLM's DDiT) trained from scratch with the library on 1,000 Sudoku-Extreme puzzles (40,000 steps, three seeds), compared with the solve rates that Helbling et al. (2026) report for MDLM (3.9 %) and the adaptive MDLM of Kim et al. (2025) (19.1 %), against acceptance bands fixed before training (1.9-5.9 % and 15.1-23.1 %). On the same 1,000 difficulty-balanced test puzzles, vanilla ancestral sampling solved 2.60 % (inside its band) and confidence unmasking 14.93 % (just below its band). The puzzles solved are almost all in the easiest rating bucket; the protocol, its differences from the source (whose baseline training settings are not published) and the investigation are in `docs/results/sudoku-validation.md`, with the scripts in `experiments/sudoku_validation/`.

- The Nemotron-Labs-Diffusion port, on the published 8B Instruct weights:
  the diffusion-mode network call and `Ministral3ForCausalLM` from
  `load_published_causal_lm` give the publisher's logits bit for bit, and so
  does the publisher's block call computed with transformers' cache on the
  port's backbone; the one-pass structured mask gives the same argmax with
  differences within rounding (float32 on the CPU; the bfloat16
  comparison on a GPU is not yet run). Recorded in
  `docs/validation.md`.
- The Base weights `GSAI-ML/LLaDA-8B-Base` and `Dream-org/Dream-v0-Base-7B`, configured in 0.1.0 but not checked, and the new `GSAI-ML/LLaDA-1.5` and `apple/DiffuCoder-7B-cpGRPO`, were downloaded and checked against the publishers' networks and routines run with their pinned transformers versions: see `docs/validation.md` for the inputs, environments and results. `diffucoder-7b-base` and `diffucoder-7b-instruct` were compared by files only (same network code, configuration differing in ignored fields); their weights were not downloaded.
- The opt-in real-weight tests (marker `published_ports`) now cover six models; with `DLMKIT_PORT_WEIGHTS` set, each of them must be present.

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
- DiffuCoder's weights are under the Apple Machine Learning Research Model License (non-commercial research only). DLMKit does not distribute weights; users of these weights follow that licence.

## Compatibility

- Batches from `DiffusionLanguageModelCollator` now always hold `labels`. Code that unpacks such a batch into a call without a `labels` argument fails, among them a prediction call `model(**batch, timesteps=...)`, which refuses `labels`; pass `input_ids` or `latents`, `timesteps`, an optional `attention_mask` and the state fields the network reads instead. With `Trainer`, `label_smoothing_factor > 0` fails, since label smoothing reads logits and the training output has none (it failed before too for batches with labels), and a `compute_loss_func` receives the labels and the model's output (the output object, or a tuple with `return_dict=False`) while the model is called without the labels (see `docs/architecture.md`, section 8).
- In prediction with a parameterization that provides logits (softmax, as in the LLaDA and Dream presets), `forward(..., return_dict=False)` returns one more element, `logits`, after `log_probs`.
- A model whose configuration has `return_dict=False` now returns tuples from `forward` when `return_dict` is not passed (as transformers' models do). Before, the configuration was ignored and the output was always a `DiffusionLanguageModelOutput`.
