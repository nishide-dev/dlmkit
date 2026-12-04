Changes on `main` since DLMKit 0.1.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- Three evaluation tasks, each tied to a named convention of the literature (`docs/architecture.md`, section 7):
  - `sudoku_4x4_prompted` (`Sudoku4x4Prompted`): 4 x 4 Sudoku as zero-shot prompt completion in the convention of d1 (Zhao et al., 2025, arXiv:2504.12216): the puzzle in a fixed instruction through the chat template, the answer string read from the generated text, and the share of empty cells filled correctly, pooled over puzzles. `training_pairs(exclude=...)` gives prompt and completion texts for fine-tuning without the test puzzles.
  - `countdown_prompted` (`CountdownPrompted`): Countdown with three numbers in the same convention; the last `\boxed{...}` expression must use each number once and equal the target. The expression is evaluated without `eval`.
  - `humaneval_infilling` (`HumanEvalInfilling`): HumanEval single-line infilling (Fried et al., 2022; the set of Bavarian et al., 2022) on a fixed canvas, the prefix and suffix fixed and the oracle number of middle positions free, scored by exact match. `HumanEvalInfilling.from_hub()` reads a pinned Hub copy of the set (extra `datasets`). The pass rate, which needs the generated code to be executed, is not computed.
- The prompted tasks share `PromptedTask`; the d1 scorers reproduce the paper's LLaDA-8B-Instruct numbers when applied to d1's published generations.
- `sweep_samplers(model, task, samplers, seed=...)` runs one generation task over several sampler settings with the same examples and seed and returns a `SamplerSweep` (one record per setting and a table of NFE and metrics).
- The evaluation record of a generation task gives `examples_per_batch` and `nfe_per_example`, the mean number of model calls that generated an example.
- `SudokuInfilling.from_dataset` and `from_hub` take `blank`, the character of an empty cell (`"."` in Sudoku-Extreme).
- `experiments/model_comparison.py` evaluates published models on these tasks under fixed, recorded settings; the results are in `docs/results/model-comparison.md`.

## Changed

- `SoftmaxParameterization` computes `log_probs` when it is first read (`SoftmaxPrediction`); `LLaDASampler` and `DreamSampler`, which read only `logits`, no longer allocate a float32 tensor of the batch, the length and the vocabulary at every step (9 GiB for LLaDA at 32 rows of about 600 tokens, which ran out of memory on a 48 GiB GPU). `Prediction.has(field)` tells whether a field is available without computing it; `model.predict` checks `provides` with it.

- The documentation of `SudokuInfilling` no longer presents it as the Sudoku benchmark of the literature: its form (the grid as the canvas, the clues fixed, the share solved) is that of the small-model reasoning line (Sudoku-Extreme, Sudoku-Shah); `docs/architecture.md` compares the four Sudoku conventions.
