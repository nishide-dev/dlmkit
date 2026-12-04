Changes on `main` since DLMKit 0.1.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `ConfidenceUnmaskingSampler(num_steps, confidence=...)`: `"margin"` ranks the masked positions by the gap between their two largest probabilities (the top-probability margin of Kim et al., 2025); `"max_probability"` (the default) is the previous rule. The step form has the same option. `dlmkit.functional.masked.confidence_unmask_step` takes `confidence` and `CONFIDENCE_RULES` names the rules.
- Sudoku training data in `dlmkit.data`: `sudoku_symmetry` (a random Sudoku symmetry applied to a puzzle and its solution together), `balanced_subset` (rows drawn equally from rating buckets, the difficulty-balanced subsets used on Sudoku-Extreme) and `SudokuCollator` (batches whose givens are context, labelled `-100`, with optional symmetry augmentation).
- `SudokuInfilling` reads `.` as an empty cell; `from_dataset` and `from_hub` take `rows` (the rows to use, recorded in the provenance) and `from_hub` takes `dataset_options` for `datasets.load_dataset` (Sudoku-Extreme's CSV files need `features` that read the answers as strings).
- A validation against published numbers: a masked diffusion model trained from scratch on Sudoku-Extreme with the library, compared with the MDLM and adaptive MDLM solve rates of Helbling et al. (2026), with a pre-registered acceptance band (`docs/results/sudoku-validation.md`, `experiments/sudoku_validation/`).
