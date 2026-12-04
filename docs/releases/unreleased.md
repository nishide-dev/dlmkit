Changes on `main` since DLMKit 0.1.1 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `ConfidenceUnmaskingSampler(num_steps, confidence=...)`: `"margin"` ranks the masked positions by the gap between their two largest probabilities (the top-probability margin of Kim et al., 2025); `"max_probability"` (the default) is the previous rule. The step form has the same option. `dlmkit.functional.masked.confidence_unmask_step` takes `confidence` and `CONFIDENCE_RULES` names the rules.
- Sudoku training data in `dlmkit.data`: `sudoku_symmetry` (a random Sudoku symmetry applied to a puzzle and its solution together), `balanced_subset` (rows drawn equally from rating buckets, the difficulty-balanced subsets used on Sudoku-Extreme) and `SudokuCollator` (batches whose givens are context, labelled `-100`, with optional symmetry augmentation).
- `SudokuInfilling.from_dataset` and `from_hub` take `rows` (the rows to use, in that order; their number and SHA-256 are recorded in the provenance), and `from_hub` takes `dataset_options` for `datasets.load_dataset` (Sudoku-Extreme's CSV files need `features` that read the answers as strings, or the 81-digit answers overflow as integers).

## Validation

- Against published numbers: a 28.6M masked diffusion model (MDLM's DDiT) trained from scratch with the library on 1,000 Sudoku-Extreme puzzles (40,000 steps, three seeds), compared with the solve rates that Helbling et al. (2026) report for MDLM (3.9 %) and the adaptive MDLM of Kim et al. (2025) (19.1 %), against acceptance bands fixed before training (1.9-5.9 % and 15.1-23.1 %). On the same 1,000 difficulty-balanced test puzzles, vanilla ancestral sampling solved 2.60 % (inside its band) and confidence unmasking 14.93 % (just below its band). The puzzles solved are almost all in the easiest rating bucket; the protocol, its differences from the source (whose baseline training settings are not published) and the investigation are in `docs/results/sudoku-validation.md`, with the scripts in `experiments/sudoku_validation/`.
