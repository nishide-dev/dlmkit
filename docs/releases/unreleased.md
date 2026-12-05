Changes on `main` since DLMKit 0.1.2 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `THIRD_PARTY_NOTICES.md`, shipped in the wheel and the sdist: the source, licence and notice of the third-party material in the distribution (the d1 prompt strings, question formats and answer patterns of `sudoku_4x4_prompted` and `countdown_prompted`, Apache-2.0), which the source files also mark.

## Changed

- Documentation: `docs/validation.md` is now a short summary in English of what was compared with what, how closely it agreed, the results of the validation runs (with their verdicts, including the Sudoku-Extreme comparison outside its band) and what is not verified; `docs/licensing.md` is now in English and keeps what a user needs (DLMKit's licence, third-party material, the licences of the weights and datasets DLMKit can load, and the policy on reference implementations). The detailed records (the results documents and run records formerly in the `results` directory under `docs/`, protocols, environments, and the record of what was read) are kept by the maintainers and are no longer in the repository; the released notes keep their links to these files at their tags.
- The experiment scripts write their records under the git-ignored `outputs/` by default instead of the `results` directory under `docs/` (`experiments/README.md` lists the locations).
- The policy on reference implementations in `docs/licensing.md`: code under a licence compatible with Apache-2.0 (Apache-2.0, MIT, BSD) may be adapted into DLMKit with attribution in the source and in `THIRD_PARTY_NOTICES.md`; code with no stated licence or an incompatible one is still read only. No code was adapted with this change.
- `docs/roadmap.md` is removed: it listed the stages up to 0.1.0, all complete. The release notes say what each version contains, and plans are kept in the issue tracker.
- The internal modules of `dlmkit.evaluation` moved (the built-in tasks to an internal `tasks` subpackage, the metrics and the scorer to an internal `metrics` subpackage); imports from `dlmkit.evaluation` are unchanged, and imports of the private `dlmkit.evaluation._*` modules of these tasks and metrics, which were never public, no longer work.

## Compatibility

- **Validation records:** the result documents and run records in the `results` directory under `docs/` (`*.md`, `*.json` and the `llada-qlora/` and `sudoku-validation/` directories) are no longer in the tree. Tooling that read them must take them from the tag `v0.1.2` (for example `https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/sudoku-validation/summary.json`, or `git show v0.1.2:docs/results/...`). They are not copied into `outputs/`: new runs of the experiment scripts write their records to `outputs/sudoku_validation/records/`, `outputs/llada_qlora/records/`, `outputs/validation_training/validation-training.json` and `outputs/comparison/` (`model_comparison.py`'s default), and the QLoRA summary reads its zero-shot baseline from `outputs/comparison/d1-llada-128.json`.
- **Document links:** `docs/validation.md` and `docs/licensing.md` were rewritten in English with new structure, so links to their old (Japanese) section anchors no longer resolve; the old versions remain at their release tags.
