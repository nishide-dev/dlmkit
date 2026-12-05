Changes on `main` since DLMKit 0.1.2 that no release contains yet. At the next release this file becomes the note of that version.

## Changed

- Documentation: `docs/validation.md` is now a short summary in English of what was compared with what, how closely it agreed, the results of the validation runs (with their verdicts, including the Sudoku-Extreme comparison outside its band) and what is not verified; `docs/licensing.md` is now in English and keeps what a user needs (DLMKit's licence, third-party material, the licences of the weights and datasets DLMKit can load, and the policy on reference implementations). The detailed records (the results documents and run records formerly in the `results` directory under `docs/`, protocols, environments, and the record of what was read) are kept by the maintainers and are no longer in the repository; the released notes keep their links to these files at their tags.
- The experiment scripts write their records under the git-ignored `outputs/` by default instead of the `results` directory under `docs/` (`experiments/README.md` lists the locations).
