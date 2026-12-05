Changes on `main` since DLMKit 0.1.3 that no release contains yet. At the next release this file becomes the note of that version.

## Changed

- The design and maintenance documents are now in English: `docs/architecture.md`, `docs/discrete-diffusion.md`, `docs/releases/README.md`, `examples/README.md` and `experiments/README.md` (`tests/golden/README.md` already was). The English text replaces the Japanese one; `docs/README-ja.md` remains the Japanese version of the README. Section numbers and their order are unchanged, so references to "section N" of these documents still hold. Section 2 of `docs/architecture.md` now also states the module-naming rule of the packages.
- Corrected statements in the design documents: `docs/architecture.md` now says that LLaDA's SFT normalisation (`MDLMObjective(normalization="sequence")`) divides the `1 / t`-weighted estimator by the completion length `L'` (it said it divided by `1 / (t L')`), that `DreamSampler` calls the model at the larger time `t` of each step, and the Diffusers table's `DiffusersSchedulerSampler` row has its limits column back; `docs/discrete-diffusion.md` refers to the current module paths and states what `MaskedAncestralSampler` documents about predictions that put probability on the mask.

## Compatibility

- Links to the old Japanese section anchors of these documents (for example the anchor of section 5 of `docs/architecture.md`) no longer resolve, because the headings are now English. The Japanese text is at the tag `v0.1.3` ([docs/architecture.md at v0.1.3](https://github.com/nishide-dev/dlmkit/blob/v0.1.3/docs/architecture.md)).
