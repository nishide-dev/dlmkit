Changes on `main` that no release contains yet. DLMKit has not been released; the first release will be 0.1.0, and at that release this file becomes its note.

## Added

- The repository skeleton: the `dlmkit` package with its subpackages (empty for now), imported lazily so that `import dlmkit` loads neither torch, transformers nor any optional library; the extras `lightning`, `diffusers`, `peft`, `datasets` and `eval`; and an `ImportError` that names the extra to install when an optional library is missing.
