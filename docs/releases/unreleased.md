Changes on `main` since DLMKit 0.5.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- A security policy (`SECURITY.md`) and a guide for contributors (`CONTRIBUTING.md`) in the repository.
- `THIRD_PARTY_NOTICES.md`, which the wheel and the sdist hold, now also lists a template of the documentation site that is copied from its theme, Zensical UI (MIT). The template itself is not in the distribution.
- The package metadata links to the documentation site.

## Changed

- The long description in the package metadata has the links and images of `README.md` as absolute URLs at the version's tag, so that they work outside the repository. Building DLMKit from source now also needs the build dependency `hatch-fancy-pypi-readme`, which pip and uv install by themselves.
