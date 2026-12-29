Changes on `main` since DLMKit 0.5.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- The package metadata links to the documentation site.

## Changed

- The long description in the package metadata has the links and images of `README.md` as absolute URLs at the version's tag, so that they work outside the repository. Building DLMKit from source now also needs the build dependency `hatch-fancy-pypi-readme`, which pip and uv install by themselves.
