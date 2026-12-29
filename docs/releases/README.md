# Release notes

The changes of each version are recorded in one file per version. The body of the file becomes, as it is, the body of the GitHub release. Release notes are written in English.

## Index

| Version | Note |
|---|---|
| (unreleased) | [unreleased.md](unreleased.md) |
| 0.5.1 | [v0.5.1.md](v0.5.1.md) |
| 0.5.0 | [v0.5.0.md](v0.5.0.md) |
| 0.4.0 | [v0.4.0.md](v0.4.0.md) |
| 0.3.0 | [v0.3.0.md](v0.3.0.md) |
| 0.2.9 | [v0.2.9.md](v0.2.9.md) |
| 0.2.8 | [v0.2.8.md](v0.2.8.md) |
| 0.2.7 | [v0.2.7.md](v0.2.7.md) |
| 0.2.6 | [v0.2.6.md](v0.2.6.md) |
| 0.2.5 | [v0.2.5.md](v0.2.5.md) |
| 0.2.4 | [v0.2.4.md](v0.2.4.md) |
| 0.2.3 | [v0.2.3.md](v0.2.3.md) |
| 0.2.2 | [v0.2.2.md](v0.2.2.md) |
| 0.2.1 | [v0.2.1.md](v0.2.1.md) |
| 0.2.0 | [v0.2.0.md](v0.2.0.md) |
| 0.1.4 | [v0.1.4.md](v0.1.4.md) |
| 0.1.3 | [v0.1.3.md](v0.1.3.md) |
| 0.1.2 | [v0.1.2.md](v0.1.2.md) |
| 0.1.1 | [v0.1.1.md](v0.1.1.md) |
| 0.1.0 | [v0.1.0.md](v0.1.0.md) |

`unreleased.md` is the file that collects, until the next release, the changes that entered `main` after the last release. Right after a release, it starts with only the following paragraph (`<version>` is the version just released). Sections are added when changes are written in.

```markdown
Changes on `main` since DLMKit <version> that no release contains yet. At the next release this file becomes the note of that version.
```

## Format

The file name is `v<version>.md` (`v0.1.0.md` and so on), the same as the name of the tag.

There is no heading at the top. The title of the GitHub release is `DLMKit v<version>`, which the workflow adds. The body starts with one paragraph that says what the version is, followed by the sections below, in this order. A section with nothing to write is left out. `v<version>.md` needs at least one section. Only `unreleased.md` may be a single paragraph without sections.

| Section | What to write |
|---|---|
| `## Highlights` | A few points that matter to users |
| `## Added` | What was added |
| `## Changed` | What behaves differently |
| `## Fixed` | The bugs fixed. Say what was happening |
| `## Supported versions` | The supported versions of Python and the dependencies, and the versions CI checks |
| `## Validation` | What was checked and how (what was compared, the environment, CI or local, the date), and what was not checked. Take it from the pages under `docs/validation/` (the user-facing summary) and from the detailed records the maintainers keep (preregistrations, run records, environments), neither strengthened nor weakened. Links point to the pages under `docs/validation/`. The detailed records are not in the repository |
| `## Known limitations` | The constraints and bugs known in that version |
| `## Compatibility` | What affects moving from an earlier version (saved models, public names, configurations) |

- Write links as absolute URLs pinned to the tag (`https://github.com/nishide-dev/dlmkit/blob/v<version>/...`), because relative links are not resolved in the body of a GitHub release.

`tests/test_releases.py` checks the names and the order of the sections, that `v<version>.md` exists, and that the starting form of `unreleased.md` above satisfies these rules.

## Release procedure

1. On a working branch, change the version in `pyproject.toml` and `src/dlmkit/__init__.py` to the version being released (such as `0.1.0`, without `.dev`), and run `uv lock`. The install commands of the documents name no version.
2. Rename `unreleased.md` to `v<version>.md`, and rewrite its first paragraph to describe that version. Add a row to the index above, and recreate `unreleased.md` in the starting form above.
3. Pass the pre-commit check (the command in `CLAUDE.md`). Then run the whole suite with the comparisons that CI leaves out, in the recorded environment: `DLMKIT_BASELINE_STRICT=1 uv run pytest -n 24`, which refuses to start while `DLMKIT_GOLDEN_TOLERANT=1` is set ([Development](../development.md#continuous-integration)). Open a PR, and merge it into `main` with a merge commit.
4. Put an annotated tag on the merge commit on `main`, and push it. Replace `0.1.0` in the following example with the version being released.

   ```bash
   git switch main && git pull
   git tag -a v0.1.0 -m "v0.1.0"
   git push origin v0.1.0
   ```

5. Pushing the tag runs `.github/workflows/release.yml`, which checks that the tag matches the package version and that `docs/releases/<tag>.md` exists and is not empty, and then creates the GitHub release with that file as its body. If any of these does not hold, it fails without creating the release.
6. The same run then builds the source distribution and the wheel, checks them with `scripts/check_dist.sh`, and uploads them to PyPI after the owner approves the deployment to the environment `pypi`. These jobs, `build` and `publish`, need the setup of the next section, and are skipped while the repository variable `PYPI_PUBLISH` is not `true`.

## Publishing on PyPI

`release.yml` uploads with an API token of PyPI. The token is the secret `PYPI_API_TOKEN` of the GitHub environment `pypi`, so only the job `publish` can read it, only for a tag matching `v*`, and only after the owner's approval. The files are uploaded without attestations, which the action makes with Trusted Publishing only.

An upload cannot be replaced: PyPI never accepts a file name again, even after the file or the project is deleted. A broken version is yanked (installers then skip it, unless a requirement pins exactly that version) and followed by a new version.

### Setting it up, once

The owner does this before pushing the tag of the first version to upload. If the variable is not set when the tag is pushed, `build` and `publish` are skipped, and that version is not uploaded.

- [x] Make the repository public. The page on PyPI links to files of the repository at the version's tag, and `release.yml` does not upload from a private repository.
- [x] On GitHub, create the environment `pypi`, limit it to tags matching `v*`, and require the owner's approval.
- [ ] On PyPI, with two-factor authentication on, create an API token whose scope is the entire account. The first upload needs this scope: the project does not exist yet, and a token can be limited only to a project that exists.
- [ ] Store the token as a secret of the environment, not of the repository. The command asks for the value; do not write it on the command line or in a file.

  ```bash
  gh secret set PYPI_API_TOKEN --env pypi --repo nishide-dev/dlmkit
  ```

- [ ] Set the repository variable that switches the upload on.

  ```bash
  gh variable set PYPI_PUBLISH --body true --repo nishide-dev/dlmkit
  ```

The first version to upload is 0.5.1. Its documents give the install commands for PyPI, so merge its release PR only when all of the above is done. The tags up to `v0.5.0` hold the earlier workflow and a long description with relative links, so they are not uploaded.

### After the first upload

Replace the token of the entire account, which can upload to every project of the account, in one of two ways:

- **A token for the project.** On PyPI, create a token whose scope is the project `dlmkit`, store it with the same `gh secret set` command, and delete the first token on PyPI.
- **Trusted Publishing**, which stores no token and adds attestations. On PyPI, in the project's "Publishing" settings, add the publisher: owner `nishide-dev`, repository `dlmkit`, workflow `release.yml`, environment `pypi`. In the job `publish` of `release.yml`, remove `password` and `attestations: false`, and give the job the permission `id-token: write`; `tests/test_packaging.py` and `tests/test_workflows.py` check these lines. Then delete the secret on GitHub and the token on PyPI.

### If PyPI refuses the name

PyPI checks the name of a new project at the first upload, not before. It refuses a name that reads like the name of an existing project, taking `l`, `i` and `1` as one character, `o` and `0` as one, and ignoring `-`, `_` and `.`. `dlmkit` and the existing project `dimkit` read the same under this rule, so **a refusal is expected**: `publish` then fails with a message that the name is too similar to an existing project, and nothing is uploaded. The GitHub release exists by then.

Running the job again does not help. Instead:

1. Put the previous installation text back in `README.md`, `docs/README-ja.md` and `docs/index.md` (install from the Git repository at the release tag), and correct the body of the GitHub release and its note.
2. Settle another name for the distribution, and change the places listed below. The import name can stay `dlmkit`.
3. Release a new version. The tag of the refused version is not moved.

### If the upload fails

Re-run only the failed jobs ("Re-run failed jobs"), never all jobs: the GitHub release already exists by then, so a full re-run fails at the step that creates it, and nothing after it runs.

- **`build` failed.** Nothing was uploaded. Re-run the failed jobs.
- **`publish` failed because the name was refused.** See the section above.
- **`publish` failed because the token is missing or not accepted.** Nothing was uploaded. Without the secret, the action turns to Trusted Publishing, and fails because the job cannot ask for an identity. Store the token again, and re-run the failed jobs.
- **`publish` failed otherwise.** One of the two files may be on PyPI already. Look at the files of the version on PyPI ("Download files"), and compare their SHA-256 with those of the artifact `dist` of the run.
  - **No file is there, or one is there and its SHA-256 is the artifact's.** Re-run the failed jobs. `publish` takes the same artifact again, without building. PyPI accepts a file that is identical to the one it has without storing it again, and the missing file is added.
  - **A file is there with another SHA-256, or the artifact has expired.** Do not upload anything more for this version. Yank it on PyPI, and release a new version.

Never build files again for a version that has a file on PyPI, so do not re-run `build` then: the two files of a version must come from one checked build. Leave the action's option `skip-existing` off. It is not needed for the case above, and it would pass over a file of the same name with other contents instead of failing. PyPI takes no new file for a version more than 14 days after its first upload. If the files themselves must change, release a new version.

This procedure follows the source code of PyPI and of the action; it has not been tried.

### Places that hold the name of the distribution

With another name, change these. `import dlmkit` and the directory `src/dlmkit` stay.

- `pyproject.toml`: `name`, and the extra `eval` (`dlmkit[lm-eval]`). Then run `uv lock`.
- `src/dlmkit/_optional.py`: the message that names the extra to install. The same text is expected by `scripts/check_wheel.sh`, `tests/test_optional.py`, `tests/test_import_boundary.py` and `tests/evaluation/test_mauve_arguments.py`, and the target of the alias extra by `tests/test_packaging.py`.
- Look-ups of the installed version, `importlib.metadata.version("dlmkit")`: `scripts/check_dist.sh`, and `scripts/check_wheel.sh` twice (the comparison with `dlmkit.__version__`, and the list of versions printed at the end).
- Look-ups through a list of names that holds `dlmkit`, in `tests/models/ports/` (`diffusion_gemma_validation.py`, `flung_validation.py`, `sigma_validation.py`) and `experiments/` (`duo_owt_bound/run.py`, `mdlm_owt_bound/run.py`, `publisher_agreement/duo_bound/cross_check.py`, `remdm/run.py`, `sedd_zero_shot/run.py`, `zero_shot/run.py`). Most of these catch the missing distribution, so they do not fail: they record no version of DLMKit.
- File names of the built distributions: `scripts/check_wheel.sh` (`dlmkit-*.whl`), and `tests/test_packaging.py` (`dlmkit-*.whl`, `dlmkit-*.tar.gz`, `dlmkit-<version>.dist-info/`, and the top directory of the source distribution). In these names a `-` of the distribution's name becomes `_`.
- `.github/workflows/release.yml`: the URL of the environment `pypi`.
- The install commands in `README.md`, `docs/README-ja.md` and `docs/index.md`, and the name of the distribution in `docs/licensing.md` and `CLAUDE.md`.

## Checks before making the repository public

Before the first publication, finish the following.

- [ ] **Move CI off the self-hosted runner on the shared machine.** Move it to GitHub-hosted runners or to isolated, disposable runners, so that the code of external PRs never runs on the shared machine. `ci.yml` and `release.yml` now name GitHub-hosted runners only. This is done when a run of `main` has passed there and the self-hosted runners are removed from the repository's settings: while one is registered, a PR can change the workflow to use it.
- [x] **Pin the workflow actions by commit SHA.** Write `actions/checkout` and `astral-sh/setup-uv` with full commit SHAs, not version tags, and keep the version in a comment, because tags can be moved.
- [ ] **Switch on private vulnerability reporting when the repository becomes public.** `SECURITY.md` sends reports there, and they cannot be made until it is on.
- [ ] Check that the tracked files, issues and PRs contain no records of internal work and nothing machine-specific.
