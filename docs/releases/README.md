# Release notes

The changes of each version are recorded in one file per version. The body of the file becomes, as it is, the body of the GitHub release. Release notes are written in English.

## Index

| Version | Note |
|---|---|
| (unreleased) | [unreleased.md](unreleased.md) |
| 0.5.2 | [v0.5.2.md](v0.5.2.md) |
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

1. On a working branch, change the version in `pyproject.toml` and `src/dlmkit/__init__.py` to the version being released (such as `0.1.0`, without `.dev`), and run `uv lock`. The install commands of the documents name no version, so they stay.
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

The first version to upload is 0.5.1. Its documents and its note say that DLMKit is on PyPI, so the upload is part of the release: before the tag, upload the two files that `scripts/check_dist.sh` built to TestPyPI by hand, which tests the name and the metadata, and do the setup above. The tags up to `v0.5.0` hold the earlier workflow and a long description with relative links, so they are not uploaded.

### After the first upload

Replace the token of the entire account, which can upload to every project of the account, in one of two ways:

- **A token for the project.** On PyPI, create a token whose scope is the project `dlmkit-torch`, store it with the same `gh secret set` command, and delete the first token on PyPI.
- **Trusted Publishing**, which stores no token and adds attestations. On PyPI, in the project's "Publishing" settings, add the publisher: owner `nishide-dev`, repository `dlmkit`, workflow `release.yml`, environment `pypi`. In the job `publish` of `release.yml`, remove `password` and `attestations: false`, and give the job the permission `id-token: write`; `tests/test_packaging.py` and `tests/test_workflows.py` check these lines. Then delete the secret on GitHub and the token on PyPI.

### The name of the distribution

The distribution is named `dlmkit-torch`, and the package it installs is `dlmkit`. The name `dlmkit` is not available: PyPI refuses a name that reads like the name of an existing project, taking `l`, `i` and `1` as one character, `o` and `0` as one, and ignoring `-`, `_` and `.`, and under this rule `dlmkit` reads like the existing project `dimkit`. TestPyPI, the test instance of PyPI, refused an upload of 0.5.1 under the name `dlmkit` as too similar to an existing project. The versions up to 0.5.0, which are only in the Git repository, are named `dlmkit`.

PyPI checks the name of a new project at the first upload, not before, so `dlmkit-torch` is settled only when that upload has succeeded.

### If the upload fails

Re-run only the failed jobs ("Re-run failed jobs"), never all jobs: the GitHub release already exists by then, so a full re-run fails at the step that creates it, and nothing after it runs.

- **`build` failed.** Nothing was uploaded. Re-run the failed jobs.
- **`publish` failed because the name was refused** (the message says so). Nothing was uploaded, and running the job again does not help. Settle another name, change the places listed below, and release a new version. Until then, do what the end of this section says for an upload that cannot be completed.
- **`publish` failed because the token is missing or not accepted.** Nothing was uploaded. Without the secret, the action turns to Trusted Publishing, and fails because the job cannot ask for an identity. Store the token again, and re-run the failed jobs.
- **`publish` failed otherwise.** One of the two files may be on PyPI already. Look at the files of the version on PyPI ("Download files"), and compare their SHA-256 with those of the artifact `dist` of the run.
  - **No file is there, or one is there and its SHA-256 is the artifact's.** Re-run the failed jobs. `publish` takes the same artifact again, without building. PyPI accepts a file that is identical to the one it has without storing it again, and the missing file is added.
  - **A file is there with another SHA-256, or the artifact has expired.** Do not upload anything more for this version. Yank it on PyPI, and release a new version.

Never build files again for a version that has a file on PyPI, so do not re-run `build` then: the two files of a version must come from one checked build. Leave the action's option `skip-existing` off. It is not needed for the case above, and it would pass over a file of the same name with other contents instead of failing. PyPI takes no new file for a version more than 14 days after its first upload. If the files themselves must change, release a new version.

Never move or replace the tag of the version, whatever failed: the GitHub release and the links of the page on PyPI name it.

**If the upload cannot be completed at all**, the documents and the note name a version that PyPI does not have. On `main`, replace the commands for PyPI in "Installation" of `README.md`, `docs/README-ja.md` and `docs/index.md` (and in `tests/test_releases.py`, which expects them) with the one that installs from the tag, `pip install "dlmkit-torch @ git+https://github.com/nishide-dev/dlmkit.git@v<version>"`, if no earlier version is on PyPI. Add a dated remark with that command to the note of the version and to the body of its GitHub release. The documents at the tag cannot be changed. Undo the change of the documents when a version is on PyPI.

This procedure follows the source code of PyPI and of the action; it has not been tried.

### Places that hold the name of the distribution

The import name does not depend on it: `import dlmkit` and the directory `src/dlmkit` stay. If the name has to change again, change these:

- `pyproject.toml`: `name`, and the extra `eval` (`dlmkit-torch[lm-eval]`). Then run `uv lock`.
- `src/dlmkit/_optional.py`: the message that names the extra to install. The same text is expected by `scripts/check_wheel.sh`, `tests/test_optional.py`, `tests/test_import_boundary.py`, `tests/data/test_packing.py` and `tests/evaluation/test_mauve_arguments.py`.
- `tests/test_packaging.py`: `DISTRIBUTION`, and `FILES`, the form in file names, where a `-` becomes `_`.
- `scripts/check_wheel.sh`: the file name of the wheel, the look-up of the installed version, and the list of versions printed at the end. `scripts/check_dist.sh`: the look-up of the installed version.
- `.github/workflows/release.yml`: the URL of the environment `pypi`, which `tests/test_workflows.py` expects too.
- The install commands and the sentence that states the two names in `README.md`, `docs/README-ja.md` and `docs/index.md`, the same commands in `tests/test_releases.py`, and the name of the distribution in `docs/licensing.md` and `CLAUDE.md`.
- This page: the scope of the project's token under "After the first upload", "The name of the distribution", and this list.
- `docs/releases/unreleased.md`: say under `## Changed` that the distribution has another name, and under `## Compatibility` how to replace the old one.

The notes of the released versions, `docs/releases/v*.md`, stay: their install commands name the Git tag of their version, where the distribution has the name they give.

The records that experiments and validation tools write have the key `dlmkit` for the version, which they read from `dlmkit.__version__`; it does not depend on the distribution's name.

## Settings of the public repository

The repository has been public since 2026-12-30.

**Done once, before that:**

- CI was moved to GitHub-hosted runners, and no self-hosted runner is registered.
- The earlier workflow runs were deleted.

**To keep as they are.** The first two are in files of the repository, and `tests/test_workflows.py` checks them. The others are settings on GitHub, which no test sees; look at them again when the settings of the repository change.

- The workflows run on GitHub-hosted runners only. Never register a self-hosted runner: while one is registered, a PR can change a workflow to use it, and run its code on that machine.
- Every action is named by a full commit SHA, with its version in a comment, because tags can be moved. GitHub's setting requires the SHA too.
- Only these actions are allowed: those owned by GitHub, `astral-sh/setup-uv` and `pypa/gh-action-pypi-publish`. A workflow that needs another one needs this setting changed first.
- Workflows of pull requests from forks wait for approval, for all outside contributors.
- Private vulnerability reporting is on; `SECURITY.md` sends reports there.
- Secret scanning with push protection, and Dependabot alerts, are on.
- `main` has a ruleset: it cannot be deleted or force-pushed, and a change needs a pull request with the check `passed`.
- Squash and rebase merging are off, because the validation records cite commits.

**For every change:** tracked files, commits, issues and PRs hold no records of internal work and nothing machine-specific. Everything in them is public as soon as it is pushed or posted.
