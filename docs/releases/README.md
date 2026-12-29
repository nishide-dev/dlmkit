# Release notes

The changes of each version are recorded in one file per version. The body of the file becomes, as it is, the body of the GitHub release. Release notes are written in English.

## Index

| Version | Note |
|---|---|
| (unreleased) | [unreleased.md](unreleased.md) |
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

1. On a working branch, change the version in `pyproject.toml` and `src/dlmkit/__init__.py` to the version being released (such as `0.1.0`, without `.dev`), and run `uv lock`. In `README.md`, change the tag in the two install commands of "Installation"; make the same change in `docs/README-ja.md`, and change the tag in "Installation" of `docs/index.md` (its text and its install commands).
2. Rename `unreleased.md` to `v<version>.md`, and rewrite its first paragraph to describe that version. Add a row to the index above, and recreate `unreleased.md` in the starting form above.
3. Pass the pre-commit check (the command in `CLAUDE.md`). Then run the whole suite with the comparisons that CI leaves out, in the recorded environment: `DLMKIT_BASELINE_STRICT=1 uv run pytest -n 24`, which refuses to start while `DLMKIT_GOLDEN_TOLERANT=1` is set ([Development](../development.md#continuous-integration)). Open a PR, and merge it into `main` with a merge commit.
4. Put an annotated tag on the merge commit on `main`, and push it. Replace `0.1.0` in the following example with the version being released.

   ```bash
   git switch main && git pull
   git tag -a v0.1.0 -m "v0.1.0"
   git push origin v0.1.0
   ```

5. Pushing the tag runs `.github/workflows/release.yml`, which checks that the tag matches the package version and that `docs/releases/<tag>.md` exists and is not empty, and then creates the GitHub release with that file as its body. If any of these does not hold, it fails without creating the release.
6. Once publishing on PyPI is set up (next section), the same run then builds the source distribution and the wheel, checks them with `scripts/check_dist.sh`, and uploads them to PyPI after the approval that the environment `pypi` asks for. Until then, its jobs `build` and `publish` are skipped.

## Publishing on PyPI

DLMKit is not on PyPI yet. `release.yml` uploads with Trusted Publishing: PyPI trusts the identity of the workflow, and no token is stored. An upload cannot be replaced: PyPI never accepts a file name again, even after the file or the project is deleted. A broken version is yanked (installers then skip it, unless a requirement pins exactly that version) and followed by a new version.

#### If the upload fails

Re-run only the failed jobs ("Re-run failed jobs"), never all jobs: the GitHub release already exists by then, so a full re-run fails at the step that creates it, and nothing after it runs.

- **`build` failed.** Nothing was uploaded. Re-run the failed jobs.
- **`publish` failed.** One of the two files may be on PyPI already. Look at the files of the version on PyPI ("Download files"), and compare their SHA-256 with those of the artifact `dist` of the run.
  - **No file is there, or one is there and its SHA-256 is the artifact's.** Re-run the failed jobs. `publish` takes the same artifact again, without building. PyPI accepts a file that is identical to the one it has without storing it again, and the missing file is added.
  - **A file is there with another SHA-256, or the artifact has expired.** Do not upload anything more for this version. Yank it on PyPI, and release a new version.

Never build files again for a version that has a file on PyPI, so do not re-run `build` then: the two files of a version must come from one checked build. Leave the action's option `skip-existing` off. It is not needed for the case above, and it would pass over a file of the same name with other contents instead of failing. PyPI takes no new file for a version more than 14 days after its first upload. If the files themselves must change, release a new version.

This procedure follows PyPI's source code; it has not been tried.

### Setting it up, once

- [ ] **Settle the name of the distribution.** PyPI refuses a name that reads like the name of an existing project, taking `l`, `i` and `1` as one character, `o` and `0` as one, and ignoring `-`, `_` and `.`. `dlmkit` and the existing project `dimkit` read the same under this rule, so PyPI is expected to refuse `dlmkit`. The import name can stay `dlmkit`; the places that another name changes are listed below.
- [ ] Make the repository public (the checks below). The page on PyPI links to files of the repository at the version's tag, and `release.yml` does not upload from a private repository.
- [ ] On GitHub, create the environment `pypi`, limit it to tags matching `v*`, and require the owner's approval.
- [ ] On PyPI, with two-factor authentication on, add a pending publisher in the account's "Publishing" page: the settled name, owner `nishide-dev`, repository `dlmkit`, workflow `release.yml`, environment `pypi`. It does not reserve the name, and it expires after 30 days without an upload.
- [ ] Set the repository variable `PYPI_PUBLISH` to `true`.

Then release a new version. The tags up to `v0.5.0` hold the earlier workflow and a long description with relative links, so they are not uploaded.

### Places that hold the name of the distribution

With another name, change these. `import dlmkit` and the directory `src/dlmkit` stay.

- `pyproject.toml`: `name`, and the extra `eval` (`dlmkit[lm-eval]`). Then run `uv lock`.
- `src/dlmkit/_optional.py`: the message that names the extra to install. The same text is expected by `scripts/check_wheel.sh`, `tests/test_optional.py`, `tests/test_import_boundary.py` and `tests/evaluation/test_mauve_arguments.py`, and the target of the alias extra by `tests/test_packaging.py`.
- Look-ups of the installed version, `importlib.metadata.version("dlmkit")`: `scripts/check_dist.sh`, and `scripts/check_wheel.sh` twice (the comparison with `dlmkit.__version__`, and the list of versions printed at the end).
- Look-ups through a list of names that holds `dlmkit`, in `tests/models/ports/` (`diffusion_gemma_validation.py`, `flung_validation.py`, `sigma_validation.py`) and `experiments/` (`duo_owt_bound/run.py`, `mdlm_owt_bound/run.py`, `publisher_agreement/duo_bound/cross_check.py`, `remdm/run.py`, `sedd_zero_shot/run.py`, `zero_shot/run.py`). Most of these catch the missing distribution, so they do not fail: they record no version of DLMKit.
- File names of the built distributions: `scripts/check_wheel.sh` (`dlmkit-*.whl`), and `tests/test_packaging.py` (`dlmkit-*.whl`, `dlmkit-*.tar.gz`, `dlmkit-<version>.dist-info/`, and the top directory of the source distribution). In these names a `-` of the distribution's name becomes `_`.
- `.github/workflows/release.yml`: the URL of the environment `pypi`.
- The install commands in `README.md`, `docs/README-ja.md` and `docs/index.md`, and the name of the distribution in `docs/licensing.md` and `CLAUDE.md`.

### Installation text, in the first version on PyPI

The documents say that DLMKit is not on a package index, which is true until the first upload. The README of the uploaded version becomes its page on PyPI, so change the text in the release PR of that version, and merge the PR only when everything above is done. If the upload fails, put the text back until it succeeds. Replace that sentence and the two commands in "Installation" of `README.md`, `docs/README-ja.md` and `docs/index.md` with the following (`<name>` is the settled name), and drop the tags from step 1 of the release procedure.

````markdown
DLMKit needs Python 3.11 or later.

```bash
uv add <name>                          # in a uv project
pip install <name>                     # or with pip
pip install "<name>[accelerate,peft]"  # with extras
```

On Linux, PyPI's torch is a CUDA build of several gigabytes with its libraries. For
another build, such as CPU only, install torch from
[PyTorch's index](https://pytorch.org/get-started/locally/) first, or in a uv
project set [the index of torch](https://docs.astral.sh/uv/guides/integration/pytorch/).
````

## Checks before making the repository public

Before the first publication, finish the following.

- [ ] **Move CI off the self-hosted runner on the shared machine.** Move it to GitHub-hosted runners or to isolated, disposable runners, so that the code of external PRs never runs on the shared machine. `ci.yml` and `release.yml` now name GitHub-hosted runners only. This is done when a run of `main` has passed there and the self-hosted runners are removed from the repository's settings: while one is registered, a PR can change the workflow to use it.
- [x] **Pin the workflow actions by commit SHA.** Write `actions/checkout` and `astral-sh/setup-uv` with full commit SHAs, not version tags, and keep the version in a comment, because tags can be moved.
- [ ] **Switch on private vulnerability reporting when the repository becomes public.** `SECURITY.md` sends reports there, and they cannot be made until it is on.
- [ ] Check that the tracked files, issues and PRs contain no records of internal work and nothing machine-specific.
