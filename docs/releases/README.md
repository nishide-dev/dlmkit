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
3. Pass the pre-commit check (the command in `CLAUDE.md`), open a PR, and merge it into `main` with a merge commit.
4. Put an annotated tag on the merge commit on `main`, and push it. Replace `0.1.0` in the following example with the version being released.

   ```bash
   git switch main && git pull
   git tag -a v0.1.0 -m "v0.1.0"
   git push origin v0.1.0
   ```

5. Pushing the tag runs `.github/workflows/release.yml`, which checks that the tag matches the package version and that `docs/releases/<tag>.md` exists and is not empty, and then creates the GitHub release with that file as its body. If any of these does not hold, it fails without creating the release.

## Checks before making the repository public

Before the first publication, finish the following.

- [ ] **Move CI off the self-hosted runner on the shared machine.** Move it to GitHub-hosted runners or to isolated, disposable runners, so that the code of external PRs never runs on the shared machine. The current `ci.yml` and `release.yml` run on a self-hosted runner on the shared machine (label `dlmkit-ci`).
- [x] **Pin the workflow actions by commit SHA.** Write `actions/checkout` and `astral-sh/setup-uv` with full commit SHAs, not version tags, and keep the version in a comment, because tags can be moved.
- [ ] **Switch on private vulnerability reporting when the repository becomes public.** `SECURITY.md` sends reports there, and they cannot be made until it is on.
- [ ] Check that the tracked files, issues and PRs contain no records of internal work and nothing machine-specific.
