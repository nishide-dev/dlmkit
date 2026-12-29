# Contributing to DLMKit

Bug reports, questions and pull requests are welcome. Report a vulnerability
privately, as [SECURITY.md](SECURITY.md) says, not in an issue. Issues and pull
requests may be written in English or Japanese.

## Before you start

- **A bug:** open an issue with the version, a short script that shows it, and
  what you expected.
- **A change of the design** (a new public name, a changed behaviour, a new
  model family or dependency): discuss it in an issue before writing the code.
  [Concepts](docs/concepts/index.md) explains the present design, and
  [Adding a port](docs/models/adding-a-port.md) the steps for a published model.
- **A small fix:** a pull request is enough.

## Setup and checks

DLMKit is developed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/nishide-dev/dlmkit.git
cd dlmkit
uv sync --all-extras
```

Run these before each commit. `-n` is the number of worker processes; on a
machine with fewer than 24 cores, pass a smaller one:

```bash
uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest -n 24
```

Some tests compare bit for bit with outputs recorded on a CPU with AVX-512, and
fail on other CPUs. On a CPU without AVX-512, run the tests as CI does, with as
many workers as the machine has cores:

```bash
MKL_CBWR=COMPATIBLE DLMKIT_GOLDEN_TOLERANT=1 uv run pytest -n 4 -m "not recorded_cpu"
```

The tests run on the CPU. Those that need published weights, or the whole
environment in which some outputs were recorded (such as the versions of the
libraries), are skipped where these are missing.
[Development](docs/development.md) covers the tests of the extras, the checks of
the wheel and of the files that a release uploads, the documentation site and its
figures.

## Code, tests and documents

- Write code, comments, documents and commit messages in English. The Japanese
  README (`docs/README-ja.md`) is the exception: it keeps the headings and code
  blocks of `README.md`, so change both together.
- When behaviour changes, write the failing test first. Tests fix their random
  seeds and raise no new warnings.
- Fix what ty reports. Where that is not possible, suppress one place with
  `# ty: ignore[<rule>]` and a comment that gives the reason.
- Change the documents, whose Python examples the tests run, together with the
  code, and add what users will notice to `docs/releases/unreleased.md`.
- In code and configuration, give the reason itself rather than the number of an
  issue or a pull request (a test checks this).
- Do not commit weights, datasets, credentials, or paths and names of your
  machine.

## Code from elsewhere

Write from the papers' formulas and from descriptions of behaviour. Code under a
licence compatible with Apache-2.0 (Apache-2.0, MIT, BSD) may be adapted if the
source file names its origin (repository, commit, file), licence and copyright
notice, and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists it. Code
without a licence, or under non-commercial, research-only or copyleft terms, is
not copied, not even in paraphrase. [Licensing](docs/licensing.md#reference-implementations)
has the full policy; ask in an issue if you are unsure.

## Commits and pull requests

- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/)
  with a scope, such as `fix(samplers): ...` or `docs(guides): ...`. The types
  are `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci` and
  `build`. End the subject with `(#N)` if an issue belongs to it.
- Work on a branch and open a pull request against `main`. Say what changes, why,
  how you checked it, and what you did not check.
- Pull requests are merged with a merge commit, never squashed or rebased,
  because the validation pages cite commit hashes.

DLMKit is licensed under the [Apache License 2.0](LICENSE). As its section 5
says, a contribution you submit is under the same licence unless you state
otherwise.
