# Development

This page is for contributors: how to set up the repository, run the checks and tests, check the wheel, build the documentation site, and draw its figures. The rules for
changes and pull requests are in
[CONTRIBUTING.md](https://github.com/nishide-dev/dlmkit/blob/main/CONTRIBUTING.md).

## Setup and checks

DLMKit is developed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/nishide-dev/dlmkit.git
cd dlmkit
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest -n 24
```

The tests that need an extra live in `tests/extras/<name>` and are skipped when
its libraries are missing; with
`DLMKIT_TEST_EXTRAS=accelerate,datasets,lightning,lm-eval,mauve,peft` (as in
CI) such a skip fails the run. The torchao tests run with
`DLMKIT_TEST_EXTRAS=torchao uv run --group torchao pytest tests/extras/torchao`.
The DDP test starts two processes; `-m "not ddp"` deselects it.

The code examples of the documents are run by the tests (`tests/test_docs.py`):
a block fenced `python` runs, the blocks of one document in order in one
namespace; `python extra=<name>` blocks run in the tests of `tests/extras/<name>`;
`python downloads` blocks (published weights from the Hub) and `python planned`
blocks (an API not implemented yet) are compiled and reported as skipped.

## The wheel

`bash scripts/check_wheel.sh` builds the wheel, installs it without extras into a
fresh environment and imports it (`--python 3.15` for another Python, `--lowest`
for the lower bounds of the required dependencies).

`bash scripts/check_wheel.sh --lowest --tests` installs the wheel with the extras
`accelerate`, `datasets`, `lightning`, `lm-eval` and `peft` instead, every requirement at
its lowest declared bound (the transitive dependencies are the resolver's
choice; pytest and pytest-xdist at their locked versions), checks that each
pinned version is the installed one, and runs the tests of the models and
methods against it from the repository's root: `tests/baseline`, `tests/methods`,
the files of `tests/models` that the script lists, the samplers' contracts
(`tests/samplers/test_sampler_contracts.py`), their evaluation and
extras tests (the DDP tests and the blocks of the extras
on the pages `concepts/methods.md` and `guides/train-and-sample.md` included), the
examples of these two pages and of the model pages that show a small model,
`tests/test_shortest_decimal.py` (the reading of a stored float32 scalar that
`BD3LM` uses), `tests/test_copies.py` (the helper that gives each
side of a comparison its own inputs), `tests/models/test_elf_configuration.py`
(the order of `ELFConfig`'s checks),
`tests/models/test_published_checkpoints.py` (the class, the method and the
sampler of every published checkpoint of the documented table), and
the tests of the training collator (`tests/data/test_collator.py` and, with rows
of a `datasets.Dataset`, `tests/extras/datasets/test_collator_datasets.py`).
It also runs the files that use a dependency in a way none of these does:
the GPT-2 scorer and its text features, also with accelerate's hooks; packing in
`Dataset.map`; the initialisation of missing weights; a user's own network; the
sharing of custom code; the setting of the attention implementation; an
adapter's directory given to `from_pretrained`; and the evaluation callbacks of
`Trainer` and Lightning and the resumed runs of `Trainer`.
`tests/test_installed_package.py` checks that `dlmkit` is imported from that
environment, not from `src/`, in the test process and in a process it starts
(the run removes `PYTHONPATH` and the like from the environment). A skipped
test, none selected, or a listed test file or directory none of whose tests
ran fails the check (read from pytest's JUnit report). CI runs it in the
job `lowest`.

The marker `recorded_environment` is carried by the models' comparisons
with the baseline of `tests/baseline`: the comparison of the models with
its records (`weighted.json`), whose initial weights are drawn from a recorded
recipe, and the comparisons of the whole evaluation records, conditions
included, with two older records there. In any other environment, only the
integrity of the records is checked, and none of their computations. Three more
tests compare with the records what gives the same outputs by another path: the
samplers' step forms, the losses with gradient checkpointing, and SEDD's weights
in the layout of `sedd-noeos-owt`; and one compares the batches that
`DiffusionTrainer` passes on. `WEIGHTED_COMPARISONS` in the root `conftest.py`
names these and the two of the evaluation records, so that the strict run
requires them.
They are bit for bit, and they run only when every item of the record's environment (library
versions, torch's build, the BLAS and parallel libraries, the CPU capability)
is the one here, and skip otherwise; bitwise equality is not expected across
torch versions. The lower-bound check deselects them. The comparisons
of the publisher-named FLUNG and Nemotron-Labs-Sigma networks with the
outputs recorded from their publishers' code
(`tests/models/test_flung_network.py`, `tests/models/test_sigma_network.py`) carry
the marker for the same reason: the hashes were not reproduced under the lowest
declared torch. Each skips unless every item its references record (the library
versions and the number of threads among them; the CPU capability for FLUNG
only) is the one here. So do the tiny runs of the tool that compares the two
models with their publishers' code on the published weights
(`tests/models/ports/test_8b_validation.py`; the library versions, the
CPU capability and the default dtype), which were not tried under other
versions.

The lower-bound check runs the models' other comparisons with records:
those with the goldens of `tests/golden` (bit for bit under the recorded torch
release, and within the tolerance measured across torch releases under
another, see `tests/golden/README.md`) and with the recorded LLaDA samples
(integer tokens, numbers of model calls and generator draws, compared
exactly). They pass at the declared lower bounds and at the locked versions;
that is not a promise for the versions in between. Other comparisons with
goldens in the repository carry no marker and are not among these tests. `tests/baseline/test_recorded_environment.py` checks explicit
lists: the comparisons with the baseline and the FLUNG and Nemotron-Labs-Sigma comparisons carry
the marker, and the twenty-two functions of the goldens and the LLaDA samples do
not. It does not discover a new comparison with records.

If raising a lower bound changes an exact LLaDA sample or moves a golden past
its tolerance, the lower-bound check fails with an ordinary assertion failure.
Investigate the mismatch and decide deliberately: a future lower bound need
not reproduce the recorded tokens, and marking the comparison
`recorded_environment` again (and moving it out of the list of the guard) is
such a decision, to be stated in the pull request, not a silent fix.

Measured at commit `9a3112e` on the CPU with Python 3.11: 4691 tests passed,
none failed and none was skipped, with torch 2.7.0, transformers 5.24.0,
safetensors 0.8.0, huggingface-hub 1.31.0, PyYAML 6.0.1, accelerate 1.15.0,
datasets 5.1.0, lightning 2.5.0, lm-eval 0.4.13 and peft 0.22.0. Not run at the lower bounds:

- The comparisons marked `recorded_environment`: 129 tests of the listed files,
  deselected by the marker, so they appear in the report neither as passed nor
  as skipped.
- The test files that `NOT_AT_THE_LOWER_BOUNDS` in
  `tests/test_packaging.py` names, with the reasons: the torchao tests, the
  tests of the `published_gate*.py` harnesses, the files that need published
  weights or records that are not in the repository, the MAUVE tests (the extra
  is not installed), the files that compare bit for bit with outputs recorded
  from the publishers' code under another torch release, and
  `tests/models/test_backbone_attention_arguments.py` and
  `tests/models/test_structured_attention.py`, eight of whose bit-for-bit
  comparisons fail with torch 2.7.0 by the rounding described in
  [Validation](validation/training.md).
- The two tests named `test_the_kept_reference_gives_the_ignored_tensors_digests`,
  in `tests/models/ports/test_flung_8b_validation.py` and
  `tests/models/ports/test_sigma_8b_validation.py`. They check the digests that
  `compare_8b.py` pins against records that are not in the repository,
  and are skipped without them; the check does not list these two files.
- The other test files of `tests/evaluation`, `tests/extras`, `tests/models` and
  `tests/samplers`, which `NOT_CHOSEN_FOR_THE_LOWER_BOUNDS` in
  `tests/test_packaging.py` lists by the reason they were left out: they pass at
  the lower bounds (4,616 tests, run once by hand at commit `cc60083`), and
  what they use of the dependencies is also used by a file that is run, or is
  only torch's arithmetic. A new test file of these directories fails
  that test until the script or one of the two lists names it.
- `tests/test_packaging.py`: checks of the repository and of the built
  distributions, among them the guard of the lower-bound check's list of tests.
  The check does not list it.

`bash scripts/check_dist.sh WORK_DIR` builds the two files that a release uploads
to a package index, the source distribution and the wheel built from it, checks
their metadata and long description with twine, and installs each into a fresh
environment, where a tiny model takes a training step and is sampled. It uploads
nothing. `WORK_DIR` must not exist yet; the script leaves it in place, with the files
in `WORK_DIR/dist`. The long description is `README.md` with its relative links
pointed at the version's tag on GitHub (`pyproject.toml`), so links in `README.md`
stay relative. The build rewrites only two relative forms, inline
Markdown links without a title and `<img src="path" ...>` tags; write the links and
images of `README.md` in these forms.
`tests/test_packaging.py` renders the built long description and fails if a link or
image of any form is still relative. It does not open the URLs, check the section
after `#`, or show how the package index displays the page.

## Continuous integration

`.github/workflows/ci.yml` runs for every pull request and every push to `main`, on
GitHub-hosted runners (`ubuntu-latest`), without a GPU, secrets or downloads from the
Hugging Face Hub. Its jobs are independent of one another, except the last two:

| Job | What it runs |
|---|---|
| `lint` | ruff, ruff format and ty |
| `test` | the tests outside `tests/extras`, in three shards |
| `extras` | `tests/extras`, then the torchao tests |
| `wheel` | `scripts/check_wheel.sh` on Python 3.11, on Python 3.15 and with `--lowest`, and `scripts/check_dist.sh` |
| `lowest` | `scripts/check_wheel.sh --lowest --tests` |
| `docs` | the documentation site, built and checked |
| `passed` | nothing of its own: it fails unless all the jobs above succeeded, so a rule for `main` needs to name only this one |
| `deploy` | on `main` only, after `passed`: the site ([Deployment](#deployment)) |

**The shards** are lists of directories in `ci.yml`, chosen so that they take about
equally long. `tests/test_workflows.py` fails if a test file is in none of them
or in two, so a new directory of tests must be added to one.

**The environment** comes from `scripts/install_cpu.sh`: the versions of `uv.lock`,
but the CPU build of torch, without the CUDA libraries. The script changes `.venv`;
`uv sync --all-extras` puts the locked environment back. The tests run in 4
workers of one thread each, the number of processors of the runner. uv's cache is
kept between runs, one for each `uv.lock`, and only runs of `main` save it.

CI sets `MKL_CBWR=COMPATIBLE`, which makes MKL use one code path on every CPU. On
one of its other paths, probably the one that MKL chose on a runner, the last bits
of a result depend on where the weights lie in memory, so a model read back from a
file did not match the saved one bit for bit.

**What CI does not check.** The runners do not have the CPU on which outputs were
recorded, and not all have the same one. So CI

- compares the goldens of `tests/golden` within their tolerance, not bit for bit
  (`DLMKIT_GOLDEN_TOLERANT=1`);
- leaves out the tests marked `recorded_cpu`, most of which compare the FLUNG and
  Nemotron-Labs-Sigma networks and samplers bit for bit with outputs of their
  publishers' code;
- skips or leaves out the comparisons with the records of `tests/baseline`, which run only in the
  recorded environment.

The maintainers run all of these before a release, on a machine with the recorded
environment. The variable makes the run fail if a required comparison with the
records of `tests/baseline` does not run; it does not require the other two kinds:

```bash
uv sync --all-extras
DLMKIT_BASELINE_STRICT=1 uv run pytest -n 24
```

This run refuses to start while `DLMKIT_GOLDEN_TOLERANT=1` is set.

On a CPU without AVX-512, run the tests as CI does. Use as many workers as the
machine has cores:

```bash
MKL_CBWR=COMPATIBLE DLMKIT_GOLDEN_TOLERANT=1 uv run pytest -n 4 -m "not recorded_cpu"
```

**Pull requests from forks** run the workflow of the pull request with a token that
can only read, and without secrets. They can read the caches of `main`; a cache that
such a run saves is seen by that pull request only. They cannot publish the site or
a release.

## The documentation site

The documentation site (https://nishide-dev.github.io/dlmkit/) is built with
[Zensical](https://zensical.org/) from the documents under `docs/` and the
docstrings, with the settings in `zensical.toml` and the dependency group
`docs`. `zensical serve` previews it at http://localhost:8000 and rebuilds it
on changes; `zensical build` writes the static site to `site/` and fails on
broken links, missing anchors and API references that do not resolve (strict
mode). Strict mode does not see Markdown that renders wrongly without breaking
a link, so `scripts/check_site_html.py` then reads the pages of a fresh
`zensical build --clean` (it does not notice a stale `site/`) and fails on a
line shown as text that starts with a list marker or a code fence, and on a page
whose numbers of code blocks and headings differ from its source's. Text meant
to start a line with a marker is reported too; each finding says what to do (put
it in a code span or rephrase it). The source counter understands ATX headings
and fences of backticks or tildes, also in list items, but not fences in
blockquotes, setext headings, raw HTML headings or indented code blocks; the
documents avoid these, and a test refuses the first three (a setext heading
inside a blockquote is not detected at all). On the API reference
pages, whose headings and code blocks come from the docstrings, only the text is
checked. CI builds and checks the site for every pull request and publishes it
from `main`.

```bash
uv run --only-group docs zensical serve
uv run --only-group docs zensical build --clean
uv run --only-group docs python scripts/check_site_html.py
```

### Colours, patterns and the logo

The site's look is five colours: cream `#FFF0DC`, orange `#FF8F2B`, red
`#E8382C`, blue `#1F4BFF` and near-black `#07080F`, joined by an ordered dither
of square pixels. The other values in `docs/stylesheets/extra.css` are shades of
these. Each scheme gives the colours by role:

| Role | Light scheme | Dark scheme |
|---|---|---|
| Page, text | cream, near-black | near-black, cream |
| Links, the current page in the navigation | blue | orange |
| Title of an admonition | cream on blue, near-black on orange or red, cream on near-black | the same, except near-black on cream |
| Code | dark shades of blue, orange and red | light tints of the same |

- Orange is never text on the light ground (2.03:1), and blue never on the dark
  one (3.33:1). In the light scheme orange is a fill under near-black text or
  part of a pattern. The logo is the exception, below.
- No text is put on a dithered pattern, only on a flat colour.
- There is no green: inserted and deleted lines of a diff are a blue and a red
  tint, and keep their signs.

`scripts/check_site_contrast.py` reads the colours from the stylesheet and
prints the contrast ratio of each pair in its list; a pair below 4.5:1 for text
and code, or 3:1 for outlines and icons, fails. The list is written by hand, so a
rule that puts a colour on a new ground needs a new pair, and the script does not
notice a missing one. It does notice a new colour: a `--dlm-` colour declared
in `:root` or in a scheme must be in a pair, and other rules may only refer to
those. A `--dlm-` property holds a six-digit `#rrggbb`, exactly
`var(--dlm-name)`, a `url(...)`, or one number or length; anything else there
(`rgba()`, `color-mix()`, a gradient, a named colour, `transparent`,
`currentColor`, `inherit`, a three-digit `#rgb`) is an error. Values written
directly in ordinary CSS properties are not checked. Nor does the script compute
the theme's own colours (the search dialog), colours with an opacity, or the
colours of images (the logo and the patterns). `tests/test_docs_site.py` runs
the check.

`scripts/make_site_art.py` draws the logo (the large word, the small cut for the
header, the mark and the favicon) and the patterns (the wave of the home page,
the bands and the strips) into `docs/assets/`. The pictures are not edited by
hand: change the script, run it, and commit both; a test compares the committed
files with what the script draws.

```bash
python scripts/check_site_contrast.py
python scripts/make_site_art.py
```

The large word is for about 60 pixels of height and more. In the header, at 24
pixels, its dither would blur, so there each letter has one flat colour in the
order of the gradient.

The logo is drawn as an image and does not follow the rules for text: WCAG asks
no contrast of a logotype. In both cuts, on the light ground, orange is 2.03:1
and red 3.72:1; on the dark ground, blue is 3.33:1. The images have the name
`DLMKit` as their alternative text.

The READMEs start with a centred header: the large word as the title, the
tagline, a row of links, a row of badges and a band. The title is written once,
as the logo's alternative text. The badges (`docs/assets/readme/`) are drawn by
the script too and name facts of `pyproject.toml`; a test compares them. No
badge comes from a badge service, so the READMEs load no image from one.

Each image there is one plain `<img>`, without a `<picture>` element. The file
has the colours for a light ground and a style that changes them when the
viewer's system or browser asks for a dark scheme. It cannot follow the theme
chosen in GitHub's own settings: where that differs from the system's scheme, the
images have the colours for the other ground, and the near-black or cream part of
the word is hard to see.

The READMEs refer to these images by relative paths. These resolve in the repository,
but not in the sdist, which holds `README.md` without `docs/`. In the package's
metadata the build makes them absolute ([The wheel](#the-wheel)).

The templates in `overrides/` hold the logo of the header, the top of the home
page and the bands. The first lines of each say what differs from the theme.
`partials/header.html` is a changed copy of the theme's file, so
[THIRD_PARTY_NOTICES.md](https://github.com/nishide-dev/dlmkit/blob/main/THIRD_PARTY_NOTICES.md)
lists it: update the version and the commit there, and in the file, when the theme
is upgraded.

### Deployment

The CI job `deploy` publishes the site only from the run of the commit that is
the head of `main` when the job starts; a run of an older commit publishes
nothing. If the head's run fails or is cancelled (or cannot read the head of
`main`), the site stays at an older commit until that run is re-run, on GitHub or
with `gh`: a failed run by re-running its failed jobs
(`gh run rerun <run id> --failed`), a cancelled run by re-running the whole
run (`gh run rerun <run id>`).

## Figures

`scripts/make_figures.py` draws the figures of the documents into
`docs/assets/figures/`, in the manner of the logo and the patterns, whose dither,
pixel letters and SVG writer it uses: unit squares on a grid 172 squares wide,
no random numbers, the same bytes every time. The SVGs are not edited by hand:
change the script, run it, and commit both.

```bash
python scripts/make_figures.py
```

**On a page.** A figure is part of the page, not an image beside it, because an
`<img>` has neither the site's typeface nor the scheme chosen on the site. The
page includes the file with the extension `pymdownx.snippets`: a
`<figure class="dlm-figure">` holds the line `--8<-- "forward-process.svg"`, alone
and not indented, and then a `<figcaption>`, as in `docs/concepts/index.md`.

A missing file fails the build. GitHub's view of the document shows the line of the
snippet and the caption, not the figure. The caption is HTML, not Markdown, and
says what the picture alone cannot: the configuration shown, and what was chosen by
hand.

**Rules.**

- Pixel letters are for tokens and titles, and have capitals only. Every other label
  is text in the site's typeface, whose width the script cannot know: leave room, and
  look at the built page at both widths.
- A colour is a role of the stylesheet (`fg`, `accent`), so a figure follows both
  schemes. There is one accent; red is for a third state that needs it. A new pair of
  colours goes into `scripts/check_site_contrast.py`.
- States never differ by hue alone: a mask has no letter, a redrawn token is
  inverted, and noise is the density of the dither. No label is put on a dither.
- `docs/stylesheets/extra.css` shows a figure at two pixels a square (344 pixels
  wide), and at three (516) where the window is at least 44em wide. Other widths would
  make the dither uneven, as a browser zoomed by a broken factor does a little.
- A figure says what the code does. `tests/test_docs_site.py` compares the
  block-sampling figure with the calls of the sampler, runs the calls written in the
  figure of the model, the method and the sampler, and checks that the committed
  files are the script's, that each is on a page with a name and a caption, and that
  it loads nothing.

## Releases

The release notes and the release procedure are in
[docs/releases/](https://github.com/nishide-dev/dlmkit/blob/main/docs/releases/README.md)
on GitHub (they are not part of this site).
