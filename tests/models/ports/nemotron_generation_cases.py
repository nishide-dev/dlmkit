"""The fixed cases of the comparison of ``NemotronDiffusionSampler`` with the
generation routine of Nemotron-Labs-Diffusion's publisher (its
``generate``), written down before any comparison run.

Read by both sides: the recording script
(``generate_nemotron_generation_references.py``, run with the publisher's code
in a throwaway environment) and the comparison script
(``compare_nemotron_generation.py``, run in this repository's environment).
It imports nothing beyond the standard library, so that it loads in both.

What is fixed here, and must not change once a set has been run (a change
means a new set, compared from scratch):

- the checkpoint, its revision, the SHA-256 of its safetensors file (the
  Hub's LFS record) and the MD5 of the publisher's code files;
- the versions of torch and transformers on both sides, the threads, the
  attention implementation, the dtype and the device of each set;
- the prompts (chat-template questions) as exact token ids;
- the settings: block length, threshold, temperature (and the seed of a
  positive temperature), new tokens, EOS id;
- the runs of each set, which settings are primary (temperature 0) and which
  secondary (a positive temperature);
- the required cases and how each is expected to arise naturally.

Each fixed set has its own pinned commit, the values set at run time:
``CPU_COMMIT``, ``CPU_2_COMMIT``, ``GPU_EXPLORATORY_COMMIT``,
``GPU_CONFIRMATION_COMMIT`` and ``GPU_CONFIRMATION_2_COMMIT``
(``pinned_commit``). Before a set is recorded and
compared, its pin is set to the commit whose library code is compared, in a
commit of its own. Both scripts then refuse to run that set unless this file
and the tooling are committed and unchanged since its pin, except for the
pins themselves and, for the sets other than ``gpu-confirmation``,
``GPU_CONFIRMATION_CRITERION`` (``nemotron_generation_guard.py``); the
comparison also refuses when the library (``src/``) or the lock file differ
from the set's pin. So the library may move between sets, and setting the
GPU criterion after the exploratory run leaves the CPU and exploratory
records valid. Each record carries a digest of its set's definition, and
neither script adds to or compares against a set whose stored digest
differs from the current one.

Adding the second CPU set changed this file and the tooling after the first
CPU set's pin, so both scripts now refuse to run ``cpu``; it has been
recorded and compared and is never run again. Its committed records stay
checked against its digest, which covers only its own runs and is unchanged
by the addition.

The GPU part has two disjoint sets: an exploratory one, run first and
published whatever it shows, and a confirmation one, whose criterion is fixed
(``GPU_CONFIRMATION_CRITERION``) after the exploratory run and before the
confirmation run. The CPU sets have a criterion fixed now
(``CPU_STRICT_CRITERION``). The GPU criterion was fixed after the exploratory
set's records were made, before the confirmation set is pinned; it was
chosen after seeing those records (``GPU_CONFIRMATION_REPORTING``).

Every run is one row (the routine's batch behaviour is not reproduced by
design), with EOS 11 given to both sides.

The second CPU set (``cpu-2``)
------------------------------

The first CPU set (``cpu``) has been recorded and compared; its records, its
pin and its result (a fail of the strict criterion, in its two runs with
``block_length = 1``) are kept as they are and are never run again. Since
then the port passes a cached call of one position, which may attend to
every key, to attention without a mask. ``cpu-2`` is defined after that
change and before any run of the set under the fixed procedure, under the
same procedure and the same strict criterion as ``cpu``. Two of its runs
had already been replayed in development with the changed port (see
``replayed`` below); none of the others has been run in any form.

Purpose: to test, on cases fixed before any fixed-procedure run of the set,
whether the strict criterion is met, in particular at block length 1, and
that nothing else regressed (the behavioural classes, reported separately,
over every primary setting of the first set).

Choices, and why:

- Independence from development. The two runs of the first set that failed
  the criterion, ``capital-seed1-64`` and ``colors-seed1-64``, were replayed
  during the investigation of the failure and after the change, so their
  outcome is already known informally. They are included, so that the set
  shows them under the fixed procedure, and marked in ``replayed`` as
  replayed in development before this set was fixed. The set's evidential
  weight rests on four new prompts (``spider``, ``gold``, ``ocean``,
  ``evens``) that no set and no development case has run in any form: they
  were only tokenized, with the tokenizer class and chat template the
  recording uses (``check_prompts``), when this set was written.
- Block length 1 on every new prompt (``seed1``), since that is where the
  first set failed; on the three short answers it is expected to end by an
  EOS seed, and on the long list to make about 64 calls of one position, more
  than any run of the first set.
- Every other primary setting on new prompts at least once: ``card`` on
  ``spider`` and ``evens``, ``eval`` on ``gold`` and ``evens``, ``count`` on
  ``ocean`` and ``evens``, ``seed2`` on the three short answers (as in the
  first set, three short answers at ``seed2`` for an EOS seed with
  ``block_length > 1``). ``evens`` takes the three block settings that the
  first set ran on its long list, so that the long answer is covered as in
  the first set.
- One secondary run, ``spider-seed1_t05-64``: temperature 0.5 at block
  length 1 on a new prompt (the first set had no positive temperature at
  block length 1). Its classification follows the same rules as every
  positive temperature: no numerical explanation is attempted.
- 64 new tokens, one row, EOS 11, temperature 0 without a seed for the
  primary settings, as in the first set; 16 runs in all.

The required cases (``REQUIRED_CPU_2``) are expected to arise as in the
first set; one that does not arise is reported as not run.

How the result will be reported (``CPU_2_REPORTING``), fixed before any
fixed-procedure run of the set: "CPU, second set: pass" only if, for every
run of the set (the secondary run and the two replayed runs included), in
the cached form, the sampler's calls pair with the routine's throughout (at
least one pair, no divergence, and no unmatched call other than the
routine-only calls expected by design) and every paired call has the whole
logits tensor equal bit for bit (the comparison's ``strict.passed``);
otherwise "CPU, second set: fail", a divergence or an unexpected unmatched
call included. The behavioural classes are reported separately and do not
decide it. A required case that does not arise naturally is reported as not
run. The first set's "fail" stays in the report beside it, whatever this
set gives.

The second GPU confirmation set (``gpu-confirmation-2``)
--------------------------------------------------------

The first GPU confirmation set failed its criterion; that verdict stands.
Since then the port passes a structure that allows every key, and a causal
one, through transformers' own mechanisms rather than as an additive bias, so
that its cached calls reach the attention with the arguments the routine's
calls give it. ``gpu-confirmation-2`` is defined after that change (its pin
must have the change, ``GPU_CONFIRMATION_2_AFTER``, among its ancestors) and
before any run of it, with its criterion (``GPU_CONFIRMATION_2_CRITERION``)
and its reporting (``GPU_CONFIRMATION_2_REPORTING``): the cached form decides
by the strict bitwise rule, as on the CPU; the uncached form is reported
only.

Choices, and why:

- Three new prompts that no set and no development case has run in any form:
  two short answers expected to end by EOS (``planets``, ``freezing``) and a
  long list expected to reach its last block without one (``triples``). When
  this set was written they were only tokenized, with the tokenizer class
  and chat template the recording uses (``check_prompts``), in the
  recording's environment, without loading a model; nothing was generated
  from them.
- ``card``, ``eval`` and ``count`` on each prompt; ``seed2`` on the two short
  answers (an EOS seed with blocks of two positions, the commit calls of two
  positions); ``seed1`` on ``planets`` (calls of one position): 12 primary
  runs at temperature 0, with 128 new tokens for the short answers and 256
  for the list. Every route of the criterion and every required ending is
  expected to arise, though none is certain: a route or ending not observed
  makes the set inconclusive, and the set is never enlarged or changed after
  its pin.
- Two secondary runs, ``card_t05`` and ``eval_t05`` on ``planets``, reported
  only.
- The determinism probe repeats ``triples-eval-256`` (many block and commit
  calls) once on each side in the same process; it is reported only.
- The attention kernels of the first call of each route are recorded on each
  side from a separate profiled replay, so that profiling cannot touch the
  compared logits; they are diagnostics, never read by the judgement.
"""

from dataclasses import dataclass, field

NAME = "nemotron-labs-diffusion-8b-instruct"
REPOSITORY = "nvidia/Nemotron-Labs-Diffusion-8B"
REVISION = "16c67f0560b912e93e0cabb6e0c4f5c3086d95fc"
# The SHA-256 of each safetensors file at the revision, as the Hub records it
# (the LFS object id of the file listing at that revision).
WEIGHTS_SHA256 = {
    "model.safetensors": (
        "14de6f8fee56e551a397b692f962bd5acb108e9f86cf86413de15326f3359384"
    ),
}
# The publisher's code files at the revision, read before the runs.
CODE_MD5 = {
    "modeling_nemotron_labs_diffusion.py": "4889454846505050bac5337639b525ee",
    "modeling_ministral.py": "984c4cf59a96737a8107c4ba1e122619",
    "configuration_nemotron_labs_diffusion.py": "becb304df2bbccc7415fd485f9fe847b",
}
# The routine compared: ``generate`` of the publisher's model class, with
# ``causal_context=True`` and no thinking budget (its defaults).
ROUTINE = "generate of modeling_nemotron_labs_diffusion.py at the revision"

EOS_TOKEN_ID = 11
MASK_TOKEN_ID = 100

# The publisher's side: the transformers of the published config.json and
# the torch of this repository's lock file. This repository's side: its lock
# file. Python 3.11 on both.
PUBLISHER_ENVIRONMENT = {"python": "3.11", "torch": "2.15.0", "transformers": "5.0.0"}
DLMKIT_ENVIRONMENT = {"python": "3.11", "torch": "2.15.0", "transformers": "5.26.0"}
ATTENTION_IMPLEMENTATION = "sdpa"

# The library commit under comparison for each fixed set; each is set
# before its set is recorded and compared (see the module's docstring).
CPU_COMMIT: str | None = "a6a4f1790523f2efa9df1168fb3224198af04551"
CPU_2_COMMIT: str | None = "1b236e0248f3bc1a5d77f1cd4df41513f1377e44"
GPU_EXPLORATORY_COMMIT: str | None = "2715df8e64294b1415e68c02f9f6cc75d192a812"
GPU_CONFIRMATION_COMMIT: str | None = "da5539b0061a12311731bc6a2cba488b9f2b1010"
GPU_CONFIRMATION_2_COMMIT: str | None = None
PIN_NAMES = (
    "CPU_COMMIT",
    "CPU_2_COMMIT",
    "GPU_EXPLORATORY_COMMIT",
    "GPU_CONFIRMATION_COMMIT",
    "GPU_CONFIRMATION_2_COMMIT",
)
# The second GPU confirmation set tests the port as changed to pass a
# structure that allows every key, and a causal one, through transformers'
# own mechanisms: its pin must have this commit (the merge of that change)
# among its ancestors.
GPU_CONFIRMATION_2_AFTER = "22e2a5f5878efc0a883baaf4504bf8a02aff1b36"


@dataclass(frozen=True)
class Prompt:
    """A user question through the checkpoint's chat template
    (``add_generation_prompt=True``, the template's default of no thinking),
    tokenized without added special tokens."""

    question: str
    input_ids: tuple[int, ...]


def _ids(text: str) -> tuple[int, ...]:
    return tuple(int(token) for token in text.split())


PROMPTS = {
    # Short answers: the runs are expected to end by EOS well within their
    # new tokens.
    "capital": Prompt(
        "What is the capital of France? Answer in one sentence.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 7493 1395 1278 8961 1307 "
            "5498 1063 3450 1294 1925 19286 1046 11 1010 10 1503 19464 "
            "1010 12 13"
        ),
    ),
    "colors": Prompt(
        "Name the three primary colors of paint. Answer with the colors only.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 2266 1278 3300 6833 18666 "
            "1307 15504 1046 3450 1454 1278 18666 2342 1046 11 1010 10 "
            "1503 19464 1010 12 13"
        ),
    ),
    "sky": Prompt(
        "What color is the sky on a clear day? Answer in one short sentence.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 7493 4558 1395 1278 21283 "
            "1408 1261 6133 3950 1063 3450 1294 1925 4958 19286 1046 11 "
            "1010 10 1503 19464 1010 12 13"
        ),
    ),
    "multiply": Prompt(
        "What is 7 times 8? Answer with the number only.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 7493 1395 1032 1055 5213 "
            "1032 1056 1063 3450 1454 1278 2782 2342 1046 11 1010 10 1503 "
            "19464 1010 12 13"
        ),
    ),
    "translate": Prompt(
        "Translate 'good morning' into Spanish. Answer with the translation only.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 72677 1576 26578 11828 "
            "1039 2203 16382 1046 3450 1454 1278 18165 2342 1046 11 1010 "
            "10 1503 19464 1010 12 13"
        ),
    ),
    # Long answers: the runs are expected to reach their last block without
    # an EOS.
    "numbers": Prompt(
        "List the whole numbers from 1 to 200, separated by commas.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 2525 1278 6836 8091 1562 "
            "1032 1049 1317 1032 1050 1048 1048 1044 17205 1536 2009 1288 "
            "1046 11 1010 10 1503 19464 1010 12 13"
        ),
    ),
    "alphabet": Prompt(
        "Write the English alphabet from A to Z, separated by spaces, three times.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 18746 1278 7846 46198 "
            "1562 1349 1317 2163 1044 17205 1536 18971 1044 3300 5213 "
            "1046 11 1010 10 1503 19464 1010 12 13"
        ),
    ),
    "countdown": Prompt(
        "Count backwards from 150 to 1, separated by commas.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 6669 56972 1562 1032 1049 "
            "1053 1048 1317 1032 1049 1044 17205 1536 2009 1288 1046 11 "
            "1010 10 1503 19464 1010 12 13"
        ),
    ),
    # The new prompts of the second CPU set: never run in any form before
    # that set (see the module's docstring). Short answers first.
    "spider": Prompt(
        "How many legs does a spider have? Answer with the number only.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 7801 3325 17547 3120 1261 "
            "77942 1736 1063 3450 1454 1278 2782 2342 1046 11 1010 10 1503 "
            "19464 1010 12 13"
        ),
    ),
    "gold": Prompt(
        "What is the chemical symbol for gold? Answer with the symbol only.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 7493 1395 1278 11883 9501 "
            "1394 10634 1063 3450 1454 1278 9501 2342 1046 11 1010 10 1503 "
            "19464 1010 12 13"
        ),
    ),
    "ocean": Prompt(
        "Which ocean is the largest? Answer in one sentence.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 45184 27208 1395 1278 12347 "
            "1063 3450 1294 1925 19286 1046 11 1010 10 1503 19464 1010 12 13"
        ),
    ),
    # The new prompts of the second GPU confirmation set: never run in any
    # form before that set (see the module's docstring). Two short answers,
    # then a long list.
    "planets": Prompt(
        "How many planets are in the Solar System? Answer with the number only.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 7801 3325 68133 1584 1294 1278 "
            "53170 3439 1063 3450 1454 1278 2782 2342 1046 11 1010 10 1503 "
            "19464 1010 12 13"
        ),
    ),
    "freezing": Prompt(
        "At what temperature in degrees Celsius does water freeze? Answer with "
        "the number only.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 5629 2549 6138 1294 17633 112399 "
            "3120 4180 52659 1063 3450 1454 1278 2782 2342 1046 11 1010 10 1503 "
            "19464 1010 12 13"
        ),
    ),
    "triples": Prompt(
        "List the multiples of 3 from 3 to 450, separated by commas.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 2525 1278 60092 1307 1032 1051 "
            "1562 1032 1051 1317 1032 1052 1053 1048 1044 17205 1536 2009 1288 "
            "1046 11 1010 10 1503 19464 1010 12 13"
        ),
    ),
    # A long answer: expected to reach the last block without an EOS.
    "evens": Prompt(
        "List the even numbers from 2 to 300, separated by commas.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 2525 1278 3199 8091 1562 "
            "1032 1050 1317 1032 1051 1048 1048 1044 17205 1536 2009 1288 "
            "1046 11 1010 10 1503 19464 1010 12 13"
        ),
    ),
}


@dataclass(frozen=True)
class Setting:
    """The routine's arguments besides the prompt and the new tokens (EOS is
    always ``EOS_TOKEN_ID``). ``seed`` is set with ``torch.manual_seed``
    before the routine is called, and seeds the sampler's generator; it is
    ``None`` at temperature 0, where nothing is drawn."""

    block_length: int
    threshold: float | None
    temperature: float = 0.0
    seed: int | None = None

    @property
    def primary(self) -> bool:
        """Temperature 0 is primary; a positive temperature is secondary."""
        return self.temperature == 0


SETTINGS = {
    # The model card's call.
    "card": Setting(block_length=32, threshold=0.9),
    # The default of the publisher's GitHub evaluation.
    "eval": Setting(block_length=8, threshold=0.9),
    # No threshold: reveals by count, one per call.
    "count": Setting(block_length=32, threshold=None),
    # Blocks of one position: every token is a seed (a causal call's argmax),
    # so a run that ends by EOS ends at an EOS seed with block_length 1.
    "seed1": Setting(block_length=1, threshold=None),
    # Blocks of two positions: a run whose answer's last token falls on a
    # block's last position ends at an EOS seed with block_length above 1
    # (the next causal call's argmax is the EOS).
    "seed2": Setting(block_length=2, threshold=None),
    # Secondary: positive temperatures, drawn from torch's global generator
    # seeded right before the routine, and from a generator with the same
    # seed on the sampler's side.
    "card_t05": Setting(block_length=32, threshold=0.9, temperature=0.5, seed=0),
    "eval_t05": Setting(block_length=8, threshold=0.9, temperature=0.5, seed=1),
    # Secondary, second CPU set: blocks of one position at a positive
    # temperature, so every token is a seed drawn with ``multinomial``.
    "seed1_t05": Setting(block_length=1, threshold=None, temperature=0.5, seed=2),
}


@dataclass(frozen=True)
class Run:
    """One run: a prompt, a setting and the new tokens."""

    prompt: str
    setting: str
    max_new_tokens: int

    @property
    def name(self) -> str:
        return f"{self.prompt}-{self.setting}-{self.max_new_tokens}"


@dataclass(frozen=True)
class CaseSet:
    """The runs of one set, on one device in one dtype. ``strict``: the
    strict CPU criterion (``CPU_STRICT_CRITERION``) applies to its cached
    form. ``replayed``: runs whose outcome was known informally before the
    set was fixed, by run name, with how. ``gpu_criterion``: the GPU
    criterion (``GPU_CONFIRMATION_CRITERION``) decides the set's verdict.
    ``cached_bitwise``: the second GPU confirmation criterion
    (``GPU_CONFIRMATION_2_CRITERION``) decides it. ``probe``: the run
    repeated once on each side in the same process (the determinism probe).
    ``diagnostics``: the attention kernels are recorded for the first call
    of each kind of a run, in a separate profiled replay."""

    device: str
    dtype: str
    threads: int | None
    runs: tuple[Run, ...]
    note: str = ""
    required: dict[str, str] = field(default_factory=dict)
    strict: bool = False
    replayed: dict[str, str] = field(default_factory=dict)
    gpu_criterion: bool = False
    cached_bitwise: bool = False
    probe: str | None = None
    diagnostics: bool = False


def _runs(prompt: str, settings: tuple[str, ...], new_tokens: int) -> list[Run]:
    return [Run(prompt, setting, new_tokens) for setting in settings]


_PRIMARY = ("card", "eval", "count")
_SECONDARY = ("card_t05", "eval_t05")

# The required cases and how each is expected to arise without forcing it.
# A required case that does not arise in a set is reported as not run for
# that set; it is not made up with a constructed model.
REQUIRED = {
    "ends_by_eos": (
        "a short-answer prompt with 64 or more new tokens: the answer and its "
        "EOS are expected within the first block or two"
    ),
    "reaches_last_block": (
        "a long-answer prompt (a list of numbers or letters): no EOS is "
        "expected before the last block"
    ),
    "eos_seed_block_length_1": (
        "setting seed1 on a short-answer prompt: every token is a seed, so the "
        "EOS that ends the answer is a seed"
    ),
    "eos_seed_block_length_above_1": (
        "setting seed2 on the short-answer prompts: the EOS is a seed when the "
        "answer's last token falls on a block's last position (about one run "
        "in two; three prompts per set); it may also arise by chance in the "
        "other settings"
    ),
}

# The same required cases in the second CPU set, from its own runs.
REQUIRED_CPU_2 = {
    "ends_by_eos": (
        "the short-answer prompts spider, gold and ocean with 64 new tokens: "
        "the answer and its EOS are expected within the first block or two"
    ),
    "reaches_last_block": (
        "the long-answer prompt evens (a list of numbers): no EOS is expected "
        "before the last block, in card, eval, count and seed1"
    ),
    "eos_seed_block_length_1": (
        "setting seed1 on spider, gold and ocean (and the replayed capital and "
        "colors): every token is a seed, so the EOS that ends the answer is a "
        "seed"
    ),
    "eos_seed_block_length_above_1": (
        "setting seed2 on spider, gold and ocean: the EOS is a seed when the "
        "answer's last token falls on a block's last position (about one run "
        "in two); it may also arise by chance in the other settings"
    ),
}

_REPLAYED = (
    "replayed in development before this set was fixed: a run of the first "
    "CPU set that failed the strict criterion there, replayed during the "
    "investigation of that failure and after the port's change, so its "
    "outcome was known informally; included to show it under the fixed "
    "procedure, not counted as independent evidence"
)

SETS = {
    # The strict CPU criterion (``CPU_STRICT_CRITERION``) applies to the
    # cached form of this set; the uncached form is classified by behaviour
    # only. 64 new tokens keep float32 with one thread feasible.
    "cpu": CaseSet(
        device="cpu",
        dtype="float32",
        threads=1,
        runs=tuple(
            _runs("capital", (*_PRIMARY, "seed1", "seed2"), 64)
            + _runs("colors", (*_PRIMARY, "seed1", "seed2"), 64)
            + _runs("sky", ("seed2",), 64)
            + _runs("numbers", _PRIMARY, 64)
            + _runs("capital", _SECONDARY, 64)
        ),
        required=REQUIRED,
        strict=True,
    ),
    # Defined after the port's change for one-position cached calls, before
    # any fixed-procedure run of the set (two runs had been replayed in
    # development; see the module's docstring): the same device, dtype,
    # threads, new tokens and strict criterion as ``cpu``.
    "cpu-2": CaseSet(
        device="cpu",
        dtype="float32",
        threads=1,
        runs=tuple(
            _runs("capital", ("seed1",), 64)
            + _runs("colors", ("seed1",), 64)
            + _runs("spider", ("seed1", "card", "seed2"), 64)
            + _runs("gold", ("seed1", "eval", "seed2"), 64)
            + _runs("ocean", ("seed1", "count", "seed2"), 64)
            + _runs("evens", ("seed1", *_PRIMARY), 64)
            + _runs("spider", ("seed1_t05",), 64)
        ),
        note="second CPU set: defined after the port's change for "
        "one-position cached calls, before any fixed-procedure run of the set",
        required=REQUIRED_CPU_2,
        strict=True,
        replayed={"capital-seed1-64": _REPLAYED, "colors-seed1-64": _REPLAYED},
    ),
    # Run first; its observations are published whatever they are, and the
    # GPU criterion is set after it.
    "gpu-exploratory": CaseSet(
        device="cuda",
        dtype="bfloat16",
        threads=None,
        runs=tuple(
            _runs("multiply", (*_PRIMARY, "seed1", "seed2"), 128)
            + _runs("sky", ("seed2",), 128)
            + _runs("alphabet", _PRIMARY, 256)
            + _runs("multiply", _SECONDARY, 128)
        ),
        note="exploratory: no criterion; settings and observations are "
        "published whatever they show",
        required=REQUIRED,
    ),
    # Prompts disjoint from the exploratory set's; tried against the
    # criterion fixed after the exploratory run.
    "gpu-confirmation": CaseSet(
        device="cuda",
        dtype="bfloat16",
        threads=None,
        runs=tuple(
            _runs("translate", (*_PRIMARY, "seed1", "seed2"), 128)
            + _runs("colors", ("seed2",), 128)
            + _runs("countdown", _PRIMARY, 256)
            + _runs("translate", _SECONDARY, 128)
        ),
        note="confirmation: run only after GPU_CONFIRMATION_CRITERION is fixed "
        "and committed",
        required=REQUIRED,
        gpu_criterion=True,
    ),
    # After the port's change for structures that allow every key and causal
    # structures; new prompts; tried against GPU_CONFIRMATION_2_CRITERION.
    "gpu-confirmation-2": CaseSet(
        device="cuda",
        dtype="bfloat16",
        threads=None,
        runs=tuple(
            _runs("planets", (*_PRIMARY, "seed2", "seed1"), 128)
            + _runs("freezing", (*_PRIMARY, "seed2"), 128)
            + _runs("triples", _PRIMARY, 256)
            + _runs("planets", _SECONDARY, 128)
        ),
        note="second confirmation: after the port passes structures that allow "
        "every key and causal structures through transformers' own mechanisms; "
        "run only at a pin that has that change among its ancestors",
        required=REQUIRED,
        cached_bitwise=True,
        probe="triples-eval-256",
        diagnostics=True,
    ),
}

CPU_STRICT_CRITERION = (
    "cached form, float32, one thread, eval mode, SDPA, the same weights "
    "(checked by SHA-256): every call of the sampler paired with a call of the "
    "routine (same kind, same tokens up to the end of the call, same cache "
    "length before it) has the whole logits tensor equal bit for bit. Calls "
    "that only the routine makes (its causal call after the last block it "
    "runs, and its block call after a seed that is EOS) are not paired; they "
    "are compared teacher-forced and reported apart. Reported separately from "
    "the behavioural classification."
)
# How the second CPU set's result is reported, fixed before any
# fixed-procedure run of it.
CPU_2_REPORTING = (
    "CPU, second set: pass, only if, for every run of the set (the secondary "
    "run and the two replayed runs included), in the cached form, the "
    "sampler's calls pair with the routine's throughout (at least one pair, no "
    "divergence, and no unmatched call other than the routine-only calls "
    "expected by design) and every paired call has the whole logits tensor "
    "equal bit for bit (the comparison's strict.passed); otherwise CPU, second "
    "set: fail, a divergence or an unexpected unmatched call included. The "
    "behavioural classes are reported separately and do not decide it. A "
    "required case that does not arise naturally is reported as not run. The "
    "first CPU set's fail stays in the report beside it, whatever the second "
    "set gives."
)
# Fixed after the exploratory GPU run, before the confirmation run.
GPU_CONFIRMATION_CRITERION: str | None = (
    "GPU, confirmation set: pass only if the comparison holds exactly the set's "
    "fixed runs (none missing, none extra, none twice), each in both forms "
    "(cached and uncached), and, for every primary run (temperature 0, as the "
    "fixed cases give it), both forms are accepted; otherwise fail. An incomplete "
    "record (every defect is reported), a record malformed in shape where the "
    "judgement reads it (in any run, one at a positive temperature included) or "
    "an unevaluable form makes the set fail with the reason unevaluable, and "
    "every reason found is reported together, each occurrence of a repeated run "
    "judged on its own. The calls past the run's end are derived from the record "
    "itself, never taken from a flag in it: the routine's last call and, when the "
    "routine's recorded ending is an EOS seed in blocks of more than one "
    "position, the block calls of its last block; without a recorded ending, no "
    "call is excepted. A form is accepted only if all of these hold, a "
    "behavioural match included. (i) The sampler's actual decisions: at every "
    "call of the sampler's own run, taken in that run's order and independently "
    "of any pairing with the routine (after the runs parted too), whose decision "
    "its next state shows (the tokens its next call holds, or its output after "
    "its last call), the operation applied to the sampler's own logits of that "
    "call, as that run computed them, from that call's own state and step, gives "
    "that decision; a call whose decision nothing shows (a seed past its output) "
    "carries no check; a missing check where the decision is shown makes the form "
    "unevaluable, and a failing check is reported as well. (ii) At every "
    "decision, the calls past the run's end excepted, the operation applied to "
    "the routine's logits gives the routine's decision. (iii) If the sampler's "
    "run left the routine's calls, it did not do so at the first call, and the "
    "decision at the last call that paired is among the decisions that differ "
    "under teacher forcing. (iv) The form is not out of scope (a mask before an "
    "EOS). (v) If its behavioural class is not match, at least one decision "
    "differs under teacher forcing. (vi) Every decision that differs under "
    "teacher forcing on the routine's states, the calls past the run's end "
    "excepted, carries the explanation the comparison records (otherwise the form "
    "is unevaluable) and is a near-tie. It is judged on what differs in its "
    "outputs, in respects: for a seed, one respect, the two tokens chosen; for a "
    "reveal, one candidate respect for each position revealed on both sides with "
    "different tokens; for the positions revealed on one side only, when a "
    "threshold is set and both sides rank the masked positions alike, one "
    "threshold respect for each such position, otherwise one top-k order respect "
    "for all of them. A near-tie: no value is non-finite in the whole of what the "
    "decision reads (for a seed, the logits of the last position over the "
    "vocabulary; for a reveal, the logits of the block and all its confidences), "
    "not only at the positions that differ; where the sampler's run made the "
    "call, its own decision there is the one the operation gives on its "
    "teacher-forced logits; the measured difference applied to only the positions "
    "whose revealed output differs (for a seed, or for a reveal that differs only "
    "in candidates, first to only the two candidates' values) flips the "
    "operation's result to the sampler's, never the whole tensor; and every "
    "respect is within the bounds, each on its own: within one spacing on at "
    "least one side and within four spacings on the other, the side within one "
    "free to differ from respect to respect. Two values x and y of the logits' "
    "dtype are within n spacings when |x - y| is at most n times the spacing of "
    "that dtype at max(|x|, |y|), the spacing at a value being the gap from its "
    "magnitude to the next representable number above it (the bounds inclusive; "
    "equal values, the exact tie, always are within them). A side's two values "
    "are: for a seed respect, or a candidate respect, the logits, on that side, "
    "of the two tokens chosen by the two sides (at that position); for a "
    "threshold respect, the confidence, on that side, at that position and the "
    "threshold converted to that dtype, the spacing taken at the converted "
    "threshold, and only by this rule. A top-k order respect is within the bounds "
    "only across the selection boundary: with P the positions revealed by the "
    "routine only and S those revealed by the sampler only, P and S have the same "
    "size and can be matched one to one so that the confidences of each matched "
    "pair are within one spacing on one side and within four spacings on the "
    "other; a pair of two positions revealed by the same side, or with a position "
    "whose revealed output does not differ, never counts. A decision with a "
    "respect within one spacing on neither side, or within one on one side and "
    "above four on the other, is not a near-tie, however the existing rule "
    "classes it and whatever the measured difference reproduces. These bounds are "
    "on how close the competing values are within each side; they do not bound "
    "how far the two sides' values are from each other. The widths were chosen "
    "after the exploratory run: the largest other-side margin seen among the "
    "exploratory set's first differing decisions was three spacings, and four is "
    "that plus one; a confirmation decision outside these widths is recorded as a "
    "failure. Runs at a positive temperature do not decide the verdict; they are "
    "run and reported in full beside it. Reported beside the verdict, deciding "
    "nothing: per run and form the behavioural class as the existing rules give "
    "it (a tie stays unexplained there), whether the tokens are equal, the "
    "literal call counts, the number of differing decisions of each judgement, "
    "the largest teacher-forced logit and confidence differences (over every call "
    "of the routine, made again on the sampler's side with the routine's state: "
    "the largest absolute difference between the two sides' logits at any "
    "position of the call and any vocabulary entry, and the largest absolute "
    "difference, at any position, between the two sides' probabilities of the "
    "token the routine's logits rank first there, not between each side's own "
    "decision confidence), how many runs have equal tokens, and the required "
    "cases that arose or were not run."
)
# How the confirmation set's result is reported, fixed with the criterion.
GPU_CONFIRMATION_REPORTING = (
    "GPU, confirmation set: pass or fail by GPU_CONFIRMATION_CRITERION; there is "
    "no third outcome (an unevaluable form is a fail, with the reason "
    "unevaluable). A pass shows that, in this set, every difference from the "
    "routine arose at a near-tie decision (every respect within one spacing on "
    "one side and within four on the other, the flip reproduced by the measured "
    "difference); the bounds are on how close the competing values are within "
    "each side and do not bound how far the two sides' values are from each "
    "other, so the largest teacher-forced logit and confidence differences (over "
    "every call of the routine, made again on the sampler's side with the "
    "routine's state: the largest absolute difference between the two sides' "
    "logits at any position of the call and any vocabulary entry, and the largest "
    "absolute difference, at any position, between the two sides' probabilities "
    "of the token the routine's logits rank first there, not between each side's "
    "own decision confidence) are reported beside the verdict, and a pass is not "
    "a statement about their size; it does not show that the sampler produces the "
    "routine's tokens on a GPU in bfloat16 (in the exploratory set one of 11 runs "
    "produced different text). A decision is checked only as far as the run's "
    "output shows it: what a final block call would have revealed after the end "
    "of the output is neither observed nor checked. The verdict is computed from "
    "the comparison record the project's own tooling wrote in the same run: the "
    "judgement recomputes from the recorded values what the record allows and "
    "relies on the tooling for what cannot be rebuilt without the full logits. "
    "This criterion, including its treatment of near-ties and its widths of one "
    "and four spacings, was chosen after seeing the exploratory set's records "
    "(the largest other-side margin seen among the exploratory set's first "
    "differing decisions was three spacings, and four is that plus one; a "
    "confirmation decision outside these widths is recorded as a failure); the "
    "confirmation set's prompts are disjoint from the exploratory set's and had "
    "not been run on a GPU in any form (one of them, colors, had been run in the "
    "two CPU sets, in float32 with 64 new tokens, one of those runs also replayed "
    "in development; translate and countdown had not been run at all)."
)

# The routes of the second GPU confirmation set, each required to be
# observed in at least one paired call of the cached form over its primary
# runs (a call's kind, its number of query positions q and its cache's
# length before it).
GPU_CONFIRMATION_2_ROUTES = {
    "prompt": "the prompt call: a causal structure with nothing cached",
    "all_keys_block": "a block call of more than one position (q > 1): a "
    "structure that allows every key, after the cache",
    "causal_after_cache": "a commit call of more than one position (q > 1) on a "
    "non-empty cache: causal rows after cached positions",
    "single_query": "a call of one position (q = 1): a causal row that allows "
    "every key",
}
# The endings each required in at least one primary run of the set.
GPU_CONFIRMATION_2_ENDINGS = {
    "eos_reveal": "an EOS revealed by a block call",
    "eos_seed_block_length_2": "an EOS seed with blocks of two positions",
    "no_eos": "the last block reached without an EOS",
}
# Fixed before the second GPU confirmation set is pinned, and never changed
# after that pin.
GPU_CONFIRMATION_2_CRITERION: str | None = (
    "GPU, second confirmation set: the cached form of the primary runs "
    "(temperature 0) decides; the uncached form and the runs at a positive "
    "temperature are reported and decide nothing. Bit for bit means that two "
    "logits tensors have the same shape, dtype and bit pattern (the elements "
    "read as integers of their width are equal): +0.0 and -0.0 differ, and two "
    "NaN are equal only with the same bits. Pairing: the calls of the sampler's "
    "own run in the cached form are paired with the routine's calls from the "
    "first, in order, while their kind, input tokens and start agree (so the "
    "cache's history agrees too); each pair compares the whole logits tensor "
    "[1, n, V]; teacher-forced calls are reported and never stand in for a "
    "missing or diverged call of the sampler's own run. Once every call of the "
    "sampler has paired, the routine's remaining calls are excepted only when "
    "they are exactly a block call then a commit call, in that order, for a run "
    "whose routine ends by an EOS seed with block_length above 1, or exactly one "
    "commit call for any other ending; anything else (other kinds, another "
    "number or order, a call of the sampler left over) is a failure. nfe: each "
    "side's count equals its observed calls (the routine's count is its "
    "recorded calls less its prompt call; the sampler's is its predict calls), "
    "and, where the correspondence of the existing classification holds (the "
    "runs paired to the end, the tokens are equal and no mask is left before an "
    "EOS), the routine's nfe corrected as the routine's description sets out "
    "(expected_nfe) equals the sampler's. A primary run is judged in this "
    "order, the first that applies deciding: (1) an error, or malformed or "
    "incomplete evidence (a missing or ill-formed field where the judgement "
    "reads it, evidence that does not agree with itself, or non-finite logits "
    "on either side of any paired call) fails it; (2) a divergence, a call "
    "that does not pair or is left over outside the exceptions above, no pair "
    "at all, a pair whose bits differ, tokens that differ (the routine's output "
    "cut one past its first EOS against the sampler's) or an nfe mismatch "
    "(either comparison above) fails it; (3) a mask token before the first "
    "generated EOS in either side's output puts it out of scope, which is "
    "reported and never counts as meeting the criterion; (4) otherwise it meets "
    "the criterion. Coverage, to be observed: over the primary runs' paired "
    "cached calls, at least one of each route (the prompt call; a block call "
    "of more than one position; a commit call of more than one position on a "
    "non-empty cache; a call of one position), and, over the primary runs, at "
    "least one routine ending of each required kind (an EOS revealed by a "
    "block call; an EOS seed with blocks of two positions; the last block "
    "reached without an EOS). The set: fail if any primary run fails, or if "
    "the comparison or the routine's record does not hold exactly the set's "
    "fixed runs (none missing, none extra, none twice), the comparison each in "
    "both forms (malformed evidence); otherwise inconclusive if any "
    "primary run is out of scope or any required route or ending was not "
    "observed; otherwise pass. The verdict is recomputed from the routine's "
    "record and the comparison record: the pairing, the endings, the tokens and "
    "the counts are read again from both, and the bits of each paired call are "
    "compared again from the SHA-256, dtype and shape of each side's logits. "
    "The sampler's own logits are not kept, so for each paired call the "
    "SHA-256, dtype and shape of the sampler's logits, and whether each side's "
    "logits are finite, are taken from the comparison as its process wrote "
    "them, and the verdict depends on that tooling being correct in those "
    "values; the routine's SHA-256, dtype and shape come from its own record. "
    "The comparison stores, for each run, a digest of the verdict-bearing "
    "fields of the routine's record of that run (its prompt, output and nfe, "
    "and each call's kind, cache length, input and logits' SHA-256, dtype and "
    "shape), and a run whose digest does not match is malformed evidence; the "
    "other fields of both records, the kernel diagnostics and the determinism "
    "probe among them, are read only for what is reported beside the verdict. "
    "A stored verdict is never trusted. The set is never rerun or altered after "
    "its pin, whatever it gives: a fail or an inconclusive result stands, and "
    "trying again needs a new set fixed before it is run."
)
# How the second GPU confirmation set's result is reported, fixed with the
# criterion.
GPU_CONFIRMATION_2_REPORTING = (
    "Whatever the result, the first confirmation set's line comes first, "
    "unchanged: GPU, confirmation set: fail (before the change of the "
    "attention; unchanged). The second set's headline is limited to the cached "
    "form on the fixed runs, and reads, for a pass: GPU, second confirmation "
    "set (after the change): pass in the cached form; in the 12 fixed primary "
    "runs, every paired call of the cached form was bit for bit equal, the "
    "tokens and the corrected nfe were equal; the uncached form was not judged "
    "(its results beside). For a fail: GPU, second confirmation set (after the "
    "change): fail in the cached form: followed by the reasons, separated by "
    "semicolons, and a full stop. For an inconclusive result: GPU, second "
    "confirmation set (after the change): inconclusive: followed by the routes "
    "or endings not observed and the runs out of scope, separated by "
    "semicolons, and a full stop. Reported prominently beside the verdict, "
    "deciding nothing: the uncached form's results (the behavioural classes, "
    "unexplained ones included, whether the tokens are equal, the logit "
    "statistics); the corrected nfe of both forms; the result of the earlier "
    "two-sided GPU criterion (GPU_CONFIRMATION_CRITERION) applied to this set; "
    "the runs at a positive temperature; the determinism probe, which repeats "
    "one run (triples-eval-256) once on each side in the same process and "
    "compares its logits bit for bit and its output, and is limited to that run "
    "and that process (a probe that does not repeat is reported prominently "
    "beside the verdict and does not change it); and the attention kernels "
    "recorded, on each side, for the first call of each route in the first run "
    "whose record of that route can be read, in a separate profiled replay "
    "whose logits are not compared (diagnostics, never a condition of the "
    "verdict); and, for each paired call of the cached form in the runs that "
    "can be read, whether the SHA-256 of the sampler's own logits equals that "
    "of the teacher-forced logits of the same routine call, with the counts, "
    "every pair that differs and the runs that cannot be read: this would "
    "expose a mix-up of the two sides' summaries or an error of pairing or "
    "indexing, but both hashes come from the same comparison process, so it "
    "does not remove the dependence on that tooling, and the two executions are "
    "separate and are not required to round identically, which is why it "
    "decides nothing; each paired call is equal, differs, or is unavailable "
    "when it cannot be read, and the cross-check is negative if any pair is "
    "known to differ, otherwise unavailable if any pair or any run cannot be "
    "read, otherwise positive. Each reported value that carries a state (an "
    "item, or a run, pair, side or route within it) is positive or negative "
    "only when every value it shows is present and of its type, and otherwise "
    "unavailable, with the reason naming the missing value where it is missing; "
    "an aggregate gives the counts, its parts carrying the reasons. A run whose "
    "name cannot be used, or that is recorded more than once, is set aside for "
    "the report, and what the other runs or pairs give is kept (a probe that "
    "ran and did not repeat is negative, one without a complete result is "
    "unavailable; a route is unavailable for a side when no run's record of it "
    "can be read; the earlier two-sided criterion's result is negative only for "
    "a fail with a primary form judged and not accepted, and unavailable for "
    "any other fail); none of it changes the verdict or its reasons. A pass is "
    "not predicted with certainty (the commit calls and the kernels chosen by "
    "default had not been replayed on a GPU); a fail shows that the bitwise "
    "prediction did not hold for the tested setup and does not by itself "
    "identify a cause (another kernel, the implementation, the instrumentation, "
    "determinism or the environment)."
)

# The headlines GPU_CONFIRMATION_2_REPORTING prescribes, as the judgement
# writes them: the first line, then the second set's line for its outcome
# (``primary``: the number of primary runs; ``reasons``: the reasons joined
# by semicolons).
GPU_CONFIRMATION_2_HEADLINES = {
    "first": "GPU, confirmation set: fail (before the change of the attention; "
    "unchanged).",
    "pass": "GPU, second confirmation set (after the change): pass in the cached "
    "form; in the {primary} fixed primary runs, every paired call of the cached "
    "form was bit for bit equal, the tokens and the corrected nfe were equal; "
    "the uncached form was not judged (its results beside).",
    "fail": "GPU, second confirmation set (after the change): fail in the cached "
    "form: {reasons}.",
    "inconclusive": "GPU, second confirmation set (after the change): "
    "inconclusive: {reasons}.",
}

# Development cases: never part of a fixed set, never reported as
# validation. Used to check that the instrumentation runs end to end.
DEVELOPMENT_PROMPTS = {
    "hello": Prompt(
        "Say hello.",
        _ids(
            "10 25708 1010 11 1010 10 3263 1010 67935 52528 1046 11 1010 "
            "10 1503 19464 1010 12 13"
        ),
    ),
}
DEVELOPMENT_SETTINGS = {
    "dev4": Setting(block_length=4, threshold=None),
    "dev4_th": Setting(block_length=4, threshold=0.9),
    "dev4_t05": Setting(block_length=4, threshold=None, temperature=0.5, seed=0),
    "dev2": Setting(block_length=2, threshold=None),
    "dev1": Setting(block_length=1, threshold=None),
}
DEVELOPMENT_SETS = {
    "smoke": CaseSet(
        device="cpu",
        dtype="float32",
        threads=4,
        runs=(Run("hello", "dev4", 8),),
        note="development only: not a fixed case, not a validation result",
    ),
    # The GPU sets' device and dtype: checks that both scripts run there end
    # to end (a count, a threshold, and a positive temperature with its
    # generator on the device) before a GPU set is pinned.
    "smoke-gpu": CaseSet(
        device="cuda",
        dtype="bfloat16",
        threads=None,
        runs=(
            Run("hello", "dev4", 8),
            Run("hello", "dev4_th", 8),
            Run("hello", "dev4_t05", 8),
        ),
        note="development only: not a fixed case, not a validation result",
    ),
    # The same tooling end to end on the CPU (development only).
    "smoke-2": CaseSet(
        device="cpu",
        dtype="float32",
        threads=4,
        runs=(
            Run("hello", "dev4", 8),
            Run("hello", "dev2", 8),
            Run("hello", "dev1", 8),
        ),
        note="development only: not a fixed case, not a validation result",
        cached_bitwise=True,
        probe="hello-dev4-8",
        diagnostics=True,
    ),
    # The second GPU confirmation set's tooling, end to end on the GPU sets'
    # device and dtype before that set is pinned: the paired evidence, the
    # counts, the judgement, the determinism probe and the kernel
    # diagnostics, over blocks of four, two and one positions.
    "smoke-gpu-2": CaseSet(
        device="cuda",
        dtype="bfloat16",
        threads=None,
        runs=(
            Run("hello", "dev4", 8),
            Run("hello", "dev2", 8),
            Run("hello", "dev1", 8),
        ),
        note="development only: not a fixed case, not a validation result",
        cached_bitwise=True,
        probe="hello-dev4-8",
        diagnostics=True,
    ),
}


def case_set(name: str) -> CaseSet:
    """A fixed or a development set by name."""
    if name in SETS:
        return SETS[name]
    return DEVELOPMENT_SETS[name]


def pinned_commit(name: str) -> str | None:
    """The pinned commit of a fixed set."""
    return {
        "cpu": CPU_COMMIT,
        "cpu-2": CPU_2_COMMIT,
        "gpu-exploratory": GPU_EXPLORATORY_COMMIT,
        "gpu-confirmation": GPU_CONFIRMATION_COMMIT,
        "gpu-confirmation-2": GPU_CONFIRMATION_2_COMMIT,
    }[name]


def is_fixed(name: str) -> bool:
    return name in SETS


def prompt_of(run: Run) -> Prompt:
    return PROMPTS.get(run.prompt) or DEVELOPMENT_PROMPTS[run.prompt]


def setting_of(run: Run) -> Setting:
    return SETTINGS.get(run.setting) or DEVELOPMENT_SETTINGS[run.setting]
