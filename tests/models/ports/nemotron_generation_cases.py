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
``CPU_COMMIT``, ``GPU_EXPLORATORY_COMMIT`` and ``GPU_CONFIRMATION_COMMIT``
(``pinned_commit``). Before a set is recorded and compared, its pin is set
to the commit whose library code is compared, in a commit of its own. Both
scripts then refuse to run that set unless this file and the tooling are
committed and unchanged since its pin, except for the pins themselves and,
for the sets other than ``gpu-confirmation``, ``GPU_CONFIRMATION_CRITERION``
(``nemotron_generation_guard.py``); the comparison also refuses when the
library (``src/``) or the lock file differ from the set's pin. So the
library may move between sets, and setting the GPU criterion after the
exploratory run leaves the CPU and exploratory records valid. Each record
carries a digest of its set's definition, and neither script adds to or
compares against a set whose stored digest differs from the current one.

The GPU part has two disjoint sets: an exploratory one, run first and
published whatever it shows, and a confirmation one, whose criterion is fixed
(``GPU_CONFIRMATION_CRITERION``) after the exploratory run and before the
confirmation run. The CPU set has a criterion fixed now
(``CPU_STRICT_CRITERION``).

Every run is one row (the routine's batch behaviour is not reproduced by
design), with EOS 11 given to both sides.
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
GPU_EXPLORATORY_COMMIT: str | None = None
GPU_CONFIRMATION_COMMIT: str | None = None
PIN_NAMES = ("CPU_COMMIT", "GPU_EXPLORATORY_COMMIT", "GPU_CONFIRMATION_COMMIT")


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
    """The runs of one set, on one device in one dtype."""

    device: str
    dtype: str
    threads: int | None
    runs: tuple[Run, ...]
    note: str = ""
    required: dict[str, str] = field(default_factory=dict)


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
# Fixed after the exploratory GPU run, before the confirmation run.
GPU_CONFIRMATION_CRITERION: str | None = None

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
DEVELOPMENT_SETTINGS = {"dev4": Setting(block_length=4, threshold=None)}
DEVELOPMENT_SETS = {
    "smoke": CaseSet(
        device="cpu",
        dtype="float32",
        threads=4,
        runs=(Run("hello", "dev4", 8),),
        note="development only: not a fixed case, not a validation result",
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
        "gpu-exploratory": GPU_EXPLORATORY_COMMIT,
        "gpu-confirmation": GPU_CONFIRMATION_COMMIT,
    }[name]


def is_fixed(name: str) -> bool:
    return name in SETS


def prompt_of(run: Run) -> Prompt:
    return PROMPTS.get(run.prompt) or DEVELOPMENT_PROMPTS[run.prompt]


def setting_of(run: Run) -> Setting:
    return SETTINGS.get(run.setting) or DEVELOPMENT_SETTINGS[run.setting]
