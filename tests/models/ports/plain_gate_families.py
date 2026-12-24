"""The real-checkpoint entrance, on the CPU in float32 (the default) or on
one GPU in bfloat16 (``--device cuda``, last section), of the
publisher-named Dream (DiffuCoder included) and Nemotron-Labs-Diffusion:
each checkpoint read with ``AutoModel.from_pretrained`` (no key mapping, no
remote code) and compared, through its method and sampler presets, with the
registered references in ``tests/models/ports/references``.

It is the entrance of ``plain_gate.py`` (LLaDA) for these families: the
order of its checks, its verdicts, its result file and what it never writes
are the ones that module's docstring states, and its code is used wherever
it does not name LLaDA. Not run by the test suite
(``test_plain_gate_families.py`` proves it with tiny checkpoints). From the
repository root, in a provisioned environment, offline::

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python -B \\
        tests/models/ports/plain_gate_families.py \\
        --checkpoint dream-v0-instruct-7b \\
        --model Dream-org/Dream-v0-Instruct-7B \\
        --revision 05334cb9faaf763692dcf9d8737c642be2b2a6ae \\
        --output outputs/plain-gate/dream-v0-instruct-7b.cpu.json

``--checkpoint`` names a known checkpoint of ``CHECKPOINTS``, the only one
the run judges (``--check-results FILE...`` checks that a set of result files
holds one authoritative pass of every validated checkpoint of the two
families and nothing else, all of one clean commit; for results of
``--device cuda``, of the two families and DiffusionGemma; results of both
devices are not one set); ``--model`` is
its repository id (read from the local Hub cache) or a directory. Every
computation on the CPU uses one intra-op thread, the references' condition.
``--workers N`` runs Nemotron-Labs-Diffusion's generation runs in ``N``
processes forked after the model is loaded, which share its memory and use
one thread each: each computation is the same, only their order is not.

The files. Each file of the committed listing that represents the pinned
revision (``published_files.py``, which says where the listing comes from)
must be present with the listed size and digest: the SHA-256 for the files
stored with Git LFS, the weights among them, and the git blob SHA-1 for the
others. An unlisted file with a name the libraries are known to look for is
refused; ``published_files.py`` has the names and says what they were
compared with. Other files (the publisher's code) are not checked. The
directory can have any layout; a snapshot of a Hub cache is also checked as
``plain_gate.py`` checks it. For Nemotron-Labs-Diffusion the listed SHA-256
of the weights is the one the generation references record.

What a ``pass`` requires beside the comparisons: the references and the
listing are the repository's own files, with the content of the recorded
commit; the working tree is that commit's, unmodified; and, of the modules
of ``dlmkit`` and ``tests`` loaded at the end of the run, each with a file has
a tracked file of the repository, and each without one is a namespace package
whose directories are all inside the repository (``authoritative``;
``imports`` has the last). Of other libraries only the recorded versions are
known. A run
in which every comparison passes without that has the verdict
``pass_not_authoritative``, with the reasons, and the command does not
succeed. The command takes no other references; ``run_gate`` does, for the
tests with tiny checkpoints.

The comparisons, each made for the composed model (today's port) first and
then for the plain one, with the criteria the existing tests register
(``CRITERIA``, written into the result):

- Dream, for each checkpoint: the raw logits of the three recorded inputs
  and the shift to the tokens' positions (``test_published_ports.py``); the
  chat ids and the mask token (against the chat of the CPU reference, where
  that test reads the GPU reference's). The tokenizer class is named in both
  entrances (``Qwen2Tokenizer``): the published files name a class of the
  publisher's code, which ``AutoTokenizer`` does not read without it.
- Nemotron-Labs-Diffusion: the four recorded network inputs
  (``test_published_nemotron_diffusion.py``); the chat ids and those of the
  fixed generation prompts, read with ``PreTrainedTokenizerFast`` in the
  composed entrance and ``AutoTokenizer`` in the plain one; for each run of
  the second CPU generation set, the sampler in both forms, the calls made
  again on the routine's states, and a hash-based equivalent of the set's
  strict criterion (below);
  and, for the plain model only, its ``generate`` against the routine's
  returned ids and count.
- both families, plain only: the loading, and the method's prediction and
  loss bitwise equal to the composed model's in the same process.

The strict check of the generation set is not a rerun of the registered
comparison. That tool reads the routine's whole logits tensors, which are
not kept, and refuses a library other than the set's pinned commit's. This
entrance applies the registered rule, with the same pairing of the calls, to
the present library, and takes a call's logits as equal bit for bit when
their shape, dtype and SHA-256 are the recorded ones. It changes no record.
The set is reported by the registered rule (``CPU_2_REPORTING``): its result
is that of the strict check over every run, each required case is reported
with the runs it arose in or as not run (it does not decide the result), and
the recorded result of the first CPU set, a fail, is given beside it.

Verdicts: a plain comparison with the references whose composed counterpart
did not pass is ``inconclusive``, whatever its own outcome (kept in its
details). ``generate``, which the composed model does not have, takes the
composed cached sampler's run as its counterpart.

``observations`` are not judged: how ``AutoTokenizer`` reads the files
beside the class the composed path names.

``--device cuda`` makes the comparisons registered for the GPU, in one
process on the one visible device, with the same checks, authority and
verdicts and the GPU references' own settings (the GPU's model, CUDA, cuDNN
and the attention backends among them):

- Dream: the logits and the shift on the seven inputs of ``gpu.json`` with
  the criterion of ``test_published_ports.py``, its chat, and every run of
  ``generation.json`` in the loop and in the step form with the exact tokens
  (``test_published_generation.py``).
- Nemotron-Labs-Diffusion: the second GPU confirmation set
  (``gpu-confirmation-2``) by its registered criterion, which decides on the
  cached form of the runs at temperature 0. The registered judgement is
  applied to runs made here (``CONFIRMATION_CHECK`` says how); it is not a
  rerun of the registered comparison and changes no record. The uncached
  form, the runs at a positive temperature and the teacher-forced calls are
  ``observations``, as that criterion has them. ``generate`` is compared on
  the same primary runs. No logits of the network were recorded on a GPU
  for given inputs, so none are compared; the CPU reference gives the inputs
  of the prediction and the loss, and the chat, only.
- both, plain only: the loading, and the prediction and the loss bitwise
  equal to the composed model's.

DiffusionGemma has its own entrance, ``plain_gate_diffusion_gemma.py``.
"""

import os

if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import hashlib
import json
import multiprocessing
import sys
import traceback
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.machinery import NamespaceLoader
from pathlib import Path
from typing import Any

import torch
import transformers
from torch import Tensor
from transformers import AutoModel, AutoTokenizer, DynamicCache

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import (
    diffucoder_sampler,
    dream_method,
    dream_sampler,
    nemotron_diffusion_method,
)
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from dlmkit.samplers import Sampler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.models.ports import compare_nemotron_generation as compare  # noqa: E402
from tests.models.ports import plain_gate as base  # noqa: E402
from tests.models.ports import weights_identity  # noqa: E402
from tests.models.ports.generate_references import environment  # noqa: E402
from tests.models.ports.published_files import (  # noqa: E402
    LISTING,
    check_published_files,
    published_files,
)
from tests.models.ports.test_published_generation import (  # noqa: E402
    RUNS as RECORDED_RUNS,
)
from tests.models.ports.test_published_generation import (  # noqa: E402
    diffucoder_sampler as recorded_diffucoder_sampler,
)
from tests.models.ports.test_published_generation import (  # noqa: E402
    dream_sampler as recorded_dream_sampler,
)
from tests.models.ports.test_published_nemotron_diffusion import (  # noqa: E402
    CPU_STRUCTURED_TOLERANCE,
    _structured_mask,
)
from tests.support.published import checkpoints, from_directory  # noqa: E402

cases = compare.cases
guard = compare.guard

SCHEMA = 1
SET = "cpu-2"
GPU_SET = "gpu-confirmation-2"
FORMS = ("cached", "uncached")
MAX_WORKERS = 24
HISTORY = "nemotron-labs-diffusion-8b-instruct.generation-comparison.cpu"
GPU_HISTORY = "nemotron-labs-diffusion-8b-instruct.generation-comparison"
CPU_CASES = base.CPU_CASES
NETWORK_INPUTS = {
    "s16": "bidirectional",
    "m16": "bidirectional",
    "causal_s16": "causal",
    "block_short": "block",
}


@dataclass(frozen=True)
class Mode:
    """What differs between the devices: the references' mode (``name``), the
    device and dtype of the run, the settings compared with the references
    and Nemotron-Labs-Diffusion's generation set."""

    name: str
    device: str
    dtype: torch.dtype
    conditions: tuple[str, ...]
    set: str

    @property
    def dtype_name(self) -> str:
        return str(self.dtype).removeprefix("torch.")


CPU = Mode("cpu", "cpu", torch.float32, base.CPU_CONDITIONS, SET)
GPU = Mode("gpu", "cuda", torch.bfloat16, base.GPU_CONDITIONS, GPU_SET)
MODES = {"cpu": CPU, "cuda": GPU}


@dataclass(frozen=True)
class Family:
    """What differs between the families: the plain model's class and method,
    the class the plain path reads the tokenizer with (``None``:
    ``AutoTokenizer``), the mask token's text, and the reference files of
    each mode. A reference of the kind ``inputs`` gives only its inputs and
    its chat: it was recorded in another dtype, on another device."""

    name: str
    model_class: type
    method: Callable[..., DiffusionMethod]
    tokenizer_class: str | None
    mask_token: str
    references: dict[str, str]
    gpu_references: dict[str, str]

    def files(self, mode: Mode) -> dict[str, str]:
        return self.gpu_references if mode.name == "gpu" else self.references


DREAM = Family(
    "dream",
    DreamModel,
    dream_method,
    "Qwen2Tokenizer",
    "<|mask|>",
    {"cpu": "cpu"},
    {"gpu": "gpu", "generation": "generation"},
)
NEMOTRON = Family(
    "nemotron_diffusion",
    NemotronLabsDiffusionModel,
    nemotron_diffusion_method,
    None,
    "<SPECIAL_100>",
    {
        "cpu": "cpu",
        "generation": f"generation.{SET}",
        "comparison": f"generation-comparison.{SET}",
    },
    {
        "inputs": "cpu",
        "generation": f"generation.{GPU_SET}",
        "comparison": f"generation-comparison.{GPU_SET}",
    },
)
# Every known checkpoint of the two families that is marked as validated.
CHECKPOINTS = {
    "dream-v0-instruct-7b": DREAM,
    "dream-v0-base-7b": DREAM,
    "diffucoder-7b-cpgrpo": DREAM,
    "nemotron-labs-diffusion-8b-instruct": NEMOTRON,
}

# The kinds compared with the references: a plain result is inconclusive
# when the composed entrance's did not pass.
REFERENCE_KINDS = (
    "logits",
    "shift",
    "block_cached",
    "block_one_pass",
    "tokenizer",
    "generation",
    "teacher_forced",
    "strict",
    "generate",
    "confirmation",
    "confirmation_set",
)
STRICT_CHECK = (
    "a hash-based equivalent of the registered bitwise rule, applied to the "
    "present library: the calls are paired by the registered comparison's own "
    "rule, and a pair is equal when the shape, dtype and SHA-256 of the "
    "sampler's logits are those recorded of the routine's; not a rerun of the "
    "registered comparison, which reads the whole tensors and only accepts the "
    "library of the set's pinned commit"
)
# The verdict of comparisons that all pass in a run that is not
# authoritative.
NOT_AUTHORITATIVE = "pass_not_authoritative"
UNNAMED_MODULE = "<unnamed module>"
DIFFUSION_GEMMA = "diffusion_gemma"
CRITERIA = {
    "loading": base.CRITERIA["loading"].replace(
        "LLaDAModelLM", "the family's publisher-named class"
    ),
    "logits": (
        "the network's own logits (Dream's with the shift off, "
        "Nemotron-Labs-Diffusion's under the input's bidirectional or causal "
        "attention) have the reference's shape and dtype and the SHA-256 of the "
        "whole tensor is the reference's (bitwise)"
    ),
    "shift": (
        "with the shift on, the output at each valid position is the raw one of "
        "the position before it, and the first valid position keeps its own, "
        "bitwise"
    ),
    "block_cached": (
        "the publisher's block call (a causal pass over the prefix fills "
        "transformers' cache, the block attends to it and itself) on the "
        "network's backbone and output layer gives the reference's logits, "
        "bitwise"
    ),
    "block_one_pass": (
        "the network's one call with a structured mask gives the block's argmax "
        "of the reference at every position, and differs from it by at most "
        f"{CPU_STRUCTURED_TOLERANCE} at the reference's sampled coordinates"
    ),
    "tokenizer": (
        "chat: for each message list of the CPU reference's chat, the chat template "
        "with add_generation_prompt, tokenised without special tokens, gives the "
        "reference's input_ids exactly, and the configuration's mask id is the "
        "published mask token; prompts: the same for every fixed generation "
        "prompt's question"
    ),
    "generation": (
        "the sampler's tokens up to the row's end and its nfe are those the "
        "registered comparison recorded for the form, and the routine's: its "
        "output cut one past its first EOS, and its nfe corrected for the known "
        "differences of the two counts"
    ),
    "teacher_forced": (
        "every call of the routine, made again on its states with the cache, "
        "gives logits with the SHA-256 the registered comparison recorded, and as "
        "many of them equal the routine's as it recorded"
    ),
    "strict": f"{STRICT_CHECK}. The registered rule: {cases.CPU_STRICT_CRITERION}",
    "generate": (
        "generate(prompt, max_new_tokens, block_length, threshold, temperature, "
        "eos_token_id), after torch.manual_seed with the run's seed, returns the "
        "routine's recorded output_ids and nfe exactly"
    ),
    "prediction": base.CRITERIA["prediction"],
    "loss": base.CRITERIA["loss"].replace("llada_method()", "the family's method"),
}

CONFIRMATION_CHECK = (
    "the registered criterion's own judgement (judge_run_cached_bitwise and "
    "judge_cached_bitwise of compare_nemotron_generation.py), applied to the "
    "present library: the sampler's cached runs are made here, and the bits of "
    "a pair are compared from the shape, dtype and SHA-256 of the sampler's "
    "logits and of those recorded of the routine's; whether the routine's "
    "logits are finite is read from the registered comparison; not a rerun of "
    "the registered comparison, whose record and verdict are unchanged"
)
GPU_CRITERIA = {
    "loading": CRITERIA["loading"],
    "logits": CRITERIA["logits"],
    "shift": CRITERIA["shift"],
    "tokenizer": (
        "chat: for each message list of the reference's chat (Dream's GPU "
        "reference; Nemotron-Labs-Diffusion's CPU reference, the only one of its "
        "network), the chat template with add_generation_prompt, tokenised "
        "without special tokens, gives the reference's input_ids exactly, and the "
        "configuration's mask id is the published mask token; prompts: the same "
        "for every fixed generation prompt's question"
    ),
    "generation": base.CRITERIA["generation"],
    "confirmation": (
        f"one primary run (temperature 0), by {CONFIRMATION_CHECK}. pass: it "
        "meets the criterion; fail: it fails; inconclusive: it is out of the "
        f"criterion's scope. The criterion: {cases.GPU_CONFIRMATION_2_CRITERION}"
    ),
    "confirmation_set": (
        "the whole set by the same judgement, the required routes and endings "
        "included; a run that raised leaves it not run"
    ),
    "generate": CRITERIA["generate"] + " (the primary runs)",
    "prediction": CRITERIA["prediction"],
    "loss": CRITERIA["loss"],
}

Key = base.Key
Items = list[dict[str, Any]]


def criteria_of(family: Family, mode: Mode) -> dict[str, str]:
    """The criteria the result file states: on the GPU, those of the kinds
    planned for the family."""
    if mode.name == "cpu":
        return CRITERIA
    kinds = {kind for _, kind, _, _ in planned_comparisons(family, mode)}
    return {kind: text for kind, text in GPU_CRITERIA.items() if kind in kinds}


# --- the plan -----------------------------------------------------------------------


def runs_of_the_set(mode: Mode = CPU) -> tuple[Any, ...]:
    return cases.SETS[mode.set].runs


def primary_runs() -> list[Any]:
    """The runs of the GPU set that decide its verdict."""
    return [run for run in runs_of_the_set(GPU) if cases.setting_of(run).primary]


def _logits_cases(family: Family, mode: Mode = CPU) -> list[str]:
    if family is DREAM:
        return list(base.cases_of(mode.name))
    if mode.name == "gpu":
        return []  # the network has no recorded GPU logits
    return [name for name, kind in NETWORK_INPUTS.items() if kind != "block"]


def _prediction_cases(family: Family, mode: Mode = CPU) -> list[str]:
    if family is DREAM:
        return list(base.cases_of(mode.name))
    return [name for name, kind in NETWORK_INPUTS.items() if kind == "bidirectional"]


def _block_cases() -> list[str]:
    return [name for name, kind in NETWORK_INPUTS.items() if kind == "block"]


def _planned_on_the_gpu(name: str, family: Family) -> list[Key]:
    planned: list[Key] = []
    for entrance in base.ENTRANCES:
        if entrance == "plain":
            planned.append((entrance, "loading", "checkpoint", None))
        if family is DREAM:
            for kind in ("logits", "shift"):
                planned += [(entrance, kind, c, None) for c in base.GPU_CASES]
            planned.append((entrance, "tokenizer", "chat", None))
            planned += [
                (entrance, "generation", run, form)
                for run in RECORDED_RUNS[name]
                for form in base.FORMS
            ]
            continue
        planned += [(entrance, "tokenizer", c, None) for c in ("chat", "prompts")]
        planned += [
            (entrance, "confirmation", run.name, "cached") for run in primary_runs()
        ]
        planned.append((entrance, "confirmation_set", GPU_SET, "cached"))
        if entrance == "plain":
            planned += [
                (entrance, "generate", run.name, None) for run in primary_runs()
            ]
    planned += [
        ("plain", "prediction", c, None) for c in _prediction_cases(family, GPU)
    ]
    planned += [("plain", "loss", c, None) for c in base.LOSS_CASES]
    return planned


def planned_comparisons(
    family: Family, mode: Mode = CPU, name: str = "dream-v0-instruct-7b"
) -> list[Key]:
    """Every comparison, as ``(entrance, kind, case, form)``, in the order of
    the result file. ``name``: the checkpoint, on which only Dream's recorded
    generation runs on the GPU depend."""
    if mode.name == "gpu":
        return _planned_on_the_gpu(name, family)
    planned: list[Key] = []
    for entrance in base.ENTRANCES:
        if entrance == "plain":
            planned.append((entrance, "loading", "checkpoint", None))
        planned += [(entrance, "logits", c, None) for c in _logits_cases(family)]
        if family is DREAM:
            planned += [(entrance, "shift", c, None) for c in CPU_CASES]
            planned.append((entrance, "tokenizer", "chat", None))
            continue
        for kind in ("block_cached", "block_one_pass"):
            planned += [(entrance, kind, c, None) for c in _block_cases()]
        planned += [(entrance, "tokenizer", c, None) for c in ("chat", "prompts")]
        for run in runs_of_the_set():
            planned += [(entrance, "generation", run.name, form) for form in FORMS]
            planned.append((entrance, "teacher_forced", run.name, "cached"))
            planned.append((entrance, "strict", run.name, "cached"))
            if entrance == "plain":
                planned.append((entrance, "generate", run.name, None))
    planned += [("plain", "prediction", c, None) for c in _prediction_cases(family)]
    planned += [("plain", "loss", c, None) for c in base.LOSS_CASES]
    return planned


def _item(key: Key, verdict: str, **details: Any) -> dict[str, Any]:
    entrance, kind, case, form = key
    return {
        "entrance": entrance,
        "kind": kind,
        "case": case,
        "form": form,
        "verdict": verdict,
        "details": details,
    }


def _judged(key: Key, passed: bool, **details: Any) -> dict[str, Any]:
    return _item(key, "pass" if passed else "fail", **details)


# --- the references -----------------------------------------------------------------


def inputs_reference(references: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The reference that holds the network's inputs and the chat."""
    return next(references[k] for k in ("cpu", "gpu", "inputs") if k in references)


def _validate_nemotron(
    references: dict[str, dict[str, Any]], mode: Mode = CPU
) -> list[str]:
    """What differs from the recorded network inputs and the registered
    generation set (its definition's digest, pin, runs, inputs and weights,
    and the comparison made from this very record)."""
    errors: list[str] = []
    logits = inputs_reference(references)
    recorded = {
        name: value.get("attention") for name, value in logits["inputs"].items()
    }
    if list(recorded.items()) != list(NETWORK_INPUTS.items()):
        errors.append("the network inputs are not the recorded four, in their order")
    if list(logits["logits"]) != list(NETWORK_INPUTS):
        errors.append("the logits are not those of the four network inputs")
    if len(logits["chat"]["messages"]) < 2:
        errors.append("the chat does not hold two prompts or more")
    record, comparison = references["generation"], references["comparison"]
    names = [run.name for run in runs_of_the_set(mode)]
    try:
        compare.verify_record(record, mode.set)
        guard.check_digest(comparison, mode.set)
    except guard.Refused:
        errors.append("the generation references are not of the registered set")
        return errors
    if [run["name"] for run in comparison["runs"]] != names:
        errors.append("the comparison's runs are not the set's")
    elif comparison["publisher_record_sha256"] != guard.digest_of(record) or [
        run["publisher_run_sha256"] for run in comparison["runs"]
    ] != [guard.digest_of(run) for run in record["runs"]]:
        errors.append("the comparison was not made from this generation record")
    if not (
        record["weights_sha256"] == comparison["weights_sha256"] == cases.WEIGHTS_SHA256
    ):
        errors.append("the weights' SHA-256 is not the registered one")
    return errors


def validate(
    family: Family,
    references: dict[str, dict[str, Any]],
    mode: Mode = CPU,
    name: str = "dream-v0-instruct-7b",
) -> list[str]:
    """The ways the references differ from the registered cases (``name``: as
    in :func:`planned_comparisons`)."""
    if family is DREAM:
        return base.validate_references(references, mode.name, RECORDED_RUNS[name])
    try:
        return _validate_nemotron(references, mode)
    except (KeyError, TypeError, AttributeError, ValueError):
        return ["a reference is incomplete"]


def _environments(references: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The references' dtype and environment, with torch's release without
    its build tag (``+cpu``), as the registered tests compare it. A reference
    read for its inputs only is not among them."""
    found = []
    for kind, reference in references.items():
        if kind == "inputs":
            continue
        recorded = dict(reference["environment"])
        recorded["torch"] = str(recorded.get("torch")).split("+")[0]
        found.append({"dtype": reference.get("dtype"), "environment": recorded})
    return found


# --- the network's comparisons ------------------------------------------------------


@contextmanager
def _unshifted(network: Any) -> Generator[None]:
    """The network's outputs as the publisher's network gives them."""
    shift = network.config.shift_logits
    network.config.shift_logits = False
    try:
        yield
    finally:
        network.config.shift_logits = shift


def _largest_difference(logits: Tensor, expected: dict[str, Any]) -> float:
    return max(
        abs(float(logits[b, position, token]) - value)
        for b, position, token, value in expected["samples"]
    )


def _bitwise(key: Key, logits: Tensor, expected: dict[str, Any]) -> dict[str, Any]:
    """``logits`` against a recorded summary: shape, dtype and SHA-256; how
    far apart they are is recorded when they differ."""
    found = {
        "shape": list(logits.shape),
        "dtype": str(logits.dtype).removeprefix("torch."),
        "sha256": base.tensor_sha256(logits),
    }
    passed = all(found[field] == expected[field] for field in found)
    details: dict[str, Any] = {**found, "expected_sha256": expected["sha256"]}
    if not passed and found["shape"] == expected["shape"]:
        details["argmax_equal"] = logits.argmax(-1).tolist() == expected["argmax"]
        details["largest_sampled_difference"] = _largest_difference(logits, expected)
    return _judged(key, passed, **details)


def shifted_as_published(raw: Tensor, shifted: Tensor, valid: Tensor | None) -> bool:
    """Whether ``shifted`` is ``raw`` moved by one within each row's valid
    positions, the first of which keeps its own output."""
    if shifted.shape != raw.shape:
        return False
    rows = torch.ones(raw.shape[:2], dtype=torch.bool) if valid is None else valid
    for row in range(raw.shape[0]):
        first = int(rows[row].int().argmax())
        expected = torch.cat([raw[row, first : first + 1], raw[row, first:-1]])
        if not compare.bit_equal(shifted[row, first:], expected):
            return False
    return True


def compare_dream_network(
    entrance: str,
    network: Any,
    reference: dict[str, Any],
    items: Items,
    mode: Mode = CPU,
) -> None:
    for case in base.cases_of(mode.name):
        ids, valid = base._tensors(reference["inputs"][case], mode.device)
        with torch.no_grad():
            with _unshifted(network):
                raw = network(input_ids=ids, attention_mask=valid).logits
            shifted = network(input_ids=ids, attention_mask=valid).logits
        items.append(
            _bitwise((entrance, "logits", case, None), raw, reference["logits"][case])
        )
        passed = network.config.shift_logits is True and shifted_as_published(
            raw, shifted, valid
        )
        items.append(_judged((entrance, "shift", case, None), passed))


def dream_samplers(name: str) -> Callable[[dict[str, Any]], tuple[Sampler, int]]:
    """The sampler of a recorded run's options and its generated length: the
    family's sampler preset for a run of the routine's defaults, else the one
    ``test_published_generation.py`` builds from the options."""
    diffucoder = name.startswith("diffucoder")
    preset = diffucoder_sampler if diffucoder else dream_sampler
    recorded = recorded_diffucoder_sampler if diffucoder else recorded_dream_sampler

    def sampler_of(options: dict[str, Any]) -> tuple[Sampler, int]:
        if set(options) == {"max_new_tokens"}:
            return preset(), options["max_new_tokens"]
        return recorded(options)

    return sampler_of


def compare_dream_generation(
    entrance: str,
    name: str,
    model: Any,
    reference: dict[str, Any],
    device: str,
    items: Items,
) -> None:
    found: Items = []
    try:
        base.compare_generation(
            entrance,
            model,
            model.process.mask_token_id,
            reference,
            device,
            found,
            dream_samplers(name),
        )
    finally:
        # The result file states each criterion once.
        for item in found:
            del item["criterion"]
        items += found


def _cached_block(network: Any, ids: Tensor, prefix: int) -> Tensor:
    """The publisher's block call with transformers' cache, on the network's
    own backbone and output layer."""
    backbone, head = network._backbone_module(), network._output_layer()
    cache = DynamicCache(config=network.config)
    backbone(input_ids=ids[:, :prefix], cache=cache, is_causal=True)
    hidden = backbone(
        input_ids=ids[:, prefix:], cache=cache, is_causal=False
    ).last_hidden_state
    return head(hidden)


def compare_nemotron_network(
    entrance: str, network: Any, reference: dict[str, Any], items: Items
) -> None:
    for case, kind in NETWORK_INPUTS.items():
        inputs, expected = reference["inputs"][case], reference["logits"][case]
        ids = torch.tensor(inputs["input_ids"], device=CPU.device)
        length = ids.shape[1]
        cached = None
        with torch.no_grad():
            if kind == "bidirectional":
                logits = network(input_ids=ids).logits
            elif kind == "causal":
                mask = torch.ones(length, length, dtype=torch.bool).tril()
                logits = network(input_ids=ids, attention_mask=mask[None, None]).logits
            else:
                prefix = inputs["prefix"]
                cached = _cached_block(network, ids, prefix)
                mask = _structured_mask(length, prefix, CPU.device)
                logits = network(input_ids=ids, attention_mask=mask).logits
                logits = logits[:, prefix:]
        if cached is None:
            items.append(_bitwise((entrance, "logits", case, None), logits, expected))
            continue
        items.append(_bitwise((entrance, "block_cached", case, None), cached, expected))
        same_shape = list(logits.shape) == expected["shape"]
        argmax = same_shape and logits.argmax(-1).tolist() == expected["argmax"]
        difference = _largest_difference(logits, expected) if same_shape else None
        items.append(
            _judged(
                (entrance, "block_one_pass", case, None),
                argmax
                and difference is not None
                and difference <= CPU_STRUCTURED_TOLERANCE,
                argmax_equal=argmax,
                largest_sampled_difference=difference,
                tolerance=CPU_STRUCTURED_TOLERANCE,
            )
        )


# --- the tokenizer ------------------------------------------------------------------


def _chat_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _fixed_prompts() -> dict[str, Any]:
    return {**cases.PROMPTS, **cases.DEVELOPMENT_PROMPTS}


def _question(prompt: Any) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt.question}]


def compare_tokenizer(
    entrance: str,
    family: Family,
    tokenizer: Any,
    mask_token_id: int,
    chat: dict[str, Any],
    items: Items,
) -> None:
    equal = [
        _chat_ids(tokenizer, messages) == expected
        for messages, expected in zip(chat["messages"], chat["input_ids"], strict=True)
    ]
    mask = tokenizer.convert_ids_to_tokens(mask_token_id) == family.mask_token
    if family is DREAM:
        mask = mask and tokenizer.mask_token == family.mask_token
    name = type(tokenizer).__name__
    items.append(
        _judged(
            (entrance, "tokenizer", "chat", None),
            all(equal) and mask,
            tokenizer_class=name,
            equal=equal,
            mask_token_equal=mask,
        )
    )
    if family is DREAM:
        return
    prompts = {
        key: tuple(_chat_ids(tokenizer, _question(prompt))) == prompt.input_ids
        for key, prompt in _fixed_prompts().items()
    }
    items.append(
        _judged(
            (entrance, "tokenizer", "prompts", None),
            bool(prompts) and all(prompts.values()),
            tokenizer_class=name,
            prompts=len(prompts),
            different=sorted(key for key, same in prompts.items() if not same),
        )
    )


def _named_tokenizer(class_name: str, weights: Path) -> Any:
    tokenizer_class = getattr(transformers, class_name)
    return tokenizer_class.from_pretrained(weights, **base.from_pretrained_options())


def _auto_tokenizer(weights: Path) -> Any:
    return AutoTokenizer.from_pretrained(weights, **base.from_pretrained_options())


def observe_auto_tokenizer(
    name: str, weights: Path, chat: dict[str, Any]
) -> dict[str, Any]:
    """How ``AutoTokenizer`` reads the files, without remote code, beside the
    class the composed path names. Not judged."""
    named = _named_tokenizer(checkpoints()[name].tokenizer_class, weights)
    found: dict[str, Any] = {"named_class": type(named).__name__}
    try:
        auto = _auto_tokenizer(weights)
    except Exception as error:
        return {**found, "auto_reads": False, "error": type(error).__name__}
    return {
        **found,
        "auto_reads": True,
        "auto_class": type(auto).__name__,
        "chat_ids_equal_the_recorded": [_chat_ids(auto, m) for m in chat["messages"]]
        == chat["input_ids"],
        "size_equal": len(auto) == len(named),
        "special_tokens_equal": auto.special_tokens_map == named.special_tokens_map,
        "chat_template_equal": auto.chat_template == named.chat_template,
        "backend_equal": auto.backend_tokenizer.to_str()
        == named.backend_tokenizer.to_str(),
    }


# --- the generation set -------------------------------------------------------------

_SHARED: dict[str, Any] = {}


def _generation_tasks(entrance: str) -> list[tuple[int, str]]:
    kinds = ("cached", "uncached", "forced")
    if entrance == "plain":
        kinds = (*kinds, "generate")
    return [(index, kind) for index in range(len(runs_of_the_set())) for kind in kinds]


def _task_keys(entrance: str, name: str, kind: str) -> list[Key]:
    keys: dict[str, list[Key]] = {
        "cached": [
            (entrance, "generation", name, "cached"),
            (entrance, "strict", name, "cached"),
        ],
        "uncached": [(entrance, "generation", name, "uncached")],
        "forced": [(entrance, "teacher_forced", name, "cached")],
        "generate": [(entrance, "generate", name, None)],
    }
    return keys[kind]


def _same_logits(logits: Tensor, recorded: dict[str, Any]) -> bool:
    summary = recorded["logits"]
    return (
        list(logits.shape) == summary["shape"]
        and str(logits.dtype).removeprefix("torch.") == summary["dtype"]
        and compare.sha256(logits) == summary["sha256"]
    )


def _routine_end(
    recorded: dict[str, Any], setting: Any, mask_token_id: int
) -> tuple[list[int], str]:
    """The routine's output cut one past its first EOS, and how it ended."""
    length = len(recorded["input_ids"])
    masked = compare.masked_seed_blocks(
        compare.publisher_calls(recorded), length, setting.block_length, mask_token_id
    )
    cut = compare.cut_at_eos(recorded["output_ids"], length, cases.EOS_TOKEN_ID)
    return cut, compare.ending(
        cut, length, setting.block_length, cases.EOS_TOKEN_ID, masked
    )


def _sampled(
    entrance: str,
    model: Any,
    run: Any,
    recorded: dict[str, Any],
    compared: Any,
    form: str,
) -> Items:
    """The sampler's run in one form, and for the cached one the strict
    check on its calls."""
    setting = cases.setting_of(run)
    prompt = torch.tensor([recorded["input_ids"]])
    with torch.no_grad():
        output, calls, logits = compare.run_sampler(
            model, prompt, run.max_new_tokens, setting, form == "cached"
        )
    tokens = output.tokens[0, : int(output.lengths[0])].tolist()
    nfe = int(output.nfe)
    routine = compare.publisher_calls(recorded)
    cut, end = _routine_end(recorded, setting, model.process.mask_token_id)
    expected = compare.expected_nfe(recorded["nfe"], end, setting.block_length)
    before = compared["forms"][form]
    details = {
        "ending": end,
        "tokens_equal_the_routines": tokens == cut,
        "tokens_equal_the_recorded_comparisons": tokens == before["dlmkit_tokens"],
        "nfe": nfe,
        "expected_nfe": expected,
        "routine_nfe": recorded["nfe"],
        "recorded_comparison_nfe": before["dlmkit_nfe"],
    }
    items = [
        _judged(
            (entrance, "generation", run.name, form),
            tokens == cut == before["dlmkit_tokens"]
            and nfe == expected == before["dlmkit_nfe"],
            **details,
        )
    ]
    if form != "cached":
        return items
    pairing = compare.pair_calls(
        calls,
        routine,
        eos_seed_extra_block=end == "eos_seed" and setting.block_length > 1,
    )
    equal = [_same_logits(logits[i], recorded["calls"][j]) for i, j in pairing.pairs]
    items.append(
        _judged(
            (entrance, "strict", run.name, "cached"),
            bool(equal)
            and all(equal)
            and pairing.diverged_at is None
            and pairing.publisher_only_expected,
            pairs=len(equal),
            bitwise_equal=sum(equal),
            diverged_at=pairing.diverged_at,
            routine_only=len(pairing.publisher_only),
            routine_only_expected=pairing.publisher_only_expected,
        )
    )
    return items


def _forced(
    entrance: str, model: Any, run: Any, recorded: dict[str, Any], compared: Any
) -> dict[str, Any]:
    with torch.no_grad():
        forced = compare.teacher_forced(
            model,
            compare.publisher_calls(recorded),
            len(recorded["input_ids"]),
            run.max_new_tokens,
            cases.setting_of(run).block_length,
            True,
        )
    before = compared["forms"]["cached"]["teacher_forced"]
    equal = sum(
        _same_logits(logits, call)
        for logits, call in zip(forced, recorded["calls"], strict=True)
    )
    as_compared = [compare.sha256(logits) for logits in forced] == [
        call["dlmkit_sha256"] for call in before["per_call"]
    ]
    return _judged(
        (entrance, "teacher_forced", run.name, "cached"),
        as_compared and equal == before["bitwise_equal"],
        calls=len(forced),
        equal_the_routines=equal,
        recorded_equal=before["bitwise_equal"],
        equal_the_recorded_comparisons=as_compared,
    )


def _generated(network: Any, run: Any, recorded: dict[str, Any]) -> dict[str, Any]:
    """The model's own ``generate``; the default generator is given back as
    it was."""
    setting = cases.setting_of(run)
    device = next(network.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(setting.seed or 0)
        ids, nfe = network.generate(
            torch.tensor([recorded["input_ids"]], device=device),
            run.max_new_tokens,
            setting.block_length,
            threshold=setting.threshold,
            temperature=setting.temperature,
            eos_token_id=cases.EOS_TOKEN_ID,
        )
    same = ids.tolist() == [recorded["output_ids"]]
    return _judged(
        ("plain", "generate", run.name, None),
        same and nfe == recorded["nfe"],
        ids_equal=same,
        length=ids.shape[1],
        nfe=nfe,
        routine_nfe=recorded["nfe"],
        mask_before_eos=compare.mask_before_eos(
            recorded["output_ids"],
            len(recorded["input_ids"]),
            cases.EOS_TOKEN_ID,
            network.config.mask_token_id,
        ),
    )


def _generation_task(task: tuple[int, str]) -> Items:
    """One task on the shared model. An exception leaves its comparisons not
    run, with a diagnostic that holds no message."""
    index, kind = task
    entrance, model = _SHARED["entrance"], _SHARED["model"]
    run = runs_of_the_set()[index]
    recorded = _SHARED["references"]["generation"]["runs"][index]
    compared = _SHARED["references"]["comparison"]["runs"][index]
    torch.set_num_threads(1)
    try:
        if kind == "generate":
            return [_generated(model.network, run, recorded)]
        if kind == "forced":
            return [_forced(entrance, model, run, recorded, compared)]
        return _sampled(entrance, model, run, recorded, compared, kind)
    except Exception as error:
        return _failed(entrance, run.name, kind, error)


def _failed(entrance: str, name: str, kind: str, error: BaseException) -> Items:
    details = {
        "reason": "execution_error",
        "error": base.execution_error(entrance, error),
    }
    return [
        _item(key, "not_run", **details) for key in _task_keys(entrance, name, kind)
    ]


def _results(
    entrance: str, tasks: list[tuple[int, str]], workers: int
) -> Iterable[tuple[tuple[int, str], Items]]:
    """Each task with its items, as they finish. The workers are forked, so
    that they share the loaded model; one that dies leaves its tasks not
    run."""
    if workers == 1:
        for task in tasks:
            yield task, _generation_task(task)
        return
    runs = runs_of_the_set()
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = {pool.submit(_generation_task, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                items = future.result()
            except Exception as error:
                items = _failed(entrance, runs[task[0]].name, task[1], error)
            yield task, items


def compare_generation_set(
    entrance: str,
    model: Any,
    references: dict[str, dict[str, Any]],
    workers: int,
    items: Items,
) -> None:
    _SHARED.update(entrance=entrance, model=model, references=references)
    try:
        tasks = _generation_tasks(entrance)
        for (index, kind), found in _results(entrance, tasks, workers):
            items += found
            print(
                entrance,
                runs_of_the_set()[index].name,
                kind,
                [item["verdict"] for item in found],
                flush=True,
            )
    finally:
        _SHARED.clear()


# --- the GPU confirmation set -------------------------------------------------------

OUTCOMES = {
    compare.MEETS: "pass",
    compare.FAILS: "fail",
    compare.OUT: "inconclusive",
}


def _evidence(
    model: Any, run: Any, recorded: dict[str, Any], compared: dict[str, Any], form: str
) -> dict[str, Any]:
    """The sampler's run in one form, in the fields of the comparison's
    record that the registered judgement reads."""
    setting = cases.setting_of(run)
    device = next(model.parameters()).device
    with torch.no_grad():
        output, calls, logits = compare.run_sampler(
            model,
            torch.tensor([recorded["input_ids"]], device=device),
            run.max_new_tokens,
            setting,
            form == "cached",
        )
    _, end = _routine_end(recorded, setting, model.process.mask_token_id)
    pairing = compare.pair_calls(
        calls,
        compare.publisher_calls(recorded),
        eos_seed_extra_block=end == "eos_seed" and setting.block_length > 1,
    )
    finite = {
        pair["publisher_call"]: pair["publisher_finite"]
        for pair in compared["forms"][form]["pairing"]["paired"]
    }
    return {
        "dlmkit_tokens": output.tokens[0, : int(output.lengths[0])].tolist(),
        "dlmkit_nfe": int(output.nfe),
        "dlmkit_call_inputs": [
            {
                "kind": call.kind,
                "cache_length": call.start,
                "input_ids": list(call.tokens[call.start :]),
            }
            for call in calls
        ],
        "pairing": {
            "paired": [
                {
                    "dlmkit_call": i,
                    "publisher_call": j,
                    "sha256": compare.sha256(logits[i]),
                    "dtype": str(logits[i].dtype).removeprefix("torch."),
                    "shape": list(logits[i].shape),
                    # None, which the judgement refuses, for a call the
                    # registered comparison did not pair.
                    "publisher_finite": finite.get(j),
                    "dlmkit_finite": bool(torch.isfinite(logits[i]).all()),
                }
                for i, j in pairing.pairs
            ]
        },
    }


def _beside_the_records(
    evidence: dict[str, Any], recorded: dict[str, Any], before: dict[str, Any]
) -> dict[str, Any]:
    """A run beside the routine's and the one the registered comparison
    recorded of the sampler."""
    summaries = [call["logits"] for call in recorded["calls"]]
    pairs = evidence["pairing"]["paired"]
    cut = compare.cut_at_eos(
        recorded["output_ids"], len(recorded["input_ids"]), cases.EOS_TOKEN_ID
    )
    return {
        "tokens_equal_the_routines": evidence["dlmkit_tokens"] == cut,
        "tokens_equal_the_recorded_comparisons": evidence["dlmkit_tokens"]
        == before["dlmkit_tokens"],
        "nfe": evidence["dlmkit_nfe"],
        "routine_nfe": recorded["nfe"],
        "recorded_comparison_nfe": before["dlmkit_nfe"],
        "pairs": len(pairs),
        "bitwise_equal": sum(
            all(
                pair[field] == summaries[pair["publisher_call"]][field]
                for field in ("shape", "dtype", "sha256")
            )
            for pair in pairs
        ),
    }


def _built_run(
    model: Any, run: Any, recorded: dict[str, Any], compared: dict[str, Any]
) -> dict[str, Any]:
    """A run of the comparison the registered judgement reads, in both
    forms (it refuses a run without them)."""
    _, end = _routine_end(recorded, cases.setting_of(run), model.process.mask_token_id)
    return {
        "name": run.name,
        "ending": end,
        "publisher_run_evidence_sha256": compared["publisher_run_evidence_sha256"],
        "forms": {
            form: _evidence(model, run, recorded, compared, form) for form in FORMS
        },
    }


def _judged_run(
    entrance: str,
    run: Any,
    recorded: dict[str, Any],
    compared: dict[str, Any],
    built: dict[str, Any],
) -> dict[str, Any]:
    judged = compare.judge_run_cached_bitwise(recorded, built, cases.setting_of(run))
    beside = _beside_the_records(
        built["forms"]["cached"], recorded, compared["forms"]["cached"]
    )
    outcome = judged.pop("outcome")
    return _item(
        (entrance, "confirmation", run.name, "cached"),
        OUTCOMES[outcome],
        **{"judged": outcome, **judged, **beside},
    )


def _attempt(
    entrance: str, compute: Callable[[], Any]
) -> tuple[Any, dict[str, Any] | None]:
    """``compute()``, or why it raised, with a diagnostic that holds no
    message."""
    try:
        return compute(), None
    except Exception as error:
        return None, {
            "reason": "execution_error",
            "error": base.execution_error(entrance, error),
        }


def _confirm_run(
    entrance: str,
    model: Any,
    run: Any,
    recorded: dict[str, Any],
    compared: dict[str, Any],
) -> tuple[Items, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """One run of the GPU set: its judged comparisons (none at a positive
    temperature), its observations, the run as the set's judgement reads it
    and why it could not be made, if it raised."""
    primary = cases.setting_of(run).primary
    items: Items = []
    seen: dict[str, Any] = {"primary": primary}

    def place(name: str, item: dict[str, Any]) -> None:
        if primary:
            items.append(item)
        else:
            seen[name] = item["details"]

    built, raised = _attempt(
        entrance, lambda: _built_run(model, run, recorded, compared)
    )
    if raised is None:
        place("cached", _judged_run(entrance, run, recorded, compared, built))
        seen["uncached"] = _beside_the_records(
            built["forms"]["uncached"], recorded, compared["forms"]["uncached"]
        )
    else:
        key: Key = (entrance, "confirmation", run.name, "cached")
        place("cached", _item(key, "not_run", **raised))
    forced, failure = _attempt(
        entrance, lambda: _forced(entrance, model, run, recorded, compared)["details"]
    )
    seen["teacher_forced"] = failure or forced
    if entrance == "plain":
        item, failure = _attempt(
            entrance, lambda: _generated(model.network, run, recorded)
        )
        if failure is not None:
            item = _item((entrance, "generate", run.name, None), "not_run", **failure)
        place("generate", item)
    return items, seen, built, raised


def compare_confirmation_set(
    entrance: str,
    model: Any,
    references: dict[str, dict[str, Any]],
    record: dict[str, Any],
) -> None:
    """The GPU set, one run after another: the primary runs in the cached
    form and the set are judged; the uncached form, the teacher-forced calls
    and the runs at a positive temperature are observations."""
    items: Items = record["items"]
    observed = record["observations"] = {}
    built_runs = []
    raised = None
    for run, recorded, compared in zip(
        runs_of_the_set(GPU),
        references["generation"]["runs"],
        references["comparison"]["runs"],
        strict=True,
    ):
        found, seen, built, failure = _confirm_run(
            entrance, model, run, recorded, compared
        )
        items += found
        observed[run.name] = seen
        built_runs.append(built)
        raised = raised or failure
        print(entrance, run.name, [item["verdict"] for item in found], flush=True)
    key: Key = (entrance, "confirmation_set", GPU_SET, "cached")
    if raised is not None:
        items.append(_item(key, "not_run", **raised))
        return
    judged = compare.judge_cached_bitwise(
        {"set": GPU_SET, "runs": built_runs}, references["generation"]
    )
    fields = ("reasons", "coverage", "out_of_scope")
    items.append(_item(key, judged["verdict"], **{f: judged.get(f) for f in fields}))


# --- the entrances ------------------------------------------------------------------


def _load_plain(
    family: Family, weights: Path, mode: Mode = CPU
) -> tuple[Any, dict[str, Any]]:
    """The plain network and its loading check, as ``plain_gate.py`` makes
    it."""
    register_plain_models()
    names = base._checkpoint_names(weights)
    network, info = AutoModel.from_pretrained(
        weights,
        **base.from_pretrained_options(
            dtype=mode.dtype, output_loading_info=True, use_safetensors=True
        ),
    )
    network = network.to(mode.device).eval()
    lists = base.LOADING_INFO[:-1]
    loading: dict[str, Any] = {
        kind: sorted(str(k[0] if isinstance(k, tuple) else k) for k in info[kind])
        if kind in info
        else None
        for kind in lists
    }
    loading["error_msgs"] = len(info["error_msgs"]) if "error_msgs" in info else None
    loading["class"] = type(network).__name__
    state = network.state_dict()
    loading["names_equal_the_checkpoint"] = sorted(state) == names
    loading["dtypes"] = sorted(
        {str(value.dtype).removeprefix("torch.") for value in state.values()}
    )
    passed = (
        type(network) is family.model_class
        and all(loading[kind] == [] for kind in lists)
        and loading["error_msgs"] == 0
        and loading["names_equal_the_checkpoint"]
        and loading["dtypes"] == [mode.dtype_name]
    )
    return network, _judged(("plain", "loading", "checkpoint", None), passed, **loading)


def _entrance(
    entrance: str,
    name: str,
    weights: Path,
    references: dict[str, dict[str, Any]],
    conditions: Sequence[str],
    workers: int,
    result: dict[str, Any],
    record: dict[str, Any],
    mode: Mode = CPU,
) -> None:
    """Load one entrance and compare, adding to ``record`` as it goes, so
    that what completed before an exception is kept."""
    family = CHECKPOINTS[name]
    reference = inputs_reference(references)
    config = json.loads((weights / "config.json").read_text())
    items: Items = record["items"]
    model: Any
    if entrance == "composed":
        model = from_directory(
            name, weights, **base.from_pretrained_options(dtype=mode.dtype)
        )
        model = model.to(mode.device).eval()
        network = model.network
        tokenizer = _named_tokenizer(checkpoints()[name].tokenizer_class, weights)

        def loss(batch: dict[str, Tensor], generator: torch.Generator) -> Any:
            return model(**batch, generator=generator)

    else:
        network, loading = _load_plain(family, weights, mode)
        items.append(loading)
        method = family.method(mask_token_id=network.config.mask_token_id)
        model = method.bind(network).to(mode.device)
        tokenizer = (
            _auto_tokenizer(weights)
            if family.tokenizer_class is None
            else _named_tokenizer(family.tokenizer_class, weights)
        )

        def loss(batch: dict[str, Tensor], generator: torch.Generator) -> Any:
            return model.method.loss(network, batch, generator=generator)

    # Nemotron-Labs-Diffusion's inputs have no padding and record none.
    inputs = {
        case: {"attention_mask": None, **value}
        for case, value in reference["inputs"].items()
    }
    attention = base.check_attention_flags(
        lambda ids, mask: network(input_ids=ids, attention_mask=mask).logits,
        _environments(references),
        inputs[CPU_CASES[0]],
        mode.device,
        conditions,
    )
    result["conditions"]["attention_in_call"][entrance] = attention
    if attention:
        for field, difference in attention.items():
            result["conditions"]["differences"][field] = {
                **difference,
                "entrance": entrance,
            }
        record["skipped"] = "attention_conditions"
        return
    if family is DREAM:
        compare_dream_network(entrance, network, reference, items, mode)
    elif mode.name == "cpu":
        compare_nemotron_network(entrance, network, reference, items)
    compare_tokenizer(
        entrance, family, tokenizer, config["mask_token_id"], reference["chat"], items
    )
    base.prediction_summaries(
        model.predict,
        {"inputs": inputs},
        _prediction_cases(family, mode),
        mode.device,
        record["prediction"],
    )
    pad = config.get("pad_token_id")
    base.loss_summaries(
        loss,
        base.loss_batches(
            reference, config["eos_token_id"] if pad is None else pad, mode.device
        ),
        mode.device,
        record["loss"],
    )
    if family is NEMOTRON and mode.name == "cpu":
        compare_generation_set(entrance, model, references, workers, items)
    elif family is NEMOTRON:
        compare_confirmation_set(entrance, model, references, record)
    elif mode.name == "gpu":
        compare_dream_generation(
            entrance, name, model, references["generation"], mode.device, items
        )


# --- the verdicts -------------------------------------------------------------------


def relations(
    family: Family, records: dict[str, dict[str, Any]], mode: Mode = CPU
) -> list[dict[str, Any]]:
    """The plain entrance's predictions and losses against the composed
    entrance's, by the rule of ``plain_gate.relations``."""
    found = []
    for kind, names in (
        ("prediction", _prediction_cases(family, mode)),
        ("loss", base.LOSS_CASES),
    ):
        for case in names:
            key: Key = ("plain", kind, case, None)
            sides = {
                entrance: records[entrance][kind].get(case) for entrance in records
            }
            absent = next(
                (entrance for entrance in ("plain", "composed") if not sides[entrance]),
                None,
            )
            if absent is not None:
                found.append(_item(key, "not_run", **base._missing(records[absent])))
                continue
            summaries = [
                {k: v for k, v in side["summary"].items() if k != "value"}
                for side in sides.values()
            ]
            details = {
                "same_process": True,
                "deterministic_algorithms": (
                    torch.are_deterministic_algorithms_enabled()
                ),
                **sides,
            }
            if not all(side["repeat_equal"] for side in sides.values()):
                details["reason"] = "an entrance's repeat of the call differs"
                found.append(_item(key, "inconclusive", **details))
            else:
                equal = summaries[0] == summaries[1]
                found.append(_judged(key, equal, **details))
    return found


def _counterpart(key: Key, mode: Mode = CPU) -> Key:
    _, kind, case, form = key
    if kind == "generate":
        run = "generation" if mode.name == "cpu" else "confirmation"
        return ("composed", run, case, "cached")
    return ("composed", kind, case, form)


def judge(
    family: Family,
    records: dict[str, dict[str, Any]] | None,
    skipped: dict[str, Any] | None,
    mode: Mode = CPU,
    name: str = "dream-v0-instruct-7b",
) -> list[dict[str, Any]]:
    """The planned comparisons in order, each as found or not run, with the
    rule of the composed counterpart (``name``: as in
    :func:`planned_comparisons`)."""
    planned = planned_comparisons(family, mode, name)
    if records is None:
        return [_item(key, "not_run", **(skipped or {})) for key in planned]
    every = [item for record in records.values() for item in record["items"]]
    found = {
        base._key(item): item for item in [*every, *relations(family, records, mode)]
    }
    comparisons = []
    for key in planned:
        entrance, kind = key[:2]
        item = found.get(key)
        if item is None:
            item = _item(key, "not_run", **base._missing(records[entrance]))
        counterpart = found.get(_counterpart(key, mode))
        if (
            entrance == "plain"
            and kind in REFERENCE_KINDS
            and item["verdict"] in ("pass", "fail")
            and (counterpart is None or counterpart["verdict"] != "pass")
        ):
            item["details"]["outcome"] = item["verdict"]
            item["details"]["reason"] = (
                "the composed entrance did not reproduce the reference"
            )
            item["verdict"] = "inconclusive"
        comparisons.append(item)
    return comparisons


def qualified(items: Sequence[dict[str, Any]], reasons: Sequence[str]) -> str:
    """The overall verdict of ``items``; a pass is unqualified only when
    there is no reason against the run's authority."""
    verdict = base.overall(items)
    return NOT_AUTHORITATIVE if verdict == "pass" and reasons else verdict


def set_verdicts(
    comparisons: Sequence[dict[str, Any]], reasons: Sequence[str]
) -> dict[str, str]:
    """The generation set's result for each entrance: that of the strict
    check over every run of the set."""
    return {
        entrance: qualified(
            [
                item
                for item in comparisons
                if item["entrance"] == entrance and item["kind"] == "strict"
            ],
            reasons,
        )
        for entrance in base.ENTRANCES
    }


def required_case_reports(
    comparisons: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """For each entrance, each case the set requires: the runs it arose in
    (by the routine's ending, the registered definition), or not run. Only
    runs whose strict check was made count."""
    reports = {}
    for entrance in base.ENTRANCES:
        items = {
            (item["kind"], item["case"]): item
            for item in comparisons
            if item["entrance"] == entrance and item["form"] == "cached"
        }
        runs = [
            {"name": name, "ending": item["details"].get("ending")}
            for (kind, name), item in items.items()
            if kind == "generation"
            and items.get(("strict", name), {}).get("verdict")
            in ("pass", "fail", "inconclusive")
        ]
        arose = compare.required_cases({"set": SET, "runs": runs})
        reports[entrance] = {
            name: {
                "status": "observed" if arose[name] else "not run",
                "runs": arose[name],
                "definition": definition,
            }
            for name, definition in cases.SETS[SET].required.items()
        }
    return reports


def first_set_history() -> dict[str, Any]:
    """The first CPU set's recorded result, by the registered comparison: a
    pass needs every run's strict criterion. Read from the repository's
    record; nothing of it is run here."""
    path = base.REFERENCES / f"{HISTORY}.json"
    data = path.read_bytes()
    runs = json.loads(data)["runs"]
    failed = [
        run["name"] for run in runs if not run["forms"]["cached"]["strict"]["passed"]
    ]
    return {
        "set": "cpu",
        "verdict": "fail" if failed else "pass",
        "runs": len(runs),
        "runs_not_passed": failed,
        "run_here": False,
        "record": path.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "tracked_at_commit": base.tracked_at_commit(path, data),
    }


def gpu_set_report(
    comparisons: Sequence[dict[str, Any]], reasons: Sequence[str]
) -> dict[str, Any]:
    """What the result states of the GPU set: each entrance's verdict on it,
    and beside it the recorded one of the first confirmation set, which is
    not run here."""
    path = base.REFERENCES / f"{GPU_HISTORY}.gpu-confirmation.json"
    data = path.read_bytes()
    return {
        "set": GPU_SET,
        "check": CONFIRMATION_CHECK,
        "verdict": {
            item["entrance"]: qualified([item], reasons)
            for item in comparisons
            if item["kind"] == "confirmation_set"
        },
        "not_judged": "the uncached form, the teacher-forced calls and the runs "
        "at a positive temperature (observations)",
        "first_set": {
            "set": "gpu-confirmation",
            "verdict": json.loads(data)["gpu_criterion"]["verdict"],
            "run_here": False,
            "record": path.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "tracked_at_commit": base.tracked_at_commit(path, data),
        },
    }


def _is_namespace_inside(module: Any, root: Path) -> bool:
    """Whether ``module`` is a namespace package (which runs no code) whose
    directories are all inside ``root``."""
    spec = getattr(module, "__spec__", None)
    if spec is None or spec.origin is not None:
        return False
    if not isinstance(spec.loader, NamespaceLoader):
        return False
    entries = getattr(module, "__path__", None) or ()
    paths = [Path(entry).resolve() for entry in entries]
    return bool(paths) and all(path.is_relative_to(root) for path in paths)


def modules_not_of_the_repository(entrance: str = __name__) -> list[str]:
    """The names of the loaded modules of ``dlmkit`` and ``tests``, and of
    the entrance (the module ``entrance``, by default this one), that are
    neither a tracked file of the repository checked nor a namespace package
    inside it. Paths are compared with every symbolic
    link followed, so a link in the repository counts as the file it leads
    to. A name that is not a dotted identifier (it could hold a path) is
    given as :data:`UNNAMED_MODULE`."""
    listed = base._git("ls-files", "-z").stdout.split("\0")
    root = base.ROOT.resolve()
    tracked = {root / name for name in listed if name}
    found = []
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] not in ("dlmkit", "tests") and name != entrance:
            continue
        file = getattr(module, "__file__", None)
        if file is None:
            certified = _is_namespace_inside(module, root)
        else:
            certified = Path(file).resolve() in tracked
        if not certified:
            plain = all(part.isidentifier() for part in name.split("."))
            found.append(name if plain else UNNAMED_MODULE)
    return sorted(found)


def not_authoritative_because(
    paths: dict[str, Path], result: dict[str, Any], injected_listing: bool
) -> list[str]:
    """Why a pass of this run would not be one against the registered
    references: empty when they are the repository's own files at the
    recorded commit, the listing too, the working tree is that commit's and
    the loaded modules are its files."""
    reasons = []
    for kind, path in paths.items():
        registered = path.resolve() == (base.REFERENCES / path.name).resolve()
        if not (registered and result["references"][kind]["tracked_at_commit"]):
            reasons.append(f"the {kind} reference is not the registered file")
    if injected_listing or not base.tracked_at_commit(LISTING, LISTING.read_bytes()):
        reasons.append("the list of published files is not the registered one")
    if not (result["code"]["clean"] and result["code"]["commit"]):
        reasons.append("the code is not that of the recorded commit")
    if result["imports"]["other_modules"]:
        reasons.append("a loaded module is not a tracked file of the repository")
    return reasons


def result_set_problems(results: Sequence[dict[str, Any]]) -> list[str]:
    """What keeps ``results`` from being one authoritative pass of every
    checkpoint that the registry marks as validated in the families of the
    results' device, and nothing else, all of one clean commit.

    The families are the two of this entrance on the CPU, and DiffusionGemma
    with them on the GPU (``plain_gate_diffusion_gemma.py``, whose results
    have no composed entrance). The results of the two devices are two sets:
    a mixture is refused. A result without a device is the CPU's."""
    devices = {str(result.get("device", "cpu")) for result in results} or {"cpu"}
    if len(devices) > 1 or not devices <= set(MODES):
        return ["the results are not all of the CPU or all of the GPU"]
    formats = {family.name for family in CHECKPOINTS.values()}
    count = "two"
    if devices == {"cuda"}:
        formats.add(DIFFUSION_GEMMA)
        count = "three"
    required = [
        name
        for name, known in checkpoints().items()
        if known.validated and known.format in formats
    ]
    without_composed = {
        name for name in required if checkpoints()[name].format == DIFFUSION_GEMMA
    }
    problems = []
    for name in sorted(required):
        found = [result for result in results if result.get("model") == name]
        if len(found) != 1:
            problems.append(f"{name}: {len(found)} results")
            continue
        result = found[0]
        problems += [
            f"{name}: {field} is {result.get(field)}"
            for field in ("composed_verdict", "verdict")
            if result.get(field) != "pass"
            and not (field == "composed_verdict" and name in without_composed)
        ]
        if result.get("authoritative") is not True:
            problems.append(f"{name}: not authoritative")
        code = result.get("code") or {}
        commit = code.get("commit")
        if code.get("clean") is not True or not (isinstance(commit, str) and commit):
            problems.append(f"{name}: no clean commit")
    unknown = sum(result.get("model") not in required for result in results)
    if unknown:
        problems.append(
            f"{unknown} results of no validated checkpoint of the {count} families"
        )
    commits = {
        commit
        for result in results
        if isinstance(commit := (result.get("code") or {}).get("commit"), str)
    }
    if len(commits) > 1:
        problems.append(f"the results are of {len(commits)} commits")
    return problems


# --- the run ------------------------------------------------------------------------


def check_files(
    weights: Path, listed: dict[str, Any]
) -> tuple[weights_identity.CacheIntegrity, str]:
    """The files against the published ones, and the rule applied: a
    directory laid out as the revision's snapshot of a Hub cache is first
    checked as one."""
    repository, revision = listed["repository"], listed["revision"]
    snapshot = weights.resolve()
    layout = (weights_identity.cache_folder(repository), "snapshots", revision)
    if snapshot.parts[-3:] != layout:
        return check_published_files(snapshot, listed["files"]), "published_files"
    rule = "cache_snapshot_and_published_files"
    cache = weights_identity.check_cache_integrity(snapshot, repository, revision)
    if not cache.intact:
        return cache, rule
    return check_published_files(snapshot, listed["files"], cache.files), rule


def _skip(reason: str, explanation: str | None) -> dict[str, Any]:
    return {"reason": reason, "explanation": explanation}


def _versions() -> dict[str, dict[str, Any]]:
    """The difference from the versions the generation set registered for
    this side (Python, torch and transformers), if any."""
    here = {name: base._version(name) for name in ("torch", "transformers")}
    here["python"] = guard.python_version()
    try:
        guard.check_versions(here, cases.DLMKIT_ENVIRONMENT)
    except guard.Refused:
        return {
            "registered_versions": {
                "expected": dict(cases.DLMKIT_ENVIRONMENT),
                "found": here,
            }
        }
    return {}


def _checks(
    name: str,
    weights: Path | None,
    revision: str,
    references: dict[str, dict[str, Any]],
    listed: dict[str, Any],
    conditions: Sequence[str],
    result: dict[str, Any],
    mode: Mode = CPU,
) -> dict[str, Any] | None:
    """The checks before loading, in order; why the run is skipped, or
    ``None``."""
    known = checkpoints()[name]
    asked = (known.repository, revision)
    pairs = [(known.repository, known.revision)]
    pairs.append((listed["repository"], listed["revision"]))
    pairs += [
        # The comparison's record has no repository field.
        (reference.get("repository", known.repository), reference.get("revision"))
        for reference in references.values()
    ]
    if any(pair != asked for pair in pairs):
        return _skip(
            "revision",
            "the revision or repository differs from the known checkpoint's, the "
            "published files' or a reference's",
        )
    if weights is None:
        return _skip(
            "weights_unavailable",
            "--model could not be resolved to the files the gate reads",
        )
    integrity, rule = check_files(weights, listed)
    result["files"] = {
        "intact": integrity.intact,
        "rule": rule,
        "reason": integrity.reason,
        "files": integrity.files,
    }
    if not integrity.intact:
        return _skip("cache_integrity", integrity.reason)
    here = environment(torch.device(mode.device).type)
    result["environment"] = here
    differences = base.check_conditions(
        _environments(references), here, mode.dtype, conditions
    )
    if CHECKPOINTS[name] is NEMOTRON:
        differences.update(_versions())
    result["conditions"]["differences"] = differences
    if differences:
        return _skip(
            "conditions",
            "the environment differs from the references' in "
            + ", ".join(sorted(differences)),
        )
    return None


def _run(
    name: str,
    weights: Path,
    references: dict[str, dict[str, Any]],
    conditions: Sequence[str],
    workers: int,
    result: dict[str, Any],
    mode: Mode = CPU,
) -> dict[str, dict[str, Any]]:
    records = {entrance: base._new_record() for entrance in base.ENTRANCES}
    for entrance in base.ENTRANCES:
        try:
            _entrance(
                entrance,
                name,
                weights,
                references,
                conditions,
                workers,
                result,
                records[entrance],
                mode,
            )
        except Exception as error:
            records[entrance]["error"] = base.execution_error(entrance, error)
            traceback.clear_frames(error.__traceback__)
        base._free()
    result["observations"] = {
        "auto_tokenizer": observe_auto_tokenizer(
            name, weights, inputs_reference(references)["chat"]
        )
    }
    if CHECKPOINTS[name] is NEMOTRON and mode.name == "gpu":
        result["observations"]["generation"] = {
            entrance: record.pop("observations", None)
            for entrance, record in records.items()
        }
    return records


def run_gate(
    name: str,
    weights: Path | None,
    *,
    revision: str,
    model_argument: str | None = None,
    references: Path = base.REFERENCES,
    listed: dict[str, Any] | None = None,
    conditions: Sequence[str] | None = None,
    workers: int = 1,
    mode: Mode = CPU,
) -> dict[str, Any]:
    """Run the entrance on the files in ``weights`` and return the result
    (the content of the result file).

    Args:
        name: The known checkpoint, of :data:`CHECKPOINTS`.
        weights: The directory of its files; ``None`` when ``--model`` could
            not be resolved.
        revision: The revision asked for.
        model_argument: The form ``--model`` had.
        references: The directory of the reference files. Another than the
            repository's is for the tests: the run is not authoritative.
        listed: The published files of the checkpoint; by default the
            repository's listing. Given otherwise only by the tests: the run is
            not authoritative.
        conditions: The settings compared with the references; by default
            the mode's. Given otherwise only by the tests.
        workers: The processes of the generation runs (on the CPU).
        mode: :data:`CPU` or :data:`GPU`. With another device than its own
            only in the tests of the GPU's comparisons, which run on the CPU.
    """
    family = CHECKPOINTS[name]
    conditions = mode.conditions if conditions is None else conditions
    injected_listing = listed is not None
    listed = published_files()[name] if listed is None else listed
    loaded: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    read = {}
    paths = {}
    for kind, suffix in family.files(mode).items():
        path = paths[kind] = references / f"{name}.{suffix}.json"
        reference, problems, data = base.read_reference(kind, path)
        errors += problems
        if reference is not None:
            loaded[kind] = reference
        read[kind] = {
            "file": path.name,
            "sha256": None if data is None else hashlib.sha256(data).hexdigest(),
            "tracked_at_commit": data is not None
            and base.tracked_at_commit(path, data),
        }
    if not errors:
        errors = validate(family, loaded, mode, name)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "model": name,
        "model_argument": model_argument,
        "repository": checkpoints()[name].repository,
        "revision": revision,
        "device": mode.device,
        "dtype": mode.dtype_name,
        "references": read,
        "reference_errors": errors,
        "code": base.code_state(),
        "environment": None,
        "files": None,
        "conditions": {"differences": {}, "attention_in_call": {}},
        "criteria": criteria_of(family, mode),
        "execution_errors": dict.fromkeys(base.ENTRANCES),
        "observations": None,
        "skipped": None,
    }
    threads = torch.get_num_threads()
    if torch.device(mode.device).type == "cpu":
        torch.set_num_threads(1)
    records = None
    try:
        if errors:
            result["skipped"] = _skip(
                "reference_invalid",
                "the references differ from the recorded cases and runs",
            )
        else:
            result["skipped"] = _checks(
                name, weights, revision, loaded, listed, conditions, result, mode
            )
        if result["skipped"] is None:
            assert weights is not None
            records = _run(name, weights, loaded, conditions, workers, result, mode)
            result["execution_errors"] = {
                entrance: record["error"] for entrance, record in records.items()
            }
    finally:
        torch.set_num_threads(threads)
    others = modules_not_of_the_repository()
    result["imports"] = {
        "all_tracked_files_of_the_repository": not others,
        "other_modules": others,
    }
    reasons = not_authoritative_because(paths, result, injected_listing)
    result["authoritative"] = not reasons
    result["not_authoritative_because"] = reasons
    comparisons = judge(family, records, result["skipped"], mode, name)
    result["comparisons"] = comparisons
    if family is NEMOTRON and mode.name == "gpu":
        result["generation_set"] = gpu_set_report(comparisons, reasons)
    elif family is NEMOTRON:
        result["generation_set"] = {
            "set": SET,
            "check": STRICT_CHECK,
            "reporting": cases.CPU_2_REPORTING,
            "verdict": set_verdicts(comparisons, reasons),
            "required_cases": required_case_reports(comparisons),
            "first_set": first_set_history(),
        }
    for entrance, field in (("composed", "composed_verdict"), ("plain", "verdict")):
        result[field] = qualified(
            [item for item in comparisons if item["entrance"] == entrance], reasons
        )
    return result


# --- the command --------------------------------------------------------------------


def _workers(text: str) -> int:
    value = int(text)
    if not 1 <= value <= MAX_WORKERS:
        raise argparse.ArgumentTypeError(f"between 1 and {MAX_WORKERS}")
    return value


def _check_results(paths: Sequence[str]) -> int:
    problems = result_set_problems([json.loads(Path(p).read_text()) for p in paths])
    for problem in problems:
        print(problem)
    print("incomplete" if problems else "complete")
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--check-results"]:
        return _check_results(argv[1:])
    parser = argparse.ArgumentParser(description="The plain entrance.")
    parser.add_argument("--checkpoint", required=True, choices=sorted(CHECKPOINTS))
    parser.add_argument("--model", required=True, help="a repository id or a directory")
    parser.add_argument("--revision", required=True, help="the full commit hash")
    parser.add_argument("--output", type=Path, required=True, help="the result file")
    parser.add_argument("--device", choices=sorted(MODES), default="cpu")
    parser.add_argument("--workers", type=_workers, default=1)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="remove an existing result and partial file before the run",
    )
    args = parser.parse_args(argv)
    if args.device == "cuda":
        if args.workers != 1:
            raise SystemExit("--workers is for the CPU: a GPU run is one process")
        if torch.cuda.device_count() != 1:
            raise SystemExit(
                "--device cuda needs exactly one visible CUDA device "
                "(select it with CUDA_VISIBLE_DEVICES)"
            )
    if not base.hub_offline():
        raise SystemExit(
            "HF_HUB_OFFLINE must be 1 (or unset): the gate reads local files only"
        )
    output: Path = args.output
    existing = base.existing_entries(output)
    if existing and not args.overwrite:
        raise SystemExit(
            "the output or its partial file exists; remove it or pass --overwrite"
        )
    for path in existing:
        path.unlink()
    names = tuple(published_files()[args.checkpoint]["files"])
    try:
        try:
            weights: Path | None = base.resolve_weights(
                args.model, args.revision, patterns=names, required=names
            )
        except base.WeightsUnavailable:
            weights = None
        result = run_gate(
            args.checkpoint,
            weights,
            revision=args.revision,
            model_argument=base.model_argument(args.model),
            workers=args.workers,
            mode=MODES[args.device],
        )
        base.write_json(output, result)
    except KeyboardInterrupt:
        state = "the result is complete" if os.path.lexists(output) else "no result"
        print(f"interrupted: {state}", file=sys.stderr, flush=True)
        return base.INTERRUPTED
    counts: dict[str, dict[str, int]] = {name: {} for name in base.ENTRANCES}
    for item in result["comparisons"]:
        entrance = counts[item["entrance"]]
        entrance[item["verdict"]] = entrance.get(item["verdict"], 0) + 1
    print(f"verdict: {result['verdict']}", counts, flush=True)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
