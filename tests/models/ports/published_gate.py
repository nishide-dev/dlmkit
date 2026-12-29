"""The real-checkpoint gate of the publisher-named LLaDA: LLaDA-8B-Instruct
read with ``AutoModel.from_pretrained`` into ``LLaDAModelLM`` (no key
mapping), compared through ``llada_method`` and ``llada_sampler`` with the
registered references ``tests/models/ports/references/llada-8b-instruct.*``.

Not run by the test suite (``test_gate.py`` proves it on the CPU with
a tiny checkpoint). It runs from the repository root, in an environment
already provisioned with ``uv sync --locked --all-extras``, with the Hub's
library offline, on one visible GPU or on the CPU. The recommended way calls
the provisioned environment's interpreter directly, without bytecode files
(``-B``): the harness itself writes only the output, its partial file and
the output's parent directory, and no tool around it writes (what the
libraries it imports may write is not audited). Replace ``<one GPU>`` with
the device to use::

    CUDA_VISIBLE_DEVICES=<one GPU> HF_HUB_OFFLINE=1 .venv/bin/python -B \\
        tests/models/ports/published_gate.py \\
        --model GSAI-ML/LLaDA-8B-Instruct \\
        --revision 08b83a6feb34df1a6011b80c3c00c7563e963b07 \\
        --device cuda --dtype bfloat16 --output outputs/published-gate/gpu.json

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python -B \\
        tests/models/ports/published_gate.py \\
        --model GSAI-ML/LLaDA-8B-Instruct \\
        --revision 08b83a6feb34df1a6011b80c3c00c7563e963b07 \\
        --device cpu --dtype float32 --output outputs/published-gate/cpu.json

``uv run --offline --locked --all-extras python`` in place of
``.venv/bin/python`` also works without network, but uv may still write its
own state (it can synchronise the environment and its cache).

``--model`` is a repository id, read from the local Hub cache, or a
directory that is (or links to) the revision's snapshot in a Hub cache; the
result records which (``model_argument``: ``repository_id`` or
``directory``). A repository id is looked up with the Hub's library
(``snapshot_download`` with ``local_files_only=True``) restricted to the
files the gate reads (``GATE_FILES``: the configuration, the weights and
their index, the tokenizer's files), so the published files it never reads
(``.gitattributes``, ``README.md``, ``generation_config.json``, the
publisher's code) need not be cached. Either form must hold
``REQUIRED_FILES``.
``HF_HUB_OFFLINE`` is set to ``1`` when it is unset and any other value is
refused; every ``from_pretrained`` (the model's and the tokenizer's)
is given ``local_files_only=True`` and ``trust_remote_code=False``. It
selects no device: ``--device cuda`` is the one visible CUDA device (more
than one is refused) and ``CUDA_VISIBLE_DEVICES`` is never changed.

Files. The command refuses to start when the output or its partial file
(``<output>.partial``) is a symbolic link (dangling or not) or anything but
a regular file, ``--overwrite`` or not; when either is a regular file, it
refuses unless ``--overwrite`` is given, which removes it before the run, so
that no earlier result is left looking current. It creates the output's
parent directory, creates the partial file exclusively without following a
link (``O_CREAT | O_EXCL | O_NOFOLLOW``), writes the result to it and
renames it to the output (a link made at the output meanwhile is replaced,
its target untouched). An interruption (``KeyboardInterrupt``) before the
rename removes the partial file it created and exits with 130; a crash
before the rename leaves no output; after the rename the output is
complete. A hard kill (``SIGKILL``, a lost machine) before the rename may
leave the partial file, which the next run refuses until it is removed or
``--overwrite`` is given.

The mode follows the device: on a GPU the cases of ``*.gpu.json`` (seven),
the tokenizer and the eight runs of ``*.generation.json`` in the loop and
the step forms; on the CPU the cases of ``*.cpu.json`` (three) with one
intra-op thread, and the tokenizer. In order:

1. the references: the exact, ordered lists of cases and runs of the
   existing tests, no duplicate key, no extra entry; else nothing runs;
2. the revision asked for is the references' and the known checkpoint's;
   then ``--model`` resolved to the files the gate reads (else nothing runs,
   ``weights_unavailable``);
3. the cache's integrity (``weights_identity.check_cache_integrity``): the
   directory is laid out as the revision's snapshot and every file is the
   blob it links to; the SHA-256 of every file is recorded. This is not the
   checkpoint's identity (an internally consistent snapshot of other files
   passes). The model reproducing every reference comparison
   (``reproduction.references_reproduced``) is evidence that the files
   behave as those the references were recorded from, not a proof that
   every file is the pinned revision's;
4. the conditions: the dtype is the references'; torch is the lock's and the
   references'; transformers is the lock's; the numerical settings the
   references record (the GPU's name, TF32, the reduced-precision bfloat16
   reduction, deterministic algorithms; on the CPU the threads and the CPU
   capability) have the same type and value;
5. the model (``AutoModel.from_pretrained``), loaded, checked for the
   attention backends inside its attention call (the references' ``*_sdp``
   flags) and compared;
6. the comparisons, with the criteria of ``test_published_ports.py`` and
   ``test_published_generation.py``: the loading info present and empty and
   the model's tensor names the checkpoint's; the logits' shape, dtype and
   SHA-256 equal to the reference's; the chat template's ids equal; the
   generated tokens equal, with ``num_masked`` the count of masks. The
   references hold no loss and no prediction of the method, so neither is
   compared here.

Verdicts. ``pass`` and ``fail`` judge a comparison that ran. A comparison
that did not run is ``not_run`` with a structured
reason (``details.reason``): ``reference_invalid``, ``revision``,
``weights_unavailable`` (a fixed explanation, never the library's message),
``cache_integrity``, ``conditions``, ``attention_conditions``,
``execution_error`` (the model raised, out of memory included: the
exception's type and a fixed description are recorded, never its message)
or ``not_reached``. The verdict of the run is ``fail`` if a comparison
fails, else ``not_run`` if one did not run, else ``pass``; the exit
status is 0 only for ``pass`` and 1 otherwise.

A ``pass`` means that the model matches the publisher's references under
these criteria, and nothing more. There is no control by a second
implementation, no call is repeated to see whether it gives the same bits
again, and the method's prediction and loss are not judged.

What the result file holds. Not written: exception messages (only the
type and a fixed description), the text of the loading's error messages
(only their count), and names in the references that are not planned cases
or runs (only their count). Written as they are: the machine's fields that
``generate_references.environment`` records (its ``CUBLAS_WORKSPACE_CONFIG``
value included); values copied from the reference files (the dtype, the
environment fields, the expected hashes); the snapshot's file names and the
tensor names. No host name, device index or time is recorded by the
harness itself.

Conclusions depend on the references used: each is recorded with its
SHA-256 and whether it is the repository's tracked file at the recorded
commit, unmodified (``tracked_at_commit``); other references
(``--references``) are recorded, not checked against trusted digests.
"""

import os

if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import gc
import hashlib
import importlib.metadata
import json
import re
import stat
import subprocess
import sys
import tomllib
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import huggingface_hub
import torch
import torch.nn.functional as F
from huggingface_hub import constants as hub_constants
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors import safe_open
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

from dlmkit.methods.presets import llada_method, llada_sampler
from dlmkit.models.llada.modeling_llada import LLaDAModelLM
from dlmkit.samplers import Sampler, StepSampler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.models.ports import weights_identity  # noqa: E402
from tests.models.ports.generate_references import environment  # noqa: E402
from tests.models.ports.test_published_generation import (  # noqa: E402
    LLADA_RUNS,
)
from tests.models.ports.test_published_generation import (  # noqa: E402
    llada_sampler as recorded_run_sampler,
)
from tests.models.ports.test_published_ports import (  # noqa: E402
    CPU_CASES,
    GPU_CASES,
)
from tests.models.ports.test_published_ports import (  # noqa: E402
    _sha256 as tensor_sha256,
)
from tests.support.published_checkpoints import CHECKPOINTS  # noqa: E402

SCHEMA = 3
# The published checkpoints by name, with their repository and revision.
KNOWN = {row["name"]: row for row in CHECKPOINTS}
NAME = "llada-8b-instruct"
REFERENCES = Path(__file__).parent / "references"
# The one model the results are about; a result names it in each comparison.
ENTRANCES = ("publisher_named",)
FORMS = ("loop", "step")
LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
REFERENCE_KINDS = ("logits", "tokenizer", "generation")
SDP_FLAGS = ("flash_sdp", "mem_efficient_sdp", "math_sdp", "cudnn_sdp")
# The numerical settings each mode compares with the references (those of
# them a reference records); the attention backends are read inside the
# attention call, the others before loading.
GPU_CONDITIONS = (
    "gpu",
    "matmul_allow_tf32",
    "cudnn_allow_tf32",
    "bf16_reduced_precision_reduction",
    "deterministic_algorithms",
    *SDP_FLAGS,
)
CPU_CONDITIONS = ("threads", "cpu_capability", "deterministic_algorithms", *SDP_FLAGS)
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
VERDICTS = ("fail", "inconclusive", "not_run")
INTERRUPTED = 130
# The files the gate reads from a checkpoint (the configuration, the weights
# in one file or as an index with its shards, the tokenizer's files), as
# patterns of the Hub's library; other published files (the publisher's
# code, the generation configuration, the README) are never read.
GATE_FILES = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*-of-*.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
)
# Those of them every checkpoint of the gate has.
REQUIRED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")

ERROR_DESCRIPTIONS = {
    "out_of_memory": "the device ran out of memory",
    "exception": "an exception was raised; its message is not recorded",
}
REPRODUCTION = (
    "true when the model reproduces every "
    "reference comparison of this run (logits, tokenizer and, on the GPU, "
    "generation). It is evidence that the checkpoint behaves as the one the "
    "references were recorded from (the publisher's code on the pinned "
    "revision), on these finitely many comparisons; it does not prove that "
    "every file is the pinned revision's, and it holds only as far as the "
    "references used are the intended ones (see tracked_at_commit)"
)
CRITERIA = {
    "loading": (
        "AutoModel.from_pretrained (local files, no remote code) returns "
        "LLaDAModelLM with missing_keys, unexpected_keys, mismatched_keys and "
        "error_msgs all present and empty (the tensor names of the first three "
        "and the count of error_msgs are recorded), its tensor names are the "
        "checkpoint's and its tensors are in the requested dtype"
    ),
    "logits": (
        "the logits of the network call have the reference's shape and dtype "
        "and the SHA-256 of the whole tensor is the reference's sha256 "
        "(bitwise)"
    ),
    "tokenizer": (
        "for each message list of the reference's chat, the chat template "
        "with add_generation_prompt, tokenised without special tokens, gives "
        "the reference's input_ids exactly"
    ),
    "generation": (
        "the sampler's tokens equal the reference's output_ids exactly, and "
        "num_masked equals the count of mask tokens in the generated part"
    ),
}

Key = tuple[str, str, str, str | None]


# --- the plan of the comparisons ----------------------------------------------------


def mode_of(device: str) -> str:
    return "gpu" if torch.device(device).type == "cuda" else "cpu"


def cases_of(mode: str) -> tuple[str, ...]:
    return GPU_CASES if mode == "gpu" else CPU_CASES


def planned_comparisons(mode: str) -> list[Key]:
    """Every comparison of ``mode``, as ``(entrance, kind, case, form)``, in
    the order of the result file."""
    planned: list[Key] = [("publisher_named", "loading", "checkpoint", None)]
    planned += [("publisher_named", "logits", case, None) for case in cases_of(mode)]
    planned.append(("publisher_named", "tokenizer", "chat", None))
    if mode == "gpu":
        planned += [
            ("publisher_named", "generation", run, form)
            for run in LLADA_RUNS
            for form in FORMS
        ]
    return planned


def _key(item: dict[str, Any]) -> Key:
    return (item["entrance"], item["kind"], item["case"], item["form"])


def _item(key: Key, verdict: str, **details: Any) -> dict[str, Any]:
    entrance, kind, case, form = key
    return {
        "entrance": entrance,
        "kind": kind,
        "case": case,
        "form": form,
        "criterion": CRITERIA[kind],
        "verdict": verdict,
        "details": details,
    }


def overall(items: Sequence[dict[str, Any]]) -> str:
    """``fail`` if any item fails, else ``inconclusive``, else ``not_run``
    (also with no item), else ``pass``."""
    verdicts = {item["verdict"] for item in items}
    for verdict in VERDICTS:
        if verdict in verdicts:
            return verdict
    return "pass" if verdicts == {"pass"} else "not_run"


def execution_error(entrance: str, error: BaseException) -> dict[str, str]:
    """A diagnostic of ``error`` without its message (which can hold paths,
    device numbers or other processes' memory): the entrance, the type's
    qualified name and a fixed description."""
    kind = type(error)
    description = ERROR_DESCRIPTIONS[
        "out_of_memory" if isinstance(error, torch.OutOfMemoryError) else "exception"
    ]
    return {
        "entrance": entrance,
        "type": f"{kind.__module__}.{kind.__qualname__}",
        "description": description,
    }


# --- the references -----------------------------------------------------------------


class DuplicateKeyError(ValueError):
    def __init__(self, keys: list[str]) -> None:
        super().__init__(", ".join(keys))
        self.keys = keys


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    names = [name for name, _ in pairs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise DuplicateKeyError(duplicates)
    return dict(pairs)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    # Without optional locks, git status does not refresh and write the
    # index: the harness's git commands only read.
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        capture_output=True,
        text=True,
        check=False,
    )


def read_reference(
    kind: str, path: Path
) -> tuple[dict[str, Any] | None, list[str], bytes | None]:
    """A reference file read once: its content, the errors (fixed
    descriptions) and its bytes (``None`` when it cannot be read). It is
    refused when an object repeats a key, which a plain JSON reading would
    merge silently."""
    try:
        data = path.read_bytes()
    except OSError:
        return None, [f"the {kind} reference cannot be read"], None
    try:
        content = json.loads(data, object_pairs_hook=_unique)
    except DuplicateKeyError as error:
        return (
            None,
            [f"the {kind} reference has duplicate keys ({len(error.keys)})"],
            data,
        )
    except ValueError:
        return None, [f"the {kind} reference cannot be read as JSON"], data
    if not isinstance(content, dict):
        return None, [f"the {kind} reference is not a JSON object"], data
    return content, [], data


def tracked_at_commit(path: Path, data: bytes) -> bool:
    """Whether ``data``, read from ``path``, is the content of that file as
    the repository tracks it at the commit checked out (``HEAD``)."""
    try:
        relative = path.resolve().relative_to(ROOT)
    except ValueError:
        return False
    blob = _git("rev-parse", "--verify", "--quiet", f"HEAD:{relative.as_posix()}")
    digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return blob.returncode == 0 and blob.stdout.strip() == digest


def _require(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def _names_differ(what: str, found: list[Any], planned: list[str]) -> str:
    """A description of names ``found`` that are not ``planned`` in order,
    naming only planned names (those missing) and counting the others."""
    missing = [name for name in planned if name not in found]
    unplanned = sum(1 for name in found if name not in planned)
    return (
        f"the {what} are not the recorded ones in their order: {len(found)} "
        f"found, missing {missing}, {unplanned} not planned"
    )


def validate_references(
    references: dict[str, dict[str, Any]],
    mode: str,
    planned_runs: Sequence[str] = tuple(LLADA_RUNS),
) -> list[str]:
    """The ways the references differ from what the existing tests require:
    exactly the recorded cases and runs (``planned_runs``), in their order,
    each with its fields; the chat of two prompts at least. The descriptions
    are fixed and name a case or a run only when it is planned."""
    errors: list[str] = []
    logits = references[mode]
    cases = list(cases_of(mode))
    for kind, reference in references.items():
        for field in ("repository", "revision", "dtype"):
            _require(
                errors,
                isinstance(reference.get(field), str),
                f"the {kind} reference has no {field}",
            )
        _require(
            errors,
            isinstance(reference.get("environment"), dict),
            f"the {kind} reference has no environment",
        )
    inputs, summaries = logits.get("inputs"), logits.get("logits")
    if not isinstance(inputs, dict):
        errors.append("the reference has no inputs")
    else:
        _require(
            errors,
            list(inputs) == cases,
            _names_differ("inputs' cases", list(inputs), cases),
        )
        for case, value in inputs.items():
            if case not in cases:
                continue
            _require(
                errors,
                isinstance(value, dict)
                and isinstance(value.get("input_ids"), list)
                and "attention_mask" in value,
                f"the inputs of {case} are incomplete",
            )
    if not isinstance(summaries, dict):
        errors.append("the reference has no logits")
    else:
        _require(
            errors,
            list(summaries) == cases,
            _names_differ("logits' cases", list(summaries), cases),
        )
        for case, value in summaries.items():
            if case not in cases:
                continue
            _require(
                errors,
                isinstance(value, dict)
                and all(
                    field in value
                    for field in ("shape", "dtype", "sha256", "argmax", "samples")
                ),
                f"the logits of {case} are incomplete",
            )
    chat = logits.get("chat")
    _require(
        errors,
        isinstance(chat, dict)
        and isinstance(chat.get("messages"), list)
        and isinstance(chat.get("input_ids"), list)
        and len(chat["messages"]) == len(chat["input_ids"]) >= 2,
        "the chat does not hold two prompts or more with their ids",
    )
    if "generation" in references:
        runs = references["generation"].get("runs")
        if not isinstance(runs, list):
            errors.append("the generation has no runs")
        else:
            names = [run.get("name") if isinstance(run, dict) else None for run in runs]
            _require(
                errors,
                names == list(planned_runs),
                _names_differ("generation runs", names, list(planned_runs)),
            )
            for run in runs:
                _require(
                    errors,
                    isinstance(run, dict)
                    and isinstance(run.get("options"), dict)
                    and all(
                        field in run
                        for field in (
                            "seed",
                            "input_ids",
                            "attention_mask",
                            "output_ids",
                        )
                    ),
                    "a generation run is incomplete",
                )
    return errors


# --- the environment ---------------------------------------------------------------


def hub_offline() -> bool:
    return bool(hub_constants.HF_HUB_OFFLINE)


def from_pretrained_options(**options: Any) -> dict[str, Any]:
    """The options of every ``from_pretrained`` of the harness: local files
    only, never the publisher's code."""
    return {**options, "local_files_only": True, "trust_remote_code": False}


def locked_versions() -> dict[str, str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    return {
        package["name"]: package["version"]
        for package in lock["package"]
        if package["name"] in ("torch", "transformers")
    }


def _version(name: str) -> str:
    return importlib.metadata.version(name).split("+")[0]


def _same(a: Any, b: Any) -> bool:
    """Equal in type and value (``0`` is not ``False``)."""
    return type(a) is type(b) and a == b


def check_conditions(
    references: Sequence[dict[str, Any]],
    here: dict[str, Any],
    dtype: torch.dtype,
    conditions: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """The differences, by field, between the run and the references: the
    dtype, the versions and each field of ``conditions`` but the attention
    backends (read in the call) that a reference records. The first
    reference must record every field of ``conditions``."""
    differences: dict[str, dict[str, Any]] = {}
    name = str(dtype).removeprefix("torch.")
    locked = locked_versions()
    torch_version = _version("torch")
    for reference in references:
        if reference.get("dtype") != name:
            differences["dtype"] = {"expected": reference.get("dtype"), "found": name}
        recorded = reference.get("environment", {})
        if {torch_version} != {locked.get("torch"), recorded.get("torch")}:
            differences["torch"] = {
                "expected": {
                    "lock": locked.get("torch"),
                    "reference": recorded.get("torch"),
                },
                "found": torch_version,
            }
        for field in conditions:
            if field in SDP_FLAGS or field not in recorded:
                continue
            if not _same(here.get(field), recorded[field]):
                differences[field] = {
                    "expected": recorded[field],
                    "found": here.get(field),
                }
    transformers_version = _version("transformers")
    if transformers_version != locked.get("transformers"):
        differences["transformers"] = {
            "expected": {"lock": locked.get("transformers")},
            "found": transformers_version,
        }
    first = references[0].get("environment", {})
    for field in conditions:
        if field not in first:
            differences[field] = {
                "expected": "recorded in the reference",
                "found": None,
            }
    return differences


@contextmanager
def _attention_flags(seen: list[dict[str, bool]]) -> Generator[None]:
    """Record the attention backends' flags at each attention call; the
    attention function is restored on leaving, also when the call raised."""
    original = F.scaled_dot_product_attention

    def recording(*args: Any, **kwargs: Any) -> Tensor:
        seen.append(
            {
                "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math_sdp": torch.backends.cuda.math_sdp_enabled(),
                "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
            }
        )
        return original(*args, **kwargs)

    with mock.patch.object(F, "scaled_dot_product_attention", recording):
        yield


def check_attention_flags(
    forward: Callable[[Tensor, Tensor | None], Tensor],
    references: Sequence[dict[str, Any]],
    inputs: dict[str, Any],
    device: str,
    conditions: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """The differences between the backends' flags inside the attention
    calls of one probe call (not compared) and those the references
    record."""
    seen: list[dict[str, bool]] = []
    ids, mask = _tensors(inputs, device)
    with torch.no_grad(), _attention_flags(seen):
        forward(ids, mask)
    differences: dict[str, dict[str, Any]] = {}
    if not seen:
        return {"attention_calls": {"expected": "at least one", "found": 0}}
    for reference in references:
        recorded = reference.get("environment", {})
        for field in SDP_FLAGS:
            if field not in conditions:
                continue
            found = sorted({flags[field] for flags in seen})
            expected = recorded.get(field)
            if not (len(found) == 1 and _same(found[0], expected)):
                differences[field] = {"expected": expected, "found": found}
    return differences


def code_state() -> dict[str, Any]:
    """The commit and whether the tracked files and the untracked ones are
    unchanged from it."""

    status = _git("status", "--porcelain", "--untracked-files=all")
    return {
        "commit": _git("rev-parse", "HEAD").stdout.strip() or None,
        "clean": status.returncode == 0 and not status.stdout.strip(),
    }


# --- the comparisons -----------------------------------------------------------------


def _tensors(inputs: dict[str, Any], device: str) -> tuple[Tensor, Tensor | None]:
    ids = torch.tensor(inputs["input_ids"], device=device)
    mask = inputs["attention_mask"]
    return ids, None if mask is None else torch.tensor(mask, device=device)


def compare_logits(
    entrance: str,
    forward: Callable[[Tensor, Tensor | None], Tensor],
    reference: dict[str, Any],
    cases: Sequence[str],
    device: str,
    items: list[dict[str, Any]],
) -> None:
    """Each case's logits against the reference, as ``_compare`` of
    ``test_published_ports.py`` judges them, added to ``items`` one by one;
    the argmax agreement and the largest difference at the sampled
    coordinates are recorded when they differ."""
    for case in cases:
        expected = reference["logits"][case]
        ids, mask = _tensors(reference["inputs"][case], device)
        with torch.no_grad():
            logits = forward(ids, mask)
        shape = list(logits.shape)
        dtype = str(logits.dtype).removeprefix("torch.")
        digest = tensor_sha256(logits)
        details: dict[str, Any] = {
            "shape": shape,
            "dtype": dtype,
            "sha256": digest,
            "expected_sha256": expected["sha256"],
        }
        passed = (
            shape == expected["shape"]
            and dtype == expected["dtype"]
            and digest == expected["sha256"]
        )
        if not passed and shape == expected["shape"]:
            details["argmax_equal"] = (
                logits.argmax(-1).cpu().tolist() == expected["argmax"]
            )
            details["largest_sampled_difference"] = max(
                abs(float(logits[b, position, token]) - value)
                for b, position, token, value in expected["samples"]
            )
        del logits
        items.append(
            _item(
                (entrance, "logits", case, None),
                "pass" if passed else "fail",
                **details,
            )
        )


def compare_tokenizer(
    entrance: str, tokenizer: Any, reference: dict[str, Any]
) -> dict[str, Any]:
    """The chat ids, as the tokenizer test of ``test_published_ports.py``
    computes them."""
    chat = reference["chat"]
    found = []
    for messages in chat["messages"]:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        found.append(tokenizer(text, add_special_tokens=False)["input_ids"])
    equal = [a == b for a, b in zip(found, chat["input_ids"], strict=True)]
    return _item(
        (entrance, "tokenizer", "chat", None),
        "pass" if all(equal) else "fail",
        tokenizer_class=type(tokenizer).__name__,
        equal=equal,
    )


def sampler_of(options: dict[str, Any]) -> tuple[Sampler, int]:
    """The sampler of a recorded run and its generated length: the preset
    ``llada_sampler()`` for a run of the routine's defaults, else the
    sampler ``test_published_generation.py`` builds from the options."""
    if not options:
        return llada_sampler(), 128
    return recorded_run_sampler(options)


def compare_generation(
    entrance: str,
    model: Any,
    mask_token_id: int,
    reference: dict[str, Any],
    device: str,
    items: list[dict[str, Any]],
    samplers: Callable[[dict[str, Any]], tuple[Sampler, int]] = sampler_of,
) -> None:
    """Each recorded run in both forms, as ``test_published_generation.py``
    runs and judges it, added to ``items`` one by one. ``samplers`` gives the
    sampler of a run's options and its generated length."""
    for run in reference["runs"]:
        for form in FORMS:
            sampler, gen_length = samplers(run["options"])
            prompt = torch.tensor(run["input_ids"], device=device)
            mask = torch.tensor(run["attention_mask"], device=device)
            generator = torch.Generator(device=device).manual_seed(run["seed"] or 0)
            runner = (
                sampler
                if form == "loop"
                else StepSampler(sampler.scheduler(model.network, method=model.method))
            )
            with torch.no_grad():
                out = runner.sample(
                    model.network,
                    method=model.method,
                    prompt_ids=prompt,
                    attention_mask=mask,
                    seq_len=prompt.shape[1] + gen_length,
                    generator=generator,
                )
            tokens = out.tokens.cpu()
            masks = (tokens[:, prompt.shape[1] :] == mask_token_id).sum(-1)
            counted = out.num_masked is not None and torch.equal(
                out.num_masked.cpu(), masks
            )
            expected = torch.tensor(run["output_ids"])
            equal = tokens.tolist() == run["output_ids"]
            details: dict[str, Any] = {
                "num_masked_counted": counted,
                "tokens_equal": equal,
            }
            if not equal and tokens.shape == expected.shape:
                details["agreement"] = (tokens == expected).float().mean().item()
            items.append(
                _item(
                    (entrance, "generation", run["name"], form),
                    "pass" if equal and counted else "fail",
                    **details,
                )
            )


# --- the model --------------------------------------------------------------------


def _free() -> bool:
    """Release what is not referenced. False when the release raises: after
    some CUDA errors every later call does, and the result is still to be
    written."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            return False
    return True


def _checkpoint_names(weights: Path) -> list[str]:
    """The tensor names of the checkpoint: those of its index, or of its
    single safetensors file."""
    index = weights / "model.safetensors.index.json"
    if index.exists():
        return sorted(json.loads(index.read_text())["weight_map"])
    with safe_open(weights / "model.safetensors", "pt") as handle:
        return sorted(handle.keys())


def _load_publisher_named(
    weights: Path, dtype: torch.dtype, device: str, result: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    """The network and its loading check. A list of the
    loading info that transformers does not return is recorded as ``None``
    and fails the check."""
    names = _checkpoint_names(weights)
    network, info = AutoModel.from_pretrained(
        weights,
        **from_pretrained_options(
            dtype=dtype, output_loading_info=True, use_safetensors=True
        ),
    )
    network = network.to(device).eval()
    # The tensor names of the key lists (a mismatched key is a name with two
    # shapes) and only the count of the error messages, whose text can hold
    # paths or other diagnostics.
    loading: dict[str, Any] = {
        kind: sorted(
            str(key[0] if isinstance(key, tuple) else key) for key in info[kind]
        )
        if kind in info
        else None
        for kind in LOADING_INFO[:-1]
    }
    loading["error_msgs"] = len(info["error_msgs"]) if "error_msgs" in info else None
    loading["class"] = type(network).__name__
    loading["names_equal_the_checkpoint"] = sorted(network.state_dict()) == names
    loading["dtypes"] = sorted(
        {
            str(value.dtype).removeprefix("torch.")
            for value in network.state_dict().values()
        }
    )
    result["loading"] = loading
    passed = (
        type(network) is LLaDAModelLM
        and all(loading[kind] == [] for kind in LOADING_INFO[:-1])
        and loading["error_msgs"] == 0
        and loading["names_equal_the_checkpoint"]
        and loading["dtypes"] == [str(dtype).removeprefix("torch.")]
    )
    item = _item(
        ("publisher_named", "loading", "checkpoint", None),
        "pass" if passed else "fail",
        **loading,
    )
    return network, item


def _new_record() -> dict[str, Any]:
    return {"items": [], "error": None, "skipped": None}


def _compare(
    weights: Path,
    *,
    device: str,
    dtype: torch.dtype,
    references: dict[str, dict[str, Any]],
    mode: str,
    conditions: Sequence[str],
    result: dict[str, Any],
    record: dict[str, Any],
) -> None:
    """Load the model, check its attention backends and compare, adding the
    items to ``record`` as it goes, so that what completed before an
    exception is kept. The model is freed with this function's frame."""
    logits_reference = references[mode]
    cases = cases_of(mode)
    items: list[dict[str, Any]] = record["items"]
    network, loading = _load_publisher_named(weights, dtype, device, result)
    items.append(loading)
    model = llada_method(mask_token_id=network.config.mask_token_id).bind(network)
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(weights, **from_pretrained_options())

    def forward(ids: Tensor, mask: Tensor | None) -> Tensor:
        return network(input_ids=ids, attention_mask=mask).logits

    first = logits_reference["inputs"][cases[0]]
    attention = check_attention_flags(
        forward, list(references.values()), first, device, conditions
    )
    result["conditions"]["attention_in_call"]["publisher_named"] = attention
    for field, difference in attention.items():
        result["conditions"]["differences"][field] = {
            **difference,
            "entrance": "publisher_named",
        }
    if attention:
        record["skipped"] = "attention_conditions"
        return
    compare_logits("publisher_named", forward, logits_reference, cases, device, items)
    items.append(compare_tokenizer("publisher_named", tokenizer, logits_reference))
    if mode == "gpu":
        compare_generation(
            "publisher_named",
            model,
            network.config.mask_token_id,
            references["generation"],
            device,
            items,
        )


def _missing(record: dict[str, Any]) -> dict[str, Any]:
    """Why there is no result for a comparison."""
    if record["error"] is not None:
        return {"reason": "execution_error", "error": record["error"]}
    if record["skipped"] is not None:
        return {"reason": record["skipped"]}
    return {"reason": "not_reached"}


def judge(
    records: dict[str, dict[str, Any]] | None,
    planned: Sequence[Key],
    skipped: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """The planned comparisons in order. When the whole run was skipped,
    each is not run for that reason. Else each found item, or not run for
    the record's reason."""
    if records is None:
        return [_item(key, "not_run", **(skipped or {})) for key in planned]
    found = {
        _key(item): item for record in records.values() for item in record["items"]
    }
    return [
        found.get(key) or _item(key, "not_run", **_missing(records[key[0]]))
        for key in planned
    ]


def run_gate(
    weights: Path | None,
    *,
    model_argument: str | None = None,
    name: str = NAME,
    revision: str,
    device: str,
    dtype: torch.dtype,
    references: Path = REFERENCES,
    mode: str | None = None,
    conditions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the gate on the checkpoint in ``weights`` and return the result
    (the content of the result file).

    Args:
        weights: The snapshot directory (or a link to it); ``None`` when
            ``--model`` could not be resolved to the files the gate reads.
        model_argument: The form ``--model`` had: ``repository_id`` or
            ``directory`` (``None`` when not run as the command).
        name: The known checkpoint the references are named after.
        revision: The revision asked for; it must be the references'.
        device: ``cpu`` or ``cuda`` (the one visible CUDA device).
        dtype: The dtype of the weights and the computation.
        references: The directory of the reference files.
        mode: ``gpu`` or ``cpu``; by default that of ``device``. Given
            otherwise only by the CPU tests of the GPU mode's comparisons.
        conditions: The settings compared with the references; by default
            those of the mode. Given otherwise only by those tests.
    """
    mode = mode or mode_of(device)
    known = KNOWN.get(name)
    conditions = tuple(
        conditions
        if conditions is not None
        else (GPU_CONDITIONS if mode == "gpu" else CPU_CONDITIONS)
    )
    files = {mode: f"{name}.{mode}.json"}
    if mode == "gpu":
        files["generation"] = f"{name}.generation.json"
    loaded: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    read: dict[str, dict[str, Any]] = {}
    for kind, file in files.items():
        reference, problems, data = read_reference(kind, references / file)
        errors += problems
        if reference is not None:
            loaded[kind] = reference
        read[kind] = {
            "file": file,
            "sha256": None if data is None else hashlib.sha256(data).hexdigest(),
            "tracked_at_commit": data is not None
            and tracked_at_commit(references / file, data),
        }
    if not errors:
        errors = validate_references(loaded, mode)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "model": name,
        "model_argument": model_argument,
        "repository": known["repository"] if known is not None else None,
        "revision": revision,
        "mode": mode,
        "device": torch.device(device).type,
        "dtype": str(dtype).removeprefix("torch."),
        "references": read,
        "reference_errors": errors,
        "code": code_state(),
        "environment": None,
        "cache_integrity": None,
        "reproduction": {"references_reproduced": False, "meaning": REPRODUCTION},
        "conditions": {"differences": {}, "attention_in_call": {}},
        "loading": None,
        "execution_errors": {entrance: None for entrance in ENTRANCES},
        "skipped": None,
        "comparisons": [],
        "verdict": "not_run",
    }
    threads = torch.get_num_threads()
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    try:
        records = (
            None
            if errors
            else _run(
                weights, name, revision, device, dtype, loaded, mode, conditions, result
            )
        )
    finally:
        torch.set_num_threads(threads)
    if errors:
        result["skipped"] = {
            "reason": "reference_invalid",
            "explanation": "the references differ from the recorded cases and runs",
        }
    planned = planned_comparisons(mode)
    result["comparisons"] = judge(records, planned, result["skipped"])
    if records is not None:
        result["execution_errors"] = {
            entrance: record["error"] for entrance, record in records.items()
        }
    referenced = [
        item for item in result["comparisons"] if item["kind"] in REFERENCE_KINDS
    ]
    result["reproduction"]["references_reproduced"] = all(
        item["verdict"] == "pass" for item in referenced
    )
    result["verdict"] = overall(result["comparisons"])
    return result


def _run(
    weights: Path | None,
    name: str,
    revision: str,
    device: str,
    dtype: torch.dtype,
    references: dict[str, dict[str, Any]],
    mode: str,
    conditions: Sequence[str],
    result: dict[str, Any],
) -> dict[str, dict[str, Any]] | None:
    """The checks before loading, then the comparisons; their
    record by entrance, or ``None`` when a check skipped the run (its reason is in
    ``result["skipped"]``)."""
    known = KNOWN.get(name)
    repository = str(references[mode]["repository"])
    mismatch = [
        f"the {kind} reference's {field}"
        for kind, reference in references.items()
        for field, value in (("repository", repository), ("revision", revision))
        if reference.get(field) != value
    ]
    if known is None or (known["repository"], known["revision"]) != (
        repository,
        revision,
    ):
        mismatch.append("the known checkpoint")
    if mismatch:
        result["skipped"] = {
            "reason": "revision",
            "explanation": "the revision or repository differs from "
            + ", ".join(mismatch),
        }
        return None
    if weights is None:
        result["skipped"] = {
            "reason": "weights_unavailable",
            "explanation": "--model could not be resolved to the files the gate "
            "reads in the local Hub cache",
        }
        return None
    integrity = weights_identity.check_cache_integrity(weights, repository, revision)
    result["cache_integrity"] = {
        "intact": integrity.intact,
        "reason": integrity.reason,
        "files": integrity.files,
    }
    if not integrity.intact:
        result["skipped"] = {
            "reason": "cache_integrity",
            "explanation": integrity.reason,
        }
        return None
    here = environment(torch.device(device).type)
    result["environment"] = here
    differences = check_conditions(list(references.values()), here, dtype, conditions)
    result["conditions"]["differences"] = differences
    if differences:
        result["skipped"] = {
            "reason": "conditions",
            "explanation": "the environment differs from the references' in "
            + ", ".join(sorted(differences)),
        }
        return None
    record = _new_record()
    try:
        _compare(
            weights,
            device=device,
            dtype=dtype,
            references=references,
            mode=mode,
            conditions=conditions,
            result=result,
            record=record,
        )
    except Exception as error:
        record["error"] = execution_error("publisher_named", error)
    return {"publisher_named": record}


# --- the command ---------------------------------------------------------------------


class WeightsUnavailable(Exception):
    """``--model`` does not resolve to a directory with the files the gate
    reads."""


def model_argument(model: str) -> str:
    """The form of ``--model``: ``directory`` or ``repository_id``."""
    return "directory" if Path(model).expanduser().is_dir() else "repository_id"


def resolve_weights(
    model: str,
    revision: str,
    cache: Path | None = None,
    *,
    patterns: Sequence[str] = GATE_FILES,
    required: Sequence[str] = REQUIRED_FILES,
) -> Path:
    """The directory of ``model``: itself when it is a directory, else the
    snapshot of the repository ``model`` at ``revision`` in the local Hub
    cache (``cache``, or the default one), never downloaded.

    The lookup is restricted to the files the gate reads (``patterns``):
    with ``local_files_only``, the Hub's library checks the snapshot against
    the tree listing it cached, when it cached one, for the files the
    patterns select, so a published file the gate never reads may be absent.
    ``required`` must be in the directory either way; the weight
    files of the index are checked with the cache's integrity.

    Raises:
        WeightsUnavailable: The snapshot is not in the cache, misses a file
            the gate reads, or ``model`` is not a valid repository id.
    """
    path = Path(model).expanduser()
    if not path.is_dir():
        try:
            path = Path(
                huggingface_hub.snapshot_download(
                    model,
                    revision=revision,
                    cache_dir=cache,
                    local_files_only=True,
                    allow_patterns=list(patterns),
                )
            )
        except (LocalEntryNotFoundError, ValueError, OSError) as error:
            raise WeightsUnavailable from error
    if not all((path / name).is_file() for name in required):
        raise WeightsUnavailable
    return path


def partial_path(path: Path) -> Path:
    return path.with_name(path.name + ".partial")


def write_json(path: Path, value: Any) -> None:
    """Write ``value`` as JSON to the partial file and rename it to
    ``path``. The partial file is created exclusively and never through a
    link (an existing entry, a link included, makes the writing fail and is
    left as it is); the rename replaces a link at ``path``, not its target.
    The partial file this created is removed when the writing is
    interrupted or fails. The innermost lists of numbers are kept on one
    line each."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1)
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    temporary = partial_path(path)
    created = False
    try:
        descriptor = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644
        )
        created = True
        with os.fdopen(descriptor, "w") as handle:
            handle.write(text + "\n")
        os.replace(temporary, path)
    except BaseException:
        if created:
            temporary.unlink(missing_ok=True)
        raise


def existing_entries(output: Path) -> list[Path]:
    """The output and its partial file where an entry exists (a dangling
    link included); refused unless each is a regular file."""
    existing = [
        path for path in (output, partial_path(output)) if os.path.lexists(path)
    ]
    for path in existing:
        if path.is_symlink():
            raise SystemExit(
                "the output or its partial file is a symbolic link; the gate "
                "neither follows nor removes it"
            )
        if not stat.S_ISREG(path.lstat().st_mode):
            raise SystemExit("the output or its partial file is not a regular file")
    return existing


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model", required=True, help="a repository id or a snapshot directory"
    )
    parser.add_argument("--revision", required=True, help="the full commit hash")
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--dtype", required=True, choices=sorted(DTYPES))
    parser.add_argument("--references", type=Path, default=REFERENCES)
    parser.add_argument("--output", type=Path, required=True, help="the result file")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="remove an existing result and partial file before the run",
    )
    args = parser.parse_args(argv)
    if not hub_offline():
        raise SystemExit(
            "HF_HUB_OFFLINE must be 1 (or unset): the gate reads local files only"
        )
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise SystemExit(
            "--device cuda needs exactly one visible CUDA device "
            "(select it with CUDA_VISIBLE_DEVICES)"
        )
    output: Path = args.output
    existing = existing_entries(output)
    if existing and not args.overwrite:
        raise SystemExit(
            "the output or its partial file exists; remove it or pass --overwrite"
        )
    for path in existing:
        path.unlink()
    try:
        try:
            weights: Path | None = resolve_weights(args.model, args.revision)
        except WeightsUnavailable:
            weights = None
        result = run_gate(
            weights,
            model_argument=model_argument(args.model),
            revision=args.revision,
            device=args.device,
            dtype=DTYPES[args.dtype],
            references=args.references,
        )
        write_json(output, result)
    except KeyboardInterrupt:
        # The writing removed the partial file it created; an interruption
        # just after the rename leaves the complete result.
        state = "the result is complete" if os.path.lexists(output) else "no result"
        print(f"interrupted: {state}", file=sys.stderr, flush=True)
        return INTERRUPTED
    counts: dict[str, int] = {}
    for item in result["comparisons"]:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
    print(f"verdict: {result['verdict']}", counts, flush=True)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
