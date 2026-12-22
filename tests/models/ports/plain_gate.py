"""The real-checkpoint gate of the publisher-named LLaDA: LLaDA-8B-Instruct
read with ``AutoModel.from_pretrained`` into ``LLaDAModelLM`` (no key
mapping), compared through ``llada_method`` and ``llada_sampler`` with the
registered references ``tests/models/ports/references/llada-8b-instruct.*``.

Not run by the test suite (``test_plain_gate.py`` proves it on the CPU with
a tiny checkpoint). It runs in this repository's environment, from the
repository root, on one visible GPU or on the CPU::

    CUDA_VISIBLE_DEVICES=<one GPU> HF_HUB_OFFLINE=1 uv run --locked \\
        --all-extras python tests/models/ports/plain_gate.py \\
        --model GSAI-ML/LLaDA-8B-Instruct \\
        --revision 08b83a6feb34df1a6011b80c3c00c7563e963b07 \\
        --device cuda --dtype bfloat16 --output outputs/plain-gate/gpu.json

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked --all-extras \\
        python tests/models/ports/plain_gate.py \\
        --model GSAI-ML/LLaDA-8B-Instruct \\
        --revision 08b83a6feb34df1a6011b80c3c00c7563e963b07 \\
        --device cpu --dtype float32 --output outputs/plain-gate/cpu.json

``--model`` is a repository id, read from the local Hub cache, or a
directory that is (or links to) the revision's snapshot in a Hub cache. The
run is offline: ``HF_HUB_OFFLINE`` is set to ``1`` when it is unset, any
other value is refused, and every ``from_pretrained`` is given
``local_files_only=True`` and ``trust_remote_code=False``. It selects no
device: ``--device cuda`` is the one visible CUDA device (more than one is
refused) and ``CUDA_VISIBLE_DEVICES`` is never changed.

The mode follows the device: on a GPU the cases of ``*.gpu.json`` (seven),
the tokenizer and the eight runs of ``*.generation.json`` in the loop and
the step forms; on the CPU the cases of ``*.cpu.json`` (three) with one
intra-op thread, and the tokenizer. In order:

1. the identity (``weights_identity.verify_snapshot``): the directory is the
   snapshot of the references' repository at their revision, every file of
   it is its content-addressed blob; else every comparison is not run;
2. the conditions: the dtype is the references'; torch is the lock's and the
   references'; transformers is the lock's; the numerical settings the
   references record (the GPU's name, TF32, the reduced-precision bfloat16
   reduction, deterministic algorithms; on the CPU the threads and the CPU
   capability) are the same; else every comparison is not run;
3. the composed entrance, today's port (``DiffusionLanguageModel.
   from_pretrained`` with the preset), then the plain entrance
   (``register_plain_models()`` and ``AutoModel.from_pretrained``), each
   loaded, checked for the attention backends inside its attention call
   (the references' ``*_sdp`` flags; else its comparisons are not run),
   compared, and freed;
4. the comparisons, with the criteria of ``test_published_ports.py`` and
   ``test_published_generation.py``: the logits' shape, dtype and SHA-256
   equal to the reference's; the chat template's ids equal; the generated
   tokens equal, with ``num_masked`` the count of masks; and, as the
   references hold no loss and no prediction of the method, the plain
   entrance's prediction (``predict``) and loss (``llada_method().loss``)
   bitwise equal to the composed entrance's on each case; the plain
   entrance's loading info empty and its tensor names the checkpoint's.

A plain comparison whose composed counterpart does not pass is
inconclusive. The verdict is ``fail`` if any comparison fails, else
``inconclusive``, else ``not_run``, else ``pass``; the exit status is 0 only
for ``pass``. The result file (JSON) holds every comparison with its
criterion and verdict, the identity, the conditions, the loading info, the
commit and the environment as the references record it, and no path, host,
device index or time.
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
from safetensors import safe_open
from torch import Tensor
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast

from dlmkit._methods.presets import llada_method, llada_sampler
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.samplers import Sampler, StepSampler
from dlmkit.types import DiffusionState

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
from tests.support.published import checkpoints, from_directory  # noqa: E402

SCHEMA = 1
NAME = "llada-8b-instruct"
REFERENCES = Path(__file__).parent / "references"
ENTRANCES = ("composed", "plain")
FORMS = ("loop", "step")
LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
PREDICTION_FIELDS = ("log_probs", "x0", "log_score", "logits")
# The loss is computed on clean text: the references' chat prompts, one at a
# time and as a left-padded batch (the logits cases hold mask tokens, which
# the loss refuses at valid positions).
LOSS_CASES = ("chat_0", "chat_1", "chat_padded")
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

CRITERIA = {
    "loading": (
        "AutoModel.from_pretrained (local files, no remote code) returns "
        "LLaDAModelLM with missing_keys, unexpected_keys, mismatched_keys and "
        "error_msgs all empty, and its tensor names are the checkpoint's"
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
    "prediction": (
        "every field of predict(state) has the composed entrance's shape, "
        "dtype and SHA-256 (bitwise), on the case's tokens and padding at "
        "t = 0.5"
    ),
    "loss": (
        "the loss and every metric of llada_method().loss have the composed "
        "entrance's shape, dtype and SHA-256 (bitwise), on the reference's "
        "chat prompts (each alone, and both left-padded with the "
        "checkpoint's pad token) with a generator seeded with the case's index"
    ),
}

Key = tuple[str, str, str, str | None]


# --- the plan of the comparisons ----------------------------------------------------


def mode_of(device: str) -> str:
    return "gpu" if torch.device(device).type == "cuda" else "cpu"


def planned_comparisons(mode: str) -> list[Key]:
    """Every comparison of ``mode``, as ``(entrance, kind, case, form)``, in
    the order of the result file."""
    cases = GPU_CASES if mode == "gpu" else CPU_CASES
    planned: list[Key] = []
    for entrance in ENTRANCES:
        if entrance == "plain":
            planned.append(("plain", "loading", "checkpoint", None))
        planned += [(entrance, "logits", case, None) for case in cases]
        planned.append((entrance, "tokenizer", "chat", None))
        if mode == "gpu":
            planned += [
                (entrance, "generation", run, form)
                for run in LLADA_RUNS
                for form in FORMS
            ]
    planned += [("plain", "prediction", case, None) for case in cases]
    planned += [("plain", "loss", case, None) for case in LOSS_CASES]
    return planned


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
    for reference in references:
        if reference.get("dtype") != name:
            differences["dtype"] = {"expected": reference.get("dtype"), "found": name}
        recorded = reference.get("environment", {})
        torch_version = _version("torch")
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
            if here.get(field) != recorded[field]:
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
    """Record the attention backends' flags at each attention call."""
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
            if field not in recorded or found != [recorded[field]]:
                differences[field] = {"expected": recorded.get(field), "found": found}
    return differences


def code_state() -> dict[str, Any]:
    """The commit and whether the tracked files and the untracked ones are
    unchanged from it."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        )

    status = git("status", "--porcelain", "--untracked-files=all")
    return {
        "commit": git("rev-parse", "HEAD").stdout.strip() or None,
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
) -> list[dict[str, Any]]:
    """Each case's logits against the reference, as ``_compare`` of
    ``test_published_ports.py`` judges them; the argmax agreement and the
    largest difference at the sampled coordinates are recorded when they
    differ."""
    items = []
    for case in cases:
        key: Key = (entrance, "logits", case, None)
        inputs = reference.get("inputs", {}).get(case)
        expected = reference.get("logits", {}).get(case)
        if inputs is None or expected is None:
            items.append(
                _item(key, "fail", error="the reference does not record the case")
            )
            continue
        ids, mask = _tensors(inputs, device)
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
        items.append(_item(key, "pass" if passed else "fail", **details))
        del logits
    return items


def compare_tokenizer(
    entrance: str, tokenizer: Any, reference: dict[str, Any]
) -> dict[str, Any]:
    """The chat ids, as the tokenizer test of ``test_published_ports.py``
    computes them."""
    key: Key = (entrance, "tokenizer", "chat", None)
    chat = reference.get("chat")
    if not chat:
        return _item(key, "fail", error="the reference does not record the chat")
    found = []
    for messages in chat["messages"]:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        found.append(tokenizer(text, add_special_tokens=False)["input_ids"])
    passed = len(found) == len(chat["input_ids"]) and all(
        a == b for a, b in zip(found, chat["input_ids"], strict=False)
    )
    return _item(
        key,
        "pass" if passed else "fail",
        tokenizer_class=type(tokenizer).__name__,
        equal=[a == b for a, b in zip(found, chat["input_ids"], strict=False)],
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
) -> list[dict[str, Any]]:
    """Each recorded run in both forms, as ``test_published_generation.py``
    runs and judges it."""
    runs = {run["name"]: run for run in reference.get("runs", [])}
    items = []
    for name in LLADA_RUNS:
        for form in FORMS:
            key: Key = (entrance, "generation", name, form)
            run = runs.get(name)
            if run is None:
                items.append(
                    _item(key, "fail", error="the reference does not record the run")
                )
                continue
            sampler, gen_length = sampler_of(run["options"])
            prompt = torch.tensor(run["input_ids"], device=device)
            mask = torch.tensor(run["attention_mask"], device=device)
            generator = torch.Generator(device=device).manual_seed(run["seed"] or 0)
            runner = (
                sampler if form == "loop" else StepSampler(sampler.scheduler(model))
            )
            with torch.no_grad():
                out = runner.sample(
                    model,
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
            equal = tokens.tolist() == run["output_ids"]
            details: dict[str, Any] = {
                "num_masked_counted": counted,
                "tokens_equal": equal,
            }
            if not equal and list(tokens.shape) == list(
                torch.tensor(run["output_ids"]).shape
            ):
                details["agreement"] = (
                    (tokens == torch.tensor(run["output_ids"])).float().mean().item()
                )
            items.append(_item(key, "pass" if equal and counted else "fail", **details))
    return items


def _summary(tensor: Tensor | None) -> dict[str, Any] | None:
    if tensor is None:
        return None
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        # Flattened: a scalar's bytes cannot be viewed otherwise.
        "sha256": tensor_sha256(tensor.reshape(-1)),
    }


def prediction_summaries(
    predict: Callable[[DiffusionState], Any],
    reference: dict[str, Any],
    cases: Sequence[str],
    device: str,
) -> dict[str, dict[str, Any]]:
    """Each case's prediction fields, summarised by shape, dtype and
    SHA-256."""
    summaries = {}
    for case in cases:
        inputs = reference.get("inputs", {}).get(case)
        if inputs is None:
            continue
        ids, mask = _tensors(inputs, device)
        state = DiffusionState(
            x=ids,
            t=torch.full((ids.shape[0],), 0.5, device=device),
            attention_mask=None if mask is None else mask.bool(),
        )
        with torch.no_grad():
            prediction = predict(state)
        summaries[case] = {
            field: _summary(getattr(prediction, field)) for field in PREDICTION_FIELDS
        }
        del prediction
    return summaries


def loss_batches(
    reference: dict[str, Any], pad_token_id: int, device: str
) -> dict[str, dict[str, Tensor]]:
    """The batches of :data:`LOSS_CASES`, from the reference's chat ids."""
    prompts = reference.get("chat", {}).get("input_ids", [])
    if len(prompts) < 2:
        return {}
    longest = max(len(ids) for ids in prompts[:2])
    rows = [[pad_token_id] * (longest - len(ids)) + ids for ids in prompts[:2]]
    masks = [[0] * (longest - len(ids)) + [1] * len(ids) for ids in prompts[:2]]
    batches = {
        f"chat_{index}": {"input_ids": [ids], "attention_mask": [[1] * len(ids)]}
        for index, ids in enumerate(prompts[:2])
    }
    batches["chat_padded"] = {"input_ids": rows, "attention_mask": masks}
    return {
        case: {key: torch.tensor(value, device=device) for key, value in batch.items()}
        for case, batch in batches.items()
    }


def loss_summaries(
    loss: Callable[[dict[str, Tensor], torch.Generator], Any],
    batches: dict[str, dict[str, Tensor]],
    device: str,
) -> dict[str, dict[str, Any]]:
    """Each case's loss and metrics with a generator seeded with the case's
    index in :data:`LOSS_CASES`, summarised by shape, dtype and SHA-256 (and
    the loss's value)."""
    summaries = {}
    for index, case in enumerate(LOSS_CASES):
        if case not in batches:
            continue
        generator = torch.Generator(device=device).manual_seed(index)
        with torch.no_grad():
            out = loss(batches[case], generator)
        summaries[case] = {
            "loss": _summary(out.loss),
            "value": float(out.loss),
            "metrics": {
                name: _summary(value) for name, value in sorted(out.metrics.items())
            },
        }
    return summaries


def compare_relation(
    kind: str,
    plain: dict[str, dict[str, Any]],
    composed: dict[str, dict[str, Any]] | None,
    cases: Sequence[str],
) -> list[dict[str, Any]]:
    items = []
    for case in cases:
        key: Key = ("plain", kind, case, None)
        if composed is None or case not in composed or case not in plain:
            items.append(
                _item(key, "not_run", reason="an entrance did not compute the case")
            )
            continue
        # The loss's value is recorded for reading, not compared.
        found = {k: v for k, v in plain[case].items() if k != "value"}
        expected = {k: v for k, v in composed[case].items() if k != "value"}
        verdict = "pass" if found == expected else "fail"
        items.append(_item(key, verdict, plain=plain[case], composed=composed[case]))
    return items


# --- the entrances --------------------------------------------------------------------


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _checkpoint_names(weights: Path) -> list[str]:
    """The tensor names of the checkpoint: those of its index, or of its
    single safetensors file."""
    index = weights / "model.safetensors.index.json"
    if index.exists():
        return sorted(json.loads(index.read_text())["weight_map"])
    with safe_open(weights / "model.safetensors", "pt") as handle:
        return sorted(handle.keys())


def _load_plain(
    weights: Path, dtype: torch.dtype, device: str, result: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    """The plain entrance's network and its loading check."""
    register_plain_models()
    names = _checkpoint_names(weights)
    network, info = AutoModel.from_pretrained(
        weights,
        **from_pretrained_options(
            dtype=dtype, output_loading_info=True, use_safetensors=True
        ),
    )
    network = network.to(device).eval()
    loading: dict[str, Any] = {
        kind: sorted(map(str, info.get(kind, []))) for kind in LOADING_INFO
    }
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
        and all(not loading[kind] for kind in LOADING_INFO)
        and loading["names_equal_the_checkpoint"]
        and loading["dtypes"] == [str(dtype).removeprefix("torch.")]
    )
    item = _item(
        ("plain", "loading", "checkpoint", None),
        "pass" if passed else "fail",
        **loading,
    )
    return network, item


def _entrance(
    entrance: str,
    weights: Path,
    *,
    name: str,
    device: str,
    dtype: torch.dtype,
    references: dict[str, dict[str, Any]],
    mode: str,
    conditions: Sequence[str],
    result: dict[str, Any],
    items: list[dict[str, Any]],
    summaries: dict[str, Any],
) -> None:
    """Load one entrance, check its attention backends and compare, adding
    to ``items`` and ``summaries`` (the prediction and loss summaries) as it
    goes. The model is freed with this function's frame."""
    logits_reference = references[mode]
    cases = GPU_CASES if mode == "gpu" else CPU_CASES
    pad_token_id = json.loads((weights / "config.json").read_text())["pad_token_id"]
    model: Any
    network: Any
    if entrance == "composed":
        model = from_directory(name, weights, dtype=dtype).to(device).eval()
        network = model.network
        tokenizer = PreTrainedTokenizerFast.from_pretrained(
            weights, **from_pretrained_options()
        )

        def loss(batch: dict[str, Tensor], generator: torch.Generator) -> Any:
            return model(**batch, generator=generator)

    else:
        network, loading = _load_plain(weights, dtype, device, result)
        items.append(loading)
        model = llada_method(mask_token_id=network.config.mask_token_id).bind(network)
        model = model.to(device)
        tokenizer = AutoTokenizer.from_pretrained(weights, **from_pretrained_options())
        method = model.method

        def loss(batch: dict[str, Tensor], generator: torch.Generator) -> Any:
            return method.loss(network, batch, generator=generator)

    def forward(ids: Tensor, mask: Tensor | None) -> Tensor:
        return network(input_ids=ids, attention_mask=mask).logits

    first = logits_reference["inputs"][next(iter(logits_reference["inputs"]))]
    attention = check_attention_flags(
        forward, list(references.values()), first, device, conditions
    )
    result["conditions"]["attention_in_call"][entrance] = attention
    for field, difference in attention.items():
        result["conditions"]["differences"][field] = {
            **difference,
            "entrance": entrance,
        }
    if attention:
        return
    items.extend(compare_logits(entrance, forward, logits_reference, cases, device))
    items.append(compare_tokenizer(entrance, tokenizer, logits_reference))
    if mode == "gpu":
        items.extend(
            compare_generation(
                entrance,
                model,
                model.process.mask_token_id,
                references["generation"],
                device,
            )
        )
    summaries["prediction"] = prediction_summaries(
        model.predict, logits_reference, cases, device
    )
    summaries["loss"] = loss_summaries(
        loss, loss_batches(logits_reference, pad_token_id, device), device
    )


def run_gate(
    weights: Path,
    *,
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
        weights: The snapshot directory (or a link to it).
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
    conditions = tuple(
        conditions
        if conditions is not None
        else (GPU_CONDITIONS if mode == "gpu" else CPU_CONDITIONS)
    )
    files = {mode: f"{name}.{mode}.json"}
    if mode == "gpu":
        files["generation"] = f"{name}.generation.json"
    loaded = {
        kind: json.loads((references / file).read_text())
        for kind, file in files.items()
    }
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "model": name,
        "repository": loaded[mode].get("repository"),
        "revision": revision,
        "mode": mode,
        "device": torch.device(device).type,
        "dtype": str(dtype).removeprefix("torch."),
        "references": {
            kind: {
                "file": file,
                "sha256": hashlib.sha256((references / file).read_bytes()).hexdigest(),
            }
            for kind, file in files.items()
        },
        "code": code_state(),
        "environment": None,
        "identity": None,
        "conditions": {"differences": {}, "attention_in_call": {}},
        "loading": None,
        "skipped": None,
        "comparisons": [],
        "verdict": "not_run",
    }
    threads = torch.get_num_threads()
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    try:
        items = _run(
            weights, name, revision, device, dtype, loaded, mode, conditions, result
        )
    finally:
        torch.set_num_threads(threads)
    result["comparisons"] = judge(items, planned_comparisons(mode), result["skipped"])
    result["verdict"] = overall(
        [item for item in result["comparisons"] if item["entrance"] == "plain"]
    )
    return result


def judge(
    items: Sequence[dict[str, Any]], planned: Sequence[Key], skipped: str | None
) -> list[dict[str, Any]]:
    """The planned comparisons in order: each found item, else not run; a
    plain comparison against the references whose composed counterpart did
    not pass is inconclusive (its own outcome is kept in its details)."""
    by_key = {
        (item["entrance"], item["kind"], item["case"], item["form"]): item
        for item in items
    }
    comparisons = []
    for key in planned:
        item = by_key.get(key) or _item(key, "not_run", reason=skipped or "not reached")
        entrance, kind, case, form = key
        counterpart = by_key.get(("composed", kind, case, form))
        if (
            entrance == "plain"
            and kind in ("logits", "tokenizer", "generation")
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


def _run(
    weights: Path,
    name: str,
    revision: str,
    device: str,
    dtype: torch.dtype,
    references: dict[str, dict[str, Any]],
    mode: str,
    conditions: Sequence[str],
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    known = checkpoints().get(name)
    repository = str(references[mode].get("repository"))
    mismatch = [
        f"the {kind} reference's {field}"
        for kind, reference in references.items()
        for field, value in (("repository", repository), ("revision", revision))
        if reference.get(field) != value
    ]
    if known is None or (known.repository, known.revision) != (repository, revision):
        mismatch.append("the known checkpoint")
    if mismatch:
        reason = "the revision or repository differs from " + ", ".join(mismatch)
        result["identity"] = {"verified": False, "reason": reason, "files": {}}
        result["skipped"] = reason
        return []
    identity = weights_identity.verify_snapshot(weights, repository, revision)
    result["identity"] = {
        "verified": identity.verified,
        "reason": identity.reason,
        "files": identity.files,
    }
    if not identity.verified:
        result["skipped"] = f"identity: {identity.reason}"
        return []
    here = environment(torch.device(device).type)
    result["environment"] = here
    differences = check_conditions(list(references.values()), here, dtype, conditions)
    result["conditions"]["differences"] = differences
    if differences:
        result["skipped"] = "the environment differs from the references': " + (
            ", ".join(sorted(differences))
        )
        return []
    items: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {entrance: {} for entrance in ENTRANCES}
    for entrance in ENTRANCES:
        try:
            _entrance(
                entrance,
                weights,
                name=name,
                device=device,
                dtype=dtype,
                references=references,
                mode=mode,
                conditions=conditions,
                result=result,
                items=items,
                summaries=summaries[entrance],
            )
        except Exception as error:
            # The rest of this entrance's comparisons: failed for the plain
            # entrance, not run for the composed one (which makes the plain
            # counterparts inconclusive).
            done = {(i["entrance"], i["kind"], i["case"], i["form"]) for i in items}
            items.extend(
                _item(
                    key,
                    "fail" if entrance == "plain" else "not_run",
                    error=f"{type(error).__name__}: {error}",
                )
                for key in planned_comparisons(mode)
                if key[0] == entrance
                and key not in done
                and key[1] not in ("prediction", "loss")
            )
        _free()
    if "prediction" in summaries["plain"] and "loss" in summaries["plain"]:
        items += compare_relation(
            "prediction",
            summaries["plain"]["prediction"],
            summaries["composed"].get("prediction"),
            GPU_CASES if mode == "gpu" else CPU_CASES,
        )
        items += compare_relation(
            "loss",
            summaries["plain"]["loss"],
            summaries["composed"].get("loss"),
            LOSS_CASES,
        )
    return items


# --- the command ---------------------------------------------------------------------


def resolve_weights(model: str, revision: str, cache: Path | None = None) -> Path:
    """The directory of ``model``: itself when it is a directory, else the
    snapshot of the repository ``model`` at ``revision`` in the local Hub
    cache (``cache``, or the default one), never downloaded."""
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    return Path(
        huggingface_hub.snapshot_download(
            model, revision=revision, cache_dir=cache, local_files_only=True
        )
    )


def write_json(path: Path, value: Any) -> None:
    """Write ``value`` as JSON through a temporary file and a rename; the
    innermost lists of numbers on one line each."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1)
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(text + "\n")
    os.replace(temporary, path)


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
    weights = resolve_weights(args.model, args.revision)
    result = run_gate(
        weights,
        revision=args.revision,
        device=args.device,
        dtype=DTYPES[args.dtype],
        references=args.references,
    )
    write_json(args.output, result)
    counts: dict[str, int] = {}
    for item in result["comparisons"]:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
    print(f"verdict: {result['verdict']}", counts, flush=True)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
