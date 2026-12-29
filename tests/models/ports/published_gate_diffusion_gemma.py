"""The real-checkpoint entrance of DiffusionGemma, on two GPUs in bfloat16:
DLMKit's ``DiffusionGemmaForBlockDiffusion``, loaded once, called as
transformers' generation calls the class it extends (without ``timestep``, a
call is that class's own ``forward``), against the same object bound to
``diffusion_gemma_method()``, in the same process.

Not run by the test suite (``test_gate_diffusion_gemma.py`` proves it
with a tiny checkpoint on the CPU). From the repository root, in a
provisioned environment, offline::

    CUDA_VISIBLE_DEVICES=<two devices> HF_HUB_OFFLINE=1 .venv/bin/python -B \\
        tests/models/ports/published_gate_diffusion_gemma.py \\
        --model google/diffusiongemma-26B-A4B-it \\
        --revision f7f5b7f5fa82ffc52addd066915886d497f5517b \\
        --output outputs/published-gate/diffusiongemma-26b-a4b-it.cuda.json

The comparisons are those registered for DLMKit's port
(``docs/validation/published-ports.md``), with the same inputs, calls,
sampler settings and judgement, by the same code:
``generate_diffusion_gemma_references.py`` makes transformers' own calls and
its ``generate``, ``compare_diffusion_gemma.py`` makes DLMKit's through
``predict`` and ``DiffusionGemmaSampler`` and judges them bitwise. What
differs from the registered comparison: both sides are one loaded object, so
the weights and their placement are the same by construction and are not
compared; nothing is kept from one side to the other but each case's
tensors, in a temporary file removed after the case. The outputs that the
registered rule does not judge (the uncached second canvas) are
``observations``. The verdicts are the words of ``published_gate_families.py``;
nothing here gives ``inconclusive``, since the reference is computed in the
run.

Two more comparisons are exact: the token ids of ``GemmaTokenizer`` (the class
of the published tokenizer files) and ``AutoTokenizer`` on the chat prompts, the
rendered chat texts and the plain texts of the fixed texts, and the settings
of ``diffusion_gemma_sampler()`` with the checkpoint's generation
configuration.

Placement: the registered rule (the embeddings, the output layer, the vision
tower and the first layers of both text stacks on one device, the other
layers and the final norms on the other), with another number of layers than
the registered comparison's 15. The loaded object holds the vision tower,
which the registered comparison's port did not, and with 15 layers the largest call (two
rows with estimates after 2048 clean positions) ended in a CUDA error under
the default launches. ``choose_split`` takes the number from measured memory
(``SPLIT_RULE``). The run goes on only when every parameter and buffer is on
one of the visible GPUs, the device map names nothing else, and no module is
offloaded; the tensors made during the run are not checked (some are moved to
the CPU to be compared). The result names the devices by role (``ROLES``).

An exception ends its case only, and one that leaves a device unusable ends
the comparisons: what was compared before it is kept, a failure included, and
the rest is ``not_run``. The overall verdict is then ``fail`` if a comparison
failed, else ``not_run``; the exception itself is not judged. A run with
``CUDA_LAUNCH_BLOCKING=1`` is recorded as one and is not authoritative.

The files must be the pinned revision's snapshot of a Hub cache, each file
hashed and equal to the name of its blob, and the safetensors files those of
the pinned SHA-256 and size. The repository has no listing of the other
files' digests: they are checked against the cache's own names only.

The command does not succeed unless the verdict is ``pass``, which requires
the clean recorded commit and that the loaded modules of the repository are
its tracked files (``authoritative``).
"""

import os

if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import sys
import tempfile
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, GemmaTokenizer

from dlmkit.methods.presets import diffusion_gemma_method, diffusion_gemma_sampler
from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.models.ports import compare_diffusion_gemma as compare  # noqa: E402
from tests.models.ports import diffusion_gemma_validation as v  # noqa: E402
from tests.models.ports import (  # noqa: E402
    generate_diffusion_gemma_references as ref,
)
from tests.models.ports import published_gate as base  # noqa: E402
from tests.models.ports import published_gate_families as gate  # noqa: E402
from tests.models.ports import weights_identity  # noqa: E402

SCHEMA = 1
# The devices by what they hold, in the order of the visible ones.
ROLES = ("embeddings_device", "other_device")
DEVICES = len(ROLES)
# The layers of each text stack, and the largest memory of the largest call
# (``p2048``'s ``estimate-all`` of the wrapped model) in MiB, by the number of
# layers with the embeddings: (allocated by tensors, reserved by the
# allocator) on each device, in the order of ``ROLES``.
LAYERS = 30
MEASURED = {
    15: ((41446, 46906), (24671, 25094)),
    13: ((38277, 45394), (27841, 28202)),
}
MIB = 2**20
ROOM = 2048 * MIB
SPLIT_RULE = (
    "the number of layers with the embeddings that leaves the most room on the "
    "device with less of it, at the largest call: the memory available to the run "
    "just before loading, less the occupancy predicted from the measurements (the "
    "allocated peak, linear in the layers through the two measured splits, plus the "
    "largest measured difference of the reserved from the allocated); a split that "
    f"leaves less than {ROOM // MIB} MiB on a device is not used"
)
ENTRANCE = "publisher_named"
# The outputs of a logits case, and the encoder calls that wrote the prefix.
OUTPUTS = {
    "noise-1.0.canvas": 1,
    "noise-1.0.clean": 1,
    "noise-0.5.canvas": 1,
    "noise-0.5.clean": 1,
    "estimate-all.canvas": 1,
    "estimate-all.clean": 1,
    "estimate-mixed.canvas": 1,
    "estimate-mixed.clean": 1,
    "second-first.canvas": 1,
    "second.clean": 2,
    "second.canvas": 2,
}
FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    *v.WEIGHT_FILES,
)
CRITERIA = {
    "loading": (
        "transformers reports no missing, mismatched or failed key and no "
        "conversion error; every floating-point parameter is bfloat16; every "
        "parameter and buffer is on one of the devices of the run, the device map "
        "names nothing else and no module is offloaded; and the wrapper's "
        "parameters are the loaded model's own"
    ),
    "logits": (
        "bitwise equal, with the same shape, dtype and non-finite positions "
        "(judge_tensor of diffusion_gemma_validation.py); the uncached form is "
        "judged when transformers wrote the prefix in one encoder call"
    ),
    "generation": (
        "equal tokens and an equal number of decoder calls (judge_generation of "
        "diffusion_gemma_validation.py); the uncached form is judged for runs of "
        "one canvas"
    ),
    "tokenizer": "equal token ids for every fixed text in every way compared",
    "sampler": "the preset's settings are the checkpoint's generation configuration",
}
KEYS = ("missing_keys", "mismatched_keys", "error_msgs")


def planned_comparisons() -> list[gate.Key]:
    """Every judged comparison, as ``(entrance, kind, case, form)``."""
    planned: list[gate.Key] = [
        (ENTRANCE, "loading", "checkpoint", None),
        (ENTRANCE, "tokenizer", "chat", None),
        (ENTRANCE, "sampler", "preset", None),
    ]
    planned += [
        (ENTRANCE, "logits", f"{case.name}/{output}", form)
        for case in v.LOGITS_CASES
        for output, writes in OUTPUTS.items()
        for form in v.FORMS
        if v.same_computation(form, writes)
    ]
    planned += [
        (ENTRANCE, "generation", run.name, form)
        for run in v.GENERATION_CASES
        for form in v.FORMS
        if v.same_computation(form, run.canvases)
    ]
    return planned


def check_files(directory: Path) -> weights_identity.CacheIntegrity:
    """The snapshot's integrity, and its safetensors files against the
    pinned ones."""
    found = weights_identity.check_cache_integrity(directory, v.REPOSITORY, v.REVISION)
    if not found.intact:
        return found
    held = {
        name: (entry["sha256"], entry["size"])
        for name, entry in found.files.items()
        if name.endswith(".safetensors")
    }
    if held != {name: tuple(pinned) for name, pinned in v.WEIGHT_FILES.items()}:
        return weights_identity.CacheIntegrity(
            False, "the safetensors files are not the pinned ones", found.files
        )
    return found


def placement_problems(model: torch.nn.Module, placed: Sequence[Any]) -> list[str]:
    """What is not on the devices ``placed``: a tensor elsewhere (the CPU of
    a GPU run, the meta device, another GPU), an entry of the device map that
    is another device or ``disk``, or a module with an offloading hook."""
    allowed = {v._as_device(device) for device in placed}
    tensors = [
        *model.named_parameters(remove_duplicate=False),
        *model.named_buffers(remove_duplicate=False),
    ]
    problems = [f"tensor {name}" for name, t in tensors if t.device not in allowed]
    placement: dict[str, Any] = getattr(model, "hf_device_map", {})
    problems += [
        f"device map {name}"
        for name, device in placement.items()
        if device == "disk" or v._as_device(device) not in allowed
    ]
    for name, module in model.named_modules():
        hook = getattr(module, "_hf_hook", None)
        for one in getattr(hook, "hooks", (hook,)):
            if getattr(one, "offload", False):
                problems.append(f"offloaded {name}")
    return problems


def occupancy(layers: int) -> tuple[float, float]:
    """The bytes predicted on each device at the largest call with
    ``layers`` layers beside the embeddings (:data:`SPLIT_RULE`)."""
    (one, at_one), (two, at_two) = MEASURED.items()
    found = []
    for (peak, reserved), (peak_two, reserved_two) in zip(at_one, at_two, strict=True):
        slope = (peak - peak_two) / (one - two)
        extra = max(reserved - peak, reserved_two - peak_two)
        found.append((peak + slope * (layers - one) + extra) * MIB)
    return found[0], found[1]


def choose_split(available: Sequence[int]) -> int | None:
    """The layers beside the embeddings by :data:`SPLIT_RULE`, for the bytes
    ``available`` on each device; ``None`` when no split leaves the room."""

    def room(layers: int) -> float:
        used = occupancy(layers)
        return min(free - use for free, use in zip(available, used, strict=True))

    best = max(range(1, LAYERS), key=room)
    return best if room(best) >= ROOM else None


def _by_role(value: Any) -> Any:
    """``value`` with the registered tools' names of the devices, which are
    their order, replaced by :data:`ROLES`."""
    names = dict(zip(v.device_labels(DEVICES), ROLES, strict=True))
    if isinstance(value, dict):
        return {names.get(key, key): _by_role(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [_by_role(entry) for entry in value]
    return names.get(value, value) if isinstance(value, str) else value


def _loading_item(
    model: Any, network: Any, placed: Sequence[Any], report: dict[str, Any]
) -> dict[str, Any]:
    problems = placement_problems(model, placed)
    keys = {name: sorted(map(str, report.get(name) or ())) for name in KEYS}
    dtypes = sorted(
        {
            str(p.dtype).removeprefix("torch.")
            for p in model.parameters()
            if p.is_floating_point()
        }
    )
    own = {id(p) for p in network.parameters()} == {id(p) for p in model.parameters()}
    ok = not problems and not any(keys.values()) and dtypes == ["bfloat16"] and own
    return gate._item(
        (ENTRANCE, "loading", "checkpoint", None),
        "pass" if ok else "fail",
        class_name=type(model).__name__,
        **keys,
        unexpected_keys=sorted(map(str, report.get("unexpected_keys") or ())),
        dtypes=dtypes,
        not_on_the_devices=problems,
        parameters_are_the_models=own,
    )


def _kept(items: Sequence[dict[str, Any]], kind: str) -> gate.Items:
    """The registered items in the form of the result file: an observation
    has the verdict ``None``."""
    kept = []
    for item in items:
        details = dict(item)
        verdict, form = details.pop("verdict"), details.pop("form")
        case = details.pop("case")
        if kind == "logits":
            case = f"{case}/{details['output']}"
            details["output_kind"] = details.pop("kind")
        if "peak_allocated_bytes" in details:
            peaks = details["peak_allocated_bytes"]
            details["peak_allocated_bytes"] = _by_role(peaks)
        kept.append(gate._item((ENTRANCE, kind, case, form), verdict, **details))
    return kept


def _tokenizer_item(weights: Path) -> dict[str, Any]:
    named = GemmaTokenizer.from_pretrained(weights)
    auto = AutoTokenizer.from_pretrained(weights)
    texts = compare.compare_tokenizers(named, auto)
    return gate._item(
        (ENTRANCE, "tokenizer", "chat", None),
        "pass" if texts and compare.all_equal(texts) else "fail",
        named_class=type(named).__name__,
        auto_class=type(auto).__name__,
        texts=texts,
    )


def _upstream_summary(
    cases: Sequence[dict[str, Any]], runs: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """What transformers' side gave: the SHA-256 of every output, and each
    run's tokens and calls."""
    return {
        "logits": {
            case["name"]: {
                "clean_length": case["clean_length"],
                "sha256": {
                    name: entry["summary"]["sha256"]
                    for name, entry in case["outputs"].items()
                },
            }
            for case in cases
        },
        "generation": {
            run["name"]: {key: run[key] for key in ("seed", "nfe", "tokens")}
            for run in runs
        },
    }


class _Run:
    """The items found and why some could not be."""

    def __init__(self) -> None:
        self.items: gate.Items = []
        self.errors: dict[str, dict[str, str]] = {}
        self.device_lost = False

    def attempt(self, label: str, compute: Callable[[], Any]) -> Any:
        """``compute()``, or ``None`` with a diagnostic without its message
        kept under ``label``. The registered scripts refuse with
        ``SystemExit``. Nothing is computed after an error that leaves the
        device unusable."""
        if self.device_lost:
            self.errors[label] = {
                "entrance": ENTRANCE,
                "description": "not attempted: the device was unusable",
            }
            return None
        try:
            return compute()
        except (Exception, SystemExit) as error:
            self.errors[label] = base.execution_error(ENTRANCE, error)
            traceback.clear_frames(error.__traceback__)
            self.device_lost = not base._free()
            return None


def _compare(
    weights: Path,
    placed: Sequence[Any],
    tiny: bool,
    first_layers: int | None,
    scratch: Path,
    result: dict[str, Any],
    run: _Run,
) -> None:
    """Load the model, bind it, and make every comparison."""
    memory = v.PeakMemory(placed)
    layers = first_layers
    if layers is None:
        layers = choose_split([torch.cuda.mem_get_info(d)[0] for d in placed])
    if layers is None:
        run.errors["split"] = {
            "entrance": ENTRANCE,
            "description": "no split leaves the required room; nothing was loaded",
        }
        return
    report: dict[str, Any] = {}
    upstream, placement = ref.load_publisher(
        str(weights), None, placed, layers, None, report, OwnDiffusionGemma
    )
    text = upstream.config.get_text_config(decoder=True)
    vocab, window = int(text.vocab_size), int(text.sliding_window)
    model = diffusion_gemma_method(vocab_size=vocab).bind(upstream).eval()
    device = compare.input_device(model)
    model.method.to(device)
    loading = _loading_item(upstream, model.network, placed, report)
    run.items.append(loading)
    labels = v.device_labels(len(placed))
    result["placement"] = {
        "layers_of_each_stack": dict(
            zip(ROLES, (layers, int(text.num_hidden_layers) - layers), strict=True)
        ),
        "chosen_by_the_rule": first_layers is None,
        "rule": SPLIT_RULE,
        "measured_mib": {
            str(count): dict(zip(ROLES, map(list, peaks), strict=True))
            for count, peaks in MEASURED.items()
        },
        "registered_layers_with_the_embeddings": ref.FIRST_DEVICE_LAYERS,
        "device_map": _by_role(placement),
        "implementation": v.implementation_in_effect(upstream),
        "loading_peak_allocated_bytes": _by_role(memory.segment()),
    }
    if loading["verdict"] != "pass":
        run.errors["loading"] = {"entrance": ENTRANCE, "description": "refused"}
        return
    if device != compare.output_device(model) or placement["lm_head"] != labels[0]:
        raise SystemExit("the output layer is not with the embeddings")
    config = ref.checkpoint_file(str(weights), None, "generation_config.json")
    record: dict[str, Any] = {
        "softcap": float(upstream.final_logit_softcapping),
        "vocab_size": vocab,
        "canvas_length": ref.canvas_length(upstream),
        "generation_config": json.loads(config.read_text()),
    }
    expected = vars(compare.sampler_for(record, 1, True))
    preset = vars(diffusion_gemma_sampler())
    run.items.append(
        gate._item(
            (ENTRANCE, "sampler", "preset", None),
            "pass" if preset == expected else "fail",
            differing=sorted(k for k in expected if preset.get(k) != expected[k]),
        )
    )
    draws = compare.generator_check(device, ROLES[0], vocab)
    tokenizer = ref.tokenizer_for(str(weights), None, tiny, vocab)
    cases: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []

    def logits(case: v.LogitsCase) -> None:
        inputs = ref.case_inputs(case, tokenizer, vocab, record["canvas_length"], tiny)
        found: list[dict[str, Any]] = []
        try:
            made = ref.run_case(upstream, case, inputs, window, scratch, memory)
            # The registered sides had a process each: neither met the
            # blocks the allocator keeps from the other.
            base._free()
            cases.append(made)
            compare.compare_case(model, made, record, scratch, memory, found)
        finally:
            (scratch / f"{case.name}.safetensors").unlink(missing_ok=True)
            run.items += _kept(found, "logits")

    def generation(case: v.GenerationCase) -> None:
        prompt = ref.generation_prompt(case, tokenizer, tiny)
        made = ref.run_generation(upstream, case, prompt, window, memory)
        base._free()
        runs.append(made)
        found: list[dict[str, Any]] = []
        try:
            compare.compare_generation(model, made, record, memory, found)
        finally:
            run.items += _kept(found, "generation")

    for case in v.LOGITS_CASES:
        v.print_progress(f"logits {case.name}")
        run.attempt(f"logits/{case.name}", lambda case=case: logits(case))
    for case in v.GENERATION_CASES:
        v.print_progress(f"generation {case.name}")
        run.attempt(f"generation/{case.name}", lambda case=case: generation(case))
    probes = run.attempt(
        "determinism",
        lambda: {
            "upstream": ref.determinism(upstream, cases, window),
            "publisher_named": compare.port_determinism(
                model, {**record, "logits": cases}
            ),
        },
    )
    # After the calls as before them.
    moved = placement_problems(upstream, placed)
    if moved:
        run.errors["placement"] = {"entrance": ENTRANCE, "description": "moved"}
    result["upstream"] = _upstream_summary(cases, runs)
    result["observations"] = {"generator_check": draws, "determinism": probes}
    result["memory"] = {
        "peak_allocated_bytes": _by_role(memory.overall),
        "measured": "torch.cuda.max_memory_allocated per device, tensors only",
    }


def _judged(
    run: _Run, skipped: dict[str, Any] | None, planned: list[gate.Key] | None = None
) -> gate.Items:
    """The planned comparisons in order, each as found or not run; nothing
    found outside the plan or twice is left out silently."""
    found: dict[gate.Key, dict[str, Any]] = {}
    planned = planned_comparisons() if planned is None else planned
    for item in run.items:
        if item["verdict"] is None:
            continue
        key = base._key(item)
        if key in found or key not in planned:
            raise RuntimeError(f"unplanned or repeated comparison: {key}")
        found[key] = item
    missing = skipped or {"reason": "execution_error"}
    return [found.get(key) or gate._item(key, "not_run", **missing) for key in planned]


def _versions() -> dict[str, dict[str, Any]]:
    """The differences of torch and transformers from the lock file's."""
    return {
        name: {"expected": {"lock": version}, "found": base._version(name)}
        for name, version in base.locked_versions().items()
        if base._version(name) != version
    }


def run_gate(
    weights: Path | None,
    *,
    revision: str,
    placed: Sequence[Any],
    scratch: Path,
    model_argument: str | None = None,
    tiny: bool = False,
    first_layers: int | None = None,
) -> dict[str, Any]:
    """Run the entrance and return the result (the result file's content).

    Args:
        weights: The snapshot's directory; ``None`` when ``--model`` could not
            be resolved.
        revision: The revision asked for.
        placed: The two devices, in order.
        scratch: An empty directory for one case's tensors at a time.
        model_argument: The form ``--model`` had.
        tiny: A tiny checkpoint of the tests, with its lengths; the files are
            not checked and the run is not authoritative.
        first_layers: The layers beside the embeddings; by default
            :func:`choose_split`'s. Given only by the tests.
    """
    v.set_torch_settings()
    launches = os.environ.get("CUDA_LAUNCH_BLOCKING")
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "model": v.NAME,
        "model_argument": model_argument,
        "repository": v.REPOSITORY,
        "revision": revision,
        "device": torch.device(v._as_device(placed[0])).type,
        "dtype": str(ref.DTYPE).removeprefix("torch."),
        "references": {},
        "reference_errors": [],
        "code": base.code_state(),
        "environment": _by_role(v.environment(placed)),
        "torch_settings": {
            **v.torch_settings(),
            "cuda_launch_blocking": launches,
        },
        "files": None,
        "conditions": {"differences": _versions()},
        "criteria": CRITERIA,
        "execution_errors": {},
        "observations": None,
        "skipped": None,
    }
    if weights is None:
        result["skipped"] = gate._skip("weights_unavailable", None)
    elif revision != v.REVISION:
        result["skipped"] = gate._skip("revision", "not the pinned revision")
    elif not tiny:
        integrity = check_files(weights)
        result["files"] = {
            "intact": integrity.intact,
            "rule": "cache_snapshot_and_pinned_weights",
            "reason": integrity.reason,
            "files": integrity.files,
        }
        if not integrity.intact:
            result["skipped"] = gate._skip("cache_integrity", integrity.reason)
    if result["skipped"] is None and result["conditions"]["differences"]:
        result["skipped"] = gate._skip("conditions", "other library versions")
    run = _Run()
    if result["skipped"] is None:
        assert weights is not None
        item = run.attempt("tokenizer", lambda: _tokenizer_item(weights))
        run.items += [] if item is None else [item]
        run.attempt(
            "run",
            lambda: _compare(weights, placed, tiny, first_layers, scratch, result, run),
        )
    others = gate.modules_not_of_the_repository(__name__)
    result["imports"] = {
        "all_tracked_files_of_the_repository": not others,
        "other_modules": others,
    }
    reasons = gate.not_authoritative_because({}, result, False)
    if launches not in (None, "", "0"):
        reasons.append("CUDA_LAUNCH_BLOCKING is set")
    if tiny:
        reasons.append("the checkpoint is a tiny one of the tests")
    result["execution_errors"] = run.errors
    result["device_lost"] = run.device_lost
    result["authoritative"] = not reasons
    result["not_authoritative_because"] = reasons
    comparisons = _judged(run, result["skipped"])
    result["comparisons"] = comparisons
    result["not_judged"] = [item for item in run.items if item["verdict"] is None]
    verdict = gate.qualified(comparisons, reasons)
    # Anything that raised, a probe included, leaves no pass.
    if run.errors and verdict in ("pass", gate.NOT_AUTHORITATIVE):
        verdict = "not_run"
    result["verdict"] = verdict
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="The wrapped DiffusionGemma's entrance."
    )
    parser.add_argument("--model", required=True, help="a repository id or a snapshot")
    parser.add_argument("--revision", required=True, help="the full commit hash")
    parser.add_argument("--output", type=Path, required=True, help="the result file")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if torch.cuda.device_count() != DEVICES:
        raise SystemExit(
            f"this entrance needs exactly {DEVICES} visible CUDA devices "
            "(select them with CUDA_VISIBLE_DEVICES)"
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
    try:
        weights: Path | None = base.resolve_weights(
            args.model, args.revision, patterns=FILES, required=FILES
        )
    except base.WeightsUnavailable:
        weights = None
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tensors-", dir=output.parent) as scratch:
        result = run_gate(
            weights,
            revision=args.revision,
            placed=list(range(DEVICES)),
            scratch=Path(scratch),
            model_argument=base.model_argument(args.model),
        )
    base.write_json(output, result)
    counts: dict[str, int] = {}
    for item in result["comparisons"]:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
    print(f"verdict: {result['verdict']}", counts, flush=True)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
