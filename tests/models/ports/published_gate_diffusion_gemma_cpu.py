"""DLMKit's ``DiffusionGemmaForBlockDiffusion`` against transformers' own class on
the published weights, on the CPU in bfloat16: the loading, the logits of two
fixed inputs and one generation of one canvas.

transformers' class is the publisher's implementation, so the reference is made
here and not read from a record. The bfloat16 weights (about 52 GB) do not fit
one 48 GiB GPU, and the two models are never in memory at once: transformers'
model is loaded, called and released, then DLMKit's is loaded and compared.

Not run by the test suite (``test_gate_diffusion_gemma_cpu.py`` proves it with a
tiny checkpoint). From the repository root, in this repository's environment::

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/published_gate_diffusion_gemma_cpu.py \\
        --output outputs/published-gate/diffusiongemma-26b-a4b-it.cpu.json

The inputs, the calls, the sampler settings and the judgement are those of
``diffusion_gemma_validation.py``, by the code of the comparison on two GPUs:
``generate_diffusion_gemma_references.py`` makes transformers' calls,
``compare_diffusion_gemma.py`` DLMKit's. Of its cases, this one takes
``LOGITS`` (one inside the sliding window, one beyond it) and ``GENERATION``. The
planned items are:

- ``loading``: DLMKit's class reads the files with no missing, unexpected or
  mismatched key and no error, every floating-point parameter in bfloat16, every
  tensor on the CPU, and the same attention and experts implementations as
  transformers' model;
- ``sampler``: ``diffusion_gemma_sampler()`` has the settings of the checkpoint's
  generation configuration;
- ``logits``: every output of each case bit for bit, in the cached form and,
  where it is the same computation, in the uncached one;
- ``generation``: ``sampler.sample`` in both forms gives the tokens of
  transformers' ``generate`` with as many decoder calls;
- ``generate``: so does ``generate`` of DLMKit's class, with the same width.

Everything runs with ``THREADS`` intra-op threads. The files are the pinned
revision's snapshot in the local Hub cache, each file hashed before loading. An
exception leaves the items not yet compared ``not_run``. The verdict is ``fail``
if an item failed, ``pass`` only if every planned item passed, else
``not_run``; a pass on a tree that is not clean is not authoritative. The
command succeeds only on ``pass``. Whether transformers' first call repeats
itself is recorded and not judged.

Each judged item is kept in ``<output>.progress.jsonl`` before the next one
(``progress.py``). After an interruption nothing is taken over: the same command
starts afresh if nothing was judged, and else runs nothing and writes what the log
holds.
"""

import os

if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import functools
import json
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dlmkit.methods.presets import diffusion_gemma_sampler  # noqa: E402
from dlmkit.models import DiffusionGemmaForBlockDiffusion  # noqa: E402
from tests.models.ports import compare_diffusion_gemma as compare  # noqa: E402
from tests.models.ports import diffusion_gemma_validation as v  # noqa: E402
from tests.models.ports import (  # noqa: E402
    generate_diffusion_gemma_references as ref,
)
from tests.models.ports import published_gate as base  # noqa: E402
from tests.models.ports import published_gate_diffusion_gemma as two  # noqa: E402
from tests.models.ports import published_gate_families as gate  # noqa: E402
from tests.models.ports.complete_loading import LISTS  # noqa: E402
from tests.models.ports.progress import (  # noqa: E402
    EXTERNAL_HELP,
    ProgressLog,
    environment_summary,
    progress_path,
)

SCHEMA = 1
THREADS = 16
LOGITS = ("chat", "p1025")
GENERATION = "sky-0"
PLACED = ("cpu",)
NOT_IN_THE_LOG = (
    "files",
    "transformers (the summary and the determinism of the reference)",
    "not_judged (the observations)",
    "imports and not_authoritative_because",
)
"""What a completed run reports and the log of an interrupted one lacks."""
CRITERIA = {
    "loading": (
        "no missing, unexpected or mismatched key and no error; bfloat16; every "
        "tensor on the CPU; the implementations of transformers' model"
    ),
    "sampler": two.CRITERIA["sampler"],
    "logits": two.CRITERIA["logits"],
    "generation": two.CRITERIA["generation"],
    "generate": "equal tokens and widths and an equal number of decoder calls",
}


def logits_cases() -> list[v.LogitsCase]:
    return [case for case in v.LOGITS_CASES if case.name in LOGITS]


def generation_case() -> v.GenerationCase:
    (case,) = [case for case in v.GENERATION_CASES if case.name == GENERATION]
    return case


def planned_comparisons() -> list[gate.Key]:
    """Every judged comparison, as ``(entrance, kind, case, form)``."""
    run = generation_case()
    logits = [
        (two.ENTRANCE, "logits", f"{case.name}/{output}", form)
        for case in logits_cases()
        for output, writes in two.OUTPUTS.items()
        for form in v.FORMS
        if v.same_computation(form, writes)
    ]
    return [
        (two.ENTRANCE, "loading", "checkpoint", None),
        (two.ENTRANCE, "sampler", "preset", None),
        *logits,
        *[
            (two.ENTRANCE, "generation", run.name, form)
            for form in v.FORMS
            if v.same_computation(form, run.canvases)
        ],
        (two.ENTRANCE, "generate", run.name, None),
    ]


def _loaded(weights: Path, model_class: Any, report: dict[str, Any]) -> Any:
    model, _ = ref.load_publisher(
        str(weights), None, PLACED, ref.FIRST_DEVICE_LAYERS, None, report, model_class
    )
    return model


def make_reference(weights: Path, scratch: Path, tiny: bool) -> dict[str, Any]:
    """What transformers' own class computes; its tensors go to ``scratch``."""
    model = _loaded(weights, ref.DiffusionGemmaForBlockDiffusion, {})
    text = model.config.get_text_config(decoder=True)
    vocab, window = int(text.vocab_size), int(text.sliding_window)
    canvas = ref.canvas_length(model)
    tokenizer = ref.tokenizer_for(str(weights), None, tiny, vocab)
    memory = v.PeakMemory(PLACED)
    cases = []
    for case in logits_cases():
        v.print_progress(f"transformers: logits {case.name}")
        inputs = ref.case_inputs(case, tokenizer, vocab, canvas, tiny)
        cases.append(ref.run_case(model, case, inputs, window, scratch, memory))
    run = generation_case()
    v.print_progress(f"transformers: generation {run.name}")
    prompt = ref.generation_prompt(run, tokenizer, tiny)
    config = ref.checkpoint_file(str(weights), None, "generation_config.json")
    return {
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "implementation": v.implementation_in_effect(model),
        "softcap": float(model.final_logit_softcapping),
        "vocab_size": vocab,
        "window": window,
        "canvas_length": canvas,
        "generation_config": json.loads(config.read_text()),
        "logits": cases,
        "generation": ref.run_generation(model, run, prompt, window, memory),
        "determinism": ref.determinism(model, cases[:1], window),
    }


def _loading_item(
    model: Any, report: dict[str, Any], reference: dict[str, Any]
) -> dict[str, Any]:
    keys = {
        kind: sorted(map(str, report[kind])) if kind in report else None
        for kind in LISTS
    }
    dtypes = sorted(
        {
            str(p.dtype).removeprefix("torch.")
            for p in model.parameters()
            if p.is_floating_point()
        }
    )
    misplaced = two.placement_problems(model, PLACED)
    implementation = v.implementation_in_effect(model)
    passed = (
        type(model) is DiffusionGemmaForBlockDiffusion
        and all(found == [] for found in keys.values())
        and dtypes == ["bfloat16"]
        and not misplaced
        and implementation == reference["implementation"]
    )
    # Only how many error messages: their text can hold a path.
    messages = keys.pop("error_msgs")
    return gate._judged(
        (two.ENTRANCE, "loading", "checkpoint", None),
        passed,
        class_name=f"{type(model).__module__}.{type(model).__qualname__}",
        **keys,
        error_msgs=None if messages is None else len(messages),
        dtypes=dtypes,
        not_on_the_cpu=misplaced,
        implementation=implementation,
        transformers_implementation=reference["implementation"],
    )


def _name(key: gate.Key) -> str:
    _, kind, case, form = key
    return "/".join(part for part in (kind, case, form) if part)


class _Logged(list[dict[str, Any]]):
    """The items that a registered function makes, in the form of the result; each
    judged one is logged as it is added."""

    def __init__(self, kind: str, log: ProgressLog) -> None:
        super().__init__()
        self.kind, self.log = kind, log

    def append(self, item: dict[str, Any]) -> None:
        (kept,) = two._kept([item], self.kind)
        if kept["verdict"] is not None:
            self.log.judged({_name(base._key(kept)): kept})
        super().append(kept)


def _step(
    run: Any, log: ProgressLog, kind: str, case: str, compute: Callable[[], None]
) -> None:
    """Compute one case. When it raises, its items that are not judged are
    ``not_run`` with the error."""
    label = f"{kind}/{case}"
    v.print_progress(f"DLMKit: {label}")
    run.attempt(label, compute)
    error = run.errors.get(label)
    if error is None:
        return
    judged = {base._key(item) for item in run.items}
    left = [
        key
        for key in planned_comparisons()
        if key[1] == kind and key[2].split("/")[0] == case and key not in judged
    ]
    log.failed("item", error, [_name(key) for key in left])
    for key in left:
        run.items.append(
            gate._item(key, "not_run", reason="execution_error", error=error)
        )


def compare_model(
    weights: Path,
    scratch: Path,
    reference: dict[str, Any],
    run: Any,
    log: ProgressLog,
) -> None:
    """Load DLMKit's class and make every comparison with ``reference``: the items
    go to ``run``, the judged ones to ``log`` first."""

    def keep(item: dict[str, Any]) -> None:
        log.judged({_name(base._key(item)): item})
        run.items.append(item)

    report: dict[str, Any] = {}
    with log.during("loading"):
        network = _loaded(weights, DiffusionGemmaForBlockDiffusion, report)
    loading = _loading_item(network, report, reference)
    keep(loading)
    if loading["verdict"] != "pass":
        run.errors["loading"] = {"entrance": two.ENTRANCE, "description": "refused"}
        return
    expected = vars(compare.sampler_for(reference, 1, True))
    preset = vars(diffusion_gemma_sampler())
    differing = sorted(k for k in expected if preset.get(k) != expected[k])
    key = (two.ENTRANCE, "sampler", "preset", None)
    keep(gate._judged(key, preset == expected, differing=differing))
    model = compare.bind(network).eval()
    memory = v.PeakMemory(PLACED)

    def logits(case: dict[str, Any]) -> None:
        found = _Logged("logits", log)
        try:
            compare.compare_case(model, case, reference, scratch, memory, found)
        finally:
            run.items += found

    def generation() -> None:
        found = _Logged("generation", log)
        try:
            compare.compare_generation(
                model, reference["generation"], reference, memory, found
            )
        finally:
            run.items += found

    def generate() -> None:
        case, made = generation_case(), reference["generation"]
        found = ref.run_generation(
            network, case, made["prompt"], reference["window"], memory
        )
        judged = v.judge_generation(
            made["tokens"], found["tokens"], made["nfe"], found["nfe"], True
        )
        verdict = judged.pop("verdict")
        # ``tokens`` are padded to one width, which hides another length.
        width = {"reference": made["generated_width"], "port": found["generated_width"]}
        if width["reference"] != width["port"]:
            verdict = "fail"
        key = (two.ENTRANCE, "generate", case.name, None)
        nfe = {"reference": made["nfe"], "port": found["nfe"]}
        keep(gate._item(key, verdict, nfe=nfe, generated_width=width, **judged))

    for case in reference["logits"]:
        _step(run, log, "logits", case["name"], functools.partial(logits, case))
    _step(run, log, "generation", GENERATION, generation)
    _step(run, log, "generate", GENERATION, generate)


def run_gate(
    weights: Path | None,
    scratch: Path,
    *,
    tiny: bool = False,
    progress_file: Path | None = None,
    external_failure: str | None = None,
) -> dict[str, Any]:
    """Make the comparison and return the result.

    Args:
        weights: The snapshot's directory; ``None`` when it is not in the cache.
        scratch: An empty directory for transformers' tensors.
        tiny: The tests' checkpoint: its files are not hashed, its prompts are
            short and the run is not authoritative.
        progress_file: The log (``progress.py``). When it says that an earlier start
            is final, nothing is run and the result is what it holds.
        external_failure: As for ``ProgressLog``.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    v.set_torch_settings()
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "model": v.NAME,
        "repository": v.REPOSITORY,
        "revision": v.REVISION,
        "device": "cpu",
        "dtype": str(ref.DTYPE).removeprefix("torch."),
        "code": base.code_state(),
        "environment": v.environment(PLACED),
        "torch_settings": v.torch_settings(),
        "criteria": CRITERIA,
        "files": None,
        "references": {},
        "skipped": None,
    }
    planned = planned_comparisons()
    started = {
        "schema": SCHEMA,
        "name": v.NAME,
        "code": result["code"],
        "references": {},
        "planned": [_name(key) for key in planned],
        "command": {"tiny": tiny},
        "environment": environment_summary(),
    }
    try:
        log = ProgressLog(progress_file, started, external_failure)
    except SystemExit:
        torch.set_num_threads(threads)
        raise
    if log.final:
        torch.set_num_threads(threads)
        log.close()
        return log.report(NOT_IN_THE_LOG)
    if weights is None:
        result["skipped"] = gate._skip("weights_unavailable", None)
    elif two._versions():
        result["skipped"] = gate._skip("conditions", "other library versions")
    elif not tiny:
        integrity = two.check_files(weights)
        result["files"] = {"intact": integrity.intact, "files": integrity.files}
        if not integrity.intact:
            result["skipped"] = gate._skip("cache_integrity", integrity.reason)
    if result["skipped"] is not None:
        log.failed("preflight", {"type": result["skipped"]["reason"]})
    run = two._Run()
    try:
        if result["skipped"] is None:
            assert weights is not None
            reference = run.attempt(
                "reference", lambda: make_reference(weights, scratch, tiny)
            )
            # transformers' model is released before DLMKit's is loaded.
            base._free()
            if reference is None:
                log.failed("reference", run.errors["reference"])
            else:
                generation = reference["generation"]
                result["transformers"] = {
                    "class": reference["class"],
                    **two._upstream_summary(reference["logits"], [generation]),
                    "determinism": reference["determinism"],
                }

                def comparison() -> None:
                    with log.during("other"):
                        compare_model(weights, scratch, reference, run, log)

                run.attempt("comparison", comparison)
    finally:
        log.close()
        torch.set_num_threads(threads)
        for path in scratch.glob("*.safetensors"):
            path.unlink()
    others = gate.modules_not_of_the_repository(__name__)
    result["imports"] = {"other_modules": others}
    reasons = gate.not_authoritative_because({}, result, False)
    if tiny:
        reasons.append("the checkpoint is a tiny one of the tests")
    result["not_authoritative_because"] = reasons
    result["execution_errors"] = run.errors
    result["attempts"] = log.attempts
    comparisons = two._judged(run, result["skipped"], planned)
    result["comparisons"] = comparisons
    result["not_judged"] = [item for item in run.items if item["verdict"] is None]
    verdict = gate.qualified(comparisons, reasons)
    if run.errors and verdict in ("pass", gate.NOT_AUTHORITATIVE):
        verdict = "not_run"
    result["verdict"] = verdict
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DiffusionGemma on the CPU.")
    parser.add_argument("--output", type=Path, required=True, help="the result file")
    parser.add_argument("--external-failure", metavar="CAUSE", help=EXTERNAL_HELP)
    args = parser.parse_args(argv)
    if torch.cuda.is_available():
        raise SystemExit(
            'this comparison is made without a GPU: CUDA_VISIBLE_DEVICES=""'
        )
    if not base.hub_offline():
        raise SystemExit("HF_HUB_OFFLINE must be 1: local files only")
    if base.existing_entries(args.output):
        raise SystemExit("the output exists; a registered comparison is made once")
    try:
        weights: Path | None = base.resolve_weights(
            v.REPOSITORY, v.REVISION, patterns=two.FILES, required=two.FILES
        )
    except base.WeightsUnavailable:
        weights = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="tensors-", dir=args.output.parent
    ) as scratch:
        result = run_gate(
            weights,
            Path(scratch),
            progress_file=progress_path(args.output),
            external_failure=args.external_failure,
        )
    base.write_json(args.output, result)
    if "interrupted" in result:
        print(f"verdict: {result['verdict']} ({result['interrupted']})", flush=True)
        return 1
    counts: dict[str, int] = {}
    for item in result["comparisons"]:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
    print(f"verdict: {result['verdict']}", counts, flush=True)
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
