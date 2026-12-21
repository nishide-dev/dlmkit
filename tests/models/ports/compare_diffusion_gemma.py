"""Compare DLMKit's DiffusionGemma port with the outputs of transformers'
``DiffusionGemmaForBlockDiffusion`` recorded by
``generate_diffusion_gemma_references.py``.

Not run by the test suite. It runs in this repository's environment, from
the repository root, after the reference, on the same visible GPUs::

    CUDA_VISIBLE_DEVICES=<two devices> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_diffusion_gemma.py calibrate \\
        --reference outputs/diffusion-gemma/reference \\
        --output outputs/diffusion-gemma/calibration

    # the criterion for window-active outputs is registered and committed here

    CUDA_VISIBLE_DEVICES=<two devices> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_diffusion_gemma.py compare \\
        --reference outputs/diffusion-gemma/reference \\
        --criterion <the committed criterion file> \\
        --output outputs/diffusion-gemma/comparison

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_diffusion_gemma.py tokenizer \\
        --output outputs/diffusion-gemma/tokenizer

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_diffusion_gemma.py smoke \\
        --output outputs/diffusion-gemma/smoke

``calibrate`` and ``compare`` load the port through
``DiffusionLanguageModel.from_pretrained`` (the published format, the pinned
revision, the local Hub cache) in bfloat16, placed by transformers'
``device_map`` exactly as the reference placed the publisher's model (the same
rule, the same layers per device; the translated maps must agree), with the
reference's attention and experts implementations. Before loading they refuse
to go on unless: ``HF_HUB_OFFLINE=1``; the working tree is clean under the
code paths and that code is the reference's (``--allow-dirty`` skips both and
records it); the pinned safetensors files; the reference's library versions,
GPU models and number of devices; and a new or empty output directory that git
does not track. ``calibrate`` reads only the calibration set; ``compare`` only
the judged set, and refuses without ``--criterion``, a file committed and
unchanged (the criterion is registered from the calibration before the
judged comparison; ``criterion-template.json`` of the calibration lists the
metrics and their observed extremes).

For each logits case the port computes every call of the reference through
``model.predict`` in two forms: ``cached`` (a ``DynamicCache``: the first
call commits the clean prefix, the second call of ``second`` writes the
first canvas after it, as transformers' calls do) and ``uncached`` (each
state computed whole). The states are the network's one accepted form: the
clean prefix at the time 0, causal per token, then the canvas at a positive
time, attending to every position, with ``self_condition`` as
``DiffusionGemmaSampler`` passes it (all ``-inf`` where there is no estimate).
Each output is compared with the reference's (``compare_tensors`` on the
saved tensor, recomputed to float32 and checked against the recorded
SHA-256; ``compare_summaries`` where only the summary was kept), and judged
(``judge_tensor``): window-inactive outputs by bitwise equality, window-active
ones by the criterion. The cached form is judged; the uncached form, whose
second-canvas calls have other shapes than the publisher's, is reported as an
observation.

For each generation case, ``DiffusionGemmaSampler`` with the checkpoint's
generation configuration (the end-of-sequence rule disabled for runs of
several canvases, as in the reference), a ``torch.Generator`` on the first
device seeded with the run's seed, cached (judged inside the window) and
uncached (an observation): the tokens against the routine's, the first
differing position, the number of calls, and the first decoder call whose
last hidden state differs. Beyond the window, runs are observations. Before
them, a check that a generator seeded as the global one gives the same
``randint`` and ``multinomial`` draws on the first device.

``tokenizer`` (CPU, no weights) compares the port's documented tokenizer path
(the format's ``tokenizer_class`` from the pinned revision) with transformers'
``AutoTokenizer`` on the chat prompts of every fixed text, and records whether
the publisher's processor (the model card's path) can be loaded here.

``smoke`` runs reference, calibrate and compare with ``--tiny`` (the CPU, a
tiny random checkpoint in the publisher's layout, lengths scaled to its
window) under ``--output``, with a criterion that every finite
window-active output meets (``SMOKE_BOUNDS``, for the smoke test only), and
fails unless the comparison passes.

Every command writes only under ``--output``: ``calibration.json`` and
``criterion-template.json``, or ``comparison.json``, or ``tokenizer.json``.
The records hold no host name, path or timing.
"""

import argparse
import contextlib
import json
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor
from transformers import DynamicCache

from dlmkit.models import (
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    diffusion_gemma_config,
)
from dlmkit.models.diffusion_gemma.published import (
    FORMAT,
    diffusion_gemma_config_from_published,
)
from dlmkit.samplers import DiffusionGemmaSampler
from dlmkit.types import DiffusionState

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.models.ports import diffusion_gemma_validation as v  # noqa: E402
from tests.models.ports import (  # noqa: E402
    generate_diffusion_gemma_references as ref,
)

# --- loading ------------------------------------------------------------------


def load_port(
    name: str,
    revision: str | None,
    placed: Sequence[Any],
    first_layers: int,
    experts: str | None,
) -> tuple[DiffusionLanguageModel, dict[str, Any]]:
    """The port through the published format in bfloat16 over ``placed``,
    and its placement."""
    raw = json.loads(ref.checkpoint_file(name, revision, "config.json").read_text())
    with torch.device("meta"):
        skeleton = DiffusionLanguageModel(
            diffusion_gemma_config(network=diffusion_gemma_config_from_published(raw))
        )
        skeleton.tie_weights()
    placement = v.device_map(skeleton, placed, first_layers)
    missing = v.uncovered(v.tensor_names(skeleton), placement)
    if missing:
        raise SystemExit(f"the device map leaves out {missing[:5]}")
    model = DiffusionLanguageModel.from_pretrained(
        name, revision=revision, dtype=ref.DTYPE, device_map=placement
    )
    if experts is not None:
        network(model).set_experts_implementation(experts)
    return model.eval(), placement


def network(model: DiffusionLanguageModel) -> DiffusionGemmaModel:
    found = model.network
    if not isinstance(found, DiffusionGemmaModel):
        raise SystemExit(f"the checkpoint was read as {type(found).__name__}")
    return found


def input_device(model: DiffusionLanguageModel) -> torch.device:
    return network(model).decoder.embed_tokens.weight.device


# --- the port's calls ---------------------------------------------------------


def structure(clean: int, length: int, device: torch.device) -> Tensor:
    """``[1, 1, L, L]``: the clean prefix causal per token, every canvas row
    attending to every position."""
    allowed = torch.ones(length, length, dtype=torch.bool, device=device).tril()
    allowed[clean:] = True
    return allowed[None, None]


def state(
    tokens: Tensor,
    clean: int,
    times: Sequence[float],
    estimates: Tensor | None,
    vocab: int,
) -> DiffusionState:
    """The accepted state: ``tokens`` ``[B, L]``, the first ``clean`` at the
    time 0, the rest at each row's time; ``self_condition`` (bfloat16) all
    ``-inf`` except the canvas rows of ``estimates`` (``[B, C, V]``, ``-inf``
    rows for none), as ``DiffusionGemmaSampler`` passes it."""
    batch, length = tokens.shape
    device = tokens.device
    time = torch.zeros(batch, length, device=device)
    time[:, clean:] = torch.tensor(times, device=device)[:, None]
    condition = torch.full(
        (batch, length, vocab), float("-inf"), dtype=ref.DTYPE, device=device
    )
    if estimates is not None:
        condition[:, clean:] = estimates
    return DiffusionState(
        x=tokens,
        t=time,
        attention_structure=structure(clean, length, device),
        position_ids=torch.arange(length, device=device)[None],
        self_condition=condition,
    )


def predict(
    model: DiffusionLanguageModel,
    value: DiffusionState,
    cache: DynamicCache | None,
    commit: int,
) -> Tensor:
    """The prediction's logits; with a cache, committing up to ``commit``."""
    with torch.no_grad():
        if cache is None:
            prediction = model.predict(value)
        else:
            prediction = model.predict(value, cache=cache, commit_until=commit)
    logits = prediction.logits
    assert logits is not None
    return logits


def port_outputs(
    model: DiffusionLanguageModel, case: Mapping[str, Any], form: str, vocab: int
) -> dict[str, Tensor]:
    """The port's outputs of one logits case, named as the reference's."""
    device = input_device(model)
    inputs = case["inputs"]
    prefix = torch.tensor([inputs["prefix"]], device=device)
    clean = prefix.shape[1]
    canvas = {
        key: torch.tensor([ids], device=device) for key, ids in inputs["canvas"].items()
    }
    cached = form == "cached"
    outputs: dict[str, Tensor] = {}

    def first_call(
        name: str, tokens: Tensor, times: Sequence[float], estimates: Tensor | None
    ) -> None:
        full = torch.cat([prefix.expand(tokens.shape[0], -1), tokens], dim=1)
        logits = predict(
            model,
            state(full, clean, times, estimates, vocab),
            DynamicCache() if cached else None,
            clean,
        )
        outputs[f"{name}.canvas"] = logits[:, clean:]
        outputs[f"{name}.clean"] = logits[:, :clean]

    first_call("noise-1.0", canvas["noise-1.0"], [v.NOISE_HIGH], None)
    first_call("noise-0.5", canvas["noise-0.5"], [v.NOISE_MID], None)
    width = canvas["noise-1.0"].shape[1]
    estimate = v.estimate(inputs["estimate_seed"], width, vocab)
    if v.sha256(estimate) != inputs["estimate_sha256"]:
        raise SystemExit(f"{case['name']}: the estimate is not the reference's")
    estimate = estimate.to(device)
    estimates = torch.stack([estimate, torch.full_like(estimate, float("-inf"))])
    first_call(
        "estimate",
        torch.cat([canvas["noise-0.5"], canvas["noise-1.0"]]),
        [v.NOISE_MID, v.NOISE_HIGH],
        estimates,
    )

    written, second = canvas["noise-0.1"], canvas["second"]
    first = torch.cat([prefix, written], dim=1)
    whole = torch.cat([prefix, written, second], dim=1)
    cache = DynamicCache() if cached else None
    logits = predict(
        model, state(first, clean, [v.NOISE_LOW], None, vocab), cache, clean
    )
    outputs["second-first.canvas"] = logits[:, clean:]
    logits = predict(
        model,
        state(whole, clean + width, [v.NOISE_HIGH], None, vocab),
        cache,
        clean + width,
    )
    start = clean if cached else 0
    outputs["second.clean"] = logits[:, clean - start : clean + width - start]
    outputs["second.canvas"] = logits[:, clean + width - start :]
    return outputs


# --- comparing ----------------------------------------------------------------


def reference_tensor(
    directory: Path, entry: Mapping[str, Any], cap: float, device: torch.device
) -> Tensor | None:
    """The reference's float32 logits of a saved output, recomputed from the
    saved tensor, or ``None`` when the recomputation does not give the
    recorded SHA-256."""
    saved = entry["saved"]
    with safe_open(str(directory / saved["file"]), framework="pt") as handle:
        stored = handle.get_tensor(saved["key"]).to(device)
    logits = v.softcap(stored, cap) if saved["key"].endswith(".raw") else stored
    if v.sha256(logits) != entry["summary"]["sha256"]:
        return None
    return logits


def compare_case(
    model: DiffusionLanguageModel,
    case: Mapping[str, Any],
    record: Mapping[str, Any],
    tensors: Path,
    criterion: v.Criterion | None,
    judged: bool,
) -> list[dict[str, Any]]:
    """The items of one logits case, both forms."""
    items = []
    directory = tensors / case["set"]
    cap = float(record["softcap"])
    vocab = int(record["vocab_size"])
    for form in v.FORMS:
        outputs = port_outputs(model, case, form, vocab)
        for key, entry in case["outputs"].items():
            port = outputs[key]
            reference = None
            if entry["saved"] is not None:
                reference = reference_tensor(directory, entry, cap, port.device)
            if reference is not None:
                metrics = v.compare_tensors(reference, port)
            else:
                metrics = v.compare_summaries(entry["summary"], port)
                if entry["saved"] is not None:
                    metrics["reconstruction_failed"] = True
            item: dict[str, Any] = {
                "case": case["name"],
                "set": case["set"],
                "call": entry["call"],
                "output": key,
                "kind": entry["kind"],
                "form": form,
                "clean_length": entry["clean_length"],
                "window_active": entry["window_active"],
                "metrics": metrics,
            }
            if judged:
                item.update(_verdict(metrics, entry, form, criterion))
            items.append(item)
            v.print_progress(
                f"  {case['name']} {form} {key}: bit_equal "
                f"{metrics.get('bit_equal')} max_abs_diff "
                f"{metrics.get('max_abs_diff')} {item.get('verdict', '')}"
            )
        del outputs
    return items


def _verdict(
    metrics: Mapping[str, Any],
    entry: Mapping[str, Any],
    form: str,
    criterion: v.Criterion | None,
) -> dict[str, Any]:
    """The judgement of one item: the cached form is judged; the uncached
    form, and a window-active output kept only as a summary, are
    observations (with what the verdict would be)."""
    verdict = v.judge_tensor(metrics, entry["kind"], entry["window_active"], criterion)
    if form != "cached":
        return {"role": "observation", "verdict": None, "would_be": verdict}
    if entry["window_active"] and "from_summary" in metrics:
        return {
            "role": "observation",
            "verdict": None,
            "reasons": ["a window-active output kept as a summary only"],
        }
    return {"role": "judged", **verdict}


def generator_check(device: torch.device, vocab: int) -> dict[str, Any]:
    """Whether a generator seeded as the global one gives the same draws on
    ``device`` (``randint`` and ``multinomial``, the routine's)."""
    weights = torch.randn(4, vocab, generator=torch.Generator().manual_seed(0))
    probabilities = torch.softmax(weights, -1).to(device)

    def draws(generator: torch.Generator | None) -> tuple[Tensor, Tensor]:
        a = torch.randint(0, vocab, (2, 8), generator=generator, device=device)
        b = torch.multinomial(probabilities, 1, generator=generator)
        return a, b

    torch.manual_seed(1234)
    expected = draws(None)
    found = draws(torch.Generator(device=device).manual_seed(1234))
    return {
        "device": str(device),
        "randint_equal": torch.equal(expected[0], found[0]),
        "multinomial_equal": torch.equal(expected[1], found[1]),
    }


def sampler_for(
    record: Mapping[str, Any], canvases: int, use_cache: bool
) -> DiffusionGemmaSampler:
    """``DiffusionGemmaSampler`` with the checkpoint's generation settings
    (without the end-of-sequence rule for several canvases)."""
    config = record["generation_config"]
    return DiffusionGemmaSampler(
        num_steps=config["max_denoising_steps"],
        t_min=config["t_min"],
        t_max=config["t_max"],
        entropy_bound=config["sampler_config"]["entropy_bound"],
        stability_threshold=config["stability_threshold"],
        confidence_threshold=config["confidence_threshold"],
        canvas_length=record["canvas_length"],
        eos_token_id=config["eos_token_id"] if canvases == 1 else None,
        pad_token_id=config["pad_token_id"],
        use_cache=use_cache,
    )


def defaults_match(record: Mapping[str, Any]) -> bool:
    """Whether the sampler's defaults are the checkpoint's settings."""
    return vars(sampler_for(record, 1, True)) == vars(DiffusionGemmaSampler())


def compare_generation(
    model: DiffusionLanguageModel, run: Mapping[str, Any], record: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Both forms of one generation run against the routine's."""
    device = input_device(model)
    prompt = torch.tensor([run["prompt"]] * run["batch"], device=device)
    width = len(run["prompt"]) + run["canvases"] * int(record["canvas_length"])
    items = []
    for form in v.FORMS:
        sampler = sampler_for(record, run["canvases"], form == "cached")
        generator = torch.Generator(device=device).manual_seed(run["seed"])
        with torch.no_grad(), ref.decoder_calls(network(model).decoder) as hashes:
            out = sampler.sample(
                model, prompt_ids=prompt, seq_len=width, generator=generator
            )
        tokens = out.tokens.cpu().tolist()
        if out.nfe is None:
            raise SystemExit("the sampler did not count its network calls")
        judged = v.judge_generation(
            run["tokens"], tokens, run["nfe"], out.nfe, run["window_active"]
        )
        differing = next(
            (
                index
                for index, (a, b) in enumerate(
                    zip(run["decoder_calls"], hashes, strict=False)
                )
                if a != b
            ),
            None,
        )
        if form != "cached" and judged["verdict"] is not None:
            judged.update(role="observation", would_be=judged["verdict"], verdict=None)
        item = {
            "case": run["name"],
            "seed": run["seed"],
            "form": form,
            "window_active": run["window_active"],
            "nfe": {"reference": run["nfe"], "port": out.nfe},
            "first_differing_decoder_call": differing,
            "tokens": tokens,
            **judged,
        }
        items.append(item)
        v.print_progress(
            f"  {run['name']} {form}: tokens_equal {judged['tokens_equal']} nfe "
            f"{run['nfe']}/{out.nfe} {item.get('verdict')}"
        )
    return items


def port_determinism(
    model: DiffusionLanguageModel, record: Mapping[str, Any], which: str
) -> list[dict[str, Any]]:
    """The cached ``noise-1.0`` call of the set's first case made twice."""
    case = next(case for case in record["logits"] if case["set"] == which)
    vocab = int(record["vocab_size"])
    first = port_outputs(model, case, "cached", vocab)["noise-1.0.canvas"]
    second = port_outputs(model, case, "cached", vocab)["noise-1.0.canvas"]
    return [{"case": case["name"], "canvas_repeats": v.bit_equal(first, second)}]


# The smoke test's criterion for window-active outputs: bounds that any
# finite output meets, so that the smoke run passes exactly when the
# window-inactive outputs are bitwise equal, the shapes, dtypes and
# non-finite entries agree, and the generation within the window matches.
SMOKE_BOUNDS = {
    "max_abs_diff": 1e6,
    "max_relative_diff": 1e6,
    "mean_abs_diff": 1e6,
    "fraction_differing": 1.0,
    "argmax_agreement": 0.0,
    **{f"max_tv_t{temperature}": 1.0 for temperature in v.TV_TEMPERATURES},
}


# --- the commands -------------------------------------------------------------


def _load_reference(directory: Path) -> dict[str, Any]:
    path = directory / "reference.json"
    if not path.is_file():
        raise SystemExit(f"no reference record in {directory}")
    return json.loads(path.read_text())


def check_against_reference(
    record: Mapping[str, Any], placed: Sequence[Any], tiny: bool
) -> None:
    """The same mode, library versions, device kinds and number of devices as
    the reference.

    Raises:
        SystemExit: Otherwise.
    """
    if record["mode"] != ("tiny" if tiny else "published"):
        raise SystemExit(f"the reference was made in the {record['mode']} mode")
    here = v.environment(placed)
    there = record["environment"]
    for field in ("versions", "devices", "gpus", "cuda", "cudnn"):
        if here.get(field) != there.get(field):
            raise SystemExit(
                f"the environment's {field} differ from the reference's: "
                f"{here.get(field)} != {there.get(field)}"
            )


def _prepare(
    args: argparse.Namespace, kind: str
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    output = v.check_output(args.output)
    record = _load_reference(args.reference)
    if args.tiny:
        code = {**v.code_state(), "allow_dirty": True}
        torch.set_num_threads(1)
    else:
        v.check_offline()
        code = v.check_clean(args.allow_dirty)
        v.check_same_code(record["code"]["commit"], args.allow_dirty)
    v.set_torch_settings()
    v.print_progress(f"{kind}: the reference of commit {record['code']['commit']}")
    return output, record, code


@contextlib.contextmanager
def loaded_port(
    output: Path, record: Mapping[str, Any], tiny: bool
) -> Generator[tuple[DiffusionLanguageModel, dict[str, Any]], None, None]:
    """The port, loaded and placed as the reference's model, and a record of
    its placement.

    Raises:
        SystemExit: If the checkpoint, the implementations or the placement
            are not the reference's.
    """
    placed = ref.devices(tiny)
    check_against_reference(record, placed, tiny)
    with ref.source(output, tiny) as (name, revision):
        if tiny:
            found = v.file_sha256(Path(name) / "model.safetensors")
            if found != record["weights"]["model.safetensors"]["sha256"]:
                raise SystemExit("the tiny checkpoint is not the reference's")
        else:
            v.check_weights(lambda f: ref.checkpoint_file(name, revision, f))
        expected = record["implementation"]
        v.print_progress("loading the port")
        model, placement = load_port(
            name,
            revision,
            placed,
            record["placement"]["first_device_layers"],
            expected["experts"],
        )
        found_implementation = ref.implementation(
            network(model).config.get_text_config(decoder=True)
        )
        if found_implementation != expected:
            raise SystemExit(
                f"the port's implementations {found_implementation} are not the "
                f"reference's {expected}"
            )
        mapped = ref.loaded_map(model, placement)
        differences = v.placement_differences(mapped, record["placement"]["device_map"])
        if differences:
            raise SystemExit(
                f"the placement differs from the reference's: {differences}"
            )
        origin = model.checkpoint_origin
        yield (
            model,
            {
                "device_map": mapped,
                "dispatched": hasattr(model, "hf_device_map"),
                "implementation": found_implementation,
                "checkpoint_origin": None
                if origin is None
                else {
                    "format": origin.format,
                    "preset": origin.preset,
                    "verified": origin.verified,
                },
            },
        )


def _common(
    record: Mapping[str, Any],
    code: Mapping[str, Any],
    placement: Mapping[str, Any],
    tiny: bool,
    kind: str,
    reference: Path,
) -> dict[str, Any]:
    return {
        "schema": v.SCHEMA,
        "kind": kind,
        "mode": record["mode"],
        "code": dict(code),
        "environment": v.environment(ref.devices(tiny)),
        "torch_settings": v.torch_settings(),
        "placement": dict(placement),
        "reference": {
            "sha256": v.file_sha256(reference / "reference.json"),
            "commit": record["code"]["commit"],
            "tensors": {case["name"]: case["tensors"] for case in record["logits"]},
        },
    }


def calibrate(args: argparse.Namespace) -> Path:
    """The ``calibrate`` command: the calibration set only."""
    output, record, code = _prepare(args, "calibrate")
    cases = [case for case in record["logits"] if case["set"] == "calibration"]
    items: list[dict[str, Any]] = []
    with loaded_port(output, record, args.tiny) as (model, placement):
        for case in cases:
            v.print_progress(f"calibration {case['name']} (P = {case['clean_length']})")
            items += compare_case(
                model, case, record, args.reference / "tensors", None, False
            )
        probes = port_determinism(model, record, "calibration")
    result = {
        **_common(record, code, placement, args.tiny, "calibration", args.reference),
        "tensors": items,
        "determinism": probes,
    }
    v.check_result(result)
    path = output / "calibration.json"
    v.write_json(path, result)
    v.write_json(output / "criterion-template.json", v.criterion_template(result))
    v.print_progress("wrote", path)
    return path


def compare(args: argparse.Namespace) -> Path:
    """The ``compare`` command: the judged set, under the criterion."""
    if args.criterion is None:
        raise SystemExit("compare needs --criterion, registered before it runs")
    criterion_sha = (
        v.file_sha256(args.criterion)
        if args.tiny
        else v.check_committed(args.criterion)
    )
    criterion_value = json.loads(args.criterion.read_text())
    criterion = v.Criterion.from_json(criterion_value)
    output, record, code = _prepare(args, "compare")
    cases = [case for case in record["logits"] if case["set"] == "judged"]
    items: list[dict[str, Any]] = []
    generation: list[dict[str, Any]] = []
    with loaded_port(output, record, args.tiny) as (model, placement):
        draws = generator_check(input_device(model), int(record["vocab_size"]))
        v.print_progress(f"generator check {draws}")
        for case in cases:
            v.print_progress(f"judged {case['name']} (P = {case['clean_length']})")
            items += compare_case(
                model, case, record, args.reference / "tensors", criterion, True
            )
        for run in record["generation"]:
            v.print_progress(f"generation {run['name']} (P = {len(run['prompt'])})")
            generation += compare_generation(model, run, record)
        probes = port_determinism(model, record, "judged")
    result = {
        **_common(record, code, placement, args.tiny, "comparison", args.reference),
        "criterion": {
            "file": args.criterion.name,
            "sha256": criterion_sha,
            "value": criterion_value,
        },
        "generator_check": draws,
        "sampler_defaults_match_checkpoint": defaults_match(record),
        "determinism": probes,
        "tensors": items,
        "generation": generation,
        "summary": {
            "tensors": v.summary_of(items),
            "generation": v.summary_of(generation),
            "overall": v.summary_of([*items, *generation]),
        },
    }
    v.check_result(result)
    path = output / "comparison.json"
    v.write_json(path, result)
    v.print_progress("summary", json.dumps(result["summary"]))
    v.print_progress("wrote", path)
    return path


def tokenizer_check(args: argparse.Namespace) -> Path:
    """The ``tokenizer`` command: the port's documented tokenizer class
    against ``AutoTokenizer`` (and the processor, when it loads) on the chat
    prompts of the fixed texts."""
    import transformers
    from transformers import AutoProcessor, AutoTokenizer

    output = v.check_output(args.output)
    v.check_offline()
    code = v.check_clean(args.allow_dirty)
    port_class = getattr(transformers, FORMAT.tokenizer_class)
    port = port_class.from_pretrained(v.REPOSITORY, revision=v.REVISION)
    publisher = AutoTokenizer.from_pretrained(v.REPOSITORY, revision=v.REVISION)
    processor: Any = None
    try:
        processor = AutoProcessor.from_pretrained(v.REPOSITORY, revision=v.REVISION)
        processor_record: dict[str, Any] = {
            "loaded": True,
            "class": type(processor).__name__,
        }
    except ImportError as error:
        message = " ".join(str(error).split())
        processor_record = {
            "loaded": False,
            "error": f"{type(error).__name__}: {message}",
        }
    texts = {
        **{f"question:{key}": text for key, text in v.QUESTIONS.items()},
        **{f"passage:{key}": text for key, text in v.PASSAGES.items()},
        "judged passages and the question": " ".join(
            v.PASSAGES[key] for key in v.JUDGED_PASSAGES
        )
        + v.LONG_QUESTION,
    }
    results = []
    for label, text in texts.items():
        messages = [{"role": "user", "content": text}]
        expected = v.HubTokenizer(publisher).chat_ids(text)
        rendered = port.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        entry: dict[str, Any] = {
            "text": label,
            "length": len(expected),
            "chat_template_ids_equal": v.HubTokenizer(port).chat_ids(text) == expected,
            "rendered_text_ids_equal": list(
                port(rendered, add_special_tokens=False)["input_ids"]
            )
            == expected,
            "plain_text_ids_equal": v.HubTokenizer(port).text_ids(text)
            == v.HubTokenizer(publisher).text_ids(text),
        }
        if processor is not None:
            processed = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True
            )["input_ids"]
            entry["processor_ids_equal"] = list(processed) == expected
        results.append(entry)
        v.print_progress(json.dumps(entry))
    result = {
        "schema": v.SCHEMA,
        "kind": "tokenizer",
        "repository": v.REPOSITORY,
        "revision": v.REVISION,
        "code": code,
        "environment": v.environment(["cpu"]),
        "port_class": type(port).__name__,
        "publisher_class": type(publisher).__name__,
        "processor": processor_record,
        "texts": results,
        "all_equal": all(
            value
            for entry in results
            for key, value in entry.items()
            if key.endswith("_equal")
        ),
    }
    path = output / "tokenizer.json"
    v.write_json(path, result)
    v.print_progress("all equal:", result["all_equal"])
    v.print_progress("wrote", path)
    return path


def smoke(args: argparse.Namespace) -> Path:
    """The ``smoke`` command: the whole pipeline on the tiny checkpoint."""
    output = v.check_output(args.output)
    reference = output / "reference"
    ref.main(["reference", "--tiny", "--output", str(reference)])
    calibration = output / "calibration"
    main(
        [
            "calibrate",
            "--tiny",
            "--reference",
            str(reference),
            "--output",
            str(calibration),
        ]
    )
    template = json.loads((calibration / "criterion-template.json").read_text())
    criterion = {
        "schema": v.SCHEMA,
        "window_active": {
            kind: {metric: SMOKE_BOUNDS[metric] for metric in metrics}
            for kind, metrics in template["window_active"].items()
        },
    }
    criterion_path = output / "criterion.json"
    v.write_json(criterion_path, criterion)
    comparison = output / "comparison"
    main(
        [
            "compare",
            "--tiny",
            "--reference",
            str(reference),
            "--criterion",
            str(criterion_path),
            "--output",
            str(comparison),
        ]
    )
    path = comparison / "comparison.json"
    verdict = json.loads(path.read_text())["summary"]["overall"]["verdict"]
    if verdict != "pass":
        raise SystemExit(f"the smoke comparison did not pass: {verdict}")
    v.print_progress("smoke: pass")
    return path


def parser() -> argparse.ArgumentParser:
    main_parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = main_parser.add_subparsers(dest="command", required=True)
    for name, run in (("calibrate", calibrate), ("compare", compare)):
        command = commands.add_parser(name)
        command.add_argument("--reference", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--tiny", action="store_true")
        command.add_argument("--allow-dirty", action="store_true")
        if name == "compare":
            command.add_argument("--criterion", type=Path)
        command.set_defaults(run=run)
    tokenizer = commands.add_parser("tokenizer")
    tokenizer.add_argument("--output", type=Path, required=True)
    tokenizer.add_argument("--allow-dirty", action="store_true")
    tokenizer.set_defaults(run=tokenizer_check)
    smoke_command = commands.add_parser("smoke")
    smoke_command.add_argument("--output", type=Path, required=True)
    smoke_command.set_defaults(run=smoke)
    return main_parser


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    run: Callable[[argparse.Namespace], object] = args.run
    run(args)


if __name__ == "__main__":
    main()
