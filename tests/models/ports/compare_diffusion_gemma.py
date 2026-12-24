"""Compare DLMKit's DiffusionGemma port with the outputs of transformers'
``DiffusionGemmaForBlockDiffusion`` recorded by
``generate_diffusion_gemma_references.py``.

Not run by the test suite. It runs in this repository's environment, from
the repository root, after the reference, on the same visible GPUs::

    CUDA_VISIBLE_DEVICES=<two devices> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_diffusion_gemma.py compare \\
        --reference outputs/diffusion-gemma/reference \\
        --output outputs/diffusion-gemma/comparison

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_diffusion_gemma.py tokenizer \\
        --output outputs/diffusion-gemma/tokenizer

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_diffusion_gemma.py smoke \\
        --output outputs/diffusion-gemma/smoke

``compare`` loads the port through ``DiffusionLanguageModel.from_pretrained``
(the published format, the pinned revision, the local Hub cache) in
bfloat16, placed by transformers' ``device_map`` exactly as the reference
placed the publisher's model (the same rule, the same layers per device; the
translated maps must agree). The experts implementation is asked for as the
reference asked for it: nothing when the reference ran transformers' default
(what a user gets), and otherwise the same value through ``{"network":
...}``; the implementations the port's text layers then run, read from their
modules, must be the reference's. Before loading it refuses to go on unless:
``HF_HUB_OFFLINE=1``; the working tree is clean under the code paths and that
code is the reference's (``--allow-dirty`` skips both and records it); the
pinned safetensors files; the reference's library versions, GPU models and
number of devices; and a new or empty output directory that git does not
track.

For each logits case the port computes every call of the reference through
``model.predict`` in two forms: ``cached`` (the network's own cache,
``new_cache()``: the first call commits the clean prefix, the second call of
``second`` writes the first canvas after it, as transformers' calls do) and
``uncached`` (each state computed whole, its clean prefix written in one
encoder call). The states are the network's one accepted form: the clean
prefix at the time 0, causal per token, then the canvas at a positive time,
attending to every position, with ``self_condition`` as
``DiffusionGemmaSampler`` passes it (all ``-inf`` where there is no
estimate). Each output is compared with the reference's (``compare_tensors``
on the saved tensor, recomputed to float32 on the output layer's device and
checked against the recorded SHA-256; ``compare_summaries``, bitwise by the
SHA-256, where only the summary was kept) and judged by bitwise equality when
the form makes the publisher's computation (``same_computation``: the cached
form always; the uncached form when the publisher wrote the clean prefix in
one encoder call, every call but ``second``), inside the window and beyond
it; the other outputs are observations. A saved tensor that does not
reconstruct its SHA-256 fails. The difference metrics are recorded for every
output.

Memory. The calls are made one at a time: each call's logits are copied to
the CPU, cut into the compared outputs, and freed on the device before the
next call; the metrics are computed on the CPU, a few positions at a time.
Without an estimate, ``self_condition`` is one ``-inf`` expanded to its
shape. The records hold the largest memory allocated on each device
(``torch.cuda.max_memory_allocated``) per case, per generation run and over
the run.

For each generation case, ``DiffusionGemmaSampler`` with the checkpoint's
generation configuration (the end-of-sequence rule disabled for runs of
several canvases, as in the reference), a ``torch.Generator`` on the first
device seeded with the run's seed, cached and uncached: the tokens against
the routine's, the first differing position, the number of calls, and the
first decoder call whose last hidden state differs. The cached form is
judged by token equality and the number of calls, inside the window and
beyond it; the uncached form, which writes the whole clean prefix in one
encoder call at every step, is judged for one-canvas runs (the routine also
writes its prompt in one call) and an observation for runs of several
canvases. Before them, a check that a generator seeded as the global one
gives the same ``randint`` and ``multinomial`` draws on the first device.

``tokenizer`` (CPU, no weights) compares the port's documented tokenizer path
(the format's ``tokenizer_class`` from the pinned revision) with transformers'
``AutoTokenizer`` on the chat prompts of every fixed text, and records whether
the publisher's processor (the model card's path) can be loaded here.

``smoke`` runs reference and compare with ``--tiny`` (the CPU, a tiny random
checkpoint in the publisher's layout, lengths scaled to its window, several
cases beyond it), each in its own process, under ``--output``, and fails
unless the comparison passes.

Every command writes only under ``--output``: ``comparison.json`` or
``tokenizer.json``. The records hold no host name, path or timing.
"""

import argparse
import contextlib
import json
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor
from transformers import DynamicCache

from dlmkit._methods.method import BoundMethod
from dlmkit.models import (
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    diffusion_gemma_config,
)
from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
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

# The composed port, or transformers' model in DLMKit's wrapper, bound to the
# method (``plain_gate_diffusion_gemma.py``).
Model = DiffusionLanguageModel | BoundMethod
Network = DiffusionGemmaModel | DiffusionGemmaWrapper

# --- loading ------------------------------------------------------------------


def load_port(
    name: str,
    revision: str | None,
    placed: Sequence[Any],
    first_layers: int,
    experts: str | None,
) -> tuple[DiffusionLanguageModel, dict[str, str]]:
    """The port through the published format in bfloat16 over ``placed``,
    asking for the experts implementation ``experts`` (``None``: the default),
    and its placement by device label (checked tensor by tensor after
    loading)."""
    raw = json.loads(ref.checkpoint_file(name, revision, "config.json").read_text())
    with torch.device("meta"):
        skeleton = DiffusionLanguageModel(
            diffusion_gemma_config(network=diffusion_gemma_config_from_published(raw))
        )
        skeleton.tie_weights()
    labels = v.device_labels(len(placed))
    placement = v.device_map(skeleton, labels, first_layers)
    missing = v.uncovered(v.tensor_names(skeleton), placement)
    if missing:
        raise SystemExit(f"the device map leaves out {missing[:5]}")
    planned = v.on_devices(placement, labels, placed)
    # None: transformers' default. The composed model passes a choice to the
    # network only as a mapping.
    model = DiffusionLanguageModel.from_pretrained(
        name,
        revision=revision,
        dtype=ref.DTYPE,
        device_map=planned,
        experts_implementation=None if experts is None else {"network": experts},
    )
    v.check_placed(model, planned)
    return model.eval(), placement


def network(model: Model) -> Network:
    found = model.network
    if not isinstance(found, Network):
        raise SystemExit(f"the checkpoint was read as {type(found).__name__}")
    return found


def input_device(model: Model) -> torch.device:
    return network(model).decoder.embed_tokens.weight.device


def output_device(model: Model) -> torch.device:
    return network(model).lm_head.weight.device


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
    rows for none), as ``DiffusionGemmaSampler`` passes it. Without
    ``estimates`` it is one ``-inf`` expanded to ``[B, L, V]`` (the same
    values, without their memory)."""
    batch, length = tokens.shape
    device = tokens.device
    time = torch.zeros(batch, length, device=device)
    time[:, clean:] = torch.tensor(times, device=device)[:, None]
    none = torch.full((1, 1, 1), float("-inf"), dtype=ref.DTYPE, device=device)
    if estimates is None:
        condition = none.expand(batch, length, vocab)
    else:
        condition = none.expand(batch, length, vocab).clone()
        condition[:, clean:] = estimates
    return DiffusionState(
        x=tokens,
        t=time,
        attention_structure=structure(clean, length, device),
        position_ids=torch.arange(length, device=device)[None],
        self_condition=condition,
    )


def predict_to_cpu(
    model: Model,
    value: DiffusionState,
    cache: DynamicCache | None,
    commit: int,
    parts: Mapping[str, tuple[int, int]],
) -> dict[str, Tensor]:
    """The prediction's logits, cut into ``parts`` (name: ``[start, end)``
    positions of the returned logits), each copied to the CPU before the
    next; the logits on the device are freed before returning. With a
    cache, the call commits up to ``commit``."""
    with torch.no_grad():
        if cache is None:
            prediction = model.predict(value)
        else:
            prediction = model.predict(value, cache=cache, commit_until=commit)
    logits = prediction.logits
    assert logits is not None
    del prediction
    found = {name: logits[:, a:b].cpu() for name, (a, b) in parts.items()}
    del logits
    return found


def port_calls(
    model: Model, case: Mapping[str, Any], form: str, vocab: int
) -> Iterator[dict[str, Tensor]]:
    """The port's outputs of one logits case, one call at a time (named as
    the reference's outputs, on the CPU), in the reference's order."""
    device = input_device(model)
    inputs = case["inputs"]
    prefix = torch.tensor([inputs["prefix"]], device=device)
    clean = prefix.shape[1]
    canvas = {
        key: torch.tensor([ids], device=device) for key, ids in inputs["canvas"].items()
    }
    width = canvas["noise-1.0"].shape[1]
    cached = form == "cached"

    def first_call(
        name: str, tokens: Tensor, times: Sequence[float], estimates: Tensor | None
    ) -> dict[str, Tensor]:
        full = torch.cat([prefix.expand(tokens.shape[0], -1), tokens], dim=1)
        return predict_to_cpu(
            model,
            state(full, clean, times, estimates, vocab),
            network(model).new_cache() if cached else None,
            clean,
            {
                f"{name}.canvas": (clean, clean + width),
                f"{name}.clean": (0, clean),
            },
        )

    yield first_call("noise-1.0", canvas["noise-1.0"], [v.NOISE_HIGH], None)
    yield first_call("noise-0.5", canvas["noise-0.5"], [v.NOISE_MID], None)
    built = [
        v.estimate(seed, width, vocab)
        for seed in v.estimate_seeds(inputs["estimate_seed"])
    ]
    if [v.sha256(estimate) for estimate in built] != inputs["estimate_sha256"]:
        raise SystemExit(f"{case['name']}: the estimates are not the reference's")
    rows = torch.cat([canvas["noise-0.5"], canvas["noise-1.0"]])
    times = [v.NOISE_MID, v.NOISE_HIGH]
    # Every row with an estimate: the network passes the logits without a
    # mask, as generation does.
    estimates = torch.stack(built).to(device)
    found = first_call("estimate-all", rows, times, estimates)
    # Released before yielding: the other form's calls run while this
    # generator waits.
    del estimates
    yield found
    del found
    # The second row without one (all -inf): the network's mixed form.
    first = built[0].to(device)
    estimates = torch.stack([first, torch.full_like(first, float("-inf"))])
    del first, built
    found = first_call("estimate-mixed", rows, times, estimates)
    del estimates
    yield found
    del found

    written, second = canvas["noise-0.1"], canvas["second"]
    cache = network(model).new_cache() if cached else None
    yield predict_to_cpu(
        model,
        state(torch.cat([prefix, written], dim=1), clean, [v.NOISE_LOW], None, vocab),
        cache,
        clean,
        {"second-first.canvas": (clean, clean + width)},
    )
    whole = torch.cat([prefix, written, second], dim=1)
    start = clean if cached else 0
    yield predict_to_cpu(
        model,
        state(whole, clean + width, [v.NOISE_HIGH], None, vocab),
        cache,
        clean + width,
        {
            "second.clean": (clean - start, clean + width - start),
            "second.canvas": (clean + width - start, clean + 2 * width - start),
        },
    )


# --- comparing ----------------------------------------------------------------


def reference_tensor(
    directory: Path, entry: Mapping[str, Any], cap: float, device: torch.device
) -> Tensor | None:
    """The reference's float32 logits of a saved output, on the CPU:
    recomputed from the saved bfloat16 tensor by the soft cap on ``device``
    (the output layer's, as on the reference's side), or read as saved;
    ``None`` when the result does not have the recorded SHA-256."""
    saved = entry["saved"]
    with safe_open(str(directory / saved["file"]), framework="pt") as handle:
        stored = handle.get_tensor(saved["key"])
    if saved["key"].endswith(".raw"):
        stored = v.softcap_to_cpu(stored.to(device), cap)
    if v.sha256(stored) != entry["summary"]["sha256"]:
        return None
    return stored


def compare_case(
    model: Model,
    case: Mapping[str, Any],
    record: Mapping[str, Any],
    tensors: Path,
    memory: v.PeakMemory,
    kept: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """The items of one logits case, both forms, one call at a time (each
    reference tensor recomputed once for both forms); the metrics are
    computed on the CPU. They are added to ``kept``, when given, as they are
    made, so that those before an exception are not lost."""
    items = [] if kept is None else kept
    cap = float(record["softcap"])
    vocab = int(record["vocab_size"])
    device = output_device(model)
    calls = [port_calls(model, case, form, vocab) for form in v.FORMS]
    for found in zip(*calls, strict=True):
        outputs = dict(zip(v.FORMS, found, strict=True))
        for key in outputs[v.FORMS[0]]:
            entry = case["outputs"][key]
            reference = None
            if entry["saved"] is not None:
                reference = reference_tensor(tensors, entry, cap, device)
            for form in v.FORMS:
                port = outputs[form][key]
                if reference is not None:
                    metrics = v.compare_tensors(reference, port)
                else:
                    metrics = v.compare_summaries(entry["summary"], port)
                    if entry["saved"] is not None:
                        metrics["reconstruction_failed"] = True
                item: dict[str, Any] = {
                    "case": case["name"],
                    "call": entry["call"],
                    "output": key,
                    "kind": entry["kind"],
                    "form": form,
                    "clean_length": entry["clean_length"],
                    "window_active": entry["window_active"],
                    "prefix_writes": entry["prefix_writes"],
                    "metrics": metrics,
                    **v.item_verdict(
                        metrics, v.same_computation(form, entry["prefix_writes"])
                    ),
                }
                items.append(item)
                v.print_progress(
                    f"  {case['name']} {form} {key}: bit_equal "
                    f"{metrics.get('bit_equal')} max_abs_diff "
                    f"{metrics.get('max_abs_diff')} {item['verdict']}"
                )
            del reference
        del outputs
    peaks = memory.segment()
    for item in items:
        item["peak_allocated_bytes"] = peaks
    return items


def generator_check(device: torch.device, label: str, vocab: int) -> dict[str, Any]:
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
        "device": label,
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
    model: Model,
    run: Mapping[str, Any],
    record: Mapping[str, Any],
    memory: v.PeakMemory,
    kept: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Both forms of one generation run against the routine's (``kept``: as
    in :func:`compare_case`)."""
    device = input_device(model)
    prompt = torch.tensor([run["prompt"]] * run["batch"], device=device)
    width = len(run["prompt"]) + run["canvases"] * int(record["canvas_length"])
    items = [] if kept is None else kept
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
            run["tokens"],
            tokens,
            run["nfe"],
            out.nfe,
            v.same_computation(form, run["prefix_writes"]),
        )
        item = {
            "case": run["name"],
            "seed": run["seed"],
            "form": form,
            "window_active": run["window_active"],
            "prefix_writes": run["prefix_writes"],
            "nfe": {"reference": run["nfe"], "port": out.nfe},
            "first_differing_decoder_call": v.first_differing_index(
                run["decoder_calls"], hashes
            ),
            "tokens": tokens,
            **judged,
            "peak_allocated_bytes": memory.segment(),
        }
        items.append(item)
        v.print_progress(
            f"  {run['name']} {form}: tokens_equal {judged['tokens_equal']} nfe "
            f"{run['nfe']}/{out.nfe} {item.get('verdict')}"
        )
    return items


def port_determinism(model: Model, record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The cached ``noise-1.0`` call of the first case made twice."""
    case = record["logits"][0]
    vocab = int(record["vocab_size"])
    first = next(port_calls(model, case, "cached", vocab))["noise-1.0.canvas"]
    second = next(port_calls(model, case, "cached", vocab))["noise-1.0.canvas"]
    return [{"case": case["name"], "canvas_repeats": v.bit_equal(first, second)}]


# --- the commands -------------------------------------------------------------


def _load_reference(directory: Path) -> dict[str, Any]:
    """The reference record, refused unless it has this code's schema.

    Raises:
        SystemExit: If there is no record or its schema is another.
    """
    path = directory / "reference.json"
    if not path.is_file():
        raise SystemExit(f"no reference record in {directory}")
    record = json.loads(path.read_text())
    schema = record.get("schema") if isinstance(record, dict) else None
    if schema != v.SCHEMA:
        raise SystemExit(
            f"the reference record has the schema {schema!r}, and this code "
            f"reads the schema {v.SCHEMA}; make the reference again with this code"
        )
    return record


def check_against_reference(
    record: Mapping[str, Any], placed: Sequence[Any], tiny: bool
) -> None:
    """The same mode as the reference, and the same environment
    (:func:`v.check_environment`: library versions, the kinds of the
    devices in order, CUDA and cuDNN).

    Raises:
        SystemExit: Otherwise.
    """
    if record["mode"] != ("tiny" if tiny else "published"):
        raise SystemExit(f"the reference was made in the {record['mode']} mode")
    if "experts_requested" not in record:
        raise SystemExit(
            "the reference does not record the experts implementation asked "
            "for; make the reference again with this code"
        )
    v.check_environment(v.environment(placed), record["environment"])


def _prepare(
    args: argparse.Namespace, kind: str
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    record = _load_reference(args.reference)
    output = v.check_output(args.output)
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
) -> Generator[tuple[DiffusionLanguageModel, dict[str, Any], v.PeakMemory], None, None]:
    """The port, loaded and placed as the reference's model, a record of its
    placement, and the memory peaks measured from before the loading (the
    loading as its first segment, in the placement record).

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
        memory = v.PeakMemory(placed)
        v.print_progress("loading the port")
        model, placement = load_port(
            name,
            revision,
            placed,
            record["placement"]["first_device_layers"],
            record["experts_requested"],
        )
        found_implementation = v.implementation_in_effect(model)
        if found_implementation != expected:
            raise SystemExit(
                f"the port's implementations {found_implementation} are not the "
                f"reference's {expected}"
            )
        differences = v.placement_differences(
            placement, record["placement"]["device_map"]
        )
        if differences:
            raise SystemExit(
                f"the placement differs from the reference's: {differences}"
            )
        labels = v.device_labels(len(placed))
        if placement["network.lm_head"] != labels[0]:
            raise SystemExit("the output layer is not on the first device")
        origin = model.checkpoint_origin
        yield (
            model,
            {
                "first_device_layers": record["placement"]["first_device_layers"],
                "devices": labels,
                "device_map": placement,
                "experts_requested": record["experts_requested"],
                "implementation": found_implementation,
                "loading_peak_allocated_bytes": memory.segment(),
                "checkpoint_origin": None
                if origin is None
                else {
                    "format": origin.format,
                    "preset": origin.preset,
                    "verified": origin.verified,
                },
            },
            memory,
        )


def _common(
    record: Mapping[str, Any],
    code: Mapping[str, Any],
    placement: Mapping[str, Any],
    memory: v.PeakMemory,
    kind: str,
    reference: Path,
) -> dict[str, Any]:
    return {
        "schema": v.SCHEMA,
        "kind": kind,
        "mode": record["mode"],
        "code": dict(code),
        "environment": v.environment(memory.devices),
        "torch_settings": v.torch_settings(),
        "placement": dict(placement),
        "memory": {
            "peak_allocated_bytes": memory.overall,
            "measured": "torch.cuda.max_memory_allocated per device from before "
            "the model is loaded to the end of the run (tensors only, not the "
            "allocator's cache or the CUDA context); the loading's in the "
            "placement record, each case's and generation run's in its items",
        },
        "reference": {
            "sha256": v.file_sha256(reference / "reference.json"),
            "commit": record["code"]["commit"],
            "tensors": {case["name"]: case["tensors"] for case in record["logits"]},
        },
    }


def compare(args: argparse.Namespace) -> Path:
    """The ``compare`` command."""
    output, record, code = _prepare(args, "compare")
    items: list[dict[str, Any]] = []
    generation: list[dict[str, Any]] = []
    with loaded_port(output, record, args.tiny) as (model, placement, memory):
        draws = generator_check(
            input_device(model), placement["devices"][0], int(record["vocab_size"])
        )
        v.print_progress(f"generator check {draws}")
        for case in record["logits"]:
            v.print_progress(f"logits {case['name']} (P = {case['clean_length']})")
            items += compare_case(
                model, case, record, args.reference / "tensors", memory
            )
        for run in record["generation"]:
            v.print_progress(f"generation {run['name']} (P = {len(run['prompt'])})")
            generation += compare_generation(model, run, record, memory)
        probes = port_determinism(model, record)
        memory.segment()
    result = {
        **_common(record, code, placement, memory, "comparison", args.reference),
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
    v.print_progress("peak allocated bytes", json.dumps(memory.overall))
    v.print_progress("wrote", path)
    return path


def compare_tokenizers(
    port: Any, publisher: Any, processor: Any = None
) -> list[dict[str, Any]]:
    """Whether two tokenizers (and a processor, when given) give the same ids
    for the chat prompt, the rendered chat text and the plain text of every
    fixed text."""
    texts = {
        **{f"question:{key}": text for key, text in v.QUESTIONS.items()},
        **{f"passage:{key}": text for key, text in v.PASSAGES.items()},
        "judged passages and the question": " ".join(
            v.PASSAGES[key] for key in v.LONG_PASSAGES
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
    return results


def all_equal(results: Sequence[Mapping[str, Any]]) -> bool:
    return all(
        value
        for entry in results
        for key, value in entry.items()
        if key.endswith("_equal")
    )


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
    results = compare_tokenizers(port, publisher, processor)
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
        "all_equal": all_equal(results),
    }
    path = output / "tokenizer.json"
    v.write_json(path, result)
    v.print_progress("all equal:", result["all_equal"])
    v.print_progress("wrote", path)
    return path


def _stage(script: Path, arguments: Sequence[str]) -> None:
    """One command of the pipeline in its own process, as the published run
    makes them (transformers caches per class, in the process, whether a
    class may choose its experts implementation, so a model built in one
    command could change the defaults of another's).

    Raises:
        SystemExit: If the command fails.
    """
    completed = subprocess.run(
        [sys.executable, str(script), *arguments], check=False, cwd=ROOT
    )
    if completed.returncode != 0:
        raise SystemExit(f"{arguments[0]} failed with {completed.returncode}")


def smoke(args: argparse.Namespace) -> Path:
    """The ``smoke`` command: the whole pipeline on the tiny checkpoint,
    each command in its own process."""
    output = v.check_output(args.output)
    reference = output / "reference"
    _stage(
        ROOT / "tests" / "models" / "ports" / "generate_diffusion_gemma_references.py",
        ["reference", "--tiny", "--output", str(reference)],
    )
    comparison = output / "comparison"
    _stage(
        Path(__file__),
        [
            "compare",
            "--tiny",
            "--reference",
            str(reference),
            "--output",
            str(comparison),
        ],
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
    command = commands.add_parser("compare")
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--tiny", action="store_true")
    command.add_argument("--allow-dirty", action="store_true")
    command.set_defaults(run=compare)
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
