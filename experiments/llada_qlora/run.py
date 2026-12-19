"""QLoRA fine-tuning of LLaDA-8B-Instruct on the 4 x 4 Sudoku of the d1
convention, evaluated as the recorded zero-shot baseline was. The protocol,
the step rule and the success criterion were fixed before the main training
and evaluation; the outcome is summarised in docs/validation/by-use.md.

Run from the repository root, one GPU visible, with bitsandbytes added:

    RUN="uv run --all-extras --with bitsandbytes python experiments/llada_qlora/run.py"
    FILES="--weights <LLaDA-8B-Instruct directory> --d1 <d1 repository directory>"
    CUDA_VISIBLE_DEVICES=<gpu> $RUN probe $FILES
    CUDA_VISIBLE_DEVICES=<gpu> $RUN train $FILES --steps <from the step rule>
    CUDA_VISIBLE_DEVICES=<gpu> $RUN select $FILES
    CUDA_VISIBLE_DEVICES=<gpu> $RUN test $FILES --zero-shot nf4
    CUDA_VISIBLE_DEVICES=<gpu> $RUN test $FILES --zero-shot bf16
    CUDA_VISIBLE_DEVICES=<gpu> $RUN test $FILES
    CUDA_VISIBLE_DEVICES="" $RUN overlap --d1 <d1 repository directory>
    CUDA_VISIBLE_DEVICES="" $RUN summarize

The weights and the d1 files are local copies; nothing is downloaded. The
adapters, the reference outputs of the reload check and the logs go to the
git-ignored outputs/llada_qlora/, the records (strict JSON, local paths
replaced by names) to outputs/llada_qlora/records/. The zero-shot record
that summarize compares with is read from model_comparison.py's default
output directory (the baseline in config.json).
"""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
OUT = ROOT / "outputs" / "llada_qlora"
RECORDS = OUT / "records"


# --- records -----------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _environment() -> dict[str, Any]:
    from dlmkit.evaluation._runner import environment

    info: dict[str, Any] = dict(environment())
    # bitsandbytes is not a dependency of the project environment.
    import bitsandbytes  # ty: ignore[import-not-found]
    import peft

    info["bitsandbytes"] = bitsandbytes.__version__
    info["peft"] = peft.__version__
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["cuda"] = torch.version.cuda
    return info


def _redact(value: Any, names: dict[str, Path]) -> Any:
    """``value`` with every local path of ``names`` replaced by ``<name>``
    and the home directory by ``~``."""
    if isinstance(value, dict):
        return {k: _redact(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, names) for v in value]
    if isinstance(value, str):
        for name, path in sorted(names.items(), key=lambda kv: -len(str(kv[1]))):
            for form in {str(path), str(path.resolve())}:
                value = value.replace(form, f"<{name}>")
        for form in {str(OUT), str(ROOT)}:
            value = value.replace(
                form, "<repository>" if form == str(ROOT) else "<outputs>"
            )
        return value.replace(str(Path.home()), "~")
    return value


def _write(path: Path, value: Any, names: dict[str, Path]) -> None:
    """Write strict JSON (no NaN or infinity; ``None`` for what is missing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_redact(value, names), indent=1, allow_nan=False) + "\n")


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


# --- data --------------------------------------------------------------------------


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _check_data(d1: Path) -> None:
    data = CONFIG["data"]
    for key in ("pool", "test"):
        found = _sha256_file(d1 / data[key])
        if found != data[f"{key}_sha256"]:
            raise SystemExit(f"{data[key]} has SHA-256 {found}, not the pinned one")


def test_rows(d1: Path) -> list[dict[str, str]]:
    """The 256 puzzles of d1's evaluation, as the baseline chose them:
    ``numpy.random.RandomState(42).choice(500, 256, replace=False)`` over
    the rows of the test file, in that order."""
    import numpy as np

    rows = _rows(d1 / CONFIG["data"]["test"])
    chosen = np.random.RandomState(42).choice(len(rows), 256, replace=False)
    return [rows[int(i)] for i in chosen]


def splits(d1: Path) -> dict[str, Any]:
    """The held-out sets and the training stream.

    Every puzzle of the test file (all 500, a superset of the 256 evaluated)
    is removed from the pool; the rest is permuted with a generator seeded
    with ``split_seed``. The first ``validation_puzzles`` rows of the
    permutation are the validation puzzles (checkpoint selection), the next
    ``probe_puzzles`` the timing probe's data, and the rest, in order, the
    training stream."""
    data = CONFIG["data"]
    test_puzzles = {row["Puzzle"] for row in _rows(d1 / data["test"])}
    pool = [
        row for row in _rows(d1 / data["pool"]) if row["Puzzle"] not in test_puzzles
    ]
    order = torch.randperm(
        len(pool), generator=torch.Generator().manual_seed(data["split_seed"])
    ).tolist()
    permuted = [pool[i] for i in order]
    v, p = data["validation_puzzles"], data["probe_puzzles"]
    return {
        "test_puzzles": test_puzzles,
        "validation": permuted[:v],
        "probe": permuted[v : v + p],
        "stream": permuted[v + p :],
        "pool_after_exclusion": len(pool),
    }


def training_rows(
    rows: list[dict[str, str]], count: int, held_out: set[str]
) -> list[dict[str, str]]:
    """The first ``count`` rows of ``rows`` whose puzzle is not in
    ``held_out``, looked for among the first ``count + len(held_out)``
    rows (the rows :func:`training_examples` turns into examples)."""
    window = rows[: count + len(held_out)]
    return [r for r in window if r["Puzzle"] not in held_out][:count]


def training_examples(
    rows: list[dict[str, str]],
    count: int,
    held_out: set[str],
    tokenizer: Any,
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """``count`` prompt-completion examples from the first rows of ``rows``
    whose puzzle is not in ``held_out``, through the task's
    ``training_pairs(exclude=...)``. The completion is the task's default
    target, then ``<|eot_id|>``, then EOS up to the response length (LLaDA's
    supervised fine-tuning pads the response with EOS and scores it)."""
    from dlmkit.evaluation import Sudoku4x4Prompted

    length = CONFIG["training"]["response_length"]
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    eos = tokenizer.eos_token_id
    task = Sudoku4x4Prompted.from_rows(
        rows[: count + len(held_out)], tokenizer=tokenizer, gen_length=length
    )
    pairs = task.training_pairs(exclude=held_out)[:count]
    if len(pairs) != count:
        raise SystemExit(f"only {len(pairs)} training pairs, {count} needed")
    examples = []
    for pair in pairs:
        prompt = tokenizer.encode(pair["prompt"], add_special_tokens=False)
        completion = tokenizer.encode(pair["completion"], add_special_tokens=False)
        completion = [*completion, eot]
        if len(completion) > length:
            raise SystemExit("a completion is longer than the response length")
        completion += [eos] * (length - len(completion))
        examples.append({"prompt_ids": prompt, "completion_ids": completion})
    used = [row["Puzzle"] for row in training_rows(rows, count, held_out)]
    assert not set(used) & held_out
    identity = {
        "count": count,
        "puzzles_sha256": _sha256_json(used),
        "prompt_lengths": sorted({len(e["prompt_ids"]) for e in examples}),
        "completion_tokens_before_padding": sorted(
            {
                len(tokenizer.encode(p["completion"], add_special_tokens=False))
                for p in pairs
            }
        ),
        "blanks": {
            str(k): sum(1 for p in used if p.count("0") == k)
            for k in sorted({p.count("0") for p in used})
        },
    }
    return examples, identity


# --- model -------------------------------------------------------------------------


def _tokenizer(weights: Path) -> Any:
    from transformers import PreTrainedTokenizerFast

    # The class that reads LLaDA's tokenizer without the publishers' code.
    return PreTrainedTokenizerFast.from_pretrained(str(weights))


def load_base(weights: Path, *, quantized: bool = True) -> Any:
    """LLaDA-8B-Instruct quantised to 4 bits (the settings of the
    configuration), or in bf16 with ``quantized=False``, on the one visible
    GPU, with the training objective of the protocol."""
    from transformers import BitsAndBytesConfig

    from dlmkit.models import DiffusionLanguageModel
    from dlmkit.objectives import MDLMObjective
    from dlmkit.schedules import UniformTimeSampler

    q = CONFIG["quantization"]
    quantization = BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
    )
    options: dict[str, Any] = (
        {"quantization_config": quantization, "use_kernels": False} if quantized else {}
    )
    # A local copy of the published files, read with the LLaDA preset.
    model = DiffusionLanguageModel.from_pretrained(
        str(weights),
        preset="llada",
        dtype=torch.bfloat16,
        device_map={"": 0},
        **options,
    )
    t = CONFIG["training"]
    model.swap(
        objective=MDLMObjective(
            UniformTimeSampler(eps=t["time_eps"], low_discrepancy=False),
            normalization=t["normalization"],
        )
    )
    return model.eval()


def add_lora(model: Any) -> Any:
    from peft import LoraConfig, get_peft_model

    if CONFIG["training"]["gradient_checkpointing"]:
        # The network holds the layers; the composed model does not checkpoint.
        model.network.activation_checkpointing_enable()
    # The adapter's initial weights come from torch's default generator.
    torch.manual_seed(CONFIG["training"]["seed"])
    return get_peft_model(model, LoraConfig(**CONFIG["lora"]))


def load_adapter(base: Any, path: Path) -> Any:
    from peft import PeftModel

    return PeftModel.from_pretrained(base, str(path)).eval()


def _sampling_model(model: Any) -> Any:
    """The composed model inside a PEFT wrapper (its layers hold the
    adapter), or the model itself."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _sampler() -> Any:
    from dlmkit.samplers import LLaDASampler

    e = CONFIG["evaluation"]
    return LLaDASampler(
        num_steps=e["num_steps"],
        block_length=e["block_length"],
        temperature=e["temperature"],
    )


def run_task(model: Any, rows: list[dict[str, str]], tokenizer: Any) -> dict[str, Any]:
    """The prompted Sudoku task on ``rows`` with the baseline's settings
    (length 128, 64 steps, blocks of 32, greedy, batches of 32, seed 0 on
    the GPU, left padding with EOS), generated tokens kept."""
    from dlmkit.evaluation import Sudoku4x4Prompted, evaluate

    e = CONFIG["evaluation"]
    task = Sudoku4x4Prompted.from_rows(
        rows, tokenizer=tokenizer, gen_length=e["gen_length"]
    )
    device = torch.device("cuda")
    started = time.time()
    result = evaluate(
        _sampling_model(model),
        task,
        generator=torch.Generator(device=device).manual_seed(e["seed"]),
        sampler=_sampler(),
        batch_size=e["batch_size"],
        keep_tokens=True,
        pad_token_id=int(tokenizer.pad_token_id),
    )
    return {"seconds": time.time() - started, "result": result.to_dict()}


# --- the reload check ----------------------------------------------------------------


@torch.no_grad()
def reference_outputs(
    model: Any, rows: list[dict[str, str]], tokenizer: Any
) -> dict[str, Any]:
    """Outputs that a reloaded adapter must reproduce: the logits of the
    first rows' prompts followed by 128 mask tokens at ``t = 1`` (their
    SHA-256 for every row, and the response positions' values of the first
    ``reload_logit_rows`` rows) and the tokens the sampler generates for the
    first ``reload_puzzles`` puzzles."""
    from dlmkit.evaluation import Sudoku4x4Prompted
    from dlmkit.types import DiffusionState

    e = CONFIG["evaluation"]
    rows = rows[: e["reload_puzzles"]]
    task = Sudoku4x4Prompted.from_rows(
        rows, tokenizer=tokenizer, gen_length=e["gen_length"]
    )
    inner = _sampling_model(model)
    was_training = inner.training
    inner.eval()
    mask = inner.process.mask_token_id
    prompts = [task.prompt_ids(example) for example in task.examples()]
    if len({len(p) for p in prompts}) != 1:
        raise SystemExit("the reload check needs prompts of one length")
    canvas = torch.tensor(
        [p + [mask] * e["gen_length"] for p in prompts], device="cuda"
    )
    state = DiffusionState(x=canvas, t=torch.ones(len(rows), device="cuda"))
    logits = inner.predict(state).logits
    assert logits is not None
    response = logits[: e["reload_logit_rows"], -e["gen_length"] :].float().cpu()
    sha = [
        hashlib.sha256(
            row.contiguous().view(torch.int16).cpu().numpy().tobytes()
        ).hexdigest()
        for row in logits
    ]
    generated = run_task(model, rows, tokenizer)
    inner.train(was_training)
    return {
        "logits_sha256": sha,
        "logits_dtype": str(logits.dtype),
        "response_logits": response,
        "tokens": generated["result"]["tokens"],
        "metrics": generated["result"]["metrics"],
    }


def compare_references(
    found: dict[str, Any], expected: dict[str, Any]
) -> dict[str, Any]:
    """The pre-registered comparison: every generated token equal, and the
    logits bitwise equal (the same SHA-256 for every row); the largest
    absolute difference of the stored response logits is reported too."""
    tokens_equal = found["tokens"] == expected["tokens"]
    sha_equal = found["logits_sha256"] == expected["logits_sha256"]
    diff = (found["response_logits"] - expected["response_logits"]).abs().max().item()
    return {
        "tokens_equal": tokens_equal,
        "logits_bitwise_equal": sha_equal,
        "rows_with_equal_logits": sum(
            a == b
            for a, b in zip(
                found["logits_sha256"], expected["logits_sha256"], strict=True
            )
        ),
        "rows": len(expected["logits_sha256"]),
        "response_logits_max_abs_difference": _finite_or_none(float(diff)),
        "passed": bool(tokens_equal and sha_equal),
    }


# --- training ------------------------------------------------------------------------


def _learning_rate(step: int) -> float:
    t = CONFIG["training"]
    return t["learning_rate"] * min(1.0, (step + 1) / t["warmup_steps"])


@torch.no_grad()
def validation_loss(model: Any, examples: list[dict[str, list[int]]]) -> float:
    """The loss on the validation pairs, averaged over batches and over
    ``validation_loss_draws`` fixed draws of times and masks."""
    from dlmkit.data import DiffusionLanguageModelCollator
    from dlmkit.training import derive_seed

    t = CONFIG["training"]
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    was_training = model.training
    model.eval()
    values = []
    for draw in range(t["validation_loss_draws"]):
        generator = torch.Generator("cuda").manual_seed(
            derive_seed("val", t["seed"], draw)
        )
        for start in range(0, len(examples), t["batch_size"]):
            batch = collate(examples[start : start + t["batch_size"]])
            batch = {k: v.cuda() for k, v in batch.items()}
            values.append(float(model(**batch, generator=generator).loss))
    model.train(was_training)
    return sum(values) / len(values)


def train_loop(
    model: Any,
    examples: list[dict[str, list[int]]],
    steps: int,
    *,
    on_checkpoint: Any = None,
    checkpoints: tuple[int, ...] = (),
) -> list[dict[str, Any]]:
    """AdamW on the adapter's parameters, linear warmup then a constant
    rate, gradient clipping; the objective's random numbers for step ``s``
    from a generator seeded with ``derive_seed("train", seed, s)``. Returns
    every step's loss, gradient norm, rate and time."""
    from dlmkit.data import DiffusionLanguageModelCollator
    from dlmkit.training import derive_seed

    t = CONFIG["training"]
    collate = DiffusionLanguageModelCollator(pad_token_id=0)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=t["learning_rate"],
        betas=tuple(t["betas"]),
        weight_decay=t["weight_decay"],
    )
    model.train()
    log = []
    for step in range(steps):
        began = time.time()
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step)
        batch = collate(examples[step * t["batch_size"] : (step + 1) * t["batch_size"]])
        batch = {k: v.cuda() for k, v in batch.items()}
        generator = torch.Generator("cuda").manual_seed(
            derive_seed("train", t["seed"], step)
        )
        loss = model(**batch, generator=generator).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, t["max_grad_norm"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        value = float(loss.detach())
        torch.cuda.synchronize()
        log.append(
            {
                "step": step + 1,
                "loss": _finite_or_none(value),
                "loss_finite": math.isfinite(value),
                "grad_norm": _finite_or_none(float(norm)),
                "learning_rate": _learning_rate(step),
                "seconds": time.time() - began,
            }
        )
        if step + 1 in checkpoints and on_checkpoint is not None:
            on_checkpoint(step + 1, log)
    return log


def step_rule(seconds_per_step: float) -> int:
    """The pre-registered number of steps: the largest multiple of the
    number of checkpoints whose training time at the probe's measured speed
    is within ``budget_fraction`` of one run's time."""
    t = CONFIG["training"]
    steps = int(t["budget_fraction"] * t["run_seconds"] / seconds_per_step)
    return steps - steps % t["checkpoints"]


# --- commands ------------------------------------------------------------------------


def _names(args: argparse.Namespace) -> dict[str, Path]:
    names = {}
    if getattr(args, "weights", None):
        names[CONFIG["model"]["name"]] = args.weights
    if getattr(args, "d1", None):
        names["d1"] = args.d1
    return names


def probe(args: argparse.Namespace) -> None:
    """Measure the speed of training and generation, and try the reload
    check, on the probe's puzzles (none of them is a training, validation
    or test puzzle); the adapter is discarded."""
    _check_data(args.d1)
    started = time.time()
    data = splits(args.d1)
    tokenizer = _tokenizer(args.weights)
    held_out = data["test_puzzles"] | {r["Puzzle"] for r in data["validation"]}
    steps = args.steps
    examples, identity = training_examples(
        data["probe"], steps * CONFIG["training"]["batch_size"], held_out, tokenizer
    )
    load_began = time.time()
    model = add_lora(load_base(args.weights))
    load_seconds = time.time() - load_began
    torch.cuda.reset_peak_memory_stats()
    log = train_loop(model, examples, steps)
    peak = torch.cuda.max_memory_allocated() / 2**30
    timed = [entry["seconds"] for entry in log[2:]]
    seconds_per_step = sum(timed) / len(timed)
    reference = reference_outputs(model, data["probe"], tokenizer)
    adapter = OUT / "probe-adapter"
    model.save_pretrained(str(adapter))
    del model
    torch.cuda.empty_cache()
    fresh = load_adapter(load_base(args.weights), adapter)
    found = reference_outputs(fresh, data["probe"], tokenizer)
    generation = run_task(fresh, data["probe"][:32], tokenizer)
    record = {
        "command": "probe",
        "environment": _environment(),
        "data": identity,
        "steps": steps,
        "per_step": log,
        "load_seconds": load_seconds,
        "seconds_per_step_after_two": seconds_per_step,
        "peak_memory_gib": peak,
        "steps_from_rule": step_rule(seconds_per_step),
        "generation_seconds_for_32_puzzles": generation["seconds"],
        "reload_check": compare_references(found, reference),
        "seconds": time.time() - started,
    }
    _write(RECORDS / "probe.json", record, _names(args))
    print(
        json.dumps(
            {k: v for k, v in record.items() if k not in ("per_step", "environment")},
            indent=1,
        )
    )


def train(args: argparse.Namespace) -> None:
    _check_data(args.d1)
    started = time.time()
    t = CONFIG["training"]
    data = splits(args.d1)
    tokenizer = _tokenizer(args.weights)
    held_out = data["test_puzzles"] | {r["Puzzle"] for r in data["validation"]}
    examples, identity = training_examples(
        data["stream"], args.steps * t["batch_size"], held_out, tokenizer
    )
    validation, _ = training_examples(
        data["validation"], len(data["validation"]), set(), tokenizer
    )
    model = add_lora(load_base(args.weights))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    checkpoints = tuple(
        args.steps * (k + 1) // t["checkpoints"] for k in range(t["checkpoints"])
    )
    saved: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "command": "train",
        "environment": _environment(),
        "config": CONFIG,
        "steps": args.steps,
        "data": {
            **identity,
            "pool_after_exclusion": data["pool_after_exclusion"],
            "validation_puzzles_sha256": _sha256_json(
                [r["Puzzle"] for r in data["validation"]]
            ),
            "excluded_test_puzzles": len(data["test_puzzles"]),
        },
        "trainable_parameters": trainable,
        "load_seconds": time.time() - started,
        "checkpoints": saved,
    }

    def on_checkpoint(step: int, log: list[dict[str, Any]]) -> None:
        began = time.time()
        adapter = OUT / f"adapter-step{step}"
        model.save_pretrained(str(adapter))
        reference = reference_outputs(model, data["validation"], tokenizer)
        torch.save(reference, OUT / f"reference-step{step}.pt")
        saved.append(
            {
                "step": step,
                "adapter": f"<outputs>/adapter-step{step}",
                "validation_loss": _finite_or_none(validation_loss(model, validation)),
                "reference_metrics": reference["metrics"],
                "seconds": time.time() - began,
            }
        )
        record["per_step"] = log
        _write(RECORDS / "train.json", record, _names(args))

    torch.cuda.reset_peak_memory_stats()
    log = train_loop(
        model,
        examples,
        args.steps,
        on_checkpoint=on_checkpoint,
        checkpoints=checkpoints,
    )
    record["per_step"] = log
    record["all_losses_finite"] = all(entry["loss_finite"] for entry in log)
    record["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    record["seconds"] = time.time() - started
    _write(RECORDS / "train.json", record, _names(args))
    print(
        json.dumps(
            {"steps": args.steps, "seconds": record["seconds"], "checkpoints": saved},
            indent=1,
        )
    )


def select(args: argparse.Namespace) -> None:
    """Every checkpoint's adapter in a freshly loaded base: the reload check
    against the training process's reference outputs, then the validation
    puzzles; the checkpoint with the highest validation ``cell_accuracy``
    is chosen (on a tie, the later one)."""
    _check_data(args.d1)
    started = time.time()
    data = splits(args.d1)
    tokenizer = _tokenizer(args.weights)
    trained = json.loads((RECORDS / "train.json").read_text())
    base = load_base(args.weights)
    entries = []
    for checkpoint in trained["checkpoints"]:
        step = checkpoint["step"]
        model = load_adapter(base, OUT / f"adapter-step{step}")
        expected = torch.load(OUT / f"reference-step{step}.pt")
        check = compare_references(
            reference_outputs(model, data["validation"], tokenizer), expected
        )
        run = run_task(model, data["validation"], tokenizer)
        entries.append({"step": step, "reload_check": check, **run})
        print(
            json.dumps(
                {"step": step, "reload": check["passed"], **run["result"]["metrics"]}
            )
        )
        base = model.unload()
    best = max(
        entries, key=lambda e: (e["result"]["metrics"]["cell_accuracy"], e["step"])
    )
    record = {
        "command": "select",
        "environment": _environment(),
        "rule": "highest validation cell_accuracy; on a tie, the later step",
        "checkpoints": entries,
        "chosen_step": best["step"],
        "seconds": time.time() - started,
    }
    _write(RECORDS / "select.json", record, _names(args))


def test(args: argparse.Namespace) -> None:
    """The 256 test puzzles with the baseline's settings: the chosen adapter
    in a freshly loaded quantised base (after the reload check); with
    ``--zero-shot nf4`` the quantised base alone (the value before
    fine-tuning), with ``--zero-shot bf16`` the unquantised model (the
    recorded zero-shot setting, re-run on this hardware)."""
    _check_data(args.d1)
    started = time.time()
    data = splits(args.d1)
    tokenizer = _tokenizer(args.weights)
    model = load_base(args.weights, quantized=args.zero_shot != "bf16")
    record: dict[str, Any] = {
        "command": "test",
        "model": "zero-shot " + args.zero_shot if args.zero_shot else "fine-tuned",
        "environment": _environment(),
    }
    name = f"test-zero-shot-{args.zero_shot}.json"
    if not args.zero_shot:
        step = json.loads((RECORDS / "select.json").read_text())["chosen_step"]
        model = load_adapter(model, OUT / f"adapter-step{step}")
        expected = torch.load(OUT / f"reference-step{step}.pt")
        record["step"] = step
        record["reload_check"] = compare_references(
            reference_outputs(model, data["validation"], tokenizer), expected
        )
        name = "test.json"
    record["load_seconds"] = time.time() - started
    rows = test_rows(args.d1)
    record["data"] = {
        "source": "{source}/blob/{commit}/{test}".format(**CONFIG["data"]),
        "sha256": CONFIG["data"]["test_sha256"],
        "selection": test_rows.__doc__,
        "puzzles_sha256": _sha256_json([r["Puzzle"] for r in rows]),
    }
    record.update(run_task(model, rows, tokenizer))
    record["total_seconds"] = time.time() - started
    _write(RECORDS / name, record, _names(args))
    print(
        json.dumps(
            {"metrics": record["result"]["metrics"], "seconds": record["seconds"]}
        )
    )


def examples_sha256(result: dict[str, Any]) -> str:
    """The SHA-256 of an evaluation's ordered examples (puzzle, solution,
    question and index of each), as the evaluation record holds it."""
    return result["conditions"]["task"]["data"]["examples_sha256"]


def paired_difference(
    after_result: dict[str, Any], before_result: dict[str, Any]
) -> dict[str, Any]:
    """The difference of the pooled ``cell_accuracy`` (correct empty cells
    over empty cells) of two evaluation results on the same puzzles in the
    same order, and its standard error with the puzzle as the unit: with
    ``d_i`` the difference of puzzle ``i``'s correct cells, ``e_i`` its
    empty cells and ``D = sum d_i / sum e_i``,
    ``SE = sqrt(n / (n - 1) * sum (d_i - D e_i)^2) / sum e_i`` (the
    linearised standard error of a ratio of sums).

    Raises:
        ValueError: If the two results' ordered examples differ (their
            ``examples_sha256``), or their per-example rows do not match.
    """
    identity = examples_sha256(after_result)
    if identity != examples_sha256(before_result):
        raise ValueError("the records' ordered examples differ")
    after, before = after_result["per_example"], before_result["per_example"]
    if len(after) != len(before):
        raise ValueError("the records have different numbers of puzzles")
    empty = [a["empty_cells"] for a in after]
    if empty != [b["empty_cells"] for b in before]:
        raise ValueError("the records' puzzles differ")
    d = [
        a["correct_cells"] - b["correct_cells"]
        for a, b in zip(after, before, strict=True)
    ]
    total = sum(empty)
    diff = sum(d) / total
    n = len(d)
    se = math.sqrt(
        n / (n - 1) * sum((di - diff * e) ** 2 for di, e in zip(d, empty, strict=True))
    )
    return {
        "difference": diff,
        "standard_error": se / total,
        "puzzles": n,
        "examples_sha256": identity,
    }


def ratio_standard_error(rows: list[dict[str, float]]) -> float:
    """The puzzle-level standard error of one record's pooled
    ``cell_accuracy`` (the same linearisation)."""
    c = [r["correct_cells"] for r in rows]
    e = [r["empty_cells"] for r in rows]
    ratio = sum(c) / sum(e)
    n = len(rows)
    return math.sqrt(
        n / (n - 1) * sum((ci - ratio * ei) ** 2 for ci, ei in zip(c, e, strict=True))
    ) / sum(e)


def overlap(args: argparse.Namespace) -> None:
    """Solution boards shared between the training stream and the held-out
    puzzles (CPU only). A 4 x 4 Sudoku has 288 solution boards, and the
    split excludes puzzle strings, not boards: this counts the distinct
    boards of the training examples actually used, the test and validation
    puzzles whose board occurs as a training solution, and the scores
    before and after fine-tuning split by that."""
    _check_data(args.d1)
    trained = json.loads((RECORDS / "train.json").read_text())
    data = splits(args.d1)
    held_out = data["test_puzzles"] | {r["Puzzle"] for r in data["validation"]}
    rows = training_rows(data["stream"], trained["data"]["count"], held_out)
    found = _sha256_json([r["Puzzle"] for r in rows])
    if found != trained["data"]["puzzles_sha256"]:
        raise SystemExit("the reconstructed training puzzles differ from the record")
    boards: dict[str, int] = {}
    for row in rows:
        boards[row["Solution"]] = boards.get(row["Solution"], 0) + 1
    tests = test_rows(args.d1)
    record: dict[str, Any] = {
        "command": "overlap",
        "training_examples": len(rows),
        "training_puzzles_sha256": found,
        "distinct_training_boards": len(boards),
        "possible_boards": 288,
        "least_frequent_training_board_count": min(boards.values()),
        "most_frequent_training_board_count": max(boards.values()),
        "test_puzzles": len(tests),
        "test_puzzles_with_board_in_training": sum(
            r["Solution"] in boards for r in tests
        ),
        "distinct_test_boards": len({r["Solution"] for r in tests}),
        "validation_puzzles": len(data["validation"]),
        "validation_puzzles_with_board_in_training": sum(
            r["Solution"] in boards for r in data["validation"]
        ),
    }
    for name in ("test", "test-zero-shot-nf4"):
        result = json.loads((RECORDS / f"{name}.json").read_text())["result"]
        if len(result["per_example"]) != len(tests):
            raise SystemExit(f"{name}.json has another number of puzzles")
        groups: dict[str, list[dict[str, float]]] = {"seen": [], "unseen": []}
        for row, example in zip(tests, result["per_example"], strict=True):
            groups["seen" if row["Solution"] in boards else "unseen"].append(example)
        record[f"{name}_by_board"] = {
            group: {
                "puzzles": len(items),
                "cell_accuracy": (
                    sum(i["correct_cells"] for i in items)
                    / sum(i["empty_cells"] for i in items)
                    if items
                    else None
                ),
                "solved": sum(i["solved"] for i in items) / len(items)
                if items
                else None,
            }
            for group, items in groups.items()
        }
    _write(RECORDS / "overlap.json", record, _names(args))
    print(json.dumps(record, indent=1))


def summarize(args: argparse.Namespace) -> None:
    """The pre-registered criterion: the fine-tuned model against the
    quantised base's zero-shot value on the same hardware, puzzle by
    puzzle; and, for reference, the bf16 zero-shot re-run against the
    recorded zero-shot value."""
    recorded = json.loads((ROOT / CONFIG["baseline"]["record"]).read_text())
    (recorded_run,) = [
        r for r in recorded["runs"] if r["task"] == "sudoku_4x4_prompted"
    ]
    trained = json.loads((RECORDS / "train.json").read_text())
    tested = json.loads((RECORDS / "test.json").read_text())
    before = json.loads((RECORDS / "test-zero-shot-nf4.json").read_text())
    after_rows = tested["result"]["per_example"]
    before_rows = before["result"]["per_example"]
    paired = paired_difference(tested["result"], before["result"])
    threshold = 3 * paired["standard_error"]
    after_accuracy = tested["result"]["metrics"]["cell_accuracy"]
    summary: dict[str, Any] = {
        "before": "zero-shot, 4-bit NF4 base, this hardware",
        "before_metrics": before["result"]["metrics"],
        "before_standard_error": ratio_standard_error(before_rows),
        "fine_tuned_metrics": tested["result"]["metrics"],
        "fine_tuned_standard_error": ratio_standard_error(after_rows),
        "paired": paired,
        "criterion": "difference > 3 x paired standard error",
        "threshold": threshold,
        "hit": paired["difference"] > threshold,
        "chance_level_check": {
            "rule": "fine-tuned cell_accuracy - 0.25 > 3 x its standard error",
            "margin": after_accuracy - 0.25,
            "threshold": 3 * ratio_standard_error(after_rows),
            "hit": after_accuracy - 0.25 > 3 * ratio_standard_error(after_rows),
        },
        "reload_check": tested["reload_check"],
        "chosen_step": tested["step"],
        "all_training_losses_finite": trained["all_losses_finite"],
        "training_steps_recorded": len(trained["per_step"]),
        "recorded_zero_shot_cell_accuracy": recorded_run["result"]["metrics"][
            "cell_accuracy"
        ],
        "nf4_zero_shot_vs_recorded": paired_difference(
            before["result"], recorded_run["result"]
        ),
    }
    bf16_path = RECORDS / "test-zero-shot-bf16.json"
    if bf16_path.exists():
        bf16 = json.loads(bf16_path.read_text())
        summary["bf16_zero_shot_metrics"] = bf16["result"]["metrics"]
        summary["bf16_zero_shot_vs_recorded"] = paired_difference(
            bf16["result"], recorded_run["result"]
        )
        summary["nf4_zero_shot_vs_bf16_zero_shot"] = paired_difference(
            before["result"], bf16["result"]
        )
    _write(RECORDS / "summary.json", summary, {})
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("probe", "train", "select", "test", "overlap"):
        sub = commands.add_parser(name)
        sub.add_argument("--weights", type=Path, required=name != "overlap")
        sub.add_argument("--d1", type=Path, required=True)
        if name == "probe":
            sub.add_argument("--steps", type=int, default=12)
        if name == "train":
            sub.add_argument("--steps", type=int, required=True)
        if name == "test":
            sub.add_argument("--zero-shot", choices=("nf4", "bf16"), default=None)
    commands.add_parser("summarize")
    args = parser.parse_args()
    for key in ("weights", "d1"):
        if getattr(args, key, None) is not None:
            setattr(args, key, getattr(args, key).expanduser())
    OUT.mkdir(parents=True, exist_ok=True)
    # As in the recorded zero-shot evaluation.
    torch.backends.cuda.matmul.allow_tf32 = False
    {
        "probe": probe,
        "train": train,
        "select": select,
        "test": test,
        "overlap": overlap,
        "summarize": summarize,
    }[args.command](args)


if __name__ == "__main__":
    main()
