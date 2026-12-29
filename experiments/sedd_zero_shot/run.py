"""A descriptive comparison, without a verdict, of the published SEDD small
absorbing checkpoint (``louaaron/sedd-small``) on the WikiText-103 test split
with the SEDD Small Absorb row of Table 1 of Lou, Meng and Ermon (2024,
arXiv:2310.16834v3), settings fixed in config.json before the runs. Two
numbers are reported with their Monte Carlo errors: the conditioned,
paper-time-normalised truncated estimate of ``ScoreEntropyLikelihoodBound``
(``exp(truncated / 0.999)``; not a bound, not the paper's loss), and an
evaluation-mode, batch-one version of the model's configured training
objective through ``HeldOutBatchOneLoss`` (the same mathematical functional
as the publisher's loss under the idealised sampling law, up to
finite-precision and implementation differences; ``exp`` of it is an
exponentiated, truncated, prior-free objective average, not a perplexity of
the model and not a bound). GPT-2 small's
perplexity on the same rows is described beside the table's GPT-2 value; it
neither verifies nor disproves the rows.

Run from the repository root:

    RUN="uv run python experiments/sedd_zero_shot/run.py"
    CUDA_VISIBLE_DEVICES="" $RUN data --detokenizer wikitext
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan control-gpt2
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan pair-fp32
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan pair-bf16
    CUDA_VISIBLE_DEVICES="" $RUN decide
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan primary
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan objective
    CUDA_VISIBLE_DEVICES="" $RUN summarize

``data`` reads the lines of the WikiText-103 test split, detokenizes each
line, encodes it with GPT-2's tokenizer and appends ``<|endoftext|>``, and
cuts the rows as the publisher's batched preprocessing does in the
``datasets`` release checked here: the lines in ``shards`` contiguous shards,
each shard in batches of ``lines_per_batch`` lines, each batch joined and cut
into rows of ``sequence_length`` tokens without BOS, each batch's remainder
dropped. The registered detokenizer is named in config.json; a row file built
with another one is refused by the registered plans.

``evaluate`` runs ``ScoreEntropyLikelihoodBound`` through ``evaluate`` once
per seed of the plan (one replicate each; one CUDA generator seeded once per
run and advanced across its batches), every position scored, the rows in
order in batches of ``batch_size``; ``objective`` runs ``HeldOutBatchOneLoss``
in float32; ``control-gpt2`` scores the same rows with GPT-2 small. ``fp32``
runs with autocast disabled and TF32 off; ``bf16`` runs inside
``torch.autocast("cuda", dtype=torch.bfloat16)`` with float32 parameters. A
hook on the network records the autocast state inside every call and a hash
of its inputs, so that two runs can be shown to have drawn the same times and
noised tokens. ``primary`` takes its precision from ``decide``; ``--limit``
with ``--precision`` makes a dry run on the first rows, written apart and
never read by ``decide`` or ``summarize`` (unless given ``--dry-run``).

A registered (not dry) plan runs only on the registered rows (count, length,
hash in config.json), the registered checkpoint file, and a clean working
tree; its record holds the commit and the hash of config.json, and
``decide`` and ``summarize`` refuse records that do not share them, that
were made with another config.json than the current one, or (for the SEDD
plans) that name another checkpoint file; ``summarize`` also binds the
precision decision to the registered rows, the configuration, the main run's
commit and precision and the paired records. A plan that raises from loading
its rows on (an interrupt included) is aborted and leaves a failure record
under ``records/failures/`` (never overwritten); a refusal by the
registration checks is not a failure and writes none. A registered plan with
a failure record is refused afterwards, nothing is rerun to obtain a number,
and the summary reports the quantity as unavailable with the cause, even if
a completed record also exists (a failed precision pair makes the main run's
quantity unavailable). A written decision or summary is never regenerated,
and a registered plan with a completed record is refused before anything
runs, without a failure record.
Results are never overwritten. Every record goes to the git-ignored
outputs/sedd_zero_shot/ (``--output`` changes it); local paths are not
written.
"""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

import dlmkit

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
# The SHA-256 of the checkpoint's config.json at the pinned revision, from which
# the network's size is read.
MODEL_CONFIG_SHA256 = "0dd2ade4935414ac3190fcf8e7ac6d38d4451c3ca83030a3410b33401439cfcb"
OUT = ROOT / "outputs" / "sedd_zero_shot"
RECORDS = OUT / "records"
EVALUATION_PLANS = ("control-gpt2", "pair-fp32", "pair-bf16", "primary", "objective")


def _load_detokenizer() -> Callable[[str], str]:
    """``wikitext_detokenize`` of the sibling module (the scripts are run
    from the repository root, not imported as a package)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sedd_zero_shot_detokenize", Path(__file__).with_name("detokenize.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.wikitext_detokenize


DETOKENIZERS: dict[str, Callable[[str], str]] = {
    "wikitext": _load_detokenizer(),
    # Only for dry runs: no detokenization at all.
    "none": lambda line: line,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    """``value`` with every non-finite float written as the string
    ``"nan"``, ``"inf"`` or ``"-inf"`` (as DLMKit's evaluation records write
    them), so that a record with non-finite rows is still valid JSON; finite
    values are unchanged."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_value(v) for v in value]
    return value


def _refuse_existing(path: Path) -> None:
    """Results are never replaced: a repeated run must not overwrite the
    first completed one."""
    if path.exists():
        raise FileExistsError(
            f"{path.name} already exists; results are never overwritten "
            "(move it away to run again, and keep it)"
        )


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _refuse_existing(path)
    text = json.dumps(_json_value(value), indent=1, allow_nan=False) + "\n"
    with path.open("x") as handle:
        handle.write(text)


def _commit() -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    )
    return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}


def _versions() -> dict[str, Any]:
    import importlib.metadata

    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "dlmkit": dlmkit.__version__,
    }
    for name in ("torch", "transformers", "huggingface-hub", "pyarrow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


# --- rows and subsets ---------------------------------------------------------------


# --- registration -------------------------------------------------------------------

CONFIG_SHA256 = hashlib.sha256(
    Path(__file__).with_name("config.json").read_bytes()
).hexdigest()


class RegistrationError(RuntimeError):
    """A registered run, or the records it reads, differ from what
    config.json registers; nothing is computed or written."""


def check_registered_rows(data_record: dict[str, Any], rows: torch.Tensor) -> None:
    """The rows are the registered ones: count, length, hash and detokenizer."""
    registered = CONFIG["registered"]
    found = {
        "rows": int(rows.shape[0]),
        "sequence_length": int(rows.shape[1]),
        "rows_sha256": hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
        "detokenizer": data_record["detokenizer"],
    }
    expected = {
        "rows": registered["rows"],
        "sequence_length": CONFIG["data"]["sequence_length"],
        "rows_sha256": registered["rows_sha256"],
        "detokenizer": CONFIG["data"]["detokenizer"],
    }
    if found != expected:
        raise RegistrationError(f"the rows are not the registered ones: {found}")


def check_clean_commit(code: dict[str, Any]) -> None:
    """A registered run needs a clean working tree, so that the commit in its
    record identifies the code."""
    if code["dirty"] or not code["commit"]:
        raise RegistrationError(
            "a registered plan runs only from a clean working tree at a commit"
        )


SCORING_PLANS = ("pair-fp32", "pair-bf16", "primary", "objective")


def check_consistent(records: dict[str, dict[str, Any]]) -> None:
    """Every record read by decide or summarize comes from the same clean
    commit, the registered rows and the current config.json; every record of
    the SEDD checkpoint (all plans but the GPT-2 control, which loads no
    SEDD checkpoint and is checked for the registered GPT-2 revision instead)
    names the registered checkpoint file."""
    keys = {
        name: {
            "commit": record["code"]["commit"],
            "dirty": record["code"]["dirty"],
            "rows_sha256": record["data"]["rows_sha256"],
            "config_sha256": record["config_sha256"],
        }
        for name, record in records.items()
    }
    first = next(iter(keys.values()))
    mismatched = {name: key for name, key in keys.items() if key != first}
    if mismatched or first["dirty"]:
        raise RegistrationError(f"the records do not belong together: {keys}")
    if first["rows_sha256"] != CONFIG["registered"]["rows_sha256"]:
        raise RegistrationError("the records were not made on the registered rows")
    if first["config_sha256"] != CONFIG_SHA256:
        raise RegistrationError("the records were made with another config.json")
    for name, record in records.items():
        plan = name.removeprefix("dry-")
        if plan in SCORING_PLANS:
            digest = record.get("checkpoint", {}).get("model_sha256")
            if digest != CONFIG["checkpoint"]["model_sha256"]:
                raise RegistrationError(f"{name}: not the registered checkpoint file")
        elif plan == "control-gpt2":
            if record.get("control", {}).get("model") != CONFIG["control_model"]:
                raise RegistrationError(f"{name}: not the registered GPT-2 revision")
        else:
            raise RegistrationError(f"{name}: not a registered plan")


def failure_records(out: Path, plan: str) -> list[Path]:
    """The failure records of a plan, oldest first."""
    folder = out / RECORDS.name / "failures"
    return sorted(folder.glob(f"{plan}-*.json")) if folder.is_dir() else []


def write_failure(out: Path, plan: str, error: BaseException) -> Path:
    """A durable record of a plan that raised: kept beside the records,
    never overwritten; nothing is rerun to obtain the number."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = out / RECORDS.name / "failures" / f"{plan}-{stamp}-{time.time_ns()}.json"
    _write(
        path,
        {
            "plan": plan,
            "exception": type(error).__name__,
            "message": str(error),
            "code": _commit(),
            "config_sha256": CONFIG_SHA256,
            "time_utc": stamp,
        },
    )
    return path


def run_plan(out: Path, plan: str, body: Callable[[], None]) -> None:
    """Run one plan; on any exception, an interrupt included, write the
    failure record and re-raise (the plan is aborted, completed records are
    kept). A refusal by the registration checks (``RegistrationError``) is
    not a plan failure and writes none."""
    try:
        body()
    except RegistrationError:
        raise
    except BaseException as error:
        write_failure(out, plan, error)
        raise


# --- rows ---------------------------------------------------------------------------


def shard_bounds(count: int, shards: int) -> list[tuple[int, int]]:
    """The contiguous shards of ``count`` items: as equal as possible, the
    first ``count % shards`` one item longer."""
    size, extra = divmod(count, shards)
    bounds = []
    start = 0
    for index in range(shards):
        end = start + size + (1 if index < extra else 0)
        bounds.append((start, end))
        start = end
    return bounds


def build_rows(
    lines: Sequence[str],
    encode: Callable[[list[str]], list[list[int]]],
    *,
    eos: int,
    length: int,
    shards: int,
    lines_per_batch: int,
) -> tuple[torch.Tensor, dict[str, int]]:
    """The rows: each line encoded and followed by ``eos``; per batch of
    ``lines_per_batch`` lines within each of ``shards`` contiguous shards,
    the lines joined and cut into rows of ``length`` tokens, the batch's
    remainder dropped."""
    pieces: list[list[int]] = []
    counts = {
        "lines": len(lines),
        "batches": 0,
        "stream_tokens": 0,
        "dropped_tokens": 0,
    }
    for begin, end in shard_bounds(len(lines), shards):
        for start in range(begin, end, lines_per_batch):
            batch = list(lines[start : min(start + lines_per_batch, end)])
            stream = [t for ids in encode(batch) for t in [*ids, eos]]
            keep = len(stream) // length * length
            pieces.extend(stream[i : i + length] for i in range(0, keep, length))
            counts["batches"] += 1
            counts["stream_tokens"] += len(stream)
            counts["dropped_tokens"] += len(stream) - keep
    rows = torch.tensor(pieces, dtype=torch.int32).view(-1, length)
    return rows, {**counts, "rows": int(rows.shape[0])}


def data_command(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    data = CONFIG["data"]
    out = Path(args.output)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for name in ("rows.pt", "rows.json"):
        _refuse_existing(out / "data" / name)
    start = time.time()
    path = Path(
        hf_hub_download(
            data["repository"],
            data["file"],
            repo_type="dataset",
            revision=data["revision"],
        )
    )
    lines = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    detokenize = DETOKENIZERS[args.detokenizer]
    tokenizer = AutoTokenizer.from_pretrained(
        data["tokenizer"], revision=data["tokenizer_revision"]
    )
    assert tokenizer is not None and tokenizer.eos_token_id == data["eos_token_id"]

    def encode(texts: list[str]) -> list[list[int]]:
        return tokenizer([detokenize(t) for t in texts], add_special_tokens=False)[
            "input_ids"
        ]

    rows, counts = build_rows(
        lines,
        encode,
        eos=data["eos_token_id"],
        length=data["sequence_length"],
        shards=data["shards"],
        lines_per_batch=data["lines_per_batch"],
    )
    torch.save(rows, out / "data" / "rows.pt")
    record = {
        "data": data,
        "detokenizer": args.detokenizer,
        "file_sha256": _sha256_file(path),
        **counts,
        "target_tokens": int(rows.numel()),
        "rows_sha256": hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
        "seconds": time.time() - start,
        "code": _commit(),
        "versions": _versions(),
    }
    _write(out / "data" / "rows.json", record)
    print(json.dumps({k: v for k, v in record.items() if k != "data"}))


def subset_indices(total: int, count: int | None, *, seed: int) -> list[int]:
    """``count`` row indices drawn uniformly without replacement from
    ``range(total)`` by a CPU generator seeded with ``seed``, ascending; every
    row for ``None``."""
    if count is None:
        return list(range(total))
    if not 0 < count <= total:
        raise ValueError(f"cannot draw {count} of {total} rows")
    generator = torch.Generator().manual_seed(seed)
    return sorted(torch.randperm(total, generator=generator)[:count].tolist())


def _load_rows(out: Path) -> tuple[torch.Tensor, dict[str, Any]]:
    record = json.loads((out / "data" / "rows.json").read_text())
    rows = torch.load(out / "data" / "rows.pt")
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    assert digest == record["rows_sha256"], "the rows changed"
    return rows, record


# --- evaluation ---------------------------------------------------------------------


def _network(directory: Path) -> Any:
    """The published network, with the rotary frequencies ``10000^(-2j / d)``
    in float32, the expression this experiment's records were computed with:
    ``SEDD`` computes ``1 / 10000^(2j / d)``, which rounds differently, so its
    weights are moved into DLMKit's own DDiT."""
    from dlmkit.models import DDiTConfig, DDiTModel, convert_checkpoint

    published = convert_checkpoint("sedd-small", directory)
    config = published.config
    network = DDiTModel(
        DDiTConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_dim,
            num_layers=config.n_blocks,
            num_heads=config.n_heads,
            cond_dim=config.cond_dim,
            dropout=config.dropout,
            time_conditioning=True,
            rotary_frequencies="negative_power",
        )
    )
    weights = dict(published.named_parameters())
    names = {
        "embedding.weight": "vocab_embed.embedding",
        "head.weight": "output_layer.linear.weight",
        "head.bias": "output_layer.linear.bias",
    }
    network.load_state_dict(
        {
            name: weights.pop(names.get(name, name.removeprefix("backbone.")))
            for name in network.state_dict()
        }
    )
    assert not weights, sorted(weights)
    return network


def _model() -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    from dlmkit.methods import sedd_method
    from dlmkit.processes import MaskedDiffusion
    from dlmkit.schedules import LogLinearInterpolatingSchedule

    entry = CONFIG["checkpoint"]
    path = Path(
        hf_hub_download(entry["repository"], entry["file"], revision=entry["revision"])
    )
    digest = _sha256_file(path)
    assert digest == entry["model_sha256"], "another checkpoint file"
    # The network's size comes from the config.json beside the file just checked.
    hf_hub_download(entry["repository"], "config.json", revision=entry["revision"])
    found = _sha256_file(path.with_name("config.json"))
    if found != MODEL_CONFIG_SHA256:
        raise ValueError(f"another config.json: SHA-256 {found}")
    network = _network(path.parent)
    model = sedd_method(mask_token_id=50257, time_range=None).bind(network).eval()
    process = model.process
    assert isinstance(process, MaskedDiffusion), type(process)
    schedule = process.schedule
    assert isinstance(schedule, LogLinearInterpolatingSchedule), type(schedule)
    one = torch.ones((), dtype=torch.float64)
    checks = {
        "network_time_conditioning": bool(network.config.time_conditioning),
        "process": type(process).__qualname__,
        "schedule": type(schedule).__qualname__,
        "schedule_eps": float(schedule.eps),
        "alpha_one": float(schedule.alpha(one)),
        "parameterization": type(model.parameterization).__qualname__,
    }
    assert checks["network_time_conditioning"], checks
    assert math.isclose(checks["alpha_one"], 1e-3, rel_tol=1e-9), checks
    return model, {"name": entry["name"], "model_sha256": digest, "checks": checks}


class _CallLog:
    """A forward pre-hook on the network: for every call, the autocast state
    inside the call and a SHA-256 of its tensor inputs (the noised ids and
    the times), in call order."""

    def __init__(self) -> None:
        self.hashes: list[str] = []
        self.autocast: set[tuple[bool, str]] = set()

    def __call__(
        self, module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        digest = hashlib.sha256()
        named = [(f"arg{i}", v) for i, v in enumerate(args)] + sorted(kwargs.items())
        for name, value in named:
            if isinstance(value, torch.Tensor):
                digest.update(name.encode())
                digest.update(str(value.dtype).encode())
                digest.update(
                    value.detach()
                    .cpu()
                    .contiguous()
                    .view(-1)
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )
        self.hashes.append(digest.hexdigest())
        self.autocast.add(
            (torch.is_autocast_enabled("cuda"), str(torch.get_autocast_dtype("cuda")))
        )


def _settings_of_backends() -> dict[str, Any]:
    return {
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "sdp_flash": torch.backends.cuda.flash_sdp_enabled(),
        "sdp_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "sdp_math": torch.backends.cuda.math_sdp_enabled(),
    }


def _precision_context(precision: str) -> Any:
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cuda", enabled=False)


def _score_entropy_runs(
    model: Any,
    rows: list[list[int]],
    *,
    num_time_samples: int,
    seeds: Sequence[int],
    precision: str,
    batch_size: int,
) -> tuple[list[dict[str, Any]], _CallLog]:
    from dlmkit.evaluation import ScoreEntropyLikelihoodBound, evaluate

    t_min = CONFIG["estimator"]["t_min"]
    key = "truncated_score_entropy_nelbo" if t_min > 0 else "score_entropy_nelbo"
    log = _CallLog()
    handle = model.network.register_forward_pre_hook(log, with_kwargs=True)
    runs = []
    try:
        for seed in seeds:
            task = ScoreEntropyLikelihoodBound(
                rows, num_time_samples=num_time_samples, num_replicates=1, t_min=t_min
            )
            generator = torch.Generator(device="cuda").manual_seed(seed)
            first = len(log.hashes)
            start = time.time()
            with _precision_context(precision):
                result = evaluate(
                    model.model,
                    task,
                    method=model.method,
                    generator=generator,
                    batch_size=batch_size,
                )
            torch.cuda.synchronize()
            record = result.to_dict()
            runs.append(
                {
                    "seed": seed,
                    "seconds": time.time() - start,
                    "row_values": [float(e[key]) for e in result.per_example],
                    "row_tokens": [int(e["target_tokens"]) for e in result.per_example],
                    "network_call_sha256": log.hashes[first:],
                    "evaluation": {
                        "metrics": record["metrics"],
                        "conditions": record["conditions"],
                    },
                }
            )
    finally:
        handle.remove()
    return runs, log


def _gpt2_rows(rows: torch.Tensor, batch_size: int) -> list[float]:
    """GPT-2 small's mean negative log-likelihood per predicted token of each
    row (every position after the first), in float32."""
    from transformers import GPT2LMHeadModel

    entry = CONFIG["control_model"]
    model = GPT2LMHeadModel.from_pretrained(
        entry["repository"], revision=entry["revision"], dtype=torch.float32
    )
    model = model.to("cuda").eval()
    values: list[float] = []
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        for first in range(0, rows.shape[0], batch_size):
            ids = rows[first : first + batch_size].to("cuda", dtype=torch.long)
            logits = model(ids).logits.float()
            nll = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                ids[:, 1:].reshape(-1),
                reduction="none",
            ).view(ids.shape[0], -1)
            values.extend(nll.double().mean(dim=1).tolist())
    return values


def _objective_run(rows: torch.Tensor) -> dict[str, Any]:
    """The model's own training objective (its method's
    ``ScoreEntropyObjective``) on each row alone, through
    ``HeldOutBatchOneLoss``, in float32 with autocast disabled: one
    generator seeded once for the whole run, from which the task draws one
    seed per row."""
    from dlmkit.evaluation import HeldOutBatchOneLoss, evaluate

    plan = CONFIG["plans"]["objective"]
    model, origin = _model()
    model = model.to("cuda")
    objective = {
        "class": type(model.objective).__qualname__,
        "config": model.objective.to_config(),
    }
    task = HeldOutBatchOneLoss(rows.tolist(), num_replicates=plan["num_replicates"])
    generator = torch.Generator(device="cuda").manual_seed(plan["seed"])
    log = _CallLog()
    handle = model.network.register_forward_pre_hook(log, with_kwargs=True)
    try:
        with _precision_context("fp32"):
            result = evaluate(
                model.model,
                task,
                method=model.method,
                generator=generator,
                batch_size=CONFIG["estimator"]["batch_size"],
            )
        torch.cuda.synchronize()
    finally:
        handle.remove()
    record = result.to_dict()
    replicates = plan["num_replicates"]
    return {
        "settings": {
            "num_replicates": replicates,
            "seed": plan["seed"],
            "generator_device": "cuda",
        },
        "objective": objective,
        "precision": {
            "name": "fp32",
            "autocast_requested": "disabled",
            "autocast_observed_in_network_calls": sorted(
                [enabled, dtype] for enabled, dtype in log.autocast
            ),
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
            **_settings_of_backends(),
        },
        "checkpoint": origin,
        "network_calls": len(log.hashes),
        "objective_runs": [
            [float(e[f"batch_one_loss/{r}"]) for e in result.per_example]
            for r in range(replicates)
        ],
        "row_tokens": [int(e["scored_tokens"]) for e in result.per_example],
        "evaluation": {
            "metrics": record["metrics"],
            "conditions": record["conditions"],
        },
    }


def evaluate_command(args: argparse.Namespace) -> None:
    """Run a plan. A registered plan that has a failure record is refused
    (the quantity stays unavailable; the record is kept and the maintainer
    decides). Inside ``run_plan``: the rows are loaded, the registration is
    checked (a refusal writes no failure record), and the plan runs; any
    other exception from loading the rows on writes a failure record."""
    out = Path(args.output)
    dry = args.limit is not None
    name = f"{'dry-' if dry else ''}{args.plan}"
    if not dry and failure_records(out, name):
        raise RegistrationError(
            f"{name} has a failure record: the quantity stays unavailable; keep "
            "the record, the maintainer decides"
        )
    if not dry and (out / RECORDS.name / f"{name}.json").exists():
        # Refused before anything runs, so a completed plan can never
        # acquire a failure record by being invoked again.
        raise RegistrationError(f"{name} has a completed record; it is not run again")

    def body() -> None:
        rows, data_record = _load_rows(out)
        if not dry:
            check_registered_rows(data_record, rows)
            check_clean_commit(_commit())
        _evaluate(args, out, rows, data_record)

    run_plan(out, name, body)


def _evaluate(
    args: argparse.Namespace, out: Path, rows: torch.Tensor, data_record: dict[str, Any]
) -> None:
    dry = args.limit is not None
    if dry:
        rows = rows[: args.limit]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    estimator = CONFIG["estimator"]
    torch.cuda.reset_peak_memory_stats()
    record: dict[str, Any] = {
        "plan": args.plan,
        "dry_run": dry,
        "rows_evaluated": int(rows.shape[0]),
        "rows_sha256": hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
        "data": {k: v for k, v in data_record.items() if k not in ("data", "versions")},
        "code": _commit(),
        "config_sha256": CONFIG_SHA256,
        "versions": _versions(),
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
    }
    start = time.time()
    if args.plan == "control-gpt2":
        values = _gpt2_rows(rows, estimator["batch_size"])
        record["control"] = {
            "model": CONFIG["control_model"],
            "precision": "fp32",
            "predicted_tokens_per_row": int(rows.shape[1]) - 1,
            "row_values": values,
        }
    elif args.plan == "objective":
        record.update(_objective_run(rows))
    else:
        if args.plan.startswith("pair-"):
            plan = CONFIG["plans"]["pair"]
            precision = args.plan.removeprefix("pair-")
            chosen = subset_indices(
                rows.shape[0],
                min(plan["rows"], rows.shape[0]),
                seed=plan["subset_seed"],
            )
            rows = rows[torch.tensor(chosen, dtype=torch.long)]
            record["rows_evaluated"] = int(rows.shape[0])
            record["rows_sha256"] = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
            record["subset"] = {"seed": plan["subset_seed"], "indices": chosen}
        else:
            plan = CONFIG["plans"]["primary"]
            if dry:
                precision = args.precision
                assert precision in ("fp32", "bf16"), "a dry run needs --precision"
            else:
                precision = json.loads((out / "decision.json").read_text())["precision"]
        model, origin = _model()
        model = model.to("cuda")
        runs, log = _score_entropy_runs(
            model,
            rows.tolist(),
            num_time_samples=plan["num_time_samples"],
            seeds=plan["seeds"],
            precision=precision,
            batch_size=estimator["batch_size"],
        )
        record.update(
            {
                "settings": {
                    "t_min": estimator["t_min"],
                    "num_time_samples": plan["num_time_samples"],
                    "num_replicates_per_run": 1,
                    "seeds": plan["seeds"],
                    "batch_size": estimator["batch_size"],
                    "generator_device": "cuda",
                    "every_position_scored": True,
                },
                "precision": {
                    "name": precision,
                    "autocast_requested": "bfloat16"
                    if precision == "bf16"
                    else "disabled",
                    "autocast_observed_in_network_calls": sorted(
                        [enabled, dtype] for enabled, dtype in log.autocast
                    ),
                    "parameter_dtypes": sorted(
                        {str(p.dtype) for p in model.parameters()}
                    ),
                    **_settings_of_backends(),
                },
                "checkpoint": origin,
                "runs": runs,
                "non_finite_rows": sum(
                    1 for run in runs for v in run["row_values"] if not math.isfinite(v)
                ),
            }
        )
    torch.cuda.synchronize()
    record["seconds"] = time.time() - start
    record["peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
    name = f"{'dry-' if dry else ''}{args.plan}.json"
    _write(out / RECORDS.name / name, record)
    print(
        json.dumps(
            {
                "plan": args.plan,
                "dry_run": dry,
                "rows": record["rows_evaluated"],
                "seconds": record["seconds"],
                "runs": [
                    {
                        "seed": r["seed"],
                        "seconds": r["seconds"],
                        "calls": len(r["network_call_sha256"]),
                        "metrics": r["evaluation"]["metrics"],
                    }
                    for r in record.get("runs", [])
                ],
                "precision": record.get("precision", {}).get(
                    "autocast_observed_in_network_calls"
                ),
            }
        )
    )


# --- rules --------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    if all(math.isfinite(v) for v in values):
        return math.fsum(values) / len(values)
    # fsum refuses inf - inf; a plain sum gives the non-finite mean.
    return sum(values) / len(values)


def _sd(values: Sequence[float]) -> float:
    mean = _mean(values)
    return math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


def monte_carlo_estimate(
    values: Sequence[Sequence[float]],
    tokens: Sequence[int],
    *,
    time_scale: float,
    target: float,
) -> dict[str, Any]:
    """The token-weighted estimate of ``R`` replicate runs over the rows
    (``values[r][i]``: row ``i``'s estimate in nats per token in run ``r``,
    ``tokens[i]`` its scored tokens), with its Monte Carlo standard error
    conditional on these rows (from each row's spread over the replicates),
    each replicate's whole-split estimate, the normal-theory effective
    degrees of freedom of that error (a diagnostic), and the distance of
    ``exp(estimate / time_scale)`` from ``target`` with the interval
    ``exp((estimate +- 2 SE) / time_scale) / target - 1``."""
    replicates = len(values)
    if replicates < 2:
        raise ValueError("the Monte Carlo error needs at least two replicate runs")
    total = sum(tokens)
    rows = range(len(tokens))
    means = [_mean([run[i] for run in values]) for i in rows]
    estimate = sum(n * m for n, m in zip(tokens, means, strict=True)) / total
    parts = [tokens[i] ** 2 * _sd([run[i] for run in values]) ** 2 for i in rows]
    error = math.sqrt(sum(parts) / (replicates * total * total))
    squares = sum(a * a for a in parts)
    freedom = (replicates - 1) * sum(parts) ** 2 / squares if squares > 0 else math.inf
    perplexity = math.exp(estimate / time_scale)
    return {
        "rows": len(tokens),
        "tokens": total,
        "replicates": replicates,
        "estimate": estimate,
        "standard_error": error,
        "replicate_estimates": [
            sum(n * v for n, v in zip(tokens, run, strict=True)) / total
            for run in values
        ],
        "effective_degrees_of_freedom": freedom,
        "time_scale": time_scale,
        "perplexity": perplexity,
        "relative_standard_error": error / time_scale,
        "target": target,
        "relative_difference": perplexity / target - 1,
        "interval": [
            math.exp((estimate - 2 * error) / time_scale) / target - 1,
            math.exp((estimate + 2 * error) / time_scale) / target - 1,
        ],
    }


def control_description(values: Sequence[float], *, target: float) -> dict[str, Any]:
    """GPT-2's perplexity on the rows beside the table's GPT-2 value; a
    description, not a check of the rows."""
    perplexity = math.exp(_mean(values))
    return {
        "perplexity": perplexity,
        "target": target,
        "ratio": perplexity / target,
        "scoring": "positions 2 to 1,024 of each row, each with the causal context "
        "before it; the mean over rows of each row's mean",
    }


def _prefix(args: argparse.Namespace) -> str:
    return "dry-" if args.dry_run else ""


def _record(out: Path, plan: str, prefix: str = "") -> dict[str, Any]:
    """A record, with its row values decoded to floats."""
    record = json.loads((out / RECORDS.name / f"{prefix}{plan}.json").read_text())
    for run in record.get("runs", []):
        run["row_values"] = [float(v) for v in run["row_values"]]
    if "objective_runs" in record:
        record["objective_runs"] = [
            [float(v) for v in run] for run in record["objective_runs"]
        ]
    if "control" in record:
        record["control"]["row_values"] = [
            float(v) for v in record["control"]["row_values"]
        ]
    return record


def decide_command(args: argparse.Namespace) -> None:
    out = Path(args.output)
    prefix = _prefix(args)
    for plan in ("pair-fp32", "pair-bf16"):
        if failure_records(out, f"{prefix}{plan}"):
            raise RegistrationError(
                f"{plan} has a failure record: no decision is made; "
                "the maintainer decides"
            )
    fp32, bf16 = _record(out, "pair-fp32", prefix), _record(out, "pair-bf16", prefix)
    if not args.dry_run:
        check_consistent({"pair-fp32": fp32, "pair-bf16": bf16})
    t_min = fp32["settings"]["t_min"]
    a, b = fp32["runs"][0], bf16["runs"][0]
    pairing = {
        "same_rows": fp32["rows_sha256"] == bf16["rows_sha256"],
        "same_settings": fp32["settings"] == bf16["settings"],
        "same_network_inputs": a["network_call_sha256"] == b["network_call_sha256"],
        "network_calls": [len(a["network_call_sha256"]), len(b["network_call_sha256"])],
    }
    verified = all(
        pairing[k] for k in ("same_rows", "same_settings", "same_network_inputs")
    )
    differences = [y - x for x, y in zip(a["row_values"], b["row_values"], strict=True)]
    tokens = a["row_tokens"]
    if all(math.isfinite(d) for d in differences):
        total = sum(tokens)
        mean = sum(n * d for n, d in zip(tokens, differences, strict=True)) / total
        error = _sd(differences) / (1 - t_min) / math.sqrt(len(differences))
        difference = math.exp(mean / (1 - t_min)) - 1
        use_bf16 = abs(difference) + 2 * error <= CONFIG["rules"]["precision_switch"]
    else:
        difference, error, use_bf16 = math.nan, math.nan, False
    record = {
        "code": fp32["code"],
        "config_sha256": fp32["config_sha256"],
        "rows_sha256": fp32["data"]["rows_sha256"],
        "relative_difference": difference,
        "standard_error": error,
        "precision": "bf16" if (use_bf16 and verified) else "fp32",
        "pairing": pairing,
        "pairing_verified": verified,
        "non_finite_differences": sum(1 for d in differences if not math.isfinite(d)),
        "largest_row_difference": max((abs(d) for d in differences), default=math.nan),
        "rule": "D = exp(mean row difference / (1 - t_min)) - 1 and SE_D = sd of "
        "the row differences / (1 - t_min) / sqrt(rows), on the log scale (a "
        "delta-method approximation of D's error); bf16 only if |D| + 2 SE_D <= "
        "precision_switch, the pairing is verified and every difference is "
        "finite; fp32 otherwise",
        "differences": differences,
    }
    _write(out / f"{prefix}decision.json", record)
    print(json.dumps({k: v for k, v in record.items() if k != "differences"}))


def _unavailable(out: Path, plan: str) -> dict[str, Any]:
    """A quantity whose record is missing: unavailable, with the failure
    records of its plan as the cause (none if the plan was not run)."""
    return {
        "available": False,
        "failures": [
            json.loads(path.read_text()) for path in failure_records(out, plan)
        ],
    }


def summarize_command(args: argparse.Namespace) -> None:
    """The descriptive summary: no verdict, no bands, no gate."""
    out = Path(args.output)
    prefix = _prefix(args)
    flag = CONFIG["rules"]["precision_flag"]
    target = CONFIG["targets"]["sedd"]["perplexity"]
    records: dict[str, dict[str, Any]] = {}
    pair_failures = [
        path
        for plan in ("pair-fp32", "pair-bf16")
        for path in failure_records(out, f"{prefix}{plan}")
    ]
    for plan in ("control-gpt2", "pair-fp32", "pair-bf16", "primary", "objective"):
        if plan == "primary" and pair_failures:
            # Without its precision pair the main run has no decision behind it.
            continue
        if failure_records(out, f"{prefix}{plan}"):
            # A plan that failed stays unavailable, even with a record.
            continue
        try:
            records[plan] = _record(out, plan, prefix)
        except FileNotFoundError:
            continue
    if not args.dry_run and records:
        check_consistent(records)
        if "primary" in records:
            decision = json.loads((out / "decision.json").read_text())
            pair = [records.get("pair-fp32"), records.get("pair-bf16")]
            if (
                None in pair
                or decision["code"] != records["primary"]["code"]
                or decision["config_sha256"] != CONFIG_SHA256
                or decision["rows_sha256"] != CONFIG["registered"]["rows_sha256"]
                or decision["precision"] != records["primary"]["precision"]["name"]
            ):
                raise RegistrationError(
                    "the main run's precision or provenance is not the decision's, "
                    "or the paired records behind the decision are missing"
                )
    summary: dict[str, Any] = {}
    if "control-gpt2" in records:
        summary["control"] = control_description(
            records["control-gpt2"]["control"]["row_values"],
            target=CONFIG["targets"]["control"]["perplexity"],
        )
    else:
        summary["control"] = _unavailable(out, f"{prefix}control-gpt2")
    if "primary" in records:
        primary = records["primary"]
        values = [run["row_values"] for run in primary["runs"]]
        non_finite = sum(1 for run in values for v in run if not math.isfinite(v))
        if non_finite:
            summary["conditioned"] = {"available": False, "non_finite_rows": non_finite}
        else:
            row = monte_carlo_estimate(
                values,
                primary["runs"][0]["row_tokens"],
                time_scale=1 - primary["settings"]["t_min"],
                target=target,
            )
            row["precision"] = primary["precision"]["name"]
            row["precision_flag"] = row["relative_standard_error"] > flag
            summary["conditioned"] = row
    elif pair_failures:
        summary["conditioned"] = {
            "available": False,
            "failures": [json.loads(path.read_text()) for path in pair_failures],
        }
    else:
        summary["conditioned"] = _unavailable(out, f"{prefix}primary")
    if "objective" in records:
        runs = records["objective"]["objective_runs"]
        non_finite = sum(1 for run in runs for v in run if not math.isfinite(v))
        if non_finite:
            summary["objective"] = {"available": False, "non_finite_values": non_finite}
        else:
            # The objective already averages over t in [eps, 1]: no rescaling.
            row = monte_carlo_estimate(
                runs, records["objective"]["row_tokens"], time_scale=1.0, target=target
            )
            row["precision_flag"] = row["relative_standard_error"] > flag
            summary["objective"] = row
    else:
        summary["objective"] = _unavailable(out, f"{prefix}objective")
    _write(out / f"{prefix}summary.json", summary)
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(OUT))
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data")
    data.add_argument("--detokenizer", required=True, choices=sorted(DETOKENIZERS))
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--plan", required=True, choices=EVALUATION_PLANS)
    evaluate.add_argument("--limit", type=int, help="a dry run on the first rows")
    evaluate.add_argument("--precision", choices=("fp32", "bf16"), help="dry run only")
    for name in ("decide", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("--dry-run", action="store_true", help="read the dry runs")
    args = parser.parse_args()
    if getattr(args, "precision", None) is not None and args.limit is None:
        parser.error("--precision is only for a dry run (--limit)")
    {
        "data": data_command,
        "evaluate": evaluate_command,
        "decide": decide_command,
        "summarize": summarize_command,
    }[args.command](args)


if __name__ == "__main__":
    main()
