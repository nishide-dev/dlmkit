"""The truncated masked-diffusion NELBO of the published MDLM OpenWebText
checkpoint (``kuleshov-group/mdlm-owt``) on the whole OpenWebText validation
split, compared with the MDLM row of Table 4 of Arriola et al. (2025,
arXiv:2503.09573v3) by rules fixed in config.json before the runs. The
compared number is a paper-scale truncated estimate, not a bound.

Run from the repository root:

    RUN="uv run python experiments/mdlm_owt_bound/run.py"
    CUDA_VISIBLE_DEVICES="" $RUN data
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan pair-fp32
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan pair-bf16
    CUDA_VISIBLE_DEVICES="" $RUN decide
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan primary
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan descriptive-t0
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --plan descriptive-t1e-3
    CUDA_VISIBLE_DEVICES="" $RUN summarize

``data`` reads the last 100,000 documents of the training split of
``Skylion007/openwebtext`` and builds the validation rows by the MDLM
recipe as reconstructed here: each document encoded with GPT-2's tokenizer
without special tokens and followed by ``<|endoftext|>``; consecutive groups
of ``documents_per_group`` documents, from the start of the split, each
joined into one stream and cut into pieces of ``sequence_length - 2``
tokens, each piece framed by ``<|endoftext|>`` on both sides, and each
group's remainder dropped. The grouping is a chosen reconstruction of the
publisher's batched preprocessing, not a verified copy of it. ``data`` also
draws the two subsets (uniformly without replacement, from their own seeds,
in ascending row order) and writes their indices and hashes.

``evaluate`` runs ``MaskedLikelihoodBound`` through ``evaluate`` with one
replicate and the plan's settings, every position scored, the rows in
ascending order in batches of ``batch_size`` (the last batch may be
smaller), one CUDA generator seeded with the plan's seed. ``fp32`` runs with
autocast disabled and TF32 off; ``bf16`` runs inside
``torch.autocast("cuda", dtype=torch.bfloat16)`` with float32 parameters.
A hook on the network records, for every call, the autocast state it sees
and a hash of its inputs (the corrupted ids and the times), so that two runs
can be shown to have drawn the same times and masks. ``primary`` and the
descriptive plans take their precision from ``decide`` (the paired
precision rule); ``--limit`` with ``--precision`` makes a dry run on the
first rows of the plan, written apart and never used by ``decide`` or
``summarize``.

Every record goes to the git-ignored outputs/mdlm_owt_bound/ (``--output``
changes it); local paths are not written.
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
# the network is built.
MODEL_CONFIG_SHA256 = "605429edee54b28322b94c3a018982ddb74bf94e3bf15f4ae7d5fbc73613138c"
OUT = ROOT / "outputs" / "mdlm_owt_bound"
RECORDS = OUT / "records"
EVALUATION_PLANS = (
    "pair-fp32",
    "pair-bf16",
    "primary",
    "descriptive-t0",
    "descriptive-t1e-3",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_ints(values: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(values)).encode()).hexdigest()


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


def build_rows(
    documents: Sequence[str],
    encode: Callable[[list[str]], list[list[int]]],
    *,
    eos: int,
    length: int,
    documents_per_group: int,
) -> tuple[torch.Tensor, dict[str, int]]:
    """The validation rows: per group of documents, the documents encoded,
    each followed by ``eos``, joined, cut into pieces of ``length - 2``
    tokens framed by ``eos`` on both sides, the group's remainder dropped."""
    from dlmkit.data import pack_documents

    pieces: list[list[int]] = []
    counts = {"groups": 0, "documents": 0, "stream_tokens": 0, "dropped_tokens": 0}
    for start in range(0, len(documents), documents_per_group):
        group = list(documents[start : start + documents_per_group])
        packed = pack_documents(
            encode(group), length, separator_id=eos, bos_id=eos, eos_id=eos
        )
        pieces.extend(packed.sequences)
        counts["groups"] += 1
        counts["documents"] += packed.documents
        counts["stream_tokens"] += packed.tokens
        counts["dropped_tokens"] += packed.dropped
    rows = torch.tensor(pieces, dtype=torch.int32).view(-1, length)
    return rows, {**counts, "rows": int(rows.shape[0])}


def subset_indices(total: int, count: int | None, *, seed: int) -> list[int]:
    """``count`` row indices drawn uniformly without replacement from
    ``range(total)`` by a CPU generator seeded with ``seed``, in ascending
    order; every row for ``None``."""
    if count is None:
        return list(range(total))
    if not 0 < count <= total:
        raise ValueError(f"cannot draw {count} of {total} rows")
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(total, generator=generator)[:count]
    return sorted(chosen.tolist())


def _validation_documents() -> tuple[list[str], list[dict[str, str]]]:
    """The last ``validation_documents`` documents of the training split, in
    the split's order, and the shards read with their SHA-256."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    data = CONFIG["data"]
    wanted = data["validation_documents"]
    tables: list[list[str]] = []
    shards: list[dict[str, str]] = []
    held = 0
    for shard in reversed(range(data["shards"])):
        name = f"{data['config']}/train-{shard:05d}-of-{data['shards']:05d}.parquet"
        path = Path(
            hf_hub_download(
                data["repository"], name, repo_type="dataset", revision=data["revision"]
            )
        )
        texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
        tables.insert(0, texts)
        shards.insert(0, {"file": name, "sha256": _sha256_file(path)})
        held += len(texts)
        if held >= wanted:
            break
    documents = [text for texts in tables for text in texts]
    return documents[len(documents) - wanted :], shards


def data_command(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    data = CONFIG["data"]
    start = time.time()
    documents, shards = _validation_documents()
    tokenizer = AutoTokenizer.from_pretrained(
        data["tokenizer"], revision=data["tokenizer_revision"]
    )
    assert tokenizer is not None and tokenizer.eos_token_id == data["eos_token_id"]

    def encode(texts: list[str]) -> list[list[int]]:
        return tokenizer(texts, add_special_tokens=False)["input_ids"]

    rows, counts = build_rows(
        documents,
        encode,
        eos=data["eos_token_id"],
        length=data["sequence_length"],
        documents_per_group=data["documents_per_group"],
    )
    out = Path(args.output)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for name in ("rows.pt", "rows.json", "subsets.json"):
        _refuse_existing(out / "data" / name)
    torch.save(rows, out / "data" / "rows.pt")
    record = {
        "data": data,
        "shards": shards,
        "documents_sha256": hashlib.sha256(json.dumps(documents).encode()).hexdigest(),
        **counts,
        "target_tokens": int(rows.numel()),
        "rows_sha256": hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
        "first_row_head": rows[0, :8].tolist(),
        "seconds": time.time() - start,
        "code": _commit(),
        "versions": _versions(),
    }
    _write(out / "data" / "rows.json", record)
    subsets: dict[str, Any] = {}
    for plan, settings in CONFIG["plans"].items():
        if "subset_seed" not in settings:
            continue
        indices = subset_indices(
            counts["rows"], settings["rows"], seed=settings["subset_seed"]
        )
        subsets[plan] = {
            "seed": settings["subset_seed"],
            "rows": len(indices),
            "indices": indices,
            "indices_sha256": _sha256_ints(indices),
        }
    names = sorted(subsets)
    overlap = {
        f"{a}&{b}": len(set(subsets[a]["indices"]) & set(subsets[b]["indices"]))
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
    _write(out / "data" / "subsets.json", {"subsets": subsets, "overlap": overlap})
    print(json.dumps({k: v for k, v in record.items() if k != "data"}))
    print(
        json.dumps(
            {"overlap": overlap, **{p: s["indices_sha256"] for p, s in subsets.items()}}
        )
    )


def _load_rows(out: Path) -> tuple[torch.Tensor, dict[str, Any]]:
    record = json.loads((out / "data" / "rows.json").read_text())
    rows = torch.load(out / "data" / "rows.pt")
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    assert digest == record["rows_sha256"], "the validation rows changed"
    return rows, record


# --- evaluation ---------------------------------------------------------------------


def _plan(name: str) -> dict[str, Any]:
    """The settings of an evaluation plan from config.json."""
    plans = CONFIG["plans"]
    if name.startswith("pair-"):
        return {
            **plans["pair"],
            "subset": "pair",
            "precision": name.removeprefix("pair-"),
        }
    if name == "primary":
        return {**plans["primary"], "subset": None}
    settings = plans["descriptive"]
    t_min = {"descriptive-t0": 0.0, "descriptive-t1e-3": 0.001}[name]
    return {**settings, "subset": "descriptive", "t_min": t_min}


def _model() -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    from dlmkit.methods import mdlm_method
    from dlmkit.models import MDLM
    from dlmkit.processes import MaskedDiffusion
    from dlmkit.schedules import LogLinearInterpolatingSchedule

    entry = CONFIG["checkpoint"]
    path = Path(
        hf_hub_download(entry["repository"], entry["file"], revision=entry["revision"])
    )
    digest = _sha256_file(path)
    assert digest == entry["model_sha256"], "another model.safetensors"
    # The network is built from the config.json beside the file just checked.
    hf_hub_download(entry["repository"], "config.json", revision=entry["revision"])
    found = hashlib.sha256(path.with_name("config.json").read_bytes()).hexdigest()
    if found != MODEL_CONFIG_SHA256:
        raise ValueError(f"another config.json: SHA-256 {found}")
    network, loading = MDLM.from_pretrained(
        path.parent, dtype=torch.float32, output_loading_info=True
    )
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    model = mdlm_method(mask_token_id=50257).bind(network)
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
    assert not checks["network_time_conditioning"], checks
    assert math.isclose(checks["alpha_one"], 1e-3, rel_tol=1e-9), checks
    return model, {"name": entry["name"], "model_sha256": digest, "checks": checks}


class _CallLog:
    """A forward pre-hook on the network: for every call, the autocast state
    inside the call and a SHA-256 of its tensor inputs (the corrupted ids,
    the times and the attention mask), in call order."""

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
            (
                torch.is_autocast_enabled("cuda"),
                str(torch.get_autocast_dtype("cuda")),
            )
        )


def _settings_of_backends() -> dict[str, Any]:
    return {
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "sdp_flash": torch.backends.cuda.flash_sdp_enabled(),
        "sdp_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "sdp_math": torch.backends.cuda.math_sdp_enabled(),
    }


def per_row_values(
    per_example: Sequence[dict[str, float]], t_min: float
) -> list[float]:
    key = "truncated_nelbo" if t_min > 0 else "nelbo"
    return [float(example[key]) for example in per_example]


def evaluate_command(args: argparse.Namespace) -> None:
    from dlmkit.evaluation import MaskedLikelihoodBound, evaluate

    out = Path(args.output)
    plan = _plan(args.plan)
    dry = args.limit is not None
    if "precision" in plan:
        precision = plan["precision"]
    elif dry:
        precision = args.precision
        assert precision in ("fp32", "bf16"), "a dry run of this plan needs --precision"
    else:
        decision = json.loads((out / "decision.json").read_text())
        precision = decision["precision"]
    rows, data_record = _load_rows(out)
    if plan["subset"] is None:
        indices = list(range(rows.shape[0]))
        subset: dict[str, Any] = {"rows": len(indices), "all": True}
    else:
        saved = json.loads((out / "data" / "subsets.json").read_text())
        entry = saved["subsets"][plan["subset"]]
        indices = entry["indices"]
        assert _sha256_ints(indices) == entry["indices_sha256"]
        subset = {k: v for k, v in entry.items() if k != "indices"}
    if dry:
        indices = indices[: args.limit]
    selected = rows[torch.tensor(indices, dtype=torch.long)]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    model, origin = _model()
    model = model.to(device)
    estimator = CONFIG["estimator"]
    task = MaskedLikelihoodBound(
        selected.tolist(),
        num_time_samples=estimator["num_time_samples"],
        num_replicates=1,
        pad_token_id=estimator["pad_token_id"],
        t_min=plan["t_min"],
    )
    log = _CallLog()
    handle = model.network.register_forward_pre_hook(log, with_kwargs=True)
    generator = torch.Generator(device=device).manual_seed(plan["seed"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.time()
    try:
        if precision == "bf16":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                result = evaluate(
                    model.model,
                    task,
                    method=model.method,
                    generator=generator,
                    batch_size=estimator["batch_size"],
                )
        else:
            with torch.autocast(device_type="cuda", enabled=False):
                result = evaluate(
                    model.model,
                    task,
                    method=model.method,
                    generator=generator,
                    batch_size=estimator["batch_size"],
                )
        torch.cuda.synchronize()
    finally:
        handle.remove()
    seconds = time.time() - start
    values = per_row_values(result.per_example, plan["t_min"])
    record = {
        "plan": args.plan,
        "dry_run": dry,
        "rows_evaluated": len(indices),
        "row_indices_sha256": _sha256_ints(indices),
        "subset": subset,
        "settings": {
            "t_min": plan["t_min"],
            "num_time_samples": estimator["num_time_samples"],
            "num_replicates": 1,
            "batch_size": estimator["batch_size"],
            "pad_token_id": estimator["pad_token_id"],
            "every_position_scored": True,
            "seed": plan["seed"],
            "generator_device": "cuda",
            "row_order": "ascending row index",
        },
        "precision": {
            "name": precision,
            "autocast_requested": "bfloat16" if precision == "bf16" else "disabled",
            "autocast_observed_in_network_calls": sorted(
                [enabled, dtype] for enabled, dtype in log.autocast
            ),
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
            **_settings_of_backends(),
        },
        "checkpoint": origin,
        "data": {
            **{
                k: data_record[k]
                for k in (
                    "rows",
                    "target_tokens",
                    "rows_sha256",
                    "groups",
                    "dropped_tokens",
                )
            },
            "documents_per_group": data_record["data"]["documents_per_group"],
        },
        "code": _commit(),
        "versions": _versions(),
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "seconds": seconds,
        "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        "network_calls": len(log.hashes),
        "network_call_sha256": log.hashes,
        "evaluation": {
            "metrics": result.to_dict()["metrics"],
            "conditions": result.to_dict()["conditions"],
        },
        "row_values": values,
        "non_finite_rows": sum(1 for v in values if not math.isfinite(v)),
    }
    name = f"{'dry-' if dry else ''}{args.plan}.json"
    _write(out / RECORDS.name / name, record)
    print(
        json.dumps(
            {
                "plan": args.plan,
                "dry_run": dry,
                "rows": len(indices),
                "metrics": record["evaluation"]["metrics"],
                "seconds": seconds,
                "network_calls": len(log.hashes),
                "autocast_observed": record["precision"][
                    "autocast_observed_in_network_calls"
                ],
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


def precision_decision(
    fp32: float, bf16: float, *, t_min: float, threshold: float, error: float = 0.0
) -> dict[str, Any]:
    """The paired precision rule on the mean per-row difference: bf16 for the
    later runs only if ``|D| + 2 SE_D <= threshold``, with
    ``D = exp((bf16 - fp32) / (1 - t_min)) - 1``; fp32 otherwise."""
    difference = math.exp((bf16 - fp32) / (1 - t_min)) - 1
    use_bf16 = math.isfinite(difference) and abs(difference) + 2 * error <= threshold
    return {
        "relative_difference": difference,
        "standard_error": error,
        "precision": "bf16" if use_bf16 else "fp32",
    }


def verdict(relative: float, error: float, rules: dict[str, float]) -> str:
    """The registered category of a relative difference from the target."""
    if not (math.isfinite(relative) and math.isfinite(error)):
        return "no verdict"
    if error > rules["max_relative_standard_error"]:
        return "no verdict"
    if abs(relative) <= rules["consistent"]:
        return "consistent"
    if abs(relative) <= rules["inconclusive"]:
        return "inconclusive"
    return "not reproduced"


def compare(values: Sequence[float], *, t_min: float, target: float) -> dict[str, Any]:
    """The paper-scale truncated estimate of per-row values (every row holds
    the same number of target tokens, so the estimate is their mean), its
    row-based relative standard error and the relative difference from the
    target, with the interval of two standard errors."""
    mean = _mean(values)
    perplexity = math.exp(mean / (1 - t_min))
    error = _sd(values) / (1 - t_min) / math.sqrt(len(values))
    relative = perplexity / target - 1
    return {
        "rows": len(values),
        "truncated_nelbo": mean,
        "perplexity": perplexity,
        "relative_standard_error": error,
        "relative_difference": relative,
        "interval": [relative - 2 * error, relative + 2 * error],
    }


def _prefix(args: argparse.Namespace) -> str:
    """``dry-`` for the records of dry runs, which the real decision and
    summary never read."""
    return "dry-" if args.dry_run else ""


def _record(out: Path, plan: str, prefix: str = "") -> dict[str, Any]:
    """An evaluation record, with its row values decoded to floats (the
    non-finite ones are written as strings)."""
    record = json.loads((out / RECORDS.name / f"{prefix}{plan}.json").read_text())
    record["row_values"] = [float(v) for v in record["row_values"]]
    return record


def _paired(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Whether two runs saw the same rows and the same network inputs (the
    times and the corrupted ids) at every call."""
    return {
        "same_rows": first["row_indices_sha256"] == second["row_indices_sha256"],
        "same_settings": first["settings"] == second["settings"],
        "same_network_inputs": first["network_call_sha256"]
        == second["network_call_sha256"],
        "network_calls": [first["network_calls"], second["network_calls"]],
    }


def decide_command(args: argparse.Namespace) -> None:
    out = Path(args.output)
    prefix = _prefix(args)
    fp32 = _record(out, "pair-fp32", prefix)
    bf16 = _record(out, "pair-bf16", prefix)
    t_min = fp32["settings"]["t_min"]
    pairing = _paired(fp32, bf16)
    differences = [
        b - a for a, b in zip(fp32["row_values"], bf16["row_values"], strict=True)
    ]
    finite = all(math.isfinite(d) for d in differences)
    if finite:
        error = _sd(differences) / (1 - t_min) / math.sqrt(len(differences))
        decision = precision_decision(
            _mean(fp32["row_values"]),
            _mean(bf16["row_values"]),
            t_min=t_min,
            threshold=CONFIG["rules"]["precision_switch"],
            error=error,
        )
    else:
        decision = {
            "relative_difference": math.nan,
            "standard_error": math.nan,
            "precision": "fp32",
        }
    verified = all(
        pairing[k] for k in ("same_rows", "same_settings", "same_network_inputs")
    )
    if not verified:
        decision["precision"] = "fp32"
    record = {
        **{
            k: (v if math.isfinite(v) else str(v)) if isinstance(v, float) else v
            for k, v in decision.items()
        },
        "pairing": pairing,
        "pairing_verified": verified,
        "non_finite_differences": sum(1 for d in differences if not math.isfinite(d)),
        "rule": "bf16 only if |D| + 2 SE_D <= precision_switch, the pairing is "
        "verified and every difference is finite; fp32 otherwise",
        "differences": [d if math.isfinite(d) else str(d) for d in differences],
    }
    _write(out / f"{prefix}decision.json", record)
    print(json.dumps({k: v for k, v in record.items() if k != "differences"}))


def summarize_command(args: argparse.Namespace) -> None:
    out = Path(args.output)
    rules = CONFIG["rules"]
    summary: dict[str, Any] = {}
    prefix = _prefix(args)
    primary = _record(out, "primary", prefix)
    values = primary["row_values"]
    non_finite = sum(1 for v in values if not math.isfinite(v))
    for name, target in CONFIG["targets"].items():
        if non_finite:
            summary[name] = {"verdict": "no verdict", "non_finite_rows": non_finite}
            continue
        row = compare(
            values, t_min=primary["settings"]["t_min"], target=target["perplexity"]
        )
        row["target"] = target["perplexity"]
        if name == "primary":
            row["verdict"] = verdict(
                row["relative_difference"], row["relative_standard_error"], rules
            )
            bounds = [rules["consistent"], rules["inconclusive"]]
            low, high = row["interval"]
            row["interval_straddles_a_band_boundary"] = any(
                low < edge < high or low < -edge < high for edge in bounds
            )
        summary[name] = row
    summary["precision"] = primary["precision"]["name"]
    try:
        t0 = _record(out, "descriptive-t0", prefix)
        t1 = _record(out, "descriptive-t1e-3", prefix)
        pairing = _paired(t0, t1)
        pairing.pop("same_network_inputs")
        differences = [
            a - b for a, b in zip(t0["row_values"], t1["row_values"], strict=True)
        ]
        summary["descriptive"] = {
            "rows": len(differences),
            "nelbo_t0": _mean(t0["row_values"]),
            "truncated_nelbo_t1e-3": _mean(t1["row_values"]),
            "mean_difference": _mean(differences),
            "difference_row_spread_over_sqrt_rows": _sd(differences)
            / math.sqrt(len(differences)),
            "same_rows": pairing["same_rows"],
            "note": "descriptive only; at t_min = 0 the second moment is infinite "
            "and no verdict is drawn",
        }
    except FileNotFoundError:
        summary["descriptive"] = None
    _write(out / f"{prefix}summary.json", summary)
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(OUT))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--plan", required=True, choices=EVALUATION_PLANS)
    evaluate.add_argument(
        "--limit", type=int, help="a dry run on the plan's first rows"
    )
    evaluate.add_argument(
        "--precision", choices=("fp32", "bf16"), help="for a dry run only"
    )
    for name in ("decide", "summarize"):
        command = commands.add_parser(name)
        command.add_argument(
            "--dry-run", action="store_true", help="read the dry runs' records"
        )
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
