"""The perplexities of the published BD3-LM OWT checkpoints, from the
block-diffusion NELBO truncated at t_min (not an upper bound for t_min > 0),
on a subset of the OpenWebText validation split, compared with Table 4 of
the paper (Arriola et al., 2025, arXiv:2503.09573v3). The subset rule, seeds,
estimator settings, targets and verdict thresholds are those of
config.json; the outcome is summarised in docs/validation/bd3lm.md.

Run from the repository root, one GPU visible:

    RUN="uv run python experiments/bd3lm_table4/run.py"
    CUDA_VISIBLE_DEVICES="" $RUN data
    for name in bd3lm-owt-block-size4 bd3lm-owt-block-size8 bd3lm-owt-block-size16; do
        CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --checkpoint $name --pilot
    done
    CUDA_VISIBLE_DEVICES="" $RUN size
    for name in bd3lm-owt-block-size4 bd3lm-owt-block-size8 bd3lm-owt-block-size16 \\
            bd3lm-owt-block-size1024-pretrain; do
        CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --checkpoint $name
    done
    CUDA_VISIBLE_DEVICES="" $RUN summarize

``data`` reads the last 100,000 documents of the training split of
``Skylion007/openwebtext`` (at the revision in config.json; the shards that
hold them are fetched through the Hugging Face cache) and builds the
validation sequences as the paper's code does (Suppl. C.1 and the code's
OWT data configuration with ``insert_valid_special=False``): each document
encoded with GPT-2's tokenizer without special tokens and followed by
``<|endoftext|>``; consecutive groups of 1,000 documents, from the start of
the split, concatenated, cut into rows of 1,024 tokens, and the remainder of
each group dropped. ``evaluate`` reads a checkpoint from the Hub at its
pinned revision, or from ``--weights <directory>/<name>``, and estimates the
block-diffusion NELBO truncated at ``t_min`` (``masked_diffusion_nelbo``
with the checkpoint's block size) on the first rows: position 0 of each
row is context (kept clean, not scored), one time per (row, block) on
``[t_min, 1]``. ``--pilot`` runs the first rows with the pilot seed;
``size`` turns the pilots' spread into the subset size by the rule in
config.json (only their spread is read).
``--full-split`` evaluates every row of the split with the main seed; it is
not part of the fixed-subset comparison, is written to its own records
(``full-<name>.json``) and gets no verdict. ``summarize`` writes the table
of the subset with its verdicts, and the subset's first ``subset_unit``
rows as a descriptive table: the threshold class they would fall in, which
is not a verdict, since that prefix is not the subset the rule selected.

Every record goes to the git-ignored outputs/bd3lm_table4/ (``--output``
changes it); local paths are not written.
"""

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
# The SHA-256 of each checkpoint's config.json at its pinned revision, from which
# the network, the block size and the time range are read.
MODEL_CONFIG_SHA256 = {
    "bd3lm-owt-block-size4": (
        "d4b6d7f12f569849d0229a15871106b7e996edb7302b0e79756228e12f8a8ff5"
    ),
    "bd3lm-owt-block-size8": (
        "97b4c3db030398969f25107b66f10e68250d7251aa046a26b30cbe787f684ccb"
    ),
    "bd3lm-owt-block-size16": (
        "eb7a9564bff7af821f677872c1c0d4b1aa174f717b84b947b89df9fa32192730"
    ),
    "bd3lm-owt-block-size1024-pretrain": (
        "498b56deacdef6a4b35be74be862016213c738df77dad2e005c0a1f8d467e9b0"
    ),
}
OUT = ROOT / "outputs" / "bd3lm_table4"
RECORDS = OUT / "records"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


def _commit() -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    )
    return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip())}


def _environment() -> dict[str, Any]:
    from dlmkit.evaluation._runner import environment

    info: dict[str, Any] = dict(environment())
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    info["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
    info["tf32_cudnn"] = torch.backends.cudnn.allow_tf32
    return info


# --- data ---------------------------------------------------------------------------


def _validation_documents() -> list[str]:
    """The last ``validation_documents`` documents of the training split, in
    the split's order (the shards in order, rows in order)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    data = CONFIG["data"]
    wanted = data["validation_documents"]
    tables = []
    held = 0
    for shard in reversed(range(data["shards"])):
        name = f"{data['config']}/train-{shard:05d}-of-{data['shards']:05d}.parquet"
        path = hf_hub_download(
            data["repository"], name, repo_type="dataset", revision=data["revision"]
        )
        texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
        tables.insert(0, texts)
        held += len(texts)
        if held >= wanted:
            break
    documents = [text for texts in tables for text in texts]
    return documents[len(documents) - wanted :]


def _rows(documents: list[str]) -> torch.Tensor:
    """The validation sequences: per group of documents, the documents
    encoded and each followed by EOS, concatenated, cut into rows, the
    remainder dropped."""
    from transformers import AutoTokenizer

    data = CONFIG["data"]
    tokenizer = AutoTokenizer.from_pretrained(
        data["tokenizer"], revision=data["tokenizer_revision"]
    )
    eos, length, group = (
        data["eos_token_id"],
        data["sequence_length"],
        data["documents_per_group"],
    )
    assert tokenizer is not None and tokenizer.eos_token_id == eos
    rows: list[torch.Tensor] = []
    for start in range(0, len(documents), group):
        encoded = tokenizer(documents[start : start + group], add_special_tokens=False)
        tokens = [t for ids in encoded["input_ids"] for t in [*ids, eos]]
        keep = len(tokens) // length * length
        if keep:
            rows.append(torch.tensor(tokens[:keep], dtype=torch.int32).view(-1, length))
    return torch.cat(rows)


def data_command(args: argparse.Namespace) -> None:
    documents = _validation_documents()
    rows = _rows(documents)
    out = Path(args.output)
    (out / "data").mkdir(parents=True, exist_ok=True)
    torch.save(rows, out / "data" / "rows.pt")
    record = {
        "data": CONFIG["data"],
        "documents": len(documents),
        "rows": int(rows.shape[0]),
        "rows_sha256": hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
        "first_row_head": rows[0, :16].tolist(),
    }
    _write(out / "data" / "rows.json", record)
    print(json.dumps(record))


def _load_rows(out: Path) -> torch.Tensor:
    record = json.loads((out / "data" / "rows.json").read_text())
    rows = torch.load(out / "data" / "rows.pt")
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    assert digest == record["rows_sha256"], "the validation rows changed"
    return rows


# --- evaluation ---------------------------------------------------------------------


def _model(name: str, weights: str | None) -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    from dlmkit.methods import bd3lm_method
    from dlmkit.models import BD3LM

    entry = CONFIG["checkpoints"][name]
    if weights is None:
        repository, revision = entry["repository"], entry["revision"]
        for file in ("model.safetensors", "config.json"):
            directory = Path(
                hf_hub_download(repository, file, revision=revision)
            ).parent
        origin = {"source": entry["repository"], "revision": entry["revision"]}
    else:
        directory = Path(weights) / name
        digest = _sha256_file(directory / "model.safetensors")
        assert digest == entry["model_sha256"], f"{name}: another model.safetensors"
        origin = {"source": "local copy", "model_sha256": digest}
    found = _sha256_file(directory / "config.json")
    if found != MODEL_CONFIG_SHA256[name]:
        raise ValueError(f"{name}: another config.json: SHA-256 {found}")
    network, loading = BD3LM.from_pretrained(
        directory, dtype=torch.float32, output_loading_info=True
    )
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    block_size = network.config.block_size
    assert block_size == entry["block_size"], (name, block_size)
    method = bd3lm_method(
        mask_token_id=50257, block_size=block_size, time_range=network.time_range()
    )
    return method.bind(network), origin


def evaluate_command(args: argparse.Namespace) -> None:
    from dlmkit.evaluation import masked_diffusion_nelbo

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    settings = CONFIG["estimator"]
    out = Path(args.output)
    if args.pilot:
        count, seed, kind = settings["pilot_sequences"], settings["pilot_seed"], "pilot"
    elif args.full_split:
        # Every row, with the main seed: kept apart from the fixed-subset
        # comparison (its own records, no verdict).
        count, seed, kind = _load_rows(out).shape[0], settings["seed"], "full"
    else:
        sizing = json.loads((out / "sizing.json").read_text())
        count, seed, kind = sizing["sequences"], settings["seed"], "main"
    rows = _load_rows(out)[:count]
    assert rows.shape[0] == count, (rows.shape, count)
    device = torch.device("cuda")
    model, origin = _model(args.checkpoint, args.weights)
    model = model.to(device).eval()
    block_size = CONFIG["checkpoints"][args.checkpoint]["block_size"]
    generator = torch.Generator(device=device).manual_seed(seed)
    nll: list[float] = []
    tokens: list[int] = []
    start = time.time()
    batch_size = settings["batch_size"]
    for first in range(0, count, batch_size):
        ids = rows[first : first + batch_size].to(device=device, dtype=torch.long)
        target = torch.ones_like(ids, dtype=torch.bool)
        target[:, settings["context_positions"]] = False
        bound = masked_diffusion_nelbo(
            model.model,
            ids,
            method=model.method,
            target_mask=target,
            num_time_samples=settings["num_time_samples"],
            num_replicates=settings["num_replicates"],
            generator=generator,
            t_min=settings["t_min"],
            block_size=block_size,
        )
        nll.extend(bound.sequence_nll.mean(dim=0).tolist())
        tokens.extend(bound.tokens_per_sequence.tolist())
        if first // batch_size % 64 == 0:
            print(f"{args.checkpoint} {kind}: {first + len(ids)}/{count}", flush=True)
    seconds = time.time() - start
    record = {
        "kind": kind,
        "checkpoint": args.checkpoint,
        "origin": origin,
        "block_size": block_size,
        "sequences": count,
        "seed": seed,
        "estimator": settings,
        "data": json.loads((out / "data" / "rows.json").read_text()),
        "code": _commit(),
        "environment": _environment(),
        "seconds": seconds,
        "sequence_nll": nll,
        "tokens_per_sequence": tokens,
    }
    _write(out / RECORDS.name / f"{kind}-{args.checkpoint}.json", record)
    print(json.dumps({"checkpoint": args.checkpoint, "kind": kind, "seconds": seconds}))


def _per_sequence(record: dict[str, Any]) -> list[float]:
    return [
        v / n
        for v, n in zip(
            record["sequence_nll"], record["tokens_per_sequence"], strict=True
        )
    ]


def _spread(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def size_command(args: argparse.Namespace) -> None:
    """The subset size from the pilots' per-sequence spread (only the spread
    is read): the smallest multiple of ``subset_unit`` whose standard error
    of the per-token estimate, in nats (the relative standard error of the
    perplexity, to first order), is at most ``max_relative_standard_error``
    for every checkpoint of the table, capped at the number of rows."""
    settings = CONFIG["estimator"]
    out = Path(args.output)
    unit, limit = settings["subset_unit"], settings["max_relative_standard_error"]
    available = json.loads((out / "data" / "rows.json").read_text())["rows"]
    spreads = {}
    for name, entry in CONFIG["checkpoints"].items():
        if entry["paper_perplexity"] is None:
            continue
        record = json.loads((out / RECORDS.name / f"pilot-{name}.json").read_text())
        spreads[name] = _spread(_per_sequence(record))
    largest = max(spreads.values()) / (1 - settings["t_min"])
    sequences = unit
    while largest / math.sqrt(sequences) > limit and sequences < available:
        sequences += unit
    sequences = min(sequences, available)
    sizing = {
        "pilot_spread_nats": spreads,
        "rule": "smallest multiple of subset_unit with spread / (1 - t_min) / "
        "sqrt(N) <= max_relative_standard_error, capped at the rows available",
        "rows_available": available,
        "sequences": sequences,
        "expected_relative_standard_error": largest / math.sqrt(sequences),
    }
    _write(out / "sizing.json", sizing)
    print(json.dumps(sizing))


def _verdict(relative: float) -> str:
    thresholds = CONFIG["verdict"]
    if abs(relative) <= thresholds["consistent"]:
        return "consistent"
    if abs(relative) <= thresholds["inconclusive"]:
        return "inconclusive"
    return "not reproduced"


def _row(name: str, values: list[float]) -> dict[str, Any]:
    t_min = CONFIG["estimator"]["t_min"]
    target = CONFIG["checkpoints"][name]["paper_perplexity"]
    mean = sum(values) / len(values)
    # The paper's estimate draws t uniformly on [t_min, 1]: its expectation
    # is 1 / (1 - t_min) times the truncated integral that the library's
    # estimate with t_min has.
    paper_scale = mean / (1 - t_min)
    perplexity = math.exp(paper_scale)
    error = _spread(values) / math.sqrt(len(values)) / (1 - t_min)
    row = {
        "checkpoint": name,
        "sequences": len(values),
        "truncated_nelbo": mean,
        "nelbo_paper_scale": paper_scale,
        "perplexity": perplexity,
        "relative_standard_error": error,
        "paper_perplexity": target,
    }
    if target is not None:
        row["relative_difference"] = perplexity / target - 1
        row["verdict"] = _verdict(row["relative_difference"])
    return row


def summarize_command(args: argparse.Namespace) -> None:
    out = Path(args.output)
    unit = CONFIG["estimator"]["subset_unit"]
    primary, prefix = [], []
    for name in CONFIG["checkpoints"]:
        path = out / RECORDS.name / f"main-{name}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        values = _per_sequence(record)
        primary.append({**_row(name, values), "seconds": record["seconds"]})
        if len(values) > unit:
            row = _row(name, values[:unit])
            # Descriptive only: not the subset the sizing rule selected.
            if "verdict" in row:
                row["would_fall_in"] = row.pop("verdict")
            prefix.append(row)
    summary = {"primary": primary, "first_subset_unit_descriptive": prefix}
    _write(out / "summary.json", summary)
    lines = [
        "| Checkpoint | Sequences | Paper | DLMKit | Rel. SE | Rel. diff. | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for title, rows, key in (
        ("", primary, "verdict"),
        (
            "Descriptive: the first subset_unit rows (would fall in; no verdict)",
            prefix,
            "would_fall_in",
        ),
    ):
        if title:
            lines += [
                "",
                title,
                "",
                lines[0].replace("Verdict", "Would fall in"),
                lines[1],
            ]
        for row in rows:
            paper = row["paper_perplexity"]
            lines.append(
                f"| {row['checkpoint']} | {row['sequences']} | "
                f"{'-' if paper is None else paper} | {row['perplexity']:.3f} | "
                f"{100 * row['relative_standard_error']:.2f}% | "
                + (
                    "- | - |"
                    if paper is None
                    else f"{100 * row['relative_difference']:+.2f}% | {row[key]} |"
                )
            )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(OUT))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True, choices=CONFIG["checkpoints"])
    evaluate.add_argument("--weights", help="a directory with one copy per name")
    mode = evaluate.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument(
        "--full-split",
        action="store_true",
        help="every row of the split; not part of the fixed-subset comparison, "
        "written to its own records, no verdict",
    )
    commands.add_parser("size")
    commands.add_parser("summarize")
    args = parser.parse_args()
    {
        "data": data_command,
        "evaluate": evaluate_command,
        "size": size_command,
        "summarize": summarize_command,
    }[args.command](args)


if __name__ == "__main__":
    main()
