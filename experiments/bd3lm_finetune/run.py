"""Fine-tuning the published block-size-1024 BD3-LM OWT checkpoint to block
size 16 with ``BlockDiffusionObjective`` through ``DiffusionLanguageModule``
and Lightning, for one hour on one GPU, and the truncated block-diffusion
NELBO estimate on a fixed validation subset before, during and after it
(Arriola et al., 2025, arXiv:2503.09573v3). A trend check: no value of the
paper is targeted. The settings, seeds and the criterion are those of
config.json; the outcome is summarised in docs/validation/bd3lm.md.

Run from the repository root, one GPU visible:

    RUN="uv run --all-extras python experiments/bd3lm_finetune/run.py"
    CUDA_VISIBLE_DEVICES="" $RUN data
    CUDA_VISIBLE_DEVICES=<gpu> $RUN train --weights <directory>
    CUDA_VISIBLE_DEVICES=<gpu> $RUN evaluate --weights <directory>
    CUDA_VISIBLE_DEVICES="" $RUN summarize
    CUDA_VISIBLE_DEVICES="" $RUN manifest    # only for records without a run id

``data`` builds the training rows: the first ``training_documents``
documents of the training split of ``Skylion007/openwebtext`` (at the
revision in config.json; the shards are read through the Hugging Face cache),
far from its last ``validation_documents``, which are the validation split;
each document encoded with GPT-2's tokenizer without special tokens and
followed by ``<|endoftext|>``; groups of ``documents_per_group`` documents
concatenated and cut into rows of ``sequence_length`` tokens, the remainder of
each group dropped (``dlmkit.data.pack_documents``); then the rows in one
fixed order, a permutation drawn with ``order_seed``. The validation rows are
those of ``experiments/bd3lm_table4`` (its ``data`` command), read from
``--validation-data`` and checked against their SHA-256.

``train`` reads the start checkpoint from ``--weights <directory>/<name>``
(its ``model.safetensors`` checked against config.json), swaps in
``BlockDiffusionObjective(block_size, ClippedUniformTimeSampler(low, high),
resample)`` and trains it with ``DiffusionLanguageModule`` (AdamW, linear
warmup then a constant rate, the per-step seeds derived from ``seed``) under
Lightning, ``micro_batch_size`` rows per micro-batch and
``global_batch_size`` rows per optimizer step, the rows in their fixed order,
position 0 of each row as context (``labels`` of -100), until
``budget_minutes`` of training have passed (Lightning's ``max_time``). Every
micro-batch loss is recorded, and the weights are saved every
``snapshot_every`` optimizer steps and at the end (``save_pretrained``).
A non-finite loss is recorded as ``null`` and listed in
``non_finite_micro_losses``. After training (outside the timed budget) the
record gets each snapshot's SHA-256 and a run identifier, which is also
written into each snapshot directory (``run.json``).

``evaluate`` estimates the block-diffusion NELBO truncated at ``t_min``
(``masked_diffusion_nelbo`` with ``block_size``, ``t_min`` and
``num_replicates`` independent replicates; with ``t_min > 0`` it is not an
upper bound on the negative log-likelihood)
on the first ``sequences`` validation rows, position 0 as context, in
float32 with TF32 off, with one generator seeded with ``seed`` for every
model, so every model sees the same times and masks: the start checkpoint
(with the fine-tuning objective swapped in), each saved snapshot, and the
published block-size-16 checkpoint as a reference without a verdict. Each
record names the checkpoint's or snapshot's SHA-256, the snapshot's run
identifier, and the SHA-256 of the validation rows and of the subset. The
training record also names why training stopped (``termination``).

``summarize`` writes the curve and the verdict of the criterion in
config.json: every recorded micro-batch loss finite; the mean per-step loss
over the last ``training_fraction`` of the optimizer steps below that over
the first by more than ``training_standard_errors`` standard errors of the
difference; and the estimate after training below the estimate before by
more than ``validation_standard_errors`` standard errors of the difference,
each side's standard error being that of its replicates (sd / sqrt(R)),
combined as for independent estimates. It gives no verdict (and exits with
status 2) unless the records belong to one complete training run: not
shortened; stopped by the time limit (the last completed step plus the
longest step interval reaches the budget, and the recorded termination
reason, when there is one, is the time limit); the training settings, start
checkpoint and data settings of config.json; steps numbered 1 to the final
one, each with its micro-batch losses and their mean, and the incomplete
last accumulation apart; a snapshot of the final step; every evaluation
record present with the validation settings of config.json; and, for a
training record with a run identifier, every evaluation record naming the
validation rows of config.json and the same subset, and each snapshot
evaluation the training record's snapshot hash and run identifier. A
training record without a run identifier needs ``manifest.json``, which
``manifest`` writes once: the SHA-256 of each listed snapshot and of every
record file present. It ties those files to one another; that the training
run saved those snapshots is not shown by it, and the summary lists it,
with the other bindings that could not be verified.

``--max-minutes`` and ``--max-steps`` shorten ``train`` for a check of the
pipeline and the memory; ``summarize`` gives such a run no verdict. Every
record goes to the git-ignored outputs/bd3lm_finetune/ (``--output``
changes it); local paths are not written.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
OUT = ROOT / "outputs" / "bd3lm_finetune"
RECORDS = OUT / "records"
VALIDATION_DATA = ROOT / "outputs" / "bd3lm_table4" / "data"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_rows(rows: torch.Tensor) -> str:
    return hashlib.sha256(rows.numpy().tobytes()).hexdigest()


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
    try:
        import lightning

        info["lightning"] = lightning.__version__
    except ImportError:
        pass
    return info


# --- data ---------------------------------------------------------------------------


def _shard_path(shard: int) -> str:
    from huggingface_hub import hf_hub_download

    data = CONFIG["data"]
    name = f"{data['config']}/train-{shard:05d}-of-{data['shards']:05d}.parquet"
    return hf_hub_download(
        data["repository"], name, repo_type="dataset", revision=data["revision"]
    )


def _training_documents() -> tuple[list[str], int]:
    """The first ``training_documents`` documents of the training split, in
    the split's order, and the number of documents in the split."""
    import pyarrow.parquet as pq

    data = CONFIG["data"]
    wanted = data["training_documents"]
    total = sum(
        pq.ParquetFile(_shard_path(shard)).metadata.num_rows
        for shard in range(data["shards"])
    )
    assert wanted <= total - data["validation_documents"], (wanted, total)
    documents: list[str] = []
    for shard in range(data["shards"]):
        path = _shard_path(shard)
        documents += pq.read_table(path, columns=["text"]).column("text").to_pylist()
        if len(documents) >= wanted:
            break
    return documents[:wanted], total


def data_command(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from dlmkit.data import pack_documents, tokenize_documents

    data = CONFIG["data"]
    documents, total = _training_documents()
    tokenizer = AutoTokenizer.from_pretrained(
        data["tokenizer"], revision=data["tokenizer_revision"]
    )
    eos, group = data["eos_token_id"], data["documents_per_group"]
    assert tokenizer is not None and tokenizer.eos_token_id == eos
    pieces: list[torch.Tensor] = []
    for start in range(0, len(documents), group):
        ids = tokenize_documents(tokenizer, documents[start : start + group])
        packed = pack_documents(ids, data["sequence_length"], separator_id=eos)
        if packed.sequences:
            pieces.append(torch.tensor(packed.sequences, dtype=torch.int32))
    rows = torch.cat(pieces)
    order = torch.randperm(
        rows.shape[0], generator=torch.Generator().manual_seed(data["order_seed"])
    )
    rows = rows[order].contiguous()
    out = Path(args.output) / "data"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(rows, out / "train-rows.pt")
    record = {
        "data": data,
        "documents_in_split": total,
        "documents": len(documents),
        "rows": int(rows.shape[0]),
        "rows_sha256": _sha256_rows(rows),
        "first_row_head": rows[0, :16].tolist(),
    }
    _write(out / "train-rows.json", record)
    print(json.dumps(record))


def _training_rows(out: Path) -> torch.Tensor:
    record = json.loads((out / "data" / "train-rows.json").read_text())
    rows = torch.load(out / "data" / "train-rows.pt")
    assert record["data"] == CONFIG["data"], "rows built with other data settings"
    assert _sha256_rows(rows) == record["rows_sha256"], "the training rows changed"
    return rows


def _validation_rows(directory: Path) -> torch.Tensor:
    rows = torch.load(directory / "rows.pt")
    expected = CONFIG["validation"]["rows_sha256"]
    assert _sha256_rows(rows) == expected, "other validation rows"
    return rows


# --- models -------------------------------------------------------------------------


def _objective() -> Any:
    from dlmkit.objectives import BlockDiffusionObjective
    from dlmkit.schedules import ClippedUniformTimeSampler

    settings = CONFIG["objective"]
    return BlockDiffusionObjective(
        settings["block_size"],
        ClippedUniformTimeSampler(settings["clip_low"], settings["clip_high"]),
        resample=settings["resample"],
    )


def _published(entry: dict[str, Any], weights: str) -> tuple[Any, dict[str, Any]]:
    from dlmkit.models import DiffusionLanguageModel

    directory = Path(weights) / entry["name"]
    digest = _sha256_file(directory / "model.safetensors")
    assert digest == entry["model_sha256"], f"{entry['name']}: another file"
    model = DiffusionLanguageModel.from_pretrained(directory, dtype=torch.float32)
    assert model.objective.block_size == entry["block_size"], entry["name"]
    origin = {
        "name": entry["name"],
        "repository": entry["repository"],
        "revision": entry["revision"],
        "model_sha256": digest,
    }
    return model, origin


# --- training -----------------------------------------------------------------------


class _Rows:
    """Micro-batches of the training rows in their order: ``input_ids`` and
    ``labels`` with -100 at the context positions. Not a ``DataLoader``: the
    rows are already in memory and in order."""

    def __init__(self, rows: torch.Tensor, micro_batch_size: int) -> None:
        self.rows = rows
        self.micro_batch_size = micro_batch_size

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        context = CONFIG["objective"]["context_positions"]
        for first in range(0, self.rows.shape[0], self.micro_batch_size):
            ids = self.rows[first : first + self.micro_batch_size].long()
            if ids.shape[0] < self.micro_batch_size:
                return
            labels = ids.clone()
            labels[:, context] = -100
            yield {"input_ids": ids, "labels": labels}


def _termination(trainer: Any, max_steps: int | None) -> str:
    """Why training stopped: ``"time_limit"`` (Lightning's timer ran out),
    ``"max_steps"``, or ``"other"`` (for example the rows ran out)."""
    from lightning.pytorch.callbacks import Timer

    for callback in trainer.callbacks:
        if isinstance(callback, Timer):
            remaining = callback.time_remaining("train")
            if remaining is not None and remaining <= 0:
                return "time_limit"
    if max_steps is not None and trainer.global_step >= max_steps:
        return "max_steps"
    return "other"


def train_command(args: argparse.Namespace) -> None:
    import lightning as L

    from dlmkit.training import DiffusionLanguageModule

    settings = CONFIG["training"]
    out = Path(args.output)
    rows = _training_rows(out)
    micro, total = settings["micro_batch_size"], settings["global_batch_size"]
    assert total % micro == 0, (total, micro)
    accumulation = total // micro
    model, origin = _published(CONFIG["start"], args.weights)
    model.swap(objective=_objective())
    snapshots = out / "snapshots"
    run_id = uuid.uuid4().hex

    class Module(DiffusionLanguageModule):
        """Keeps the loss of every micro-batch (detached, on the device)."""

        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            self.micro_losses: list[torch.Tensor] = []

        def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            loss = super().training_step(batch, batch_idx)
            self.micro_losses.append(loss.detach().float())
            return loss

    class Recorder(L.Callback):
        """The learning rate of each optimizer step, the micro-batches that
        made it, and the snapshots every ``snapshot_every`` steps."""

        def __init__(self) -> None:
            self.steps: list[dict[str, Any]] = []
            self.saved: list[dict[str, Any]] = []
            self.used = 0
            self.start = 0.0
            self.rates: list[float] = []

        def on_train_start(self, trainer: L.Trainer, pl_module: Any) -> None:
            self.start = time.time()

        def on_before_optimizer_step(
            self, trainer: L.Trainer, pl_module: Any, optimizer: Any
        ) -> None:
            self.rates.append(float(optimizer.param_groups[0]["lr"]))

        def on_train_batch_end(
            self,
            trainer: L.Trainer,
            pl_module: Any,
            outputs: Any,
            batch: Any,
            batch_idx: int,
        ) -> None:
            step = trainer.global_step
            if step == len(self.steps):
                return
            assert step == len(self.steps) + 1, (step, len(self.steps))
            self.steps.append(
                {
                    "step": step,
                    "micro_batches": len(pl_module.micro_losses) - self.used,
                    "lr": self.rates[-1],
                    "seconds": time.time() - self.start,
                }
            )
            self.used = len(pl_module.micro_losses)
            if step % settings["snapshot_every"] == 0:
                self.save(pl_module, step)

        def save(self, pl_module: Any, step: int) -> None:
            began = time.time()
            pl_module.model.save_pretrained(snapshots / f"step-{step:05d}")
            self.saved.append({"step": step, "seconds_to_save": time.time() - began})

    module = Module(
        model,
        seed=settings["seed"],
        val_seed=None,
        learning_rate=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        betas=tuple(settings["betas"]),
        eps=settings["eps"],
        warmup_steps=settings["warmup_steps"],
    )
    recorder = Recorder()
    minutes = (
        settings["budget_minutes"] if args.max_minutes is None else args.max_minutes
    )
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision=settings["precision"],
        max_time={"minutes": minutes},
        max_steps=-1 if args.max_steps is None else args.max_steps,
        max_epochs=1,
        accumulate_grad_batches=accumulation,
        gradient_clip_val=settings["gradient_clip_val"],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[recorder],
    )
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    trainer.fit(module, train_dataloaders=_Rows(rows, micro))
    fit_seconds = time.time() - began
    termination = _termination(trainer, args.max_steps)
    raw = torch.stack(module.micro_losses).cpu().tolist()
    losses, non_finite = json_safe_losses(raw)
    steps = recorder.steps
    position = 0
    for row in steps:
        count = row["micro_batches"]
        values = raw[position : position + count]
        mean = sum(values) / count
        row["loss"] = mean if math.isfinite(mean) else None
        position += count
    final = trainer.global_step
    if final > 0 and (not recorder.saved or recorder.saved[-1]["step"] != final):
        recorder.save(module, final)
    # Outside the timed training: bind each snapshot to this run.
    for saved in recorder.saved:
        directory = snapshots / f"step-{saved['step']:05d}"
        saved["model_sha256"] = _sha256_file(directory / "model.safetensors")
        _write(directory / "run.json", {"run_id": run_id, "step": saved["step"]})
    record = {
        "run_id": run_id,
        "start": origin,
        "objective": CONFIG["objective"],
        "training": settings,
        "budget_minutes": minutes,
        "max_steps": args.max_steps,
        "accumulate_grad_batches": accumulation,
        "data": json.loads((out / "data" / "train-rows.json").read_text()),
        "code": _commit(),
        "environment": _environment(),
        "fit_seconds": fit_seconds,
        "termination": termination,
        "training_seconds": steps[-1]["seconds"] if steps else None,
        "optimizer_steps": final,
        "rows_in_completed_steps": position * micro,
        "rows_drawn": len(raw) * micro,
        "micro_losses": losses,
        "all_micro_losses_finite": not non_finite,
        "non_finite_micro_losses": non_finite,
        "micro_losses_after_last_step": losses[position:],
        "steps": steps,
        "snapshots": recorder.saved,
        "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    _write(out / RECORDS.name / "train.json", record)
    print(
        json.dumps(
            {
                "optimizer_steps": final,
                "fit_seconds": fit_seconds,
                "peak_memory_allocated_bytes": record["peak_memory_allocated_bytes"],
            }
        )
    )


# --- evaluation ---------------------------------------------------------------------


def _bound(model: Any, rows: torch.Tensor) -> dict[str, Any]:
    from dlmkit.evaluation import masked_diffusion_nelbo

    settings = CONFIG["validation"]
    device = torch.device("cuda")
    model = model.to(device).eval()
    generator = torch.Generator(device=device).manual_seed(settings["seed"])
    replicates = settings["num_replicates"]
    totals = torch.zeros(replicates, dtype=torch.float64)
    per_sequence: list[float] = []
    tokens = 0
    batch_size = settings["batch_size"]
    for first in range(0, rows.shape[0], batch_size):
        ids = rows[first : first + batch_size].to(device=device, dtype=torch.long)
        target = torch.ones_like(ids, dtype=torch.bool)
        target[:, settings["context_positions"]] = False
        bound = masked_diffusion_nelbo(
            model,
            ids,
            target_mask=target,
            num_time_samples=settings["num_time_samples"],
            num_replicates=replicates,
            generator=generator,
            t_min=settings["t_min"],
            block_size=settings["block_size"],
        )
        totals += bound.sequence_nll.sum(dim=1).cpu()
        per_sequence.extend(bound.per_sequence.tolist())
        tokens += bound.num_tokens
    values = (totals / tokens).tolist()
    mean = sum(values) / replicates
    spread = math.sqrt(sum((v - mean) ** 2 for v in values) / (replicates - 1))
    return {
        "truncated_nelbo": mean,
        "standard_error": spread / math.sqrt(replicates),
        "replicates": values,
        "tokens": tokens,
        "per_sequence": per_sequence,
    }


def _snapshot_names(out: Path) -> list[str]:
    return sorted(p.name for p in (out / "snapshots").glob("step-*") if p.is_dir())


def evaluate_command(args: argparse.Namespace) -> None:
    from dlmkit.models import DiffusionLanguageModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(args.output)
    settings = CONFIG["validation"]
    rows = _validation_rows(Path(args.validation_data))[: settings["sequences"]]
    assert rows.shape[0] == settings["sequences"], rows.shape
    rows_sha256 = settings["rows_sha256"]  # checked by _validation_rows
    subset_sha256 = _sha256_rows(rows.contiguous())
    names = args.names or ["start", *_snapshot_names(out), "reference"]
    for name in names:
        if name == "start":
            model, origin = _published(CONFIG["start"], args.weights)
            model.swap(objective=_objective())
        elif name == "reference":
            model, origin = _published(CONFIG["reference"], args.weights)
        else:
            directory = out / "snapshots" / name
            model = DiffusionLanguageModel.from_pretrained(
                directory, dtype=torch.float32
            )
            origin = {
                "snapshot": name,
                "model_sha256": _sha256_file(directory / "model.safetensors"),
            }
            run = directory / "run.json"
            if run.exists():
                origin["run_id"] = json.loads(run.read_text())["run_id"]
        torch.cuda.reset_peak_memory_stats()
        began = time.time()
        result = _bound(model, rows)
        record = {
            "name": name,
            "origin": origin,
            "validation": settings,
            "validation_rows_sha256": rows_sha256,
            "validation_subset_sha256": subset_sha256,
            "code": _commit(),
            "environment": _environment(),
            "seconds": time.time() - began,
            "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            **result,
        }
        _write(out / RECORDS.name / f"eval-{name}.json", record)
        print(
            json.dumps(
                {
                    "name": name,
                    "truncated_nelbo": result["truncated_nelbo"],
                    "standard_error": result["standard_error"],
                    "seconds": record["seconds"],
                }
            ),
            flush=True,
        )
        del model
        torch.cuda.empty_cache()


# --- summary ------------------------------------------------------------------------


def json_safe_losses(values: list[float]) -> tuple[list[float | None], list[int]]:
    """The losses with ``None`` in place of each non-finite value (JSON has no
    NaN or infinity), and the indices of those values."""
    safe: list[float | None] = []
    non_finite: list[int] = []
    for index, value in enumerate(values):
        if math.isfinite(value):
            safe.append(value)
        else:
            safe.append(None)
            non_finite.append(index)
    return safe, non_finite


def _snapshot_name(step: int) -> str:
    return f"step-{step:05d}"


def write_manifest(out: Path) -> dict[str, Any]:
    """For a training record without a run identifier: the SHA-256 of every
    snapshot it lists and of every record file present, which ties those
    files to one another (not to the training run). Refuses to replace an
    existing manifest."""
    records = out / RECORDS.name
    path = out / "manifest.json"
    if path.exists():
        raise SystemExit(f"{path.name} exists; it is not replaced")
    train = json.loads((records / "train.json").read_text())
    manifest = {
        "note": "written after the run, from the files present at that time",
        "snapshots": {
            _snapshot_name(saved["step"]): {
                "step": saved["step"],
                "model_sha256": _sha256_file(
                    out
                    / "snapshots"
                    / _snapshot_name(saved["step"])
                    / "model.safetensors"
                ),
            }
            for saved in train["snapshots"]
        },
        "records": {p.name: _sha256_file(p) for p in sorted(records.glob("*.json"))},
    }
    _write(path, manifest)
    return manifest


MEAN_TOLERANCE = 1e-12
"""Relative tolerance between a recorded per-step loss and the mean of its
micro-batch losses. Both come from the same float64 values summed in the same
order, and JSON keeps float64 exactly, so only a different record gives a
larger difference."""


def _run_checks(train: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """The training record alone: complete, not shortened, with the settings
    and provenance of config.json."""
    verified: list[str] = []
    unverifiable: list[str] = []
    refusals: list[str] = []
    settings = CONFIG["training"]
    budget = settings["budget_minutes"] * 60
    if train.get("max_steps") is not None:
        refusals.append(f"a shortened run: max_steps {train['max_steps']}")
    if train.get("budget_minutes") != settings["budget_minutes"]:
        refusals.append(
            f"a shortened run: {train.get('budget_minutes')} minutes, not "
            f"{settings['budget_minutes']}"
        )
    if (
        train.get("training") != settings
        or train.get("objective") != CONFIG["objective"]
    ):
        refusals.append("the training record's settings are not those of config.json")
    start = train.get("start") or {}
    if start.get("model_sha256") != CONFIG["start"]["model_sha256"]:
        refusals.append(
            "the training record's start checkpoint is not that of config.json"
        )
    else:
        verified.append("training started from the checkpoint hash of config.json")
    data = (train.get("data") or {}).get("data")
    if data != CONFIG["data"]:
        refusals.append(
            "the training record's data settings are not those of config.json"
        )
    else:
        verified.append(
            "the training rows were built with the data settings of config.json"
        )

    # The loss record: contiguous steps, each with its micro-batches, the
    # incomplete last accumulation apart.
    accumulation = settings["global_batch_size"] // settings["micro_batch_size"]
    steps = train.get("steps") or []
    losses = train.get("micro_losses") or []
    tail = train.get("micro_losses_after_last_step")
    final = train.get("optimizer_steps")
    complete = True
    if not steps or [row.get("step") for row in steps] != list(
        range(1, len(steps) + 1)
    ):
        refusals.append("the optimizer steps are not numbered 1, 2, ... without a gap")
        complete = False
    elif final != len(steps):
        refusals.append(f"{len(steps)} steps recorded, optimizer_steps {final}")
        complete = False
    if any(row.get("micro_batches") != accumulation for row in steps):
        refusals.append(f"a step without its {accumulation} micro-batch losses")
        complete = False
    if not isinstance(tail, list) or len(tail) >= accumulation:
        refusals.append("the incomplete last accumulation is not recorded apart")
        complete = False
    elif len(losses) != len(steps) * accumulation + len(tail) or (
        tail and losses[-len(tail) :] != tail
    ):
        refusals.append("the micro-batch losses do not cover the steps and the tail")
        complete = False
    if complete:
        for index, row in enumerate(steps):
            values = losses[index * accumulation : (index + 1) * accumulation]
            if None in values or row.get("loss") is None:
                if not (None in values and row.get("loss") is None):
                    refusals.append(f"step {row['step']}: mean and losses disagree")
                continue
            mean = sum(values) / accumulation
            if abs(mean - row["loss"]) > MEAN_TOLERANCE * abs(mean):
                refusals.append(f"step {row['step']}: mean and losses disagree")
        verified.append(
            "the loss record: steps 1 to the final one, each with its micro-batch "
            "losses and their mean, and the incomplete tail apart"
        )

    # The duration: Lightning's timer stops at the first micro-batch that ends
    # after the limit, so the last completed step ends at most one step
    # interval (the longest recorded, snapshot saves included) before it.
    seconds = [row.get("seconds") for row in steps]
    if complete and all(isinstance(v, (int, float)) for v in seconds):
        intervals = [b - a for a, b in zip([0.0, *seconds], seconds, strict=False)]
        reached = seconds[-1] + max(intervals) >= budget
        if not reached:
            refusals.append(
                f"training stopped before the time limit: last step at "
                f"{seconds[-1]:.0f} s, longest step {max(intervals):.0f} s, limit "
                f"{budget} s"
            )
        else:
            verified.append(
                "the time limit was reached: last completed step plus the longest "
                "step interval is at least the budget"
            )
    elif complete:
        refusals.append("the steps' times are not recorded")
    termination = train.get("termination")
    if termination is None:
        unverifiable.append(
            "the termination reason (not in the training record; the duration "
            "check stands in for it)"
        )
    elif termination != "time_limit":
        refusals.append(f"termination reason {termination!r}, not the time limit")
    else:
        verified.append("the recorded termination reason is the time limit")
    return verified, unverifiable, refusals


def _bindings(
    out: Path, train: dict[str, Any], evaluations: dict[str, dict[str, Any]]
) -> tuple[list[str], list[str], list[str]]:
    """What binds the records to one complete training run: the bindings
    verified, those that cannot be verified from the records, and the reasons
    to give no verdict."""
    verified, unverifiable, refusals = _run_checks(train)
    saved = train.get("snapshots") or []
    final = train.get("optimizer_steps")
    if not saved or saved[-1]["step"] != final:
        refusals.append(f"no snapshot of the final step {final}")
    else:
        verified.append(f"the last snapshot is the final step {final}")
    names = ["start", *(_snapshot_name(s["step"]) for s in saved), "reference"]
    missing = [name for name in names if name not in evaluations]
    if missing:
        refusals.append(f"evaluation records missing: {', '.join(missing)}")
        return verified, unverifiable, refusals
    for name in names:
        if evaluations[name].get("validation") != CONFIG["validation"]:
            refusals.append(f"eval-{name}: other validation settings")
    verified.append(
        "every evaluation record has the validation settings of config.json"
    )
    for name, key in (("start", "start"), ("reference", "reference")):
        if (
            evaluations[name]["origin"].get("model_sha256")
            != CONFIG[key]["model_sha256"]
        ):
            refusals.append(f"eval-{name}: another checkpoint")
    verified.append("start and reference: the checkpoints' hashes of config.json")
    snapshot_names = names[1:-1]
    expected_rows = CONFIG["validation"]["rows_sha256"]
    rows = {name: evaluations[name].get("validation_rows_sha256") for name in names}
    subsets = {
        name: evaluations[name].get("validation_subset_sha256") for name in names
    }

    if train.get("run_id"):
        # Records that carry a run identifier: every binding is required.
        for name in names:
            if rows[name] is None or subsets[name] is None:
                refusals.append(f"eval-{name}: a validation rows hash is missing")
            elif rows[name] != expected_rows:
                refusals.append(f"eval-{name}: other validation rows")
        if len({v for v in subsets.values() if v is not None}) > 1:
            refusals.append("the evaluation records name different validation subsets")
        verified.append(
            "every evaluation record names the validation rows of config.json and "
            "the same subset"
        )
        for entry in saved:
            name = _snapshot_name(entry["step"])
            origin = evaluations[name]["origin"]
            if "model_sha256" not in entry:
                refusals.append(f"the training record holds no hash of {name}")
            elif origin.get("model_sha256") != entry["model_sha256"]:
                refusals.append(f"eval-{name}: not the snapshot of this run (hash)")
            if origin.get("run_id") != train["run_id"]:
                refusals.append(f"eval-{name}: not the snapshot of this run (run id)")
        verified.append(
            "each snapshot evaluation: the training record's snapshot hash and run id"
        )
        return verified, unverifiable, refusals

    # Records without a run identifier: bound by manifest.json only.
    mixed = [n for n in snapshot_names if "run_id" in evaluations[n]["origin"]]
    if mixed:
        refusals.append(
            "a training record without a run id with evaluation records that "
            f"carry one ({', '.join(mixed)})"
        )
    for name in names:
        if rows[name] is not None and rows[name] != expected_rows:
            refusals.append(f"eval-{name}: other validation rows")
    if len({v for v in subsets.values() if v is not None}) > 1:
        refusals.append("the evaluation records name different validation subsets")
    unrecorded = [name for name in names if rows[name] is None]
    if unrecorded:
        unverifiable.append(
            "the validation rows' hash is not in the evaluation records of "
            f"{', '.join(unrecorded)} (the evaluating code checks it before "
            "estimating; that check is not recorded)"
        )
    manifest_path = out / "manifest.json"
    if not manifest_path.exists():
        refusals.append(
            "the evaluation records are not bound to the training run: the training "
            "record holds no run id, and there is no manifest.json"
        )
        return verified, unverifiable, refusals
    manifest = json.loads(manifest_path.read_text())
    records = out / RECORDS.name
    for file_name, digest in manifest["records"].items():
        path = records / file_name
        if not path.exists() or _sha256_file(path) != digest:
            refusals.append(f"{file_name} changed since the manifest was written")
    listed = [n for n in names if f"eval-{n}.json" not in manifest["records"]]
    if "train.json" not in manifest["records"] or listed:
        refusals.append("the manifest does not cover every record used")
    if sorted(manifest["snapshots"]) != sorted(snapshot_names):
        refusals.append("the manifest's snapshots are not those of the training record")
    else:
        for name in snapshot_names:
            if (
                evaluations[name]["origin"].get("model_sha256")
                != manifest["snapshots"][name]["model_sha256"]
            ):
                refusals.append(f"eval-{name}: not the snapshot file of the manifest")
    verified.append(
        "the record files are those the manifest hashed, and each snapshot "
        "evaluation names the hash the manifest holds for that snapshot's file"
    )
    unverifiable.append(
        "that the snapshot files are those this training run saved: the training "
        "record holds no snapshot hashes or run id, and the manifest ties the files "
        "present when it was written to one another, not to the run"
    )
    return verified, unverifiable, refusals


def _mean_and_error(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(variance / len(values))


def _paper_scale_perplexity(value: float) -> float:
    return math.exp(value / (1 - CONFIG["validation"]["t_min"]))


def summarize(out: Path) -> dict[str, Any]:
    """The summary of the records under ``out``: the curve and the verdict, or,
    when the records are not bound to one complete training run, no verdict
    (``criterion_met`` None) and the reasons."""
    records = out / RECORDS.name
    train = json.loads((records / "train.json").read_text())
    evaluations = {
        p.name[len("eval-") : -len(".json")]: json.loads(p.read_text())
        for p in records.glob("eval-*.json")
    }
    verified, unverifiable, refusals = _bindings(out, train, evaluations)
    bindings = {"verified": verified, "not_verifiable": unverifiable}
    if refusals:
        return {"criterion_met": None, "no_verdict": refusals, "bindings": bindings}
    criterion = CONFIG["criterion"]
    steps = train["steps"]
    micro = train["training"]["micro_batch_size"]
    rows_per_step = train["training"]["global_batch_size"]
    completed = sum(s["micro_batches"] for s in steps)
    curve: list[dict[str, Any]] = []
    for name, step in [("start", 0)] + [
        (_snapshot_name(s["step"]), s["step"]) for s in train["snapshots"]
    ]:
        record = evaluations[name]
        curve.append(
            {
                "name": name,
                "step": step,
                "rows_seen": step * rows_per_step,
                "truncated_nelbo": record["truncated_nelbo"],
                "standard_error": record["standard_error"],
                "paper_scale_perplexity": _paper_scale_perplexity(
                    record["truncated_nelbo"]
                ),
            }
        )
    before, after = evaluations["start"], evaluations[curve[-1]["name"]]
    decrease = before["truncated_nelbo"] - after["truncated_nelbo"]
    error = math.hypot(before["standard_error"], after["standard_error"])
    paired = [
        b - a for b, a in zip(before["replicates"], after["replicates"], strict=True)
    ]
    _, paired_error = _mean_and_error(paired)
    validation_met = decrease > criterion["validation_standard_errors"] * error

    losses = train["micro_losses"]
    finite = bool(train.get("all_micro_losses_finite", True)) and all(
        v is not None and math.isfinite(v) for v in losses
    )
    per_step = [s["loss"] for s in steps]
    count = max(2, math.floor(criterion["training_fraction"] * len(per_step)))
    first = last = training_decrease = training_error = None
    decreasing = False
    if finite and None not in per_step and len(per_step) >= 2 * count:
        first, first_error = _mean_and_error(per_step[:count])
        last, last_error = _mean_and_error(per_step[-count:])
        training_decrease = first - last
        training_error = math.hypot(first_error, last_error)
        decreasing = (
            training_decrease > criterion["training_standard_errors"] * training_error
        )
    reference = evaluations["reference"]
    return {
        "optimizer_steps": train["optimizer_steps"],
        "training_seconds": train["training_seconds"],
        "rows_in_completed_steps": completed * micro,
        "rows_drawn_including_incomplete_step": len(losses) * micro,
        "peak_memory_allocated_bytes": train["peak_memory_allocated_bytes"],
        "quantity": "truncated NELBO estimate, t in [t_min, 1] (not a bound)",
        "curve": curve,
        "validation": {
            "before": before["truncated_nelbo"],
            "before_standard_error": before["standard_error"],
            "after": after["truncated_nelbo"],
            "after_standard_error": after["standard_error"],
            "decrease": decrease,
            "standard_error_of_decrease": error,
            "paired_standard_error_of_decrease": paired_error,
            "met": validation_met,
        },
        "training": {
            "micro_losses": len(losses),
            "all_finite": finite,
            "steps_per_part": count,
            "first_mean": first,
            "last_mean": last,
            "decrease": training_decrease,
            "standard_error_of_decrease": training_error,
            "met": finite and decreasing,
        },
        "criterion_met": validation_met and finite and decreasing,
        "bindings": bindings,
        "reference": {
            "name": CONFIG["reference"]["name"],
            "truncated_nelbo": reference["truncated_nelbo"],
            "standard_error": reference["standard_error"],
            "paper_scale_perplexity": _paper_scale_perplexity(
                reference["truncated_nelbo"]
            ),
        },
    }


def _summary_lines(summary: dict[str, Any]) -> list[str]:
    if summary["criterion_met"] is None:
        return ["No verdict:", *(f"- {reason}" for reason in summary["no_verdict"])]
    lines = [
        "| Weights | Step | Rows seen | Truncated NELBO estimate (nats/token) | "
        "Replicate SE | exp(estimate / (1 - t_min)) |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary["curve"]:
        lines.append(
            f"| {row['name']} | {row['step']} | {row['rows_seen']} | "
            f"{row['truncated_nelbo']:.4f} | {row['standard_error']:.4f} | "
            f"{row['paper_scale_perplexity']:.2f} |"
        )
    ref = summary["reference"]
    lines.append(
        f"| {ref['name']} (reference) | - | - | {ref['truncated_nelbo']:.4f} | "
        f"{ref['standard_error']:.4f} | {ref['paper_scale_perplexity']:.2f} |"
    )
    v, t = summary["validation"], summary["training"]
    lines += [
        "",
        f"Rows in completed optimizer steps: {summary['rows_in_completed_steps']}; "
        "drawn, including the incomplete last step: "
        f"{summary['rows_drawn_including_incomplete_step']}",
        f"Validation: decrease {v['decrease']:.4f} nats, "
        f"SE {v['standard_error_of_decrease']:.4f}"
        f" (paired {v['paired_standard_error_of_decrease']:.4f}); met: {v['met']}",
        f"Training: finite {t['all_finite']}; first and last {t['steps_per_part']} "
        f"steps {t['first_mean']}, {t['last_mean']}; decrease {t['decrease']}, "
        f"SE {t['standard_error_of_decrease']}; met: {t['met']}",
        f"Criterion met: {summary['criterion_met']}",
        "",
        "Bindings verified:",
        *(f"- {item}" for item in summary["bindings"]["verified"]),
        "Bindings not verifiable from the records:",
        *(f"- {item}" for item in summary["bindings"]["not_verifiable"] or ["none"]),
    ]
    return lines


def summarize_command(args: argparse.Namespace) -> None:
    out = Path(args.output)
    summary = summarize(out)
    lines = _summary_lines(summary)
    _write(out / "summary.json", summary)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if summary["criterion_met"] is None:
        sys.exit(2)


def manifest_command(args: argparse.Namespace) -> None:
    manifest = write_manifest(Path(args.output))
    print(json.dumps(manifest, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(OUT))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data")
    train = commands.add_parser("train")
    train.add_argument("--weights", required=True, help="one copy per name")
    train.add_argument(
        "--max-minutes", type=float, help="a shorter budget, for a pipeline check"
    )
    train.add_argument(
        "--max-steps", type=int, help="a step limit, for a pipeline check"
    )
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--weights", required=True, help="one copy per name")
    evaluate.add_argument("--validation-data", default=str(VALIDATION_DATA))
    evaluate.add_argument(
        "names",
        nargs="*",
        help="start, reference or a snapshot (step-NNNNN); all by default",
    )
    commands.add_parser("summarize")
    commands.add_parser(
        "manifest",
        help="hash the snapshots and records present, for a training record "
        "without a run id; ties those files to one another, not to the run",
    )
    args = parser.parse_args()
    {
        "data": data_command,
        "train": train_command,
        "evaluate": evaluate_command,
        "summarize": summarize_command,
        "manifest": manifest_command,
    }[args.command](args)


if __name__ == "__main__":
    main()
