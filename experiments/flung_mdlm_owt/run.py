"""FLUNG against MDLM on OpenWebText with the same backbone, data, batch,
optimiser and number of steps: the registration is README.md, the constants
config.json, the rule rule.py.

Run from the repository root. The script selects no device of its own: the
commands that need a GPU use ``cuda`` (the one device the environment
exposes) and refuse to run without one; ``data``, ``judge`` and ``smoke``
run on the CPU.

    RUN="uv run --locked python experiments/flung_mdlm_owt/run.py"
    RUN_DATA="uv run --locked --extra datasets python experiments/flung_mdlm_owt/run.py"
    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 $RUN_DATA data
    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 $RUN smoke
    CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN probe
    # done once, before any training run: max_steps set from the probe, committed
    CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN train --arm flung
    CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN train --arm mdlm
    CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN sample --arm flung
    CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN sample --arm mdlm
    CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN score
    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 $RUN judge

``data`` reads the pinned OpenWebText snapshot from the Hugging Face cache
(with pyarrow, from the extra ``datasets``), one shard at a time, and writes
the training rows (the first ``train_documents`` documents) and the reference
rows (drawn from the last ``held_out_documents``). ``probe``
times training steps and one sampling chunk of each arm on random ids and
writes the timings and the step count that fits ``1 - probe_margin`` of
``budget_hours`` (outputs only). ``train`` refuses while ``training.max_steps`` is not a
positive integer or the code under ``src``, this directory and
``uv.lock`` differs from the commit; it saves a checkpoint every
``checkpoint_every`` steps and, run again, continues from the last one; it
ends by saving the moving average of the weights. ``sample`` and ``score``
write one record per chunk and skip the chunks already written, so a failed
command is run again as it is. ``judge`` writes the judgement once. Every
output records a hash of what it was made from (the rows: the data
configuration; a trained arm: the rows, the data, the arm's model and the
training settings, and its saved model's hash; samples: that model and the
sampling settings; scores: the ids and the scoring settings) and is reused
only if it matches; otherwise the command stops and names the output to
remove.

Every record goes to the git-ignored outputs/flung_mdlm_owt/ (``--output``
changes it). Records are written to a temporary file and renamed, except the
training log, which is appended to and cut back to the checkpoint's step when
training continues. They hold
the library versions and the GPU model, and no host name, path or device
index; only the probe's records hold timings.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import deque
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
RECORDS = ROOT / "outputs" / "flung_mdlm_owt"
CLEAN_PATHS = ("src", "experiments/flung_mdlm_owt", "uv.lock")
STAND_IN_SCORER = Path("tests") / "golden" / "evaluation" / "scorer"
ARMS = ("flung", "mdlm")


def _load(name: str, path: Path) -> ModuleType:
    """A module run as a file (the experiments are not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _load("flung_mdlm_owt_rule", HERE / "rule.py")


# --- records ------------------------------------------------------------------------


def write_json(path: Path, value: Any) -> None:
    """Write ``value`` as JSON through a temporary file and a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(temporary, path)


def save_tensors(path: Path, value: Any) -> None:
    """``torch.save`` through a temporary file and a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    torch.save(value, temporary)
    os.replace(temporary, path)


def config_sha256(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def tokens_sha256(tokens: torch.Tensor) -> str:
    """The SHA-256 of the ids as little-endian int64 bytes, row by row, read
    in pieces."""
    digest = hashlib.sha256()
    for piece in tokens.reshape(-1).split(1 << 22):
        digest.update(piece.to(torch.int64).numpy().tobytes())
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def commit(root: Path) -> dict[str, Any]:
    """The commit and whether the guarded paths differ from it."""
    changed = _git(root, "status", "--porcelain", "--", *CLEAN_PATHS)
    return {"commit": _git(root, "rev-parse", "HEAD"), "clean": not changed}


def check_clean(root: Path) -> None:
    if not commit(root)["clean"]:
        raise SystemExit(
            f"{', '.join(CLEAN_PATHS)} differ from the commit; commit them first"
        )


def environment(device: torch.device) -> dict[str, Any]:
    """The library versions and the GPU model (no timing, no paths)."""
    import importlib.metadata

    versions: dict[str, Any] = {"python": platform.python_version()}
    for name in ("dlmkit", "torch", "transformers", "tokenizers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    record: dict[str, Any] = {"versions": versions, "device": device.type}
    if device.type == "cuda":
        record["gpu"] = torch.cuda.get_device_name(device)
    return record


def gpu() -> torch.device:
    """The one GPU the environment exposes."""
    if not torch.cuda.is_available():
        raise SystemExit("this command needs a GPU (set CUDA_VISIBLE_DEVICES)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


# --- data ---------------------------------------------------------------------------


def pack_batches(
    batches: Iterable[Sequence[Sequence[int]]], *, eos: int, length: int
) -> torch.Tensor:
    """The documents of ``batches``, in order, each followed by ``eos``,
    joined into one stream and cut into rows of ``length`` ids, the remainder
    dropped; int32. Each batch is held as Python integers only while it is
    converted, so the peak memory is about twice the rows' int32 size."""
    pieces: deque[torch.Tensor] = deque()
    for documents in batches:
        flat: list[int] = []
        for document in documents:
            flat.extend(document)
            flat.append(eos)
        pieces.append(torch.tensor(flat, dtype=torch.int32))
    count = sum(piece.numel() for piece in pieces) // length
    rows = torch.empty(count * length, dtype=torch.int32)
    position = 0
    while pieces and position < rows.numel():
        piece = pieces.popleft()
        take = min(piece.numel(), rows.numel() - position)
        rows[position : position + take] = piece[:take]
        position += take
    return rows.view(count, length)


def pack(documents: Sequence[Sequence[int]], *, eos: int, length: int) -> torch.Tensor:
    """:func:`pack_batches` of one batch."""
    return pack_batches([documents], eos=eos, length=length)


def draw_rows(rows: torch.Tensor, count: int, *, seed: int) -> torch.Tensor:
    """``count`` rows drawn without replacement by a CPU generator seeded
    with ``seed``, in ascending row order."""
    if not 0 < count <= rows.shape[0]:
        raise ValueError(f"cannot draw {count} of {rows.shape[0]} rows")
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(rows.shape[0], generator=generator)[:count]
    return rows[chosen.sort().values]


def document_spans(
    shard_sizes: Sequence[int], first: int, count: int
) -> list[tuple[int, int, int]]:
    """``(shard, start, stop)`` of the documents ``first`` to
    ``first + count`` of the split, in order, given its shards' sizes."""
    spans: list[tuple[int, int, int]] = []
    offset = 0
    for shard, size in enumerate(shard_sizes):
        start = max(first - offset, 0)
        stop = min(first + count - offset, size)
        if start < stop:
            spans.append((shard, start, stop))
        offset += size
    if sum(stop - start for _, start, stop in spans) != count:
        raise ValueError(f"the split has no documents {first} to {first + count}")
    return spans


def _text_batches(
    data: Mapping[str, Any], spans: Sequence[tuple[int, int, int]], size: int
) -> Iterator[list[str]]:
    """The texts of ``spans``, in order, in batches of at most ``size``,
    reading one shard at a time (needs pyarrow, from the extra
    ``datasets``)."""
    import pyarrow.parquet as pq

    for shard, start, stop in spans:
        texts = pq.read_table(_shard_path(data, shard), columns=["text"]).column("text")
        for begin in range(start, stop, size):
            yield texts.slice(begin, min(size, stop - begin)).to_pylist()


def _shard_path(data: Mapping[str, Any], index: int) -> str:
    from huggingface_hub import hf_hub_download

    name = f"{data['config']}/train-{index:05d}-of-{data['shards']:05d}.parquet"
    return hf_hub_download(
        data["repository"], name, repo_type="dataset", revision=data["revision"]
    )


def data_command(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    data = CONFIG["data"]
    out = Path(args.output) / "data"
    if (out / "data.json").exists():
        raise SystemExit(f"the data is already written; remove {out} to write it again")
    sizes = [
        pq.ParquetFile(_shard_path(data, index)).metadata.num_rows
        for index in range(data["shards"])
    ]
    total, train, held = sum(sizes), data["train_documents"], data["held_out_documents"]
    if train + held > total:
        raise ValueError("the training and held-out documents overlap")
    # The documents are packed, never fed to GPT-2 whole, so its context
    # length does not limit them; lifting it only silences the tokenizer's
    # message about long documents and leaves the ids unchanged.
    tokenizer = AutoTokenizer.from_pretrained(
        data["tokenizer"],
        revision=data["tokenizer_revision"],
        model_max_length=sys.maxsize,
    )
    assert tokenizer is not None and tokenizer.eos_token_id == data["eos_token_id"]

    def encoded(spans: Sequence[tuple[int, int, int]]) -> Iterator[list[list[int]]]:
        for texts in _text_batches(data, spans, 1000):
            yield tokenizer(texts, add_special_tokens=False)["input_ids"]

    length, eos = data["sequence_length"], data["eos_token_id"]
    rows = pack_batches(
        encoded(document_spans(sizes, 0, train)), eos=eos, length=length
    )
    held_rows = pack_batches(
        encoded(document_spans(sizes, total - held, held)), eos=eos, length=length
    )
    reference = draw_rows(
        held_rows, data["reference_rows"], seed=data["reference_seed"]
    )
    save_rows(out, data, rows, reference, held_out_rows=int(held_rows.shape[0]))
    print(json.dumps({"train_rows": int(rows.shape[0]), "reference": len(reference)}))


def save_rows(
    out: Path,
    data: Mapping[str, Any],
    rows: torch.Tensor,
    reference: torch.Tensor,
    *,
    held_out_rows: int,
    root: Path = ROOT,
) -> None:
    """Write the training and reference rows and their record into ``out``."""
    save_tensors(out / "train.pt", rows)
    save_tensors(out / "reference.pt", reference)
    write_json(
        out / "data.json",
        {
            "data_sha256": config_sha256(data),
            "data": data,
            "train_rows": int(rows.shape[0]),
            "train_sha256": tokens_sha256(rows),
            "held_out_rows": held_out_rows,
            "reference_sha256": tokens_sha256(reference),
            "code": commit(root),
        },
    )


def recorded_rows_sha256(out: Path, data: Mapping[str, Any]) -> str:
    """The recorded SHA-256 of the training rows.

    Raises:
        SystemExit: If the rows were written under another data
            configuration.
    """
    record = json.loads((out / "data" / "data.json").read_text())
    if record["data_sha256"] != config_sha256(data):
        refuse(out / "data", "written under another data configuration")
    return record["train_sha256"]


def load_rows(
    out: Path, name: str, data: Mapping[str, Any]
) -> tuple[torch.Tensor, str]:
    """The written rows and their SHA-256.

    Raises:
        SystemExit: If they were written under another data configuration,
            or differ from their record.
    """
    record = json.loads((out / "data" / "data.json").read_text())
    if record["data_sha256"] != config_sha256(data):
        refuse(out / "data", "written under another data configuration")
    rows = torch.load(out / "data" / f"{name}.pt")
    digest = tokens_sha256(rows)
    if digest != record[f"{name}_sha256"]:
        refuse(out / "data", f"its {name} rows differ from their record")
    return rows, digest


def refuse(path: Path, reason: str) -> NoReturn:
    """Stop: an output exists that this configuration did not make."""
    raise SystemExit(f"{path} was {reason}; remove it to make it again")


# --- models -------------------------------------------------------------------------


def arm_config(arm: str, config: Mapping[str, Any], **network_options: Any) -> Any:
    """The arm's model configuration, its default sampler the registered
    one."""
    from dlmkit.models import flung_config, mdlm_config

    settings = config["arms"][arm]
    preset = {"flung_config": flung_config, "mdlm_config": mdlm_config}[
        settings["preset"]
    ]
    model_config = preset(**settings["options"], **network_options)
    model_config.sampler = settings["sampler"]
    return model_config


def build_model(
    arm: str, config: Mapping[str, Any], seed: int, **network_options: Any
) -> Any:
    from dlmkit.models import DiffusionLanguageModel

    torch.manual_seed(seed)
    return DiffusionLanguageModel(arm_config(arm, config, **network_options))


def make_sampler(settings: Mapping[str, Any]) -> Any:
    from dlmkit.registry import from_config
    from dlmkit.samplers import Sampler

    return from_config(dict(settings), kind=Sampler)


# --- training -----------------------------------------------------------------------


def learning_rate(step: int, training: Mapping[str, Any], max_steps: int) -> float:
    """Warmup-stable-decay: linear from 0 over the warmup, constant, then
    linear to 0 over the decay; ``step`` counts from 0."""
    peak = float(training["learning_rate"])
    warmup = max(1, round(training["warmup_fraction"] * max_steps))
    decay = max(1, round(training["decay_fraction"] * max_steps))
    if step < warmup:
        return peak * (step + 1) / warmup
    if step >= max_steps - decay:
        return peak * (max_steps - step) / decay
    return peak


def make_optimizer(model: Any, training: Mapping[str, Any]) -> torch.optim.Optimizer:
    """AdamW; weight decay on the matrices (the embedding included), none on
    the vectors (biases and norm scales)."""
    matrices = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    vectors = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": matrices, "weight_decay": training["weight_decay"]},
            {"params": vectors, "weight_decay": 0.0},
        ],
        lr=training["learning_rate"],
        betas=tuple(training["betas"]),
        eps=training["eps"],
    )


@contextlib.contextmanager
def precision(name: str, device: torch.device) -> Generator[None]:
    if name == "bf16-autocast" and device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield
    elif name in ("bf16-autocast", "fp32"):
        yield
    else:
        raise ValueError(f"unknown precision {name!r}")


def train_step(
    model: Any,
    optimizer: torch.optim.Optimizer,
    batch: torch.Tensor,
    *,
    step: int,
    training: Mapping[str, Any],
    max_steps: int,
    device: torch.device,
) -> float:
    """One optimiser step over ``batch``, in micro-batches; the mean loss.

    Raises:
        FloatingPointError: If the loss or the gradient norm is not finite;
            the parameters and the optimiser are then left unstepped.
    """
    from dlmkit.training import derive_seed

    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step, training, max_steps)
    micro = int(training["micro_batch_size"])
    pieces = batch.split(micro)
    # Dropout draws from the global generators: seeded per step, so that a
    # run continued from a checkpoint draws what an uninterrupted one does.
    torch.manual_seed(derive_seed("dropout", training["seed"], step))
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for index, piece in enumerate(pieces):
        generator = torch.Generator(device=device).manual_seed(
            derive_seed("train", training["seed"], step, index)
        )
        with precision(training["precision"], device):
            loss = model(input_ids=piece.to(device), generator=generator).loss
        (loss / len(pieces)).backward()
        total += float(loss.detach()) / len(pieces)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"])
    if not (math.isfinite(total) and math.isfinite(float(norm))):
        raise FloatingPointError(
            f"the loss is {total} and the gradient norm {float(norm)} at step "
            f"{step}; nothing was stepped"
        )
    optimizer.step()
    return total


def start_average(model: Any) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }


def update_average(ema: dict[str, torch.Tensor], model: Any, decay: float) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            ema[name].lerp_(parameter.detach(), 1 - decay)


def train_sha256(config: Mapping[str, Any], arm: str, rows_sha256: str) -> str:
    """What an arm's training is made from: its rows, the data, the arm's
    model and the training settings (the sampler is not part of it)."""
    settings = config["arms"][arm]
    return config_sha256(
        {
            "rows_sha256": rows_sha256,
            "data": config["data"],
            "arm": {"preset": settings["preset"], "options": settings["options"]},
            "training": config["training"],
        }
    )


def trim_log(log: Path, step: int) -> None:
    """Keep the complete lines of ``log`` up to ``step``, the step the run
    continues from, so that each logged step has one line."""
    if not log.exists():
        return
    kept = []
    for line in log.read_text().splitlines(keepends=True):
        if line.endswith("\n") and json.loads(line)["step"] <= step:
            kept.append(line)
    partial = log.with_name(log.name + ".partial")
    partial.write_text("".join(kept))
    os.replace(partial, log)


def model_sha256(final: Path) -> str:
    """The SHA-256 of a saved model: the names and SHA-256 of every file in
    its directory (the weights and the configuration loading reads)."""
    digest = hashlib.sha256()
    for path in sorted(final.iterdir()):
        digest.update(f"{path.name}\0{file_sha256(path)}\n".encode())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def train(
    arm: str,
    rows: torch.Tensor,
    out: Path,
    *,
    config: Mapping[str, Any],
    device: torch.device,
    root: Path,
    network_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train an arm, continuing from its checkpoint, and save the moving
    average of its weights into ``out/<arm>/final``. A finished arm is
    returned as recorded.

    Raises:
        SystemExit: If ``training.max_steps`` is not a positive integer, or
            the arm's checkpoint or finished model was made from other rows
            or under another configuration.
    """
    from dlmkit.data import ShuffledBatches

    training = config["training"]
    max_steps = training["max_steps"]
    if max_steps is None:
        raise SystemExit("training.max_steps is not fixed yet (run probe first)")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise SystemExit(
            f"training.max_steps must be a positive integer: {max_steps!r}"
        )
    directory = out / arm
    final = directory / "final"
    digest = train_sha256(config, arm, tokens_sha256(rows))
    if (directory / "train.json").exists():
        record = json.loads((directory / "train.json").read_text())
        if record["train_sha256"] != digest:
            refuse(directory, "trained from other rows or under another configuration")
        if model_sha256(final) != record["model_sha256"]:
            refuse(
                directory, "changed after training: its model differs from its record"
            )
        return record
    directory.mkdir(parents=True, exist_ok=True)
    model = build_model(arm, config, training["seed"], **(network_options or {}))
    model.to(device).train()
    optimizer = make_optimizer(model, training)
    loader = ShuffledBatches(rows, training["batch_size"], seed=training["seed"])
    checkpoint_path = directory / "checkpoint.pt"
    step = 0
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device)
        if state["train_sha256"] != digest:
            refuse(directory, "trained from other rows or under another configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        loader.load_state_dict(state["loader"])
        ema = state["ema"]
        step = state["step"]
    else:
        ema = start_average(model)
    log = directory / "log.jsonl"
    trim_log(log, step)
    while step < max_steps:
        for batch in loader:
            loss = train_step(
                model,
                optimizer,
                batch.to(torch.int64),
                step=step,
                training=training,
                max_steps=max_steps,
                device=device,
            )
            update_average(ema, model, training["ema_decay"])
            step += 1
            if step % 100 == 0 or step == max_steps:
                with log.open("a") as handle:
                    handle.write(json.dumps({"step": step, "loss": loss}) + "\n")
            if step % training["checkpoint_every"] == 0 or step == max_steps:
                save_tensors(
                    checkpoint_path,
                    {
                        "train_sha256": digest,
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "loader": loader.state_dict(),
                        "ema": ema,
                    },
                )
            if step == max_steps:
                break
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(ema[name])
    model.save_pretrained(final)
    record = {
        "arm": arm,
        "steps": step,
        "epochs_started": loader.epoch + (1 if loader.position else 0),
        "train_rows": int(rows.shape[0]),
        "train_sha256": digest,
        "model_sha256": model_sha256(final),
        "code": commit(root),
        "environment": environment(device),
    }
    write_json(directory / "train.json", record)
    return record


def train_command(args: argparse.Namespace) -> None:
    check_clean(ROOT)
    out = Path(args.output)
    rows, _ = load_rows(out, "train", CONFIG["data"])
    record = train(args.arm, rows, out, config=CONFIG, device=gpu(), root=ROOT)
    print(json.dumps(record))


# --- the timing probe ---------------------------------------------------------------


def probe(
    arm: str, *, config: Mapping[str, Any], device: torch.device, **network_options: Any
) -> dict[str, Any]:
    """The mean time of a training step (the optimiser step and the moving
    average) after a warm-up, the peak memory, and the time of one sampling
    chunk, on random ids. It does not time reading the rows, logging or
    checkpoints; the registered margin covers them."""
    training = config["training"]
    model = build_model(arm, config, training["seed"], **network_options)
    model.to(device).train()
    optimizer = make_optimizer(model, training)
    ema = start_average(model)
    generator = torch.Generator().manual_seed(training["seed"])
    vocab = config["data"]["vocab_size"]
    length = config["data"]["sequence_length"]
    warm, timed = training["probe_warmup_steps"], training["probe_steps"]
    total = warm + timed

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = 0.0
    for step in range(total):
        if step == warm:
            synchronize()
            start = time.perf_counter()
        batch = torch.randint(
            0, vocab, (training["batch_size"], length), generator=generator
        )
        train_step(
            model,
            optimizer,
            batch,
            step=step,
            training=training,
            max_steps=total,
            device=device,
        )
        update_average(ema, model, training["ema_decay"])
    synchronize()
    step_seconds = (time.perf_counter() - start) / timed
    model.eval()
    sampling = config["sampling"]
    sampler = make_sampler(config["arms"][arm]["sampler"])
    synchronize()
    start = time.perf_counter()
    sampler.sample(
        model,
        batch_size=sampling["chunk_size"],
        seq_len=length,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    synchronize()
    chunk_seconds = time.perf_counter() - start
    record = {
        "arm": arm,
        "step_seconds": step_seconds,
        "steps_per_hour": 3600 / step_seconds,
        "sampling_chunk_seconds": chunk_seconds,
        "sampling_seconds": chunk_seconds
        * sampling["num_samples"]
        / sampling["chunk_size"],
        "environment": environment(device),
    }
    if device.type == "cuda":
        record["peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    return record


def suggest_steps(
    records: Sequence[Mapping[str, Any]], every: int, margin: float, hours: float
) -> int:
    """The steps the slower arm trains in ``1 - margin`` of ``hours`` hours,
    rounded down to a multiple of the checkpoint interval.

    Raises:
        SystemExit: If that is no step.
    """
    seconds = (1 - margin) * hours * 3600
    steps = min(seconds / record["step_seconds"] for record in records)
    suggestion = int(steps // every * every)
    if suggestion < 1:
        raise SystemExit(
            f"fewer than {every} steps fit in the budget; nothing is suggested"
        )
    return suggestion


def probe_command(args: argparse.Namespace) -> None:
    device = gpu()
    out = Path(args.output) / "probe"
    records = []
    for arm in ARMS:
        record = probe(arm, config=CONFIG, device=device)
        write_json(out / f"{arm}.json", record)
        records.append(record)
        print(json.dumps(record))
    training = CONFIG["training"]
    suggestion = suggest_steps(
        records,
        training["checkpoint_every"],
        training["probe_margin"],
        training["budget_hours"],
    )
    write_json(out / "suggestion.json", {"max_steps": suggestion})
    print(json.dumps({"max_steps": suggestion}))


# --- sampling and scoring -----------------------------------------------------------


def chunks(sampling: Mapping[str, Any]) -> range:
    count, size = sampling["num_samples"], sampling["chunk_size"]
    if count % size:
        raise ValueError("num_samples must be a multiple of chunk_size")
    return range(count // size)


def trained_model_sha256(out: Path, arm: str, config: Mapping[str, Any]) -> str:
    """The SHA-256 of the arm's finished model, checked against its record,
    and the record against the current rows and configuration.

    Raises:
        SystemExit: If the arm is not trained, was trained from other rows or
            under another configuration, or its model was changed.
    """
    directory = out / arm
    if not (directory / "train.json").exists():
        raise SystemExit(f"{arm} is not trained yet")
    record = json.loads((directory / "train.json").read_text())
    rows = recorded_rows_sha256(out, config["data"])
    if record["train_sha256"] != train_sha256(config, arm, rows):
        refuse(directory, "trained from other rows or under another configuration")
    if model_sha256(directory / "final") != record["model_sha256"]:
        refuse(directory, "changed after training: its model differs from its record")
    return record["model_sha256"]


def sample_sha256(config: Mapping[str, Any], arm: str, model_sha256: str) -> str:
    """What an arm's samples are made from: its model and the sampling
    settings."""
    return config_sha256(
        {
            "model_sha256": model_sha256,
            "sampler": config["arms"][arm]["sampler"],
            "sampling": config["sampling"],
            "sequence_length": config["data"]["sequence_length"],
        }
    )


def sample(
    arm: str, out: Path, *, config: Mapping[str, Any], device: torch.device
) -> int:
    """Sample every missing chunk of an arm with its registered sampler and
    the moving average of its weights; the number of chunks written.

    Raises:
        SystemExit: If a written chunk was made from another model or under
            other settings.
    """
    from dlmkit.models import DiffusionLanguageModel
    from dlmkit.training import derive_seed

    sampling = config["sampling"]
    directory = out / arm / "samples"
    key = sample_sha256(config, arm, trained_model_sha256(out, arm, config))
    missing = []
    for index in chunks(sampling):
        path = directory / f"chunk-{index}.pt"
        if not path.exists():
            missing.append(index)
        elif torch.load(path)["sample_sha256"] != key:
            refuse(path, "sampled from another model or under other settings")
    if not missing:
        return 0
    model = DiffusionLanguageModel.from_pretrained(out / arm / "final").to(device)
    model.eval()
    sampler = make_sampler(config["arms"][arm]["sampler"])
    for index in missing:
        generator = torch.Generator(device=device).manual_seed(
            derive_seed("sample", sampling["seed"], arm, index)
        )
        with torch.no_grad():
            tokens = sampler.sample(
                model,
                batch_size=sampling["chunk_size"],
                seq_len=config["data"]["sequence_length"],
                generator=generator,
            ).tokens.cpu()
        save_tensors(
            directory / f"chunk-{index}.pt",
            {"sample_sha256": key, "tokens": tokens, "code": commit(ROOT)},
        )
    return len(missing)


def sample_command(args: argparse.Namespace) -> None:
    written = sample(args.arm, Path(args.output), config=CONFIG, device=gpu())
    print(json.dumps({"arm": args.arm, "chunks_written": written}))


def score_tokens(
    scorer: Any, tokens: torch.Tensor, scoring: Mapping[str, Any], vocab_size: int
) -> dict[str, list[float]]:
    """The per-sample values through the library's ``UnconditionalGeneration``
    scoring: the scorer's negative log-likelihood and scored tokens of each
    decoded sample, and its unigram entropy over the generated ids.

    Raises:
        ValueError: If an id is outside ``[0, vocab_size)``.
    """
    from dlmkit.evaluation import UnconditionalGeneration

    if bool(((tokens < 0) | (tokens >= vocab_size)).any()):
        raise ValueError(f"an id is outside [0, {vocab_size})")

    def decode(ids: list[int]) -> str:
        return scorer.tokenizer.decode(ids, skip_special_tokens=False)

    count, length = tokens.shape
    task = UnconditionalGeneration(
        count,
        length,
        decode=decode,
        decoding=scoring["decoding"],
        scorer=scorer,
        eos_targets=scoring["eos_targets"],
        reduction=scoring["reduction"],
        max_length=int(scoring["max_length"]),
        truncation=scoring["truncation"],
    )
    rows = task.score([{"index": i} for i in range(count)], tokens).per_example
    return {
        name: [float(row[name]) for row in rows]
        for name in ("nll_sum", "scored_tokens", "dropped_tokens", "entropy")
    }


def chunk_count(count: int, size: int) -> int:
    return -(-count // size)


def score_plan(
    out: Path, *, config: Mapping[str, Any], reference: torch.Tensor
) -> list[tuple[Path, torch.Tensor, str]]:
    """Each score chunk: its path, the ids it scores and what it is made
    from (the scoring settings and the ids). The arms' samples are checked
    against their models and settings first.

    Raises:
        SystemExit: If an arm's sample chunk is missing, or was made from
            another model or under other settings.
    """
    sampling, scoring = config["sampling"], config["scoring"]
    size = sampling["chunk_size"]
    plan: list[tuple[Path, torch.Tensor, str]] = []
    batches: list[tuple[str, int, torch.Tensor]] = []
    for arm in ARMS:
        key = sample_sha256(config, arm, trained_model_sha256(out, arm, config))
        for index in chunks(sampling):
            path = out / arm / "samples" / f"chunk-{index}.pt"
            if not path.exists():
                raise SystemExit(f"{path} is missing; run sample --arm {arm}")
            chunk = torch.load(path)
            if chunk["sample_sha256"] != key:
                refuse(path, "sampled from another model or under other settings")
            batches.append((arm, index, chunk["tokens"]))
    for index in range(chunk_count(reference.shape[0], size)):
        tokens = reference[index * size : (index + 1) * size].to(torch.int64)
        batches.append(("reference", index, tokens))
    for name, index, tokens in batches:
        key = config_sha256(
            {
                "scoring": scoring,
                "vocab_size": config["data"]["vocab_size"],
                "tokens_sha256": tokens_sha256(tokens),
            }
        )
        plan.append((out / name / "scores" / f"chunk-{index}.json", tokens, key))
    return plan


def score(
    out: Path, scorer: Any, *, config: Mapping[str, Any], reference: torch.Tensor
) -> int:
    """Score every missing chunk of both arms and of the reference rows; the
    number of chunks written.

    Raises:
        SystemExit: If a written chunk scored other ids or under other
            settings.
    """
    written = 0
    for path, tokens, key in score_plan(out, config=config, reference=reference):
        if path.exists():
            if json.loads(path.read_text())["score_sha256"] != key:
                refuse(path, "scored from other ids or under other settings")
            continue
        values = score_tokens(
            scorer, tokens, config["scoring"], config["data"]["vocab_size"]
        )
        write_json(path, {"score_sha256": key, "code": commit(ROOT), **values})
        written += 1
    return written


def score_command(args: argparse.Namespace) -> None:
    from dlmkit.evaluation import GPT2_LARGE, load_scorer

    out = Path(args.output)
    reference, _ = load_rows(out, "reference", CONFIG["data"])
    scorer = load_scorer(GPT2_LARGE)
    scorer.model.to(gpu())
    written = score(out, scorer, config=CONFIG, reference=reference)
    print(json.dumps({"chunks_written": written}))


def gather(directory: Path, count: int) -> dict[str, list[float]]:
    """The per-sample values of ``count`` chunks, in chunk order."""
    values: dict[str, list[float]] = {}
    for index in range(count):
        record = json.loads((directory / f"chunk-{index}.json").read_text())
        for name in ("nll_sum", "scored_tokens", "dropped_tokens", "entropy"):
            values.setdefault(name, []).extend(record[name])
    return values


def _distinct(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    seen: dict[str, Mapping[str, Any]] = {}
    for record in records:
        seen.setdefault(json.dumps(record, sort_keys=True), record)
    return list(seen.values())


def stage_commits(
    out: Path, *, config: Mapping[str, Any], reference: torch.Tensor
) -> dict[str, Any]:
    """The commits each stage's records were made at, for the reader; they
    are reported, not compared."""
    plan = score_plan(out, config=config, reference=reference)
    return {
        "data": json.loads((out / "data" / "data.json").read_text())["code"],
        "train": {
            arm: json.loads((out / arm / "train.json").read_text())["code"]
            for arm in ARMS
        },
        "samples": {
            arm: _distinct(
                torch.load(out / arm / "samples" / f"chunk-{index}.pt")["code"]
                for index in chunks(config["sampling"])
            )
            for arm in ARMS
        },
        "scores": _distinct(
            json.loads(path.read_text())["code"] for path, _, _ in plan
        ),
        "judge": commit(ROOT),
    }


def judge(
    out: Path, *, config: Mapping[str, Any], reference: torch.Tensor
) -> dict[str, Any]:
    """Judge the two arms by the rule and describe the reference rows; the
    judgement is written once.

    Raises:
        SystemExit: If the judgement exists, or a score chunk was not made
            from the current samples, rows and settings.
    """
    path = out / "judgement.json"
    if path.exists():
        raise SystemExit("the judgement is already written")
    for chunk, _, key in score_plan(out, config=config, reference=reference):
        if json.loads(chunk.read_text())["score_sha256"] != key:
            refuse(chunk, "scored from other ids or under other settings")
    reference_rows = reference.shape[0]
    sampling = config["sampling"]
    count = len(chunks(sampling))
    scores = {arm: gather(out / arm / "scores", count) for arm in ARMS}
    judged = rule.judge(scores, config["rule"], num_samples=sampling["num_samples"])
    described = gather(
        out / "reference" / "scores",
        chunk_count(reference_rows, sampling["chunk_size"]),
    )
    judged["reference"] = rule.summarize(described)
    judged["dropped_tokens"] = {arm: sum(scores[arm]["dropped_tokens"]) for arm in ARMS}
    judged["config_sha256"] = config_sha256(config)
    judged["code"] = stage_commits(out, config=config, reference=reference)
    write_json(path, judged)
    return judged


def judge_command(args: argparse.Namespace) -> None:
    out = Path(args.output)
    reference, _ = load_rows(out, "reference", CONFIG["data"])
    judged = judge(out, config=CONFIG, reference=reference)
    print(json.dumps(judged))


# --- the smoke test -----------------------------------------------------------------


TINY_NETWORK = {"hidden_size": 16, "num_layers": 1, "num_heads": 2, "cond_dim": 8}


def stand_in_scorer(root: Path) -> Any:
    """The tiny stand-in scorer of the tests (257 ids)."""
    from dlmkit.evaluation import load_scorer
    from dlmkit.evaluation.metrics.pins import ScorerPin

    directory = root / STAND_IN_SCORER
    files = {}
    for path in sorted(directory.iterdir()):
        content = path.read_bytes()
        files[path.name] = (len(content), hashlib.sha256(content).hexdigest())
    pin = ScorerPin(repository="stand-in/tiny-scorer", revision="0" * 40, files=files)
    return load_scorer(pin, directory)


def smoke_config(
    config: Mapping[str, Any],
    *,
    vocab_size: int,
    max_length: int,
    steps: int,
    sequence_length: int,
    num_samples: int,
    chunk_size: int,
    sampling_steps: int,
) -> dict[str, Any]:
    """The configuration scaled to tiny models on the CPU."""
    scaled = json.loads(json.dumps(config))
    scaled["data"].update(vocab_size=vocab_size, sequence_length=sequence_length)
    scaled["arms"]["flung"]["options"].update(vocab_size=vocab_size, embedding_dim=32)
    scaled["arms"]["mdlm"]["options"].update(vocab_size=vocab_size + 1)
    for arm in ARMS:
        scaled["arms"][arm]["sampler"]["time_grid"]["num_steps"] = sampling_steps
    scaled["training"].update(
        max_steps=steps,
        batch_size=4,
        micro_batch_size=2,
        checkpoint_every=2,
        precision="fp32",
    )
    scaled["sampling"].update(num_samples=num_samples, chunk_size=chunk_size)
    scaled["scoring"].update(max_length=max_length)
    scaled["rule"].update(bootstrap_resamples=200)
    return scaled


def smoke(
    root: Path,
    out: Path,
    *,
    steps: int = 4,
    sequence_length: int = 16,
    num_samples: int = 8,
    chunk_size: int = 4,
    sampling_steps: int = 4,
) -> dict[str, Any]:
    """The whole pipeline on the CPU with tiny random models, random rows
    and the stand-in scorer, written into ``out``."""
    device = torch.device("cpu")
    scorer = stand_in_scorer(root)
    vocab = scorer.tokenizer.get_vocab_size(with_added_tokens=True)
    config = smoke_config(
        CONFIG,
        vocab_size=vocab,
        max_length=scorer.model.config.n_positions,
        steps=steps,
        sequence_length=sequence_length,
        num_samples=num_samples,
        chunk_size=chunk_size,
        sampling_steps=sampling_steps,
    )
    generator = torch.Generator().manual_seed(0)
    rows = torch.randint(0, vocab, (32, sequence_length), generator=generator)
    reference = torch.randint(
        0, vocab, (num_samples, sequence_length), generator=generator
    )
    save_rows(
        out / "data",
        config["data"],
        rows,
        reference,
        held_out_rows=int(reference.shape[0]),
        root=root,
    )
    for arm in ARMS:
        train(
            arm,
            rows,
            out,
            config=config,
            device=device,
            root=root,
            network_options=TINY_NETWORK,
        )
        sample(arm, out, config=config, device=device)
    score(out, scorer, config=config, reference=reference)
    return judge(out, config=config, reference=reference)


def smoke_command(args: argparse.Namespace) -> None:
    judged = smoke(ROOT, Path(args.output) / "smoke")
    print(json.dumps(judged))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(RECORDS))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data").set_defaults(run=data_command)
    commands.add_parser("smoke").set_defaults(run=smoke_command)
    commands.add_parser("probe").set_defaults(run=probe_command)
    for name, run in (("train", train_command), ("sample", sample_command)):
        command = commands.add_parser(name)
        command.add_argument("--arm", choices=ARMS, required=True)
        command.set_defaults(run=run)
    commands.add_parser("score").set_defaults(run=score_command)
    commands.add_parser("judge").set_defaults(run=judge_command)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
