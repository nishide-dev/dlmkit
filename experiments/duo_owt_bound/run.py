"""The likelihood bound of the published Duo checkpoint on OpenWebText
against Table 1 of Sahoo et al. (arXiv:2506.10892v3), by the rule of
rule.py, whose constants are in config.json.

Run from the repository root; ``pilot`` and ``run`` on one GPU, exposed as
``cuda`` (the script selects no device of its own):

    RUN="uv run --locked python experiments/duo_owt_bound/run.py"
    CUDA_VISIBLE_DEVICES="" $RUN data      # the validation rows, on the CPU
    CUDA_VISIBLE_DEVICES="" $RUN smoke --rows 2
    CUDA_VISIBLE_DEVICES=<gpu> $RUN pilot
    # commit outputs/duo_owt_bound/pilot/{pilot,registration}.json as
    # experiments/duo_owt_bound/registered/{pilot,registration}.json, alone
    CUDA_VISIBLE_DEVICES=<gpu> $RUN run    # again after a failure
    CUDA_VISIBLE_DEVICES="" $RUN judge     # --finalize-with-failures if needed

``data`` builds the validation rows with the data functions of the MDLM
bound experiment and refuses rows whose count or SHA-256 is not the
configured one. ``smoke`` computes the values of a few rows on the CPU in
both precisions, with the same draws, and writes nothing that is read later.

``pilot`` (on a clean tree, refused while config.json marks the rule's
constants provisional) draws ``pilot_rows`` rows with the seed ``C + 400``,
runs one warm-up batch (seed ``C + 999``, discarded; a batch too large for
the GPU fails here), then two passes over the pilot rows at each number of
time samples of the menu in the main precision (seeds ``C + 1000 + 10 i +
p``), and one pass in the pair precision with the seed of the first pass at
the smallest number (the same draws). It writes the pilot record and the
registration computed from it (rule.py), and the peak GPU memory apart.

Every run draws its rows in chunks (``chunk_rows`` rows, the last with the
remainder). Chunk ``b`` of the run seeded ``S`` is computed alone, with a
new generator on the device seeded ``S * 1,000,000 + b``, in batches of
``batch_size`` rows: its values depend only on that seed, the rows and the
registered settings, so a resumed run computes exactly the chunks an
uninterrupted one would (on the same device and software). The main run
covers every chunk in the main precision; the pair run repeats the
registered pair chunks in the pair precision with the same seeds, so that
both see the same times and corrupted tokens (each chunk records the
SHA-256 of every network input).

``run`` and ``judge`` refuse to start unless the registration and the pilot
record are committed and unchanged, the registration equals the one
recomputed from them and config.json, the working tree is clean under
``CLEAN_PATHS`` and those paths are the code the pilot ran. ``run`` computes
each chunk without a readable record and writes its record, and appends a
numbered invocation record; a run that raises gets a numbered failure record
(the error class; the message apart, in a text file) and continues in a later
``run``. ``judge`` checks every record against the registration, recomputes
the estimate and the status, and writes the judgement once; afterwards
``run`` refuses and ``judge`` only verifies. If a run would be judged failed,
it writes nothing unless ``--finalize-with-failures`` is given.

Records are written atomically and never replaced. They hold the GPU model
and the library versions, and no host name, path, device index or timing.
Everything is written under the git-ignored outputs/duo_owt_bound/.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import traceback
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

import dlmkit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
# The SHA-256 of the checkpoint's config.json at the pinned revision, from which
# the network is built.
MODEL_CONFIG_SHA256 = "d133d602759160b42108668782c2ec154ddbb066873359cde89b42554af61c20"
RECORDS = ROOT / "outputs" / "duo_owt_bound"
RELATIVE_OUT = Path("outputs") / "duo_owt_bound"
REGISTERED_DIRECTORY = Path("experiments") / "duo_owt_bound" / "registered"
CONFIG_PATH = Path("experiments") / "duo_owt_bound" / "config.json"
CLEAN_PATHS = (
    "src",
    "experiments/duo_owt_bound",
    "experiments/mdlm_owt_bound",
    "uv.lock",
)


def _load(name: str, path: Path) -> ModuleType:
    """A module run as a file (the experiments are not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _load("duo_owt_bound_rule", HERE / "rule.py")
json_value = rule.json_value


class RegistrationError(RuntimeError):
    """The pilot, the registered run or the judgement may not start."""


# --- records ------------------------------------------------------------------------


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _fsync_directory(directory: Path) -> None:
    handle = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def write_record(path: Path, value: Any) -> bytes:
    """Write a record atomically, never replacing one (``FileExistsError``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path.name} already exists; records are never replaced")
    content = (json.dumps(json_value(value), indent=1, allow_nan=False) + "\n").encode()
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()
    _fsync_directory(path.parent)
    return content


def read_record(path: Path) -> dict[str, Any] | None:
    """A record, or ``None`` if it cannot be read as a JSON object."""
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def next_number(directory: Path, prefix: str) -> int:
    """The next unused number after ``prefix`` (one more than the largest)."""
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.json")
    numbers = [
        int(match[1])
        for path in directory.glob(f"{prefix}*.json")
        if (match := pattern.fullmatch(path.name))
    ]
    return max(numbers, default=0) + 1


def temporaries(directory: Path) -> list[str]:
    """Leftover temporary files of interrupted writes (ignored)."""
    if not directory.is_dir():
        return []
    return sorted(
        path.relative_to(directory).as_posix() for path in directory.rglob(".*.tmp-*")
    )


# --- the code and the registration --------------------------------------------------


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )


def check_clean(root: Path) -> None:
    status = _git(
        root, "status", "--porcelain", "--untracked-files=all", "--", *CLEAN_PATHS
    )
    if status.returncode != 0 or status.stdout.strip():
        raise RegistrationError(
            "the working tree is not clean under " + ", ".join(CLEAN_PATHS)
        )


def code_digest(root: Path) -> str:
    """The SHA-256 of the files under ``CLEAN_PATHS`` at HEAD (their modes,
    blob ids and paths), without the registered directory."""
    listing = _git(root, "ls-tree", "-r", "HEAD", "--", *CLEAN_PATHS)
    if listing.returncode != 0:
        raise RegistrationError("cannot list the code at HEAD")
    registered = REGISTERED_DIRECTORY.as_posix() + "/"
    lines = sorted(
        line
        for line in listing.stdout.splitlines()
        if not line.split("\t", 1)[1].startswith(registered)
    )
    return _sha256_bytes("\n".join(lines).encode())


def check_not_provisional(config: Mapping[str, Any]) -> None:
    """Refuse a pilot while the rule's constants are marked provisional:
    they must be fixed before any value is seen."""
    if config["rule"].get("provisional", True):
        raise RegistrationError(
            "the rule's constants are marked provisional in config.json; fix them "
            "(set rule.provisional to false) and commit before the pilot"
        )


def check_registration(root: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """The committed registration, its SHA-256 and the pilot record.

    Raises:
        RegistrationError: If the registration or the pilot record is
            missing, not committed at HEAD, or changed; if the working tree is
            not clean under ``CLEAN_PATHS``; if the registration is not the one
            recomputed from the pilot record and config.json; or if the code
            is not the code the pilot ran.
        ValueError: If the pilot record breaks the rule.
    """
    names = {
        "registration": REGISTERED_DIRECTORY / "registration.json",
        "pilot": REGISTERED_DIRECTORY / "pilot.json",
    }
    for label, relative in names.items():
        if not (root / relative).is_file():
            raise RegistrationError(f"no {label} file at {relative}")
    for label, relative in names.items():
        if _git(root, "cat-file", "-e", f"HEAD:{relative.as_posix()}").returncode != 0:
            raise RegistrationError(f"the {label} file is not committed at HEAD")
    check_clean(root)
    content = (root / names["registration"]).read_bytes()
    pilot_content = (root / names["pilot"]).read_bytes()
    config_content = (root / CONFIG_PATH).read_bytes()
    registration = json.loads(content)
    pilot = json.loads(pilot_content)
    recomputed = rule.build_registration(
        pilot,
        json.loads(config_content),
        config_sha256=_sha256_bytes(config_content),
        pilot_sha256=_sha256_bytes(pilot_content),
    )
    if recomputed != registration:
        raise RegistrationError(
            "the registration is not the one recomputed from the pilot record "
            "and config.json"
        )
    if pilot.get("code_digest") != code_digest(root):
        raise RegistrationError("the code is not the code the pilot ran")
    return registration, _sha256_bytes(content), pilot


# --- the rows -----------------------------------------------------------------------


def _builder() -> ModuleType:
    """The MDLM bound experiment's script, for its data functions."""
    return _load("mdlm_owt_bound_run", ROOT / CONFIG["data"]["builder"] / "run.py")


def rows_sha256(rows: torch.Tensor) -> str:
    """The SHA-256 of rows as int32 bytes, as the MDLM experiment hashes them."""
    return _sha256_bytes(rows.to(torch.int32).contiguous().numpy().tobytes())


def load_rows(path: Path, data: Mapping[str, Any]) -> torch.Tensor:
    """The validation rows (int64) from ``path``, checked against ``data``.

    Raises:
        ValueError: If their number, length or SHA-256 is not the configured.
    """
    rows = torch.load(path)
    shape = (int(data["rows"]), int(data["sequence_length"]))
    if tuple(rows.shape) != shape:
        raise ValueError(f"the rows have shape {tuple(rows.shape)}, not {shape}")
    if rows_sha256(rows) != data["rows_sha256"]:
        raise ValueError("the rows' SHA-256 is not the configured one")
    return rows.to(torch.int64)


def pilot_row_indices(total: int, count: int, *, seed: int) -> list[int]:
    """The pilot's rows: ``count`` of ``range(total)``, drawn as the MDLM
    experiment draws its subsets."""
    return _builder().subset_indices(total, count, seed=seed)


def _build_rows(
    builder: ModuleType, documents: list[str]
) -> tuple[torch.Tensor, dict[str, int]]:
    """The rows of ``documents`` by the MDLM experiment's ``build_rows``,
    with its pinned tokenizer."""
    from transformers import AutoTokenizer

    data = builder.CONFIG["data"]
    tokenizer = AutoTokenizer.from_pretrained(
        data["tokenizer"], revision=data["tokenizer_revision"]
    )
    if tokenizer is None or tokenizer.eos_token_id != data["eos_token_id"]:
        raise ValueError("the tokenizer is not the configured one")

    def encode(texts: list[str]) -> list[list[int]]:
        return tokenizer(texts, add_special_tokens=False)["input_ids"]

    return builder.build_rows(
        documents,
        encode,
        eos=data["eos_token_id"],
        length=data["sequence_length"],
        documents_per_group=data["documents_per_group"],
    )


def data_command(args: argparse.Namespace) -> None:
    builder = _builder()
    data = builder.CONFIG["data"]
    out = RECORDS / "data"
    for name in ("rows.pt", "rows.json"):
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    documents, shards = builder._validation_documents()
    rows, counts = _build_rows(builder, documents)
    digest = rows_sha256(rows)
    expected = CONFIG["data"]
    if (counts["rows"], digest) != (expected["rows"], expected["rows_sha256"]):
        raise ValueError(
            f"built {counts['rows']} rows with SHA-256 {digest}, not the configured "
            f"{expected['rows']} rows"
        )
    out.mkdir(parents=True, exist_ok=True)
    torch.save(rows, out / "rows.pt")
    write_record(
        out / "rows.json",
        {"data": data, "shards": shards, **counts, "rows_sha256": digest},
    )
    print(json.dumps({**counts, "rows_sha256": digest}))


# --- the values -----------------------------------------------------------------------


class InputLog:
    """The SHA-256 of the network inputs of every prediction (the corrupted
    tokens as int64 and the times as float32, in call order)."""

    def __init__(self) -> None:
        self._digest = hashlib.sha256()
        self.calls = 0

    def update(self, state: Any) -> None:
        for tensor, dtype in ((state.x, torch.int64), (state.t, torch.float32)):
            value = tensor.detach().to(device="cpu", dtype=dtype).contiguous()
            self._digest.update(value.view(-1).view(torch.uint8).numpy().tobytes())
        self.calls += 1

    def hexdigest(self) -> str:
        return self._digest.hexdigest()

    @contextlib.contextmanager
    def attached(self, model: Any) -> Generator[None]:
        """Log every ``model.predict`` call while the context lasts."""
        inner = model.predict

        def predict(state: Any) -> Any:
            self.update(state)
            return inner(state)

        model.predict = predict
        try:
            yield
        finally:
            del model.predict


@contextlib.contextmanager
def _precision(precision: str, device: torch.device) -> Generator[None]:
    """``bf16``: autocast to bfloat16 around the evaluation (float32
    parameters); ``fp32``: autocast disabled."""
    if precision == "bf16":
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            yield
    elif precision == "fp32":
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    else:
        raise ValueError(f"unknown precision {precision!r}; use bf16 or fp32")


def row_values(
    model: Any,
    rows: torch.Tensor,
    *,
    num_time_samples: int,
    t_min: float,
    seed: int,
    precision: str,
    device: torch.device,
    batch_size: int,
) -> tuple[list[float], list[float], str]:
    """Each row's diffusion term and prior term of the truncated
    score-entropy bound (``score_entropy_nelbo``), in nats per token, and
    the SHA-256 of the network inputs.

    The rows are evaluated in batches of ``batch_size``, in order, with one
    new generator on ``device`` seeded ``seed``; the draws do not depend on
    the precision.
    """
    # The private form takes the bound model itself, whose predict calls are
    # logged; score_entropy_nelbo binds the model anew.
    from dlmkit.evaluation.metrics.score_entropy import _score_entropy_nelbo

    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unknown precision {precision!r}; use bf16 or fp32")
    generator = torch.Generator(device=device).manual_seed(int(seed))
    log = InputLog()
    values: list[float] = []
    prior: list[float] = []
    with log.attached(model):
        for start in range(0, rows.shape[0], batch_size):
            batch = rows[start : start + batch_size].to(
                device=device, dtype=torch.int64
            )
            with _precision(precision, device):
                bound = _score_entropy_nelbo(
                    model,
                    batch,
                    num_time_samples=num_time_samples,
                    num_replicates=1,
                    generator=generator,
                    t_min=t_min,
                )
            tokens = bound.tokens_per_sequence.to(torch.float64)
            values += (bound.diffusion[0] / tokens).tolist()
            prior += (bound.prior / tokens).tolist()
    return values, prior, log.hexdigest()


def _model(
    entry: Mapping[str, Any], device: torch.device
) -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    from dlmkit.methods import duo_method
    from dlmkit.models import DUO

    path = Path(
        hf_hub_download(entry["repository"], entry["file"], revision=entry["revision"])
    )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != entry["model_sha256"]:
        raise ValueError(f"another {entry['file']}: SHA-256 {digest.hexdigest()}")
    # The network is built from the config.json beside the file just checked.
    hf_hub_download(entry["repository"], "config.json", revision=entry["revision"])
    found = hashlib.sha256(path.with_name("config.json").read_bytes()).hexdigest()
    if found != MODEL_CONFIG_SHA256:
        raise ValueError(f"another config.json: SHA-256 {found}")
    network, loading = DUO.from_pretrained(
        path.parent, dtype=torch.float32, output_loading_info=True
    )
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    model = duo_method(vocab_size=50258).bind(network).to(device).eval()
    keys = ("name", "repository", "revision", "file", "model_sha256")
    return model, {key: entry[key] for key in keys}


def environment(device: torch.device) -> dict[str, Any]:
    """The GPU model, the library versions and the numerical settings (no
    host, path, device index or timing)."""
    import importlib.metadata

    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "dlmkit": dlmkit.__version__,
    }
    for name in ("torch", "transformers", "tokenizers", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    found: dict[str, Any] = {
        "versions": versions,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
    }
    if device.type == "cuda":
        found["gpu"] = torch.cuda.get_device_name(device)
        found["cuda"] = torch.version.cuda
    return found


def _numerics() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _device() -> torch.device:
    return torch.device(CONFIG["estimator"]["device"])


# --- the pilot ----------------------------------------------------------------------


def pilot_values(
    model: Any, rows: torch.Tensor, *, config: Mapping[str, Any], device: torch.device
) -> dict[str, Any]:
    """The pilot's rows, its passes and its precision pass (rule.py,
    ``build_registration``), after a discarded warm-up batch."""
    settings = config["rule"]
    estimator = config["estimator"]
    precision = config["precision"]
    count = int(settings["pilot_rows"])
    seed = rule.pilot_rows_seed(settings)
    indices = pilot_row_indices(int(rows.shape[0]), count, seed=seed)
    chosen = rows[indices]
    menu = [int(k) for k in settings["num_time_samples_menu"]]
    common = {
        "t_min": float(estimator["t_min"]),
        "device": device,
        "batch_size": int(estimator["batch_size"]),
    }
    row_values(
        model,
        chosen[: common["batch_size"]],
        num_time_samples=menu[0],
        seed=rule.warmup_seed(settings),
        precision=precision["main"],
        **common,
    )
    passes: dict[str, Any] = {}
    for k in menu:
        passes[str(k)] = []
        for repeat in (0, 1):
            pass_seed = rule.pilot_seed(k, repeat, settings)
            values, _, inputs = row_values(
                model,
                chosen,
                num_time_samples=k,
                seed=pass_seed,
                precision=precision["main"],
                **common,
            )
            passes[str(k)].append(
                {"seed": pass_seed, "inputs_sha256": inputs, "values": values}
            )
    first = passes[str(menu[0])][0]
    values, _, inputs = row_values(
        model,
        chosen,
        num_time_samples=menu[0],
        seed=first["seed"],
        precision=precision["pair"],
        **common,
    )
    return {
        "rows": {
            "count": count,
            "seed": seed,
            "indices": indices,
            "indices_sha256": rule.sha256_ints(indices),
        },
        "passes": passes,
        "pair": {
            "num_time_samples": menu[0],
            "seed": first["seed"],
            "inputs_sha256": inputs,
            "values": values,
        },
    }


def finish_pilot(
    root: Path,
    found: Mapping[str, Any],
    *,
    checkpoint: Mapping[str, Any],
    environment: Mapping[str, Any],
    peak_memory: int | None = None,
) -> dict[str, Any]:
    """Write the pilot record and the registration (and the peak GPU
    memory, apart); return the registration."""
    out = root / RELATIVE_OUT / "pilot"
    config_content = (root / CONFIG_PATH).read_bytes()
    config = json.loads(config_content)
    for name in ("pilot.json", "registration.json", "memory.json"):
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    estimator = config["estimator"]
    data = config["data"]
    record = {
        **found,
        "t_min": estimator["t_min"],
        "batch_size": estimator["batch_size"],
        "sequence_length": data["sequence_length"],
        "precision": config["precision"],
        "device": estimator["device"],
        "checkpoint": dict(checkpoint),
        "data": {"rows": data["rows"], "rows_sha256": data["rows_sha256"]},
        "code_digest": code_digest(root),
        "environment": dict(environment),
    }
    write_record(out / "memory.json", {"peak_memory_bytes": peak_memory})
    content = write_record(out / "pilot.json", record)
    registration = rule.build_registration(
        json.loads(content),
        config,
        config_sha256=_sha256_bytes(config_content),
        pilot_sha256=_sha256_bytes(content),
    )
    write_record(out / "registration.json", registration)
    return registration


def pilot_command(args: argparse.Namespace) -> None:
    check_clean(ROOT)
    check_not_provisional(CONFIG)
    out = RECORDS / "pilot"
    for name in ("pilot.json", "registration.json", "memory.json"):
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    _numerics()
    device = _device()
    rows = load_rows(RECORDS / "data" / "rows.pt", CONFIG["data"])
    model, checkpoint = _model(CONFIG["checkpoint"], device)
    found = pilot_values(model, rows, config=CONFIG, device=device)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    registration = finish_pilot(
        ROOT,
        found,
        checkpoint=checkpoint,
        environment=environment(device),
        peak_memory=peak,
    )
    keys = ("num_time_samples", "predicted", "publisher_relative_standard_error")
    print(
        json.dumps(json_value({k: registration[k] for k in (*keys, "bands")}), indent=1)
    )


# --- the registered run -------------------------------------------------------------


def _chunks_of(run: str, registration: Mapping[str, Any]) -> list[int]:
    if run == "main":
        return list(range(len(registration["chunks"])))
    return list(registration["pair_chunks"])


def run_one(
    run: str,
    registration: Mapping[str, Any],
    *,
    registration_sha256: str,
    out: Path,
    model: Any,
    rows: torch.Tensor,
    device: torch.device,
    environment: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Compute every chunk of one run without a readable record.

    Returns the outcome (``"kept"`` if every chunk had a record,
    ``"completed"`` or ``"raised"``) and notes (the error class; unreadable
    records moved aside). A failure is recorded; an interruption is recorded
    and raised again.
    """
    directory = out / "run" / run
    notes: dict[str, Any] = {}
    computed = 0
    index: int | None = None
    try:
        if device.type != registration["device"]:
            raise ValueError(
                f"the device is {device.type}, not the registered "
                f"{registration['device']}"
            )
        seed = int(registration["seed"])
        for index in _chunks_of(run, registration):
            path = directory / f"chunk-{index}.json"
            if path.exists():
                if read_record(path) is not None:
                    continue
                number = next_number(directory, f"chunk-{index}.unreadable-")
                aside = directory / f"chunk-{index}.unreadable-{number}.json"
                path.rename(aside)
                notes.setdefault("unreadable_chunks_moved", []).append(aside.name)
            start, stop = registration["chunks"][index]
            chunk = rule.chunk_seed(seed, index, registration["rule"])
            precision = registration["precision"][run]
            values, prior, inputs = row_values(
                model,
                rows[start:stop],
                num_time_samples=int(registration["num_time_samples"]),
                t_min=float(registration["t_min"]),
                seed=chunk,
                precision=precision,
                device=device,
                batch_size=int(registration["batch_size"]),
            )
            write_record(
                path,
                {
                    "registration_sha256": registration_sha256,
                    "run": run,
                    "chunk": index,
                    "seed": seed,
                    "chunk_seed": chunk,
                    "rows": [start, stop],
                    "rows_sha256": rows_sha256(rows[start:stop]),
                    "num_time_samples": int(registration["num_time_samples"]),
                    "t_min": registration["t_min"],
                    "precision": precision,
                    "device": device.type,
                    "batch_size": int(registration["batch_size"]),
                    "sequence_length": int(rows.shape[1]),
                    "checkpoint": registration["checkpoint"],
                    "code_digest": registration["code_digest"],
                    "inputs_sha256": inputs,
                    "values": values,
                    "prior": prior,
                    "environment": dict(environment or {}),
                },
            )
            computed += 1
    except BaseException as error:
        attempt = next_number(directory, "failure-")
        write_record(
            directory / f"failure-{attempt}.json",
            {
                "run": run,
                "chunk": index,
                "attempt": attempt,
                "error": type(error).__name__,
                "registration_sha256": registration_sha256,
            },
        )
        # The message and traceback may hold local paths: kept apart.
        (directory / f"failure-{attempt}.txt").write_text(
            f"{error}\n{traceback.format_exc()}"
        )
        if not isinstance(error, Exception):
            raise
        notes["error"] = type(error).__name__
        return "raised", notes
    return ("completed" if computed else "kept"), notes


def _prevented(out: Path, registration: Mapping[str, Any]) -> list[str]:
    """The runs with a chunk still to compute."""
    return [
        run
        for run in rule.RUNS
        if any(
            read_record(out / "run" / run / f"chunk-{index}.json") is None
            for index in _chunks_of(run, registration)
        )
    ]


def judgement_path(root: Path) -> Path:
    return root / RELATIVE_OUT / "judgement.json"


def run_all(
    root: Path,
    *,
    setup: Callable[
        [Mapping[str, Any]], tuple[Any, torch.Tensor, torch.device, Mapping[str, Any]]
    ],
) -> dict[str, Any]:
    """One invocation of the registered run (the main run, then the pair
    run); returns its record.

    An invocation refused by the guard (or after the judgement) writes
    nothing and is not a run. Every other invocation writes a numbered
    invocation record, also when ``setup`` (loading the model and the rows)
    fails or the run is interrupted.
    """
    registration, digest, _ = check_registration(root)
    if judgement_path(root).exists():
        raise RegistrationError("the judgement exists; nothing is evaluated after it")
    out = root / RELATIVE_OUT
    directory = out / "run"
    invocation: dict[str, Any] = {
        "registration_sha256": digest,
        "temporaries_ignored": temporaries(directory),
        "attempted": [],
        "kept": [],
        "completed": [],
        "raised": {},
        "notes": {},
    }
    current: str | None = None
    try:
        try:
            model, rows, device, found = setup(registration)
        except BaseException as error:
            invocation["setup_failed"] = type(error).__name__
            for run in _prevented(out, registration):
                run_directory = directory / run
                attempt = next_number(run_directory, "failure-")
                write_record(
                    run_directory / f"failure-{attempt}.json",
                    {
                        "run": run,
                        "chunk": None,
                        "attempt": attempt,
                        "error": type(error).__name__,
                        "setup": True,
                        "registration_sha256": digest,
                    },
                )
                (run_directory / f"failure-{attempt}.txt").write_text(
                    f"{error}\n{traceback.format_exc()}"
                )
                invocation["raised"][run] = type(error).__name__
            raise
        for run in rule.RUNS:
            current = run
            invocation["attempted"].append(run)
            outcome, notes = run_one(
                run,
                registration,
                registration_sha256=digest,
                out=out,
                model=model,
                rows=rows,
                device=device,
                environment=found,
            )
            current = None
            if notes:
                invocation["notes"][run] = notes
            if outcome == "raised":
                invocation["raised"][run] = notes["error"]
            else:
                invocation[outcome].append(run)
    except BaseException as error:
        if current is not None:
            invocation["raised"][current] = type(error).__name__
        invocation["interrupted"] = type(error).__name__
        raise
    finally:
        number = next_number(directory, "invocation-")
        write_record(directory / f"invocation-{number}.json", invocation)
    return invocation


_RECORD = re.compile(
    r"chunk-(?P<chunk>\d+)\.json"
    r"|chunk-\d+\.unreadable-\d+\.json"
    r"|failure-(?P<failure>\d+)\.json"
)


def _stored(
    out: Path,
) -> tuple[dict[str, dict[int, Any]], dict[str, list[dict[str, Any]]], list[str]]:
    """The readable chunk and failure records, and notes on the rest.

    Raises:
        ValueError: For a record of no run of the comparison.
    """
    directory = out / "run"
    chunks: dict[str, dict[int, Any]] = {}
    failures: dict[str, list[dict[str, Any]]] = {}
    notes = [f"temporary file ignored: {name}" for name in temporaries(directory)]
    if not directory.is_dir():
        return chunks, failures, notes
    for path in sorted(directory.rglob("*.json")):
        relative = path.relative_to(directory).as_posix()
        if path.parent == directory and path.name.startswith("invocation-"):
            continue
        run = path.parent.name
        match = _RECORD.fullmatch(path.name)
        if path.parent.parent != directory or run not in rule.RUNS or match is None:
            raise ValueError(f"a record for no run of the comparison: {relative}")
        if match["chunk"] is None and match["failure"] is None:
            notes.append(f"unreadable record moved aside: {relative}")
            continue
        record = read_record(path)
        if record is None:
            notes.append(f"unreadable record ignored: {relative}")
            continue
        if match["failure"] is not None:
            failures.setdefault(run, []).append(record)
        else:
            chunks.setdefault(run, {})[int(match["chunk"])] = record
    for run in failures:
        failures[run].sort(key=lambda record: int(record.get("attempt", 0)))
    return chunks, failures, notes


def _raised(out: Path, registration_sha256: str) -> set[str]:
    """The runs that some invocation of this registration attempted and
    that raised."""
    raised: set[str] = set()
    for path in (out / "run").glob("invocation-*.json"):
        record = read_record(path)
        if record and record.get("registration_sha256") == registration_sha256:
            raised |= set(record.get("raised", {}))
    return raised


def judge_all(root: Path, *, finalize_with_failures: bool = False) -> dict[str, Any]:
    """Judge from the stored chunk and failure records.

    With a stored judgement, only verify it. Otherwise refuse while a run
    was never attempted (no chunk record, and no failure that an invocation
    record shows raised). If a run would be judged failed, write nothing and
    return the runs, unless ``finalize_with_failures``. The judgement is
    written once.
    """
    registration, digest, _ = check_registration(root)
    out = root / RELATIVE_OUT
    chunks, failures, notes = _stored(out)
    found = rule.judge(registration, digest, chunks, failures)
    judged = {**found, "notes": notes}
    path = judgement_path(root)
    if path.exists():
        if read_record(path) != rule.normalized(judged):
            raise ValueError("the stored judgement differs from the recomputed one")
        return judged
    raised = _raised(out, digest)
    never = [
        run
        for run in rule.RUNS
        if not chunks.get(run) and not (failures.get(run) and run in raised)
    ]
    if never:
        raise RegistrationError(
            f"never attempted: {never}; run the registered run (`run`) first"
        )
    pending = [run for run in rule.RUNS if found["runs"][run]["status"] == rule.FAILED]
    if pending and not finalize_with_failures:
        return {"finalised": False, "would_be_failed": pending}
    write_record(path, judged)
    return judged


def run_command(args: argparse.Namespace) -> None:
    def setup(
        registration: Mapping[str, Any],
    ) -> tuple[Any, torch.Tensor, torch.device, dict[str, Any]]:
        _numerics()
        device = torch.device(registration["device"])
        rows = load_rows(RECORDS / "data" / "rows.pt", CONFIG["data"])
        model, _ = _model(registration["checkpoint"], device)
        return model, rows, device, environment(device)

    invocation = run_all(ROOT, setup=setup)
    print(json.dumps(json_value(invocation), indent=1))


def judge_command(args: argparse.Namespace) -> None:
    judged = judge_all(ROOT, finalize_with_failures=args.finalize_with_failures)
    if judged.get("finalised") is False:
        failed = ", ".join(judged["would_be_failed"])
        print(f"not finalised: these runs would be judged failed: {failed}")
        print("run `run` again, or pass --finalize-with-failures to finalise")
        return
    print(json.dumps(json_value(judged), indent=1))


# --- the smoke test -----------------------------------------------------------------


def smoke_command(args: argparse.Namespace) -> None:
    """A few rows on the CPU, in both precisions with the same draws: the
    rows of the data file if it exists, otherwise those of the first group
    of validation documents."""
    if torch.cuda.is_available():
        raise RuntimeError("the smoke test runs on the CPU; hide the GPUs")
    _numerics()
    device = torch.device("cpu")
    path = RECORDS / "data" / "rows.pt"
    if path.exists():
        rows = load_rows(path, CONFIG["data"])[: args.rows]
        source = "data file"
    else:
        builder = _builder()
        documents, _ = builder._validation_documents()
        first = builder.CONFIG["data"]["documents_per_group"]
        group, _ = _build_rows(builder, documents[:first])
        rows = group[: args.rows].to(torch.int64)
        source = "first group of validation documents"
    model, checkpoint = _model(CONFIG["checkpoint"], device)
    estimator = CONFIG["estimator"]
    t_min = float(estimator["t_min"])
    found: dict[str, Any] = {}
    for precision in ("bf16", "fp32"):
        values, prior, inputs = row_values(
            model,
            rows,
            num_time_samples=args.num_time_samples,
            t_min=t_min,
            seed=args.seed,
            precision=precision,
            device=device,
            batch_size=args.batch_size,
        )
        found[precision] = {
            "values": values,
            "prior": prior,
            "inputs_sha256": inputs,
            "estimate": rule.bound_estimate(values, t_min=t_min),
        }
    result = {
        "source": source,
        "rows": int(rows.shape[0]),
        "rows_sha256": rows_sha256(rows),
        "num_time_samples": args.num_time_samples,
        "seed": args.seed,
        "checkpoint": checkpoint,
        "same_inputs": found["bf16"]["inputs_sha256"] == found["fp32"]["inputs_sha256"],
        "precision_difference": rule.paired_difference(
            found["bf16"]["values"], found["fp32"]["values"], t_min=t_min
        ),
        "precisions": found,
        "environment": environment(device),
    }
    out = RECORDS / "smoke"
    number = next_number(out, "smoke-")
    write_record(out / f"smoke-{number}.json", result)
    print(json.dumps(json_value(result), indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data").set_defaults(handler=data_command)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--rows", type=int, default=2)
    smoke.add_argument("--num-time-samples", type=int, default=1)
    smoke.add_argument("--batch-size", type=int, default=1)
    smoke.add_argument("--seed", type=int, default=0)
    smoke.set_defaults(handler=smoke_command)
    commands.add_parser("pilot").set_defaults(handler=pilot_command)
    commands.add_parser("run").set_defaults(handler=run_command)
    judge = commands.add_parser("judge")
    judge.add_argument("--finalize-with-failures", action="store_true")
    judge.set_defaults(handler=judge_command)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
