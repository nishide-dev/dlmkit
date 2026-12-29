"""DLMKit's MDLM and ReMDM samplers at T = 128 against the published values
of Table 1 of Wang et al. (arXiv:2503.00307v4), by the rule of
``docs/concepts/evaluation/benchmarks.md`` ("Unconditional generation with
128 steps (ReMDM)"), whose constants are in config.json.

Run from the repository root, on one GPU for ``pilot`` and ``run``:

    RUN="uv run --locked python experiments/remdm/run.py"
    CUDA_VISIBLE_DEVICES=<gpu> $RUN pilot
    # commit outputs/remdm/pilot/{pilot,registration}.json as
    # experiments/remdm/registered/{pilot,registration}.json, alone
    CUDA_VISIBLE_DEVICES=<gpu> $RUN run              # again after a failure
    CUDA_VISIBLE_DEVICES="" $RUN judge   # --finalize-with-failures if needed

``pilot`` (on a clean tree, refused while config.json marks the rule's
constants provisional) loads the checkpoint and the scorer, and for each run (MDLM,
then ReMDM) generates and scores one untimed warm-up batch with the seed
``C + 999``, then generates ``pilot_samples`` samples with the seed ``C +
1000 + j`` (timed) and scores them (timed apart). It writes the pilot
record and the registration computed from it, which registers every run
that did not fail with the rule's number of samples and the standard errors
predicted at that number. The records hold no timing: it stays in the
git-ignored ``timing.json`` (each run's seconds per sample), with the peak
memory on a GPU; it does not enter the registration.

Every run draws its samples in chunks of ``batch_size`` (the last holds the
remainder). Chunk ``b`` of a run seeded ``S`` is generated alone, with a new
generator on the device seeded ``S * 1,000,000 + b``, so its samples depend
only on that seed and the registered settings: a run resumed after an
interruption draws exactly the chunks an uninterrupted run would (on the
same device and software; a GPU kernel that is not deterministic may still
change a draw).

``run`` and ``judge`` refuse to start unless the registration and the pilot
record are committed and unchanged, the registration equals the one
recomputed from them and config.json, the working tree is clean under
``CLEAN_PATHS``, and those paths are the code the pilot ran. ``run`` reads
every setting from the registration, generates and scores each chunk without
a record, writes its tokens (``chunk-<b>.tokens.json``) and then its record
(``chunk-<b>.json``, the per-sample values and the evidence), and appends a
numbered invocation record. A chunk with a readable record whose tokens
file is missing or does not match it (rows, length, ids, SHA-256) is set
aside and drawn again. A run that raises gets a numbered failure record and
continues in a later ``run`` from its first chunk without a record; a setup
that fails (loading the checkpoint or the scorer) writes a failure record
for each registered run with a chunk still to draw. Non-finite scores are
results, not failures. ``judge`` is the single finalising step: it checks
every chunk and failure record, and each chunk's tokens file, against the
registration (not that the scores are the scorer's output for the tokens,
which would mean scoring them again), recomputes the estimates and
statuses, and writes the judgement once (JSON; the reported table is
prepared from it by hand); afterwards ``run`` refuses to evaluate and ``judge`` only
verifies. It refuses while a registered run was never attempted; if a run
would be judged failed, or none would be evaluated, it lists them and writes
nothing unless ``--finalize-with-failures`` is given. An invocation refused
by the guard writes nothing and is not a run.

Records are written atomically (a temporary file in the same directory,
fsync, then a link to the final name that fails if it exists). Leftover
temporaries are ignored and reported. Everything is written under the
git-ignored outputs/remdm/; the checkpoint and the scorer are downloaded
into the Hugging Face cache.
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
import time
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
# The SHA-256 of each checkpoint's config.json at its pinned revision, from which
# the network is built.
MODEL_CONFIG_SHA256 = {
    "mdlm-owt": "605429edee54b28322b94c3a018982ddb74bf94e3bf15f4ae7d5fbc73613138c",
    "duo": "d133d602759160b42108668782c2ec154ddbb066873359cde89b42554af61c20",
}
RELATIVE_OUT = Path("outputs") / "remdm"
REGISTERED_DIRECTORY = Path("experiments") / "remdm" / "registered"
CONFIG_PATH = Path("experiments") / "remdm" / "config.json"
CLEAN_PATHS = ("src", "experiments/remdm", "uv.lock")


def _sibling(name: str) -> ModuleType:
    """A sibling module (the scripts are run as files, not as a package)."""
    spec = importlib.util.spec_from_file_location(f"remdm_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _sibling("rule")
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


def _temporary(path: Path, content: bytes) -> Path:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    return temporary


def _content(value: Any) -> bytes:
    return (json.dumps(json_value(value), indent=1, allow_nan=False) + "\n").encode()


def write_record(path: Path, value: Any) -> bytes:
    """Write a record atomically, never replacing one (``FileExistsError``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path.name} already exists; records are never replaced")
    content = _content(value)
    temporary = _temporary(path, content)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()
    _fsync_directory(path.parent)
    return content


def write_tokens(path: Path, tokens: torch.Tensor) -> None:
    """Write a chunk's tokens atomically. A tokens file without its record
    is left by an interrupted chunk and is replaced: the chunk is drawn
    again from the same seed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path, (json.dumps(tokens.tolist()) + "\n").encode())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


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
    """Leftover temporary files of interrupted writes (ignored), relative to
    ``directory``."""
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
        ValueError: If the pilot record breaks the rule (its seeds, sampler
            configuration, batch size or values).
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


# --- generation and scoring ---------------------------------------------------------


def make_sampler(config: Mapping[str, Any]) -> Any:
    """The sampler a configuration describes (through the registry)."""
    from dlmkit.registry import from_config
    from dlmkit.samplers import Sampler

    return from_config(dict(config), kind=Sampler)


@contextlib.contextmanager
def _precision(precision: str, device: torch.device) -> Generator[None]:
    if precision != "fp32":
        raise ValueError(f"the registered precision is fp32, not {precision!r}")
    with torch.autocast(device_type=device.type, enabled=False):
        yield


def generate_chunk(
    model: Any,
    sampler: Any,
    *,
    count: int,
    sequence_length: int,
    seed: int,
    precision: str,
    device: torch.device,
) -> torch.Tensor:
    """``count`` samples of ``sequence_length`` tokens drawn with a new
    generator on ``device`` seeded ``seed``, as int64 on the CPU.

    Raises:
        ValueError: If a sample still holds the mask token.
    """
    generator = torch.Generator(device=device).manual_seed(int(seed))
    with _precision(precision, device):
        output = sampler.sample_bound(
            model,
            batch_size=count,
            seq_len=sequence_length,
            generator=generator,
            device=device,
        )
    tokens = output.tokens.to(device="cpu", dtype=torch.int64)
    if bool((tokens == model.process.mask_token_id).any()):
        raise ValueError("a generated sample still holds the mask token")
    return tokens


def tokens_sha256(tokens: torch.Tensor) -> str:
    """The SHA-256 of the tokens as little-endian int64 bytes, row by row."""
    return rule.tokens_sha256(tokens.to(torch.int64).tolist())


def read_tokens(path: Path) -> Any:
    """A tokens file as read back, or ``None`` if it cannot be read."""
    try:
        return json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def chunk_tokens_mismatches(
    directory: Path, index: int, record: Mapping[str, Any], registration: Any
) -> list[str]:
    """How chunk ``index``'s tokens file fails its record and the
    registration (its rows, length, ids and SHA-256)."""
    sizes = registration["runs"][directory.name]["chunk_sizes"]
    expected = sizes[index] if 0 <= index < len(sizes) else None
    return rule.tokens_mismatches(
        read_tokens(directory / f"chunk-{index}.tokens.json"),
        {**record, "samples": expected},
        int(registration["sequence_length"]),
        int(registration["scoring"]["vocab_size"]),
    )


def pin_record(pin: Any) -> dict[str, Any]:
    """A scorer pin as recorded: its repository, revision and files."""
    return {
        "repository": pin.repository,
        "revision": pin.revision,
        "files": {name: list(entry) for name, entry in pin.files.items()},
    }


def chunk_state(directory: Path, index: int, registration: Any) -> str:
    """Whether chunk ``index`` of the run in ``directory`` is ``"done"``
    (a readable record whose tokens file matches it), has no record
    (``"missing"``), an unreadable one (``"unreadable"``), or a readable one
    whose tokens file is missing or does not match (``"unverified"``). Only a
    done chunk is skipped by ``run``; every other is still to draw."""
    path = directory / f"chunk-{index}.json"
    if not path.exists():
        return "missing"
    record = read_record(path)
    if record is None:
        return "unreadable"
    if chunk_tokens_mismatches(directory, index, record, registration):
        return "unverified"
    return "done"


def score_chunk(
    scorer: Any, tokens: torch.Tensor, scoring: Mapping[str, Any]
) -> dict[str, list[Any]]:
    """The per-sample values of a chunk, through the library's
    ``UnconditionalGeneration`` scoring: each sample decoded with the
    scorer's tokenizer (``skip_special_tokens=False``), re-tokenised and
    scored with ``eos_targets``, ``max_length`` and ``truncation`` (its
    ``nll_sum``, ``scored_tokens`` and ``dropped_tokens``), and its unigram
    entropy over the generated ids (``sequence_unigram_entropy``).

    Raises:
        ValueError: If a generated id is outside the scorer's vocabulary.
    """
    from dlmkit.evaluation import UnconditionalGeneration

    size = scorer.tokenizer.get_vocab_size(with_added_tokens=True)
    if size != int(scoring["vocab_size"]):
        raise ValueError(
            f"the scorer's vocabulary has {size} ids, not the configured "
            f"{scoring['vocab_size']}"
        )
    if bool(((tokens < 0) | (tokens >= size)).any()):
        raise ValueError(f"a generated id is outside the scorer's vocabulary of {size}")
    count, length = tokens.shape
    task = UnconditionalGeneration(
        count,
        length,
        decode=lambda ids: scorer.tokenizer.decode(ids, skip_special_tokens=False),
        decoding=scoring["decoding"],
        scorer=scorer,
        eos_targets=scoring["eos_targets"],
        reduction=scoring["reduction"],
        max_length=int(scoring["max_length"]),
        truncation=scoring["truncation"],
    )
    rows = task.score([{"index": i} for i in range(count)], tokens).per_example
    return {
        "nll_sum": [float(row["nll_sum"]) for row in rows],
        "scored_tokens": [int(row["scored_tokens"]) for row in rows],
        "entropy": [float(row["entropy"]) for row in rows],
        "dropped_tokens": [int(row["dropped_tokens"]) for row in rows],
    }


def _timed(
    work: Callable[[], Any], device: torch.device, clock: Callable[[], float]
) -> tuple[Any, float]:
    """``work()`` and the seconds it took (a CUDA device is synchronised
    before each reading of the clock)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = clock()
    value = work()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, clock() - start


def _bound(name: str, directory: Path) -> Any:
    """The published network of the checkpoint ``name`` in ``directory``, in
    float32, bound to its method (``mdlm-owt``, and ``duo`` for the Duo
    experiment, which loads its checkpoint here).

    Raises:
        ValueError: For another name or ``config.json``, or if the tensors are
            not exactly the network's.
    """
    from dlmkit.methods import duo_method, mdlm_method
    from dlmkit.models import DUO, MDLM

    if name not in MODEL_CONFIG_SHA256:
        raise ValueError(f"no method for the checkpoint {name!r}")
    found = hashlib.sha256((directory / "config.json").read_bytes()).hexdigest()
    if found != MODEL_CONFIG_SHA256[name]:
        raise ValueError(f"another config.json: SHA-256 {found}")
    published: Any = {"mdlm-owt": MDLM, "duo": DUO}[name]
    network, loading = published.from_pretrained(
        directory, dtype=torch.float32, output_loading_info=True
    )
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    if name == "mdlm-owt":
        return mdlm_method(mask_token_id=50257).bind(network)
    return duo_method(vocab_size=50258).bind(network)


def _model(
    entry: Mapping[str, Any], device: torch.device
) -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download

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
    model = _bound(entry["name"], path.parent).to(device)
    keys = ("name", "repository", "revision", "file", "model_sha256")
    return model, {key: entry[key] for key in keys}


def _scorer(scoring: Mapping[str, Any], device: torch.device) -> Any:
    from dlmkit.evaluation import GPT2_LARGE, load_scorer

    scorer = load_scorer(GPT2_LARGE)
    if pin_record(scorer.pin) != scoring["scorer"]:
        raise ValueError("the loaded scorer is not the configured pin")
    scorer.model.to(device)
    return scorer


def _environment(device: torch.device) -> dict[str, Any]:
    """The GPU model and the library versions (no timing, no paths)."""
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
    environment: dict[str, Any] = {"versions": versions}
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(device)
        environment["cuda"] = torch.version.cuda
    return environment


def _numerics() -> None:
    # TF32 off for the network; the scorer's deterministic cuBLAS needs the
    # workspace setting before the first CUDA call.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# --- the pilot ----------------------------------------------------------------------


def pilot_runs(
    model: Any,
    scorer: Any,
    *,
    config: Mapping[str, Any],
    device: torch.device,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """The pilot of each run: an untimed warm-up batch (generated and
    scored, then discarded) with the seed ``C + 999``, then ``pilot_samples``
    samples in chunks with the seed ``C + 1000 + j``, generation and scoring
    timed apart. A run that raises is ``"failed"`` with the error class.
    Completed entries hold their ``seconds`` and ``tokens``, which
    ``finish_pilot`` keeps out of the record."""
    settings = config["rule"]
    generation = config["generation"]
    batch_size = int(generation["batch_size"])
    length = int(generation["sequence_length"])
    precision = generation["precision"]
    scoring = config["scoring"]
    runs: dict[str, Any] = {}
    for run in rule.RUNS:
        try:
            sampler = make_sampler(config["runs"][run]["sampler"])
            warm = generate_chunk(
                model,
                sampler,
                count=batch_size,
                sequence_length=length,
                seed=rule.chunk_seed(rule.warmup_seed(settings), 0, settings),
                precision=precision,
                device=device,
            )
            score_chunk(scorer, warm, scoring)
            seed = rule.pilot_seed(run, settings)
            sizes = rule.chunk_sizes(int(settings["pilot_samples"]), batch_size)

            def generate(
                sampler: Any = sampler, seed: int = seed, sizes: list[int] = sizes
            ) -> torch.Tensor:
                return torch.cat(
                    [
                        generate_chunk(
                            model,
                            sampler,
                            count=size,
                            sequence_length=length,
                            seed=rule.chunk_seed(seed, index, settings),
                            precision=precision,
                            device=device,
                        )
                        for index, size in enumerate(sizes)
                    ]
                )

            tokens, generating = _timed(generate, device, clock)
            values, scoring_seconds = _timed(
                lambda tokens=tokens: score_chunk(scorer, tokens, scoring),
                device,
                clock,
            )
        except Exception as error:
            # Only the error class goes into the record, which is kept with
            # the results; the message and traceback (which may hold local
            # paths) are kept apart, in the git-ignored outputs.
            runs[run] = {
                "status": rule.FAILED,
                "error": type(error).__name__,
                "detail": f"{error}\n{traceback.format_exc()}",
            }
            continue
        runs[run] = {
            "status": "completed",
            "seed": seed,
            "sampler": sampler.to_config(),
            "samples": int(tokens.shape[0]),
            "tokens_sha256": tokens_sha256(tokens),
            "values": values,
            "seconds": {"generation": generating, "scoring": scoring_seconds},
            "tokens": tokens,
        }
    return runs


def finish_pilot(
    root: Path,
    runs: Mapping[str, Any],
    *,
    checkpoint: Mapping[str, Any],
    environment: Mapping[str, Any],
    peak_memory: int | None = None,
) -> dict[str, Any]:
    """Write the timing and the pilot's tokens (git-ignored), the pilot
    record and the registration; return the registration.

    Each run's seconds per sample (its timed generation and scoring seconds
    over its pilot samples) go into the timing file only: the number of
    samples is the rule's, and no timing enters the pilot record or the
    registration.
    """
    out = root / RELATIVE_OUT / "pilot"
    config_content = (root / CONFIG_PATH).read_bytes()
    config = json.loads(config_content)
    for name in ("timing.json", "pilot.json", "registration.json"):
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    per_sample: dict[str, float] = {}
    record_runs: dict[str, Any] = {}
    details: dict[str, str] = {}
    for run in rule.RUNS:
        entry = dict(runs[run])
        if "detail" in entry:
            details[run] = entry.pop("detail")
        if entry["status"] == "completed":
            seconds = entry.pop("seconds")
            tokens = entry.pop("tokens")
            write_tokens(out / f"{run}.tokens.json", tokens)
            total = float(seconds["generation"]) + float(seconds["scoring"])
            per_sample[run] = (
                total / entry["samples"] if entry["samples"] else float("nan")
            )
        record_runs[run] = entry
    write_record(
        out / "timing.json",
        {
            "seconds": {
                run: runs[run]["seconds"]
                for run in rule.RUNS
                if runs[run]["status"] == "completed"
            },
            "seconds_per_sample": per_sample,
            "peak_memory_bytes": peak_memory,
            "failure_details": details,
        },
    )
    generation = config["generation"]
    record = {
        "runs": record_runs,
        "batch_size": int(generation["batch_size"]),
        "sequence_length": int(generation["sequence_length"]),
        "precision": generation["precision"],
        "device": generation["device"],
        "checkpoint": dict(checkpoint),
        "scoring": config["scoring"],
        "code_digest": code_digest(root),
        "environment": dict(environment),
    }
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
    out = ROOT / RELATIVE_OUT / "pilot"
    for name in ("timing.json", "pilot.json", "registration.json"):
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    _numerics()
    device = torch.device(CONFIG["generation"]["device"])
    model, checkpoint = _model(CONFIG["checkpoint"], device)
    scorer = _scorer(CONFIG["scoring"], device)
    runs = pilot_runs(model, scorer, config=CONFIG, device=device)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    registration = finish_pilot(
        ROOT,
        runs,
        checkpoint=checkpoint,
        environment=_environment(device),
        peak_memory=peak,
    )
    print(json.dumps(json_value(registration["runs"]), indent=1))


# --- the registered run -------------------------------------------------------------


def run_one(
    run: str,
    registration: Mapping[str, Any],
    *,
    registration_sha256: str,
    out: Path,
    model: Any,
    scorer: Any,
    device: torch.device,
    environment: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Generate and score every chunk of one registered run without a
    readable record.

    Returns the outcome (``"kept"`` if every chunk had a record,
    ``"completed"`` or ``"raised"``) and notes (the error class; unreadable
    records moved aside). A failure is recorded; an interruption is recorded
    and raised again.
    """
    entry = registration["runs"][run]
    directory = out / "run" / run
    notes: dict[str, Any] = {}
    drawn = 0
    index = 0
    try:
        if device.type != registration["device"]:
            raise ValueError(
                f"the device is {device.type}, not the registered "
                f"{registration['device']}"
            )
        scoring = registration["scoring"]
        if pin_record(scorer.pin) != scoring["scorer"]:
            raise ValueError("the scorer is not the registered pin")
        sampler = make_sampler(entry["sampler"])
        if rule.normalized(sampler.to_config()) != entry["sampler"]:
            raise ValueError("the sampler is not the registered configuration")
        seed = int(entry["seed"])
        for index, size in enumerate(entry["chunk_sizes"]):
            path = directory / f"chunk-{index}.json"
            state = chunk_state(directory, index, registration)
            if state == "done":
                continue
            if state != "missing":
                # An unreadable record, or one whose tokens are missing or do
                # not match, is set aside and the chunk drawn again.
                kind, note = state, f"{state}_chunks_moved"
                number = next_number(directory, f"chunk-{index}.{kind}-")
                aside = directory / f"chunk-{index}.{kind}-{number}.json"
                path.rename(aside)
                notes.setdefault(note, []).append(aside.name)
            chunk = rule.chunk_seed(seed, index, registration["rule"])
            tokens = generate_chunk(
                model,
                sampler,
                count=size,
                sequence_length=int(registration["sequence_length"]),
                seed=chunk,
                precision=registration["precision"],
                device=device,
            )
            values = score_chunk(scorer, tokens, scoring)
            write_tokens(directory / f"chunk-{index}.tokens.json", tokens)
            write_record(
                path,
                {
                    "registration_sha256": registration_sha256,
                    "run": run,
                    "chunk": index,
                    "seed": seed,
                    "chunk_seed": chunk,
                    "samples": int(tokens.shape[0]),
                    "batch_size": int(registration["batch_size"]),
                    "sequence_length": int(tokens.shape[1]),
                    "sampler": sampler.to_config(),
                    "precision": registration["precision"],
                    "device": device.type,
                    "checkpoint": registration["checkpoint"],
                    "scoring": {**scoring, "scorer": pin_record(scorer.pin)},
                    "code_digest": registration["code_digest"],
                    "tokens_sha256": tokens_sha256(tokens),
                    "values": values,
                    "environment": dict(environment or {}),
                },
            )
            drawn += 1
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
    return ("completed" if drawn else "kept"), notes


def _prevented(out: Path, registration: Mapping[str, Any]) -> list[str]:
    """The registered runs with a chunk still to draw (one that ``run``
    would not skip, by ``chunk_state``): those a failed setup kept from
    running."""
    found = []
    for run in rule.RUNS:
        entry = registration["runs"][run]
        if entry["status"] != "registered":
            continue
        directory = out / "run" / run
        if any(
            chunk_state(directory, index, registration) != "done"
            for index in range(len(entry["chunk_sizes"]))
        ):
            found.append(run)
    return found


def _setup_failure(
    directory: Path, run: str, error: BaseException, registration_sha256: str
) -> None:
    """A failure record of a run that a failed setup kept from running."""
    attempt = next_number(directory, "failure-")
    write_record(
        directory / f"failure-{attempt}.json",
        {
            "run": run,
            "chunk": None,
            "attempt": attempt,
            "error": type(error).__name__,
            "setup": True,
            "registration_sha256": registration_sha256,
        },
    )
    (directory / f"failure-{attempt}.txt").write_text(
        f"{error}\n{traceback.format_exc()}"
    )


def judgement_path(root: Path) -> Path:
    return root / RELATIVE_OUT / "judgement.json"


def run_all(
    root: Path,
    *,
    setup: Callable[
        [Mapping[str, Any]], tuple[Any, Any, torch.device, Mapping[str, Any]]
    ],
) -> dict[str, Any]:
    """One invocation of the registered run; returns its record.

    An invocation refused by the guard (or after the judgement) writes
    nothing and is not a run. Every other invocation writes a numbered
    invocation record, also when ``setup`` (loading the checkpoint and the
    scorer) fails or the run is interrupted.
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
            model, scorer, device, environment = setup(registration)
        except BaseException as error:
            invocation["setup_failed"] = type(error).__name__
            for run in _prevented(out, registration):
                _setup_failure(out / "run" / run, run, error, digest)
                invocation["raised"][run] = type(error).__name__
            raise
        for run in rule.RUNS:
            if registration["runs"][run]["status"] != "registered":
                continue
            current = run
            invocation["attempted"].append(run)
            outcome, notes = run_one(
                run,
                registration,
                registration_sha256=digest,
                out=out,
                model=model,
                scorer=scorer,
                device=device,
                environment=environment,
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
    r"|chunk-(?P<aside>\d+)\.(?P<kind>unreadable|unverified)-\d+\.json"
    r"|chunk-\d+\.tokens\.json|failure-(?P<failure>\d+)\.json"
)


def _stored(
    out: Path,
) -> tuple[
    dict[str, dict[int, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, dict[int, Any]],
    list[str],
]:
    """The readable chunk and failure records, each chunk's tokens as read
    from its tokens file (``None`` if it cannot be read), and notes on the
    rest.

    Raises:
        ValueError: For a record of no run of the comparison.
    """
    directory = out / "run"
    chunks: dict[str, dict[int, Any]] = {}
    failures: dict[str, list[dict[str, Any]]] = {}
    tokens: dict[str, dict[int, Any]] = {}
    notes = [f"temporary file ignored: {name}" for name in temporaries(directory)]
    if not directory.is_dir():
        return chunks, failures, tokens, notes
    for path in sorted(directory.rglob("*.json")):
        relative = path.relative_to(directory).as_posix()
        if path.parent == directory and path.name.startswith("invocation-"):
            continue
        run = path.parent.name
        match = _RECORD.fullmatch(path.name)
        if path.parent.parent != directory or run not in rule.RUNS or match is None:
            raise ValueError(f"a record for no run of the comparison: {relative}")
        if match["aside"] is not None:
            if match["kind"] == "unreadable":
                notes.append(f"unreadable record moved aside: {relative}")
            else:
                notes.append(f"record set aside: {relative}")
            continue
        if match["chunk"] is None and match["failure"] is None:
            continue  # a tokens file
        record = read_record(path)
        if record is None:
            notes.append(f"unreadable record ignored: {relative}")
            continue
        if match["failure"] is not None:
            failures.setdefault(run, []).append(record)
        else:
            index = int(match["chunk"])
            chunks.setdefault(run, {})[index] = record
            tokens.setdefault(run, {})[index] = read_tokens(
                path.with_name(f"chunk-{index}.tokens.json")
            )
    for run in failures:
        failures[run].sort(key=lambda record: int(record.get("attempt", 0)))
    return chunks, failures, tokens, notes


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
    """Judge from the stored chunk and failure records, each checked against
    the registration (invocation records only show which runs were
    attempted and raised).

    With a stored judgement, only verify it. Otherwise refuse while a
    registered run was never attempted (no chunk record, and no failure that
    an invocation record shows raised). If a run would be judged failed, or
    no run would be evaluated, write nothing and return them, unless
    ``finalize_with_failures``. The judgement is written once.
    """
    registration, digest, _ = check_registration(root)
    out = root / RELATIVE_OUT
    chunks, failures, tokens, notes = _stored(out)
    found = rule.judge(registration, digest, chunks, failures, tokens)
    judged = {**found, "notes": notes}
    path = judgement_path(root)
    if path.exists():
        if read_record(path) != rule.normalized(judged):
            raise ValueError("the stored judgement differs from the recomputed one")
        return judged
    registered = [
        run for run in rule.RUNS if registration["runs"][run]["status"] == "registered"
    ]
    raised = _raised(out, digest)
    never = [
        run
        for run in registered
        if not chunks.get(run) and not (failures.get(run) and run in raised)
    ]
    if never:
        raise RegistrationError(
            f"never attempted: {never}; run the registered run (`run`) first"
        )
    pending = [run for run in rule.RUNS if found["runs"][run]["status"] == rule.FAILED]
    no_evaluated = len(pending) == len(rule.RUNS)
    if pending and not finalize_with_failures:
        return {
            "finalised": False,
            "would_be_failed": pending,
            "no_evaluated_run": no_evaluated,
        }
    write_record(path, judged)
    return judged


def run_command(args: argparse.Namespace) -> None:
    def setup(
        registration: Mapping[str, Any],
    ) -> tuple[Any, Any, torch.device, dict[str, Any]]:
        _numerics()
        device = torch.device(registration["device"])
        model, _ = _model(registration["checkpoint"], device)
        scorer = _scorer(registration["scoring"], device)
        return model, scorer, device, _environment(device)

    invocation = run_all(ROOT, setup=setup)
    print(json.dumps(json_value(invocation), indent=1))


def judge_command(args: argparse.Namespace) -> None:
    judged = judge_all(ROOT, finalize_with_failures=args.finalize_with_failures)
    if judged.get("finalised") is False:
        failed = ", ".join(judged["would_be_failed"])
        print(f"not finalised: these runs would be judged failed: {failed}")
        if judged["no_evaluated_run"]:
            print("no run would be evaluated")
        print("run `run` again, or pass --finalize-with-failures to finalise")
        return
    print(json.dumps(json_value(judged), indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pilot").set_defaults(handler=pilot_command)
    commands.add_parser("run").set_defaults(handler=run_command)
    judge = commands.add_parser("judge")
    judge.add_argument("--finalize-with-failures", action="store_true")
    judge.set_defaults(handler=judge_command)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
