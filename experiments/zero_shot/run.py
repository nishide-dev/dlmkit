"""The comparison of the published MDLM OpenWebText checkpoint
(``kuleshov-group/mdlm-owt``) with the zero-shot suite, by the rule of
``docs/concepts/evaluation/benchmarks.md`` ("The comparison rule"), whose
constants are in config.json.

Run from the repository root, on one GPU for ``pilot`` and ``run``:

    RUN="uv run --locked --extra datasets python experiments/zero_shot/run.py"
    CUDA_VISIBLE_DEVICES=<gpu> $RUN pilot            # add --enable-ptb for PTB
    # commit outputs/zero_shot/pilot/{pilot,registration}.json as
    # experiments/zero_shot/registered/{pilot,registration}.json, alone
    CUDA_VISIBLE_DEVICES=<gpu> $RUN run              # again after a failure
    CUDA_VISIBLE_DEVICES="" $RUN judge   # --finalize-with-failures if needed

``pilot`` (on a clean tree) builds the rows of every enabled dataset (the
registered variant, one stream per dataset), runs one untimed warm-up batch
before its first timed evaluation of any row, evaluates the first ``pilot_rows`` of
each dataset with ``R = 2`` at each ``K`` of ``pilot_num_time_samples``
(1, 2, 4, 8) with the seed ``C + 1000 + 10 j + g``, and writes the pilot
record and the registration computed from it. The record holds no timing:
each dataset's cap in time samples (``k_cap``) is derived from the pilot's
timing of that dataset through the shared time budget, and the timing stays
in the git-ignored ``timing.json``. The pilot record of the earlier sizing
procedure is kept in ``registered/superseded/`` and is never read.

``run`` and ``judge`` refuse to start unless the registration and the pilot
record are committed and unchanged, the registration equals the one
recomputed from them and config.json, the working tree is clean under
``CLEAN_PATHS``, and those paths are the code the pilot ran (the digest of
their files at HEAD, without ``registered/``). ``run`` reads ``K``, the
seeds, the batch size, the precision and the checkpoint only from the
registration, evaluates each registered dataset without a result (one
generator per dataset, seeded once and advanced across the batches in row
order, so the values depend on the batch size), writes its per-row,
per-replicate estimates, and appends a numbered invocation record. A
dataset that raises gets a numbered failure record and may be evaluated
again by a later ``run`` with the same seeds; non-finite values are results,
not failures. ``judge`` is the single finalising step: it checks every
result and failure record against the registration (invocation records
are the account of the run and are not checked; unreadable files are set
aside and noted), recomputes the estimates and statuses, and writes the
judgement once; afterwards ``run`` refuses to evaluate and
``judge`` only verifies. It refuses while a registered dataset was never
attempted. If any dataset would be judged failed (in the pilot or in the
registered run) or none would be evaluated, it lists them and writes
nothing, unless ``--finalize-with-failures`` is given. An invocation refused
by the guard writes nothing and is not a run; every other ``run``
invocation writes an invocation record, also when loading the checkpoint
or the tokenizer fails.

Records are written atomically (a temporary file in the same directory,
fsync, then a link to the final name that fails if it exists). Leftover
temporaries are ignored and reported. Everything is written under the
git-ignored outputs/zero_shot/; the datasets, the tokenizer and the
checkpoint are downloaded into the Hugging Face cache.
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
# The SHA-256 of the checkpoint's config.json at the pinned revision, from which
# the network is built.
MODEL_CONFIG_SHA256 = "605429edee54b28322b94c3a018982ddb74bf94e3bf15f4ae7d5fbc73613138c"
OUT = ROOT / "outputs" / "zero_shot"
RECORDS = OUT / "run"
RELATIVE_OUT = Path("outputs") / "zero_shot"
REGISTERED_DIRECTORY = Path("experiments") / "zero_shot" / "registered"
CONFIG_PATH = Path("experiments") / "zero_shot" / "config.json"
CLEAN_PATHS = (
    "src",
    "experiments/zero_shot",
    "experiments/sedd_zero_shot/detokenize.py",
    "uv.lock",
)


def _sibling(name: str) -> ModuleType:
    """A sibling module (the scripts are run as files, not as a package)."""
    spec = importlib.util.spec_from_file_location(
        f"zero_shot_{name}", HERE / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _sibling("rule")
data = _sibling("data")
rows_module = _sibling("rows")
detokenize = _sibling("detokenize")
json_value = rule.json_value


class RegistrationError(RuntimeError):
    """The pilot, the registered run or the judgement may not start."""


# --- records ------------------------------------------------------------------------


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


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
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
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
    return (
        sorted(p.name for p in directory.glob(".*.tmp-*")) if directory.is_dir() else []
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


def check_registration(root: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """The committed registration, its SHA-256 and the pilot record.

    Raises:
        RegistrationError: If the registration or the pilot record is
            missing, not committed at HEAD, or changed; if the working tree is
            not clean under ``CLEAN_PATHS``; if the registration is not the one
            recomputed from the pilot record and config.json; or if the code
            is not the code the pilot ran.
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


# --- rows and draws -----------------------------------------------------------------


def rows_sha256(input_ids: torch.Tensor) -> str:
    """The SHA-256 of the rows as int64 bytes in row-major order."""
    return _sha256_bytes(input_ids.to(torch.int64).contiguous().numpy().tobytes())


def target_mask_sha256(target_mask: torch.Tensor) -> str:
    """The SHA-256 of the target mask as uint8 bytes in row-major order."""
    return _sha256_bytes(target_mask.to(torch.uint8).contiguous().numpy().tobytes())


def build_rows(
    name: str,
    tokenizer: Any,
    *,
    enable_ptb: bool,
    fetch: Callable[[str, str, str], Path] | None = None,
) -> dict[str, Any]:
    """The registered rows of one dataset and the counts of the cut."""
    spec = CONFIG["datasets"][name]
    settings = CONFIG["rows"]
    texts = data.load_texts(name, enable_ptb=enable_ptb, fetch=fetch)

    def encode(batch: list[str]) -> list[list[int]]:
        return tokenizer(batch, add_special_tokens=False)["input_ids"]

    documents = rows_module.document_ids(
        texts, encode, detokenize.detokenizer_for(spec["detokenizer"])
    )
    built = rows_module.zero_shot_rows(
        documents,
        variant=settings["variant"],
        eos=settings["eos_token_id"],
        length=settings["sequence_length"],
    )
    length = settings["sequence_length"]
    input_ids = torch.tensor(built["input_ids"], dtype=torch.int64).reshape(-1, length)
    target_mask = torch.tensor(built["target_mask"], dtype=torch.bool).reshape(
        -1, length
    )
    return {
        "input_ids": input_ids,
        "target_mask": target_mask,
        "counts": built["counts"],
    }


@contextlib.contextmanager
def _precision(precision: str, device: torch.device) -> Generator[None]:
    if precision == "bf16":
        if device.type != "cuda":
            raise ValueError("bf16 autocast is registered for a CUDA device")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            yield
    elif precision == "fp32":
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    else:
        raise ValueError(f"unknown precision {precision!r}")


def evaluate_rows(
    model: Any,
    input_ids: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    num_time_samples: int,
    num_replicates: int,
    seed: int,
    batch_size: int,
    t_min: float,
    precision: str,
    device: torch.device,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[list[list[float]], float]:
    """Each row's truncated estimate in each replicate, in nats per scored
    token, and the seconds taken (read from ``clock``, with a CUDA device
    synchronised before each reading).

    One generator on ``device``, seeded once, is advanced across the batches
    in row order; ``masked_diffusion_nelbo`` draws, for each replicate, an
    offset per row and stratum and the masks per position from it.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = clock()
    values = _draws(
        model,
        input_ids,
        target_mask,
        num_time_samples=num_time_samples,
        num_replicates=num_replicates,
        seed=seed,
        batch_size=batch_size,
        t_min=t_min,
        precision=precision,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    return values, clock() - start


def _draws(
    model: Any,
    input_ids: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    num_time_samples: int,
    num_replicates: int,
    seed: int,
    batch_size: int,
    t_min: float,
    precision: str,
    device: torch.device,
) -> list[list[float]]:
    """The values of ``evaluate_rows``, untimed."""
    from dlmkit.evaluation import masked_diffusion_nelbo

    generator = torch.Generator(device=device).manual_seed(seed)
    values: list[list[float]] = []
    for begin in range(0, input_ids.shape[0], batch_size):
        ids = input_ids[begin : begin + batch_size].to(device)
        mask = target_mask[begin : begin + batch_size].to(device)
        with _precision(precision, device):
            bound = masked_diffusion_nelbo(
                model.model,
                ids,
                method=model.method,
                target_mask=mask,
                num_time_samples=num_time_samples,
                num_replicates=num_replicates,
                generator=generator,
                t_min=t_min,
            )
        per_token = bound.sequence_nll / bound.tokens_per_sequence.to(torch.float64)
        values.extend(per_token.T.tolist())
    return values


def _model(
    entry: Mapping[str, Any], device: torch.device
) -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    from dlmkit.methods import mdlm_method
    from dlmkit.models import MDLM

    path = Path(
        hf_hub_download(entry["repository"], entry["file"], revision=entry["revision"])
    )
    digest = data._sha256_file(path)
    if digest != entry["model_sha256"]:
        raise ValueError(f"another {entry['file']}: SHA-256 {digest}")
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
    model = mdlm_method(mask_token_id=50257).bind(network).to(device)
    keys = ("name", "repository", "revision", "file", "model_sha256")
    return model, {key: entry[key] for key in keys}


def _tokenizer() -> Any:
    from transformers import AutoTokenizer

    settings = CONFIG["rows"]
    return AutoTokenizer.from_pretrained(
        settings["tokenizer"], revision=settings["tokenizer_revision"]
    )


def _environment(device: torch.device) -> dict[str, Any]:
    """The GPU model and the library versions (no timing, no paths)."""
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
    environment: dict[str, Any] = {"versions": versions}
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(device)
        environment["cuda"] = torch.version.cuda
    return environment


# --- the pilot ----------------------------------------------------------------------


def pilot_datasets(
    model: Any,
    build: Callable[[str], dict[str, Any]],
    *,
    enable_ptb: bool,
    batch_size: int,
    precision: str,
    device: torch.device,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """The pilot of every dataset: the first ``pilot_rows`` rows with
    ``R = 2`` at each ``K`` of the pilot, with the seed ``C + 1000 + 10 j +
    g``; ``"not evaluated"`` for PTB unless enabled, ``"failed"`` with the
    error class if a dataset cannot be loaded or raises.

    Before the first timed evaluation of any row, one batch of the first
    dataset that loads with rows is evaluated untimed at the first pilot
    ``K`` with its own seed and discarded, so that the start-up cost of the
    first evaluation is not timed (the timed evaluations of an empty dataset
    before it evaluate no row). Completed entries hold
    their ``seconds`` (summed over their timed evaluations), which
    ``finish_pilot`` turns into ``k_cap`` and keeps out of the record."""
    settings = rule.RULE
    ks = rule.pilot_ks(settings)
    r = int(settings["num_replicates"])
    t_min = float(settings["t_min"])
    warmed = False
    datasets: dict[str, Any] = {}
    for name in rule.ORDER:
        if CONFIG["datasets"][name]["opt_in"] and not enable_ptb:
            datasets[name] = {
                "status": rule.NOT_EVALUATED,
                "reason": "not enabled (read only with --enable-ptb)",
            }
            continue
        try:
            built = build(name)
            count = min(int(settings["pilot_rows"]), built["input_ids"].shape[0])
            input_ids = built["input_ids"][:count]
            target_mask = built["target_mask"][:count]
            if not warmed and count > 0:
                _draws(
                    model,
                    input_ids[:batch_size],
                    target_mask[:batch_size],
                    num_time_samples=ks[0],
                    num_replicates=r,
                    seed=rule.warmup_seed(settings),
                    batch_size=batch_size,
                    t_min=t_min,
                    precision=precision,
                    device=device,
                )
                warmed = True
            evaluations: list[dict[str, Any]] = []
            seconds = 0.0
            for k in ks:
                values, taken = evaluate_rows(
                    model,
                    input_ids,
                    target_mask,
                    num_time_samples=k,
                    num_replicates=r,
                    seed=rule.pilot_seed(name, k, settings),
                    batch_size=batch_size,
                    t_min=t_min,
                    precision=precision,
                    device=device,
                    clock=clock,
                )
                seconds += taken
                evaluations.append(
                    {
                        "num_time_samples": k,
                        "seed": rule.pilot_seed(name, k, settings),
                        "values": values,
                    }
                )
        except Exception as error:
            # Only the error class goes into the record, which is kept with
            # the results; the message and traceback (which may hold local
            # paths) are returned apart, for the git-ignored outputs.
            datasets[name] = {
                "status": rule.FAILED,
                "error": type(error).__name__,
                "detail": f"{error}\n{traceback.format_exc()}",
            }
            continue
        per_row = built["target_mask"].sum(dim=1).tolist()
        datasets[name] = {
            "status": "completed",
            "pilot_rows": count,
            "num_replicates": r,
            "evaluations": evaluations,
            "row_evaluations": count * r * sum(ks),
            "seconds": seconds,
            "rows": int(built["input_ids"].shape[0]),
            "rows_sha256": rows_sha256(built["input_ids"]),
            "target_mask_sha256": target_mask_sha256(built["target_mask"]),
            "scored_tokens": int(sum(per_row)),
            "scored_tokens_per_row_sha256": rule.sha256_ints(per_row),
            "counts": built["counts"],
        }
    return datasets


def finish_pilot(
    root: Path,
    datasets: Mapping[str, Any],
    *,
    enable_ptb: bool,
    checkpoint: Mapping[str, Any],
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Write the timing (git-ignored), the pilot record and the
    registration; return the registration.

    The seconds per row-evaluation are measured per dataset, over its timed
    evaluations. With ``K_needed`` from the variances as they read back from
    the record, the shared time budget gives each dataset's ``k_cap``; no
    timing enters the pilot record or the registration.
    """
    out = root / RELATIVE_OUT / "pilot"
    config_content = (root / CONFIG_PATH).read_bytes()
    config = json.loads(config_content)
    settings = config["evaluation"]
    completed = {n: d for n, d in datasets.items() if d["status"] == "completed"}
    per_evaluation = {
        name: entry["seconds"] / entry["row_evaluations"]
        if entry["row_evaluations"] > 0
        else float("nan")
        for name, entry in completed.items()
    }
    costs: dict[str, dict[str, Any]] = {}
    for name, entry in completed.items():
        sigma2 = rule.pilot_variances(
            rule.normalized(entry["evaluations"]), config["rule"]
        )
        usable = rule.usable_variances(sigma2, config["rule"])
        costs[name] = {
            "rows": entry["rows"],
            # A dataset with unusable variances is registered with K = 1.
            "k_needed": rule.needed_time_samples(sigma2, entry["rows"], config["rule"])
            if usable
            else 1,
            "seconds_per_evaluation": per_evaluation[name],
        }
    caps = rule.shared_budget(costs, config["rule"])
    record_datasets: dict[str, Any] = {}
    details: dict[str, str] = {}
    for name, entry in datasets.items():
        entry = dict(entry)
        if "detail" in entry:
            details[name] = entry.pop("detail")
        if entry["status"] == "completed":
            entry.pop("seconds")
            entry.update(caps[name])
        record_datasets[name] = entry
    write_record(
        out / "timing.json",
        {
            "seconds_per_row_evaluation": per_evaluation,
            "seconds": {n: d["seconds"] for n, d in completed.items()},
            "failure_details": details,
        },
    )
    record = {
        "datasets": record_datasets,
        "enable_ptb": bool(enable_ptb),
        "batch_size": int(settings["batch_size"]),
        "precision": settings["precision"],
        "generator_device": settings["generator_device"],
        "checkpoint": dict(checkpoint),
        "rows": config["rows"],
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
    out = ROOT / RELATIVE_OUT / "pilot"
    for name in ("timing.json", "pilot.json", "registration.json"):
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    settings = CONFIG["evaluation"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(settings["generator_device"])
    model, checkpoint = _model(CONFIG["checkpoint"], device)
    tokenizer = _tokenizer()
    datasets = pilot_datasets(
        model,
        lambda n: build_rows(n, tokenizer, enable_ptb=args.enable_ptb),
        enable_ptb=args.enable_ptb,
        batch_size=int(settings["batch_size"]),
        precision=settings["precision"],
        device=device,
    )
    registration = finish_pilot(
        ROOT,
        datasets,
        enable_ptb=args.enable_ptb,
        checkpoint=checkpoint,
        environment=_environment(device),
    )
    print(json.dumps(json_value(registration["datasets"]), indent=1))


# --- the registered run -------------------------------------------------------------


def run_dataset(
    name: str,
    registration: Mapping[str, Any],
    *,
    registration_sha256: str,
    out: Path,
    model: Any,
    build: Callable[[str], dict[str, Any]],
    device: torch.device,
    environment: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Evaluate one registered dataset unless it has a readable result.

    Returns the outcome (``"kept"``, ``"completed"`` or ``"raised"``) and
    notes (the error class; an unreadable result moved aside). A failure is
    recorded; an interruption is recorded and raised again.
    """
    entry = registration["datasets"][name]
    directory = out / RECORDS.name
    result_path = directory / f"{name}.json"
    notes: dict[str, Any] = {}
    if result_path.exists():
        if read_record(result_path) is not None:
            return "kept", notes
        number = next_number(directory, f"{name}.unreadable-")
        aside = directory / f"{name}.unreadable-{number}.json"
        result_path.rename(aside)
        notes["unreadable_result_moved_to"] = aside.name
    attempt = next_number(directory, f"{name}.failure-")
    try:
        if device.type != registration["generator_device"]:
            raise ValueError(
                f"the device is {device.type}, not the registered "
                f"{registration['generator_device']}"
            )
        built = build(name)
        digest = rows_sha256(built["input_ids"])
        if digest != entry["rows_sha256"]:
            raise ValueError(f"{name}: the rows are not the registered ones")
        mask_digest = target_mask_sha256(built["target_mask"])
        if mask_digest != entry["target_mask_sha256"]:
            raise ValueError(f"{name}: the target mask is not the registered one")
        if rule.normalized(built["counts"]) != entry["counts"]:
            raise ValueError(
                f"{name}: the counts of the cut are not the registered ones"
            )
        values, _ = evaluate_rows(
            model,
            built["input_ids"],
            built["target_mask"],
            num_time_samples=int(entry["num_time_samples"]),
            num_replicates=int(entry["num_replicates"]),
            seed=int(entry["seed"]),
            batch_size=int(registration["batch_size"]),
            t_min=float(registration["rule"]["t_min"]),
            precision=registration["precision"],
            device=device,
        )
    except BaseException as error:
        write_record(
            directory / f"{name}.failure-{attempt}.json",
            {
                "dataset": name,
                "attempt": attempt,
                "error": type(error).__name__,
                "registration_sha256": registration_sha256,
            },
        )
        # The message and traceback may hold local paths: kept apart.
        (directory / f"{name}.failure-{attempt}.txt").write_text(
            f"{error}\n{traceback.format_exc()}"
        )
        if not isinstance(error, Exception):
            raise
        notes["error"] = type(error).__name__
        return "raised", notes
    per_row = built["target_mask"].sum(dim=1).tolist()
    write_record(
        result_path,
        {
            "dataset": name,
            "registration_sha256": registration_sha256,
            "attempt": attempt,
            "seed": int(entry["seed"]),
            "num_time_samples": int(entry["num_time_samples"]),
            "num_replicates": int(entry["num_replicates"]),
            "batch_size": int(registration["batch_size"]),
            "precision": registration["precision"],
            "rows_sha256": digest,
            "target_mask_sha256": mask_digest,
            "generator_device": device.type,
            "checkpoint": registration["checkpoint"],
            "code_digest": registration["code_digest"],
            "t_min": float(registration["rule"]["t_min"]),
            "scored_tokens": int(sum(per_row)),
            "scored_tokens_per_row": per_row,
            "counts": built["counts"],
            "values": values,
            "environment": dict(environment or {}),
        },
    )
    return "completed", notes


def _stored(
    out: Path,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[str]]:
    """The readable results and failure records, and notes on the rest.

    Raises:
        ValueError: For a record whose name is not that of a dataset of
            the suite.
    """
    directory = out / RECORDS.name
    results: dict[str, Any] = {}
    failures: dict[str, list[dict[str, Any]]] = {}
    notes = [f"temporary file ignored: {name}" for name in temporaries(directory)]
    if not directory.is_dir():
        return results, failures, notes
    pattern = re.compile(
        r"(?P<name>[a-z_0-9]+?)(?:\.(?P<kind>failure|unreadable)-(?P<n>\d+))?\.json"
    )
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("invocation-"):
            continue
        match = pattern.fullmatch(path.name)
        if match is None or match["name"] not in rule.ORDER:
            raise ValueError(f"a record for no dataset of the suite: {path.name}")
        name = str(match["name"])
        if match["kind"] == "unreadable":
            notes.append(f"unreadable result moved aside: {path.name}")
            continue
        record = read_record(path)
        if record is None:
            notes.append(f"unreadable record ignored: {path.name}")
            continue
        if match["kind"] == "failure":
            failures.setdefault(name, []).append(record)
        else:
            results[name] = record
    for name in failures:
        failures[name].sort(key=lambda record: int(record.get("attempt", 0)))
    return results, failures, notes


def judgement_path(root: Path) -> Path:
    return root / RELATIVE_OUT / "judgement.json"


def run_all(
    root: Path,
    *,
    setup: Callable[
        [Mapping[str, Any]],
        tuple[Any, Callable[[str], dict[str, Any]], torch.device, Mapping[str, Any]],
    ],
) -> dict[str, Any]:
    """One invocation of the registered run; returns its record.

    An invocation refused by the guard (or after the judgement) writes
    nothing and is not a run. Every other invocation writes a numbered
    invocation record, also when ``setup`` (loading the checkpoint and the
    tokenizer) fails or the run is interrupted.
    """
    registration, digest, _ = check_registration(root)
    if judgement_path(root).exists():
        raise RegistrationError("the judgement exists; nothing is evaluated after it")
    out = root / RELATIVE_OUT
    directory = out / RECORDS.name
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
            model, build, device, environment = setup(registration)
        except BaseException as error:
            invocation["setup_failed"] = type(error).__name__
            raise
        for name in rule.ORDER:
            if registration["datasets"][name]["status"] != "registered":
                continue
            current = name
            invocation["attempted"].append(name)
            outcome, notes = run_dataset(
                name,
                registration,
                registration_sha256=digest,
                out=out,
                model=model,
                build=build,
                device=device,
                environment=environment,
            )
            current = None
            if notes:
                invocation["notes"][name] = notes
            if outcome == "raised":
                invocation["raised"][name] = notes["error"]
            else:
                invocation[outcome].append(name)
    except BaseException as error:
        if current is not None:
            invocation["raised"][current] = type(error).__name__
        invocation["interrupted"] = type(error).__name__
        raise
    finally:
        number = next_number(directory, "invocation-")
        write_record(directory / f"invocation-{number}.json", invocation)
    return invocation


def _raised(out: Path, registration_sha256: str) -> set[str]:
    """The datasets that some invocation of this registration attempted and
    that raised."""
    raised: set[str] = set()
    for path in (out / RECORDS.name).glob("invocation-*.json"):
        record = read_record(path)
        if record and record.get("registration_sha256") == registration_sha256:
            raised |= set(record.get("raised", {}))
    return raised


def judge_all(root: Path, *, finalize_with_failures: bool = False) -> dict[str, Any]:
    """Judge from the stored result and failure records, each checked
    against the registration (invocation records only show which datasets
    were attempted and raised).

    With a stored judgement, only verify it. Otherwise refuse while a
    registered dataset was never attempted (neither a result nor a failure
    that an invocation record shows raised). If a registered dataset has no
    valid result, any dataset failed in the pilot, or no dataset would be
    evaluated, write nothing and return the datasets that would be failed,
    unless ``finalize_with_failures``. The judgement is written once.
    """
    registration, digest, _ = check_registration(root)
    out = root / RELATIVE_OUT
    results, failures, notes = _stored(out)
    found = rule.judge(registration, digest, results, failures)
    judged = {**found, "notes": notes}
    path = judgement_path(root)
    if path.exists():
        if read_record(path) != rule.normalized(judged):
            raise ValueError("the stored judgement differs from the recomputed one")
        return judged
    registered = [
        name
        for name in rule.ORDER
        if registration["datasets"][name]["status"] == "registered"
    ]
    raised = _raised(out, digest)
    never = [
        name
        for name in registered
        if name not in results and not (failures.get(name) and name in raised)
    ]
    if never:
        raise RegistrationError(
            f"never attempted: {never}; run the registered run (`run`) first"
        )
    pending = [
        name for name in rule.ORDER if judged["datasets"][name]["status"] == rule.FAILED
    ]
    no_evaluated = not any(
        value["status"] in rule.EVALUATED for value in found["datasets"].values()
    )
    if (pending or no_evaluated) and not finalize_with_failures:
        return {
            "finalised": False,
            "would_be_failed": pending,
            "no_evaluated_dataset": no_evaluated,
        }
    write_record(path, judged)
    return judged


def run_command(args: argparse.Namespace) -> None:
    def setup(
        registration: Mapping[str, Any],
    ) -> tuple[Any, Callable[[str], dict[str, Any]], torch.device, dict[str, Any]]:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device(registration["generator_device"])
        model, _ = _model(registration["checkpoint"], device)
        tokenizer = _tokenizer()
        enable_ptb = bool(registration["enable_ptb"])
        return (
            model,
            lambda n: build_rows(n, tokenizer, enable_ptb=enable_ptb),
            device,
            _environment(device),
        )

    invocation = run_all(ROOT, setup=setup)
    print(json.dumps(json_value(invocation), indent=1))


def judge_command(args: argparse.Namespace) -> None:
    judged = judge_all(ROOT, finalize_with_failures=args.finalize_with_failures)
    if judged.get("finalised") is False:
        failed = ", ".join(judged["would_be_failed"]) or "none"
        print(f"not finalised: these datasets would be judged failed: {failed}")
        if judged["no_evaluated_dataset"]:
            print("no dataset would be evaluated")
        print("run `run` again, or pass --finalize-with-failures to finalise")
        return
    print(json.dumps(json_value(judged), indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pilot = commands.add_parser("pilot")
    pilot.add_argument("--enable-ptb", action="store_true")
    pilot.set_defaults(handler=pilot_command)
    commands.add_parser("run").set_defaults(handler=run_command)
    judge = commands.add_parser("judge")
    judge.add_argument("--finalize-with-failures", action="store_true")
    judge.set_defaults(handler=judge_command)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
