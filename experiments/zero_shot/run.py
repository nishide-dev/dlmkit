"""The comparison of the published MDLM OpenWebText checkpoint
(``kuleshov-group/mdlm-owt``) with the zero-shot suite, by the rule of
``docs/concepts/evaluation/benchmarks.md`` ("The comparison rule"), whose
constants are in config.json.

Run from the repository root, on one GPU:

    RUN="uv run --extra datasets python experiments/zero_shot/run.py"
    CUDA_VISIBLE_DEVICES=<gpu> $RUN pilot            # add --enable-ptb for PTB
    # commit outputs/zero_shot/pilot/{pilot,registration}.json as
    # experiments/zero_shot/registered/{pilot,registration}.json
    CUDA_VISIBLE_DEVICES=<gpu> $RUN run
    CUDA_VISIBLE_DEVICES="" $RUN judge

``pilot`` builds the rows of every enabled dataset (the registered variant,
one stream per dataset), evaluates the first ``pilot_rows`` of each with
``K = 1``, ``R = 2`` and the seed ``C + j``, and writes the pilot record and
the registration computed from it (each dataset's ``K`` by the sizing rule,
the seeds ``C + 100 + j``, the batch size and the precision of config.json,
and the datasets registered as failed or not evaluated). Both are copied
into ``experiments/zero_shot/registered/`` and committed before ``run``.

``run`` refuses to start unless that registration and pilot record are
committed and unchanged, the working tree is clean under ``src/``,
``experiments/zero_shot/`` and ``uv.lock``, and config.json is the one the
pilot used. It reads ``K``, the seeds, the batch size, the precision and the
checkpoint only from the registration. Each dataset is evaluated with one
generator seeded once with its seed and advanced across the batches in row
order, so the values depend on the batch size (which is why it is
registered). Each completed dataset's per-row, per-replicate estimates are
written at once; a later ``run`` keeps them and evaluates only the datasets
without a result, with the same seeds, recording the failed attempts before.
When every registered dataset has a result or a failure, ``run`` judges.

``judge`` recomputes every value and status from the stored per-row
estimates (a stored status is never read) and refuses a stored judgement
that differs.

Everything is written to the git-ignored outputs/zero_shot/; the datasets,
the tokenizer and the checkpoint are downloaded into the Hugging Face cache.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import time
import traceback
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
OUT = ROOT / "outputs" / "zero_shot"
RECORDS = OUT / "run"
REGISTERED_DIRECTORY = Path("experiments") / "zero_shot" / "registered"
CLEAN_PATHS = ("src", "experiments/zero_shot", "uv.lock")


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


class RegistrationError(RuntimeError):
    """The registered run may not start."""


# --- files --------------------------------------------------------------------------


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def json_value(value: Any) -> Any:
    """``value`` with each non-finite float written as ``"nan"``, ``"inf"``
    or ``"-inf"``, so that the record is valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_value(v) for v in value]
    return value


def _write(path: Path, value: Any) -> bytes:
    """Write a record once; an existing record is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path.name} already exists; records are never replaced")
    text = json.dumps(json_value(value), indent=1, allow_nan=False) + "\n"
    with path.open("x") as handle:
        handle.write(text)
    return text.encode()


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )


def _code(root: Path = ROOT) -> dict[str, Any]:
    status = _git(root, "status", "--porcelain").stdout.strip()
    return {
        "commit": _git(root, "rev-parse", "HEAD").stdout.strip(),
        "dirty": bool(status),
    }


def _versions() -> dict[str, Any]:
    import importlib.metadata

    versions: dict[str, Any] = {"python": platform.python_version()}
    for name in ("dlmkit", "torch", "transformers", "huggingface-hub", "pyarrow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def rows_sha256(input_ids: torch.Tensor) -> str:
    """The SHA-256 of the rows as int64 bytes in row-major order."""
    return _sha256_bytes(input_ids.to(torch.int64).contiguous().numpy().tobytes())


# --- the registration guard --------------------------------------------------------


def check_registration(root: Path = ROOT) -> tuple[dict[str, Any], str]:
    """The committed registration and its SHA-256.

    Raises:
        RegistrationError: If the registration or the pilot record is
            missing, not committed at HEAD, or changed; if the working tree is
            not clean under ``src/``, ``experiments/zero_shot/`` or
            ``uv.lock``; or if the pilot record or config.json is not the one
            the registration names.
    """
    directory = REGISTERED_DIRECTORY
    names = {
        "registration": directory / "registration.json",
        "pilot": directory / "pilot.json",
    }
    for label, relative in names.items():
        if not (root / relative).is_file():
            raise RegistrationError(f"no {label} file at {relative}")
    for label, relative in names.items():
        if _git(root, "cat-file", "-e", f"HEAD:{relative.as_posix()}").returncode != 0:
            raise RegistrationError(f"the {label} file is not committed at HEAD")
    status = _git(
        root, "status", "--porcelain", "--untracked-files=all", "--", *CLEAN_PATHS
    )
    if status.returncode != 0 or status.stdout.strip():
        raise RegistrationError(
            "the working tree is not clean under " + ", ".join(CLEAN_PATHS)
        )
    content = (root / names["registration"]).read_bytes()
    registration = json.loads(content)
    pilot = _sha256_bytes((root / names["pilot"]).read_bytes())
    if registration.get("pilot_sha256") != pilot:
        raise RegistrationError("the pilot record is not the one registered")
    config = _sha256_bytes(
        (root / "experiments" / "zero_shot" / "config.json").read_bytes()
    )
    if registration.get("config_sha256") != config:
        raise RegistrationError("config.json is not the one the pilot used")
    return registration, _sha256_bytes(content)


# --- rows and draws ----------------------------------------------------------------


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
) -> tuple[list[list[float]], float]:
    """Each row's truncated estimate in each replicate, in nats per scored
    token, and the seconds taken.

    One generator on ``device``, seeded once, is advanced across the batches
    in row order; ``masked_diffusion_nelbo`` draws, for each replicate, an
    offset per row and stratum and the masks per position from it.
    """
    from dlmkit.evaluation import masked_diffusion_nelbo

    generator = torch.Generator(device=device).manual_seed(seed)
    values: list[list[float]] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for begin in range(0, input_ids.shape[0], batch_size):
        ids = input_ids[begin : begin + batch_size].to(device)
        mask = target_mask[begin : begin + batch_size].to(device)
        with _precision(precision, device):
            bound = masked_diffusion_nelbo(
                model,
                ids,
                target_mask=mask,
                num_time_samples=num_time_samples,
                num_replicates=num_replicates,
                generator=generator,
                t_min=t_min,
            )
        per_token = bound.sequence_nll / bound.tokens_per_sequence.to(torch.float64)
        values.extend(per_token.T.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return values, time.time() - start


def _model(
    entry: Mapping[str, Any], device: torch.device
) -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    from dlmkit.models import convert_checkpoint

    path = Path(
        hf_hub_download(entry["repository"], entry["file"], revision=entry["revision"])
    )
    digest = data._sha256_file(path)
    if digest != entry["model_sha256"]:
        raise ValueError(f"another {entry['file']}: SHA-256 {digest}")
    model = convert_checkpoint(entry["name"], path).to(device)
    return model, {
        **dict(entry),
        "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
    }


def _tokenizer() -> Any:
    from transformers import AutoTokenizer

    settings = CONFIG["rows"]
    return AutoTokenizer.from_pretrained(
        settings["tokenizer"], revision=settings["tokenizer_revision"]
    )


def _environment(device: torch.device) -> dict[str, Any]:
    environment: dict[str, Any] = {"versions": _versions(), "code": _code()}
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(device)
        environment["cuda"] = torch.version.cuda
        environment["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
        environment["tf32_cudnn"] = torch.backends.cudnn.allow_tf32
    return environment


# --- the pilot ---------------------------------------------------------------------


def pilot_datasets(
    model: Any,
    build: Callable[[str], dict[str, Any]],
    *,
    enable_ptb: bool,
    batch_size: int,
    precision: str,
    device: torch.device,
) -> dict[str, Any]:
    """The pilot of every dataset: the first ``pilot_rows`` rows with
    ``K = 1``, ``R = 2`` and the seed ``C + j``; ``"not evaluated"`` for PTB
    unless enabled, ``"failed"`` with the error class if a dataset cannot be
    loaded or raises."""
    settings = rule.RULE
    datasets: dict[str, Any] = {}
    for name in rule.ORDER:
        if CONFIG["datasets"][name]["opt_in"] and not enable_ptb:
            datasets[name] = {
                "status": rule.NOT_EVALUATED,
                "reason": "not enabled (read only with --enable-ptb)",
            }
            continue
        k = int(settings["pilot_num_time_samples"])
        r = int(settings["num_replicates"])
        try:
            built = build(name)
            count = min(int(settings["pilot_rows"]), built["input_ids"].shape[0])
            values, seconds = evaluate_rows(
                model,
                built["input_ids"][:count],
                built["target_mask"][:count],
                num_time_samples=k,
                num_replicates=r,
                seed=rule.pilot_seed(name),
                batch_size=batch_size,
                t_min=float(settings["t_min"]),
                precision=precision,
                device=device,
            )
        except Exception as error:
            # Only the error class goes into the record, which is committed;
            # the message and traceback (which may hold local paths) are
            # returned apart, for the git-ignored outputs.
            datasets[name] = {
                "status": rule.FAILED,
                "error": type(error).__name__,
                "detail": f"{error}\n{traceback.format_exc()}",
            }
            continue
        datasets[name] = {
            "status": "completed",
            "pilot_rows": count,
            "seed": rule.pilot_seed(name),
            "num_time_samples": k,
            "num_replicates": r,
            "values": values,
            "seconds": seconds,
            "row_evaluations": count * k * r,
            "rows": int(built["input_ids"].shape[0]),
            "rows_sha256": rows_sha256(built["input_ids"]),
            "scored_tokens": int(built["target_mask"].sum()),
            "counts": built["counts"],
        }
    return datasets


def pilot_command(args: argparse.Namespace) -> None:
    out = Path(args.output) / "pilot"
    for name in ("pilot.json", "registration.json"):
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
    for name, entry in datasets.items():
        detail = entry.pop("detail", None)
        if detail is not None:
            path = out / "failures" / f"{name}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(detail)
    record = {
        "datasets": datasets,
        "enable_ptb": bool(args.enable_ptb),
        "batch_size": int(settings["batch_size"]),
        "precision": settings["precision"],
        "generator_device": settings["generator_device"],
        "checkpoint": checkpoint,
        "rows": CONFIG["rows"],
        "environment": _environment(device),
    }
    content = _write(out / "pilot.json", record)
    registration = rule.build_registration(
        json.loads(content),
        config_sha256=_sha256_bytes((HERE / "config.json").read_bytes()),
        pilot_sha256=_sha256_bytes(content),
    )
    _write(out / "registration.json", registration)
    print(json.dumps(json_value(registration["datasets"]), indent=1))


# --- the registered run ------------------------------------------------------------


def run_dataset(
    name: str,
    registration: Mapping[str, Any],
    *,
    registration_sha256: str,
    out: Path,
    model: Any,
    build: Callable[[str], dict[str, Any]],
    device: torch.device,
) -> str:
    """Evaluate one registered dataset unless it has a result: ``"kept"``,
    ``"completed"`` or ``"failed"`` (a failure record is written; an
    interruption is recorded and raised again)."""
    entry = registration["datasets"][name]
    directory = out / RECORDS.name
    result_path = directory / f"{name}.json"
    if result_path.exists():
        stored = json.loads(result_path.read_text())
        if stored["registration_sha256"] != registration_sha256:
            raise RegistrationError(
                f"{result_path.name} belongs to another registration"
            )
        return "kept"
    previous = len(list(directory.glob(f"{name}.failure-*.json")))
    attempt = previous + 1
    try:
        built = build(name)
        digest = rows_sha256(built["input_ids"])
        if digest != entry["rows_sha256"]:
            raise ValueError(f"{name}: the rows are not the registered ones ({digest})")
        values, seconds = evaluate_rows(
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
        _write(
            directory / f"{name}.failure-{attempt}.json",
            {
                "dataset": name,
                "attempt": attempt,
                "error": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
                "registration_sha256": registration_sha256,
            },
        )
        if not isinstance(error, Exception):
            raise
        return "failed"
    _write(
        result_path,
        {
            "dataset": name,
            "registration_sha256": registration_sha256,
            "attempt": attempt,
            "previous_failures": previous,
            "seed": int(entry["seed"]),
            "num_time_samples": int(entry["num_time_samples"]),
            "num_replicates": int(entry["num_replicates"]),
            "batch_size": int(registration["batch_size"]),
            "precision": registration["precision"],
            "rows_sha256": digest,
            "scored_tokens": int(built["target_mask"].sum()),
            "scored_tokens_per_row": built["target_mask"].sum(dim=1).tolist(),
            "counts": built["counts"],
            "seconds": seconds,
            "values": values,
            "environment": _environment(device),
        },
    )
    return "completed"


def _float_rows(values: Sequence[Sequence[Any]]) -> list[list[float]]:
    return [[float(v) for v in row] for row in values]


def _stored(out: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    directory = out / RECORDS.name
    results: dict[str, Any] = {}
    failures: dict[str, list[dict[str, Any]]] = {}
    for name in rule.ORDER:
        path = directory / f"{name}.json"
        if path.exists():
            stored = json.loads(path.read_text())
            results[name] = {
                "values": _float_rows(stored["values"]),
                "scored_tokens": stored["scored_tokens"],
                "counts": stored["counts"],
            }
        attempts = sorted(
            directory.glob(f"{name}.failure-*.json"),
            key=lambda p: int(p.stem.rsplit("-", 1)[1]),
        )
        if attempts:
            failures[name] = [json.loads(p.read_text()) for p in attempts]
    return results, failures


def judge_command(out: Path, registration: Mapping[str, Any]) -> dict[str, Any]:
    """Judge from the stored per-row estimates; write the judgement, or
    refuse a stored judgement that differs."""
    results, failures = _stored(out)
    judged = rule.judge(registration, results, failures)
    path = out / "judgement.json"
    comparable = json.loads(json.dumps(json_value(judged)))
    if path.exists():
        if json.loads(path.read_text()) != comparable:
            raise ValueError("the stored judgement differs from the recomputed one")
        return judged
    _write(path, judged)
    return judged


def _complete(out: Path, registration: Mapping[str, Any]) -> bool:
    results, failures = _stored(out)
    return all(
        name in results or name in failures
        for name, entry in registration["datasets"].items()
        if entry["status"] == "registered"
    )


def run_command(args: argparse.Namespace) -> None:
    registration, digest = check_registration(ROOT)
    out = Path(args.output)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(registration["generator_device"])
    model, _ = _model(registration["checkpoint"], device)
    tokenizer = _tokenizer()
    enable_ptb = bool(registration["enable_ptb"])
    outcomes: dict[str, str] = {}
    for name in rule.ORDER:
        if registration["datasets"][name]["status"] != "registered":
            continue
        outcomes[name] = run_dataset(
            name,
            registration,
            registration_sha256=digest,
            out=out,
            model=model,
            build=lambda n: build_rows(n, tokenizer, enable_ptb=enable_ptb),
            device=device,
        )
    invocations = sorted((out / RECORDS.name).glob("invocation-*.json"))
    _write(
        out / RECORDS.name / f"invocation-{len(invocations) + 1}.json",
        {"outcomes": outcomes, "registration_sha256": digest, "code": _code()},
    )
    print(json.dumps(outcomes))
    if _complete(out, registration):
        judged = judge_command(out, registration)
        print(judged["summary"])


def judge_main(args: argparse.Namespace) -> None:
    registration, _ = check_registration(ROOT)
    judged = judge_command(Path(args.output), registration)
    print(json.dumps(json_value(judged), indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(OUT))
    commands = parser.add_subparsers(dest="command", required=True)
    pilot = commands.add_parser("pilot")
    pilot.add_argument("--enable-ptb", action="store_true")
    pilot.set_defaults(handler=pilot_command)
    commands.add_parser("run").set_defaults(handler=run_command)
    commands.add_parser("judge").set_defaults(handler=judge_main)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
