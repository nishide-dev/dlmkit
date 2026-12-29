"""A descriptive MAUVE measurement of the two registered runs of the ReMDM
comparison (``experiments/remdm/``), beside the published MAUVE of Table 1
of Wang et al. (arXiv:2503.00307v4) at T = 128, by the constants of
config.json (``docs/concepts/evaluation/benchmarks.md``, "MAUVE of the
registered runs (descriptive)"). It gives no verdict and changes no status
of the registered comparison.

Run from the repository root, after the registered run is judged:

    SCRIPT=experiments/remdm_mauve/run.py
    RUN="uv run --locked --extra datasets --extra mauve python $SCRIPT"
    CUDA_VISIBLE_DEVICES="" $RUN blocks          # optional: reference runs it
    CUDA_VISIBLE_DEVICES=<gpu> $RUN reference
    CUDA_VISIBLE_DEVICES=<gpu> $RUN samples --remdm-outputs <outputs/remdm of the run>
    CUDA_VISIBLE_DEVICES="" $RUN report

``blocks`` (CPU) reads the last ``documents`` documents of the pinned
OpenWebText file (checked by size, SHA-256 and row count), encodes them with
the scorer's pinned tokenizer.json, packs them in groups of
``documents_per_group`` documents by MDLM's convention (``pack_documents``
with ``<|endoftext|>`` as separator, BOS and EOS), refuses another number of
rows than config.json's, and draws ``blocks`` rows uniformly without
replacement from ``draw_seed``. ``reference`` (GPU) builds the blocks if
they are not there, decodes each block as the registered scoring decodes a
sample, and computes its feature with ``text_features`` and the pinned
GPT-2 Large. ``samples`` (GPU) refuses unless the registered run's
judgement is the one the ReMDM tooling recomputes now from the stored
records and the committed registration (pinned by SHA-256) and judges the
run completed; it then reads each run's tokens files, checks every chunk's
record and tokens file against the registration as the judgement does,
decodes and featurises the 2,500 samples of each run. ``report`` (CPU, the
extra ``mauve``) needs the features of both runs, checks every feature file
against its record and computes, for each run, ``mauve_over_seeds`` over
config.json's seeds, and the ReMDM - MDLM difference at each seed; it
writes the report once. Nothing in it compares a value with the published
one.

Every command but ``blocks`` refuses to start unless the working tree is
clean under ``CLEAN_PATHS``; each record holds the commit, the SHA-256 of
config.json and the versions. Each set of features is written first and
its record last, each atomically, so a step that is interrupted leaves at
most a feature file without a record (and, after a hard kill, temporary
files ``.<name>.tmp-<pid>``, never read); started again, it removes that
file, keeps every set whose record exists and matches its features (for
the samples, also the judged input the record names), and computes only
what is missing. A record is never replaced: one that cannot be read, or
whose features are missing or do not match it, is refused before the step
writes or removes anything. Leftover temporaries are neither read nor
removed. Everything goes to the git-ignored
outputs/remdm_mauve/.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

import dlmkit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG_BYTES = (HERE / "config.json").read_bytes()
CONFIG = json.loads(CONFIG_BYTES)
OUT = ROOT / "outputs" / "remdm_mauve"
RESULT = OUT / "report.json"
REMDM_OUT = ROOT / "outputs" / "remdm"
CLEAN_PATHS = ("src", "experiments/remdm", "experiments/remdm_mauve", "uv.lock")
MAUVE_KEYS = (
    "num_buckets",
    "pca_max_data",
    "kmeans_explained_var",
    "kmeans_num_redo",
    "kmeans_max_iter",
    "divergence_curve_discretization_size",
    "mauve_scaling_factor",
)


def _remdm(name: str) -> ModuleType:
    """A module of experiments/remdm/, loaded from its file (read only)."""
    path = ROOT / "experiments" / "remdm" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"remdm_mauve_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


remdm_run = _remdm("run")
rule = remdm_run.rule
write_record = remdm_run.write_record
read_record = remdm_run.read_record
read_tokens = remdm_run.read_tokens


class RefusedError(RuntimeError):
    """A step may not start."""


# --- hashes -------------------------------------------------------------------------


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_texts(texts: Sequence[str]) -> str:
    """The SHA-256 of the texts as a JSON list (UTF-8, ASCII escapes)."""
    return sha256_bytes(json.dumps(list(texts)).encode())


def features_sha256(features: torch.Tensor) -> str:
    """The SHA-256 of the features as little-endian float32, row by row."""
    array = features.detach().to("cpu", torch.float32).contiguous().numpy()
    return sha256_bytes(array.astype("<f4").tobytes())


def rows_sha256(rows: torch.Tensor) -> str:
    """The SHA-256 of int32 rows, row by row (as experiments/mdlm_owt_bound
    records its validation rows)."""
    return sha256_bytes(rows.to(torch.int32).contiguous().numpy().tobytes())


# --- the reference blocks -----------------------------------------------------------


def read_column(path: Path, column: str) -> list[str]:
    """One column of a Parquet file, in its order."""
    import pyarrow.parquet as parquet

    return parquet.read_table(path, columns=[column]).column(column).to_pylist()


def _hub_fetch(repository: str, filename: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(repository, filename, repo_type="dataset", revision=revision)
    )


def load_documents(
    reference: Mapping[str, Any],
    *,
    fetch: Callable[[str, str, str], Path] = _hub_fetch,
    read: Callable[[Path, str], list[str]] = read_column,
) -> list[str]:
    """The last ``documents`` documents of the pinned file, in its order.

    Raises:
        ValueError: If the file's size, SHA-256 or number of rows is not the
            pinned one, or it holds fewer rows than ``documents``.
    """
    path = fetch(reference["repository"], reference["file"], reference["revision"])
    size = path.stat().st_size
    if size != int(reference["file_size"]):
        raise ValueError(f"the file has {size} bytes, not {reference['file_size']}")
    digest = sha256_file(path)
    if digest != reference["file_sha256"]:
        raise ValueError(f"the file's SHA-256 is {digest}, not the pinned one")
    texts = read(path, reference["column"])
    if len(texts) != int(reference["file_rows"]):
        raise ValueError(
            f"the file has {len(texts)} rows, not {reference['file_rows']}"
        )
    count = int(reference["documents"])
    if count > len(texts):
        raise ValueError(f"cannot take {count} documents of {len(texts)}")
    return texts[len(texts) - count :]


def build_rows(
    documents: Sequence[str],
    encode: Callable[[list[str]], list[list[int]]],
    *,
    eos: int,
    block_size: int,
    documents_per_group: int,
) -> tuple[torch.Tensor, dict[str, int]]:
    """The rows of MDLM's packing: per consecutive group of documents, the
    documents encoded, each followed by ``eos``, joined, cut into pieces of
    ``block_size - 2`` tokens framed by ``eos`` on both sides, the group's
    remainder dropped. int32, ``[rows, block_size]``."""
    from dlmkit.data import pack_documents

    pieces: list[torch.Tensor] = []
    counts = {"groups": 0, "documents": 0, "stream_tokens": 0, "dropped_tokens": 0}
    for start in range(0, len(documents), documents_per_group):
        group = list(documents[start : start + documents_per_group])
        packed = pack_documents(
            encode(group), block_size, separator_id=eos, bos_id=eos, eos_id=eos
        )
        if packed.sequences:
            pieces.append(torch.tensor(packed.sequences, dtype=torch.int32))
        counts["groups"] += 1
        counts["documents"] += packed.documents
        counts["stream_tokens"] += packed.tokens
        counts["dropped_tokens"] += packed.dropped
    rows = (
        torch.cat(pieces) if pieces else torch.empty((0, block_size), dtype=torch.int32)
    )
    return rows, {**counts, "rows": int(rows.shape[0])}


def draw_indices(total: int, count: int, *, seed: int) -> list[int]:
    """``count`` of ``range(total)``, uniformly without replacement: the first
    ``count`` of ``torch.randperm(total)`` on a CPU generator seeded
    ``seed``, in ascending order."""
    if not 0 < count <= total:
        raise ValueError(f"cannot draw {count} of {total} rows")
    generator = torch.Generator().manual_seed(int(seed))
    chosen = torch.randperm(total, generator=generator)[:count]
    return sorted(int(i) for i in chosen.tolist())


def reference_blocks(
    documents: Sequence[str],
    encode: Callable[[list[str]], list[list[int]]],
    reference: Mapping[str, Any],
    *,
    draw_seed: int,
) -> tuple[list[list[int]], dict[str, Any]]:
    """The reference blocks and what identifies them.

    Raises:
        ValueError: If there are not ``documents`` documents, or the packing
            gives another number of rows than ``rows`` or other rows than
            those of ``rows_sha256``.
    """
    if len(documents) != int(reference["documents"]):
        raise ValueError(f"{len(documents)} documents, not {reference['documents']}")
    rows, counts = build_rows(
        documents,
        encode,
        eos=int(reference["eos_token_id"]),
        block_size=int(reference["block_size"]),
        documents_per_group=int(reference["documents_per_group"]),
    )
    if counts["rows"] != int(reference["rows"]):
        raise ValueError(
            f"the packing gives {counts['rows']} rows, not {reference['rows']}"
        )
    digest = rows_sha256(rows)
    if digest != reference["rows_sha256"]:
        raise ValueError(f"the rows' SHA-256 is {digest}, not the pinned one")
    indices = draw_indices(counts["rows"], int(reference["blocks"]), seed=draw_seed)
    blocks = rows[indices].tolist()
    return blocks, {
        **counts,
        "documents_sha256": sha256_texts(documents),
        "rows_sha256": digest,
        "draw_seed": int(draw_seed),
        "indices": indices,
        "indices_sha256": sha256_bytes(json.dumps(indices).encode()),
        "blocks": len(blocks),
        "blocks_sha256": rule.tokens_sha256(blocks),
    }


# --- the samples --------------------------------------------------------------------


def load_registration(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    """The committed registration, refused unless its SHA-256 is pinned."""
    content = path.read_bytes()
    digest = sha256_bytes(content)
    if digest != expected_sha256:
        raise RefusedError(
            f"the registration's SHA-256 is {digest}, not the pinned {expected_sha256}"
        )
    return json.loads(content), digest


def run_tokens(
    directory: Path,
    run: str,
    registration: Mapping[str, Any],
    registration_sha256: str,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    """The tokens of every registered chunk of a run, in chunk order, and,
    per chunk, its number of samples, the SHA-256 of its tokens (as the
    record names it) and of its tokens file.

    Each chunk's record and tokens file are checked against the
    registration as the judgement checks them (``chunk_mismatches``).

    Raises:
        ValueError: If the run is not registered, or a chunk has no readable
            record or does not match the registration.
    """
    entry = registration["runs"][run]
    if entry.get("status") != "registered":
        raise ValueError(f"{run} is not a registered run")
    rows: list[list[int]] = []
    files: list[dict[str, Any]] = []
    problems: list[str] = []
    for index in range(len(entry["chunk_sizes"])):
        record = read_record(directory / f"chunk-{index}.json")
        if record is None:
            problems.append(f"chunk {index}: no readable record")
            continue
        path = directory / f"chunk-{index}.tokens.json"
        tokens = read_tokens(path)
        found = rule.chunk_mismatches(
            run, index, record, registration, registration_sha256, tokens
        )
        if found:
            problems += [f"chunk {index}: {m}" for m in found]
            continue
        rows.extend(tokens)
        files.append(
            {
                "chunk": index,
                "samples": len(tokens),
                "tokens_sha256": record["tokens_sha256"],
                "file_sha256": sha256_file(path),
            }
        )
    if problems:
        raise ValueError(f"{run}: " + "; ".join(problems))
    return rows, files


def check_judgement(
    remdm_out: Path, registration: Mapping[str, Any], registration_sha256: str
) -> dict[str, Any]:
    """The registered run's judgement, refused unless it is the one the
    ReMDM tooling recomputes now from the stored chunk and failure records,
    their tokens files and the pinned registration (``rule.judge`` over the
    records as its ``judge`` reads them, with their notes): the check its
    ``judge`` makes of a stored judgement, without its guard on the code
    digest.

    Raises:
        RefusedError: If there is no readable judgement, the stored records
            cannot be judged, or the judgement differs from the recomputed
            one (made by hand, under another registration, or before the
            records changed).
    """
    path = remdm_out / "judgement.json"
    stored = read_record(path)
    if stored is None:
        raise RefusedError(
            "no readable judgement of the registered run; run its judge first"
        )
    try:
        chunks, failures, tokens, notes = remdm_run._stored(remdm_out)
        found = rule.judge(registration, registration_sha256, chunks, failures, tokens)
    except ValueError as error:
        raise RefusedError(f"the stored records cannot be judged: {error}") from error
    if rule.normalized({**found, "notes": notes}) != stored:
        raise RefusedError(
            "the judgement is not the one recomputed from the stored records "
            "and the registration"
        )
    return stored


# --- the features -------------------------------------------------------------------


def decode_rows(scorer: Any, rows: Sequence[Sequence[int]]) -> list[str]:
    """Each row decoded as the registered scoring decodes a sample."""
    return [
        scorer.tokenizer.decode(list(row), skip_special_tokens=False) for row in rows
    ]


def featurise(
    scorer: Any, texts: Sequence[str], features: Mapping[str, Any]
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The features of the texts (``text_features``) and their account."""
    from dlmkit.evaluation import text_features

    found = text_features(
        scorer,
        list(texts),
        max_length=int(features["max_length"]),
        batch_size=int(features["batch_size"]),
    )
    dropped = found.encoded_lengths - found.lengths
    return found.features, {
        "points": int(found.features.shape[0]),
        "width": int(found.features.shape[1]),
        "texts_sha256": sha256_texts(texts),
        "features_sha256": features_sha256(found.features),
        "truncated_texts": int(found.truncated.sum()),
        "dropped_ids": int(dropped.sum()),
        "max_length": int(features["max_length"]),
        "batch_size": int(features["batch_size"]),
    }


def write_tensor(path: Path, tensor: torch.Tensor) -> None:
    """Save a tensor atomically (a temporary file, then a link to the final
    name), never replacing a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path.name} already exists; results are never replaced")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(tensor, temporary)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def load_features(directory: Path, name: str) -> tuple[torch.Tensor, dict[str, Any]]:
    """A feature file with its record, refused unless both are readable and
    the features' SHA-256 is the record's."""
    record = read_record(directory / f"{name}.json")
    if record is None:
        raise RefusedError(f"no readable record {name}.json")
    try:
        features = torch.load(directory / f"{name}.features.pt")
    except Exception as error:
        raise RefusedError(f"{name}: the features cannot be read") from error
    if not isinstance(features, torch.Tensor) or features_sha256(
        features
    ) != record.get("features_sha256"):
        raise RefusedError(f"{name}: the features do not match their record")
    return features, record


def complete_pair(
    directory: Path, name: str, config_sha256: str
) -> dict[str, Any] | None:
    """The record of a complete feature file and record, or ``None`` when
    there is no record yet. Nothing is removed or written.

    The features are written first and the record last, so a feature file
    without a record is left by an interrupted step; the step removes it
    (``remove_orphan``) once every record it reads has been checked, and
    computes it again. A record is never replaced: one that cannot be read,
    whose features are missing or do not match it, or that was computed
    under another config.json, is refused.
    """
    if not (directory / f"{name}.json").exists():
        return None
    _, record = load_features(directory, name)
    if record.get("config_sha256") != config_sha256:
        raise RefusedError(f"{name} was computed under another config.json")
    return record


def remove_orphan(directory: Path, name: str) -> None:
    """Remove a feature file left without its record by an interrupted step."""
    if not (directory / f"{name}.json").exists():
        (directory / f"{name}.features.pt").unlink(missing_ok=True)


def check_identity(record: Mapping[str, Any], key: str, where: str) -> str:
    """A record's SHA-256 field, refused unless present and well formed (64
    lowercase hexadecimal digits)."""
    value = record.get(key)
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise RefusedError(f"{where}: {key} is missing or not a SHA-256")
    return value


IDENTITY_KEYS = (
    "inputs_sha256",
    "registration_sha256",
    "judgement_sha256",
    "tokens_sha256",
)


# --- the report ---------------------------------------------------------------------


def describe(values: Sequence[float]) -> dict[str, float]:
    """The mean and the sample standard deviation (``n - 1``)."""
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values)}


def build_report(
    config: Mapping[str, Any],
    reference: torch.Tensor,
    samples: Mapping[str, torch.Tensor],
    over_seeds: Callable[..., Any],
) -> dict[str, Any]:
    """MAUVE of each run's samples against the reference over the seeds,
    beside the published value, and the ReMDM - MDLM difference at each
    seed.

    ``over_seeds`` is ``mauve_over_seeds`` (or a stand-in with its
    signature and result). A run without features is reported as
    unavailable, and the difference then too. No value is compared with
    the published one.
    """
    settings = config["mauve"]
    seeds = [int(seed) for seed in settings["seeds"]]
    parameters = {key: settings[key] for key in MAUVE_KEYS}
    published = config["published"]
    runs: dict[str, Any] = {}
    per_run: dict[str, list[dict[str, Any]]] = {}
    for run in config["samples"]["runs"]:
        entry: dict[str, Any] = {
            "row": published[run]["row"],
            "published_mauve": published[run]["mauve"],
        }
        if run not in samples:
            runs[run] = {**entry, "available": False, "reason": "no sample features"}
            continue
        found = over_seeds(reference, samples[run], seeds=seeds, **parameters)
        scores = list(found.scores)
        if [int(s) for s in found.seeds] != seeds or len(scores) != len(seeds):
            raise ValueError("the result does not hold one score per seed")
        rows = [
            {
                "seed": seed,
                "mauve": float(score.mauve),
                "mauve_star": float(score.mauve_star),
                "num_buckets": int(score.num_buckets),
            }
            for seed, score in zip(seeds, scores, strict=True)
        ]
        per_run[run] = rows
        first = scores[0]
        runs[run] = {
            **entry,
            "available": True,
            "reference_points": int(first.reference_points),
            "sample_points": int(first.sample_points),
            "first_seed": rows[0],
            "mauve": describe([row["mauve"] for row in rows]),
            "mauve_star": describe([row["mauve_star"] for row in rows]),
            "per_seed": rows,
            "parameters": dict(first.parameters),
            "versions": dict(first.versions),
        }
    first_run, second_run = config["samples"]["runs"]
    published_difference = float(published[second_run]["mauve"]) - float(
        published[first_run]["mauve"]
    )
    difference: dict[str, Any] = {
        "of": f"{second_run} - {first_run}",
        "published_difference": published_difference,
    }
    if first_run in per_run and second_run in per_run:
        rows = [
            {
                "seed": a["seed"],
                "mauve": b["mauve"] - a["mauve"],
                "mauve_star": b["mauve_star"] - a["mauve_star"],
            }
            for a, b in zip(per_run[first_run], per_run[second_run], strict=True)
        ]
        difference.update(
            available=True,
            per_seed=rows,
            mauve=describe([row["mauve"] for row in rows]),
            mauve_star=describe([row["mauve_star"] for row in rows]),
        )
    else:
        difference.update(available=False, reason="a run has no sample features")
    return {
        "seeds": seeds,
        "parameters": parameters,
        "published_source": published["source"],
        "runs": runs,
        "difference": difference,
    }


# --- the commands -------------------------------------------------------------------


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


def _code() -> dict[str, Any]:
    """The commit and whether the tree is clean under ``CLEAN_PATHS``."""
    status = _git("status", "--porcelain", "--untracked-files=all", "--", *CLEAN_PATHS)
    clean = status.returncode == 0 and not status.stdout.strip()
    return {"commit": _git("rev-parse", "HEAD").stdout.strip(), "clean": clean}


def check_clean() -> dict[str, Any]:
    """The commit, refused unless the tree is clean under ``CLEAN_PATHS``."""
    code = _code()
    if not code["clean"]:
        raise RefusedError(
            "the working tree is not clean under " + ", ".join(CLEAN_PATHS)
        )
    return code


def _provenance(code: Mapping[str, Any]) -> dict[str, Any]:
    return {"config_sha256": sha256_bytes(CONFIG_BYTES), "code": dict(code)}


def _versions(*names: str) -> dict[str, Any]:
    import importlib.metadata

    found: dict[str, Any] = {}
    for name in names:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def _pinned_tokenizer() -> Any:
    """The scorer's pinned tokenizer.json, checked by size and SHA-256."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    pin = CONFIG["features"]["scorer"]
    size, digest = pin["files"]["tokenizer.json"]
    path = Path(
        hf_hub_download(pin["repository"], "tokenizer.json", revision=pin["revision"])
    )
    if path.stat().st_size != size or sha256_file(path) != digest:
        raise ValueError("the tokenizer.json is not the pinned one")
    return Tokenizer.from_file(str(path))


def _blocks(
    out: Path, code: Mapping[str, Any]
) -> tuple[list[list[int]], dict[str, Any]]:
    """The reference blocks, built and written once, then read back."""
    from dlmkit.data import tokenize_documents

    directory = out / "reference"
    record_path = directory / "blocks.json"
    tokens_path = directory / "blocks.tokens.json"
    check_blocks_record(directory)
    record = read_record(record_path)
    if record is None:
        reference = CONFIG["reference"]
        tokenizer = _pinned_tokenizer()
        documents = load_documents(reference)

        def encode(texts: list[str]) -> list[list[int]]:
            return tokenize_documents(tokenizer, texts)

        blocks, record = reference_blocks(
            documents, encode, reference, draw_seed=int(CONFIG["draw_seed"])
        )
        record = {
            **_provenance(code),
            "dataset": {
                key: reference[key]
                for key in (
                    "repository",
                    "revision",
                    "split",
                    "file",
                    "file_size",
                    "file_sha256",
                    "file_rows",
                    "column",
                )
            },
            **record,
            "versions": {
                "dlmkit": dlmkit.__version__,
                **_versions("tokenizers", "pyarrow", "torch"),
            },
        }
        remdm_run.write_tokens(tokens_path, torch.tensor(blocks, dtype=torch.int64))
        write_record(record_path, record)
    if record.get("config_sha256") != sha256_bytes(CONFIG_BYTES):
        raise RefusedError("the reference blocks were built under another config.json")
    blocks = read_tokens(tokens_path)
    if blocks is None or rule.tokens_sha256(blocks) != record["blocks_sha256"]:
        raise RefusedError("the reference blocks do not match their record")
    return blocks, record


def check_blocks_record(directory: Path) -> None:
    """Refuse a blocks record that exists but cannot be read."""
    path = directory / "blocks.json"
    if path.exists() and read_record(path) is None:
        raise RefusedError(
            "blocks.json exists but cannot be read; it is not replaced (move it "
            "and blocks.tokens.json aside to build the blocks again)"
        )


def blocks_command(args: argparse.Namespace) -> None:
    _, record = _blocks(Path(args.output), _code())
    print(json.dumps({k: v for k, v in record.items() if k != "indices"}, indent=1))


def _setup() -> tuple[Any, torch.device]:
    features = CONFIG["features"]
    if features["precision"] != "fp32":
        raise ValueError(
            f"the configured precision is fp32, not {features['precision']!r}"
        )
    remdm_run._numerics()
    device = torch.device(features["device"])
    scorer = remdm_run._scorer({"scorer": features["scorer"]}, device)
    return scorer, device


def reference_command(args: argparse.Namespace) -> None:
    code = check_clean()
    out = Path(args.output)
    directory = out / "reference"
    config_sha256 = sha256_bytes(CONFIG_BYTES)
    check_blocks_record(directory)
    if complete_pair(directory, "reference", config_sha256) is not None:
        print("the reference features are complete; nothing to do")
        return
    blocks, blocks_record = _blocks(out, code)
    remove_orphan(directory, "reference")
    scorer, device = _setup()
    texts = decode_rows(scorer, blocks)
    features, account = featurise(scorer, texts, CONFIG["features"])
    write_tensor(directory / "reference.features.pt", features)
    record = {
        **_provenance(code),
        "blocks_record_sha256": sha256_file(directory / "blocks.json"),
        "blocks_sha256": blocks_record["blocks_sha256"],
        **account,
        "scorer": remdm_run.pin_record(scorer.pin),
        "decoding": CONFIG["features"]["decoding"],
        "environment": remdm_run._environment(device),
    }
    write_record(directory / "reference.json", record)
    print(json.dumps(record, indent=1))


def samples_command(args: argparse.Namespace) -> None:
    code = check_clean()
    out = Path(args.output) / "samples"
    remdm_out = Path(args.remdm_outputs)
    settings = CONFIG["samples"]
    registration, digest = load_registration(
        ROOT / settings["registration"], settings["registration_sha256"]
    )
    judgement = check_judgement(remdm_out, registration, digest)
    config_sha256 = sha256_bytes(CONFIG_BYTES)
    runs = settings["runs"] if args.run == "all" else [args.run]
    judgement_sha256 = sha256_file(remdm_out / "judgement.json")
    for run in runs:
        status = judgement["runs"][run]["status"]
        if status != "completed":
            raise RefusedError(f"{run} is judged {status}, not completed")
    # Every registered run's tokens are read and checked, also for a single
    # run, so that each record names the whole judged input it belongs to.
    tokens = {
        run: run_tokens(remdm_out / "run" / run, run, registration, digest)
        for run in settings["runs"]
    }
    inputs_sha256 = rule.sha256_json(
        {
            "registration_sha256": digest,
            "judgement_sha256": judgement_sha256,
            "runs": {run: tokens[run][1] for run in settings["runs"]},
        }
    )
    missing = []
    for run in runs:
        record = complete_pair(out, run, config_sha256)
        if record is None:
            missing.append(run)
            continue
        for key in IDENTITY_KEYS:
            check_identity(record, key, run)
        rows, files = tokens[run]
        inputs = {
            "inputs_sha256": inputs_sha256,
            "registration_sha256": digest,
            "judgement_sha256": judgement_sha256,
            "tokens_sha256": rule.tokens_sha256(rows),
            "chunks": files,
        }
        if any(record.get(key) != value for key, value in inputs.items()):
            raise RefusedError(
                f"{run}: the kept sample features were computed from other inputs "
                "than the judged run now given (registration, judgement, chunks or "
                "tokens); they are not replaced"
            )
        print(f"{run}: the sample features are complete; skipped")
    if not missing:
        return
    for run in missing:
        remove_orphan(out, run)
    scorer, device = _setup()
    for run in missing:
        rows, files = tokens[run]
        texts = decode_rows(scorer, rows)
        features, account = featurise(scorer, texts, CONFIG["features"])
        write_tensor(out / f"{run}.features.pt", features)
        record = {
            **_provenance(code),
            "run": run,
            "registration_sha256": digest,
            "judgement_sha256": judgement_sha256,
            "inputs_sha256": inputs_sha256,
            "tokens_sha256": rule.tokens_sha256(rows),
            "chunks": files,
            **account,
            "scorer": remdm_run.pin_record(scorer.pin),
            "decoding": CONFIG["features"]["decoding"],
            "environment": remdm_run._environment(device),
        }
        write_record(out / f"{run}.json", record)
        print(json.dumps({k: v for k, v in record.items() if k != "chunks"}, indent=1))


def report_command(args: argparse.Namespace) -> None:
    from dlmkit.evaluation import mauve_over_seeds

    code = check_clean()
    out = Path(args.output)
    path = out / RESULT.name
    if path.exists():
        raise FileExistsError("report.json already exists; results are never replaced")
    config_sha256 = sha256_bytes(CONFIG_BYTES)
    reference, reference_record = load_features(out / "reference", "reference")
    samples: dict[str, torch.Tensor] = {}
    records: dict[str, Any] = {}
    for run in CONFIG["samples"]["runs"]:
        if not (out / "samples" / f"{run}.json").exists():
            raise RefusedError(f"no sample features of {run}; run `samples` first")
        samples[run], records[run] = load_features(out / "samples", run)
    for key in ("judgement_sha256", "inputs_sha256"):
        found = {check_identity(record, key, run) for run, record in records.items()}
        if len(found) != 1:
            raise RefusedError(
                "the runs' sample features come from different judgements or "
                f"judged inputs ({key})"
            )
    for name, record in {"reference": reference_record, **records}.items():
        if record["config_sha256"] != config_sha256:
            raise RefusedError(f"{name} was computed under another config.json")
    blocks_path = out / "reference" / "blocks.json"
    blocks_record = read_record(blocks_path)
    if (
        blocks_record is None
        or sha256_file(blocks_path) != reference_record["blocks_record_sha256"]
        or blocks_record["blocks_sha256"] != reference_record["blocks_sha256"]
    ):
        raise RefusedError("the reference features are not those of the blocks' record")
    report = build_report(CONFIG, reference, samples, mauve_over_seeds)
    report["inputs"] = {
        "reference": {
            "blocks": {k: v for k, v in blocks_record.items() if k != "indices"},
            "features": reference_record,
        },
        "samples": records,
    }
    report.update(_provenance(code))
    write_record(path, report)
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(OUT))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("blocks").set_defaults(handler=blocks_command)
    commands.add_parser("reference").set_defaults(handler=reference_command)
    samples = commands.add_parser("samples")
    samples.add_argument("--remdm-outputs", default=str(REMDM_OUT))
    samples.add_argument(
        "--run", default="all", choices=["all", *CONFIG["samples"]["runs"]]
    )
    samples.set_defaults(handler=samples_command)
    commands.add_parser("report").set_defaults(handler=report_command)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
