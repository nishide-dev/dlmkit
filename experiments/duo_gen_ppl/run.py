"""DLMKit's ancestral sampling of the published Duo checkpoint at T = 128
against the generative perplexity and entropy of Table 5 of Sahoo et al.
(arXiv:2506.10892v3), by the rule of rule.py, whose constants are in
config.json.

Run from the repository root; ``pilot`` and ``run`` on one GPU, exposed as
``cuda`` (the script selects no device of its own):

    RUN="uv run --locked python experiments/duo_gen_ppl/run.py"
    CUDA_VISIBLE_DEVICES="" $RUN smoke               # tiny stand-ins, CPU
    CUDA_VISIBLE_DEVICES="" $RUN smoke --published   # the pinned files, CPU
    CUDA_VISIBLE_DEVICES=<gpu> $RUN pilot
    # commit outputs/duo_gen_ppl/pilot/{pilot,registration}.json as
    # experiments/duo_gen_ppl/registered/{pilot,registration}.json, alone
    CUDA_VISIBLE_DEVICES=<gpu> $RUN run              # again after a failure
    CUDA_VISIBLE_DEVICES="" $RUN judge   # --finalize-with-failures if needed

Two runs of the same sampler (``InterpolatingAncestralSampler``, 128 steps
from ``t = 1`` to ``1e-5``, float64 draws, a final denoising call): the main
run in the publisher's precision path (the network under bfloat16 autocast
and its log-softmax rounded to bfloat16; ``publisher_bf16``) and its pair in
float32 (``fp32``), each with its own seed and number of samples. Each
sample is decoded as the publisher decodes it (the checkpoint's extra id
rendered as ``[PAD]``, then the clean-up of tokenization spaces), re-tokenised
and scored by the pinned GPT-2 Large; its unigram entropy counts the
generated ids.

``smoke`` runs the whole pipeline unguarded on the CPU, on scaled settings:
the pilot, the registration, every registered chunk of both runs and the
judgement, with a tiny random Duo model and the tiny stand-in scorer of the
tests (or, with ``--published``, the pinned checkpoint and scorer at a short
length). It writes everything under ``outputs/duo_gen_ppl/smoke/smoke-<n>/``,
which nothing else reads, and prints the judgement.

``pilot`` (on a clean tree, refused while config.json marks the rule's
constants provisional) loads the checkpoint and the scorer, and for each run
(main, then pair) generates and scores one untimed warm-up batch with the
seed ``C + 999``, then ``pilot_samples`` samples with the run's pilot seed
(timed) and scores them (timed apart). It writes the pilot record and the
registration computed from it (rule.py: each run's number of samples and
predicted standard errors, and the bands widened by the main run's pilot
spread). The timing stays in the git-ignored ``timing.json`` with the peak
memory on a GPU; it does not enter the registration.

Every run draws its samples in chunks of ``batch_size`` (the last holds the
remainder). Chunk ``b`` of a run seeded ``S`` is generated alone, with a new
generator on the device seeded ``S * 1,000,000 + b``, so a resumed run draws
exactly the chunks an uninterrupted run would (on the same device and
software).

``run`` and ``judge`` refuse to start unless the registration and the pilot
record are committed and unchanged, the registration equals the one
recomputed from them and config.json, the working tree is clean under
``CLEAN_PATHS``, and those paths are the code the pilot ran. ``run``
generates and scores each chunk without a record, writes its tokens
(``chunk-<b>.tokens.json``) and then its record (``chunk-<b>.json``), and
appends a numbered invocation record. A chunk whose record is unreadable, or
whose tokens file is missing or does not match it, is set aside and drawn
again. A run that raises gets a numbered failure record and continues in a
later ``run``. ``judge`` checks every chunk and failure record, and each
chunk's tokens file, against the registration, recomputes the estimates and
statuses, and writes the judgement once; afterwards ``run`` refuses and
``judge`` only verifies. If a run would be judged failed, it writes nothing
unless ``--finalize-with-failures`` is given. An invocation refused by the
guard writes nothing and is not a run.

Records are written atomically and never replaced. They hold the GPU model
and the library versions, and no host name, path, device index or timing.
Everything is written under the git-ignored outputs/duo_gen_ppl/; the
checkpoint and the scorer are downloaded into the Hugging Face cache.
"""

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import json
import re
import time
import traceback
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

from dlmkit.parameterizations.plug_in import PlugInParameterization

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
RECORDS = ROOT / "outputs" / "duo_gen_ppl"
RELATIVE_OUT = Path("outputs") / "duo_gen_ppl"
REGISTERED_DIRECTORY = Path("experiments") / "duo_gen_ppl" / "registered"
CONFIG_PATH = Path("experiments") / "duo_gen_ppl" / "config.json"
CLEAN_PATHS = ("src", "experiments/duo_gen_ppl", "experiments/remdm", "uv.lock")
STAND_IN_SCORER = Path("tests") / "golden" / "evaluation" / "scorer"


def _load(name: str, path: Path) -> ModuleType:
    """A module loaded from its file (the scripts are run as files, not as a
    package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _load("duo_gen_ppl_rule", HERE / "rule.py")
# The ReMDM experiment's records, checkpoint and scorer loading, timing and
# environment, shared as they are.
_base = _load("duo_gen_ppl_remdm_run", HERE.parent / "remdm" / "run.py")
json_value = rule.json_value
write_record = _base.write_record
write_tokens = _base.write_tokens
read_record = _base.read_record
read_tokens = _base.read_tokens
next_number = _base.next_number
temporaries = _base.temporaries
pin_record = _base.pin_record
check_not_provisional = _base.check_not_provisional
make_sampler = _base.make_sampler
RegistrationError = _base.RegistrationError


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


# --- the code and the registration --------------------------------------------------


def check_clean(root: Path) -> None:
    status = _base._git(
        root, "status", "--porcelain", "--untracked-files=all", "--", *CLEAN_PATHS
    )
    if status.returncode != 0 or status.stdout.strip():
        raise RegistrationError(
            "the working tree is not clean under " + ", ".join(CLEAN_PATHS)
        )


def code_digest(root: Path) -> str:
    """The SHA-256 of the files under ``CLEAN_PATHS`` at HEAD (their modes,
    blob ids and paths), without this experiment's registered directory."""
    listing = _base._git(root, "ls-tree", "-r", "HEAD", "--", *CLEAN_PATHS)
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
        found = _base._git(root, "cat-file", "-e", f"HEAD:{relative.as_posix()}")
        if found.returncode != 0:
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


# --- the precision paths ------------------------------------------------------------


def round_log_softmax(module: Any, args: Any, output: Any) -> Any:
    """A forward hook of the network that replaces its output by the
    output's log-softmax rounded to bfloat16, as in the publisher's
    sampling, which takes the log-softmax of the bfloat16 output in
    bfloat16 before the float64 reverse step. The plug-in parameterization
    then takes the log-softmax of these values in float32, which
    renormalizes them (the publisher uses them unnormalized: their
    exponentials sum to 1 only within about 1.5% per position)."""
    with torch.autocast(device_type=output.logits.device.type, enabled=False):
        output.logits = output.logits.float().log_softmax(dim=-1).to(torch.bfloat16)
    return output


PRECISIONS = ("publisher_bf16", "fp32")


@contextlib.contextmanager
def precision_path(model: Any, precision: str, device: torch.device) -> Generator[None]:
    """``publisher_bf16``: bfloat16 autocast around the sampling (the
    network's matrix products; the plug-in parameterization and the float64
    step run outside it) and the network's output replaced by its
    log-softmax rounded to bfloat16 (``round_log_softmax``, a forward hook
    removed afterwards); ``fp32``: autocast disabled.

    Raises:
        ValueError: For another precision, or a model whose parameterization
            is not the plug-in parameterization (for which the hook would
            not be the publisher's rounding).
    """
    if precision == "fp32":
        with torch.autocast(device_type=device.type, enabled=False):
            yield
        return
    if precision != "publisher_bf16":
        raise ValueError(f"unknown precision {precision!r}; use one of {PRECISIONS}")
    if type(model.parameterization) is not PlugInParameterization:
        raise ValueError(
            "the publisher's precision path needs the plug-in parameterization, "
            f"not {type(model.parameterization).__name__}"
        )
    handle = model.network.register_forward_hook(round_log_softmax)
    try:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            yield
    finally:
        handle.remove()


# --- generation and scoring ---------------------------------------------------------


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
    """``count`` samples of ``sequence_length`` tokens drawn in ``precision``
    with a new generator on ``device`` seeded ``seed``, as int64 on the
    CPU."""
    generator = torch.Generator(device=device).manual_seed(int(seed))
    with precision_path(model, precision, device):
        output = sampler.sample_bound(
            model,
            batch_size=count,
            seq_len=sequence_length,
            generator=generator,
            device=device,
        )
    return output.tokens.to(device="cpu", dtype=torch.int64)


_CLEAN_UP = (
    (" .", "."),
    (" ?", "?"),
    (" !", "!"),
    (" ,", ","),
    (" ' ", "'"),
    (" n't", "n't"),
    (" 'm", "'m"),
    (" 's", "'s"),
    (" 've", "'ve"),
    (" 're", "'re"),
)


def clean_up_tokenization(text: str) -> str:
    """The clean-up of tokenization spaces that transformers' tokenizers
    apply on decoding with ``clean_up_tokenization_spaces=True``: the space
    before each of these punctuation marks and English contractions is
    removed, the replacements applied one after another in this order."""
    for old, new in _CLEAN_UP:
        text = text.replace(old, new)
    return text


def make_decode(
    tokenizer: Any, scoring: Mapping[str, Any]
) -> Callable[[list[int]], str]:
    """The publisher's decoding of generated ids: a copy of the scorer's
    ``tokenizers.Tokenizer`` with ``special_text`` added as a special token,
    which must receive ``special_id``; ``decode(ids,
    skip_special_tokens=False)``; then, if configured, the clean-up of
    tokenization spaces. The scorer's own tokenizer is left unchanged, so
    the text ``special_text`` is re-tokenised as plain text.

    Raises:
        ValueError: If the tokenizer already holds ``special_text`` or the
            added token does not get ``special_id``.
    """
    from tokenizers import AddedToken, Tokenizer

    text = str(scoring["special_text"])
    special = int(scoring["special_id"])
    decoder = Tokenizer.from_str(tokenizer.to_str())
    if decoder.token_to_id(text) is not None:
        raise ValueError(f"the scorer's tokenizer already holds {text!r}")
    decoder.add_special_tokens([AddedToken(text, special=True, normalized=False)])
    if decoder.token_to_id(text) != special:
        raise ValueError(
            f"{text!r} was added as id {decoder.token_to_id(text)}, not {special}"
        )
    clean = bool(scoring["clean_up_tokenization_spaces"])

    def decode(ids: list[int]) -> str:
        decoded = decoder.decode(ids, skip_special_tokens=False)
        return clean_up_tokenization(decoded) if clean else decoded

    return decode


def score_chunk(
    scorer: Any, tokens: torch.Tensor, scoring: Mapping[str, Any]
) -> dict[str, list[Any]]:
    """The per-sample values of a chunk, through the library's
    ``UnconditionalGeneration`` scoring: each sample decoded by
    ``make_decode``, re-tokenised and scored with ``eos_targets``,
    ``max_length`` and ``truncation`` (its ``nll_sum``, ``scored_tokens`` and
    ``dropped_tokens``), and its unigram entropy over the generated ids.

    Raises:
        ValueError: If the scorer's vocabulary is not the configured one, or
            a generated id is outside ``[0, generated_vocab_size)``.
    """
    from dlmkit.evaluation import UnconditionalGeneration

    size = scorer.tokenizer.get_vocab_size(with_added_tokens=True)
    if size != int(scoring["vocab_size"]):
        raise ValueError(
            f"the scorer's vocabulary has {size} ids, not the configured "
            f"{scoring['vocab_size']}"
        )
    generated = int(scoring["generated_vocab_size"])
    if bool(((tokens < 0) | (tokens >= generated)).any()):
        raise ValueError(f"a generated id is outside [0, {generated})")
    count, length = tokens.shape
    task = UnconditionalGeneration(
        count,
        length,
        decode=make_decode(scorer.tokenizer, scoring),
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


def tokens_sha256(tokens: torch.Tensor) -> str:
    """The SHA-256 of the tokens as little-endian int64 bytes, row by row."""
    return rule.tokens_sha256(tokens.to(torch.int64).tolist())


def chunk_state(directory: Path, index: int, registration: Any) -> str:
    """Whether chunk ``index`` of the run in ``directory`` is ``"done"``
    (a readable record whose tokens file matches it), has no record
    (``"missing"``), an unreadable one (``"unreadable"``), or a readable one
    whose tokens file is missing or does not match (``"unverified"``)."""
    path = directory / f"chunk-{index}.json"
    if not path.exists():
        return "missing"
    record = read_record(path)
    if record is None:
        return "unreadable"
    sizes = registration["runs"][directory.name]["chunk_sizes"]
    expected = sizes[index] if 0 <= index < len(sizes) else None
    if rule.tokens_mismatches(
        read_tokens(directory / f"chunk-{index}.tokens.json"),
        {**record, "samples": expected},
        int(registration["sequence_length"]),
        int(registration["scoring"]["generated_vocab_size"]),
    ):
        return "unverified"
    return "done"


# --- the pilot ----------------------------------------------------------------------


def pilot_runs(
    model: Any,
    scorer: Any,
    *,
    config: Mapping[str, Any],
    device: torch.device,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """The pilot of each run in its precision: an untimed warm-up batch
    (generated and scored, then discarded) with the seed ``C + 999``, then
    ``pilot_samples`` samples in chunks from the run's pilot seed,
    generation and scoring timed apart. A run that raises is ``"failed"``
    with the error class. Completed entries hold their ``seconds`` and
    ``tokens``, which ``finish_pilot`` keeps out of the record."""
    settings = config["rule"]
    generation = config["generation"]
    batch_size = int(generation["batch_size"])
    length = int(generation["sequence_length"])
    scoring = config["scoring"]
    special = int(scoring["special_id"])
    runs: dict[str, Any] = {}
    for run in rule.RUNS:
        precision = config["runs"][run]["precision"]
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
                sampler: Any = sampler,
                seed: int = seed,
                sizes: list[int] = sizes,
                precision: str = precision,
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

            tokens, generating = _base._timed(generate, device, clock)
            values, scoring_seconds = _base._timed(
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
            "precision": precision,
            "samples": int(tokens.shape[0]),
            "tokens_sha256": tokens_sha256(tokens),
            "special_ids": int((tokens == special).sum()),
            "values": values,
            "seconds": {"generation": generating, "scoring": scoring_seconds},
            "tokens": tokens,
        }
    return runs


PILOT_FILES = ("timing.json", "pilot.json", "registration.json")


def finish_pilot(
    out: Path,
    runs: Mapping[str, Any],
    *,
    config_content: bytes,
    digest: str,
    checkpoint: Mapping[str, Any],
    environment: Mapping[str, Any],
    peak_memory: int | None = None,
) -> dict[str, Any]:
    """Write into ``out`` the timing and the pilot's tokens (git-ignored),
    the pilot record and the registration; return the registration. No
    timing enters the pilot record or the registration."""
    config = json.loads(config_content)
    for name in PILOT_FILES:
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
            per_sample[run] = total / entry["samples"]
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
    record = {
        "runs": record_runs,
        **rule.fixed_settings(config),
        "checkpoint": dict(checkpoint),
        "code_digest": digest,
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
    out = RECORDS / "pilot"
    for name in PILOT_FILES:
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    _base._numerics()
    device = torch.device(CONFIG["generation"]["device"])
    model, checkpoint = _base._model(CONFIG["checkpoint"], device)
    scorer = _base._scorer(CONFIG["scoring"], device)
    runs = pilot_runs(model, scorer, config=CONFIG, device=device)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    registration = finish_pilot(
        out,
        runs,
        config_content=(ROOT / CONFIG_PATH).read_bytes(),
        digest=code_digest(ROOT),
        checkpoint=checkpoint,
        environment=_base._environment(device),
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
    """Generate and score every chunk of one registered run without a done
    record (``chunk_state``).

    Returns the outcome (``"kept"`` if every chunk was done, ``"completed"``
    or ``"raised"``) and notes (the error class; records set aside). A
    failure is recorded; an interruption is recorded and raised again.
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
                precision=entry["precision"],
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
                    "precision": entry["precision"],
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
    """The registered runs with a chunk still to draw."""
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


def run_registered(
    registration: Mapping[str, Any],
    digest: str,
    out: Path,
    *,
    setup: Callable[
        [Mapping[str, Any]], tuple[Any, Any, torch.device, Mapping[str, Any]]
    ],
) -> dict[str, Any]:
    """One invocation over the registered runs, whose record it writes and
    returns (also when ``setup`` fails or the run is interrupted)."""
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


def judgement_path(root: Path) -> Path:
    return root / RELATIVE_OUT / "judgement.json"


def run_all(
    root: Path,
    *,
    setup: Callable[
        [Mapping[str, Any]], tuple[Any, Any, torch.device, Mapping[str, Any]]
    ],
) -> dict[str, Any]:
    """One guarded invocation of the registered run; returns its record. An
    invocation refused by the guard (or after the judgement) writes
    nothing."""
    registration, digest, _ = check_registration(root)
    if judgement_path(root).exists():
        raise RegistrationError("the judgement exists; nothing is evaluated after it")
    return run_registered(registration, digest, root / RELATIVE_OUT, setup=setup)


_RECORD = re.compile(
    r"chunk-(?P<chunk>\d+)\.json"
    r"|chunk-(?P<aside>\d+)\.(?P<kind>unreadable|unverified)-\d+\.json"
    r"|chunk-\d+\.tokens\.json|failure-(?P<failure>\d+)\.json"
)


def stored(
    out: Path,
) -> tuple[
    dict[str, dict[int, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, dict[int, Any]],
    list[str],
]:
    """The readable chunk and failure records under ``out / "run"``, each
    chunk's tokens as read from its tokens file (``None`` if it cannot be
    read), and notes on the rest.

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
    the registration.

    With a stored judgement, only verify it. Otherwise refuse while a
    registered run was never attempted. If a run would be judged failed,
    write nothing and return them, unless ``finalize_with_failures``. The
    judgement is written once.
    """
    registration, digest, _ = check_registration(root)
    out = root / RELATIVE_OUT
    chunks, failures, tokens, notes = stored(out)
    judged = {
        **rule.judge(registration, digest, chunks, failures, tokens),
        "notes": notes,
    }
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
    pending = [run for run in rule.RUNS if judged["runs"][run]["status"] == rule.FAILED]
    if pending and not finalize_with_failures:
        return {"finalised": False, "would_be_failed": pending}
    write_record(path, judged)
    return judged


def run_command(args: argparse.Namespace) -> None:
    def setup(
        registration: Mapping[str, Any],
    ) -> tuple[Any, Any, torch.device, dict[str, Any]]:
        _base._numerics()
        device = torch.device(registration["device"])
        model, _ = _base._model(registration["checkpoint"], device)
        scorer = _base._scorer(registration["scoring"], device)
        return model, scorer, device, _base._environment(device)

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


def _file_entry(path: Path) -> list[Any]:
    content = path.read_bytes()
    return [len(content), _sha256_bytes(content)]


def stand_in_scorer(root: Path) -> tuple[Any, dict[str, Any]]:
    """The tiny stand-in scorer of the tests, pinned by its files as they
    are, and its pin record."""
    from dlmkit.evaluation import load_scorer
    from dlmkit.evaluation.metrics.pins import ScorerPin

    directory = root / STAND_IN_SCORER
    files = {
        path.name: tuple(_file_entry(path))
        for path in sorted(directory.iterdir())
        if path.is_file()
    }
    pin = ScorerPin(
        repository="stand-in/tiny-scorer",
        revision="0" * 40,
        files={name: (int(entry[0]), str(entry[1])) for name, entry in files.items()},
    )
    scorer = load_scorer(pin, directory)
    return scorer, pin_record(pin)


def tiny_model(vocab_size: int, seed: int = 0) -> Any:
    """A tiny random stand-in for Duo: DLMKit's own DDiT, which computes what
    ``DUO`` computes, with every parameter perturbed (the output layer starts
    at zero, which would make every prediction uniform), bound to Duo's
    method."""
    from dlmkit.methods import duo_method
    from dlmkit.models import DDiTConfig, DDiTModel

    torch.manual_seed(seed)
    network = DDiTModel(
        DDiTConfig(
            vocab_size=vocab_size,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            time_conditioning=True,
            rotary_frequencies="reciprocal",
        )
    )
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    return duo_method(vocab_size=vocab_size).bind(network).eval()


def smoke_config(
    config: Mapping[str, Any],
    *,
    steps: int,
    sequence_length: int,
    batch_size: int,
    pilot_samples: int,
    num_samples: Mapping[str, int],
    scoring: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``config`` scaled for a run on the CPU."""
    scaled = copy.deepcopy(dict(config))
    for entry in scaled["runs"].values():
        entry["sampler"]["time_grid"]["num_steps"] = steps
    scaled["generation"].update(
        sequence_length=sequence_length, batch_size=batch_size, device="cpu"
    )
    if scoring is not None:
        scaled["scoring"].update(scoring)
    scaled["rule"].update(pilot_samples=pilot_samples, num_samples=dict(num_samples))
    return scaled


def smoke(
    root: Path,
    out: Path,
    *,
    published: bool,
    steps: int,
    sequence_length: int,
    batch_size: int,
    pilot_samples: int,
    num_samples: Mapping[str, int],
) -> dict[str, Any]:
    """The pipeline unguarded on the CPU: pilot, registration, every
    registered chunk and the judgement, written into ``out``."""
    device = torch.device("cpu")
    if published:
        model, checkpoint = _base._model(CONFIG["checkpoint"], device)
        scorer = _base._scorer(CONFIG["scoring"], device)
        scoring = None
    else:
        scorer, pin = stand_in_scorer(root)
        size = scorer.tokenizer.get_vocab_size(with_added_tokens=True)
        scoring = {
            "scorer": pin,
            "vocab_size": size,
            "generated_vocab_size": size + 1,
            "special_id": size,
            "max_length": scorer.model.config.n_positions,
        }
        model = tiny_model(size + 1)
        checkpoint = {"name": "tiny random Duo stand-in"}
    config = smoke_config(
        CONFIG,
        steps=steps,
        sequence_length=sequence_length,
        batch_size=batch_size,
        pilot_samples=pilot_samples,
        num_samples=num_samples,
        scoring=scoring,
    )
    config["checkpoint"] = checkpoint
    environment = _base._environment(device)
    runs = pilot_runs(model, scorer, config=config, device=device)
    registration = finish_pilot(
        out / "pilot",
        runs,
        config_content=(json.dumps(config, indent=1) + "\n").encode(),
        digest=code_digest(root),
        checkpoint=checkpoint,
        environment=environment,
    )
    digest = _sha256_bytes((out / "pilot" / "registration.json").read_bytes())
    run_registered(
        registration,
        digest,
        out,
        setup=lambda _: (model, scorer, device, environment),
    )
    chunks, failures, tokens, notes = stored(out)
    judged = {
        **rule.judge(registration, digest, chunks, failures, tokens),
        "notes": notes,
    }
    write_record(out / "judgement.json", judged)
    return judged


def smoke_command(args: argparse.Namespace) -> None:
    if torch.cuda.is_available():
        raise RuntimeError("the smoke test runs on the CPU; hide the GPUs")
    _base._numerics()
    directory = RECORDS / "smoke"
    number = next_number(directory, "smoke-") if directory.is_dir() else 1
    while (directory / f"smoke-{number}").exists():
        number += 1
    judged = smoke(
        ROOT,
        directory / f"smoke-{number}",
        published=args.published,
        steps=args.steps,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        pilot_samples=args.pilot_samples,
        num_samples={"main": args.main_samples, "pair": args.pair_samples},
    )
    print(json.dumps(json_value(judged["verdicts"]), indent=1))
    print(judged["summary"])
    print(f"written to {(directory / f'smoke-{number}').relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    smoke_parser = commands.add_parser("smoke")
    smoke_parser.add_argument("--published", action="store_true")
    smoke_parser.add_argument("--steps", type=int, default=8)
    smoke_parser.add_argument("--sequence-length", type=int, default=12)
    smoke_parser.add_argument("--batch-size", type=int, default=4)
    smoke_parser.add_argument("--pilot-samples", type=int, default=8)
    smoke_parser.add_argument("--main-samples", type=int, default=8)
    smoke_parser.add_argument("--pair-samples", type=int, default=4)
    smoke_parser.set_defaults(handler=smoke_command)
    commands.add_parser("pilot").set_defaults(handler=pilot_command)
    commands.add_parser("run").set_defaults(handler=run_command)
    judge = commands.add_parser("judge")
    judge.add_argument("--finalize-with-failures", action="store_true")
    judge.set_defaults(handler=judge_command)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
