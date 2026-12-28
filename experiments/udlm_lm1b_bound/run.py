"""The likelihood bound of the published UDLM LM1B checkpoint on the LM1B
test split against Table 1 of Schiff et al. (arXiv:2412.10193v3), by the
rule of rule.py, whose constants are in config.json.

Run from the repository root; ``pilot`` and ``run`` on one GPU, exposed as
``cuda`` (the script selects no device of its own):

    RUN="uv run --locked python experiments/udlm_lm1b_bound/run.py"
    CUDA_VISIBLE_DEVICES="" $RUN data      # the test rows, on the CPU
    CUDA_VISIBLE_DEVICES="" $RUN smoke --rows 2
    CUDA_VISIBLE_DEVICES=<gpu> $RUN pilot
    # commit outputs/udlm_lm1b_bound/pilot/{pilot,registration}.json as
    # experiments/udlm_lm1b_bound/registered/{pilot,registration}.json, alone
    CUDA_VISIBLE_DEVICES=<gpu> $RUN run    # again after a failure
    CUDA_VISIBLE_DEVICES="" $RUN judge     # --finalize-with-failures if needed

``data`` reads the LM1B test sentences as the zero-shot experiment pins
them, applies its LM1B detokenizer, encodes each sentence with the pinned
bert-base-uncased tokenizer without special tokens and builds one padded
row per sentence with ``experiments/lm1b/rows.py`` (``[CLS]``, the sentence
cut to 126 ids, ``[SEP]``, ``[PAD]`` to 128). It refuses rows whose count,
SHA-256 or number of scored tokens is not the configured one, and a
sentence whose ids hold the ``[PAD]`` id (the scored positions are then
exactly those that are not ``[PAD]``).

The pilot, the registered run, its records, the guard and the judgement are
those of the Duo OpenWebText bound (``experiments/duo_owt_bound/run.py``,
whose docstring describes them), run with this comparison's configuration,
directories, rule and per-row values: that script is loaded as a separate
module and its module-level settings are replaced by this comparison's, so
that its functions read them.

The per-row values follow the publisher's evaluation of LM1B, which differs
from the library's bound (``score_entropy_nelbo``) in one way: every
position, ``[PAD]`` included, is corrupted and seen by the network (no
attention mask reaches it), and only ``[CLS]``, the sentence and ``[SEP]``
are scored. The library keeps the positions it does not score clean, so the
values are computed here from its public pieces in the same order of random
draws (:func:`row_values`).

Records are written atomically and never replaced. They hold the GPU model
and the library versions, and no host name, path, device index or timing.
Everything is written under the git-ignored outputs/udlm_lm1b_bound/.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import random
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
# The SHA-256 of the checkpoint's config.json at the pinned revision, from which
# the network is built.
MODEL_CONFIG_SHA256 = "6a81b36eddb898645c7562a39b5f8a60c125b1f26f8c065978cc4e610397e11a"
RECORDS = ROOT / "outputs" / "udlm_lm1b_bound"
RELATIVE_OUT = Path("outputs") / "udlm_lm1b_bound"
REGISTERED_DIRECTORY = Path("experiments") / "udlm_lm1b_bound" / "registered"
CONFIG_PATH = Path("experiments") / "udlm_lm1b_bound" / "config.json"
CLEAN_PATHS = (
    "src",
    "experiments/udlm_lm1b_bound",
    "experiments/duo_owt_bound",
    "experiments/zero_shot",
    "experiments/sedd_zero_shot",
    "experiments/lm1b",
    "uv.lock",
)
PAD_ID = 0


def _load(name: str, path: Path) -> ModuleType:
    """A module run as a file (the experiments are not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _load("udlm_lm1b_bound_rule", HERE / "rule.py")
json_value = rule.json_value
base = _load("udlm_lm1b_bound_duo_run", HERE.parent / "duo_owt_bound" / "run.py")

RegistrationError = base.RegistrationError
write_record = base.write_record
read_record = base.read_record
next_number = base.next_number
check_not_provisional = base.check_not_provisional
rows_sha256 = base.rows_sha256
load_rows = base.load_rows
environment = base.environment
InputLog = base.InputLog
check_clean = base.check_clean
code_digest = base.code_digest
check_registration = base.check_registration
pilot_values = base.pilot_values
finish_pilot = base.finish_pilot
run_one = base.run_one
run_all = base.run_all
judge_all = base.judge_all
judgement_path = base.judgement_path


# --- the rows -----------------------------------------------------------------------


def _experiment(name: str, file: str) -> ModuleType:
    return _load(f"udlm_lm1b_bound_{name}", ROOT / "experiments" / name / file)


def build_rows(
    sentences: Sequence[Sequence[int]], *, length: int
) -> tuple[torch.Tensor, dict[str, int]]:
    """One padded row per sentence (``experiments/lm1b/rows.py``) as int64,
    and the counts: ``rows``, ``scored_tokens`` (``[CLS]``, the sentence and
    ``[SEP]`` of every row) and ``truncated`` (sentences cut).

    Raises:
        ValueError: If a sentence's ids hold the ``[PAD]`` id, so that the
            scored positions would not be those that are not ``[PAD]``.
    """
    if any(PAD_ID in sentence for sentence in sentences):
        raise ValueError("a sentence holds the [PAD] id")
    rows = _experiment("lm1b", "rows.py")
    built = rows.padded_rows(sentences, length=length, pad=PAD_ID)
    input_ids = torch.tensor(built["input_ids"], dtype=torch.int64).reshape(-1, length)
    mask = torch.tensor(built["attention_mask"], dtype=torch.bool).reshape(-1, length)
    if not torch.equal(mask, input_ids != PAD_ID):
        raise ValueError("the scored positions are not those that are not [PAD]")
    counts = {
        "rows": int(input_ids.shape[0]),
        "scored_tokens": int(mask.sum()),
        "truncated": int(built["truncated"]),
    }
    return input_ids, counts


def lm1b_sentences(data: Mapping[str, Any]) -> list[list[int]]:
    """The ids of each LM1B test sentence, in order: the zero-shot
    experiment's pinned file and LM1B detokenizer, the pinned tokenizer
    without special tokens."""
    from transformers import AutoTokenizer

    texts = _experiment("zero_shot", "data.py").load_texts(data["dataset"])
    detokenize = _experiment("zero_shot", "detokenize.py").DETOKENIZERS[
        data["detokenizer"]
    ]
    tokenizer = AutoTokenizer.from_pretrained(
        data["tokenizer"], revision=data["tokenizer_revision"]
    )
    if tokenizer is None or tokenizer.pad_token_id != PAD_ID:
        raise ValueError("the tokenizer is not the configured one")
    ids: list[list[int]] = []
    for start in range(0, len(texts), 10_000):
        batch = [detokenize(text) for text in texts[start : start + 10_000]]
        ids += tokenizer(batch, add_special_tokens=False)["input_ids"]
    return ids


def data_command(args: argparse.Namespace) -> None:
    out = RECORDS / "data"
    for name in ("rows.pt", "rows.json"):
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    data = CONFIG["data"]
    rows, counts = build_rows(lm1b_sentences(data), length=data["sequence_length"])
    digest = rows_sha256(rows)
    expected = {key: data[key] for key in ("rows", "scored_tokens", "truncated")}
    if counts != expected or digest != data["rows_sha256"]:
        raise ValueError(
            f"built {counts} with SHA-256 {digest}, not the configured {expected}"
        )
    out.mkdir(parents=True, exist_ok=True)
    torch.save(rows, out / "rows.pt")
    write_record(out / "rows.json", {"data": data, **counts, "rows_sha256": digest})
    print(json.dumps({**counts, "rows_sha256": digest}))


def pilot_row_indices(total: int, count: int, *, seed: int) -> list[int]:
    """The pilot's rows: ``count`` of ``range(total)`` drawn by Python's
    ``random.Random(seed).sample``, in ascending order."""
    return sorted(random.Random(seed).sample(range(total), count))


# --- the values -----------------------------------------------------------------------


@contextlib.contextmanager
def precision_context(precision: str, device: torch.device) -> Generator[None]:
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


def scored_sums(
    model: Any,
    input_ids: torch.Tensor,
    scored: torch.Tensor,
    *,
    num_time_samples: int,
    t_min: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's diffusion and prior terms of the truncated score-entropy
    bound of a uniform-diffusion model, summed over the positions where
    ``scored`` is true, with every position corrupted and seen by the
    network (``[B]`` float64 each, on the CPU).

    The times, the corruption and the score entropy are those of
    ``score_entropy_nelbo`` with one replicate, drawn from ``generator`` in
    its order (the ``[K, B]`` offsets, then per stratum one float64 uniform
    and one uniform token per position), so that with every position scored
    the diffusion terms are that function's.
    """
    from dlmkit.evaluation import check_score_entropy_bound
    from dlmkit.evaluation.metrics.likelihood import stratified_times
    from dlmkit.functional.interpolating import prior_kl, score_entropy_from_log_score
    from dlmkit.processes import UniformDiffusion
    from dlmkit.samplers import sampling_mode
    from dlmkit.types import DiffusionState

    process = check_score_entropy_bound(model.model, method=model.method)
    if not isinstance(process, UniformDiffusion):
        raise TypeError("the values are computed for uniform diffusion only")
    schedule = process.schedule
    vocab_size = int(process.vocab_size)
    device = input_ids.device
    batch = input_ids.shape[0]
    scored = scored.to(device=device, dtype=torch.bool)
    log_pi = process.prior_log_probs(vocab_size, dtype=torch.float64, device=device)
    diffusion = torch.zeros(batch, dtype=torch.float64)
    with sampling_mode(model):
        offsets = torch.rand(
            num_time_samples,
            batch,
            dtype=torch.float64,
            device=device,
            generator=generator,
        )
        for k in range(num_time_samples):
            t = stratified_times(offsets[k], k, num_time_samples, t_min)
            t64 = t.to(torch.float64)
            alpha = schedule.alpha(t64)
            rest = schedule.one_minus_alpha(t64)
            uniform = torch.rand(
                input_ids.shape, dtype=torch.float64, device=device, generator=generator
            )
            tokens = torch.randint(
                0, vocab_size, input_ids.shape, device=device, generator=generator
            )
            xt = torch.where(uniform < rest[:, None], tokens, input_ids)
            log_score = model.predict(DiffusionState(x=xt, t=t)).log_score
            value = score_entropy_from_log_score(
                log_score.detach().to(torch.float64),
                input_ids,
                xt,
                alpha,
                rest,
                schedule.alpha_prime(t64),
                log_pi,
                scored,
            )
            diffusion += value.to(device="cpu", dtype=torch.float64) * (
                (1 - t_min) / num_time_samples
            )
        one = torch.ones(1, dtype=torch.float64, device=device)
        prior = prior_kl(
            input_ids,
            schedule.alpha(one).expand(batch),
            schedule.one_minus_alpha(one).expand(batch),
            log_pi,
            scored,
        )
    return diffusion, prior.to(device="cpu", dtype=torch.float64)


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
    """Each row's diffusion and prior terms over its scored positions (those
    that are not ``[PAD]``), times ``N / T`` from config.json (``rows`` and
    ``scored_tokens``), and the SHA-256 of the network inputs.

    The rows are evaluated in batches of ``batch_size``, in order, with one
    new generator on ``device`` seeded ``seed``; the draws do not depend on
    the precision.
    """
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unknown precision {precision!r}; use bf16 or fp32")
    scale = int(CONFIG["data"]["rows"]) / int(CONFIG["data"]["scored_tokens"])
    generator = torch.Generator(device=device).manual_seed(int(seed))
    log = InputLog()
    values: list[float] = []
    prior: list[float] = []
    with log.attached(model):
        for start in range(0, rows.shape[0], batch_size):
            batch = rows[start : start + batch_size].to(
                device=device, dtype=torch.int64
            )
            with precision_context(precision, device):
                diffusion, prior_terms = scored_sums(
                    model,
                    batch,
                    batch != PAD_ID,
                    num_time_samples=num_time_samples,
                    t_min=t_min,
                    generator=generator,
                )
            values += (diffusion * scale).tolist()
            prior += (prior_terms * scale).tolist()
    return values, prior, log.hexdigest()


# --- the Duo bound's script, with this comparison's settings ------------------------

SETTINGS: dict[str, Any] = {
    "CONFIG": CONFIG,
    "RECORDS": RECORDS,
    "RELATIVE_OUT": RELATIVE_OUT,
    "REGISTERED_DIRECTORY": REGISTERED_DIRECTORY,
    "CONFIG_PATH": CONFIG_PATH,
    "CLEAN_PATHS": CLEAN_PATHS,
    "rule": rule,
    "json_value": json_value,
    "row_values": row_values,
    "pilot_row_indices": pilot_row_indices,
}
for _name, _value in SETTINGS.items():
    if not hasattr(base, _name):
        raise AttributeError(f"the Duo bound's script has no {_name}")
    setattr(base, _name, _value)


# --- the model and the commands -------------------------------------------------------


def load_model(
    entry: Mapping[str, Any], device: torch.device
) -> tuple[Any, dict[str, Any]]:
    """The pinned checkpoint, checked by SHA-256, read into ``UDLM`` and bound
    to ``udlm_method``."""
    from huggingface_hub import hf_hub_download

    from dlmkit.methods import udlm_method
    from dlmkit.models import UDLM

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
    network, loading = UDLM.from_pretrained(
        path.parent, dtype=torch.float32, output_loading_info=True
    )
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    model = udlm_method(vocab_size=30522).bind(network).to(device).eval()
    keys = ("name", "repository", "revision", "file", "model_sha256")
    return model, {key: entry[key] for key in keys}


def numerics() -> None:
    """TF32 off for matrix products and convolutions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def pilot_command(args: argparse.Namespace) -> None:
    check_clean(ROOT)
    check_not_provisional(CONFIG)
    out = RECORDS / "pilot"
    for name in ("pilot.json", "registration.json", "memory.json"):
        if (out / name).exists():
            raise FileExistsError(f"{name} already exists; records are never replaced")
    numerics()
    device = torch.device(CONFIG["estimator"]["device"])
    rows = load_rows(RECORDS / "data" / "rows.pt", CONFIG["data"])
    model, checkpoint = load_model(CONFIG["checkpoint"], device)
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


def run_command(args: argparse.Namespace) -> None:
    def setup(
        registration: Mapping[str, Any],
    ) -> tuple[Any, torch.Tensor, torch.device, dict[str, Any]]:
        numerics()
        device = torch.device(registration["device"])
        rows = load_rows(RECORDS / "data" / "rows.pt", CONFIG["data"])
        model, _ = load_model(registration["checkpoint"], device)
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


def smoke_command(args: argparse.Namespace) -> None:
    """A few rows on the CPU, in both precisions with the same draws: the
    first rows of the data file. Writes nothing that is read later."""
    if torch.cuda.is_available():
        raise RuntimeError("the smoke test runs on the CPU; hide the GPUs")
    numerics()
    device = torch.device("cpu")
    rows = load_rows(RECORDS / "data" / "rows.pt", CONFIG["data"])[: args.rows]
    model, checkpoint = load_model(CONFIG["checkpoint"], device)
    t_min = float(CONFIG["estimator"]["t_min"])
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
        found[precision] = {"values": values, "prior": prior, "inputs_sha256": inputs}
    result = {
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


COMMANDS: dict[str, Callable[[argparse.Namespace], None]] = {
    "data": data_command,
    "smoke": smoke_command,
    "pilot": pilot_command,
    "run": run_command,
    "judge": judge_command,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("data", "pilot", "run"):
        commands.add_parser(name).set_defaults(handler=COMMANDS[name])
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--rows", type=int, default=2)
    smoke.add_argument("--num-time-samples", type=int, default=1)
    smoke.add_argument("--batch-size", type=int, default=1)
    smoke.add_argument("--seed", type=int, default=0)
    smoke.set_defaults(handler=smoke_command)
    judge = commands.add_parser("judge")
    judge.add_argument("--finalize-with-failures", action="store_true")
    judge.set_defaults(handler=judge_command)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
