"""Evaluate published models on DLMKit's tasks under fixed, recorded settings.

The script runs one *plan* (a fixed list of model, task and sampler runs)
and writes ``<output>/<plan>.json`` (every run's full evaluation record,
the identity of the weights and data files, the environment) and
``<output>/<plan>.md`` (a table of the main numbers). Nothing is downloaded:
the weights, the scorer and the data are local files named on the command
line, and their paths are replaced by their names in the record.

Plans:

- ``unconditional``: mdlm-owt, sedd-small, sedd-noeos-owt and ELF-B, each
  with its preset's default sampler, 128 unconditional samples of 1,024
  tokens scored by the pinned GPT-2 Large (generative perplexity, entropy);
  ``unconditional-<model>`` runs one of them.
- ``mdlm-sweep``: mdlm-owt, 64 samples per setting, ancestral sampling with
  128, 256 and 1,000 steps in float32 and 1,000 steps in float64, with one
  seed (:func:`dlmkit.evaluation.sweep_samplers`).
- ``d1-rescore`` (CPU): the d1 repository's published LLaDA-8B-Instruct
  generations for Sudoku and Countdown re-scored with DLMKit's scorers
  (checks the answer extraction and scoring against the paper's table).
- ``d1-llada-<length>-<task>`` (length ``128``, ``256`` or ``512``, task
  ``sudoku`` or ``countdown``; ``d1-llada-<length>`` runs both): LLaDA-8B-
  Instruct on ``sudoku_4x4_prompted`` or ``countdown_prompted`` in the d1
  convention (``length / 2`` steps, blocks of 32, greedy), the 256 test
  examples of d1's evaluation. A suffix ``-part<k>of<n>`` runs the k-th of n
  contiguous parts of the examples (to keep one run within an hour of one
  GPU); ``--combine`` merges the parts' records.
- ``dream-<task>``: Dream-v0-Instruct-7B on the same examples at length 256
  with 128 steps, the ``entropy`` algorithm and temperature 0 (a setting
  chosen here; d1 does not evaluate Dream).
- ``infilling``: LLaDA-8B-Instruct and Dream-v0-Instruct-7B on HumanEval
  single-line infilling (every fifth example), 32 steps, greedy.
- ``llada-sweep``: LLaDA-8B-Instruct on ``sudoku_4x4_prompted`` at length 128
  with 16, 32 and 64 steps (blocks of 32, greedy), the same examples and
  seed.

Local files (``--file NAME=PATH``, repeatable; only those a plan uses are
needed):

- ``mdlm-owt``, ``sedd-small``, ``sedd-noeos-owt``, ``elf-b``: the
  checkpoints ``load_published`` reads; ``t5-small``: the T5 encoder
  directory of ELF-B; ``t5-tokenizer``: a directory with T5-small's
  ``tokenizer.json``; ``gpt2-tokenizer``: a directory with GPT-2's
  ``tokenizer.json``; ``gpt2-large``: the pinned scorer's directory.
- ``llada-8b-instruct``, ``dream-v0-instruct-7b``: the published
  repositories' files.
- ``d1``: a directory with the d1 repository's files at commit
  ``D1_COMMIT`` (``dataset/4x4_test_sudoku.csv``,
  ``dataset/countdown_cd3_test.jsonl`` and, for ``d1-rescore``,
  ``eval/eval_baselines/``).
- ``humaneval-infilling``: ``HumanEval-SingleLineInfilling.jsonl`` of the
  Hub copy ``HUMANEVAL_INFILLING`` (or the gzip file of the original).

Run on one GPU, for example:

    CUDA_VISIBLE_DEVICES=2 uv run python experiments/model_comparison.py \\
        --plan unconditional --file mdlm-owt=... --output outputs/comparison
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

D1_COMMIT = "faf85d6dcea40477c722c467023c73b08a46cb82"
D1_REPOSITORY = "https://github.com/dllm-reasoning/d1"
SEED = 0

PUBLISHED = {
    "mdlm-owt": ("kuleshov-group/mdlm-owt", "d0958fa851335ece6c15260ce0025f030673c0fb"),
    "sedd-small": ("louaaron/sedd-small", "bf0d9f70a1617e52b452d181f6734cd7ecffc20b"),
    "sedd-noeos-owt": (
        "kuleshov-group/sedd-noeos-owt",
        "96e01180f8b5eb37515bc052911f0c05dd7e54f4",
    ),
    "elf-b": (
        "embedded-language-flows/ELF-B-owt-torch",
        "146f84133c1389bfd4ef47f14ec7a955da22faa7",
    ),
    "llada-8b-instruct": (
        "GSAI-ML/LLaDA-8B-Instruct",
        "08b83a6feb34df1a6011b80c3c00c7563e963b07",
    ),
    "dream-v0-instruct-7b": (
        "Dream-org/Dream-v0-Instruct-7B",
        "05334cb9faaf763692dcf9d8737c642be2b2a6ae",
    ),
}
"""The repository and revision each local copy of weights was taken from
(checked by the hashes of the files, see ``docs/results/model-comparison.md``)."""


@dataclass
class Run:
    """One evaluation: a model, a task built from the loaded model's
    tokenizer, a sampler, and the arguments of ``evaluate``."""

    model: str
    task: str
    setting: str
    make_task: Callable[["Context"], Any]
    make_sampler: Callable[["Context"], Any]
    evaluate: dict[str, Any] = field(default_factory=dict)


@dataclass
class Context:
    files: dict[str, Path]
    model: Any = None
    tokenizer: Any = None
    scorer: Any = None
    model_name: str = ""


# --- files and identities ------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hashes(path: Path, pattern: str = "*") -> dict[str, dict[str, Any]]:
    """Size and SHA-256 of a file, or of a directory's files matching
    ``pattern``, by their names relative to it."""
    files = [path] if path.is_file() else sorted(p for p in path.glob(pattern))
    root = path.parent if path.is_file() else path
    return {
        str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for p in files
        if p.is_file()
    }


def redact(value: Any, files: dict[str, Path]) -> Any:
    """``value`` with every local path of ``files`` replaced by
    ``<name>``, so that the record holds no machine-specific path."""
    if isinstance(value, dict):
        return {k: redact(v, files) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, files) for v in value]
    if isinstance(value, str):
        for name, path in sorted(files.items(), key=lambda kv: -len(str(kv[1]))):
            for form in {str(path), str(path.resolve()), os.path.realpath(path)}:
                value = value.replace(form, f"<{name}>")
        home = str(Path.home())
        return value.replace(home, "~")
    return value


# --- data -------------------------------------------------------------------------


def d1_sudoku_rows(files: dict[str, Path]) -> list[dict[str, str]]:
    """The 256 puzzles of d1's evaluation: ``numpy.random.seed(42)`` then
    ``numpy.random.choice(500, 256, replace=False)`` over the rows of
    ``dataset/4x4_test_sudoku.csv``, in that order (the evaluation script
    seeds NumPy with 42 and subsamples 256 of the 500 rows)."""
    import numpy as np

    with (files["d1"] / "dataset/4x4_test_sudoku.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    chosen = np.random.RandomState(42).choice(len(rows), 256, replace=False)
    return [rows[int(i)] for i in chosen]


def d1_countdown_rows(files: dict[str, Path]) -> list[dict[str, str]]:
    """All 256 rows of ``dataset/countdown_cd3_test.jsonl`` (d1 subsamples
    256 of 256: only the order changes, which no metric reads)."""
    path = files["d1"] / "dataset/countdown_cd3_test.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def humaneval_rows(files: dict[str, Path]) -> list[dict[str, Any]]:
    """Every fifth example (indices 0, 5, 10, ...) of the single-line set."""
    path = files["humaneval-infilling"]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return rows[::5]


def part(rows: Callable, index: int, count: int) -> Callable:
    """Part ``index`` (from 1) of ``count`` contiguous parts of the rows that
    ``rows`` gives, for runs split to stay within the GPU time of one run;
    :func:`combine` merges the parts' records."""

    def select(files: dict[str, Path]) -> list[dict[str, Any]]:
        chosen = rows(files)
        size = -(-len(chosen) // count)
        return chosen[(index - 1) * size : index * size]

    select.__doc__ = f"{rows.__doc__} Part {index} of {count} (contiguous)."
    return select


def data_identity(files: dict[str, Path], task: str) -> dict[str, Any]:
    from dlmkit.evaluation import HUMANEVAL_INFILLING

    if task in ("sudoku_4x4_prompted", "countdown_prompted"):
        name = (
            "dataset/4x4_test_sudoku.csv"
            if task.startswith("sudoku")
            else "dataset/countdown_cd3_test.jsonl"
        )
        return {
            "source": f"{D1_REPOSITORY}/blob/{D1_COMMIT}/{name}",
            "licence": "Apache-2.0 (the repository's LICENSE)",
            "sha256": sha256_file(files["d1"] / name),
            "selection": d1_sudoku_rows.__doc__
            if task.startswith("sudoku")
            else d1_countdown_rows.__doc__,
        }
    if task == "humaneval_infilling":
        return {
            "source": HUMANEVAL_INFILLING,
            "licence": "MIT",
            "sha256": sha256_file(files["humaneval-infilling"]),
            "selection": humaneval_rows.__doc__,
        }
    return {"source": "generated (unconditional)"}


# --- models ----------------------------------------------------------------------


def load_model(name: str, files: dict[str, Path], device: torch.device) -> Any:
    from dlmkit.models import load_published

    if name in ("llada-8b-instruct", "dream-v0-instruct-7b"):
        model = load_published(name, files[name], dtype=torch.bfloat16)
    elif name == "elf-b":
        model = load_published(name, files[name], encoder=files["t5-small"])
    else:
        model = load_published(name, files[name])
    return model.to(device).eval()


def load_tokenizer(name: str, files: dict[str, Path]) -> Any:
    import transformers

    if name in ("llada-8b-instruct", "dream-v0-instruct-7b"):
        from dlmkit.models.conversion import PORTS

        cls = getattr(transformers, PORTS[name].tokenizer_class)
        return cls.from_pretrained(str(files[name]))
    directory = files["t5-tokenizer" if name == "elf-b" else "gpt2-tokenizer"]
    return transformers.PreTrainedTokenizerFast(
        tokenizer_file=str(directory / "tokenizer.json")
    )


def model_files(name: str, files: dict[str, Path], hash_files: bool) -> dict[str, Any]:
    repository, revision = PUBLISHED[name]
    identity: dict[str, Any] = {"repository": repository, "revision": revision}
    if hash_files:
        identity["files"] = file_hashes(files[name])
    return identity


# --- tasks and samplers -------------------------------------------------------


def unconditional(num_samples: int) -> Callable[[Context], Any]:
    def make(context: Context) -> Any:
        from dlmkit.evaluation import UnconditionalGeneration

        tokenizer = context.tokenizer
        if context.model_name == "elf-b":
            eos = 1

            def decode(ids: list[int]) -> str:
                cut = ids.index(eos) if eos in ids else len(ids)
                return tokenizer.decode(ids[:cut], skip_special_tokens=True)

            decoding = (
                "T5-small tokenizer.json, ids cut at the first </s> (1), "
                "decode(skip_special_tokens=True)"
            )
        else:

            def decode(ids: list[int]) -> str:
                return tokenizer.decode(ids, skip_special_tokens=False)

            decoding = "GPT-2 tokenizer.json, decode(skip_special_tokens=False)"
        return UnconditionalGeneration(
            num_samples,
            1024,
            decode=decode,
            decoding=decoding,
            scorer=context.scorer,
            eos_targets="exclude",
            reduction="samples",
            truncation="allow",
        )

    return make


def prompted(task: str, gen_length: int, rows: Callable) -> Callable[[Context], Any]:
    def make(context: Context) -> Any:
        from dlmkit.evaluation import CountdownPrompted, Sudoku4x4Prompted

        cls = Sudoku4x4Prompted if task == "sudoku_4x4_prompted" else CountdownPrompted
        return cls.from_rows(
            rows(context.files), tokenizer=context.tokenizer, gen_length=gen_length
        )

    return make


def infilling(context: Context) -> Any:
    from dlmkit.evaluation import HumanEvalInfilling

    tokenizer = context.tokenizer
    leading = [tokenizer.bos_token_id] if context.model_name.startswith("llada") else []
    return HumanEvalInfilling(
        humaneval_rows(context.files),
        encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
        decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        tokenization=(
            f"{type(tokenizer).__name__}.encode(add_special_tokens=False) per part; "
            "decode(skip_special_tokens=False)"
        ),
        leading_ids=leading,
    )


def default_sampler(context: Context) -> Any:
    from dlmkit.samplers import default_sampler as make

    return make(context.model)


def llada(steps: int, block: int | None) -> Callable[[Context], Any]:
    def make(context: Context) -> Any:
        from dlmkit.samplers import LLaDASampler

        return LLaDASampler(num_steps=steps, block_length=block, temperature=0.0)

    return make


def dream(steps: int) -> Callable[[Context], Any]:
    def make(context: Context) -> Any:
        from dlmkit.samplers import DreamSampler

        return DreamSampler(num_steps=steps, algorithm="entropy", temperature=0.0)

    return make


def ancestral(steps: int, dtype: str | None) -> Callable[[Context], Any]:
    def make(context: Context) -> Any:
        from dlmkit.samplers import MaskedAncestralSampler
        from dlmkit.schedules import LinearTimeGrid

        return MaskedAncestralSampler(
            LinearTimeGrid(steps, t_end=1e-5), final_step="argmax", sampling_dtype=dtype
        )

    return make


def pad_id(context: Context) -> int:
    return int(context.tokenizer.pad_token_id)


DTYPES = {"float32": None, "float64": "float64"}
"""The sweep's sampling precisions: the preset's default (float32 draws) and
float64 draws."""


def plan(name: str) -> list[Run]:
    match = re.fullmatch(
        r"unconditional-(mdlm-owt|sedd-small|sedd-noeos-owt|elf-b)", name
    )
    if match:
        return [r for r in plan("unconditional") if r.model == match.group(1)]
    if name == "unconditional":
        return [
            Run(model, "unconditional_generation", "preset default sampler",
                unconditional(128), default_sampler, {"batch_size": 32})
            for model in ("mdlm-owt", "sedd-small", "sedd-noeos-owt", "elf-b")
        ]  # fmt: skip
    if name == "mdlm-sweep":
        return [
            Run("mdlm-owt", "unconditional_generation", f"ancestral {steps} {dtype}",
                unconditional(64), ancestral(steps, DTYPES[dtype]),
                {"batch_size": 32})
            for steps, dtype in ((128, "float32"), (256, "float32"), (1000, "float32"),
                                 (1000, "float64"))
        ]  # fmt: skip
    if re.fullmatch(r"d1-llada-(128|256|512)", name):
        return plan(f"{name}-sudoku") + plan(f"{name}-countdown")
    match = re.fullmatch(
        r"d1-llada-(128|256|512)-(sudoku|countdown)(?:-part(\d)of(\d))?", name
    )
    if match:
        length = int(match.group(1))
        task = (
            f"{match.group(2)}_4x4_prompted"
            if match.group(2) == "sudoku"
            else ("countdown_prompted")
        )
        rows = d1_sudoku_rows if match.group(2) == "sudoku" else d1_countdown_rows
        if match.group(3):
            rows = part(rows, int(match.group(3)), int(match.group(4)))
        return [
            Run("llada-8b-instruct", task, f"d1: length {length}, {length // 2} steps, "
                "block 32, greedy", prompted(task, length, rows),
                llada(length // 2, 32),
                {"batch_size": 16 if length == 512 else 32, "pad_token_id": pad_id})
        ]  # fmt: skip
    match = re.fullmatch(r"dream-(sudoku|countdown)", name)
    if match:
        task = (
            "sudoku_4x4_prompted"
            if match.group(1) == "sudoku"
            else ("countdown_prompted")
        )
        rows = d1_sudoku_rows if match.group(1) == "sudoku" else d1_countdown_rows
        return [
            Run("dream-v0-instruct-7b", task, "length 256, 128 steps, entropy, greedy",
                prompted(task, 256, rows), dream(128),
                {"batch_size": 32, "pad_token_id": pad_id})
        ]  # fmt: skip
    if name == "infilling":
        return [
            Run("llada-8b-instruct", "humaneval_infilling",
                "oracle length, 32 steps, one block, greedy", infilling,
                llada(32, None), {"batch_size": 32, "pad_token_id": pad_id}),
            Run("dream-v0-instruct-7b", "humaneval_infilling",
                "oracle length, 32 steps, entropy, greedy", infilling, dream(32),
                {"batch_size": 32, "pad_token_id": pad_id}),
        ]  # fmt: skip
    if name == "llada-sweep":
        return [
            Run("llada-8b-instruct", "sudoku_4x4_prompted",
                f"length 128, {steps} steps, block 32, greedy",
                prompted("sudoku_4x4_prompted", 128, d1_sudoku_rows), llada(steps, 32),
                {"batch_size": 32, "pad_token_id": pad_id})
            for steps in (16, 32, 64)
        ]  # fmt: skip
    raise ValueError(f"unknown plan {name!r}")


# --- the d1 re-scoring -----------------------------------------------------------


def rescore_d1(files: dict[str, Path]) -> dict[str, Any]:
    from dlmkit.evaluation import (
        check_countdown_answer,
        extract_countdown_expression,
        extract_sudoku_answer,
        score_sudoku_answer,
    )

    directory = files["d1"] / "eval/eval_baselines"
    results = {}
    for task in ("sudoku", "countdown"):
        for length in (128, 256, 512):
            paths = sorted(
                directory.glob(f"{task}_instruct_{length}_*_generations.json")
            )
            right = total = items = 0
            for path in paths:
                for item in json.loads(path.read_text())["generations"]:
                    items += 1
                    text = item["generations"]
                    if task == "sudoku":
                        found = re.search(
                            r"Sudoku puzzle: ([0-9]{16})", item["question"]
                        )
                        assert found is not None
                        correct, empty = score_sudoku_answer(
                            found.group(1),
                            item["ground_truth"],
                            extract_sudoku_answer(text),
                        )
                        right, total = right + correct, total + empty
                    else:
                        numbers, target = item["ground_truth"]
                        _, correct = check_countdown_answer(
                            extract_countdown_expression(text), numbers, target
                        )
                        right, total = right + int(correct), total + 1
            results[f"{task}_{length}"] = {
                "files": {p.name: sha256_file(p) for p in paths},
                "generations": items,
                "score_percent": 100 * right / total,
                "metric": "correct cells / empty cells"
                if task == "sudoku"
                else "correct answers / answers",
            }
    return results


# --- merging the parts of split runs ---------------------------------------------


def merged_metrics(task: str, rows: list[dict[str, float]]) -> dict[str, float]:
    """The task's aggregate over the rows of every part (the prompted tasks'
    rules: pooled cells for Sudoku, means otherwise)."""
    if task == "sudoku_4x4_prompted":
        empty = sum(r["empty_cells"] for r in rows)
        return {
            "cell_accuracy": sum(r["correct_cells"] for r in rows) / empty,
            "solved": sum(r["solved"] for r in rows) / len(rows),
            "answer_found": sum(r["answer_found"] for r in rows) / len(rows),
        }
    names = sorted({name for row in rows for name in row})
    return {name: sum(r[name] for r in rows) / len(rows) for name in names}


def combine(paths: list[Path]) -> dict[str, Any]:
    """One record from the records of the parts of split runs: the runs with
    the same model, task and setting are merged (their per-example metrics
    concatenated in the order of the parts, the task's metrics recomputed,
    each part's conditions kept)."""
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    parts = []
    for path in paths:
        record = json.loads(path.read_text())
        parts.append({"plan": record["plan"], "environment": record["environment"]})
        for run in record["runs"]:
            key = (run["model"], run["task"], run["setting"])
            entry = merged.setdefault(
                key,
                {
                    **{k: v for k, v in run.items() if k != "result"},
                    "parts": [],
                    "seconds": 0.0,
                },
            )
            entry["parts"].append(run["result"])
            entry["seconds"] += run["seconds"]
    runs = []
    for (_, task, _), entry in merged.items():
        results = entry.pop("parts")
        rows = [row for result in results for row in result["per_example"]]
        examples = [r["conditions"]["num_examples"] for r in results]
        budget = sum(
            r["conditions"]["nfe_per_example"] * n
            for r, n in zip(results, examples, strict=True)
        ) / sum(examples)
        entry["result"] = {
            "task": task,
            "metrics": merged_metrics(task, rows),
            "per_example": rows,
            "conditions": {
                "num_examples": sum(examples),
                "nfe_per_example": budget,
                "parts": [r["conditions"] for r in results],
            },
        }
        runs.append(entry)
    return {"plan": "combined", "parts": parts, "runs": runs}


# --- running ------------------------------------------------------------------------


def environment() -> dict[str, Any]:
    from dlmkit.evaluation._runner import environment as versions

    info: dict[str, Any] = dict(versions())
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    return info


def runs_by_model(runs: list[Run]) -> Iterator[tuple[str, list[Run]]]:
    order: dict[str, list[Run]] = {}
    for run in runs:
        order.setdefault(run.model, []).append(run)
    yield from order.items()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", required=True)
    parser.add_argument("--file", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--hash-files", action="store_true")
    parser.add_argument("--weights-sha256", action="store_true")
    parser.add_argument(
        "--combine",
        type=Path,
        nargs="+",
        help="merge the records of the parts of split runs into --plan's files",
    )
    args = parser.parse_args()
    files = {
        name: Path(path).expanduser()
        for name, path in (item.split("=", 1) for item in args.file)
    }
    args.output.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "plan": args.plan,
        "seed": SEED,
        "environment": environment(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if args.combine:
        record = combine(args.combine)
        record["plan"] = args.plan
        write(args.output, args.plan, record, files)
        return
    if args.plan == "d1-rescore":
        record["rescore"] = rescore_d1(files)
        write(args.output, args.plan, redact(record, files), files)
        return
    from dlmkit.evaluation import evaluate, load_scorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    record["runs"] = []
    scorer = None
    for model_name, runs in runs_by_model(plan(args.plan)):
        context = Context(files=files, model_name=model_name)
        started = time.time()
        context.model = load_model(model_name, files, device)
        context.tokenizer = load_tokenizer(model_name, files)
        if any(r.task == "unconditional_generation" for r in runs):
            if scorer is None:
                scorer = load_scorer(directory=files["gpt2-large"])
            context.scorer = scorer
        identity = model_files(model_name, files, args.hash_files)
        identity["load_seconds"] = time.time() - started
        for run in runs:
            task = run.make_task(context)
            sampler = run.make_sampler(context)
            options = {
                k: (v(context) if callable(v) else v) for k, v in run.evaluate.items()
            }
            began = time.time()
            result = evaluate(
                context.model,
                task,
                generator=torch.Generator(device=device).manual_seed(SEED),
                sampler=sampler,
                weights_sha256=args.weights_sha256,
                **options,
            )
            entry = {
                "model": model_name,
                "weights": identity,
                "task": run.task,
                "setting": run.setting,
                "data": data_identity(files, run.task),
                "seconds": time.time() - began,
                "result": result.to_dict(),
            }
            record["runs"].append(redact(entry, files))
            print(
                json.dumps(
                    {
                        "model": model_name,
                        "task": run.task,
                        "setting": run.setting,
                        "metrics": result.metrics,
                        "nfe_per_example": result.conditions["nfe_per_example"],
                        "seconds": round(entry["seconds"], 1),
                    }
                ),
                flush=True,
            )
            write(args.output, args.plan, record, files)
        del context
        torch.cuda.empty_cache()
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write(args.output, args.plan, record, files)


MAIN_METRICS = {
    "unconditional_generation": ("generative_perplexity", "entropy"),
    "sudoku_4x4_prompted": ("cell_accuracy", "solved", "answer_found"),
    "countdown_prompted": ("correct", "uses_numbers"),
    "humaneval_infilling": ("exact_match",),
}


def table(record: dict[str, Any]) -> str:
    if "rescore" in record:
        lines = ["| task | length | generations | score (%) |", "|---|---|---|---|"]
        for key, value in record["rescore"].items():
            task, length = key.rsplit("_", 1)
            lines.append(
                f"| {task} | {length} | {value['generations']} | "
                f"{value['score_percent']:.2f} |"
            )
        return "\n".join(lines) + "\n"
    lines = [
        "| model | task | setting | examples | NFE per example | metrics |",
        "|---|---|---|---|---|---|",
    ]
    for run in record.get("runs", []):
        result = run["result"]
        metrics = ", ".join(
            f"{name} {result['metrics'][name]:.4g}"
            for name in MAIN_METRICS[run["task"]]
            if name in result["metrics"]
        )
        nfe = result["conditions"]["nfe_per_example"]
        lines.append(
            f"| {run['model']} | {run['task']} | {run['setting']} | "
            f"{result['conditions']['num_examples']} | {nfe:g} | {metrics} |"
        )
    return "\n".join(lines) + "\n"


def write(
    output: Path, name: str, record: dict[str, Any], files: dict[str, Path]
) -> None:
    record = redact(record, files)
    (output / f"{name}.json").write_text(json.dumps(record, indent=1, allow_nan=False))
    (output / f"{name}.md").write_text(table(record))


if __name__ == "__main__":
    main()
