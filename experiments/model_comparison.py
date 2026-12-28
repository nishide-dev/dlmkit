"""Evaluate LLaDA-8B-Instruct on DLMKit's prompted tasks under fixed, recorded
settings, to compare it with the values that d1 (Zhao et al., 2025) published.

The script runs one *plan* (a fixed list of model, task and sampler runs)
and writes ``<output>/<plan>.json`` (every run's full evaluation record,
the identity of the weights and data files, the environment) and
``<output>/<plan>.md`` (a table of the main numbers). Nothing is downloaded:
the weights and the data are local files named on the command line, and their
paths are replaced by their names in the record.

Plans:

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

Local files (``--file NAME=PATH``, repeatable; only those a plan uses are
needed):

- ``llada-8b-instruct``: the published repository's files.
- ``d1``: a directory with the d1 repository's files at commit
  ``D1_COMMIT`` (``dataset/4x4_test_sudoku.csv``,
  ``dataset/countdown_cd3_test.jsonl`` and, for ``d1-rescore``,
  ``eval/eval_baselines/``).

Run on one GPU, for example:

    CUDA_VISIBLE_DEVICES=<gpu> uv run python experiments/model_comparison.py \\
        --plan d1-llada-128 --file llada-8b-instruct=... --file d1=... \\
        --output outputs/comparison
"""

import argparse
import csv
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
    "llada-8b-instruct": (
        "GSAI-ML/LLaDA-8B-Instruct",
        "08b83a6feb34df1a6011b80c3c00c7563e963b07",
    ),
}
"""The repository and revision each local copy of weights was taken from
(``--hash-files`` records the local files' SHA-256, to compare with the
Hub's LFS records)."""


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


# --- models ----------------------------------------------------------------------


def load_model(name: str, files: dict[str, Path], device: torch.device) -> Any:
    from dlmkit.methods import llada_method
    from dlmkit.models import LLaDAModelLM

    # A local copy of the published files, bound to the model's method.
    published: Any = LLaDAModelLM
    network, loading = published.from_pretrained(
        files[name], dtype=torch.bfloat16, output_loading_info=True
    )
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    return llada_method().bind(network).to(device).eval()


def load_tokenizer(name: str, files: dict[str, Path]) -> Any:
    import transformers

    # The class that reads the publisher's tokenizer without its code.
    return transformers.PreTrainedTokenizerFast.from_pretrained(str(files[name]))


def model_files(name: str, files: dict[str, Path], hash_files: bool) -> dict[str, Any]:
    repository, revision = PUBLISHED[name]
    identity: dict[str, Any] = {"repository": repository, "revision": revision}
    if hash_files:
        identity["files"] = file_hashes(files[name])
    return identity


# --- tasks and samplers -------------------------------------------------------


def prompted(task: str, gen_length: int, rows: Callable) -> Callable[[Context], Any]:
    def make(context: Context) -> Any:
        from dlmkit.evaluation import CountdownPrompted, Sudoku4x4Prompted

        cls = Sudoku4x4Prompted if task == "sudoku_4x4_prompted" else CountdownPrompted
        return cls.from_rows(
            rows(context.files), tokenizer=context.tokenizer, gen_length=gen_length
        )

    return make


def llada(steps: int, block: int | None) -> Callable[[Context], Any]:
    def make(context: Context) -> Any:
        from dlmkit.samplers import LLaDASampler

        return LLaDASampler(num_steps=steps, block_length=block, temperature=0.0)

    return make


def pad_id(context: Context) -> int:
    return int(context.tokenizer.pad_token_id)


def plan(name: str) -> list[Run]:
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
    from dlmkit.evaluation import evaluate

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    record["runs"] = []
    for model_name, runs in runs_by_model(plan(args.plan)):
        context = Context(files=files)
        started = time.time()
        context.model = load_model(model_name, files, device)
        context.tokenizer = load_tokenizer(model_name, files)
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
                context.model.model,
                task,
                method=context.model.method,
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
    "sudoku_4x4_prompted": ("cell_accuracy", "solved", "answer_found"),
    "countdown_prompted": ("correct", "uses_numbers"),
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
