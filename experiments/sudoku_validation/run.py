"""Validation against published numbers: a masked diffusion model trained
from scratch on Sudoku-Extreme, its solve rate compared with the values that
Helbling et al. (2026), "Flow Reasoning Models", report for MDLM and the
adaptive MDLM of Kim et al. (2025). The protocol, its differences from the
source and the acceptance bands were fixed before any training; the outcome
is summarised in docs/validation/by-use.md.

Run from the repository root, one GPU visible:

    CUDA_VISIBLE_DEVICES=<gpu> uv run --all-extras python \\
        experiments/sudoku_validation/run.py subsets
    CUDA_VISIBLE_DEVICES=<gpu> uv run --all-extras python \\
        experiments/sudoku_validation/run.py train --seed 0
    CUDA_VISIBLE_DEVICES=<gpu> uv run --all-extras python \\
        experiments/sudoku_validation/run.py evaluate --seed 0
    CUDA_VISIBLE_DEVICES="" uv run --all-extras python \\
        experiments/sudoku_validation/run.py summarize

The dataset is read at the pinned revision into the git-ignored data/;
checkpoints and logs go to the git-ignored outputs/sudoku_validation/, the
records (small JSON) to outputs/sudoku_validation/records/.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
OUT = ROOT / "outputs" / "sudoku_validation"
RECORDS = OUT / "records"
# Keep the downloads in the repository's git-ignored data directory.
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "data" / "hf"))
os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / "data" / "datasets"))

import torch  # noqa: E402

from dlmkit.data import (  # noqa: E402
    SudokuCollator,
    balanced_subset,
    load_hub_dataset,
)
from dlmkit.evaluation import SudokuInfilling, evaluate  # noqa: E402
from dlmkit.functional.masked import reveal_counts  # noqa: E402
from dlmkit.methods import BoundMethod, DiffusionMethod, mdlm_method  # noqa: E402
from dlmkit.models import DDiTConfig, DDiTModel  # noqa: E402
from dlmkit.samplers import (  # noqa: E402
    ConfidenceUnmaskingSampler,
    MaskedAncestralSampler,
    Sampler,
)
from dlmkit.schedules import LinearTimeGrid  # noqa: E402
from dlmkit.training import derive_seed  # noqa: E402

DATA = CONFIG["data"]


def _features() -> Any:
    import datasets

    # The 81-digit answers would otherwise be read as integers and overflow.
    return datasets.Features(
        {
            "source": datasets.Value("string"),
            "question": datasets.Value("string"),
            "answer": datasets.Value("string"),
            "rating": datasets.Value("int64"),
        }
    )


def _split(split: str) -> Any:
    return load_hub_dataset(
        DATA["repo_id"], revision=DATA["revision"], split=split, features=_features()
    )


def _versions() -> dict[str, Any]:
    import datasets
    import lightning
    import transformers

    import dlmkit

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "python": platform.python_version(),
        "dlmkit": dlmkit.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "lightning": lightning.__version__,
        "commit": commit,
        "tracked_changes": bool(dirty),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


# --- Subsets --------------------------------------------------------------------


def subsets() -> dict[str, Any]:
    """The validation, training and test rows (drawn once, then read back)."""
    path = OUT / "subsets.json"
    if path.exists():
        return json.loads(path.read_text())
    from huggingface_hub import HfApi, RepoFile

    edges = DATA["rating_edges"]
    train_ratings = list(_split("train")[DATA["rating_column"]])
    test_ratings = list(_split("test")[DATA["rating_column"]])
    validation = balanced_subset(
        train_ratings,
        DATA["validation_puzzles"],
        edges=edges,
        generator=torch.Generator().manual_seed(DATA["validation_subset_seed"]),
    )
    training = {
        str(seed): balanced_subset(
            train_ratings,
            DATA["train_puzzles"],
            edges=edges,
            exclude=validation,
            generator=torch.Generator().manual_seed(seed),
        )
        for seed in CONFIG["training"]["seeds"]
    }
    test = balanced_subset(
        test_ratings,
        DATA["test_puzzles"],
        edges=edges,
        generator=torch.Generator().manual_seed(DATA["test_subset_seed"]),
    )
    files = HfApi().get_paths_info(
        DATA["repo_id"],
        ["train.csv", "test.csv"],
        revision=DATA["revision"],
        repo_type="dataset",
    )
    value = {
        "validation": validation,
        "training": training,
        "test": test,
        "rows": {"train": len(train_ratings), "test": len(test_ratings)},
        "files_sha256": {
            f.path: f.lfs.sha256
            for f in files
            if isinstance(f, RepoFile) and f.lfs is not None
        },
    }
    _write(path, value)
    return value


# --- Training -------------------------------------------------------------------


def _method() -> DiffusionMethod:
    return mdlm_method(mask_token_id=CONFIG["model"]["mask_token_id"])


def _network(seed: int) -> DDiTModel:
    options = {k: v for k, v in CONFIG["model"].items() if k != "mask_token_id"}
    torch.manual_seed(derive_seed("init", seed))
    return DDiTModel(DDiTConfig(**options))


class _Examples(torch.utils.data.Dataset):
    def __init__(self, examples: list[dict[str, str]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, str]:
        return self.examples[index]


def train(seed: int, max_steps: int | None = None) -> None:
    import lightning as L
    from lightning.pytorch.loggers import CSVLogger

    from dlmkit.training import DiffusionModule, EMACallback

    settings = CONFIG["training"]
    rows = subsets()["training"][str(seed)]
    chosen = _split("train").select(rows)
    examples = [
        {"puzzle": q, "solution": a}
        for q, a in zip(
            chosen[DATA["puzzle_column"]], chosen[DATA["solution_column"]], strict=True
        )
    ]
    collator = SudokuCollator(
        symmetry_probability=DATA["symmetry_probability"],
        generator=torch.Generator().manual_seed(derive_seed("augment", seed)),
    )
    loader = torch.utils.data.DataLoader(
        _Examples(examples),
        batch_size=settings["batch_size"],
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(derive_seed("order", seed)),
        collate_fn=collator,
    )
    model = _network(seed)
    module = DiffusionModule(
        model,
        _method(),
        seed=seed,
        learning_rate=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        betas=tuple(settings["betas"]),
        warmup_steps=settings["warmup_steps"],
    )
    ema = EMACallback(settings["ema_decay"])
    max_steps = max_steps or settings["max_steps"]
    every = max_steps // settings["checkpoints"]
    directory = OUT / f"seed{seed}"

    class SaveAverage(L.Callback):
        def on_train_batch_end(
            self,
            trainer: L.Trainer,
            pl_module: L.LightningModule,
            outputs: Any,
            batch: Any,
            batch_idx: int,
        ) -> None:
            step = trainer.global_step
            if step % every == 0:
                with ema.ema_weights(pl_module):
                    model.save_pretrained(directory / f"step{step:07d}")

    torch.set_float32_matmul_precision("high")
    trainer = L.Trainer(
        max_steps=max_steps,
        accelerator="auto",
        devices=1,
        precision=settings["precision"],
        gradient_clip_val=settings["gradient_clip_val"],
        callbacks=[ema, SaveAverage()],
        logger=CSVLogger(directory, name="logs", version=""),
        log_every_n_steps=100,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    start = time.perf_counter()
    trainer.fit(module, train_dataloaders=loader)
    wall = time.perf_counter() - start
    _write(
        directory / "train.json",
        {
            "seed": seed,
            "steps": trainer.global_step,
            "max_steps": max_steps,
            "precision": settings["precision"],
            "puzzles": len(examples),
            "wall_seconds": wall,
            "parameters": sum(p.numel() for p in model.parameters()),
            "last_loss": float(trainer.callback_metrics["train/loss"]),
            "versions": _versions(),
        },
    )


# --- Evaluation -----------------------------------------------------------------


def _settings() -> dict[str, tuple[str, Sampler]]:
    settings: dict[str, tuple[str, Sampler]] = {}
    evaluation = CONFIG["evaluation"]
    for steps in evaluation["vanilla_steps"]:
        settings[f"vanilla-{steps}"] = (
            "vanilla",
            MaskedAncestralSampler(LinearTimeGrid(steps, t_end=0.0)),
        )
    for rule in evaluation["adaptive_rules"]:
        for steps in evaluation["adaptive_steps"]:
            settings[f"{rule}-{steps}"] = (
                rule,
                ConfidenceUnmaskingSampler(steps, confidence=rule),
            )
    return settings


def _nfe_per_puzzle(task: SudokuInfilling, name: str) -> float:
    steps = int(name.rsplit("-", 1)[1])
    if name.startswith("vanilla"):
        return float(steps)
    free = [p.count("0") for p in task.puzzles]
    return sum(len(reveal_counts(n, steps)) for n in free) / len(free)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _read(directory: Path) -> BoundMethod:
    """A saved network, bound to the method, on the device of the runs.

    Raises:
        ValueError: If the directory holds another format (the checkpoints of
            earlier versions of this script), or tensors that are not exactly
            the network's.
    """
    saved = json.loads((directory / "config.json").read_text()).get("model_type")
    if saved != DDiTConfig.model_type:
        raise ValueError(
            f"{directory.name} holds a {saved!r} model, not {DDiTConfig.model_type!r}: "
            "an earlier version of this script saved it. Train again, or evaluate "
            "it with the version that trained it"
        )
    model: Any = DDiTModel
    network, loading = model.from_pretrained(directory, output_loading_info=True)
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    return _method().bind(network).to(_device())


def _run(model: Any, task: SudokuInfilling, sampler: Sampler) -> dict[str, Any]:
    device = _device()
    generator = torch.Generator(device).manual_seed(
        CONFIG["evaluation"]["generator_seed"]
    )
    start = time.perf_counter()
    result = evaluate(
        model.model,
        task,
        method=model.method,
        generator=generator,
        sampler=sampler,
        batch_size=CONFIG["evaluation"]["batch_size"],
        device=device,
    )
    seconds = time.perf_counter() - start
    solved = [row["solved"] for row in result.per_example]
    record = result.to_dict()
    record.pop("per_example")
    # Record the checkpoint relative to the repository, not as a machine path.
    model_record = record["conditions"]["model"]
    path = Path(model_record["name_or_path"]).resolve()
    if path.is_relative_to(ROOT):
        model_record["name_or_path"] = str(path.relative_to(ROOT))
    record["solved_count"] = int(sum(solved))
    record["num_puzzles"] = len(solved)
    record["seconds"] = seconds
    return record


def _task(split: str, rows: list[int]) -> SudokuInfilling:
    return SudokuInfilling.from_hub(
        DATA["repo_id"],
        revision=DATA["revision"],
        split=split,
        puzzle_column=DATA["puzzle_column"],
        solution_column=DATA["solution_column"],
        rows=rows,
        blank=".",
        dataset_options={"features": _features()},
    )


def _best(
    scores: dict[tuple[str, str], int], names: list[str]
) -> tuple[str, str] | None:
    """The highest validation count; ties go to the later checkpoint, then to
    the fewer steps."""
    candidates = [key for key in scores if key[1] in names]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda key: (scores[key], key[0], -int(key[1].rsplit("-", 1)[1])),
    )


def evaluate_seed(seed: int, records: Path = RECORDS) -> None:
    rows = subsets()
    validation = _task("train", rows["validation"])
    test = _task("test", rows["test"])
    settings = _settings()
    directory = OUT / f"seed{seed}"
    checkpoints = sorted(p.name for p in directory.glob("step*"))
    scores: dict[tuple[str, str], int] = {}
    for checkpoint in checkpoints:
        model = _read(directory / checkpoint)
        for name, (_, sampler) in settings.items():
            scores[checkpoint, name] = _run(model, validation, sampler)["solved_count"]
    families = {
        "vanilla": [n for n, (kind, _) in settings.items() if kind == "vanilla"],
        "adaptive": [n for n, (kind, _) in settings.items() if kind != "vanilla"],
        **{
            rule: [n for n, (kind, _) in settings.items() if kind == rule]
            for rule in CONFIG["evaluation"]["adaptive_rules"]
        },
    }
    selected = {family: _best(scores, names) for family, names in families.items()}
    final = checkpoints[-1]
    fixed = {f"fixed-{n}": (final, n) for n in settings if n.endswith("-50")}
    runs = {key: key for key in {*selected.values(), *fixed.values()} if key}
    tests: dict[str, Any] = {}
    for checkpoint, name in sorted(runs):
        model = _read(directory / checkpoint)
        record = _run(model, test, settings[name][1])
        record["nfe_per_puzzle"] = _nfe_per_puzzle(test, name)
        tests[f"{checkpoint}/{name}"] = record
    _write(
        records / f"seed{seed}.json",
        {
            "seed": seed,
            "training": json.loads((directory / "train.json").read_text()),
            "validation_solved": {f"{c}/{n}": v for (c, n), v in scores.items()},
            "validation_puzzles": len(validation.puzzles),
            "selected": {f: f"{k[0]}/{k[1]}" for f, k in selected.items() if k},
            "fixed_settings_at_the_last_checkpoint": {
                f: f"{k[0]}/{k[1]}" for f, k in fixed.items()
            },
            "test": tests,
            "subsets": {
                "training_rows_sha256": _sha(rows["training"][str(seed)]),
                "validation_rows_sha256": _sha(rows["validation"]),
                "test_rows_sha256": _sha(rows["test"]),
                "files_sha256": rows["files_sha256"],
                "rows": rows["rows"],
            },
            "evaluation_versions": _versions(),
        },
    )


def _sha(values: list[int]) -> str:
    import hashlib

    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


# --- Breakdown by difficulty (after the judgement) -------------------------------


def breakdown(seed: int) -> None:
    """Re-run the selected test settings of a seed and count the solved
    puzzles per rating bucket. A diagnostic written after the results; it
    does not enter the judgement, and checks that the counts reproduce."""
    rows = subsets()
    record = json.loads((RECORDS / f"seed{seed}.json").read_text())
    test = _task("test", rows["test"])
    split_ratings = list(_split("test")[DATA["rating_column"]])
    ratings = [split_ratings[row] for row in rows["test"]]
    edges = DATA["rating_edges"]
    buckets = [sum(r >= e for e in edges[1:]) for r in ratings]
    split_counts = [0] * len(edges)
    for r in split_ratings:
        split_counts[sum(r >= e for e in edges[1:])] += 1
    settings = _settings()
    out: dict[str, Any] = {
        "seed": seed,
        "rating_edges": edges,
        "test_split_bucket_counts": split_counts,
        "settings": {},
    }
    for family in ("vanilla", "adaptive"):
        key = record["selected"][family]
        checkpoint, name = key.split("/")
        model = _read(OUT / f"seed{seed}" / checkpoint)
        device = _device()
        result = evaluate(
            model.model,
            test,
            method=model.method,
            generator=torch.Generator(device).manual_seed(
                CONFIG["evaluation"]["generator_seed"]
            ),
            sampler=settings[name][1],
            batch_size=CONFIG["evaluation"]["batch_size"],
            device=device,
        )
        solved = [int(row["solved"]) for row in result.per_example]
        per_bucket = [
            {
                "puzzles": sum(1 for b in buckets if b == k),
                "solved": sum(
                    s for s, b in zip(solved, buckets, strict=True) if b == k
                ),
            }
            for k in range(len(edges))
        ]
        # The rate the same per-bucket rates would give on the whole test
        # split, whose buckets are not balanced.
        reweighted = sum(
            part["solved"] / part["puzzles"] * count / len(split_ratings)
            for part, count in zip(per_bucket, split_counts, strict=True)
        )
        out["settings"][key] = {
            "family": family,
            "solved": sum(solved),
            "recorded_solved": record["test"][key]["solved_count"],
            "per_bucket": per_bucket,
            "rate_reweighted_to_the_test_split": reweighted,
        }
    _write(RECORDS / f"breakdown-seed{seed}.json", out)
    print(json.dumps(out, indent=1))


# --- Summary --------------------------------------------------------------------


def summarize() -> None:
    bands = CONFIG["acceptance"]
    records = [json.loads(p.read_text()) for p in sorted(RECORDS.glob("seed*.json"))]
    summary: dict[str, Any] = {"seeds": [r["seed"] for r in records], "families": {}}
    for family, band in bands.items():
        counts = []
        for record in records:
            key = record["selected"][family]
            test = record["test"][key]
            counts.append(
                {
                    "seed": record["seed"],
                    "selected": key,
                    "solved": test["solved_count"],
                    "puzzles": test["num_puzzles"],
                    "nfe_per_puzzle": test["nfe_per_puzzle"],
                }
            )
        rates = [100 * c["solved"] / c["puzzles"] for c in counts]
        mean = sum(rates) / len(rates)
        summary["families"][family] = {
            "per_seed": counts,
            "mean_solve_rate_percent": mean,
            "band_percent": [band["low"], band["high"]],
            "target_percent": band["target"],
            "within_band": band["low"] <= mean <= band["high"],
        }
    _write(RECORDS / "summary.json", summary)
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=["subsets", "train", "evaluate", "breakdown", "summarize"],
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--max-steps", type=int, help="override the steps (a smoke run, not a record)"
    )
    parser.add_argument(
        "--records", type=Path, default=RECORDS, help="where evaluate writes its record"
    )
    args = parser.parse_args()
    if args.command == "subsets":
        value = subsets()
        print(json.dumps({k: value[k] for k in ("rows", "files_sha256")}))
    elif args.command == "train":
        train(args.seed, args.max_steps)
    elif args.command == "evaluate":
        evaluate_seed(args.seed, args.records)
    elif args.command == "breakdown":
        breakdown(args.seed)
    else:
        summarize()
    sys.stdout.flush()


if __name__ == "__main__":
    main()
