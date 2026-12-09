"""Train the text8 MDLM validation configuration with DiffusionLanguageModule
and Lightning, then evaluate it and write a JSON record of the run.

Run from the repository root with one GPU visible:

    CUDA_VISIBLE_DEVICES=<gpu> uv run python \\
        experiments/validation_training/train_lightning.py --name lightning

The configuration is ``config.json`` (next to this file); the options below
override a few of its values for the shorter checks (resume, precision).
Outputs (checkpoints, weights, the record) go to ``outputs/validation_training/
<name>/``; the record is ``record.json`` there.
"""

import argparse
import csv
from pathlib import Path
from typing import Any

import lightning as L
import torch
from common import (
    DEFAULT_CONFIG,
    ROOT,
    Clock,
    Config,
    OrderedBatches,
    build_model,
    environment,
    generation_metrics,
    mean_and_standard_error,
    sha256_file,
    split_tensor,
    text8_file,
    train_batches,
    validate,
    weights_sha256,
    write_record,
)
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from dlmkit.training import DiffusionLanguageModule, EMACallback

# The logged names kept in the training rows, and their names there.
TRAIN_METRICS = {
    "lr-AdamW": "lr",
    "train/loss": "train/loss",
    "train/diffusion_loss_bits": "train/diffusion_loss_bits",
}


def histories(logger: CSVLogger) -> tuple[list[dict], list[dict]]:
    """The training rows (the learning rate the step used, from
    ``LearningRateMonitor``, the training loss and the loss in bits, every
    ``log_every_n_steps`` steps) and the in-training validation rows (on the
    EMA weights) of this run's ``metrics.csv``.

    The logger writes each logging call as a row of its own; the rows of
    one logged step are merged. Its step counts the optimizer steps before
    the logged batch, so a row's ``step`` here is that plus one: the global
    step after the batch, at which the metrics were computed.
    """
    steps: dict[int, dict[str, float]] = {}
    path = Path(logger.log_dir) / "metrics.csv"
    if not path.exists():
        # Lightning writes no file when nothing was logged (a run shorter
        # than the logging and validation intervals).
        return [], []
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            merged = steps.setdefault(int(row["step"]) + 1, {})
            merged.update({k: float(v) for k, v in row.items() if v and k != "step"})
    train, validation = [], []
    for step, row in sorted(steps.items()):
        if "train/loss" in row:
            kept = {new: row[old] for old, new in TRAIN_METRICS.items() if old in row}
            train.append({"step": step} | kept)
        if any(k.startswith("val/") for k in row):
            validation.append(
                {"step": step} | {k: v for k, v in row.items() if k.startswith("val/")}
            )
    return train, validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--precision")
    parser.add_argument("--val-every-n-steps", type=int)
    parser.add_argument("--ckpt-path", type=Path, help="resume from this checkpoint")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--final-evaluation",
        choices=("full", "seed0", "none"),
        default="full",
        help="after training: every final validation seed and sampling, "
        "validation seed 0 only, or nothing",
    )
    args = parser.parse_args()
    config = Config.load(
        args.config,
        max_steps=args.max_steps,
        precision=args.precision,
        val_every_n_steps=args.val_every_n_steps,
    )
    out = ROOT / "outputs" / "validation_training" / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    clock = Clock()

    path = text8_file(config)
    corpus = path.read_bytes()
    seq_len = config.data["seq_len"]
    train_rows, train_info = split_tensor(corpus, "train", seq_len)
    val_rows, val_info = split_tensor(corpus, "validation", seq_len)
    data_seconds = clock.seconds()

    device = torch.device("cuda")
    model = build_model(config)
    initial_sha = weights_sha256(model)
    module = DiffusionLanguageModule(
        model,
        seed=config.seed,
        val_seed=config.val_seed,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=config.betas,
        eps=config.eps,
        warmup_steps=config.warmup_steps,
    )
    ema = EMACallback(decay=config.ema_decay)
    logger = CSVLogger(out, name="csv")
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision=config.precision,  # ty: ignore[invalid-argument-type]
        max_steps=config.max_steps,
        val_check_interval=config.val_every_n_steps,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        gradient_clip_val=config.gradient_clip_val,
        log_every_n_steps=config.log_every_n_steps,
        enable_progress_bar=False,
        deterministic=args.deterministic,
        logger=logger,
        callbacks=[
            ema,
            LearningRateMonitor(logging_interval="step"),
            ModelCheckpoint(dirpath=out / "checkpoints", save_top_k=0, save_last=True),
        ],
    )
    train_loader = train_batches(train_rows, config.batch_size, config.seed)
    val_loader = OrderedBatches(val_rows, config.batch_size, device)
    fit_clock = Clock()
    trainer.fit(module, train_loader, val_loader, ckpt_path=args.ckpt_path)
    fit_seconds = fit_clock.seconds()
    trainer.save_checkpoint(out / "final.ckpt")
    train_history, validation_history = histories(logger)

    record: dict[str, Any] = {
        "kind": "lightning",
        "name": args.name,
        "config": config.to_dict(),
        "resumed_from": None if args.ckpt_path is None else args.ckpt_path.name,
        "deterministic": args.deterministic,
        "environment": environment(),
        "data": {
            "file": config.data["filename"],
            "sha256": sha256_file(path),
            "splits": [train_info, val_info],
        },
        "model": {
            "parameters": sum(p.numel() for p in model.parameters()),
            "initial_weights_sha256": initial_sha,
        },
        "global_step": trainer.global_step,
        "seconds": {"data": data_seconds, "fit": fit_seconds},
        "train_history": train_history,
        "validation_history": validation_history,
        "final_weights_sha256": {"training": weights_sha256(model)},
    }
    with ema.ema_weights(module):
        record["final_weights_sha256"]["ema"] = weights_sha256(model)
        model.save_pretrained(out / "ema")
    model.save_pretrained(out / "training")

    if args.final_evaluation != "none":
        seeds = config.final_val_seeds if args.final_evaluation == "full" else (0,)
        evaluation: dict[str, Any] = {"precision": "bf16-mixed", "val_seeds": seeds}
        with ema.ema_weights(module):
            evaluation["ema"] = validate(model, val_rows, config, seeds, "bf16-mixed")
            if args.final_evaluation == "full":
                record["generation_ema"] = generation_metrics(model, corpus, config)
        evaluation["training"] = validate(model, val_rows, config, seeds, "bf16-mixed")
        for weights in ("ema", "training"):
            values = [
                evaluation[weights][str(s)]["val/diffusion_loss_bits"] for s in seeds
            ]
            evaluation[f"{weights}_diffusion_loss_bits"] = mean_and_standard_error(
                values
            )
        record["final_evaluation"] = evaluation
    record["seconds"]["total"] = clock.seconds()
    write_record(out / "record.json", record)
    print(out / "record.json")


if __name__ == "__main__":
    main()
