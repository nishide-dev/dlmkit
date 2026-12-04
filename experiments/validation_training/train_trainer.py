"""Train the text8 MDLM validation configuration with transformers' Trainer
(no subclass), then evaluate it and write a JSON record of the run.

Run from the repository root with one GPU visible:

    CUDA_VISIBLE_DEVICES=<gpu> uv run python \\
        experiments/validation_training/train_trainer.py --name trainer

The settings of ``config.json`` map to ``TrainingArguments``: AdamW
(``adamw_torch``) with the configured betas, eps and weight decay, a linear
warmup then a constant rate (``constant_with_warmup``), gradient clipping,
bf16 autocast (``bf16=True`` for ``bf16-mixed``), the last partial batch
dropped. ``StepSeedCallback`` seeds each step; ``EMATrainerCallback`` keeps
the average. Trainer does not validate during the run; the final weights are
evaluated as in the Lightning run. Outputs go to
``outputs/validation_training/<name>/``.
"""

import argparse
from pathlib import Path
from typing import Any

import torch
from common import (
    DEFAULT_CONFIG,
    ROOT,
    Clock,
    Config,
    build_model,
    environment,
    generation_metrics,
    mean_and_standard_error,
    sha256_file,
    split_tensor,
    text8_file,
    validate,
    weights_sha256,
    write_record,
)
from torch import Tensor
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments

from dlmkit.training import EMATrainerCallback, StepSeedCallback


class Rows(Dataset[dict[str, Tensor]]):
    def __init__(self, rows: Tensor) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {"input_ids": self.rows[index].long()}


def collate(examples: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stack equal-length examples; text8 sequences have no padding, so no
    attention mask is passed (the network then attends to every position)."""
    return {"input_ids": torch.stack([e["input_ids"] for e in examples])}


class History(TrainerCallback):
    def __init__(self) -> None:
        self.train: list[dict[str, float]] = []

    def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        logs = kwargs.get("logs") or {}
        if "loss" in logs:
            self.train.append(
                {
                    "step": state.global_step,
                    "train/loss": float(logs["loss"]),
                    "lr": float(logs.get("learning_rate", float("nan"))),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    config = Config.load(args.config, max_steps=args.max_steps)
    if config.precision not in ("bf16-mixed", "32-true"):
        raise ValueError(f"unsupported precision for Trainer: {config.precision}")
    out = ROOT / "outputs" / "validation_training" / args.name
    out.mkdir(parents=True, exist_ok=True)
    clock = Clock()

    path = text8_file(config)
    corpus = path.read_bytes()
    seq_len = config.data["seq_len"]
    train_rows, train_info = split_tensor(corpus, "train", seq_len)
    val_rows, val_info = split_tensor(corpus, "validation", seq_len)
    data_seconds = clock.seconds()

    model = build_model(config)
    initial_sha = weights_sha256(model)
    training_arguments = TrainingArguments(
        output_dir=str(out / "trainer"),
        max_steps=config.max_steps,
        per_device_train_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        adam_beta1=config.betas[0],
        adam_beta2=config.betas[1],
        adam_epsilon=config.eps,
        optim="adamw_torch",
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=config.warmup_steps,
        max_grad_norm=config.gradient_clip_val,
        bf16=config.precision == "bf16-mixed",
        seed=config.seed,
        data_seed=config.seed,
        dataloader_drop_last=True,
        dataloader_num_workers=0,
        logging_steps=config.log_every_n_steps,
        save_strategy="no",
        eval_strategy="no",
        report_to=[],
        disable_tqdm=True,
    )
    ema = EMATrainerCallback(decay=config.ema_decay)
    history = History()
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=Rows(train_rows),
        data_collator=collate,
        callbacks=[StepSeedCallback(), ema, history],
    )
    fit_clock = Clock()
    trainer.train()
    fit_seconds = fit_clock.seconds()

    record: dict[str, Any] = {
        "kind": "trainer",
        "name": args.name,
        "config": config.to_dict(),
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
        "global_step": trainer.state.global_step,
        "seconds": {"data": data_seconds, "fit": fit_seconds},
        "train_history": history.train,
        "final_weights_sha256": {"training": weights_sha256(model)},
    }
    model.save_pretrained(out / "training")
    seeds = config.final_val_seeds
    evaluation: dict[str, Any] = {"precision": "bf16-mixed", "val_seeds": seeds}
    with ema.ema_weights(model):
        record["final_weights_sha256"]["ema"] = weights_sha256(model)
        model.save_pretrained(out / "ema")
        evaluation["ema"] = validate(model, val_rows, config, seeds, "bf16-mixed")
        record["generation_ema"] = generation_metrics(model, corpus, config)
    evaluation["training"] = validate(model, val_rows, config, seeds, "bf16-mixed")
    for weights in ("ema", "training"):
        values = [evaluation[weights][str(s)]["val/diffusion_loss_bits"] for s in seeds]
        evaluation[f"{weights}_diffusion_loss_bits"] = mean_and_standard_error(values)
    record["final_evaluation"] = evaluation
    record["seconds"]["total"] = clock.seconds()
    write_record(out / "record.json", record)
    print(out / "record.json")


if __name__ == "__main__":
    main()
