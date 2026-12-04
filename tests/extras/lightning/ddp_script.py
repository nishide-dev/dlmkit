"""Train a tiny MDLM for one step with Lightning's DDP on the CPU (gloo, two
processes) and save, from each process, what the test compares.

Usage: python ddp_script.py OUTPUT_DIRECTORY. Lightning starts the second
process by running this script again.
"""

import sys
from pathlib import Path
from typing import Any

import lightning as L
import torch

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import DiffusionLanguageModule

SEED = 7


def build() -> DiffusionLanguageModel:
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8,
        dropout=0.0,
    )  # fmt: skip
    return DiffusionLanguageModel(config)


def batch() -> dict[str, torch.Tensor]:
    return {"input_ids": torch.randint(0, 15, (4, 8), generator=torch.Generator())}


class Loader:
    def __iter__(self) -> Any:
        return iter([batch()])

    def __len__(self) -> int:
        return 1


class Record(L.Callback):
    def __init__(self, output: Path) -> None:
        self.output = output

    def on_before_optimizer_step(
        self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any
    ) -> None:
        model = pl_module.get_submodule("model")
        torch.save(
            {
                "grads": {
                    name: p.grad.clone()
                    for name, p in model.named_parameters()
                    if p.grad is not None
                },
                "loss": trainer.callback_metrics["train/loss"].clone(),
            },
            self.output / f"step-rank{trainer.global_rank}.pt",
        )

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        model = pl_module.get_submodule("model")
        torch.save(
            {k: v.clone() for k, v in model.state_dict().items()},
            self.output / f"weights-rank{trainer.global_rank}.pt",
        )


def main(output: Path) -> None:
    trainer = L.Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp",
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[Record(output)],
        default_root_dir=output,
    )
    module = DiffusionLanguageModule(build(), seed=SEED, learning_rate=1e-2)
    trainer.fit(module, Loader(), Loader())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
