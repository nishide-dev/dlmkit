"""Train the baseline's small Transformer with a method that has weights of its
own (``tests/support/weighted_methods.py``) for two steps with Lightning's DDP
on the CPU (gloo, two processes), and save from each process what the test
compares.

Usage: python weighted_method_ddp_script.py OUTPUT_DIRECTORY. Lightning starts
the second process by running this script again. Both processes read the same
batches and draw different numbers. Each builds the method with other weights
(``method_seed``), so that they agree only if DDP gives both the first
process's.

Each process writes ``rank<r>.pt``: ``built``, the method's weights as this
process built them; ``steps``, per optimizer step the weights of the module
(the model's and the method's) before the step, its gradients as DDP
synchronised them, and the process's loss; and ``weights``, the module's
weights after the last step.
"""

import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightning as L  # noqa: E402
import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402

from dlmkit.training._lightning import DiffusionModule  # noqa: E402
from tests.plain.baseline import inputs, procedures  # noqa: E402
from tests.support.bound_methods import network  # noqa: E402
from tests.support.weighted_methods import weighted_method  # noqa: E402

SEED = 61
STEPS = 2


def method_seed(rank: int) -> int:
    return 20 + rank


def batch(step: int) -> dict[str, Tensor]:
    """The batch of an optimizer step, the same in every process."""
    return inputs.batches()[step % 2]


def snapshot(module: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


class Record(L.Callback):
    def __init__(self, output: Path, built: dict[str, Tensor]) -> None:
        self.output = output
        self.built = built
        self.steps: list[dict[str, Any]] = []

    def on_before_optimizer_step(
        self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any
    ) -> None:
        self.steps.append(
            {
                "weights": snapshot(pl_module),
                "grads": {
                    name: p.grad.clone()
                    for name, p in pl_module.named_parameters()
                    if p.grad is not None
                },
                "loss": trainer.callback_metrics["train/loss"].clone(),
            }
        )

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        torch.save(
            {
                "built": self.built,
                "steps": self.steps,
                "weights": snapshot(pl_module),
            },
            self.output / f"rank{trainer.global_rank}.pt",
        )


def main(output: Path) -> None:
    # Lightning sets LOCAL_RANK for the process it starts; the first has none.
    method = weighted_method(method_seed(int(os.environ.get("LOCAL_RANK", "0"))))
    trainer = L.Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp",
        max_steps=STEPS,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[Record(output, snapshot(method))],
        default_root_dir=output,
    )
    # The validation loader is not read (limit_val_batches=0); without one,
    # Lightning warns that the module's validation_step has no loader.
    trainer.fit(
        DiffusionModule(network(), method, seed=SEED, learning_rate=1e-2),
        procedures._Loader([batch(step) for step in range(STEPS)]),
        procedures._Loader([batch(0)]),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
