"""Start a Lightning DDP fit on the CPU (gloo, two processes) with an
EvaluationCallback, which every process must refuse when it sets up.

Usage: python evaluation_ddp_script.py OUTPUT_DIRECTORY. Lightning starts the
second process by running this script again. Each process that refuses
writes ``refused-rank<r>.txt`` with the message and exits with status 3.
"""

import sys
from pathlib import Path
from typing import Any

import lightning as L
import torch

from dlmkit.evaluation import HeldOutBatchOneLoss
from dlmkit.methods import BoundMethod, mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.training import DiffusionModule, EvaluationCallback


def build() -> BoundMethod:
    torch.manual_seed(0)
    model = MDLM(
        MDLMConfig(
            vocab_size=16, hidden_dim=16, n_blocks=1, n_heads=2, cond_dim=8, dropout=0.0
        )
    )
    return mdlm_method(mask_token_id=15).bind(model)


class Loader:
    def __iter__(self) -> Any:
        ids = torch.randint(0, 15, (4, 8), generator=torch.Generator())
        return iter([{"input_ids": ids}])

    def __len__(self) -> int:
        return 1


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
        default_root_dir=output,
        callbacks=[
            EvaluationCallback(
                {"heldout": HeldOutBatchOneLoss([[1, 2, 3, 4]], num_replicates=1)},
                name="ddp",
                every_n_steps=1,
                seed=0,
            )
        ],
    )
    bound = build()
    module = DiffusionModule(bound.network, bound.method, seed=0)
    try:
        trainer.fit(module, Loader())
    except ValueError as error:
        (output / f"refused-rank{trainer.global_rank}.txt").write_text(str(error))
        sys.exit(3)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
