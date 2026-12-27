"""Start a run of ``DiffusionTrainer`` in each process that torch's
launcher started (CPU, two processes) with an EvaluationTrainerCallback,
which every process must refuse when training begins.

Usage: python -m torch.distributed.run --standalone --nproc_per_node 2
evaluation_trainer_distributed_script.py OUTPUT_DIRECTORY. Each process that
refuses writes ``refused-rank<r>.txt`` with the message and exits with
status 3.
"""

import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import TrainingArguments

from dlmkit.evaluation import HeldOutBatchOneLoss
from dlmkit.methods import BoundMethod, mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.training import (
    DiffusionCollator,
    DiffusionTrainer,
    EvaluationTrainerCallback,
)


def build() -> BoundMethod:
    torch.manual_seed(0)
    model = MDLM(
        MDLMConfig(
            vocab_size=16, hidden_dim=16, n_blocks=1, n_heads=2, cond_dim=8, dropout=0.0
        )
    )
    return mdlm_method(mask_token_id=15).bind(model)


class Rows(Dataset[dict[str, list[int]]]):
    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {"input_ids": [(index + k) % 15 for k in range(8)]}

    def __len__(self) -> int:
        return 8


def main(output: Path) -> None:
    arguments = TrainingArguments(
        output_dir=str(output / "out"),
        max_steps=1,
        per_device_train_batch_size=2,
        use_cpu=True,
        report_to=[],
        save_strategy="no",
        logging_strategy="no",
        disable_tqdm=True,
        dataloader_num_workers=0,
    )
    bound = build()
    trainer = DiffusionTrainer(
        bound.network,
        bound.method,
        args=arguments,
        train_dataset=Rows(),
        data_collator=DiffusionCollator(pad_token_id=0),
        callbacks=[
            EvaluationTrainerCallback(
                {"heldout": HeldOutBatchOneLoss([[1, 2, 3, 4]], num_replicates=1)},
                name="distributed",
                every_n_steps=1,
                seed=0,
            )
        ],
    )
    try:
        trainer.train()
    except ValueError as error:
        rank = arguments.process_index
        (output / f"refused-rank{rank}.txt").write_text(str(error))
        sys.exit(3)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
