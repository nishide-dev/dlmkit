"""transformers' ``Trainer`` trains a block-diffusion model (a tiny BD3-LM)
with the library's collator, prompt-completion examples included."""

from pathlib import Path

import torch
from transformers import Trainer, TrainingArguments

from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.training import DiffusionLanguageModelCollator
from tests.extras.accelerate.test_trainer import Examples


def test_trainer_runs_steps_on_a_block_diffusion_model(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = bd3lm_config(
        block_size=4, vocab_size=32, hidden_size=32, num_layers=2, num_heads=2,
        cond_dim=16, dropout=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(config)
    examples = [
        {"input_ids": [(3 * i + k) % 30 for k in range(8)]} for i in range(6)
    ] + [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7, 8]} for _ in range(2)]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path),
            max_steps=2,
            per_device_train_batch_size=4,
            learning_rate=1e-3,
            seed=0,
            use_cpu=True,
            report_to=[],
            save_strategy="no",
            logging_strategy="no",
            disable_tqdm=True,
            dataloader_num_workers=0,
            remove_unused_columns=False,
        ),
        train_dataset=Examples(examples),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
    )
    result = trainer.train()
    assert result.global_step == 2 and torch.isfinite(
        torch.tensor(result.training_loss)
    )
    assert any(not torch.equal(v, before[k]) for k, v in model.state_dict().items())
