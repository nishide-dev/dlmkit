"""``DiffusionTrainer`` trains a block-diffusion model (a tiny BD3-LM)
with the library's collator, prompt-completion examples included, also with
a causal clean stream and the autoregressive term."""

import warnings
from pathlib import Path

import torch
from transformers import TrainingArguments

from dlmkit.methods import DiffusionMethod, bd3lm_method
from dlmkit.models import BD3LM, BD3LMConfig
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.training import DiffusionCollator, DiffusionTrainer
from tests.extras.accelerate.test_trainer_callbacks import Examples


def _train(model: BD3LM, method: DiffusionMethod, tmp_path: Path) -> None:
    examples = [
        {"input_ids": [(3 * i + k) % 30 for k in range(8)]} for i in range(6)
    ] + [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7, 8]} for _ in range(2)]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = DiffusionTrainer(
        model,
        method,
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
        data_collator=DiffusionCollator(pad_token_id=0),
    )
    result = trainer.train()
    assert result.global_step == 2 and torch.isfinite(
        torch.tensor(result.training_loss)
    )
    assert any(not torch.equal(v, before[k]) for k, v in model.state_dict().items())


def _model() -> tuple[BD3LM, DiffusionMethod]:
    torch.manual_seed(0)
    config = BD3LMConfig(
        vocab_size=32, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16, dropout=0.0,
        block_size=4,
    )  # fmt: skip
    method = bd3lm_method(mask_token_id=31, block_size=4, time_range=None)
    return BD3LM(config), method


def test_trainer_runs_steps_on_a_block_diffusion_model(tmp_path: Path) -> None:
    _train(*_model(), tmp_path)


def test_trainer_runs_steps_with_a_causal_clean_stream_and_the_ar_term(
    tmp_path: Path,
) -> None:
    model, method = _model()
    method = method.swap(
        parameterization=SoftmaxParameterization(),
        objective=BlockDiffusionObjective(
            4,
            clean_stream="causal",
            time_per="row",
            ar_weight=1.0,
            diffusion_weight=0.3,
        ),
    )
    with warnings.catch_warnings(record=True) as caught:
        _train(model, method, tmp_path)
    assert [str(w.message) for w in caught] == []
