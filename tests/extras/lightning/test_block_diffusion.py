"""The Lightning module trains a block-diffusion model (a tiny BD3-LM), also
with a causal clean stream and the autoregressive term."""

import warnings
from collections.abc import Callable
from typing import Any

import lightning as L
import torch

from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.schedules import ClippedUniformTimeSampler
from dlmkit.training import DiffusionLanguageModule


def test_a_block_diffusion_model_trains(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    torch.manual_seed(0)
    config = bd3lm_config(
        block_size=4, vocab_size=64, hidden_size=32, num_layers=2, num_heads=2,
        cond_dim=16, dropout=0.0, time_sampler=ClippedUniformTimeSampler(0.3, 0.8),
    )  # fmt: skip
    model = DiffusionLanguageModel(config)
    ids = (torch.arange(4)[:, None] * 7 + torch.arange(12)) % 60
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = make_trainer(max_steps=3)
    trainer.fit(
        DiffusionLanguageModule(model, learning_rate=1e-3),
        make_loader([{"input_ids": ids}] * 3),
        make_loader([{"input_ids": ids}]),
    )
    assert trainer.global_step == 3
    loss = trainer.callback_metrics["train/loss"]
    assert bool(torch.isfinite(loss))
    changed = [
        k for k, v in model.state_dict().items() if not torch.equal(v, before[k])
    ]
    assert changed


def test_a_causal_clean_stream_with_the_autoregressive_term_trains(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    torch.manual_seed(0)
    config = bd3lm_config(
        block_size=4, vocab_size=64, hidden_size=32, num_layers=2, num_heads=2,
        cond_dim=16, dropout=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(config).swap(
        parameterization=SoftmaxParameterization(),
        objective=BlockDiffusionObjective(
            4,
            clean_stream="causal",
            time_per="row",
            ar_weight=1.0,
            diffusion_weight=0.3,
        ),
    )
    ids = (torch.arange(4)[:, None] * 7 + torch.arange(12)) % 60
    trainer = make_trainer(max_steps=1)
    with warnings.catch_warnings(record=True) as caught:
        trainer.fit(
            DiffusionLanguageModule(model, learning_rate=1e-3),
            make_loader([{"input_ids": ids}]),
            make_loader([{"input_ids": ids}]),
        )
    assert [str(w.message) for w in caught] == []
    assert trainer.global_step == 1
    for name in ("loss", "diffusion_loss", "ar_loss", "ar_loss_bits"):
        assert bool(torch.isfinite(trainer.callback_metrics[f"train/{name}"])), name
