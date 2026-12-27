"""The Lightning module trains a block-diffusion model (a tiny BD3-LM), also
with a causal clean stream and the autoregressive term."""

import warnings
from collections.abc import Callable
from typing import Any

import lightning as L
import torch

from dlmkit.methods import bd3lm_method
from dlmkit.models import BD3LM, BD3LMConfig
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.training import DiffusionModule


def _network() -> BD3LM:
    config = BD3LMConfig(
        vocab_size=64, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16, dropout=0.0,
        block_size=4,
    )  # fmt: skip
    return BD3LM(config)


def test_a_block_diffusion_model_trains(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    torch.manual_seed(0)
    model = _network()
    method = bd3lm_method(mask_token_id=63, block_size=4, time_range=(0.3, 0.8))
    ids = (torch.arange(4)[:, None] * 7 + torch.arange(12)) % 60
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = make_trainer(max_steps=3)
    trainer.fit(
        DiffusionModule(model, method, learning_rate=1e-3),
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
    model = _network()
    method = bd3lm_method(mask_token_id=63, block_size=4, time_range=None).swap(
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
            DiffusionModule(model, method, learning_rate=1e-3),
            make_loader([{"input_ids": ids}]),
            make_loader([{"input_ids": ids}]),
        )
    assert [str(w.message) for w in caught] == []
    assert trainer.global_step == 1
    for name in ("loss", "diffusion_loss", "ar_loss", "ar_loss_bits"):
        assert bool(torch.isfinite(trainer.callback_metrics[f"train/{name}"])), name
