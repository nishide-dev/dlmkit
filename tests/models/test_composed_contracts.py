"""The composed model as a transformers composite: gradient checkpointing
reaches the network's layers, an attention implementation given as one
string reaches the network, and the embeddings are the network's."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModel
from transformers.modeling_layers import GradientCheckpointingLayer

from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DreamConfig,
    LLaDAConfig,
    dream_config,
    llada_config,
    mdlm_config,
)

VOCAB = 64
PORT_SIZES: dict[str, Any] = {
    "vocab_size": VOCAB,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mask_token_id": VOCAB - 1,
}

CONFIGS: dict[str, Callable[[], DiffusionLanguageModelConfig]] = {
    "ddit": lambda: mdlm_config(
        vocab_size=VOCAB,
        mask_token_id=VOCAB - 1,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
    ),
    "llada": lambda: llada_config(
        network=LLaDAConfig(**PORT_SIZES, pad_token_id=None, eos_token_id=None)
    ),
    "dream": lambda: dream_config(
        network=DreamConfig(
            **PORT_SIZES,
            num_key_value_heads=2,
            bos_token_id=0,
            eos_token_id=0,
            pad_token_id=0,
        )
    ),
}
PORTS = ["dream", "llada"]


def _model(name: str) -> DiffusionLanguageModel:
    torch.manual_seed(0)
    return DiffusionLanguageModel(CONFIGS[name]())


def _enable_checkpointing(model: DiffusionLanguageModel) -> None:
    # The name from transformers 5.23.0, which deprecates the older one; the
    # older one is the only name before 5.23.0.
    enable = getattr(
        model, "activation_checkpointing_enable", model.gradient_checkpointing_enable
    )
    enable()


def _layers(model: DiffusionLanguageModel) -> list[GradientCheckpointingLayer]:
    return [
        module
        for module in model.network.modules()
        if isinstance(module, GradientCheckpointingLayer)
    ]


@pytest.mark.parametrize("name", PORTS)
def test_checkpointing_enabled_on_the_composed_model_reaches_the_networks_layers(
    name: str,
) -> None:
    model = _model(name)
    layers = _layers(model)
    assert len(layers) == 2
    assert not any(layer.gradient_checkpointing for layer in layers)
    _enable_checkpointing(model)
    assert all(layer.gradient_checkpointing for layer in layers)


@pytest.mark.parametrize("name", PORTS)
def test_checkpointing_gives_the_same_loss_and_gradients(name: str) -> None:
    batch = torch.randint(
        0, VOCAB - 1, (2, 10), generator=torch.Generator().manual_seed(1)
    )

    def step(checkpointing: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model = _model(name)
        model.train()
        if checkpointing:
            _enable_checkpointing(model)
        loss = model(input_ids=batch, generator=torch.Generator().manual_seed(2)).loss
        loss.backward()
        grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        return loss.detach(), grads

    plain_loss, plain_grads = step(False)
    loss, grads = step(True)
    assert torch.equal(loss, plain_loss)
    assert grads.keys() == plain_grads.keys() and grads
    for key, grad in plain_grads.items():
        torch.testing.assert_close(grads[key], grad, rtol=0, atol=0, msg=key)


def test_checkpointing_is_refused_for_a_network_without_checkpointed_layers() -> None:
    model = _model("ddit")
    with pytest.raises(ValueError, match="not compatible with gradient checkpointing"):
        _enable_checkpointing(model)


def _implementations(model: DiffusionLanguageModel) -> tuple[str, str]:
    return model.config._attn_implementation, model.network.config._attn_implementation


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_composed_model_reports_the_networks_attention(name: str) -> None:
    assert _implementations(_model(name)) == ("sdpa", "sdpa")


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_a_string_attention_implementation_reaches_the_network(
    name: str, tmp_path: Path
) -> None:
    _model(name).save_pretrained(tmp_path)
    for request in ("sdpa", {"network": "sdpa"}):
        loaded = DiffusionLanguageModel.from_pretrained(
            tmp_path, attn_implementation=request
        )
        assert _implementations(loaded) == ("sdpa", "sdpa")
    built = AutoModel.from_config(CONFIGS[name](), attn_implementation="sdpa")
    assert _implementations(built) == ("sdpa", "sdpa")


def test_eager_reaches_a_network_that_runs_it(tmp_path: Path) -> None:
    _model("dream").save_pretrained(tmp_path)
    loaded = DiffusionLanguageModel.from_pretrained(
        tmp_path, attn_implementation="eager"
    )
    assert _implementations(loaded) == ("eager", "eager")
    built = AutoModel.from_config(CONFIGS["dream"](), attn_implementation="eager")
    assert _implementations(built) == ("eager", "eager")


@pytest.mark.parametrize("name", ["ddit", "llada"])
def test_eager_is_refused_by_a_network_that_does_not_run_it(name: str) -> None:
    with pytest.raises(ValueError, match="scaled_dot_product_attention only"):
        AutoModel.from_config(CONFIGS[name](), attn_implementation="eager")


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_embeddings_are_the_networks(name: str) -> None:
    model = _model(name)
    output = model.network.get_output_embeddings()
    assert output is not None
    assert model.get_output_embeddings() is output
    assert model.get_input_embeddings() is model.network.get_input_embeddings()
