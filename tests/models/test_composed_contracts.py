"""The composed model as a transformers composite: enabling gradient
checkpointing reaches the checkpointed layers of every nested model, an
attention implementation given as one string reaches every nested model, the
composed configuration's implementation is tracked apart from the network's,
and the embeddings are the network's. Several tests pin transformers'
behaviour, so that a change in transformers shows up."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoModel
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.t5 import T5Config

from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DreamConfig,
    EmbeddingRepresentationConfig,
    LLaDAConfig,
    TransformerConfig,
    dream_config,
    elf_config,
    llada_config,
    mdlm_config,
)
from dlmkit.objectives import GaussianX0Objective
from dlmkit.parameterizations import X0Parameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.schedules import CosineGaussianSchedule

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
CONFIGS["dream_dropout"] = lambda: dream_config(
    network=DreamConfig(
        **PORT_SIZES,
        num_key_value_heads=2,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
        attention_dropout=0.1,
    )
)
TINY_T5 = T5Config(
    vocab_size=VOCAB,
    d_model=16,
    d_kv=4,
    d_ff=32,
    num_layers=2,
    num_heads=4,
    dropout_rate=0.0,
)
SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
# Compositions with a representation.
REPRESENTED: dict[str, Callable[[], DiffusionLanguageModelConfig]] = {
    "elf": lambda: elf_config(
        encoder=TINY_T5,
        allow_random_encoder=True,
        vocab_size=60,
        max_position_embeddings=16,
        bottleneck_dim=4,
        **SIZES,
    ),
    "gaussian": lambda: DiffusionLanguageModelConfig(
        network=TransformerConfig(embedding_dim=8, **SIZES),
        representation=EmbeddingRepresentationConfig(vocab_size=VOCAB, embedding_dim=8),
        process=GaussianDiffusion(CosineGaussianSchedule()),
        parameterization=X0Parameterization(),
        objective=GaussianX0Objective(),
    ),
}
PORTS = ["dream", "llada"]


def _model(name: str) -> DiffusionLanguageModel:
    torch.manual_seed(0)
    return DiffusionLanguageModel({**CONFIGS, **REPRESENTED}[name]())


def _enable_checkpointing(model: DiffusionLanguageModel) -> None:
    # The name from transformers 5.23.0, which deprecates the older one; the
    # older one is the only name before 5.23.0.
    enable = getattr(
        model, "activation_checkpointing_enable", model.gradient_checkpointing_enable
    )
    enable()


def _disable_checkpointing(model: DiffusionLanguageModel) -> None:
    disable = getattr(
        model, "activation_checkpointing_disable", model.gradient_checkpointing_disable
    )
    disable()


def _reported(model: DiffusionLanguageModel) -> bool:
    # The property's name from transformers 5.23.0, which deprecates the older
    # one; the older one is the only name before 5.23.0.
    name = (
        "is_activation_checkpointing"
        if hasattr(type(model), "is_activation_checkpointing")
        else "is_gradient_checkpointing"
    )
    return getattr(model, name)


def _checkpointed(model: DiffusionLanguageModel) -> list[str]:
    """The modules whose gradient checkpointing is on."""
    return [
        name
        for name, module in model.named_modules()
        if getattr(module, "gradient_checkpointing", False) is True
    ]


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


@pytest.mark.parametrize("name", [*PORTS, "dream_dropout"])
def test_checkpointing_gives_the_same_loss_and_gradients(name: str) -> None:
    """On the CPU, for the tested configurations; with attention dropout
    (``dream_dropout``) too, since torch's checkpointing restores the random
    state for the recomputation."""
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


@pytest.mark.parametrize("name", ["ddit", "gaussian"])
def test_checkpointing_is_refused_when_no_nested_model_has_checkpointed_layers(
    name: str,
) -> None:
    model = _model(name)
    for change in (_enable_checkpointing, _disable_checkpointing):
        with pytest.raises(
            ValueError, match="not compatible with gradient checkpointing"
        ):
            change(model)
    assert not _reported(model)


def test_checkpointing_with_elfs_representation_checkpoints_the_encoder_alone() -> None:
    """The ELF network has no checkpointed layer, but the T5 encoder of its
    representation has: enabling succeeds, and checkpoints the encoder only."""
    model = _model("elf")
    _enable_checkpointing(model)
    checkpointed = _checkpointed(model)
    assert checkpointed
    assert all(name.startswith("representation.encoder.") for name in checkpointed)
    assert _reported(model)


def _embedding_hooks(model: DiffusionLanguageModel) -> dict[str, int]:
    return {
        name: len(module._forward_hooks)
        for name, module in model.named_modules()
        if module._forward_hooks
    }


def test_enabling_disabling_and_enabling_again() -> None:
    """Enabling twice keeps every checkpointed layer on and disabling turns
    them off. transformers also makes the output of every nested input
    embedding require gradients, with a forward hook that each enabling adds
    again and that disabling does not remove."""
    model = _model("dream")
    assert not _reported(model) and not _embedding_hooks(model)
    _disable_checkpointing(model)
    assert not _reported(model)
    _enable_checkpointing(model)
    layers = _layers(model)
    assert all(layer.gradient_checkpointing for layer in layers)
    assert _embedding_hooks(model) == {"network.model.embed_tokens": 1}
    _enable_checkpointing(model)
    assert all(layer.gradient_checkpointing for layer in layers) and _reported(model)
    assert _embedding_hooks(model) == {"network.model.embed_tokens": 2}
    _disable_checkpointing(model)
    assert not any(layer.gradient_checkpointing for layer in layers)
    assert not _reported(model)
    assert _embedding_hooks(model) == {"network.model.embed_tokens": 2}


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


@pytest.mark.parametrize("name", sorted(REPRESENTED))
def test_a_string_attention_implementation_reaches_the_representation_too(
    name: str, tmp_path: Path
) -> None:
    """A plain string is set on every nested model: a representation without
    SDPA refuses ``"sdpa"``, and the network-only dictionary is the way."""
    representation = {"elf": "ELFRepresentation", "gaussian": "EmbeddingRepresentation"}
    refused = f"{representation[name]} does not support an attention implementation"
    model = _model(name)
    model.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match=refused):
        DiffusionLanguageModel.from_pretrained(tmp_path, attn_implementation="sdpa")
    with pytest.raises(ValueError, match=refused):
        AutoModel.from_config(REPRESENTED[name](), attn_implementation="sdpa")
    config = REPRESENTED[name]()
    config._attn_implementation = "sdpa"
    with pytest.raises(ValueError, match=refused):
        DiffusionLanguageModel(config)
    loaded = DiffusionLanguageModel.from_pretrained(
        tmp_path, attn_implementation={"network": "sdpa"}
    )
    assert _implementations(loaded) == ("sdpa", "sdpa")


def test_the_composed_implementation_is_tracked_apart_from_the_networks(
    tmp_path: Path,
) -> None:
    config = CONFIGS["dream"]()
    assert config.network is not None
    config.network._attn_implementation = "eager"
    built = DiffusionLanguageModel(config)
    assert _implementations(built) == ("sdpa", "eager")
    _model("dream").save_pretrained(tmp_path)
    loaded = DiffusionLanguageModel.from_pretrained(
        tmp_path, attn_implementation={"network": "eager"}
    )
    assert _implementations(loaded) == ("sdpa", "eager")
    # The composed configuration's own value decides output_attentions there;
    # the network's configuration takes it under eager attention.
    with pytest.raises(ValueError, match="output_attentions"):
        loaded.config.output_attentions = True
    loaded.network.config.output_attentions = True
    assert loaded.network.config.output_attentions is True


def test_output_attentions_under_sdpa_and_under_eager(tmp_path: Path) -> None:
    _model("dream").save_pretrained(tmp_path)
    sdpa = DiffusionLanguageModel.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match="output_attentions"):
        sdpa.config.output_attentions = True
    eager = DiffusionLanguageModel.from_pretrained(
        tmp_path, attn_implementation="eager"
    )
    eager.config.output_attentions = True
    assert eager.config.output_attentions is True


def test_the_implementation_is_not_saved(tmp_path: Path) -> None:
    _model("dream").save_pretrained(tmp_path / "first")
    eager = DiffusionLanguageModel.from_pretrained(
        tmp_path / "first", attn_implementation="eager"
    )
    eager.save_pretrained(tmp_path / "second")
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path / "second")
    assert _implementations(reloaded) == ("sdpa", "sdpa")
