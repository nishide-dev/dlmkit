"""Every layer is called as a module, in float32 and in bf16, so that hooks
run and adapters that wrap or replace a layer apply (the ELF network's
float32 regions, the ELF unembedding, the embedding representation)."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from dlmkit.models import (
    ELFConfig,
    ELFModel,
    ELFRepresentation,
    ELFRepresentationConfig,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
)

TINY_T5 = {
    "model_type": "t5",
    "vocab_size": 64,
    "d_model": 8,
    "d_kv": 4,
    "d_ff": 16,
    "num_layers": 1,
    "num_heads": 2,
}
ELF_LAYERS = (
    "self_cond_proj",
    "text_proj.proj1",
    "text_proj.proj2",
    "final_layer.linear",
    "decode_proj",
    "backbone.time_embedder.mlp.0",
    "backbone.time_embedder.mlp.2",
    "backbone.guidance_embedder.mlp.0",
)


def _elf(dtype: torch.dtype) -> ELFModel:
    config = ELFConfig(
        embedding_dim=8,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_position_embeddings=8,
        bottleneck_dim=4,
    )
    return ELFModel(config).to(dtype).eval()


def _elf_inputs() -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "latents": torch.randn(2, 6, 8, generator=generator),
        "timesteps": torch.tensor([0.3, 0.7]),
        "guidance_scale": torch.tensor([1.0, 2.0]),
        "decode": torch.tensor([False, True]),
    }


def _shift(module: nn.Module, args: tuple, output: Tensor) -> Tensor:
    return output + 1.0


def _fires(model: nn.Module, names: tuple[str, ...], run: Callable[[], Tensor]) -> None:
    """Each named layer is called by ``run``, and an output hook on it changes
    the result."""
    reference = run()
    for name in names:
        seen: list[str] = []
        layer = model.get_submodule(name)
        handle = layer.register_forward_hook(
            lambda *_, seen=seen, name=name: seen.append(name)
        )
        run()
        handle.remove()
        assert seen, f"{name} was not called"
        handle = layer.register_forward_hook(_shift)
        changed = run()
        handle.remove()
        assert not torch.equal(changed, reference), f"{name}'s output is not used"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_elf_network_calls_its_float32_layers(dtype: torch.dtype) -> None:
    network = _elf(dtype)
    inputs = _elf_inputs()

    def run() -> Tensor:
        with torch.no_grad():
            out = network(**inputs).logits
        assert out.dtype == torch.float32
        return out

    _fires(network, ELF_LAYERS, run)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_elf_unembedding_is_called(dtype: torch.dtype) -> None:
    config = ELFRepresentationConfig(
        encoder=TINY_T5, vocab_size=20, allow_random_encoder=True
    )
    representation = ELFRepresentation(config).to(dtype)
    y = torch.randn(2, 5, 8)
    _fires(representation, ("unembedding",), lambda: representation.unembed_logits(y))


@pytest.mark.parametrize("normalize", [True, False])
def test_embedding_representation_calls_its_embedding(normalize: bool) -> None:
    config = EmbeddingRepresentationConfig(
        vocab_size=10, embedding_dim=4, normalize=normalize
    )
    representation = EmbeddingRepresentation(config)
    ids = torch.tensor([[1, 2, 3]])
    x = torch.randn(1, 3, 4)
    with torch.no_grad():
        _fires(representation, ("embedding",), lambda: representation.encode(ids))
        _fires(representation, ("embedding",), lambda: representation.decode_logits(x))


def test_a_lora_adapter_on_these_layers_changes_the_output() -> None:
    peft: Any = pytest.importorskip("peft")
    network = _elf(torch.float32)
    inputs = _elf_inputs()
    with torch.no_grad():
        reference = network(**inputs).logits
    adapted = peft.get_peft_model(
        network,
        peft.LoraConfig(
            r=2,
            target_modules=["decode_proj", "self_cond_proj"],
            init_lora_weights=False,
        ),
    )
    with torch.no_grad():
        out = adapted(**inputs).logits
    assert not torch.equal(out, reference)


def test_the_table_is_built_where_the_input_is() -> None:
    # An offloading hook keeps the weight on the meta device until the module
    # runs and moves it in then; the ids must not follow the meta weight.
    config = EmbeddingRepresentationConfig(vocab_size=10, embedding_dim=4)
    representation = EmbeddingRepresentation(config)
    x = torch.randn(1, 3, 4)
    with torch.no_grad():
        expected = representation.decode_logits(x)
    stored = representation.embedding.weight.detach().clone()
    representation.embedding.to("meta")

    def onload(module: nn.Module, args: tuple) -> None:
        module.weight = nn.Parameter(stored.to(args[0].device))

    handle = representation.embedding.register_forward_pre_hook(onload)
    with torch.no_grad():
        assert torch.equal(representation.decode_logits(x), expected)
    handle.remove()
