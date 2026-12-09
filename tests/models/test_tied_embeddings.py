"""Tied input and output embeddings (``tie_word_embeddings``).

The ports (Dream, LLaDA, Nemotron-Labs-Diffusion) hold an embedding
``model.embed_tokens`` and an output layer ``lm_head`` of the same shape, and
tie them as transformers' causal language models do when the configuration
asks for it. The other networks have no output layer that can share the
embedding, and their configurations refuse the flag.
"""

import json
import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import PreTrainedConfig, PreTrainedModel

from dlmkit.models import (
    DDiTConfig,
    DiffusionLanguageModel,
    DreamConfig,
    DreamModel,
    ELFConfig,
    ELFRepresentationConfig,
    EmbeddingRepresentationConfig,
    LLaDAConfig,
    LLaDAModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
    TransformerConfig,
    mdlm_config,
)

VOCAB = 64
MASK = 63
_SIZES: dict[str, Any] = {
    "vocab_size": VOCAB,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "mask_token_id": MASK,
    "pad_token_id": None,
    "bos_token_id": None,
    "eos_token_id": None,
}

# YaRN with the published factor (16) over the tiny table, so that the
# rotary settings agree with max_position_embeddings (transformers warns when
# they do not).
_NEMOTRON_ROPE: dict[str, Any] = {
    "rope_type": "yarn",
    "rope_theta": 1_000_000.0,
    "factor": 16.0,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1,
    "original_max_position_embeddings": _SIZES["max_position_embeddings"] // 16,
}

PORTS: dict[str, tuple[type[PreTrainedModel], Callable[..., PreTrainedConfig]]] = {
    "dream": (DreamModel, lambda **o: DreamConfig(**_SIZES, **o)),
    "llada": (LLaDAModel, lambda **o: LLaDAConfig(**_SIZES, **o)),
    "nemotron_diffusion": (
        NemotronDiffusionModel,
        lambda **o: NemotronDiffusionConfig(
            **_SIZES, head_dim=8, rope_parameters=dict(_NEMOTRON_ROPE), **o
        ),
    ),
}


def _port(name: str, seed: int = 0, **options: Any) -> Any:
    model_class, config = PORTS[name]
    torch.manual_seed(seed)
    return model_class(config(**options)).eval()


def _tokens(batch: int = 2, length: int = 12) -> Tensor:
    return torch.randint(
        0, MASK, (batch, length), generator=torch.Generator().manual_seed(0)
    )


def _logits(network: Any, tokens: Tensor) -> Tensor:
    with torch.no_grad():
        return network(input_ids=tokens).logits


# What transformers logs when a configuration asks for tying but the
# checkpoint holds both tensors with different values.
_NOT_TIED = "both are present in the checkpoints with different values"


@contextmanager
def _transformers_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> Generator[list[logging.LogRecord]]:
    """The warnings transformers logs inside the block. transformers logs to
    its own handler on stderr and does not propagate to the root logger,
    where caplog listens: within the block, its records go to caplog only."""
    root = logging.getLogger("transformers")
    records: list[logging.LogRecord] = []
    # Restored when the block exits, also on an exception.
    with (
        monkeypatch.context() as patch,
        caplog.at_level(logging.WARNING, logger="transformers"),
    ):
        patch.setattr(root, "handlers", [])
        patch.setattr(root, "propagate", True)
        caplog.clear()
        yield records
        records.extend(
            r
            for r in caplog.records
            if r.name.startswith("transformers") and r.levelno >= logging.WARNING
        )


def _write_legacy(directory: Path, network: Any) -> None:
    """A checkpoint of an untied port under a configuration that sets
    tie_word_embeddings, as earlier versions saved it."""
    config = network.config.to_dict()
    config["tie_word_embeddings"] = True
    (directory / "config.json").write_text(json.dumps(config))
    save_file(
        {key: value.contiguous() for key, value in network.state_dict().items()},
        directory / "model.safetensors",
    )


def _is_tied(network: Any) -> bool:
    return network.lm_head.weight is network.get_input_embeddings().weight


@pytest.mark.parametrize("name", list(PORTS))
def test_a_port_is_untied_by_default(name: str) -> None:
    network = _port(name)
    assert network.config.tie_word_embeddings is False
    assert not _is_tied(network)
    assert not torch.equal(network.lm_head.weight, network.model.embed_tokens.weight)


@pytest.mark.parametrize("name", list(PORTS))
def test_a_port_ties_its_output_layer_when_configured(name: str) -> None:
    network = _port(name, tie_word_embeddings=True)
    assert _is_tied(network)
    assert network.all_tied_weights_keys == {
        "lm_head.weight": "model.embed_tokens.weight"
    }
    # One parameter, so training updates both through the same tensor.
    names = [key for key, _ in network.named_parameters()]
    assert "lm_head.weight" not in names


@pytest.mark.parametrize("name", list(PORTS))
def test_a_tied_port_saves_one_tensor_and_reads_back_tied(
    tmp_path: Path, name: str
) -> None:
    network = _port(name, tie_word_embeddings=True)
    network.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    assert "lm_head.weight" not in saved
    assert "model.embed_tokens.weight" in saved
    reloaded, info = type(network).from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert _is_tied(reloaded)
    tokens = _tokens()
    assert torch.equal(_logits(reloaded.eval(), tokens), _logits(network, tokens))


@pytest.mark.parametrize("name", list(PORTS))
def test_resizing_a_tied_port_keeps_it_tied(name: str) -> None:
    network = _port(name, tie_word_embeddings=True)
    network.resize_token_embeddings(VOCAB + 16, mean_resizing=False)
    assert _is_tied(network)
    assert network.lm_head.weight.shape == (VOCAB + 16, 32)


@pytest.mark.parametrize("name", list(PORTS))
def test_an_untied_checkpoint_saved_with_the_flag_reads_back_identically(
    tmp_path: Path,
    name: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Earlier versions accepted tie_word_embeddings=True without tying, so
    # such a checkpoint holds two different tensors under a configuration
    # that asks for tying. transformers then keeps both and logs a warning
    # rather than discarding one: the outputs stay those of the saved
    # network.
    untied = _port(name, seed=1)
    _write_legacy(tmp_path, untied)
    with _transformers_warnings(caplog, monkeypatch) as logged:
        reloaded, info = type(untied).from_pretrained(
            tmp_path, output_loading_info=True
        )
    (record,) = logged
    assert _NOT_TIED in record.getMessage()
    assert "lm_head.weight" in record.getMessage()
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert reloaded.config.tie_word_embeddings is True
    assert not _is_tied(reloaded)
    for key, value in untied.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    tokens = _tokens()
    assert torch.equal(_logits(reloaded.eval(), tokens), _logits(untied, tokens))


@pytest.mark.parametrize("name", list(PORTS))
def test_clearing_the_flag_of_an_untied_checkpoint_keeps_it_untied_on_resizing(
    tmp_path: Path,
    name: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Loading keeps the two tensors, but the configuration still asks for
    # tying, so resizing (or tie_weights) would tie them and lose the output
    # layer. Setting the flag to False first keeps them apart.
    untied = _port(name, seed=1)
    _write_legacy(tmp_path, untied)
    with _transformers_warnings(caplog, monkeypatch):
        reloaded = type(untied).from_pretrained(tmp_path).eval()
    reloaded.config.tie_word_embeddings = False
    reloaded.resize_token_embeddings(VOCAB + 16, mean_resizing=False)
    reloaded.tie_weights()
    assert not _is_tied(reloaded)
    assert torch.equal(reloaded.lm_head.weight[:VOCAB], untied.lm_head.weight)
    tokens = _tokens()
    assert torch.equal(_logits(reloaded, tokens)[..., :VOCAB], _logits(untied, tokens))


@pytest.mark.parametrize("name", list(PORTS))
def test_a_composed_model_with_a_tied_port_saves_and_reads_back(
    tmp_path: Path, name: str
) -> None:
    _, config = PORTS[name]
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        mdlm_config(network=config(tie_word_embeddings=True), mask_token_id=MASK)
    )
    assert _is_tied(model.network)
    model.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    assert "network.lm_head.weight" not in saved
    reloaded, info = DiffusionLanguageModel.from_pretrained(
        tmp_path, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert _is_tied(reloaded.network)
    batch = _tokens(batch=4)
    losses = [
        m(input_ids=batch, generator=torch.Generator().manual_seed(3)).loss
        for m in (model, reloaded)
    ]
    assert torch.equal(losses[0], losses[1])


@pytest.mark.parametrize(
    "config",
    [
        lambda **o: DDiTConfig(vocab_size=VOCAB, hidden_size=32, num_heads=4, **o),
        lambda **o: DDiTConfig(embedding_dim=8, hidden_size=32, num_heads=4, **o),
        lambda **o: TransformerConfig(
            vocab_size=VOCAB, hidden_size=32, num_heads=4, **o
        ),
        lambda **o: ELFConfig(**o),
        lambda **o: ELFRepresentationConfig(**o),
        lambda **o: EmbeddingRepresentationConfig(**o),
    ],
    ids=[
        "ddit",
        "ddit-continuous",
        "transformer",
        "elf",
        "elf-representation",
        "embedding",
    ],
)
def test_a_network_without_a_tieable_output_layer_refuses_the_flag(
    config: Callable[..., PreTrainedConfig],
) -> None:
    assert config().tie_word_embeddings is False
    assert config(tie_word_embeddings=False).tie_word_embeddings is False
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        config(tie_word_embeddings=True)


@pytest.mark.parametrize("name", list(PORTS))
def test_an_untied_composed_checkpoint_saved_with_the_flag_reads_back_identically(
    tmp_path: Path,
    name: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As above, for a composed model saved by an earlier version.
    _, config = PORTS[name]
    torch.manual_seed(1)
    model = DiffusionLanguageModel(mdlm_config(network=config(), mask_token_id=MASK))
    model.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    saved["network"]["tie_word_embeddings"] = True
    (tmp_path / "config.json").write_text(json.dumps(saved))
    with _transformers_warnings(caplog, monkeypatch) as logged:
        reloaded, info = DiffusionLanguageModel.from_pretrained(
            tmp_path, output_loading_info=True
        )
    (record,) = logged
    assert _NOT_TIED in record.getMessage()
    assert "network.lm_head.weight" in record.getMessage()
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert reloaded.network.config.tie_word_embeddings is True
    assert not _is_tied(reloaded.network)
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    batch = _tokens(batch=4)
    losses = [
        m(input_ids=batch, generator=torch.Generator().manual_seed(3)).loss
        for m in (model, reloaded)
    ]
    assert torch.equal(losses[0], losses[1])
    # The flag of the nested network, cleared, keeps the two apart.
    reloaded.network.config.tie_word_embeddings = False
    reloaded.tie_weights()
    assert not _is_tied(reloaded.network)
