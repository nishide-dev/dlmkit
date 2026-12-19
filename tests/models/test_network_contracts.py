"""The contracts of transformers' ``PreTrainedModel`` that every network and
representation keeps: the attention implementation it declares, the names
``save_pretrained`` writes, and resizing the vocabulary."""

import logging
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, PreTrainedConfig, PreTrainedModel

from dlmkit.models import (
    DDiTConfig,
    DiffusionLanguageModel,
    ELFConfig,
    ELFRepresentationConfig,
    EmbeddingRepresentationConfig,
    LLaDAConfig,
    TransformerConfig,
    mdlm_config,
)
from dlmkit.models._layers import TokenEmbedding, ZeroLinear
from tests.support.golden_models import TINY_T5

VOCAB = 64
SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}


def _ddit(**options: Any) -> DDiTConfig:
    return DDiTConfig(cond_dim=16, dropout=0.0, **SIZES, **options)


def _elf() -> ELFConfig:
    return ELFConfig(
        embedding_dim=8, max_position_embeddings=16, bottleneck_dim=4, **SIZES
    )


def _llada() -> LLaDAConfig:
    return LLaDAConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        mask_token_id=VOCAB - 1,
    )


# The networks whose attention is a call of
# torch.nn.functional.scaled_dot_product_attention in DLMKit's own code.
SDPA_NETWORKS: dict[str, Callable[[], PreTrainedConfig]] = {
    "ddit": lambda: _ddit(vocab_size=VOCAB),
    "transformer": lambda: TransformerConfig(vocab_size=VOCAB, **SIZES),
    "elf": _elf,
    "llada": _llada,
}

# Every model with weights that DLMKit defines, except the composed one.
MODELS: dict[str, Callable[[], PreTrainedConfig]] = {
    **SDPA_NETWORKS,
    "ddit_continuous": lambda: _ddit(embedding_dim=8, time_conditioning=True),
    "transformer_continuous": lambda: TransformerConfig(embedding_dim=8, **SIZES),
    "embedding_representation": lambda: EmbeddingRepresentationConfig(
        vocab_size=VOCAB, embedding_dim=8
    ),
    "elf_representation": lambda: ELFRepresentationConfig(
        encoder=TINY_T5, vocab_size=60, allow_random_encoder=True
    ),
}


def _build(config: PreTrainedConfig, **options: Any) -> PreTrainedModel:
    torch.manual_seed(0)
    return AutoModel.from_config(config, **options)


@pytest.mark.parametrize("name", sorted(SDPA_NETWORKS))
def test_a_network_calling_sdpa_declares_it(name: str) -> None:
    network = _build(SDPA_NETWORKS[name]())
    assert network.config._attn_implementation == "sdpa"
    requested = _build(SDPA_NETWORKS[name](), attn_implementation="sdpa")
    assert requested.config._attn_implementation == "sdpa"


@pytest.mark.parametrize("implementation", ["eager", "flex_attention"])
@pytest.mark.parametrize("name", sorted(SDPA_NETWORKS))
def test_a_network_calling_sdpa_refuses_another_implementation(
    name: str, implementation: str
) -> None:
    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        _build(SDPA_NETWORKS[name](), attn_implementation=implementation)


@pytest.mark.parametrize("implementation", ["eager", "flex_attention"])
@pytest.mark.parametrize("name", sorted(SDPA_NETWORKS))
def test_loading_a_network_calling_sdpa_refuses_another_implementation(
    name: str, implementation: str, tmp_path: Path
) -> None:
    network = _build(SDPA_NETWORKS[name]())
    network.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        AutoModel.from_pretrained(tmp_path, attn_implementation=implementation)


@contextmanager
def _transformers_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> Generator[list[logging.LogRecord]]:
    """The warnings transformers logs inside the block. transformers logs to
    its own handler and does not propagate to the root logger, where caplog
    listens: within the block, its records go to caplog only."""
    root = logging.getLogger("transformers")
    records: list[logging.LogRecord] = []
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


# The setter's path depends on transformers' own check of whether a model can
# change its implementation: a module that defines an attention class without
# transformers' attention interface (LLaDA's and ELF's) cannot, and transformers
# logs that and changes nothing before the network's refusal is reached.
SETTER_REFUSES = ["ddit", "transformer"]
SETTER_LOGS = ["elf", "llada"]


def test_every_network_calling_sdpa_has_a_setter_path() -> None:
    assert sorted(SETTER_REFUSES + SETTER_LOGS) == sorted(SDPA_NETWORKS)


@pytest.mark.parametrize("implementation", ["eager", "flex_attention"])
@pytest.mark.parametrize("name", SETTER_REFUSES)
def test_setting_another_implementation_is_refused(
    name: str, implementation: str
) -> None:
    network = _build(SDPA_NETWORKS[name]())
    assert type(network)._can_set_attn_implementation()
    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        network.set_attn_implementation(implementation)
    assert network.config._attn_implementation == "sdpa"


@pytest.mark.parametrize("implementation", ["eager", "flex_attention"])
@pytest.mark.parametrize("name", SETTER_LOGS)
def test_setting_another_implementation_is_logged_and_not_recorded(
    name: str,
    implementation: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network = _build(SDPA_NETWORKS[name]())
    assert not type(network)._can_set_attn_implementation()
    with _transformers_warnings(caplog, monkeypatch) as records:
        network.set_attn_implementation(implementation)
    assert [
        "does not support setting its attention implementation" in r.getMessage()
        for r in records
    ] == [True]
    assert network.config._attn_implementation == "sdpa"


@pytest.mark.parametrize("name", sorted(MODELS))
def test_save_pretrained_takes_transformers_positional_arguments(
    name: str, tmp_path: Path
) -> None:
    model = _build(MODELS[name]())
    # transformers' order: save_directory, is_main_process, state_dict,
    # push_to_hub, max_shard_size, variant, token, save_peft_format,
    # save_original_format, distributed_checkpoint.
    model.save_pretrained(
        tmp_path, True, None, False, "50GB", None, None, True, True, False
    )
    loaded = type(model).from_pretrained(tmp_path)
    assert set(loaded.state_dict()) == set(model.state_dict())


@pytest.mark.parametrize("name", sorted(MODELS))
def test_saving_after_a_key_mapping_writes_the_models_own_names(
    name: str, tmp_path: Path
) -> None:
    model = _build(MODELS[name]())
    model.save_pretrained(tmp_path / "own")
    own = load_file(tmp_path / "own" / "model.safetensors")
    renamed = tmp_path / "renamed"
    model.save_pretrained(renamed)
    save_file(
        {f"published.{key}": value for key, value in own.items()},
        renamed / "model.safetensors",
        metadata={"format": "pt"},
    )
    loaded = type(model).from_pretrained(renamed, key_mapping={r"^published\.": ""})
    loaded.save_pretrained(tmp_path / "again")
    assert set(load_file(tmp_path / "again" / "model.safetensors")) == set(own)


RESIZABLE: dict[str, Callable[[], PreTrainedConfig]] = {
    "ddit": lambda: _ddit(vocab_size=VOCAB),
    "transformer": lambda: TransformerConfig(vocab_size=VOCAB, **SIZES),
}
NEW_VOCAB = VOCAB + 8
# (new_num_tokens, pad_to_multiple_of, the resulting size): growing, the same
# size, shrinking, and growing to a multiple.
RESIZES = [
    (NEW_VOCAB, None, NEW_VOCAB),
    (VOCAB, None, VOCAB),
    (VOCAB - 8, None, VOCAB - 8),
    (VOCAB + 1, 16, 80),
]
# Tokens every resized vocabulary holds.
KEPT = VOCAB - 8


def _logits(network: PreTrainedModel) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, KEPT, (2, 6), generator=generator)
    with torch.no_grad():
        return network(input_ids=tokens, timestep=torch.tensor([0.3, 0.7])).logits


def _trained(config: PreTrainedConfig) -> PreTrainedModel:
    """A network whose output layer is not zero (as it is when fresh), so
    that the logits of the original tokens say something."""
    network = _build(config).eval()
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for parameter in network.get_output_embeddings().parameters():
            parameter.normal_(generator=generator)
    return network


@pytest.mark.parametrize(("size", "multiple", "result"), RESIZES)
@pytest.mark.parametrize("name", sorted(RESIZABLE))
def test_resizing_a_token_network_resizes_both_ends_and_the_configuration(
    name: str, size: int, multiple: int | None, result: int
) -> None:
    network = _trained(RESIZABLE[name]())
    before = _logits(network)
    embedding = network.resize_token_embeddings(size, pad_to_multiple_of=multiple)
    assert embedding is network.get_input_embeddings()
    assert embedding.weight.shape == (result, 32)
    head = network.get_output_embeddings()
    assert head.weight.shape == (result, 32)
    assert head.bias.shape == (result,)
    assert network.config.vocab_size == result
    assert network.vocab_size == result
    after = _logits(network)
    assert after.shape[-1] == result
    kept = min(result, VOCAB)
    torch.testing.assert_close(after[..., :kept], before[..., :kept], rtol=0, atol=0)


def _assert_rules(network: PreTrainedModel, size: int) -> None:
    """The ends are DLMKit's layers, and resetting them, by their own method
    or through the network's ``_init_weights``, applies their rules."""
    embedding = network.get_input_embeddings()
    head = network.get_output_embeddings()
    assert type(embedding) is TokenEmbedding
    assert type(head) is ZeroLinear
    bound = 1 / math.sqrt(32)
    for reset in (lambda m: m.reset_parameters(), network._init_weights):
        with torch.no_grad():
            embedding.weight.fill_(5.0)
            for parameter in head.parameters():
                parameter.fill_(5.0)
        reset(embedding)
        reset(head)
        assert embedding.weight.shape == (size, 32)
        assert bool((embedding.weight.abs() <= bound).all())
        assert bool((head.weight == 0).all()) and bool((head.bias == 0).all())


@pytest.mark.parametrize("mean_resizing", [True, False])
@pytest.mark.parametrize(("size", "multiple", "result"), RESIZES)
@pytest.mark.parametrize("name", sorted(RESIZABLE))
def test_resizing_keeps_the_layers_and_their_rules(
    name: str, size: int, multiple: int | None, result: int, mean_resizing: bool
) -> None:
    network = _trained(RESIZABLE[name]())
    _assert_rules(_trained(RESIZABLE[name]()), VOCAB)
    network.resize_token_embeddings(
        size, pad_to_multiple_of=multiple, mean_resizing=mean_resizing
    )
    assert network.get_output_embeddings() is network.get_submodule("head")
    _assert_rules(network, result)


@pytest.mark.parametrize("name", sorted(RESIZABLE))
def test_a_resized_network_and_its_reloaded_copy_have_the_same_layers(
    name: str, tmp_path: Path
) -> None:
    network = _trained(RESIZABLE[name]())
    network.resize_token_embeddings(NEW_VOCAB)
    network.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path)
    for end in ("get_input_embeddings", "get_output_embeddings"):
        assert type(getattr(loaded, end)()) is type(getattr(network, end)())
    assert type(loaded.get_output_embeddings()) is ZeroLinear


def test_a_resized_head_keeps_its_parameters_trainable() -> None:
    network = _trained(RESIZABLE["ddit"]())
    network.resize_token_embeddings(NEW_VOCAB)
    head = network.get_output_embeddings()
    assert all(parameter.requires_grad for parameter in head.parameters())
    assert {name for name, _ in network.named_parameters()} >= {
        "head.weight",
        "head.bias",
        "embedding.weight",
    }


@pytest.mark.parametrize("name", sorted(RESIZABLE))
def test_rows_added_without_mean_resizing_follow_the_layers_rules(name: str) -> None:
    network = _trained(RESIZABLE[name]())
    network.resize_token_embeddings(NEW_VOCAB, mean_resizing=False)
    embedding = network.get_input_embeddings()
    assert isinstance(embedding, nn.Embedding)
    added = embedding.weight.detach()[VOCAB:]
    bound = 1 / math.sqrt(32)
    assert bool((added.abs() <= bound).all())
    # The rule's standard deviation is bound / sqrt(3); a quarter of the bound
    # is far below it for the 8 x 32 values drawn (and far above the spread
    # of rows drawn around the mean of the existing ones).
    assert float(added.std()) > bound / 4
    head = network.get_output_embeddings()
    assert bool((head.weight[VOCAB:] == 0).all())
    assert bool((head.bias[VOCAB:] == 0).all())


@pytest.mark.parametrize("name", sorted(RESIZABLE))
def test_a_resized_network_saves_and_reads_back(name: str, tmp_path: Path) -> None:
    network = _trained(RESIZABLE[name]())
    network.resize_token_embeddings(NEW_VOCAB)
    network.save_pretrained(tmp_path)
    loaded, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    torch.testing.assert_close(_logits(loaded.eval()), _logits(network), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("ddit_continuous", "continuous states"),
        ("transformer_continuous", "continuous states"),
        ("elf", "continuous states"),
        ("embedding_representation", "process"),
        ("elf_representation", "encoder"),
    ],
)
def test_resizing_a_model_without_a_token_vocabulary_end_to_end_is_refused(
    name: str, reason: str
) -> None:
    model = _build(MODELS[name]())
    with pytest.raises(NotImplementedError, match=reason):
        model.resize_token_embeddings(NEW_VOCAB)


def test_only_a_token_network_has_an_output_embedding() -> None:
    assert _build(_ddit(vocab_size=VOCAB)).get_output_embeddings() is not None
    assert _build(_ddit(embedding_dim=8)).get_output_embeddings() is None


def test_the_ends_refuse_a_layer_of_another_kind() -> None:
    network = _build(_ddit(vocab_size=VOCAB))
    with pytest.raises(TypeError, match=r"ZeroLinear or an nn\.Linear"):
        network.set_output_embeddings(nn.Identity())
    with pytest.raises(TypeError, match=r"TokenEmbedding or an nn\.Embedding"):
        network.set_input_embeddings(nn.Linear(32, VOCAB))


def test_the_composed_model_takes_transformers_positional_arguments(
    tmp_path: Path,
) -> None:
    model = DiffusionLanguageModel(
        mdlm_config(vocab_size=VOCAB, mask_token_id=VOCAB - 1, cond_dim=16, **SIZES)
    )
    model.save_pretrained(
        tmp_path, True, None, False, "50GB", None, None, True, True, False
    )
    loaded = DiffusionLanguageModel.from_pretrained(tmp_path)
    assert set(loaded.state_dict()) == set(model.state_dict())
