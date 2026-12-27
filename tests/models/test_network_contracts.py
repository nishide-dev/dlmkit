"""The contracts of transformers' ``PreTrainedModel`` that every network and
representation keeps: the attention implementation it declares, the names
``save_pretrained`` writes and its arguments, and the refusal to resize the
vocabulary."""

import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, PreTrainedConfig, PreTrainedModel
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaPreTrainedModel,
)
from transformers.models.ministral3.modeling_ministral3 import Ministral3PreTrainedModel
from transformers.models.qwen2.modeling_qwen2 import Qwen2PreTrainedModel

from dlmkit.models import (
    DDiTConfig,
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    DiffusionNetwork,
    DreamModel,
    ELFConfig,
    ELFRepresentationConfig,
    EmbeddingRepresentationConfig,
    FLUNGConfig,
    LLaDAConfig,
    LLaDAModel,
    NemotronDiffusionModel,
    NemotronSigmaConfig,
    NemotronSigmaModel,
    TransformerConfig,
    llada_config,
    mdlm_config,
)
from dlmkit.registry import to_config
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
    "flung": lambda: FLUNGConfig(vocab_size=VOCAB, intermediate_size=48, **SIZES),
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
    "nemotron_sigma": lambda: NemotronSigmaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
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
SETTER_REFUSES = ["ddit", "transformer", "flung"]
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


def test_setting_the_elf_representations_implementation_is_logged_and_not_recorded(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    representation = _build(MODELS["elf_representation"]())
    assert representation.config._attn_implementation == "eager"
    with _transformers_warnings(caplog, monkeypatch) as records:
        representation.set_attn_implementation("sdpa")
    assert [
        "does not support setting its attention implementation" in r.getMessage()
        for r in records
    ] == [True]
    assert representation.config._attn_implementation == "eager"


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


# Every model DLMKit writes; the ports keep transformers' resizing.
REFUSES_RESIZING = sorted(name for name in MODELS if name != "llada")


@pytest.mark.parametrize("name", REFUSES_RESIZING)
def test_resizing_a_model_dlmkit_writes_is_refused(name: str) -> None:
    model = _build(MODELS[name]())
    before = model.config.to_dict()
    with pytest.raises(NotImplementedError, match="does not resize its vocabulary"):
        model.resize_token_embeddings(VOCAB + 8)
    assert model.config.to_dict() == before


@pytest.mark.parametrize("name", ["ddit", "transformer"])
def test_replacing_a_token_networks_output_layer_is_refused(name: str) -> None:
    network = _build(MODELS[name]())
    head = network.get_output_embeddings()
    with pytest.raises(NotImplementedError, match="does not replace its output layer"):
        network.set_output_embeddings(nn.Linear(32, VOCAB))
    assert network.get_output_embeddings() is head


def _composed_state(model: DiffusionLanguageModel) -> dict[str, Any]:
    network = model.network
    embedding = network.get_input_embeddings()
    assert isinstance(embedding, nn.Embedding)
    return {
        "input": embedding.weight.detach().clone(),
        "output": {
            name: tensor.clone()
            for name, tensor in network.get_output_embeddings().state_dict().items()
        },
        "head": network.get_output_embeddings(),
        "network": network.config.to_dict(),
        "model": model.config.to_dict(),
        "process": to_config(model.process),
    }


COMPOSED: dict[str, Callable[[], DiffusionLanguageModelConfig]] = {
    "ddit": lambda: mdlm_config(
        vocab_size=VOCAB, mask_token_id=VOCAB - 1, cond_dim=16, **SIZES
    ),
    "llada": lambda: llada_config(network=_llada()),
}


@pytest.mark.parametrize("name", sorted(COMPOSED))
def test_resizing_the_composed_model_is_refused_and_changes_nothing(
    name: str,
) -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(COMPOSED[name]())
    before = _composed_state(model)
    with pytest.raises(NotImplementedError, match="mask_token_id must change"):
        model.resize_token_embeddings(VOCAB + 8)
    after = _composed_state(model)
    assert after["head"] is before["head"]
    torch.testing.assert_close(after["input"], before["input"], rtol=0, atol=0)
    torch.testing.assert_close(after["output"], before["output"], rtol=0, atol=0)
    assert after["network"] == before["network"]
    assert after["model"] == before["model"]
    assert after["process"] == before["process"]


def test_only_a_token_network_has_an_output_embedding() -> None:
    network = _build(_ddit(vocab_size=VOCAB))
    assert network.get_output_embeddings() is network.get_submodule("head")
    assert _build(_ddit(embedding_dim=8)).get_output_embeddings() is None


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


@pytest.mark.parametrize(
    ("network", "family"),
    [
        (LLaDAModel, PreTrainedModel),
        (DreamModel, Qwen2PreTrainedModel),
        (NemotronDiffusionModel, Ministral3PreTrainedModel),
        (DiffusionGemmaModel, DiffusionGemmaPreTrainedModel),
    ],
)
def test_a_port_is_a_diffusion_network_with_its_familys_initialisation(
    network: type[PreTrainedModel], family: type[PreTrainedModel]
) -> None:
    assert issubclass(network, DiffusionNetwork)
    assert issubclass(network, family)
    assert network._init_weights is family._init_weights


def test_the_default_state_inputs_cannot_be_changed() -> None:
    """The base's default is shared by every network that does not declare
    its own (the ports among them), so it is read-only."""
    for network in (
        DiffusionNetwork,
        LLaDAModel,
        DreamModel,
        NemotronDiffusionModel,
        DiffusionGemmaModel,
        NemotronSigmaModel,
    ):
        assert network.state_inputs == {}
        with pytest.raises(TypeError):
            network.state_inputs["field"] = "argument"  # ty: ignore[invalid-assignment] - the write the test expects to fail
    assert DiffusionNetwork.state_inputs == {}
