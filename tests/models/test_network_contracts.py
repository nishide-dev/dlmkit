"""The contracts of transformers' ``PreTrainedModel`` that every network, the
embedding table and the publisher-named models keep: the attention
implementation it declares, the names ``save_pretrained`` writes and its
arguments, and the refusal to resize the vocabulary."""

import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import PreTrainedConfig, PreTrainedModel
from transformers.models.ministral3.modeling_ministral3 import Ministral3PreTrainedModel
from transformers.models.qwen2.modeling_qwen2 import Qwen2PreTrainedModel

from dlmkit.models import (
    DDiTConfig,
    DiffusionPreTrainedModel,
    EmbeddingRepresentationConfig,
    TransformerConfig,
)
from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaWrapper
from tests.models import small_models
from tests.support.bits import assert_same_bits

VOCAB = 64
SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}


def _ddit(**options: Any) -> DDiTConfig:
    return DDiTConfig(cond_dim=16, dropout=0.0, **SIZES, **options)


# The models whose attention is a call of
# torch.nn.functional.scaled_dot_product_attention in DLMKit's own code, the
# models that hold an embedding table and one of these networks among them.
SDPA_NETWORKS: dict[str, Callable[[], PreTrainedConfig]] = {
    "ddit": lambda: _ddit(vocab_size=VOCAB),
    "transformer": lambda: TransformerConfig(vocab_size=VOCAB, **SIZES),
    **{
        name: partial(small_models.config, name)
        for name in small_models.NAMES
        if name not in ("dream", "nemotron", "sigma")
    },
}

# Every model with weights that DLMKit defines.
MODELS: dict[str, Callable[[], PreTrainedConfig]] = {
    **SDPA_NETWORKS,
    "ddit_continuous": lambda: _ddit(embedding_dim=8, time_conditioning=True),
    "transformer_continuous": lambda: TransformerConfig(embedding_dim=8, **SIZES),
    "embedding_representation": lambda: EmbeddingRepresentationConfig(
        vocab_size=VOCAB, embedding_dim=8
    ),
    **{name: partial(small_models.config, name) for name in small_models.NAMES},
}


def _build(config: PreTrainedConfig, **options: Any) -> PreTrainedModel:
    torch.manual_seed(0)
    return small_models.class_of(config)._from_config(config, **options)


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
        type(network).from_pretrained(tmp_path, attn_implementation=implementation)


@pytest.mark.parametrize("name", ["gaussian", "embedding_flow"])
def test_an_embedding_model_asked_for_sdpa_is_the_default_one(
    name: str, tmp_path: Path
) -> None:
    """transformers asks the embedding table, which has no attention, for the
    implementation too: asking for ``"sdpa"``, at loading or later, succeeds
    and changes no bit of what the network and the table compute."""
    built = _build(SDPA_NETWORKS[name]())
    built.save_pretrained(tmp_path)
    default = type(built).from_pretrained(tmp_path).eval()
    requested = type(built).from_pretrained(tmp_path, attn_implementation="sdpa").eval()

    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(default.representation.vocab_size, (2, 6), generator=generator)
    noise = torch.randn(2, 6, default.embedding_dim, generator=generator)
    t = torch.tensor([0.25, 0.75])

    @torch.no_grad()
    def outputs(model: Any) -> dict[str, Tensor]:
        x = model.representation.encode(ids.clone())
        return {
            "embeddings": x,
            "network": model(latents=x + noise, timestep=t.clone()).logits,
            "rounding logits": model.representation.decode_logits(x),
        }

    expected = outputs(default)
    for what, found in outputs(requested).items():
        assert_same_bits(found, expected[what], what)
    default.set_attn_implementation("sdpa")
    for what, found in outputs(default).items():
        assert_same_bits(found, expected[what], what)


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
# transformers' attention interface (FLUNG's) cannot, and transformers
# logs that and changes nothing before the network's refusal is reached.
SETTER_LOGS = ["flung"]
SETTER_REFUSES = sorted(set(SDPA_NETWORKS) - set(SETTER_LOGS))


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
def test_saving_after_a_key_mapping_writes_the_checkpoints_names_by_default(
    name: str, tmp_path: Path
) -> None:
    """transformers' own rule: a model loaded with ``key_mapping`` is saved
    under the names of the checkpoint it was read from, and under its own with
    ``save_original_format=False``. The tensors are the same."""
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
    again = load_file(tmp_path / "again" / "model.safetensors")
    assert set(again) == {f"published.{key}" for key in own}
    loaded.save_pretrained(tmp_path / "chosen", save_original_format=False)
    chosen = load_file(tmp_path / "chosen" / "model.safetensors")
    assert set(chosen) == set(own)
    for key, value in own.items():
        assert torch.equal(again[f"published.{key}"], value), key
        assert torch.equal(chosen[key], value), key


# Every model DLMKit writes; the ports keep transformers' resizing.
REFUSES_RESIZING = sorted(set(MODELS) - {"llada", "dream", "nemotron"})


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


def test_only_a_token_network_has_an_output_embedding() -> None:
    network = _build(_ddit(vocab_size=VOCAB))
    assert network.get_output_embeddings() is network.get_submodule("head")
    assert _build(_ddit(embedding_dim=8)).get_output_embeddings() is None


@pytest.mark.parametrize(
    ("network", "family"),
    [
        (small_models.model_class("llada"), PreTrainedModel),
        (small_models.model_class("dream"), Qwen2PreTrainedModel),
        (small_models.model_class("nemotron"), Ministral3PreTrainedModel),
    ],
)
def test_a_port_is_a_diffusion_network_with_its_familys_initialisation(
    network: type[PreTrainedModel], family: type[PreTrainedModel]
) -> None:
    assert issubclass(network, DiffusionPreTrainedModel)
    assert issubclass(network, family)
    assert network._init_weights is family._init_weights


def test_the_default_state_inputs_cannot_be_changed() -> None:
    """The base's default is shared by every network that does not declare
    its own (the ports among them), so it is read-only."""
    for network in (
        DiffusionPreTrainedModel,
        *map(small_models.model_class, ("llada", "dream", "nemotron", "sigma")),
        DiffusionGemmaWrapper,
    ):
        assert network.state_inputs == {}
        with pytest.raises(TypeError):
            network.state_inputs["field"] = "argument"  # ty: ignore[invalid-assignment] - the write the test expects to fail
    assert DiffusionPreTrainedModel.state_inputs == {}
