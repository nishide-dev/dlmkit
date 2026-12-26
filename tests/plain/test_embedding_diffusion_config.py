"""The configuration of the plain model that holds an embedding table and a
network over continuous states: what it takes, what it refuses, when, and
what a save keeps."""

import json
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoConfig, PreTrainedConfig

from dlmkit.models import (
    DDiTConfig,
    EmbeddingRepresentationConfig,
    TransformerConfig,
)
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.ddit._plain_configuration import MDLMConfig
from dlmkit.models.embedding._plain_configuration import EmbeddingDiffusionConfig
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel

pytestmark = pytest.mark.filterwarnings("error")

WIDTH, VOCAB = 8, 32


def transformer(**fields: Any) -> TransformerConfig:
    given: dict[str, Any] = {
        "embedding_dim": WIDTH,
        "hidden_size": 16,
        "num_layers": 1,
        "num_heads": 2,
    }
    return TransformerConfig(**given | fields)


def ddit(**fields: Any) -> DDiTConfig:
    given: dict[str, Any] = {
        "embedding_dim": WIDTH,
        "hidden_size": 16,
        "num_layers": 1,
        "num_heads": 2,
        "cond_dim": 8,
        "dropout": 0.0,
        "time_conditioning": True,
    }
    return DDiTConfig(**given | fields)


def table(**fields: Any) -> EmbeddingRepresentationConfig:
    given: dict[str, Any] = {"vocab_size": VOCAB, "embedding_dim": WIDTH}
    return EmbeddingRepresentationConfig(**given | fields)


def _comparable(config: PreTrainedConfig) -> dict[str, Any]:
    return {**config.to_dict(), "_name_or_path": None}


# --- taken -------------------------------------------------------------------------


@pytest.mark.parametrize("network", [transformer, ddit])
def test_the_nested_configurations_are_taken_as_objects_or_dicts(
    tmp_path: Path, network: Any
) -> None:
    built = EmbeddingDiffusionConfig(network=network(), representation=table())
    from_dicts = EmbeddingDiffusionConfig(
        network=network().to_dict(), representation=table().to_dict()
    )
    assert type(from_dicts.network) is type(network())
    assert type(from_dicts.representation) is EmbeddingRepresentationConfig
    assert _comparable(from_dicts) == _comparable(built)
    built.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_type"] == "dlmkit_embedding_diffusion"
    assert saved["network"]["model_type"] == network().model_type
    assert saved["representation"]["model_type"] == "dlmkit_embedding_representation"
    again = EmbeddingDiffusionConfig.from_pretrained(tmp_path)
    assert _comparable(again) == _comparable(built)


def test_the_configuration_built_without_arguments_holds_nothing() -> None:
    # transformers builds one to compare a configuration with its defaults.
    config = EmbeddingDiffusionConfig()
    assert config.network is None and config.representation is None
    for missing, given in (
        ("network", {"representation": table()}),
        ("representation", {"network": transformer()}),
    ):
        with pytest.raises(ValueError, match=f"has no {missing}"):
            EmbeddingDiffusionModel(EmbeddingDiffusionConfig(**given))


def test_the_field_that_trainer_writes_is_kept_and_read_back(tmp_path: Path) -> None:
    config = EmbeddingDiffusionConfig(network=transformer(), representation=table())
    config.use_cache = False
    model = EmbeddingDiffusionModel(config)
    model.save_pretrained(tmp_path)
    again = EmbeddingDiffusionModel.from_pretrained(tmp_path)
    assert again.config.use_cache is False


def test_the_configuration_is_registered_only_when_called(
    tmp_path: Path, plain_auto: Any
) -> None:
    EmbeddingDiffusionConfig(
        network=transformer(), representation=table()
    ).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="dlmkit_embedding_diffusion"):
        AutoConfig.from_pretrained(tmp_path)
    plain_auto(register_plain_models)
    assert type(AutoConfig.from_pretrained(tmp_path)) is EmbeddingDiffusionConfig


# --- refused -----------------------------------------------------------------------

REFUSED: list[tuple[str, dict[str, Any], type[Exception], str]] = [
    ("unknown", {"new_option": 1}, ValueError, "does not take new_option"),
    (
        "tied",
        {"tie_word_embeddings": True},
        ValueError,
        "tie_word_embeddings is not supported",
    ),
    (
        "tokens",
        {"network": TransformerConfig(VOCAB, hidden_size=16, num_heads=2)},
        ValueError,
        "the network must read continuous states",
    ),
    (
        "another_network",
        {"network": MDLMConfig(vocab_size=VOCAB, hidden_dim=16, n_heads=2)},
        ValueError,
        "the network must be a TransformerConfig or a DDiTConfig, got MDLMConfig",
    ),
    (
        "another_network_dict",
        {"network": {"model_type": "mdlm"}},
        ValueError,
        r"model_type 'mdlm'; it must be one of \['dlmkit_ddit', 'dlmkit_transformer'\]",
    ),
    (
        "another_representation",
        {"representation": transformer()},
        ValueError,
        "the representation must be a EmbeddingRepresentationConfig, got "
        "TransformerConfig",
    ),
    (
        "nested_type",
        {"network": 3},
        TypeError,
        "network must be a configuration or its dict, got int",
    ),
    (
        "unknown_network_field",
        {"network": {**transformer().to_dict(), "new_option": 1}},
        ValueError,
        r"the network configuration \(TransformerConfig\) does not define new_option",
    ),
    (
        "unknown_representation_field",
        {"representation": table(new_option=1)},
        ValueError,
        r"the representation configuration \(EmbeddingRepresentationConfig\) does "
        "not define new_option",
    ),
    (
        "width",
        {"representation": table(embedding_dim=4)},
        ValueError,
        "the network has embedding_dim 8 but the representation has embedding_dim 4",
    ),
    (
        "logits",
        {"network": ddit(vocab_size=VOCAB + 1, output="logits")},
        ValueError,
        "the network returns logits over vocab_size 33 but the representation "
        "has vocab_size 32",
    ),
]
REFUSED_IDS = [name for name, *_ in REFUSED]


def _fields(change: dict[str, Any]) -> dict[str, Any]:
    return {"network": transformer(), "representation": table(), **change}


@pytest.mark.parametrize(("name", "change", "error", "match"), REFUSED, ids=REFUSED_IDS)
def test_a_value_the_model_does_not_implement_is_refused(
    name: str, change: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        EmbeddingDiffusionConfig(**_fields(change))


# The refusals that a configuration changed after it was built can reach
# (an attribute holds whatever is set).
CHANGED = {
    "unknown": ("new_option", 1),
    "tied": ("tie_word_embeddings", True),
    "tokens": ("network", TransformerConfig(VOCAB, hidden_size=16, num_heads=2)),
    "another_network": (
        "network",
        MDLMConfig(vocab_size=VOCAB, hidden_dim=16, n_heads=2),
    ),
    "another_representation": ("representation", transformer()),
    "width": ("representation", table(embedding_dim=4)),
    "logits": ("network", ddit(vocab_size=VOCAB + 1, output="logits")),
}


@pytest.mark.parametrize("name", list(CHANGED))
def test_a_configuration_changed_after_it_was_built_builds_no_model(
    name: str,
) -> None:
    _, _, _, match = REFUSED[REFUSED_IDS.index(name)]
    config = EmbeddingDiffusionConfig(network=transformer(), representation=table())
    field, value = CHANGED[name]
    setattr(config, field, value)
    with pytest.raises(ValueError, match=match):
        EmbeddingDiffusionModel(config)


def test_a_nested_field_added_after_the_configuration_was_built_builds_no_model() -> (
    None
):
    config = EmbeddingDiffusionConfig(network=transformer(), representation=table())
    assert config.network is not None
    config.network.new_option = 1
    with pytest.raises(ValueError, match="does not define new_option"):
        EmbeddingDiffusionModel(config)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"tie_word_embeddings": True}, "tie_word_embeddings is not supported"),
        (
            {"network": TransformerConfig(VOCAB, hidden_size=16, num_heads=2)},
            "the network must read continuous states",
        ),
        ({"representation": table(embedding_dim=4)}, "embedding_dim 4"),
    ],
    ids=["tied", "tokens", "width"],
)
def test_an_override_of_a_configuration_read_alone_is_refused_by_the_model(
    tmp_path: Path, plain_auto: Any, override: dict[str, Any], match: str
) -> None:
    """transformers sets the keyword arguments of a configuration's
    ``from_pretrained`` as attributes after the configuration was built and
    checked: it returns one with the refused value, and no model is built
    from it, nor read with it, nor is its save read back."""
    plain_auto(register_plain_models)
    EmbeddingDiffusionModel(
        EmbeddingDiffusionConfig(network=transformer(), representation=table())
    ).save_pretrained(tmp_path)
    ((field, value),) = override.items()
    for entry in (EmbeddingDiffusionConfig, AutoConfig):
        config = entry.from_pretrained(tmp_path, **override)
        assert getattr(config, field) is value
        with pytest.raises(ValueError, match=match):
            EmbeddingDiffusionModel(config)
        with pytest.raises(ValueError, match=match):
            EmbeddingDiffusionModel.from_pretrained(tmp_path, config=config)
    with pytest.raises(ValueError, match=match):
        EmbeddingDiffusionModel.from_pretrained(tmp_path, **override)
    config.save_pretrained(tmp_path / "saved")
    with pytest.raises(ValueError, match=match):
        EmbeddingDiffusionConfig.from_pretrained(tmp_path / "saved")


def test_an_unknown_override_is_dropped_from_a_configuration_read_alone(
    tmp_path: Path,
) -> None:
    """transformers leaves out a keyword argument that names no attribute:
    the configuration is the file's. The model's ``from_pretrained`` refuses
    the argument."""
    EmbeddingDiffusionModel(
        EmbeddingDiffusionConfig(network=transformer(), representation=table())
    ).save_pretrained(tmp_path)
    config = EmbeddingDiffusionConfig.from_pretrained(tmp_path, new_option=1)
    assert not hasattr(config, "new_option")
    assert (
        config.to_dict() == EmbeddingDiffusionConfig.from_pretrained(tmp_path).to_dict()
    )
    with pytest.raises(TypeError, match="new_option"):
        EmbeddingDiffusionModel.from_pretrained(tmp_path, new_option=1)
