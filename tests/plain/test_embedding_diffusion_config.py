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
        with pytest.raises(
            ValueError, match=f"^EmbeddingDiffusionConfig has no {missing}$"
        ):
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
    with pytest.raises(
        ValueError,
        match="model type `dlmkit_embedding_diffusion` but Transformers does not "
        "recognize",
    ):
        AutoConfig.from_pretrained(tmp_path)
    plain_auto(register_plain_models)
    assert type(AutoConfig.from_pretrained(tmp_path)) is EmbeddingDiffusionConfig


# --- refused -----------------------------------------------------------------------

REFUSED: list[tuple[str, dict[str, Any], type[Exception], str]] = [
    (
        "unknown",
        {"new_option": 1},
        ValueError,
        "^EmbeddingDiffusionConfig does not take new_option: ",
    ),
    (
        "tied",
        {"tie_word_embeddings": True},
        ValueError,
        "^tie_word_embeddings is not supported for EmbeddingDiffusionConfig: ",
    ),
    (
        "tokens",
        {"network": TransformerConfig(VOCAB, hidden_size=16, num_heads=2)},
        ValueError,
        "^the network must read continuous states: give its configuration "
        "embedding_dim$",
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
    with pytest.raises(
        ValueError,
        match=r"^the network configuration \(TransformerConfig\) does not define "
        "new_option$",
    ):
        EmbeddingDiffusionModel(config)


NETWORK_VALUE = r"^the network configuration \({}\): "
TABLE_VALUE = r"^the representation configuration \(EmbeddingRepresentationConfig\): "


def _changed(config: Any, field: str, value: object) -> Any:
    """``config`` with an attribute set after it was built."""
    setattr(config, field, value)
    return config


@pytest.mark.parametrize(
    ("child", "nested", "field", "value", "error", "match"),
    [
        (
            "network",
            transformer,
            "num_heads",
            3,
            ValueError,
            NETWORK_VALUE.format("TransformerConfig")
            + r"hidden_size \(16\) must be divisible by num_heads \(3\)$",
        ),
        (
            "network",
            transformer,
            "num_hidden_layers",
            0,
            ValueError,
            NETWORK_VALUE.format("TransformerConfig") + "num_layers must be",
        ),
        (
            "network",
            transformer,
            "tie_word_embeddings",
            True,
            ValueError,
            NETWORK_VALUE.format("TransformerConfig")
            + "tie_word_embeddings is not supported for TransformerConfig: ",
        ),
        (
            "network",
            ddit,
            "rotary_frequencies",
            "other",
            ValueError,
            NETWORK_VALUE.format("DDiTConfig") + "rotary_frequencies must be one of",
        ),
        (
            "network",
            ddit,
            "time_conditioning",
            "yes",
            TypeError,
            NETWORK_VALUE.format("DDiTConfig")
            + "time_conditioning must be a bool, got 'yes'$",
        ),
        (
            "representation",
            lambda: table(normalize=False),
            "row_norm",
            1.0,
            ValueError,
            TABLE_VALUE + "row_norm sets the norm of normalised rows; it needs "
            "normalize=True$",
        ),
        (
            "representation",
            table,
            "row_norm",
            -1.0,
            ValueError,
            TABLE_VALUE + "row_norm must be positive and finite, got -1.0$",
        ),
        (
            "representation",
            table,
            "normalize",
            1,
            TypeError,
            TABLE_VALUE + "normalize must be a bool, got 1$",
        ),
    ],
)
def test_a_nested_value_changed_after_it_was_built_is_refused_as_when_building(
    child: str,
    nested: Any,
    field: str,
    value: object,
    error: type[Exception],
    match: str,
) -> None:
    """With the nested configuration's own message: by the model, for a value
    set on the configuration it is built from; and by the configuration, for
    a nested one changed before it is given."""
    config = EmbeddingDiffusionConfig(**_fields({child: nested()}))
    _changed(getattr(config, child), field, value)
    with pytest.raises(error, match=match):
        EmbeddingDiffusionModel(config)
    with pytest.raises(error, match=match):
        EmbeddingDiffusionConfig(**_fields({child: _changed(nested(), field, value)}))


def test_a_nested_value_set_later_is_read_as_the_nested_constructor_reads_it() -> None:
    """Values that a nested constructor takes and stores in another form."""
    config = EmbeddingDiffusionConfig(network=transformer(), representation=table())
    assert config.network is not None and config.representation is not None
    config.network.output = None
    config.network.vocab_size = 7
    config.representation.row_norm = 2
    model = EmbeddingDiffusionModel(config)
    assert model.config.network is not None and model.config.representation is not None
    assert model.config.network.output == "state"
    assert model.config.network.vocab_size is None
    row_norm = model.config.representation.row_norm
    assert type(row_norm) is float and row_norm == 2.0


@pytest.mark.parametrize(
    ("override", "match"),
    [
        (
            {"network": {"num_heads": 3}},
            r"^hidden_size \(16\) must be divisible by num_heads \(3\)$",
        ),
        (
            {"representation": {"normalize": False, "row_norm": 1.0}},
            "^row_norm sets the norm of normalised rows; it needs normalize=True$",
        ),
    ],
    ids=["network", "representation"],
)
def test_an_override_with_the_dict_of_a_child_is_refused_by_the_child(
    tmp_path: Path, override: dict[str, Any], match: str
) -> None:
    """transformers builds the child again with the dict's values, so its
    constructor refuses them, for the configuration read alone too."""
    EmbeddingDiffusionModel(
        EmbeddingDiffusionConfig(network=transformer(), representation=table())
    ).save_pretrained(tmp_path)
    for entry in (EmbeddingDiffusionConfig, EmbeddingDiffusionModel):
        with pytest.raises(ValueError, match=match):
            entry.from_pretrained(tmp_path, **override)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        (
            {"tie_word_embeddings": True},
            "^tie_word_embeddings is not supported for EmbeddingDiffusionConfig: ",
        ),
        (
            {"network": TransformerConfig(VOCAB, hidden_size=16, num_heads=2)},
            "^the network must read continuous states: give its configuration "
            "embedding_dim$",
        ),
        (
            {"representation": table(embedding_dim=4)},
            "^the network has embedding_dim 8 but the representation has "
            "embedding_dim 4; they must be equal$",
        ),
        (
            {"network": _changed(ddit(), "rotary_frequencies", "other")},
            NETWORK_VALUE.format("DDiTConfig") + "rotary_frequencies must be one of",
        ),
        (
            {"representation": _changed(table(normalize=False), "row_norm", 1.0)},
            TABLE_VALUE + "row_norm sets the norm of normalised rows; it needs "
            "normalize=True$",
        ),
    ],
    ids=["tied", "tokens", "width", "network_value", "representation_value"],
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
    with pytest.raises(TypeError, match="unexpected keyword argument 'new_option'"):
        EmbeddingDiffusionModel.from_pretrained(tmp_path, new_option=1)
