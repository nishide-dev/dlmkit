"""The configurations of UDLM's and Duo's networks under the publishers'
names: which fields of a ``config.json`` are read, which are refused, and
what a save keeps."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig, AutoModel

from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.ddit._plain_configuration import PublishedDDiTConfig
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from tests.plain.ddit_layouts import checks, files, udlm_duo

Register = Callable[[Callable[[], object]], None]

CONFIGS: dict[str, type[PublishedDDiTConfig]] = {
    "udlm-lm1b": UDLMConfig,
    "duo": DUOConfig,
    "duo-distilled": DUOConfig,
}
OWN_FIELDS = {
    "udlm-lm1b": ("time_conditioning", "cfg", "cfg_num_classes"),
    "duo": ("causal", "var_min"),
    "duo-distilled": ("causal", "var_min"),
}
FIELDS = [
    (name, field)
    for name, own in OWN_FIELDS.items()
    if name != "duo-distilled"
    for field in (*files.SIZES, *own)
]


def _from_file(directory: Path, config: dict[str, Any]) -> Any:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return AutoConfig.from_pretrained(directory)


def _comparable(config: Any) -> dict[str, Any]:
    return {**config.to_dict(), "_name_or_path": None}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_published_file_is_read_and_its_fields_saved(
    tmp_path: Path, plain_auto: Register, name: str
) -> None:
    plain_auto(register_plain_models)
    published = udlm_duo.PUBLISHED[name]
    config = _from_file(tmp_path / "published", published)
    assert type(config) is CONFIGS[name]
    fields = (*files.SIZES, *OWN_FIELDS[name])
    for field in fields:
        assert getattr(config, field) == published[field], field
    # Both networks read the time; only UDLM's file says so.
    assert config.time_conditioning is True
    assert config.rotary_frequencies == "reciprocal"
    assert config.dtype == torch.float32
    config.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    for field in (*fields, "model_type"):
        assert saved[field] == published[field], field
    assert set(saved) <= set(published) | {"dtype", "tie_word_embeddings"}
    again = AutoConfig.from_pretrained(tmp_path / "saved")
    assert type(again) is CONFIGS[name]
    assert _comparable(again) == _comparable(config)


@pytest.mark.parametrize(("name", "field"), FIELDS)
def test_an_absent_field_and_a_new_configuration_take_the_published_value(
    tmp_path: Path, plain_auto: Register, name: str, field: str
) -> None:
    plain_auto(register_plain_models)
    published = udlm_duo.PUBLISHED[name]
    partial = {key: value for key, value in published.items() if key != field}
    assert getattr(_from_file(tmp_path, partial), field) == published[field]
    assert getattr(CONFIGS[name](), field) == published[field]


# --- refused ---------------------------------------------------------------------

SHARED: list[tuple[str, object, type[Exception], str]] = [
    ("tie_word_embeddings", True, ValueError, "tie_word_embeddings"),
    ("new_option", 1, ValueError, "new_option"),
    # The expression is the class's, whatever value is given.
    ("rotary_frequencies", "reciprocal", ValueError, "rotary_frequencies"),
    ("rotary_frequencies", "negative_power", ValueError, "rotary_frequencies"),
    ("block_size", 4, ValueError, "block_size"),
    ("time_conditioning", False, ValueError, "time_conditioning"),
    ("vocab_size", 1, ValueError, "vocab_size"),
    ("hidden_dim", 100, ValueError, "divisible"),
    ("n_blocks", 1.5, TypeError, "num_layers"),
    ("cond_dim", 0, ValueError, "cond_dim"),
    ("model_length", 0, ValueError, "model_length"),
    ("dropout", 1.5, ValueError, "dropout"),
]
REFUSED = [
    *[(name, *case) for name in ("udlm-lm1b", "duo") for case in SHARED],
    # A label embedding, which the published file does not hold.
    ("udlm-lm1b", "cfg", True, ValueError, "cfg = True"),
    ("udlm-lm1b", "cfg_num_classes", 10, ValueError, "cfg_num_classes = 10"),
    # Each other's fields.
    ("udlm-lm1b", "causal", False, ValueError, "causal"),
    ("udlm-lm1b", "var_min", True, ValueError, "var_min"),
    ("duo", "cfg", False, ValueError, "cfg"),
    ("duo", "causal", True, ValueError, "causal = True"),
    # Duo's file has no such field: the network always reads the time.
    ("duo", "time_conditioning", True, ValueError, "time_conditioning"),
]


@pytest.mark.parametrize(("name", "field", "value", "error", "match"), REFUSED)
def test_a_field_the_network_does_not_implement_is_refused(
    tmp_path: Path,
    plain_auto: Register,
    name: str,
    field: str,
    value: object,
    error: type[Exception],
    match: str,
) -> None:
    plain_auto(register_plain_models)
    with pytest.raises(error, match=match):
        _from_file(tmp_path, {**udlm_duo.PUBLISHED[name], field: value})
    with pytest.raises(error, match=match):
        CONFIGS[name](**{field: value})
    # Changed after it was built, the configuration builds no model.
    config = CONFIGS[name]()
    setattr(config, field, value)
    with pytest.raises(error, match=match):
        udlm_duo.CLASSES[name](config)


@pytest.mark.parametrize(
    ("name", "override"),
    [
        ("udlm-lm1b", {"cfg": True}),
        ("udlm-lm1b", {"time_conditioning": False}),
        ("duo", {"causal": True}),
        ("duo", {"time_conditioning": False}),
    ],
)
def test_an_override_at_loading_is_refused(
    tmp_path: Path, plain_auto: Register, name: str, override: dict[str, Any]
) -> None:
    plain_auto(register_plain_models)
    udlm_duo.write(tmp_path, name)
    (field,) = override
    for entry in (udlm_duo.CLASSES[name], AutoModel):
        with pytest.raises(ValueError, match=field):
            entry.from_pretrained(tmp_path, **override)


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("udlm-lm1b", "time_conditioning", False),
        ("udlm-lm1b", "cfg", True),
        ("udlm-lm1b", "rotary_frequencies", "negative_power"),
        ("duo", "time_conditioning", False),
        ("duo", "time_conditioning", True),
        ("duo", "causal", True),
        ("duo", "rotary_frequencies", "negative_power"),
    ],
)
def test_an_override_of_a_configuration_read_alone_is_refused_by_the_model(
    tmp_path: Path, plain_auto: Register, name: str, field: str, value: object
) -> None:
    """transformers sets the keyword arguments of a configuration's
    ``from_pretrained`` as attributes after the configuration was built and
    checked: it returns one with the refused value, and no model is built
    from it, nor is its save read back."""
    plain_auto(register_plain_models)
    udlm_duo.write(tmp_path, name)
    model_class = udlm_duo.CLASSES[name]
    override: dict[str, Any] = {field: value}
    for entry in (CONFIGS[name], AutoConfig):
        config = entry.from_pretrained(tmp_path, **override)
        assert getattr(config, field) == value
        with pytest.raises(ValueError, match=field):
            model_class(config)
        with pytest.raises(ValueError, match=field):
            model_class.from_pretrained(tmp_path, config=config)
    config.save_pretrained(tmp_path / "saved")
    with pytest.raises(ValueError, match=field):
        CONFIGS[name].from_pretrained(tmp_path / "saved")


@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_an_unknown_override_is_dropped_from_a_configuration_read_alone(
    tmp_path: Path, name: str
) -> None:
    """transformers leaves out a keyword argument that names no attribute,
    and says so only with ``return_unused_kwargs``: the configuration is the
    file's. The model's ``from_pretrained`` refuses the argument."""
    udlm_duo.write(tmp_path, name)
    config = CONFIGS[name].from_pretrained(tmp_path, new_option=1)
    assert not hasattr(config, "new_option")
    assert config.to_dict() == CONFIGS[name].from_pretrained(tmp_path).to_dict()
    read: Any = CONFIGS[name].from_pretrained(
        tmp_path, return_unused_kwargs=True, new_option=1
    )
    assert read[1] == {"new_option": 1}
    with pytest.raises(TypeError, match="new_option"):
        udlm_duo.CLASSES[name].from_pretrained(tmp_path, new_option=1)


# --- kept ------------------------------------------------------------------------


def test_duos_var_min_is_kept_and_does_not_change_the_network(tmp_path: Path) -> None:
    """The same weights under both values: the same tensors, saved field and
    predictions."""
    tensors, network = udlm_duo.write(tmp_path / "published", "duo")
    for value in (True, False):
        config = udlm_duo.small_config("duo") | {"var_min": value}
        (tmp_path / "published" / "config.json").write_text(json.dumps(config))
        model = DUO.from_pretrained(tmp_path / "published")
        assert model.config.var_min is value
        checks.assert_same_tensors(model.state_dict(), tensors)
        checks.assert_same_predictions(
            model, network, files.VOCAB, time_conditioning=True
        )
        model.save_pretrained(tmp_path / "saved")
        saved = json.loads((tmp_path / "saved" / "config.json").read_text())
        assert saved["var_min"] is value


@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_the_field_that_trainer_writes_is_kept_and_read_back(
    tmp_path: Path, name: str
) -> None:
    model_class: Any = UDLM if name == "udlm-lm1b" else DUO
    model = model_class(CONFIGS[name](**files.SIZES))
    model.config.use_cache = False
    model.save_pretrained(tmp_path)
    again = model_class.from_pretrained(tmp_path)
    assert again.config.use_cache is False
    assert _comparable(again.config) == _comparable(model.config)


@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_the_standard_names_read_and_write_the_publishers_fields(
    tmp_path: Path, name: str
) -> None:
    config = CONFIGS[name](
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
    )
    assert (config.hidden_dim, config.n_blocks, config.n_heads) == (64, 2, 4)
    assert config.model_length == 32
    for standard, field in config.attribute_map.items():
        setattr(config, standard, 8)
        assert getattr(config, field) == getattr(config, standard) == 8
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert {saved[field] for field in config.attribute_map.values()} == {8}
    assert not set(config.attribute_map) & set(saved)
    with pytest.raises(ValueError, match=r"hidden_size .*hidden_dim"):
        CONFIGS[name](hidden_dim=64, hidden_size=128)
