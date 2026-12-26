"""The configurations of SEDD's networks: DLMKit's own (``model_type``
``"sedd"``), how it is built from the publisher's training settings, and the
one of ``sedd-noeos-owt``, which is BD3-LM's with time conditioning."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig, AutoModel

from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.ddit._plain_configuration import BD3LMConfig, SEDDConfig
from dlmkit.models.ddit._plain_conversion import sedd_config_from_published
from dlmkit.models.ddit._plain_modeling import BD3LM, SEDD
from dlmkit.models.ddit.published import bd3lm_network_from_published
from tests.plain.ddit_layouts import files, sedd

Register = Callable[[Callable[[], object]], None]

SIZES: dict[str, Any] = {
    "vocab_size": 50258,
    "hidden_dim": 768,
    "n_blocks": 12,
    "n_heads": 12,
    "cond_dim": 128,
    "dropout": 0.1,
    "model_length": 1024,
}


def _comparable(config: Any) -> dict[str, Any]:
    return {**config.to_dict(), "_name_or_path": None}


# --- from the publisher's settings ---------------------------------------------


def test_the_published_settings_give_the_configuration() -> None:
    config = sedd_config_from_published(sedd.PUBLISHED)
    assert type(config) is SEDDConfig
    assert {name: getattr(config, name) for name in SIZES} == SIZES
    assert config.time_conditioning is True
    assert config.rotary_frequencies == "reciprocal"
    # They are also the defaults.
    assert _comparable(config) == _comparable(SEDDConfig())


@pytest.mark.parametrize(
    ("published", "field", "value", "expected"),
    [
        ("tokens", "vocab_size", 99, 100),
        ("model.hidden_size", "hidden_dim", 1536, 1536),
        ("model.n_blocks", "n_blocks", 3, 3),
        ("model.n_heads", "n_heads", 16, 16),
        ("model.cond_dim", "cond_dim", 7, 7),
        ("model.length", "model_length", 9, 9),
        ("model.dropout", "dropout", 0.25, 0.25),
    ],
)
def test_every_size_is_read(
    published: str, field: str, value: object, expected: object
) -> None:
    config = sedd_config_from_published(sedd.changed(published, value))
    assert getattr(config, field) == expected
    others = {name: getattr(config, name) for name in SIZES if name != field}
    assert others == {name: SIZES[name] for name in others}


def test_the_optional_fields_of_the_graph_may_be_absent() -> None:
    settings = sedd.PUBLISHED | {"graph": {"type": "absorb"}}
    assert sedd_config_from_published(settings).vocab_size == 50258


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("model.type", "transformer", ValueError),
        ("model.scale_by_sigma", False, ValueError),
        ("graph.type", "uniform", ValueError),
        ("noise.type", "geometric", ValueError),
        ("new_option", 1, ValueError),
        ("model.new_option", 1, ValueError),
        ("graph.new_option", 1, ValueError),
        ("noise.new_option", 1, ValueError),
        ("tokens", 50257.0, TypeError),
        ("tokens", 0, ValueError),
        ("model", "ddit", ValueError),
    ],
)
def test_other_settings_are_refused(
    name: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=name.replace(".", r"\.")):
        sedd_config_from_published(sedd.changed(name, value))


@pytest.mark.parametrize(
    "name",
    [
        "tokens",
        "graph.type",
        "noise.type",
        *(f"model.{field}" for field in sedd.PUBLISHED["model"] if field != "name"),
    ],
)
def test_a_missing_setting_is_refused_and_not_guessed(name: str) -> None:
    config = sedd.changed(name, None)
    *section, field = name.split(".")
    del (config[section[0]] if section else config)[field]
    with pytest.raises(ValueError, match=rf"has no {name}$"):
        sedd_config_from_published(config)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("name", "value"), [("model.dropout", 0.5), ("graph.type", "absorb")]
)
def test_a_dotted_key_does_not_stand_for_a_nested_setting(
    name: str, value: object, nested: bool, first: bool
) -> None:
    """A top-level key ``"model.dropout"`` is an unknown field, before or
    after the section and whether or not the section has the setting."""
    section, field = name.split(".")
    settings = sedd.changed(name, sedd.PUBLISHED[section][field])
    if not nested:
        del settings[section][field]
    dotted = {name: value}
    settings = dotted | settings if first else settings | dotted
    with pytest.raises(ValueError, match=rf"does not know: \['{name}'\]"):
        sedd_config_from_published(settings)


# --- the configuration ----------------------------------------------------------


def test_the_configuration_is_saved_and_read_back(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = SEDDConfig(**files.SIZES)
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_type"] == "sedd"
    assert "rotary_frequencies" not in saved
    again = AutoConfig.from_pretrained(tmp_path)
    assert type(again) is SEDDConfig
    assert _comparable(again) == _comparable(config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("time_conditioning", False),
        ("tie_word_embeddings", True),
        ("new_option", 1),
        ("rotary_frequencies", "negative_power"),
        ("block_size", 4),
        # A section of the publisher's settings.
        ("graph", {"type": "absorb"}),
    ],
)
def test_a_field_the_network_does_not_implement_is_refused(
    field: str, value: object
) -> None:
    with pytest.raises(ValueError, match=field):
        SEDDConfig(**{field: value})
    # Changed after it was built, the configuration builds no model.
    config = SEDDConfig(**files.SIZES)
    setattr(config, field, value)
    with pytest.raises(ValueError, match=field):
        SEDD(config)


def test_the_publishers_settings_are_not_read_as_a_configuration(
    tmp_path: Path,
) -> None:
    """They need the conversion: read directly, they are refused rather than
    filled with the defaults."""
    sedd.write_small(tmp_path)
    with pytest.raises(ValueError, match="fields the port does not know"):
        SEDD.from_pretrained(tmp_path)


# --- the configuration of sedd-noeos-owt ------------------------------------------


def test_time_conditioning_is_accepted_with_one_block(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    published = files.LAYOUTS["bd3lm"].config | sedd.NOEOS
    (tmp_path / "config.json").write_text(json.dumps(published))
    config = AutoConfig.from_pretrained(tmp_path)
    assert type(config) is BD3LMConfig
    config.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    for field in (*files.SIZES, *sedd.NOEOS, "var_min", "adaln", "causal"):
        assert getattr(config, field) == saved[field] == published[field], field
    assert _comparable(AutoConfig.from_pretrained(tmp_path / "saved")) == _comparable(
        config
    )


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"block_size": 4, "cross_attn": True}, "time_conditioning is True"),
        ({"block_size": 4}, "cross_attn"),
        ({"cross_attn": True}, "cross_attn"),
        ({"time_conditioning": 1}, "time_conditioning is 1"),
        ({"time_conditioning": "true"}, "time_conditioning is 'true'"),
        ({"time_conditioning": None}, "time_conditioning is None"),
    ],
)
def test_time_conditioning_is_refused_otherwise(
    fields: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        BD3LMConfig(**(files.SIZES | sedd.NOEOS | fields))
    config = BD3LMConfig(**files.SIZES, **sedd.NOEOS)
    for name, value in fields.items():
        setattr(config, name, value)
    with pytest.raises(ValueError, match=match):
        BD3LM(config)


def test_an_override_at_loading_is_checked(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    files.write(tmp_path, "bd3lm")
    for load in (BD3LM, AutoModel):
        with pytest.raises(ValueError, match="time_conditioning"):
            load.from_pretrained(tmp_path, time_conditioning=True)


def test_the_composed_reading_still_refuses_time_conditioning() -> None:
    published = files.LAYOUTS["bd3lm"].config | sedd.NOEOS
    with pytest.raises(ValueError, match="time_conditioning"):
        bd3lm_network_from_published(published)


def test_the_networks_read_the_time_as_configured() -> None:
    with torch.device("meta"):
        assert SEDD(SEDDConfig(**files.SIZES)).reads_time
        assert BD3LM(BD3LMConfig(**files.SIZES, **sedd.NOEOS)).reads_time
        assert not BD3LM(BD3LMConfig(**files.SIZES)).reads_time
