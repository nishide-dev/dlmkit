"""The configuration of the plain ELF model (``model_type`` ``"elf"``), and how
it is built from the publisher's training settings."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.t5.configuration_t5 import T5Config

import dlmkit.models
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_conversion import elf_config_from_published
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.models.elf.configuration_elf import (
    T5_SMALL_ENCODER,
    T5_SMALL_REVISION,
    T5_SMALL_SOURCE,
)
from tests.plain import elf_layout as layout

Register = Callable[[Callable[[], object]], None]

SIZES: dict[str, Any] = {
    "vocab_size": 32100,
    "hidden_size": 768,
    "num_layers": 12,
    "num_heads": 12,
    "max_position_embeddings": 1024,
    "bottleneck_dim": 128,
    "latent_mean": 0.0,
    "latent_std": 0.2,
}


def _comparable(config: Any) -> dict[str, Any]:
    return {**config.to_dict(), "_name_or_path": None}


def _small(**changes: Any) -> ELFConfig:
    return ELFConfig(**{**layout.FIELDS, "encoder": layout.ENCODER, **changes})


# --- from the publisher's settings ---------------------------------------------


def test_the_published_settings_give_the_configuration() -> None:
    # As the file is read: YAML's numbers and nulls.
    config = elf_config_from_published(yaml.safe_load(yaml.safe_dump(layout.PUBLISHED)))
    assert type(config) is ELFConfig
    assert {name: getattr(config, name) for name in SIZES} == SIZES
    assert config.encoder_source == T5_SMALL_SOURCE
    assert config.encoder_revision == T5_SMALL_REVISION
    assert config.encoder.to_dict() == T5Config(**T5_SMALL_ENCODER).to_dict()
    assert config.allow_random_encoder is False
    # But for the encoder's source, they are the defaults.
    plain = ELFConfig(
        encoder_source=T5_SMALL_SOURCE, encoder_revision=T5_SMALL_REVISION
    )
    assert _comparable(config) == _comparable(plain)
    assert ELFConfig().encoder_source is None


@pytest.mark.parametrize(
    ("published", "field", "value"),
    [
        ("max_length", "max_position_embeddings", 9),
        ("bottleneck_dim", "bottleneck_dim", 7),
        ("latent_mean", "latent_mean", 0.5),
        ("latent_std", "latent_std", 0.25),
    ],
)
def test_every_setting_that_is_read_reaches_its_field(
    published: str, field: str, value: object
) -> None:
    config = elf_config_from_published(layout.PUBLISHED | {published: value})
    found = {name: getattr(config, name) for name in SIZES}
    assert found == SIZES | {field: value}


READ = {
    "model",
    "encoder_model_name",
    "max_length",
    "bottleneck_dim",
    "latent_mean",
    "latent_std",
}
REQUIRED = {
    "num_time_tokens": 5,
    "num_self_cond_cfg_tokens": 0,
    "num_model_mode_tokens": 8,
    "denoiser_p_mean": -1.0,
    "denoiser_p_std": 1.0,
    "denoiser_noise_scale": 1.0,
    "t_eps": 0.01,
    "time_schedule": "uniform",
    "decoder_prob": 0.5,
    "decoder_noise_scale": 1.0,
    "decoder_p_mean": 0.0,
    "decoder_p_std": 1.0,
    "self_cond_prob": 0.0,
}
"""The settings with one accepted value, each with another one."""


@pytest.mark.parametrize("name", sorted(READ | set(REQUIRED)))
def test_a_missing_setting_is_refused_and_not_guessed(name: str) -> None:
    settings = {key: v for key, v in layout.PUBLISHED.items() if key != name}
    with pytest.raises(ValueError, match=rf"has no {name}$"):
        elf_config_from_published(settings)


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        *((name, value, ValueError) for name, value in REQUIRED.items()),
        ("model", "ELF-L", ValueError),
        ("model", ["ELF-B"], ValueError),
        ("encoder_model_name", "t5-base", ValueError),
        ("bottleneck_dim", 128.0, TypeError),
        ("bottleneck_dim", 0, ValueError),
        ("latent_std", 0.0, ValueError),
        ("latent_std", "0.2", TypeError),
        ("new_option", 1, ValueError),
    ],
)
def test_other_settings_are_refused(
    name: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=name):
        elf_config_from_published(layout.PUBLISHED | {name: value})


def test_the_settings_of_the_run_are_ignored_whatever_their_values() -> None:
    ignored = set(layout.PUBLISHED) - READ - set(REQUIRED)
    assert len(ignored) == 23
    expected = _comparable(elf_config_from_published(layout.PUBLISHED))
    changed = layout.PUBLISHED | dict.fromkeys(ignored, "another value")
    assert _comparable(elf_config_from_published(changed)) == expected
    without = {k: v for k, v in layout.PUBLISHED.items() if k not in ignored}
    assert _comparable(elf_config_from_published(without)) == expected


# --- the configuration ----------------------------------------------------------


def test_the_configuration_is_saved_and_read_back(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = _small(encoder_source="some/where", encoder_revision="abc")
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_type"] == "elf"
    assert saved["encoder"]["model_type"] == "t5"
    for name, value in layout.FIELDS.items():
        assert saved[name] == value, name
    again = AutoConfig.from_pretrained(tmp_path)
    assert type(again) is ELFConfig and type(again.encoder) is T5Config
    assert _comparable(again) == _comparable(config)
    for name, value in layout.ENCODER.items():
        assert getattr(again.encoder, name) == value, name


REFUSED: list[tuple[str, object, type[Exception], str]] = [
    ("tie_word_embeddings", True, ValueError, "tie_word_embeddings"),
    ("new_option", 1, ValueError, "new_option"),
    # The width is the encoder's; the other two are the publisher's names.
    ("embedding_dim", 16, ValueError, "embedding_dim"),
    ("max_length", 16, ValueError, "max_length"),
    ("encoder_model_name", "t5-small", ValueError, "encoder_model_name"),
    ("vocab_size", 1, ValueError, "vocab_size"),
    ("hidden_size", 33, ValueError, "hidden_size"),
    ("num_heads", 32, ValueError, "per-head dimension"),
    ("num_layers", 0, ValueError, "num_layers"),
    ("max_position_embeddings", 0, ValueError, "max_position_embeddings"),
    ("bottleneck_dim", 8.0, TypeError, "bottleneck_dim"),
    ("latent_mean", float("nan"), ValueError, "latent_mean"),
    ("latent_std", -0.2, ValueError, "latent_std"),
    ("encoder", {"model_type": "bert"}, ValueError, "T5 configuration"),
    ("encoder_revision", "abc", ValueError, "without encoder_source"),
    ("allow_random_encoder", 1, TypeError, "allow_random_encoder"),
]


@pytest.mark.parametrize(
    ("field", "value", "error", "match"), REFUSED, ids=[row[0] for row in REFUSED]
)
def test_a_value_the_model_does_not_implement_is_refused(
    field: str, value: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        _small(**{field: value})
    # Changed after it was built, the configuration builds no model.
    config = _small()
    setattr(config, field, value)
    with pytest.raises(error, match=match):
        ELF(config)


def test_the_standard_names_are_the_same_fields() -> None:
    config = ELFConfig(num_hidden_layers=3, num_attention_heads=4)
    assert (config.num_layers, config.num_heads) == (3, 4)
    assert config.num_hidden_layers == 3
    with pytest.raises(ValueError, match="num_hidden_layers"):
        ELFConfig(num_hidden_layers=3, num_layers=4)


def test_an_override_with_a_refused_value_builds_no_model(
    tmp_path: Path, plain_auto: Register
) -> None:
    """transformers sets the keyword arguments of a configuration's
    ``from_pretrained`` after building it, and drops the unknown ones: the
    configuration is returned with the refused value, and every way from it to
    a model refuses it."""
    plain_auto(register_plain_models)
    ELF(_small(allow_random_encoder=True)).save_pretrained(tmp_path / "model")
    changed = ELFConfig.from_pretrained(tmp_path / "model", latent_std=-1.0)
    assert changed.latent_std == -1.0
    assert not hasattr(
        ELFConfig.from_pretrained(tmp_path / "model", new_option=1), "new_option"
    )
    with pytest.raises(ValueError, match="latent_std"):
        ELF(changed)
    for entry in (ELF, AutoModel):
        with pytest.raises(ValueError, match="latent_std"):
            entry.from_pretrained(tmp_path / "model", config=changed)
        with pytest.raises(ValueError, match="latent_std"):
            entry.from_pretrained(tmp_path / "model", latent_std=-1.0)
    changed.save_pretrained(tmp_path / "changed")
    with pytest.raises(ValueError, match="latent_std"):
        ELFConfig.from_pretrained(tmp_path / "changed")


# --- the registration --------------------------------------------------------------


def test_the_pair_is_registered_only_on_request(plain_auto: Register) -> None:
    assert PLAIN_MODELS.count((ELFConfig, ELF)) == 1
    assert "elf" not in CONFIG_MAPPING
    # The classes of the same package registered at import stay.
    today = dlmkit.models.ELFConfig
    assert today is not ELFConfig and CONFIG_MAPPING["dlmkit_elf"] is today
    plain_auto(register_plain_models)
    assert CONFIG_MAPPING["elf"] is ELFConfig
    assert CONFIG_MAPPING["dlmkit_elf"] is today
    with torch.device("meta"):
        assert type(AutoModel.from_config(_small())) is ELF
        assert type(AutoModel.from_config(today())) is dlmkit.models.ELFModel
    # Private: no public name of the package.
    assert not hasattr(dlmkit.models, "ELF")
