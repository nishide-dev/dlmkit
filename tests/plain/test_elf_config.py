"""The configuration of the plain ELF model (``model_type`` ``"elf"``), and how
it is built from the publisher's training settings."""

import json
import re
from collections.abc import Callable
from decimal import Decimal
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
    ("name", "value", "error", "reason"),
    [
        *(
            (
                name,
                value,
                ValueError,
                f"has {name} = {value!r}; the port implements only "
                f"{layout.PUBLISHED[name]!r}",
            )
            for name, value in REQUIRED.items()
        ),
        ("model", "ELF-L", ValueError, "model = 'ELF-L'; the conversion knows only"),
        ("model", ["ELF-B"], ValueError, "model = ['ELF-B']; the conversion knows"),
        (
            "encoder_model_name",
            "t5-base",
            ValueError,
            "encoder_model_name = 't5-base'; the conversion knows only ['t5-small']",
        ),
        (
            "bottleneck_dim",
            128.0,
            TypeError,
            "bottleneck_dim must be an integer, got 128.0",
        ),
        ("bottleneck_dim", 0, ValueError, "bottleneck_dim must be at least 1, got 0"),
        ("latent_std", 0.0, ValueError, "latent_std must be positive, got 0.0"),
        ("latent_std", "0.2", TypeError, "latent_std must be a real number, got '0.2'"),
        ("new_option", 1, ValueError, "does not know: ['new_option']"),
    ],
)
def test_other_settings_are_refused(
    name: str, value: object, error: type[Exception], reason: str
) -> None:
    with pytest.raises(error, match=re.escape(reason)):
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
    (
        "tie_word_embeddings",
        True,
        ValueError,
        "tie_word_embeddings = True; the port implements only False",
    ),
    ("new_option", 1, ValueError, "does not know: ['new_option']"),
    # The width is the encoder's; the other two are the publisher's names.
    ("embedding_dim", 16, ValueError, "does not know: ['embedding_dim']"),
    ("max_length", 16, ValueError, "does not know: ['max_length']"),
    (
        "encoder_model_name",
        "t5-small",
        ValueError,
        "does not know: ['encoder_model_name']",
    ),
    ("vocab_size", 1, ValueError, "vocab_size must be at least 2, got 1"),
    (
        "hidden_size",
        33,
        ValueError,
        "hidden_size (33) must be divisible by num_heads (2)",
    ),
    ("num_heads", 32, ValueError, "the per-head dimension (1) must be even"),
    ("num_layers", 0, ValueError, "num_layers must be at least 1, got 0"),
    (
        "max_position_embeddings",
        0,
        ValueError,
        "max_position_embeddings must be at least 1, got 0",
    ),
    ("bottleneck_dim", 8.0, TypeError, "bottleneck_dim must be an integer, got 8.0"),
    ("latent_mean", float("nan"), ValueError, "latent_mean must be finite, got nan"),
    ("latent_std", -0.2, ValueError, "latent_std must be positive, got -0.2"),
    (
        "encoder",
        {"model_type": "bert"},
        ValueError,
        "the encoder must be a T5 configuration, got 'bert'",
    ),
    ("encoder", 3, ValueError, "the encoder must be a T5 configuration, got int"),
    (
        "encoder_revision",
        "abc",
        ValueError,
        "encoder_revision was given without encoder_source",
    ),
    (
        "allow_random_encoder",
        1,
        TypeError,
        "allow_random_encoder must be a bool, got 1",
    ),
]


@pytest.mark.parametrize(
    ("field", "value", "error", "reason"), REFUSED, ids=[row[0] for row in REFUSED]
)
def test_a_value_the_model_does_not_implement_is_refused(
    field: str, value: object, error: type[Exception], reason: str
) -> None:
    with pytest.raises(error, match=re.escape(reason)):
        _small(**{field: value})
    # Changed after it was built, the configuration builds no model.
    config = _small()
    if field == "encoder":
        # Setting an encoder refuses it and keeps the one held; written past
        # the setter, the value is refused by the model's constructor too.
        held = config.encoder
        with pytest.raises(error, match=re.escape(reason)):
            config.encoder = value
        assert config.encoder is held
        vars(config)[field] = value
    else:
        setattr(config, field, value)
    assert getattr(config, field) is value
    with pytest.raises(error, match=re.escape(reason)):
        ELF(config)


@pytest.mark.parametrize("dtype", [None, torch.float16])
@pytest.mark.parametrize(
    ("given", "expected"),
    [(dict(layout.ENCODER), layout.ENCODER), (None, T5_SMALL_ENCODER)],
    ids=["mapping", "none"],
)
def test_an_encoder_set_later_is_what_the_argument_would_be(
    given: Any, expected: dict[str, Any], dtype: torch.dtype | None
) -> None:
    """transformers' own ``from_config`` reads the encoder's configuration
    before the model's constructor runs."""
    other: dict[str, Any] = {**layout.ENCODER, "d_model": 8}
    config = _small(encoder=T5Config(**other))
    config.encoder = given
    assert type(config.encoder) is T5Config
    assert config.encoder.to_dict() == T5Config(**expected).to_dict()
    with torch.device("meta"):
        for model in (ELF(config), ELF._from_config(config, dtype=dtype)):
            assert model.embedding_dim == expected["d_model"]
            assert model.encoder.config.d_model == expected["d_model"]


def test_an_encoder_given_to_from_pretrained_is_converted(tmp_path: Path) -> None:
    """transformers merges a mapping into the saved encoder's configuration,
    and sets any other value as it is."""
    ELF(_small(allow_random_encoder=True)).save_pretrained(tmp_path)
    config = ELFConfig.from_pretrained(tmp_path, encoder=None)
    assert config.encoder.to_dict() == T5Config(**T5_SMALL_ENCODER).to_dict()
    with torch.device("meta"):
        assert ELF(config).embedding_dim == 512
    changed = {"dropout_rate": 0.25}
    config = ELFConfig.from_pretrained(tmp_path, encoder=changed)
    assert type(config.encoder) is T5Config
    assert (config.encoder.dropout_rate, config.encoder.d_model) == (0.25, 16)
    model = ELF.from_pretrained(tmp_path, encoder=changed, dtype=torch.float16)
    assert model.encoder.config.dropout_rate == 0.25
    # T5-small's encoder, which the saved tensors do not fit.
    with pytest.raises(RuntimeError, match="ignore_mismatched_sizes"):
        ELF.from_pretrained(tmp_path, encoder=None)
    with pytest.raises(ValueError, match="must be a T5 configuration, got int"):
        ELF.from_pretrained(tmp_path, encoder=3)


def test_scalars_and_sizes_are_stored_as_floats_and_integers() -> None:
    """As the composed model's configurations store them, whether given as
    arguments or set later."""
    given: dict[str, Any] = {
        "latent_mean": Decimal("0.5"),
        "latent_std": Decimal("0.25"),
        "num_layers": torch.tensor(2),
    }
    built = _small(**given, allow_random_encoder=True)
    assigned = _small(allow_random_encoder=True)
    for name, value in given.items():
        setattr(assigned, name, value)
    ids, mask = layout.tokens()
    for model in (ELF(built), ELF(assigned)):
        for name, value in (("latent_mean", 0.5), ("latent_std", 0.25)):
            for holder in (model, model.config):
                found = getattr(holder, name)
                assert type(found) is float and found == value, name
        assert type(model.config.num_layers) is int and model.config.num_layers == 2
        assert model.encode(ids, mask).isfinite().all()
        json.dumps(model.config.to_dict())


def test_the_standard_names_are_the_same_fields() -> None:
    config = ELFConfig(num_hidden_layers=3, num_attention_heads=4)
    assert (config.num_layers, config.num_heads) == (3, 4)
    assert config.num_hidden_layers == 3
    with pytest.raises(ValueError, match="name the same field with different values"):
        ELFConfig(num_hidden_layers=3, num_layers=4)


def test_an_override_with_a_refused_value_builds_no_model(
    tmp_path: Path, plain_auto: Register
) -> None:
    """transformers sets the keyword arguments of a configuration's
    ``from_pretrained`` after building it, and drops the unknown ones: the
    configuration is returned with the refused value, and every way from it to
    a model refuses it."""
    plain_auto(register_plain_models)
    refusal = r"latent_std must be positive, got -1\.0"
    ELF(_small(allow_random_encoder=True)).save_pretrained(tmp_path / "model")
    changed = ELFConfig.from_pretrained(tmp_path / "model", latent_std=-1.0)
    assert changed.latent_std == -1.0
    assert not hasattr(
        ELFConfig.from_pretrained(tmp_path / "model", new_option=1), "new_option"
    )
    with pytest.raises(ValueError, match=refusal):
        ELF(changed)
    for entry in (ELF, AutoModel):
        with pytest.raises(ValueError, match=refusal):
            entry.from_pretrained(tmp_path / "model", config=changed)
        with pytest.raises(ValueError, match=refusal):
            entry.from_pretrained(tmp_path / "model", latent_std=-1.0)
    changed.save_pretrained(tmp_path / "changed")
    with pytest.raises(ValueError, match=refusal):
        ELFConfig.from_pretrained(tmp_path / "changed")


# --- the registration --------------------------------------------------------------


def test_the_pair_is_registered_only_on_request(plain_auto: Register) -> None:
    assert PLAIN_MODELS.count((ELFConfig, ELF)) == 1
    assert "elf" not in CONFIG_MAPPING
    models: Any = AutoModel
    assert ELFConfig not in models._model_mapping
    with pytest.raises(ValueError, match="Unrecognized configuration class"):
        AutoModel.from_config(_small())
    # The classes of the same package registered at import stay.
    today = dlmkit.models.ELFConfig
    assert today is not ELFConfig and CONFIG_MAPPING["dlmkit_elf"] is today
    plain_auto(register_plain_models)
    assert CONFIG_MAPPING["elf"] is ELFConfig
    assert models._model_mapping[ELFConfig] is ELF
    assert CONFIG_MAPPING["dlmkit_elf"] is today
    with torch.device("meta"):
        assert type(AutoModel.from_config(_small())) is ELF
        assert type(AutoModel.from_config(today())) is dlmkit.models.ELFModel
    # Private: no public name of the package.
    assert not hasattr(dlmkit.models, "ELF")
