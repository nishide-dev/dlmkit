"""The configuration of MDLM's network under the publisher's names: which
fields of a ``config.json`` are read, which are refused, and what a save
keeps."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.ddit._plain_configuration import (
    TRANSFORMERS_FIELDS,
    BD3LMConfig,
    MDLMConfig,
)
from dlmkit.models.ddit._plain_modeling import BD3LM, MDLM
from tests.plain.ddit_layouts import files

Register = Callable[[Callable[[], object]], None]

PUBLISHED: dict[str, Any] = {
    "_name_or_path": "kuleshov-group/mdlm-owt",
    "architectures": ["MDLM"],
    "auto_map": {
        "AutoConfig": "configuration_mdlm.MDLMConfig",
        "AutoModelForMaskedLM": "modeling_mdlm.MDLM",
    },
    "cond_dim": 128,
    "dropout": 0.1,
    "hidden_dim": 768,
    "model_length": 1024,
    "model_type": "mdlm",
    "n_blocks": 12,
    "n_heads": 12,
    "return_dict": False,
    "time_conditioning": False,
    "torch_dtype": "float32",
    "transformers_version": "4.38.2",
    "vocab_size": 50258,
}
"""The ``config.json`` of ``kuleshov-group/mdlm-owt`` at revision
``d0958fa851335ece6c15260ce0025f030673c0fb``."""

SIZES = (
    "vocab_size",
    "hidden_dim",
    "n_blocks",
    "n_heads",
    "cond_dim",
    "dropout",
    "model_length",
)


def _from_file(directory: Path, config: dict[str, Any]) -> Any:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return AutoConfig.from_pretrained(directory)


def _comparable(config: Any) -> dict[str, Any]:
    return {**config.to_dict(), "_name_or_path": None}


def test_the_published_file_is_read_and_its_fields_saved(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = _from_file(tmp_path / "published", PUBLISHED)
    assert type(config) is MDLMConfig
    for field in (*SIZES, "time_conditioning"):
        assert getattr(config, field) == PUBLISHED[field], field
    assert config.dtype == torch.float32
    config.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    for field in (*SIZES, "time_conditioning", "model_type"):
        assert saved[field] == PUBLISHED[field], field
    # The expression of the rotary frequencies is the class's, not a field.
    assert config.rotary_frequencies == "negative_power"
    assert set(saved) <= set(PUBLISHED) | {"dtype", "tie_word_embeddings"}
    again = AutoConfig.from_pretrained(tmp_path / "saved")
    assert type(again) is MDLMConfig
    assert _comparable(again) == _comparable(config)


def test_the_defaults_are_the_published_values(tmp_path: Path) -> None:
    config = MDLMConfig()
    for field in (*SIZES, "time_conditioning"):
        assert getattr(config, field) == PUBLISHED[field], field
    config.save_pretrained(tmp_path)
    assert _comparable(MDLMConfig.from_pretrained(tmp_path)) == _comparable(config)


@pytest.mark.parametrize("field", (*SIZES, "time_conditioning"))
def test_an_absent_field_takes_the_published_value(
    tmp_path: Path, plain_auto: Register, field: str
) -> None:
    plain_auto(register_plain_models)
    partial = {key: value for key, value in PUBLISHED.items() if key != field}
    assert getattr(_from_file(tmp_path, partial), field) == PUBLISHED[field]


# --- refused ---------------------------------------------------------------------

REFUSED: list[tuple[str, object, type[Exception], str]] = [
    ("time_conditioning", True, ValueError, "time_conditioning"),
    ("tie_word_embeddings", True, ValueError, "tie_word_embeddings"),
    # Unknown fields, among them BD3-LM's and the class's own expression.
    ("new_option", 1, ValueError, "new_option"),
    ("block_size", 4, ValueError, "block_size"),
    ("causal", False, ValueError, "causal"),
    ("rotary_frequencies", "reciprocal", ValueError, "rotary_frequencies"),
    ("rotary_frequencies", "negative_power", ValueError, "rotary_frequencies"),
    # Sizes out of range.
    ("vocab_size", 1, ValueError, "vocab_size"),
    ("hidden_dim", 100, ValueError, "divisible"),
    ("hidden_dim", 12, ValueError, "even"),
    ("n_blocks", 0, ValueError, "num_layers"),
    ("n_blocks", 1.5, TypeError, "num_layers"),
    ("cond_dim", 0, ValueError, "cond_dim"),
    ("model_length", 0, ValueError, "model_length"),
    ("dropout", 1.5, ValueError, "dropout"),
]


@pytest.mark.parametrize(("field", "value", "error", "match"), REFUSED)
def test_a_field_the_network_does_not_implement_is_refused(
    tmp_path: Path,
    plain_auto: Register,
    field: str,
    value: object,
    error: type[Exception],
    match: str,
) -> None:
    plain_auto(register_plain_models)
    with pytest.raises(error, match=match):
        _from_file(tmp_path, {**PUBLISHED, field: value})
    with pytest.raises(error, match=match):
        MDLMConfig(**{field: value})
    # Changed after it was built, the configuration builds no model.
    config = MDLMConfig()
    setattr(config, field, value)
    with pytest.raises(error, match=match):
        MDLM(config)


@pytest.mark.parametrize(
    "override", [{"time_conditioning": True}, {"rotary_frequencies": "reciprocal"}]
)
def test_an_override_at_loading_is_refused(
    tmp_path: Path, plain_auto: Register, override: dict[str, Any]
) -> None:
    plain_auto(register_plain_models)
    files.write(tmp_path, "mdlm")
    (field,) = override
    for load in (MDLM, AutoModel):
        with pytest.raises(ValueError, match=field):
            load.from_pretrained(tmp_path, **override)


def test_another_attention_implementation_is_refused(tmp_path: Path) -> None:
    files.write(tmp_path, "mdlm")
    with pytest.raises(ValueError, match="attn_implementation='eager'"):
        MDLM.from_pretrained(tmp_path, attn_implementation="eager")


# --- transformers' fields ----------------------------------------------------------


def test_transformers_fields_are_not_the_publishers() -> None:
    base = set(PreTrainedConfig().to_dict())
    assert not TRANSFORMERS_FIELDS & {*SIZES, "time_conditioning"}
    assert base - {"model_type", "tie_word_embeddings"} <= TRANSFORMERS_FIELDS


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("attn_implementation", "sdpa"),
        ("num_labels", 3),
        ("return_dict", True),
        ("quantization_config", {"quant_method": "torchao", "quant_type": {}}),
    ],
)
def test_a_field_of_transformers_is_accepted(
    tmp_path: Path, plain_auto: Register, field: str, value: object
) -> None:
    plain_auto(register_plain_models)
    small = {**PUBLISHED, **files.SIZES}
    MDLM(_from_file(tmp_path, {**small, field: value}))


@pytest.mark.parametrize("name", ["mdlm", "bd3lm"])
def test_the_field_that_trainer_writes_is_kept_and_read_back(
    tmp_path: Path, name: str
) -> None:
    """transformers' ``Trainer`` sets ``use_cache`` on the configuration of any
    model it is given, so its checkpoints state it. The network does not read
    it: whether a call has a cache is the caller's."""
    model = (
        MDLM(MDLMConfig(**files.SIZES))
        if name == "mdlm"
        else BD3LM(BD3LMConfig(**files.SIZES))
    )
    model.config.use_cache = False
    model.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["use_cache"] is False
    again = type(model).from_pretrained(tmp_path)
    assert again.config.use_cache is False
    assert _comparable(again.config) == _comparable(model.config)


def test_the_standard_names_read_and_write_the_publishers_fields(
    tmp_path: Path,
) -> None:
    config = MDLMConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
    )
    assert (config.hidden_dim, config.n_blocks, config.n_heads) == (64, 2, 4)
    assert config.model_length == 32
    config.num_hidden_layers = 3
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["n_blocks"] == 3
    assert not set(MDLMConfig.attribute_map) & set(saved)
    assert MDLMConfig(hidden_dim=48, hidden_size=48).hidden_dim == 48
    with pytest.raises(ValueError, match=r"hidden_size .*hidden_dim"):
        MDLMConfig(hidden_dim=64, hidden_size=128)
