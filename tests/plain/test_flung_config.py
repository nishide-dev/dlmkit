"""The configuration of FLUNG 8B under the publisher's names.

Its arguments fall in three groups: the publisher's fields (read, checked and
refused unless at the implemented value, or ignored); the arguments
transformers adds while loading; and everything else, refused. The files are
read by ``AutoConfig.from_pretrained``.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models.flung._plain_configuration import (
    _IGNORED,
    _READ,
    _REFUSED,
    TRANSFORMERS_FIELDS,
    FlungConfig,
)
from dlmkit.models.flung._plain_modeling import FlungModel
from tests.models.ports import flung_cases as cases
from tests.models.ports.test_flung_published import (
    PUBLISHED,
    published_config,
    write_published,
)

PUBLISHER_FIELDS = _READ | {"embed_rep_dim"} | set(_REFUSED) | _IGNORED


def _from_file(directory: Path, config: dict[str, Any]) -> Any:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return AutoConfig.from_pretrained(directory)


def _sizes(config: Any) -> dict[str, int]:
    """The network's sizes, by the standard names."""
    return {
        name: getattr(config, name)
        for name in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
        )
    }


def _sizes_of(file: dict[str, Any]) -> dict[str, int]:
    """``_sizes`` for a published file: the MLP is 8/3 of the width rounded up
    to a multiple of 64, and a field the file lacks has the 8B's value."""
    published = {**PUBLISHED, **file}
    width = published["d_model"]
    return {
        "vocab_size": published["vocab_size"],
        "hidden_size": width,
        "num_hidden_layers": published["depth"],
        "num_attention_heads": published["n_heads"],
        "intermediate_size": 64 * -(-int(width * published["swiglu_mult"]) // 64),
    }


def _comparable(config: Any) -> dict[str, Any]:
    return {**config.to_dict(), "_name_or_path": None}


# --- what is refused -------------------------------------------------------------

REFUSED_VALUES: list[tuple[str, object]] = [
    ("rep_mode", "simplex"),
    ("input_norm", "layernorm"),
    ("mlp_type", "gelu"),
    ("linear_bias", True),
    ("self_conditioning", False),
    ("flow_map", False),
    ("attn_backend", "flex"),
    ("dropout", 0.1),
    ("tie_word_embeddings", True),
    ("time_embed_dim", 128),
    ("rope_theta", 500000.0),
    ("embed_scale", 1.0),
    ("eos_token_id", 151645),
    ("pad_token_id", 0),
    ("sampler_fixed", {**PUBLISHED["sampler_fixed"], "t_min": 0.001}),
    ("generation_defaults", {**PUBLISHED["generation_defaults"], "steps": 32}),
    ("embed_rep_dim", 32),
    ("new_option", 1),
]


def test_the_refused_values_cover_every_checked_field() -> None:
    assert set(_REFUSED) <= {key for key, _ in REFUSED_VALUES}


@pytest.mark.parametrize(("key", "value"), REFUSED_VALUES)
def test_a_value_that_is_not_implemented_is_refused_with_its_message(
    tmp_path: Path, key: str, value: object
) -> None:
    config = {**published_config(), key: value}
    with pytest.raises(ValueError, match=key) as error:
        _from_file(tmp_path, config)
    # The implemented value is the published one.
    message = f"has {key} = {value!r}; the port implements only {PUBLISHED.get(key)!r}"
    if key == "embed_rep_dim":
        message = (
            "has embed_rep_dim = 32 and d_model = 64; the port implements only a "
            "state as wide as the hidden states (no input projection)"
        )
    elif key == "new_option":
        message = (
            "has fields the port does not know: ['new_option']; they may change "
            "the network"
        )
    assert str(error.value) == f"the published configuration {message}"
    with pytest.raises(ValueError, match=key):
        FlungConfig(**{key: value})


@pytest.mark.parametrize(
    ("fields", "error", "match"),
    [
        ({"d_model": 60, "embed_rep_dim": 60, "n_heads": 8}, ValueError, "divisible"),
        ({"d_model": 60, "embed_rep_dim": 60, "n_heads": 4}, ValueError, "even"),
        ({"depth": 0}, ValueError, "num_layers"),
        ({"depth": 1.5}, TypeError, "num_layers"),
        ({"vocab_size": 1}, ValueError, "vocab_size"),
        ({"swiglu_mult": 0.0}, ValueError, "intermediate_size"),
    ],
)
def test_a_size_out_of_range_is_refused(
    tmp_path: Path,
    fields: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    config = {**published_config(), **fields}
    with pytest.raises(error, match=match):
        _from_file(tmp_path, config)


# --- accepted ------------------------------------------------------------------


@pytest.mark.parametrize("published", ["tiny", "8b"])
def test_the_published_files_are_accepted_with_their_values(
    tmp_path: Path, published: str
) -> None:
    config = published_config() if published == "tiny" else PUBLISHED
    new = _from_file(tmp_path, config)
    assert type(new) is FlungConfig
    assert _sizes(new) == _sizes_of(config)
    # The file's dtype is transformers' to read.
    assert new.dtype == torch.bfloat16
    # Every other field of the file is kept under its name and value.
    changed = {"dtype", "torch_dtype", "id2label", "_name_or_path"}
    for key, value in config.items():
        if key not in changed | {"transformers_version"}:
            assert getattr(new, key) == value, key
    assert new.id2label == {0: "LABEL_0", 1: "LABEL_1"}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("embed_init", "normal"),
        ("trunk_init", "xavier"),
        ("zero_init_head", False),
        ("freeze_embed", True),
        ("gradient_checkpointing", True),
        ("mlp_ratio", 3),
        ("onehot_scale", 2.0),
        ("chunk_size_feed_forward", 1),
        ("return_dict", False),
    ],
)
def test_an_ignored_field_takes_any_value(
    tmp_path: Path, key: str, value: object
) -> None:
    config = {**published_config(), key: value}
    new = _from_file(tmp_path, config)
    assert getattr(new, key) == value
    assert _sizes(new) == _sizes(FlungConfig.from_dict(published_config()))
    model = FlungModel(new)
    assert not any(getattr(m, "gradient_checkpointing", False) for m in model.modules())


@pytest.mark.parametrize("key", ["sampler_fixed", "generation_defaults"])
def test_a_null_generation_field_stands_for_the_published_values(
    tmp_path: Path, key: str
) -> None:
    config = {**published_config(), key: None}
    new = _from_file(tmp_path / "file", config)
    FlungModel(new).config.save_pretrained(tmp_path / "saved")
    assert _comparable(AutoConfig.from_pretrained(tmp_path / "saved")) == (
        _comparable(new)
    )


@pytest.mark.parametrize("key", sorted(PUBLISHER_FIELDS - {"model_type"}))
def test_an_absent_field_takes_the_published_value(tmp_path: Path, key: str) -> None:
    config = {k: v for k, v in PUBLISHED.items() if k != key}
    assert _sizes(_from_file(tmp_path, config)) == _sizes_of({})


def test_an_absent_embedding_width_of_a_file_is_the_publishers_default(
    tmp_path: Path,
) -> None:
    """3584 whatever ``d_model`` is, in a file; ``d_model`` in code."""
    config = {k: v for k, v in published_config().items() if k != "embed_rep_dim"}
    with pytest.raises(ValueError, match="embed_rep_dim = 3584"):
        _from_file(tmp_path, config)
    assert FlungConfig(d_model=128, n_heads=2).embed_rep_dim == 128


# As of the locked transformers: what the loading adds that the published file
# has not.
ADDED_WHILE_LOADING: dict[str, Any] = {
    "attn_implementation": "sdpa",
    "experts_implementation": None,
    "fusion_config": {"patch_embeddings": True},
    "name_or_path": "somewhere",
    "num_labels": 2,
    "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {}}},
}


def test_the_listed_keys_are_the_transformers_fields() -> None:
    assert set(ADDED_WHILE_LOADING) == TRANSFORMERS_FIELDS
    assert not PUBLISHER_FIELDS & TRANSFORMERS_FIELDS
    assert set(PreTrainedConfig().to_dict()) <= PUBLISHER_FIELDS | TRANSFORMERS_FIELDS


@pytest.mark.parametrize("key", sorted(ADDED_WHILE_LOADING))
def test_a_loading_field_is_accepted(tmp_path: Path, key: str) -> None:
    config = {**published_config(), key: ADDED_WHILE_LOADING[key]}
    FlungModel(_from_file(tmp_path, config))


def test_the_field_that_trainer_writes_is_refused(tmp_path: Path) -> None:
    """transformers' ``Trainer`` sets ``use_cache`` on the configuration of any
    model it is given. This configuration does not know the field: a save that
    states it is written and cannot be read back. Pins today's behaviour, a
    known limitation of a model that is for inference only."""
    for value in (False, True):
        with pytest.raises(ValueError, match=r"does not know.*use_cache"):
            FlungConfig(use_cache=value)
    config = FlungConfig()
    config.use_cache = False
    config.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["use_cache"] is False
    for read in (FlungConfig, AutoConfig):
        with pytest.raises(ValueError, match=r"does not know.*use_cache"):
            read.from_pretrained(tmp_path)


# --- saving ----------------------------------------------------------------------


def test_the_save_keeps_every_field_of_a_published_file(tmp_path: Path) -> None:
    config = _from_file(tmp_path / "published", PUBLISHED)
    config.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    assert saved["model_type"] == "flung"
    # What the save leaves out: the fields that name the file, the older name
    # of dtype, and transformers' own at their defaults.
    left_out = set(PUBLISHED) - set(saved)
    default = PreTrainedConfig().to_dict()
    for key in left_out - {"_name_or_path", "torch_dtype"}:
        assert PUBLISHED[key] == default[key] or key == "id2label", key
    for key in (_READ | set(_REFUSED) | {"embed_rep_dim", "dtype"}) & set(PUBLISHED):
        assert saved[key] == PUBLISHED[key], key
    assert set(saved) <= set(PUBLISHED)
    again = AutoConfig.from_pretrained(tmp_path / "saved")
    assert type(again) is FlungConfig
    assert _comparable(again) == _comparable(config)


# --- built in code ---------------------------------------------------------------


def test_the_defaults_are_the_published_values(tmp_path: Path) -> None:
    config = FlungConfig()
    for key in _READ | {"embed_rep_dim", "tie_word_embeddings"}:
        assert getattr(config, key) == PUBLISHED[key], key
    assert _sizes(config) == {
        "vocab_size": 151936,
        "hidden_size": 3584,
        "num_hidden_layers": 34,
        "num_attention_heads": 56,
        "intermediate_size": 9600,
    }
    config.save_pretrained(tmp_path)
    assert _comparable(FlungConfig.from_pretrained(tmp_path)) == _comparable(config)


def test_the_standard_names_read_and_write_the_publishers_fields(
    tmp_path: Path,
) -> None:
    config = FlungConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4)
    assert (config.d_model, config.depth, config.n_heads) == (64, 2, 4)
    config.num_hidden_layers = 3
    assert config.depth == 3
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["depth"] == 3
    assert not {"hidden_size", "num_hidden_layers", "intermediate_size"} & set(saved)
    assert FlungConfig(d_model=64, hidden_size=64, n_heads=4).d_model == 64
    with pytest.raises(ValueError, match=r"hidden_size .*d_model"):
        FlungConfig(d_model=64, hidden_size=128)


# --- values set after construction -----------------------------------------------

MUTATIONS: dict[str, tuple[Callable[[Any], None], str]] = {
    "assign_mode": (lambda c: setattr(c, "rep_mode", "simplex"), "rep_mode"),
    "assign_tie": (lambda c: setattr(c, "tie_word_embeddings", True), "tie_word"),
    "assign_width": (lambda c: setattr(c, "d_model", 128), "embed_rep_dim"),
    "assign_heads": (lambda c: setattr(c, "n_heads", 5), "divisible"),
    "update_unknown": (lambda c: c.update({"new_option": 1}), "new_option"),
}


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_a_configuration_changed_into_a_refused_state_builds_no_model(
    mutation: str,
) -> None:
    change, match = MUTATIONS[mutation]
    config = FlungConfig.from_dict(published_config())
    FlungModel(config)
    change(config)
    with pytest.raises(ValueError, match=match):
        config.check()
    with pytest.raises(ValueError, match=match):
        FlungModel(config)


@pytest.mark.parametrize(
    "override", [{"rep_mode": "simplex"}, {"dropout": 0.5}, {"embed_scale": 1.0}]
)
def test_an_override_at_loading_is_refused_when_the_model_is_built(
    tmp_path: Path, override: dict[str, Any]
) -> None:
    write_published(tmp_path)
    (key,) = override
    for load in (FlungModel, AutoModel):
        with pytest.raises(ValueError, match=key):
            load.from_pretrained(tmp_path, **override)


def test_another_attention_implementation_is_refused(tmp_path: Path) -> None:
    write_published(tmp_path)
    with pytest.raises(ValueError, match="attn_implementation='eager'"):
        FlungModel.from_pretrained(tmp_path, attn_implementation="eager")


def test_the_sizes_of_every_recorded_setting_are_read() -> None:
    for setting in cases.SETTINGS:
        config = FlungConfig.from_dict(published_config(setting))
        assert _sizes(config) == {
            "vocab_size": setting.vocab,
            "hidden_size": setting.hidden,
            "num_hidden_layers": setting.layers,
            "num_attention_heads": setting.heads,
            "intermediate_size": setting.sizes()["intermediate_size"],
        }
