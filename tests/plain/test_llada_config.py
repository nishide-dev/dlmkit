"""The configuration of LLaDA under the publishers' field names.

Its arguments fall in four groups: the publishers' fields (read, checked and
refused unless at the implemented value, or ignored, by the rules of the
conversion of a published configuration); the arguments transformers adds
while loading; the fields its own save writes that a publisher's file lacks;
and everything else, refused. The same dictionaries go to the conversion
(``llada_config_from_published``) and to the new class through a file read
by ``AutoConfig.from_pretrained``.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig

from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.llada._plain_configuration import (
    LOADING_FIELDS,
    SAVED_FIELDS,
    LLaDAConfig,
)
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.llada.published import (
    _LLADA_IGNORED,
    _LLADA_READ,
    _LLADA_REFUSED,
    llada_config_from_published,
)
from tests.models.ports.test_ports import (
    LLADA_8B_PUBLISHED,
    _tiny_llada_published,
    _write_published,
)

Register = Callable[[Callable[[], object]], None]

PUBLISHER_FIELDS = _LLADA_READ | set(_LLADA_REFUSED) | _LLADA_IGNORED

# The standard names and the publishers' fields they read and write.
STANDARD_NAMES = {
    "hidden_size": "d_model",
    "num_hidden_layers": "n_layers",
    "num_attention_heads": "n_heads",
    "num_key_value_heads": "n_kv_heads",
    "max_position_embeddings": "max_sequence_length",
    "initializer_range": "init_std",
}


# A small network's sizes, under the publishers' names.
SMALL: dict[str, Any] = {
    "d_model": 32,
    "n_layers": 2,
    "n_heads": 4,
    "mlp_hidden_size": 48,
    "vocab_size": 64,
    "embedding_size": 64,
    "mask_token_id": 63,
    "pad_token_id": 0,
    "eos_token_id": 0,
    "max_sequence_length": 32,
}


def _write(directory: Path, config: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def _from_file(directory: Path, config: dict[str, Any]) -> Any:
    return AutoConfig.from_pretrained(_write(directory, config))


def _other(value: object) -> object:
    """A value other than ``value`` of a plausible kind."""
    if isinstance(value, bool):
        return not value
    if value is None:
        return 1
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 0.1
    return f"{value}-other"


# --- (A) and (D): refused as the conversion refuses -------------------------


@pytest.mark.parametrize("key", sorted(_LLADA_REFUSED))
def test_a_checked_field_at_another_value_is_refused_by_both(
    tmp_path: Path, plain_auto: Register, key: str
) -> None:
    plain_auto(register_plain_models)
    config = {**_tiny_llada_published(), key: _other(_LLADA_REFUSED[key])}
    with pytest.raises(ValueError, match=key) as today:
        llada_config_from_published(config)
    with pytest.raises(ValueError, match=key) as new:
        _from_file(tmp_path, config)
    assert str(new.value) == str(today.value)


def test_an_unknown_field_is_refused_by_both(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = {**_tiny_llada_published(), "new_option": 1}
    with pytest.raises(ValueError, match="new_option") as today:
        llada_config_from_published(config)
    with pytest.raises(ValueError, match="new_option") as new:
        _from_file(tmp_path, config)
    assert str(new.value) == str(today.value)


@pytest.mark.parametrize("published", ["tiny", "8b"])
def test_the_published_files_are_accepted_by_both_with_the_same_network(
    tmp_path: Path, plain_auto: Register, published: str
) -> None:
    plain_auto(register_plain_models)
    config = _tiny_llada_published() if published == "tiny" else LLADA_8B_PUBLISHED
    today = llada_config_from_published(config)
    new = _from_file(tmp_path, config)
    assert type(new) is LLaDAConfig
    for name in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "rms_norm_eps",
        "rope_theta",
        "max_position_embeddings",
        "mask_token_id",
        "rope_full_precision",
        "exact_attention_kernel",
        "initializer_range",
        "pad_token_id",
        "eos_token_id",
        "tie_word_embeddings",
    ):
        assert getattr(new, name) == getattr(today, name), name
    assert new.network_vocab_size == today.vocab_size
    # Every field of the file is kept under its name and value.
    for key, value in config.items():
        if key not in ("_name_or_path", "model_type"):
            assert getattr(new, key) == value, key


def test_the_ignored_fields_take_any_value_in_both(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    for key, value in (
        ("precision", "fp32"),
        ("init_fn", "normal"),
        ("flash_attention", True),
    ):
        config = {**_tiny_llada_published(), key: value}
        llada_config_from_published(config)
        assert getattr(_from_file(tmp_path / key, config), key) == value


# --- (B) the arguments transformers adds while loading -----------------------


# The argument names of each configuration _RecordingConfig builds.
_CALLS: list[set[str]] = []


class _RecordingConfig(LLaDAConfig):
    """The configuration, recording the argument names it is built with."""

    def __init__(self, **kwargs: Any) -> None:
        _CALLS.append(set(kwargs))
        super().__init__(**kwargs)


class _RecordingModel(LLaDAModelLM):
    config_class = _RecordingConfig


# Every argument that PreTrainedConfig.from_dict moves from the keyword
# arguments of from_pretrained into the dictionary it builds the
# configuration from, as of the locked transformers.
LOADING_ARGUMENTS: dict[str, Any] = {
    "attn_implementation": "sdpa",
    "dtype": torch.float32,
    "experts_implementation": None,
    "name_or_path": "somewhere",
    "num_labels": 2,
    "output_attentions": False,
    "torch_dtype": torch.float32,
}


def _added_while_loading(load: Callable[[], object]) -> set[str]:
    _CALLS.clear()
    load()
    published = set(_tiny_llada_published())
    return set().union(*_CALLS) - published


def test_the_loading_fields_are_what_transformers_adds(tmp_path: Path) -> None:
    directory = tmp_path / "published"
    _write_published(directory, "llada")
    assert set(LOADING_ARGUMENTS) == LOADING_FIELDS
    # Each argument of from_pretrained that reaches the configuration's
    # arguments is a loading field, and each loading field reaches them.
    for key, value in LOADING_ARGUMENTS.items():
        added = _added_while_loading(
            lambda key=key, value=value: _RecordingConfig.from_pretrained(
                directory, **{key: value}
            )
        )
        assert added == {key}, key
    # Arguments that from_pretrained does not hand to the configuration.
    assert (
        _added_while_loading(
            lambda: _RecordingConfig.from_pretrained(directory, revision="main")
        )
        == set()
    )
    # The model's from_pretrained hands the configuration's arguments on,
    # except the dtype, which it applies to the model itself.
    cases: list[tuple[dict[str, Any], set[str]]] = [
        ({}, set()),
        ({"dtype": torch.bfloat16}, set()),
        ({"attn_implementation": "sdpa"}, {"attn_implementation"}),
        ({"num_labels": 3}, {"num_labels"}),
    ]
    for arguments, expected in cases:
        added = _added_while_loading(
            lambda arguments=arguments: _RecordingModel.from_pretrained(
                directory, **arguments
            )
        )
        assert added == expected, arguments


# --- (C) the fields DLMKit's own save writes ---------------------------------


def _saved(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "config.json").read_text())


def test_the_saved_fields_are_what_the_save_adds_to_a_published_file(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = _from_file(tmp_path / "published", _tiny_llada_published())
    config.save_pretrained(tmp_path / "config")
    torch.manual_seed(0)
    LLaDAModelLM(config).save_pretrained(tmp_path / "model")
    published = set(_tiny_llada_published())
    assert set(_saved(tmp_path / "model")) - published == SAVED_FIELDS
    # The configuration alone has no dtype until a model is built with it.
    assert set(_saved(tmp_path / "config")) - published == SAVED_FIELDS - {"dtype"}
    # A configuration built from its defaults saves publishers' fields and
    # the same additions only.
    LLaDAModelLM(LLaDAConfig(**SMALL)).save_pretrained(tmp_path / "defaults")
    assert set(_saved(tmp_path / "defaults")) - PUBLISHER_FIELDS == SAVED_FIELDS


def test_a_saved_configuration_reads_back_with_every_field_equal(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = _from_file(tmp_path / "published", _tiny_llada_published())
    config.save_pretrained(tmp_path / "saved")
    again = AutoConfig.from_pretrained(tmp_path / "saved")
    assert type(again) is LLaDAConfig
    assert {**again.to_dict(), "_name_or_path": None} == {
        **config.to_dict(),
        "_name_or_path": None,
    }
    # The saved file is the published one with the saved fields added.
    saved = _saved(tmp_path / "saved")
    published = _tiny_llada_published()
    assert set(saved) == set(published) | (SAVED_FIELDS - {"dtype"})
    for key, value in published.items():
        if key != "transformers_version":
            assert saved[key] == value, key


# --- the difference with the conversion (B and C in a publisher's file) ------

# A value each field may have in a file; the consequence of accepting it is
# measured separately and reported, not asserted here.
ACCEPTED_ONLY_BY_THE_NEW_CLASS: dict[str, Any] = {
    "attn_implementation": "sdpa",
    "dtype": "bfloat16",
    "exact_attention_kernel": False,
    "experts_implementation": None,
    "name_or_path": "somewhere",
    "num_labels": 2,
    "output_attentions": False,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}


def test_the_listed_keys_are_the_loading_and_saved_fields() -> None:
    assert set(ACCEPTED_ONLY_BY_THE_NEW_CLASS) == LOADING_FIELDS | SAVED_FIELDS


@pytest.mark.parametrize("key", sorted(ACCEPTED_ONLY_BY_THE_NEW_CLASS))
def test_a_loading_or_saved_field_in_a_publisher_file_is_refused_today_and_accepted(
    tmp_path: Path, plain_auto: Register, key: str
) -> None:
    plain_auto(register_plain_models)
    config = {**_tiny_llada_published(), key: ACCEPTED_ONLY_BY_THE_NEW_CLASS[key]}
    with pytest.raises(ValueError, match="does not know"):
        llada_config_from_published(config)
    assert type(_from_file(tmp_path, config)) is LLaDAConfig


def test_tied_word_embeddings_are_refused_by_both(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = {**_tiny_llada_published(), "tie_word_embeddings": True}
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        llada_config_from_published(config)
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        _from_file(tmp_path, config)
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        LLaDAConfig(tie_word_embeddings=True)


# --- transformers' standard names --------------------------------------------


def test_the_standard_names_read_the_publishers_fields() -> None:
    config = LLaDAConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_sequence_length=16,
        init_std=0.05,
        mlp_hidden_size=None,
        mlp_ratio=3,
        embedding_size=None,
        vocab_size=64,
        mask_token_id=63,
    )
    for standard, field in STANDARD_NAMES.items():
        assert getattr(config, standard) == getattr(config, field), standard
    assert config.intermediate_size == 3 * 32
    assert config.network_vocab_size == 64
    with_hidden = LLaDAConfig(
        d_model=32, n_heads=4, mlp_hidden_size=48, vocab_size=64, mask_token_id=63
    )
    assert with_hidden.intermediate_size == 48


def test_the_standard_names_as_arguments_are_saved_as_the_publishers_fields(
    tmp_path: Path,
) -> None:
    config = LLaDAConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        initializer_range=0.05,
        vocab_size=64,
        embedding_size=64,
        mask_token_id=63,
    )
    expected = {
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "max_sequence_length": 16,
        "init_std": 0.05,
    }
    for field, value in expected.items():
        assert getattr(config, field) == value, field
    config.save_pretrained(tmp_path)
    saved = _saved(tmp_path)
    assert not set(STANDARD_NAMES) & set(saved)
    assert {field: saved[field] for field in expected} == expected
    # Setting a standard name writes the publisher's field.
    config.hidden_size = 64
    assert config.d_model == 64
    assert "hidden_size" not in config.to_dict()


def test_a_standard_name_and_its_field_with_different_values_are_refused() -> None:
    with pytest.raises(ValueError, match="hidden_size"):
        LLaDAConfig(d_model=32, hidden_size=64, n_heads=4)
    # The same value is accepted.
    assert LLaDAConfig(d_model=32, hidden_size=32, n_heads=4).d_model == 32
    # Also in a subclass with an __init__ of its own.
    assert _RecordingConfig(hidden_size=32, n_heads=4).d_model == 32


def test_intermediate_size_is_not_an_argument() -> None:
    # It is derived from mlp_hidden_size or mlp_ratio, and not stored.
    with pytest.raises(ValueError, match="intermediate_size"):
        LLaDAConfig(intermediate_size=48)


# --- the checks of the values ------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        ({"d_model": 30, "n_heads": 4}, ValueError, "even"),
        ({"n_heads": 32, "n_kv_heads": 5}, ValueError, "n_kv_heads"),
        ({"d_model": 0}, ValueError, "d_model"),
        ({"d_model": 32.0}, TypeError, "d_model"),
        ({"mask_token_id": 126464}, ValueError, "mask_token_id"),
        ({"embedding_size": 64, "mask_token_id": 64}, ValueError, "mask_token_id"),
        ({"rope_theta": 0.0}, ValueError, "rope_theta"),
        ({"init_std": True}, TypeError, "init_std"),
        ({"rope_full_precision": 1}, TypeError, "rope_full_precision"),
        ({"exact_attention_kernel": "yes"}, TypeError, "exact_attention_kernel"),
        ({"pad_token_id": 1.5}, TypeError, "pad_token_id"),
    ],
)
def test_out_of_range_values_are_refused(
    arguments: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        LLaDAConfig(**arguments)


def test_the_defaults_are_the_published_8b_values() -> None:
    config = LLaDAConfig()
    for key in _LLADA_READ:
        assert getattr(config, key) == LLADA_8B_PUBLISHED[key], key
    assert config.model_type == "llada"
    assert config.exact_attention_kernel is True
    assert config.tie_word_embeddings is False
