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
from transformers import AutoConfig, AutoModel

from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.llada._plain_configuration import (
    DLMKIT_FIELDS,
    TRANSFORMERS_FIELDS,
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


# --- (B) the fields of transformers' own configuration ----------------------

# As of the locked transformers: what PreTrainedConfig().to_dict() has (but
# the publishers' fields among it: architectures, model_type,
# transformers_version, _name_or_path), and the arguments that from_dict
# moves from from_pretrained's keyword arguments into the configuration's.
EXPECTED_TRANSFORMERS_FIELDS = {
    "chunk_size_feed_forward",
    "dtype",
    "id2label",
    "is_encoder_decoder",
    "label2id",
    "output_attentions",
    "output_hidden_states",
    "problem_type",
    "return_dict",
    "attn_implementation",
    "experts_implementation",
    "name_or_path",
    "num_labels",
    "torch_dtype",
    "quantization_config",
    "fusion_config",
}


def test_the_transformers_fields_are_pinned() -> None:
    # A transformers version that changes them is noticed here.
    assert TRANSFORMERS_FIELDS == EXPECTED_TRANSFORMERS_FIELDS
    assert {"exact_attention_kernel", "tie_word_embeddings"} == DLMKIT_FIELDS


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
    assert set(LOADING_ARGUMENTS) <= TRANSFORMERS_FIELDS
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
    assert set(_saved(tmp_path / "model")) - published == DLMKIT_FIELDS | {"dtype"}
    # The configuration alone has no dtype until a model is built with it.
    assert set(_saved(tmp_path / "config")) - published == DLMKIT_FIELDS
    # A configuration built from its defaults saves publishers' fields and
    # the same additions only.
    LLaDAModelLM(LLaDAConfig(**SMALL)).save_pretrained(tmp_path / "defaults")
    assert set(_saved(tmp_path / "defaults")) - PUBLISHER_FIELDS == DLMKIT_FIELDS | {
        "dtype"
    }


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
    assert set(saved) == set(published) | DLMKIT_FIELDS
    for key, value in published.items():
        if key != "transformers_version":
            assert saved[key] == value, key


# --- the difference with the conversion (B and C in a publisher's file) ------

# A value each field may have in a file; the consequence of accepting it is
# measured separately and reported, not asserted here.
ACCEPTED_ONLY_BY_THE_NEW_CLASS: dict[str, Any] = {
    "attn_implementation": "sdpa",
    "chunk_size_feed_forward": 2,
    "dtype": "bfloat16",
    "exact_attention_kernel": False,
    "experts_implementation": None,
    "fusion_config": {"patch_embeddings": True},
    "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {}}},
    "id2label": {"0": "a", "1": "b"},
    "is_encoder_decoder": True,
    "label2id": {"a": 0, "b": 1},
    "name_or_path": "somewhere",
    "num_labels": 5,
    "output_attentions": True,
    "output_hidden_states": True,
    "problem_type": "regression",
    "return_dict": False,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}


def test_the_listed_keys_are_the_transformers_and_dlmkit_fields() -> None:
    assert set(ACCEPTED_ONLY_BY_THE_NEW_CLASS) == TRANSFORMERS_FIELDS | DLMKIT_FIELDS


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
        ({"mask_token_id": None}, TypeError, "mask_token_id"),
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


# --- values set after construction -------------------------------------------

# Changes that transformers or a user may make to a built configuration, and
# the field each makes refused or inconsistent.
MUTATIONS: dict[str, tuple[Callable[[LLaDAConfig], None], str]] = {
    "assign_checked_field": (
        lambda c: setattr(c, "weight_tying", True),
        "weight_tying",
    ),
    "assign_tie": (lambda c: setattr(c, "tie_word_embeddings", True), "tie_word"),
    "assign_standard_name": (lambda c: setattr(c, "hidden_size", 30), "d_model"),
    "update_heads": (lambda c: c.update({"n_heads": 5}), "n_heads"),
    "update_unknown": (lambda c: c.update({"new_option": 1}), "new_option"),
    "assign_mask": (lambda c: setattr(c, "mask_token_id", 64), "mask_token_id"),
}


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_a_configuration_changed_into_a_refused_state_builds_no_model(
    tmp_path: Path, mutation: str
) -> None:
    change, match = MUTATIONS[mutation]
    config = LLaDAConfig.from_pretrained(_write(tmp_path, _tiny_llada_published()))
    LLaDAModelLM(config)
    change(config)
    with pytest.raises(ValueError, match=match):
        LLaDAModelLM(config)
    with pytest.raises(ValueError, match=match):
        config.check()


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"weight_tying": True}, "weight_tying"),
        ({"tie_word_embeddings": True}, "tie_word"),
        ({"hidden_size": 30}, "d_model"),
        ({"rope": False}, "rope"),
    ],
)
def test_an_override_at_loading_is_refused_when_the_model_is_built(
    tmp_path: Path, plain_auto: Register, override: dict[str, Any], match: str
) -> None:
    plain_auto(register_plain_models)
    directory = tmp_path / "published"
    _write_published(directory, "llada")
    # transformers sets these on the built configuration.
    config = LLaDAConfig.from_pretrained(directory, **override)
    with pytest.raises(ValueError, match=match):
        LLaDAModelLM(config)
    with pytest.raises(ValueError, match=match):
        LLaDAModelLM.from_pretrained(directory, **override)
    with pytest.raises(ValueError, match=match):
        AutoModel.from_pretrained(directory, **override)


def test_a_checked_field_changed_at_loading_is_refused_as_in_a_file(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "published"
    _write_published(directory, "llada")
    with pytest.raises(ValueError) as in_file:
        LLaDAConfig(**{**_tiny_llada_published(), "weight_tying": True})
    with pytest.raises(ValueError) as at_loading:
        LLaDAModelLM.from_pretrained(directory, weight_tying=True)
    assert str(at_loading.value) == str(in_file.value)


# --- the configuration reads its own serialised forms ------------------------


def test_the_configuration_reads_its_full_dictionary() -> None:
    config = LLaDAConfig(**SMALL)
    again = LLaDAConfig.from_dict(config.to_dict())
    assert again.to_dict() == config.to_dict()
    published = LLaDAConfig.from_dict(_tiny_llada_published())
    assert LLaDAConfig.from_dict(published.to_dict()).to_dict() == published.to_dict()


@pytest.mark.parametrize(
    "arguments",
    [
        {"num_labels": 5},
        {"output_hidden_states": True},
        {"return_dict": False},
        {"problem_type": "regression"},
        {"output_attentions": True},
        {"chunk_size_feed_forward": 2},
    ],
)
def test_a_save_with_base_fields_reads_back(
    tmp_path: Path, plain_auto: Register, arguments: dict[str, Any]
) -> None:
    plain_auto(register_plain_models)
    config = LLaDAConfig(**SMALL, **arguments)
    config.save_pretrained(tmp_path)
    again = AutoConfig.from_pretrained(tmp_path)
    assert {**again.to_dict(), "_name_or_path": ""} == {
        **config.to_dict(),
        "_name_or_path": "",
    }


# --- a standard name and its field, both given -------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {"d_model": 4096, "hidden_size": 2048},
        {"n_layers": 32, "num_hidden_layers": 2},
        {"d_model": 32, "n_heads": 4, "n_kv_heads": None, "num_key_value_heads": 2},
        {"init_std": 0.02, "initializer_range": 0.05},
    ],
)
def test_a_standard_name_given_with_its_field_at_another_value_is_refused(
    arguments: dict[str, Any],
) -> None:
    standard = next(key for key in arguments if key in STANDARD_NAMES)
    with pytest.raises(ValueError, match=standard):
        LLaDAConfig(**arguments)


def test_an_explicit_none_for_the_key_value_heads_means_the_query_heads() -> None:
    config = LLaDAConfig(d_model=32, n_heads=4, n_kv_heads=None)
    assert config.n_kv_heads == 4


# --- fields a publisher's file must have -------------------------------------

# The fields the conversion requires (it indexes them), with the alternatives
# it reads first.
REQUIRED = (
    "d_model",
    "n_layers",
    "n_heads",
    "rms_norm_eps",
    "rope_theta",
    "max_sequence_length",
    "mask_token_id",
)


@pytest.mark.parametrize("key", REQUIRED)
def test_a_file_without_a_required_field_is_refused_by_both(
    tmp_path: Path, plain_auto: Register, key: str
) -> None:
    plain_auto(register_plain_models)
    config = {k: v for k, v in _tiny_llada_published().items() if k != key}
    with pytest.raises(KeyError):
        llada_config_from_published(config)
    with pytest.raises(ValueError, match=key):
        _from_file(tmp_path, config)


@pytest.mark.parametrize(
    ("missing", "required"),
    [
        (("mlp_hidden_size", "mlp_ratio"), "mlp_ratio"),
        (("embedding_size", "vocab_size"), "vocab_size"),
    ],
)
def test_a_file_without_either_alternative_is_refused_by_both(
    tmp_path: Path, plain_auto: Register, missing: tuple[str, str], required: str
) -> None:
    plain_auto(register_plain_models)
    config = {k: v for k, v in _tiny_llada_published().items() if k not in missing}
    with pytest.raises(KeyError):
        llada_config_from_published(config)
    with pytest.raises(ValueError, match=required):
        _from_file(tmp_path, config)
    # Either one alone is enough, in both.
    for kept in missing:
        alone = {**config, kept: _tiny_llada_published()[kept]}
        llada_config_from_published(alone)
        _from_file(tmp_path / kept, alone)


@pytest.mark.parametrize(
    "key",
    ["n_kv_heads", "rope_full_precision", "init_std", "pad_token_id", "eos_token_id"],
)
def test_an_optional_field_missing_from_a_file_takes_the_conversions_value(
    tmp_path: Path, plain_auto: Register, key: str
) -> None:
    plain_auto(register_plain_models)
    config = {k: v for k, v in _tiny_llada_published().items() if k != key}
    today = llada_config_from_published(config)
    new = _from_file(tmp_path, config)
    for name in (
        "num_key_value_heads",
        "rope_full_precision",
        "initializer_range",
        "pad_token_id",
        "eos_token_id",
    ):
        assert getattr(new, name) == getattr(today, name), name


def test_a_configuration_built_in_code_takes_the_8b_defaults() -> None:
    # transformers builds configurations without arguments (cls()).
    assert LLaDAConfig().rope_theta == 500000.0
    assert LLaDAConfig(d_model=32, n_heads=4).rope_theta == 500000.0


# --- fields transformers attaches while loading ------------------------------

# transformers 5.26.0 sets these on the configuration between building it and
# building the model, in PreTrainedModel.from_pretrained:
# quantization_config in quantizers/auto.py get_hf_quantizer (lines 357-363),
# fusion_config in modeling_utils.py (lines 4411-4413); both stay in
# to_dict(). The others it sets there (distributed_config,
# _attn_implementation, _experts_implementation, name_or_path, dtype) are
# removed by to_dict() or are base fields.
ATTACHED_WHILE_LOADING = {"quantization_config", "fusion_config"}

QUANTIZATION = {"quant_method": "torchao", "quant_type": {"default": {}}}


def test_the_fields_attached_while_loading_are_accepted() -> None:
    assert ATTACHED_WHILE_LOADING <= TRANSFORMERS_FIELDS


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("quantization_config", QUANTIZATION),
        ("fusion_config", {"patch_embeddings": True}),
    ],
)
def test_a_configuration_with_a_field_attached_while_loading_builds_a_model(
    tmp_path: Path, plain_auto: Register, key: str, value: dict[str, Any]
) -> None:
    """Only that the configuration is not refused; whether a quantization
    method works with this network is not checked here."""
    plain_auto(register_plain_models)
    config = LLaDAConfig(**SMALL)
    setattr(config, key, value)
    LLaDAModelLM(config)
    config.save_pretrained(tmp_path)
    assert _saved(tmp_path)[key] == value
    again = AutoConfig.from_pretrained(tmp_path)
    assert getattr(again, key) == value
    LLaDAModelLM(again)


def test_a_fusion_config_given_at_loading_reaches_the_model(tmp_path: Path) -> None:
    # transformers sets it on the configuration before it builds the model.
    # LLaDA has no patch embeddings, so nothing is fused.
    directory = tmp_path / "published"
    state, _ = _write_published(directory, "llada")
    model = LLaDAModelLM.from_pretrained(
        directory, fusion_config={"patch_embeddings": True}
    )
    assert model.config.fusion_config == {"patch_embeddings": True}
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name]), name


# --- the boundary of the checks ----------------------------------------------


def test_a_field_that_to_dict_drops_is_not_seen_by_the_check() -> None:
    # Refused as an argument, but transformers removes it from to_dict(),
    # which is what the check examines.
    with pytest.raises(ValueError, match="_commit_hash"):
        LLaDAConfig(**SMALL, _commit_hash="abc")
    config = LLaDAConfig(**SMALL)
    config._commit_hash = "abc"
    config.check()
    LLaDAModelLM(config)


def test_a_configuration_changed_and_saved_without_a_model_is_refused_on_reading(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = LLaDAConfig.from_pretrained(
        _write(tmp_path / "file", _tiny_llada_published())
    )
    config.weight_tying = True
    config.save_pretrained(tmp_path / "saved")
    assert _saved(tmp_path / "saved")["weight_tying"] is True
    with pytest.raises(ValueError, match="weight_tying"):
        AutoConfig.from_pretrained(tmp_path / "saved")


def test_a_live_models_changed_configuration_is_saved_and_refused_on_reading(
    tmp_path: Path, plain_auto: Register
) -> None:
    """Nothing checks a built model's configuration again: the change is
    saved without an error, and the save is refused when it is read."""
    plain_auto(register_plain_models)
    model = LLaDAModelLM(LLaDAConfig(**SMALL))
    model.config.weight_tying = True
    model.config.rope_theta = 10000.0
    model.save_pretrained(tmp_path / "changed")
    with pytest.raises(ValueError, match="weight_tying"):
        AutoModel.from_pretrained(tmp_path / "changed")
    # A replaced configuration is saved as it is, too.
    model.config = LLaDAConfig(**{**SMALL, "rope_theta": 1000.0})
    model.save_pretrained(tmp_path / "replaced")
    assert _saved(tmp_path / "replaced")["rope_theta"] == 1000.0
    # A valid change is read back without an error, though the weights were
    # not trained with it: the save then misdescribes them.
    again = AutoModel.from_pretrained(tmp_path / "replaced")
    assert again.config.rope_theta == 1000.0


# --- the alternatives, as the conversion selects them ------------------------


@pytest.mark.parametrize(
    ("unused", "value"),
    [("vocab_size", 0), ("mlp_ratio", 0), ("vocab_size", None), ("mlp_ratio", "x")],
)
def test_the_unused_alternative_is_not_checked_as_in_the_conversion(
    tmp_path: Path, plain_auto: Register, unused: str, value: object
) -> None:
    """The conversion takes the first set one of embedding_size and
    vocab_size, and of mlp_hidden_size and mlp_ratio, and reads nothing of
    the other."""
    plain_auto(register_plain_models)
    config = {**_tiny_llada_published(), unused: value}
    today = llada_config_from_published(config)
    new = _from_file(tmp_path, config)
    assert new.network_vocab_size == today.vocab_size
    assert new.intermediate_size == today.intermediate_size


@pytest.mark.parametrize(
    ("first", "second", "value"),
    [("embedding_size", "vocab_size", 64), ("mlp_hidden_size", "mlp_ratio", 3)],
)
def test_an_unset_first_alternative_selects_the_second_as_in_the_conversion(
    tmp_path: Path, plain_auto: Register, first: str, second: str, value: int
) -> None:
    plain_auto(register_plain_models)
    for unset in (None, 0):
        config = {**_tiny_llada_published(), first: unset, second: value}
        today = llada_config_from_published(config)
        new = _from_file(tmp_path / str(unset), config)
        assert new.network_vocab_size == today.vocab_size
        assert new.intermediate_size == today.intermediate_size


# --- the attention implementation --------------------------------------------


def test_another_attention_implementation_is_kept_but_refused_by_the_model(
    tmp_path: Path,
) -> None:
    config = LLaDAConfig(**SMALL, attn_implementation="eager")
    assert config._attn_implementation == "eager"
    with pytest.raises(ValueError, match="eager"):
        LLaDAModelLM(config)
    directory = tmp_path / "published"
    _write_published(directory, "llada")
    with pytest.raises(ValueError, match="eager"):
        LLaDAModelLM.from_pretrained(directory, attn_implementation="eager")
    model = LLaDAModelLM.from_pretrained(directory, attn_implementation="sdpa")
    assert model.config._attn_implementation == "sdpa"
    with pytest.raises(ValueError, match="eager"):
        model.set_attn_implementation("eager")


# --- defaults survive a save -------------------------------------------------


def test_a_configuration_at_its_defaults_saves_every_required_field(
    tmp_path: Path, plain_auto: Register
) -> None:
    # The save writes a diff against transformers' base configuration, not
    # against this class's defaults: every required field is written.
    plain_auto(register_plain_models)
    LLaDAConfig().save_pretrained(tmp_path)
    saved = _saved(tmp_path)
    for key in (*REQUIRED, "mlp_hidden_size", "mlp_ratio", "embedding_size"):
        assert key in saved, key
    again = AutoConfig.from_pretrained(tmp_path)
    assert {**again.to_dict(), "_name_or_path": ""} == {
        **LLaDAConfig().to_dict(),
        "_name_or_path": "",
    }


# --- the selected second alternative, as the conversion computes it ----------

SECOND_VALUES: list[object] = [True, False, 2.0, 2.5, "x", None, 0, -1, 3]


def _outcome(read: Callable[[], Any]) -> tuple[str, object]:
    """``("sizes", (vocabulary, feed-forward width))``, or ``("refused",
    exception type)``."""
    try:
        config = read()
    except (TypeError, ValueError, KeyError) as error:
        return "refused", type(error)
    vocab = getattr(config, "network_vocab_size", None) or config.vocab_size
    return "sizes", (vocab, config.intermediate_size)


@pytest.mark.parametrize(
    ("first", "second"),
    [("mlp_hidden_size", "mlp_ratio"), ("embedding_size", "vocab_size")],
)
@pytest.mark.parametrize("value", SECOND_VALUES, ids=repr)
def test_a_selected_second_alternative_gives_the_conversions_result(
    tmp_path: Path, plain_auto: Register, first: str, second: str, value: object
) -> None:
    plain_auto(register_plain_models)
    config = {**_tiny_llada_published(), first: None, second: value}
    today = _outcome(lambda: llada_config_from_published(config))
    new = _outcome(lambda: _from_file(tmp_path, config))
    # The same sizes, or both refuse with the same exception type (for the
    # values tested; a missing field is refused with another type).
    assert new == today


# --- a supplied second alternative without a model_type ----------------------


def _without(*keys: str, **values: Any) -> dict[str, Any]:
    """The small publisher's fields without ``model_type`` and ``keys``, with
    ``values``."""
    fields = {
        k: v
        for k, v in _tiny_llada_published().items()
        if k not in {"model_type", *keys}
    }
    return {**fields, **values}


# Each pair alone, and both: (fields removed, fields given).
SECOND_ONLY: dict[str, tuple[tuple[str, ...], dict[str, Any]]] = {
    "both": (
        ("mlp_hidden_size", "embedding_size"),
        {"mlp_ratio": 3, "vocab_size": 1000, "mask_token_id": 10},
    ),
    "mlp": (("mlp_hidden_size",), {"mlp_ratio": 3}),
    "vocab": (("embedding_size",), {"vocab_size": 1000, "mask_token_id": 10}),
}


def _sizes(config: Any) -> tuple[int, int]:
    vocab = getattr(config, "network_vocab_size", None) or config.vocab_size
    return vocab, config.intermediate_size


@pytest.mark.parametrize("case", sorted(SECOND_ONLY))
def test_a_supplied_second_alternative_is_selected_on_every_path(
    tmp_path: Path, plain_auto: Register, case: str
) -> None:
    plain_auto(register_plain_models)
    removed, given = SECOND_ONLY[case]
    fields = _without(*removed, **given)
    expected = _sizes(llada_config_from_published(fields))
    assert expected[1] in (96, 48)
    code = LLaDAConfig(**fields)
    assert _sizes(code) == expected
    assert _sizes(LLaDAConfig.from_dict(fields)) == expected
    assert _sizes(LLaDAConfig.from_pretrained(_write(tmp_path, fields))) == expected
    assert _sizes(AutoConfig.for_model("llada", **fields)) == expected
    # What the configuration writes reads back to the same sizes, with and
    # without its model_type.
    written = code.to_dict()
    assert _sizes(LLaDAConfig.from_dict(written)) == expected
    without_type = {k: v for k, v in written.items() if k != "model_type"}
    assert _sizes(LLaDAConfig.from_dict(without_type)) == expected
    code.save_pretrained(tmp_path / "saved")
    assert _sizes(AutoConfig.from_pretrained(tmp_path / "saved")) == expected


def test_the_example_without_a_model_type_has_the_conversions_widths() -> None:
    fields = _without(
        "mlp_hidden_size",
        "embedding_size",
        d_model=32,
        mlp_ratio=3,
        vocab_size=1000,
        mask_token_id=10,
    )
    assert _sizes(llada_config_from_published(fields)) == (1000, 96)
    assert _sizes(LLaDAConfig.from_dict(fields)) == (1000, 96)


def test_the_first_alternatives_default_applies_when_neither_is_supplied() -> None:
    config = LLaDAConfig(d_model=32, n_heads=4)
    assert _sizes(config) == (126464, 12288)


# --- the special token ids, as the conversion treats them ---------------------

# JSON values: the conversion passes ``pad_token_id`` and ``eos_token_id``
# through unchanged (transformers allows a list), and checks ``mask_token_id``.
TOKEN_ID_VALUES: list[Any] = [
    None,
    0,
    5,
    63,
    64,
    126081,
    -1,
    [1, 2],
    [],
    [1, "x"],
    True,
    False,
    1.0,
    2.5,
    "x",
    {"a": 1},
]


def _token_outcome(
    build: Callable[[dict[str, Any]], Any], fields: dict[str, Any], key: str
) -> tuple[Any, ...]:
    try:
        value = getattr(build(fields), key)
    except (TypeError, ValueError, KeyError) as error:
        return ("refused", type(error))
    return ("accepted", type(value), value)


@pytest.mark.parametrize("serialised", [True, False], ids=["model_type", "code"])
@pytest.mark.parametrize("value", TOKEN_ID_VALUES, ids=repr)
@pytest.mark.parametrize("key", ["pad_token_id", "eos_token_id", "mask_token_id"])
def test_a_special_token_id_is_treated_as_the_conversion_treats_it(
    key: str, value: Any, serialised: bool
) -> None:
    fields = {**_tiny_llada_published(), key: value}
    if not serialised:
        del fields["model_type"]
    expected = _token_outcome(llada_config_from_published, fields, key)
    assert _token_outcome(LLaDAConfig.from_dict, fields, key) == expected
    assert _token_outcome(lambda f: LLaDAConfig(**f), fields, key) == expected


@pytest.mark.parametrize("value", [[1, 2], None, 7])
@pytest.mark.parametrize("key", ["pad_token_id", "eos_token_id"])
def test_a_passed_through_token_id_is_saved_and_read_back(
    tmp_path: Path, key: str, value: Any
) -> None:
    config = LLaDAConfig.from_dict({**_tiny_llada_published(), key: value})
    config.save_pretrained(tmp_path)
    assert getattr(LLaDAConfig.from_pretrained(tmp_path), key) == value
    LLaDAModelLM(config)
