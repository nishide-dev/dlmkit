"""The configuration of Dream under the publishers' ``model_type`` and field
names.

Its arguments fall in four groups: (A) the publishers' fields (read, checked
and refused unless at the implemented value, or ignored); (B) the arguments
transformers adds while loading; (C) the fields its own save writes that a
publisher's file lacks; and (D) everything else, refused. The files are read
by ``AutoConfig.from_pretrained``. What the network must read of a file is
stated here (``_expected_fields``), apart from the code.
"""

import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub.errors import (
    StrictDataclassError,
    StrictDataclassFieldValidationError,
)
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models.dream._plain_configuration import (
    _DREAM_IGNORED,
    _DREAM_READ,
    _DREAM_REFUSED,
    DLMKIT_FIELDS,
    TRANSFORMERS_FIELDS,
    DreamConfig,
)
from dlmkit.models.dream._plain_modeling import DreamModel
from tests.support.published_layouts import (
    DREAM_7B_PUBLISHED,
    tiny_dream_published,
    write_published,
)

FULL = "full_attention"

PUBLISHER_FIELDS = _DREAM_READ | set(_DREAM_REFUSED) | _DREAM_IGNORED


def _write(directory: Path, config: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def _from_file(directory: Path, config: dict[str, Any]) -> Any:
    return AutoConfig.from_pretrained(_write(directory, config))


def _saved(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "config.json").read_text())


def _network_fields(config: Any) -> dict[str, Any]:
    """What the network reads of a configuration, as transformers holds it:
    every publishers' field that changes the network, the rotary embedding,
    the layers' types and DLMKit's own fields."""
    names = (_DREAM_READ - {"rope_theta"}) | {
        "rope_parameters",
        "layer_types",
        "sliding_window",
        "use_sliding_window",
        "tie_word_embeddings",
        *DLMKIT_FIELDS,
    }
    return {name: getattr(config, name) for name in sorted(names)}


def _expected_fields(file: dict[str, Any]) -> dict[str, Any]:
    """``_network_fields`` for a published file: its own values, and those of
    transformers' ``Qwen2Config`` for the optional fields it leaves out."""
    layers = file["num_hidden_layers"]
    heads = file["num_attention_heads"]
    kv_heads = file["num_key_value_heads"]
    return {
        "attention_dropout": file.get("attention_dropout", 0.0),
        "bos_token_id": file.get("bos_token_id"),
        "eos_token_id": file.get("eos_token_id"),
        "hidden_act": file["hidden_act"],
        "hidden_size": file["hidden_size"],
        "initializer_range": file.get("initializer_range", 0.02),
        "intermediate_size": file["intermediate_size"],
        "is_causal": False,
        "layer_types": [FULL] * layers,
        "mask_token_id": file["mask_token_id"],
        "max_position_embeddings": file["max_position_embeddings"],
        "max_window_layers": file.get("max_window_layers", 28),
        "num_attention_heads": heads,
        "num_hidden_layers": layers,
        "num_key_value_heads": heads if kv_heads is None else kv_heads,
        "pad_token_id": file.get("pad_token_id"),
        "rms_norm_eps": file["rms_norm_eps"],
        "rope_parameters": {"rope_type": "default", "rope_theta": file["rope_theta"]},
        "shift_logits": True,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "use_sliding_window": False,
        "vocab_size": file["vocab_size"],
    }


# --- (A) and (D): what is refused --------------------------------------------

OTHER_VALUES: dict[str, Any] = {
    "use_sliding_window": True,
    "rope_scaling": {"rope_type": "yarn", "factor": 2.0},
    "use_mrope": True,
    "tie_word_embeddings": True,
}


def test_the_other_values_cover_the_checked_fields() -> None:
    assert set(OTHER_VALUES) == set(_DREAM_REFUSED)


@pytest.mark.parametrize("key", sorted(OTHER_VALUES))
def test_a_checked_field_at_another_value_is_refused_with_its_message(
    tmp_path: Path, key: str
) -> None:
    config = {**tiny_dream_published(), key: OTHER_VALUES[key]}
    with pytest.raises(ValueError, match=key) as error:
        _from_file(tmp_path, config)
    implemented = None if key == "rope_scaling" else False
    assert str(error.value) == (
        f"the published configuration has {key} = {OTHER_VALUES[key]!r}; the port "
        f"implements only {implemented!r}"
    )


# The names transformers gives fields that the publishers' files hold under
# others, or not at all, are unknown like any other name.
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("new_option", 1),
        ("rope_parameters", {"rope_type": "default", "rope_theta": 1000000.0}),
        ("layer_types", ["full_attention", "full_attention"]),
        ("head_dim", 8),
    ],
)
def test_an_unknown_field_is_refused_with_its_message(
    tmp_path: Path, key: str, value: object
) -> None:
    config = {**tiny_dream_published(), key: value}
    with pytest.raises(ValueError, match=key) as error:
        _from_file(tmp_path, config)
    assert str(error.value) == (
        "the published configuration has fields the port does not know: "
        f"['{key}']; they may change the network"
    )


@pytest.mark.parametrize("published", ["tiny", "7b"])
def test_the_published_files_are_accepted_with_their_values(
    tmp_path: Path, published: str
) -> None:
    config = tiny_dream_published() if published == "tiny" else DREAM_7B_PUBLISHED
    new = _from_file(tmp_path, config)
    assert type(new) is DreamConfig
    assert _network_fields(new) == _expected_fields(config)
    # Every field of the file is kept under its name and value, but for the
    # precision, which transformers keeps as dtype, and rope_scaling (None),
    # which transformers deprecates.
    fields = new.to_dict()
    for key, value in config.items():
        if key == "torch_dtype":
            assert fields["dtype"] == value
        elif key == "rope_scaling":
            assert value is None and key not in fields
        elif key not in ("_name_or_path", "transformers_version"):
            assert fields[key] == value, key


# A value of each JSON kind.
SWEEP: tuple[Any, ...] = (
    None, True, False, 0, 1, 3, -1, 2.0, 2.5, "x", [1, 2], {}, {"a": 1},
)  # fmt: skip


def _integer(value: object) -> bool:
    return type(value) is int


def _integer_or_none(value: object) -> bool:
    return value is None or type(value) is int


def _anything(_: object) -> bool:
    return True


# The values of the sweep that each field takes; any other is refused.
TAKES: dict[str, Callable[[Any], bool]] = {
    # Checked: the implemented value alone.
    "rope_scaling": lambda v: v is None,
    "use_mrope": lambda v: v is False or (type(v) is int and v == 0),
    "tie_word_embeddings": lambda v: v is False,
    "use_sliding_window": lambda v: v is False,
    # Read, and typed by transformers' Qwen2Config.
    "attention_dropout": lambda v: type(v) in (int, float),
    "hidden_act": lambda v: type(v) is str,
    "hidden_size": _integer,
    "initializer_range": lambda v: type(v) is float,
    "intermediate_size": _integer,
    "max_position_embeddings": _integer,
    "max_window_layers": _integer,
    "num_attention_heads": _integer,
    # The number of layer types, none for -1, must be the number of layers.
    "num_hidden_layers": lambda v: type(v) is int and v >= 0,
    "num_key_value_heads": _integer_or_none,
    "rms_norm_eps": lambda v: type(v) is float,
    "vocab_size": _integer,
    "bos_token_id": _integer_or_none,
    "pad_token_id": _integer_or_none,
    "eos_token_id": lambda v: _integer_or_none(v) or type(v) is list,
    # Read, and not typed.
    "mask_token_id": _anything,
    "rope_theta": _anything,
    # Not read by the network, but typed by transformers.
    "use_cache": lambda v: type(v) is bool,
    "sliding_window": _integer_or_none,
    "torch_dtype": lambda v: v != "x" and type(v) is not list,
    "_name_or_path": _anything,
    "architectures": _anything,
    "auto_map": _anything,
    "model_type": _anything,
    "transformers_version": _anything,
}


def test_the_table_covers_the_publishers_fields() -> None:
    assert set(TAKES) == PUBLISHER_FIELDS


@pytest.mark.parametrize("key", sorted(PUBLISHER_FIELDS))
def test_each_publishers_field_takes_its_values_and_refuses_the_others(
    key: str,
) -> None:
    refusal: tuple[type[Exception], ...] = (StrictDataclassFieldValidationError,)
    if key in _DREAM_REFUSED:
        refusal = (ValueError, StrictDataclassFieldValidationError)
    elif key == "num_hidden_layers":
        refusal = (StrictDataclassError,)
    elif key == "torch_dtype":
        # transformers' own, while it looks the dtype up.
        refusal = (AttributeError, IndexError)
    for value in SWEEP:
        config = {**tiny_dream_published(), key: value}
        if not TAKES[key](value):
            with pytest.raises(refusal):
                DreamConfig.from_dict(dict(config))
            continue
        new = DreamConfig.from_dict(dict(config))
        expected = _expected_fields(config)
        assert _network_fields(new) == expected, value
        # 1, 1.0 and True are equal in Python and not the same value.
        assert json.dumps(_network_fields(new), sort_keys=True) == json.dumps(
            expected, sort_keys=True
        ), value


def test_the_ignored_fields_are_accepted_at_other_values(tmp_path: Path) -> None:
    for key, value, kept in (
        ("use_cache", False, False),
        # transformers clears the window when use_sliding_window is off. The
        # network reads the field to choose its attention arguments.
        ("sliding_window", 4096, None),
        ("architectures", ["Other"], ["Other"]),
        ("auto_map", {"AutoModel": "other.Other"}, {"AutoModel": "other.Other"}),
    ):
        config = {**tiny_dream_published(), key: value}
        assert getattr(_from_file(tmp_path / key, config), key) == kept, key
    config = {**tiny_dream_published(), "torch_dtype": "float16"}
    assert _from_file(tmp_path / "dtype", config).dtype == torch.float16


# --- (B) the fields of transformers' own configuration ----------------------

# As of the locked transformers: those of the plain LLaDA configuration, but
# for torch_dtype, which the published Dream files have (group A).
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
    "quantization_config",
    "fusion_config",
}


def test_the_transformers_and_dlmkit_fields_are_pinned() -> None:
    assert TRANSFORMERS_FIELDS == EXPECTED_TRANSFORMERS_FIELDS
    assert {"shift_logits", "is_causal"} == DLMKIT_FIELDS
    assert "torch_dtype" in PUBLISHER_FIELDS
    assert not (TRANSFORMERS_FIELDS | DLMKIT_FIELDS) & PUBLISHER_FIELDS


# --- (C) the fields DLMKit's own save writes ---------------------------------


def test_the_save_writes_the_published_file_and_the_listed_fields(
    tmp_path: Path,
) -> None:
    published = tiny_dream_published()
    config = _from_file(tmp_path / "published", published)
    torch.manual_seed(0)
    DreamModel(config).save_pretrained(tmp_path / "model")
    config.save_pretrained(tmp_path / "config")
    for name in ("model", "config"):
        saved = _saved(tmp_path / name)
        # transformers renames torch_dtype to dtype, and rope_scaling, None in
        # the file, is deprecated by transformers and left out; nothing else
        # is lost, and rope_parameters and layer_types are not written.
        assert published["rope_scaling"] is None
        assert set(published) - set(saved) == {"torch_dtype", "rope_scaling"}
        assert set(saved) - set(published) == DLMKIT_FIELDS | {"dtype"}
        for key, value in published.items():
            if key not in ("torch_dtype", "rope_scaling", "transformers_version"):
                assert saved[key] == value, key
        assert saved["model_type"] == "Dream"
        assert saved["shift_logits"] is True
        assert saved["is_causal"] is False


def test_a_save_is_read_as_a_bare_configuration_without_a_warning(
    tmp_path: Path,
) -> None:
    """As transformers' ``Trainer`` reads a checkpoint's ``config.json`` when
    it resumes. The publishers' file itself warns there."""
    published = tiny_dream_published()
    with pytest.warns(FutureWarning, match="`rope_scaling` is deprecated"):
        PreTrainedConfig.from_json_file(
            _write(tmp_path / "published", published) / "config.json"
        )
    DreamConfig.from_dict(published).save_pretrained(tmp_path / "saved")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PreTrainedConfig.from_json_file(tmp_path / "saved" / "config.json")
    assert [str(warning.message) for warning in caught] == []


def test_the_publishers_file_is_read_without_transformers_rope_scaling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """transformers announces the removal of ``rope_scaling``. Simulated here
    by a transformers without the alias that treats the field as one it does
    not know: the publishers' file gives the same configuration and save."""
    published = tiny_dream_published()
    expected = DreamConfig.from_dict(dict(published))
    standard = PreTrainedConfig.convert_rope_params_to_dict

    def without_rope_scaling(self: Any, **kwargs: Any) -> dict[str, Any]:
        unknown = {k: kwargs.pop(k) for k in ("rope_scaling",) if k in kwargs}
        return standard(self, **kwargs) | unknown

    monkeypatch.setattr(
        PreTrainedConfig, "convert_rope_params_to_dict", without_rope_scaling
    )
    monkeypatch.delattr(PreTrainedConfig, "rope_scaling")
    config = DreamConfig.from_dict(dict(published))
    assert not hasattr(config, "rope_scaling")
    assert _network_fields(config) == _network_fields(expected)
    assert config.to_dict() == expected.to_dict()
    DreamModel(config).config.save_pretrained(tmp_path)
    assert "rope_scaling" not in _saved(tmp_path)


def test_a_configuration_built_in_code_saves_only_known_fields(tmp_path: Path) -> None:
    DreamConfig().save_pretrained(tmp_path)
    saved = _saved(tmp_path)
    assert set(saved) - PUBLISHER_FIELDS == DLMKIT_FIELDS
    # It has no code files of the publishers to point to.
    assert "auto_map" not in saved
    assert set(REQUIRED) <= set(saved)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"shift_logits": False},
        {"rope_theta": 10000.0},
        {"num_labels": 5},
        {"output_hidden_states": True},
        {"attention_dropout": 0.1},
        {"eos_token_id": [1, 2]},
    ],
    ids=str,
)
def test_a_save_reads_back_with_every_field_equal(
    tmp_path: Path, arguments: dict[str, Any]
) -> None:
    config = DreamConfig(**{**tiny_dream_published(), **arguments})
    config.save_pretrained(tmp_path)
    again = AutoConfig.from_pretrained(tmp_path)
    assert type(again) is DreamConfig
    assert {**again.to_dict(), "_name_or_path": ""} == {
        **config.to_dict(),
        "_name_or_path": "",
    }
    assert _network_fields(again) == _network_fields(config)
    assert DreamConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


# --- B and C in a publisher's file --------------------------------------------

# A value each field may have in a file.
NOT_THE_PUBLISHERS: dict[str, Any] = {
    "attn_implementation": "sdpa",
    "chunk_size_feed_forward": 2,
    "dtype": "bfloat16",
    "experts_implementation": None,
    "fusion_config": {"patch_embeddings": True},
    "id2label": {"0": "a", "1": "b"},
    "is_causal": False,
    "is_encoder_decoder": True,
    "label2id": {"a": 0, "b": 1},
    "name_or_path": "somewhere",
    "num_labels": 5,
    "output_attentions": True,
    "output_hidden_states": True,
    "problem_type": "regression",
    "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {}}},
    "return_dict": False,
    "shift_logits": False,
}


def test_the_listed_keys_are_the_transformers_and_dlmkit_fields() -> None:
    assert set(NOT_THE_PUBLISHERS) == TRANSFORMERS_FIELDS | DLMKIT_FIELDS


@pytest.mark.parametrize("key", sorted(NOT_THE_PUBLISHERS))
def test_a_loading_or_saved_field_in_a_publisher_file_is_accepted(
    tmp_path: Path, key: str
) -> None:
    config = {**tiny_dream_published(), key: NOT_THE_PUBLISHERS[key]}
    assert type(_from_file(tmp_path, config)) is DreamConfig


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("is_causal", True, ValueError),
        # transformers builds a causal mask from None.
        ("is_causal", None, TypeError),
        ("shift_logits", "yes", TypeError),
        ("shift_logits", None, TypeError),
    ],
)
def test_dlmkits_fields_are_checked(
    key: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=key):
        DreamConfig(**{key: value})
    with pytest.raises(error, match=key):
        DreamConfig.from_dict({**tiny_dream_published(), key: value})
    config = DreamConfig(**tiny_dream_published())
    setattr(config, key, value)
    with pytest.raises(error, match=key):
        DreamModel(config)


# --- fields a publisher's file must have -------------------------------------

REQUIRED = tuple(
    sorted(
        _DREAM_READ
        - {
            "max_window_layers",
            "attention_dropout",
            "initializer_range",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
        }
    )
)


@pytest.mark.parametrize("key", sorted(PUBLISHER_FIELDS - {"model_type"}))
def test_a_field_missing_from_a_file_is_refused_or_replaced(
    tmp_path: Path, key: str
) -> None:
    config = {k: v for k, v in tiny_dream_published().items() if k != key}
    if key in REQUIRED:
        with pytest.raises(ValueError, match=key):
            _from_file(tmp_path, config)
    else:
        new = _from_file(tmp_path, config)
        assert _network_fields(new) == _expected_fields(config)


# --- built in code -----------------------------------------------------------


def test_the_defaults_are_the_published_7b_values() -> None:
    # transformers builds configurations without arguments (cls()).
    config = DreamConfig()
    for key in _DREAM_READ:
        assert getattr(config, key) == DREAM_7B_PUBLISHED[key], key
    assert _network_fields(config) == _expected_fields(DREAM_7B_PUBLISHED)
    assert config.model_type == "Dream"
    # A given field leaves the others at the defaults.
    assert DreamConfig(hidden_size=32).rope_theta == 1000000.0


def test_the_unknown_arguments_are_refused_without_a_model_type() -> None:
    for arguments in ({"new_option": 1}, {"layer_types": None}, {"use_mrope": True}):
        with pytest.raises(ValueError, match=next(iter(arguments))):
            DreamConfig(**arguments)


# --- the rotary base ---------------------------------------------------------


def test_rope_theta_reads_and_writes_transformers_parameters(tmp_path: Path) -> None:
    config = DreamConfig(**{**tiny_dream_published(), "rope_theta": 5000.0})
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 5000.0}
    config.rope_theta = 7000.0
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 7000.0}
    assert config.to_dict()["rope_theta"] == 7000.0
    config.check()
    # A keyword of from_pretrained reaches the backbone.
    write_published(tmp_path, "dream")
    model = DreamModel.from_pretrained(tmp_path, rope_theta=100.0)
    dim = 32 // 4
    expected = 1.0 / (100.0 ** (torch.arange(0, dim, 2).float() / dim))
    assert torch.allclose(model.model.rotary_emb.inv_freq.float(), expected)
    config.rope_parameters = None
    assert not hasattr(config, "rope_theta")
    with pytest.raises(ValueError, match="rope_theta"):
        config.check()


# --- values set after construction -------------------------------------------

MUTATIONS: dict[str, tuple[Callable[[DreamConfig], None], str]] = {
    "assign_checked_field": (lambda c: setattr(c, "use_mrope", True), "use_mrope"),
    "assign_tie": (lambda c: setattr(c, "tie_word_embeddings", True), "tie_word"),
    "assign_window": (
        lambda c: setattr(c, "use_sliding_window", True),
        "use_sliding_window",
    ),
    "assign_rope": (
        lambda c: setattr(
            c, "rope_parameters", {"rope_type": "yarn", "rope_theta": 1.0, "factor": 2}
        ),
        "rope_scaling",
    ),
    "assign_layer_types": (
        lambda c: setattr(c, "layer_types", ["full_attention", "sliding_attention"]),
        "layer_types",
    ),
    "assign_causal": (lambda c: setattr(c, "is_causal", True), "is_causal"),
    "update_unknown": (lambda c: c.update({"new_option": 1}), "new_option"),
}


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_a_configuration_changed_into_a_refused_state_builds_no_model(
    tmp_path: Path, mutation: str
) -> None:
    change, match = MUTATIONS[mutation]
    config = DreamConfig.from_pretrained(_write(tmp_path, tiny_dream_published()))
    DreamModel(config)
    change(config)
    with pytest.raises(ValueError, match=match):
        DreamModel(config)
    # A save of it is refused when it is read.
    with pytest.raises(ValueError, match=match):
        DreamConfig.from_dict(config.to_dict())


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"use_mrope": True}, "use_mrope"),
        ({"tie_word_embeddings": True}, "tie_word"),
        ({"is_causal": True}, "is_causal"),
    ],
    ids=str,
)
def test_an_override_at_loading_is_refused_when_the_model_is_built(
    tmp_path: Path, override: dict[str, Any], match: str
) -> None:
    write_published(tmp_path, "dream")
    # transformers sets these on the built configuration.
    config = DreamConfig.from_pretrained(tmp_path, **override)
    with pytest.raises(ValueError, match=match):
        DreamModel(config)
    with pytest.raises(ValueError, match=match):
        DreamModel.from_pretrained(tmp_path, **override)
    with pytest.raises(ValueError, match=match):
        AutoModel.from_pretrained(tmp_path, **override)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("quantization_config", {"quant_method": "torchao", "quant_type": {}}),
        ("fusion_config", {"patch_embeddings": True}),
    ],
)
def test_a_configuration_with_a_field_attached_while_loading_builds_a_model(
    tmp_path: Path, key: str, value: dict[str, Any]
) -> None:
    """transformers sets these on the configuration before it builds the
    model. Only that the configuration is not refused is checked."""
    config = DreamConfig(**tiny_dream_published())
    setattr(config, key, value)
    DreamModel(config)
    config.save_pretrained(tmp_path)
    assert getattr(DreamConfig.from_pretrained(tmp_path), key) == value


# --- the state derived from the publishers' fields ---------------------------

# Changes that leave transformers' own fields (a type per layer, the rotary
# parameters) out of step with the publishers' fields they follow from, and
# the number of layers then described.
DERIVED: dict[str, tuple[Callable[[DreamConfig], None], int]] = {
    "more_layers": (lambda c: setattr(c, "num_hidden_layers", 3), 3),
    "fewer_layers": (lambda c: setattr(c, "num_hidden_layers", 1), 1),
    "short_types": (lambda c: setattr(c, "layer_types", [FULL]), 2),
    "long_types": (lambda c: setattr(c, "layer_types", [FULL] * 5), 2),
    "empty_types": (lambda c: setattr(c, "layer_types", []), 2),
    "no_types": (lambda c: setattr(c, "layer_types", None), 2),
    "no_rope_type": (
        lambda c: setattr(c, "rope_parameters", {"rope_theta": 1000000.0}),
        2,
    ),
}


@pytest.mark.parametrize("change", sorted(DERIVED))
def test_the_network_is_built_from_the_publishers_fields_after_a_change(
    tmp_path: Path, change: str
) -> None:
    apply, layers = DERIVED[change]
    config = DreamConfig(**tiny_dream_published())
    apply(config)
    model = DreamModel(config)
    assert len(model.model.layers) == layers
    assert config.layer_types == [FULL] * layers
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 1000000.0}
    tokens = torch.zeros(1, 4, dtype=torch.long)
    with torch.no_grad():
        assert model(input_ids=tokens).logits.shape == (1, 4, 64)
    # The same configuration as its save describes.
    config.save_pretrained(tmp_path)
    again = DreamConfig.from_pretrained(tmp_path)
    assert _network_fields(again) == _network_fields(config)


@pytest.mark.parametrize("layers", [1, 3])
def test_a_layer_count_given_at_loading_builds_that_many_layers(
    tmp_path: Path, layers: int
) -> None:
    # transformers sets it on the built configuration, whose layer types were
    # made for the file's two layers.
    write_published(tmp_path, "dream")
    config = AutoConfig.from_pretrained(tmp_path, num_hidden_layers=layers)
    model = AutoModel.from_config(config)
    assert len(model.model.layers) == layers
    assert model.config.layer_types == [FULL] * layers
