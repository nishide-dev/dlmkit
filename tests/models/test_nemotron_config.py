"""The configuration of Nemotron-Labs-Diffusion under the publishers' names.

Its arguments fall in four groups: the publishers' fields (read, checked and
refused unless at the implemented value, or ignored); the arguments
transformers adds while loading; the field its own save writes that a
publisher's file lacks; and everything else, refused. The files are read by
``AutoConfig.from_pretrained``.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub.errors import (
    StrictDataclassClassValidationError,
    StrictDataclassFieldValidationError,
)
from transformers import AutoConfig, AutoModel

from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    _NEMOTRON_DIFFUSION_IGNORED,
    _NEMOTRON_DIFFUSION_READ,
    _NEMOTRON_DIFFUSION_REFUSED,
    _REQUIRED,
    DLMKIT_FIELDS,
    TRANSFORMERS_FIELDS,
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)
from tests.support.published_layouts import (
    NEMOTRON_8B_PUBLISHED,
    tiny_nemotron_published,
    write_published,
)

PUBLISHER_FIELDS = (
    _NEMOTRON_DIFFUSION_READ
    | set(_NEMOTRON_DIFFUSION_REFUSED)
    | _NEMOTRON_DIFFUSION_IGNORED
)

# Fields of a published file that the saved configuration does not hold:
# transformers reads torch_dtype as dtype, and does not save the attention
# implementation.
NOT_SAVED = {"torch_dtype", "attn_implementation"}


def _write(directory: Path, config: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def _from_file(directory: Path, config: dict[str, Any]) -> Any:
    return AutoConfig.from_pretrained(_write(directory, config))


def _saved(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "config.json").read_text())


def _rope(config: NemotronLabsDiffusionConfig) -> dict[str, Any]:
    parameters: Any = config.rope_parameters
    return parameters


def _comparable(config: Any) -> dict[str, Any]:
    return {**config.to_dict(), "_name_or_path": None}


# --- (A) and (D): what is refused --------------------------------------------

REFUSED_VALUES: list[tuple[str, object]] = [
    ("dlm_paradigm", "block_diff"),
    ("dlm_paradigm", "autoregressive"),
    ("dlm_paradigm", None),
    ("attention_bias", True),
    ("mlp_bias", True),
    ("sliding_window", 4096),
    # Fields that are not known, those of transformers' older rotary
    # settings and of its layer types among them.
    ("new_option", 1),
    ("rope_theta", 1_000_000.0),
    ("rope_scaling", None),
    ("layer_types", ["full_attention", "full_attention"]),
]


def test_the_refused_values_cover_every_checked_field_but_the_tie() -> None:
    covered = {key for key, _ in REFUSED_VALUES}
    assert set(_NEMOTRON_DIFFUSION_REFUSED) - covered == {"tie_word_embeddings"}


@pytest.mark.parametrize(("key", "value"), REFUSED_VALUES)
def test_a_value_that_is_not_implemented_is_refused_with_its_message(
    tmp_path: Path, key: str, value: object
) -> None:
    implemented = {
        "dlm_paradigm": "bidirectional",
        "attention_bias": False,
        "mlp_bias": False,
        "sliding_window": None,
    }
    if key in implemented:
        message = (
            f"the published configuration has {key} = {value!r}; the port "
            f"implements only {implemented[key]!r}"
        )
    else:
        message = (
            "the published configuration has fields the port does not know: "
            f"['{key}']; they may change the network"
        )
    with pytest.raises(ValueError, match=key) as error:
        _from_file(tmp_path, tiny_nemotron_published(**{key: value}))
    assert str(error.value) == message


@pytest.mark.parametrize("published", ["tiny", "8b"])
def test_the_published_files_are_accepted_with_their_values(
    tmp_path: Path, published: str
) -> None:
    config = tiny_nemotron_published() if published == "tiny" else NEMOTRON_8B_PUBLISHED
    new = _from_file(tmp_path, config)
    assert type(new) is NemotronLabsDiffusionConfig
    assert new.model_type == "nemotron_labs_diffusion"
    # Every field of the file is kept under its name and value.
    for key, value in config.items():
        if key not in {"model_type", "transformers_version", *NOT_SAVED}:
            assert getattr(new, key) == value, key


def test_the_ignored_fields_take_any_value(tmp_path: Path) -> None:
    for key, value in (
        ("use_cache", True),
        ("block_size", 64),
        ("ar_loss_weight", 0.5),
        ("dlm_loss_weight", 0.3),
        ("dp_varying_mask_ratio", True),
    ):
        config = tiny_nemotron_published(**{key: value})
        assert getattr(_from_file(tmp_path / key, config), key) == value


def test_the_dtype_and_the_attention_of_a_file_are_read_by_transformers(
    tmp_path: Path,
) -> None:
    """A keyword of ``from_pretrained`` reaches the configuration as the
    file's field does, so both are handed on."""
    config = tiny_nemotron_published(
        torch_dtype="bfloat16", attn_implementation="eager"
    )
    new = _from_file(tmp_path, config)
    assert new.dtype == torch.bfloat16
    assert new._attn_implementation == "eager"
    # The arguments of the load come before the file's.
    again = AutoConfig.from_pretrained(
        tmp_path, dtype=torch.float32, attn_implementation="sdpa"
    )
    assert again.dtype == torch.float32
    assert again._attn_implementation == "sdpa"


@pytest.mark.parametrize("key", _REQUIRED)
def test_a_file_without_a_required_field_is_refused(tmp_path: Path, key: str) -> None:
    config = {k: v for k, v in tiny_nemotron_published().items() if k != key}
    with pytest.raises(ValueError, match=key):
        _from_file(tmp_path, config)


# What a file that leaves the field out means.
OPTIONAL: dict[str, object] = {
    "attention_dropout": 0.0,
    "bos_token_id": None,
    "eos_token_id": None,
    "initializer_range": 0.02,
    "pad_token_id": None,
}


def test_the_optional_fields_are_those_not_required() -> None:
    assert set(OPTIONAL) == _NEMOTRON_DIFFUSION_READ - set(_REQUIRED)


@pytest.mark.parametrize("key", sorted(OPTIONAL))
def test_an_optional_field_missing_from_a_file_takes_its_value(
    tmp_path: Path, key: str
) -> None:
    given = {**tiny_nemotron_published(), "pad_token_id": 3}
    config = {k: v for k, v in given.items() if k != key}
    assert getattr(_from_file(tmp_path, config), key) == OPTIONAL[key]


@pytest.mark.parametrize("key", sorted(_NEMOTRON_DIFFUSION_REFUSED))
def test_a_checked_field_may_be_missing(tmp_path: Path, key: str) -> None:
    config = {k: v for k, v in tiny_nemotron_published().items() if k != key}
    NemotronLabsDiffusionModel(_from_file(tmp_path, config))


@pytest.mark.parametrize(
    ("key", "value", "refusal"),
    [
        ("vocab_size", "x", StrictDataclassFieldValidationError),
        ("hidden_size", 32.0, StrictDataclassFieldValidationError),
        ("head_dim", None, StrictDataclassFieldValidationError),
        ("rope_parameters", None, TypeError),
        ("eos_token_id", [1, 2], None),
        ("pad_token_id", [1, 2], StrictDataclassFieldValidationError),
        ("mask_token_id", 64, None),
    ],
)
def test_the_values_are_checked_by_transformers(
    key: str, value: object, refusal: type[Exception] | None
) -> None:
    config = tiny_nemotron_published(**{key: value})
    if refusal is None:
        assert getattr(NemotronLabsDiffusionConfig.from_dict(config), key) == value
        return
    with pytest.raises(refusal) as error:
        NemotronLabsDiffusionConfig.from_dict(config)
    assert type(error.value) is refusal
    if refusal is StrictDataclassFieldValidationError:
        assert f"'{key}'" in str(error.value)


@pytest.mark.parametrize(
    "fields",
    [
        {"head_dim": 7},
        {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1_000_000.0}},
    ],
    ids=["odd_head_dim", "rope_without_factor"],
)
def test_transformers_checks_of_the_whole_configuration_run(
    fields: dict[str, Any],
) -> None:
    """transformers checks a ``Ministral3Config`` as a whole when it is
    built."""
    config = tiny_nemotron_published(**fields)
    with pytest.raises(
        (StrictDataclassClassValidationError, KeyError), match=r"(?i)rope"
    ):
        NemotronLabsDiffusionConfig.from_dict(config)


# --- (B) and (C): transformers' fields and DLMKit's ---------------------------

# As of the locked transformers: what PreTrainedConfig().to_dict() has and
# the loading adds, but for the publishers' fields among it.
NOT_THE_PUBLISHERS: dict[str, Any] = {
    "chunk_size_feed_forward": 2,
    "dtype": "bfloat16",
    "experts_implementation": None,
    "fusion_config": {"patch_embeddings": True},
    "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {}}},
    "id2label": {"0": "a", "1": "b"},
    "is_encoder_decoder": True,
    "label2id": {"a": 0, "b": 1},
    "name_or_path": "somewhere",
    "num_labels": 5,
    # True needs the eager attention, which transformers checks.
    "output_attentions": False,
    "output_hidden_states": True,
    "problem_type": "regression",
    "return_dict": False,
    # DLMKit's own.
    "is_causal": False,
}


def test_the_listed_keys_are_the_transformers_and_dlmkit_fields() -> None:
    assert {"is_causal"} == DLMKIT_FIELDS
    assert set(NOT_THE_PUBLISHERS) == TRANSFORMERS_FIELDS | DLMKIT_FIELDS
    assert not PUBLISHER_FIELDS & (TRANSFORMERS_FIELDS | DLMKIT_FIELDS)


@pytest.mark.parametrize("key", sorted(NOT_THE_PUBLISHERS))
def test_a_loading_or_saved_field_in_a_publisher_file_is_accepted(
    tmp_path: Path, key: str
) -> None:
    config = tiny_nemotron_published(**{key: NOT_THE_PUBLISHERS[key]})
    assert type(_from_file(tmp_path, config)) is NemotronLabsDiffusionConfig


def test_the_saved_fields_are_what_the_save_adds_to_a_published_file(
    tmp_path: Path,
) -> None:
    published = tiny_nemotron_published()
    config = _from_file(tmp_path / "published", published)
    config.save_pretrained(tmp_path / "saved")
    saved = _saved(tmp_path / "saved")
    # pad_token_id is a publishers' field that the published files leave out.
    added = DLMKIT_FIELDS | {"dtype", "pad_token_id"}
    assert set(saved) == (set(published) - NOT_SAVED) | added
    for key, value in published.items():
        if key not in {"transformers_version", *NOT_SAVED}:
            assert saved[key] == value, key
    assert saved["dtype"] == published["torch_dtype"]
    assert saved["is_causal"] is False
    assert saved["pad_token_id"] is None
    again = AutoConfig.from_pretrained(tmp_path / "saved")
    assert type(again) is NemotronLabsDiffusionConfig
    assert _comparable(again) == _comparable(config)


def test_a_causal_configuration_is_refused(tmp_path: Path) -> None:
    for build in (
        lambda **o: NemotronLabsDiffusionConfig(**o),
        lambda **o: NemotronLabsDiffusionConfig.from_dict(tiny_nemotron_published(**o)),
    ):
        with pytest.raises(ValueError, match="is_causal=True is not supported"):
            build(is_causal=True)
        # A None would leave transformers' masks causal.
        with pytest.raises(TypeError, match="is_causal"):
            build(is_causal=None)


# --- built in code -----------------------------------------------------------


def test_the_defaults_are_the_published_8b_values(tmp_path: Path) -> None:
    config = NemotronLabsDiffusionConfig()
    for key in _NEMOTRON_DIFFUSION_READ:
        # The published file has no pad_token_id: None.
        assert getattr(config, key) == NEMOTRON_8B_PUBLISHED.get(key), key
    # The save holds every required field, and reads back.
    config.save_pretrained(tmp_path)
    assert set(_REQUIRED) <= set(_saved(tmp_path))
    assert _comparable(AutoConfig.from_pretrained(tmp_path)) == _comparable(config)


def test_the_rotary_settings_given_are_not_changed_nor_shared() -> None:
    fields = tiny_nemotron_published()
    given = {k: v for k, v in fields["rope_parameters"].items() if k != "rope_type"}
    given["type"] = "yarn"
    before = dict(given)
    config = NemotronLabsDiffusionConfig(**{**fields, "rope_parameters": given})
    assert _rope(config)["rope_type"] == "yarn"
    assert given == before
    first, second = NemotronLabsDiffusionConfig(), NemotronLabsDiffusionConfig()
    _rope(first)["factor"] = 2.0
    assert _rope(second)["factor"] == 16.0


def test_an_unknown_argument_is_refused_in_code() -> None:
    with pytest.raises(ValueError, match="new_option"):
        NemotronLabsDiffusionConfig(new_option=1)
    with pytest.raises(ValueError, match="dlm_paradigm"):
        NemotronLabsDiffusionConfig(dlm_paradigm="block_diff")


def test_the_configuration_reads_its_full_dictionary() -> None:
    for config in (
        NemotronLabsDiffusionConfig(),
        NemotronLabsDiffusionConfig.from_dict(tiny_nemotron_published()),
    ):
        again = NemotronLabsDiffusionConfig.from_dict(config.to_dict())
        assert again.to_dict() == config.to_dict()


# --- tie_word_embeddings ------------------------------------------------------


def test_tying_is_accepted_from_every_source(
    tmp_path: Path,
) -> None:
    published = tiny_nemotron_published(tie_word_embeddings=True)
    code = NemotronLabsDiffusionConfig(tie_word_embeddings=True)
    code.save_pretrained(tmp_path / "saved")
    _write(tmp_path / "untied", tiny_nemotron_published())
    for config in (
        code,
        AutoConfig.from_pretrained(tmp_path / "saved"),
        _from_file(tmp_path / "published", published),
        AutoConfig.from_pretrained(tmp_path / "untied", tie_word_embeddings=True),
    ):
        assert config.tie_word_embeddings is True
        config.check()


# --- values set after construction -------------------------------------------

MUTATIONS: dict[str, tuple[Callable[[Any], None], str]] = {
    "assign_paradigm": (
        lambda c: setattr(c, "dlm_paradigm", "block_diff"),
        "dlm_paradigm",
    ),
    "assign_window": (lambda c: setattr(c, "sliding_window", 8), "sliding_window"),
    "assign_causal": (lambda c: setattr(c, "is_causal", True), "is_causal"),
    "update_unknown": (lambda c: c.update({"new_option": 1}), "new_option"),
    "delete_mask": (lambda c: delattr(c, "mask_token_id"), "mask_token_id"),
    # Rotary settings that the constructor completes or transformers' checks
    # refuse, and that the backbone would fail on without naming them.
    "remove_rope": (lambda c: setattr(c, "rope_parameters", None), "rope_type"),
    "empty_rope": (lambda c: setattr(c, "rope_parameters", {}), "rope_type"),
    "drop_rope_type": (lambda c: c.rope_parameters.pop("rope_type"), "rope_type"),
    "drop_rope_theta": (lambda c: c.rope_parameters.pop("rope_theta"), "rope_theta"),
    "drop_rope_factor": (lambda c: c.rope_parameters.pop("factor"), "factor"),
    "odd_head_dim": (lambda c: setattr(c, "head_dim", 7), "head_dim"),
}
# transformers' own errors, for its checks.
REFUSALS = (ValueError, KeyError, StrictDataclassClassValidationError)


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_a_configuration_changed_into_a_refused_state_builds_no_model(
    mutation: str,
) -> None:
    change, match = MUTATIONS[mutation]
    config = NemotronLabsDiffusionConfig.from_dict(tiny_nemotron_published())
    NemotronLabsDiffusionModel(config)
    change(config)
    # The message names what is wrong (the backbone's own failure on a missing
    # setting would be a bare key).
    with pytest.raises(REFUSALS, match=match) as checked:
        config.check()
    with pytest.raises(REFUSALS, match=match) as built:
        NemotronLabsDiffusionModel(config)
    assert str(built.value) == str(checked.value)
    assert len(str(checked.value)) > len(match) + 10


def test_a_changed_number_of_layers_builds_that_many_layers() -> None:
    config = NemotronLabsDiffusionConfig.from_dict(tiny_nemotron_published())
    config.num_hidden_layers = 3
    assert len(NemotronLabsDiffusionModel(config).encoder.layers) == 3


@pytest.mark.parametrize(
    "override",
    [{"dlm_paradigm": "autoregressive"}, {"attention_bias": True}, {"is_causal": True}],
)
def test_an_override_at_loading_is_refused_when_the_model_is_built(
    tmp_path: Path, override: dict[str, Any]
) -> None:
    write_published(tmp_path, "nemotron")
    (key,) = override
    for load in (
        NemotronLabsDiffusionModel.from_pretrained,
        AutoModel.from_pretrained,
    ):
        with pytest.raises(ValueError, match=key):
            load(tmp_path, **override)


@pytest.mark.parametrize("key", ["quantization_config", "fusion_config"])
def test_a_field_attached_while_loading_is_accepted_by_the_model(key: str) -> None:
    """Only that the configuration is not refused; whether a quantization
    method works with this network is not checked here."""
    config = NemotronLabsDiffusionConfig.from_dict(tiny_nemotron_published())
    setattr(config, key, NOT_THE_PUBLISHERS[key])
    NemotronLabsDiffusionModel(config)
