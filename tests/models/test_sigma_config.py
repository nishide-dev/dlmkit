"""The configuration of Nemotron-Labs-Sigma under the publisher's names.

Its arguments fall in three groups: the publisher's fields (read, checked and
refused unless at the published values, or ignored); the arguments
transformers adds while loading; and everything else, refused. The files are
read by ``AutoConfig.from_pretrained``.
"""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models.nemotron_sigma._network_configuration import (
    NemotronSigmaNetworkConfig,
)
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    _IGNORED,
    _READ,
    _REFUSED,
    TRANSFORMERS_FIELDS,
    NemotronLabsSigmaConfig,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import NemotronLabsSigmaModel
from tests.models.ports import sigma_cases as cases
from tests.models.ports.test_nemotron_sigma_published import (
    _PINNED_OWN,
    _PINNED_SHARED,
    DISTILLED,
    write_published,
)

PUBLISHER_FIELDS = _READ | set(_REFUSED) | _IGNORED
ROPE: dict[str, Any] = _PINNED_SHARED["rope_parameters"]


def _tiny(**changes: Any) -> dict[str, Any]:
    return {**cases.published_config(cases.BASE), **changes}


def _from_file(directory: Path, config: dict[str, Any]) -> Any:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return AutoConfig.from_pretrained(directory)


def _saved(config: Any, directory: Path) -> dict[str, Any]:
    config.save_pretrained(directory)
    return json.loads((directory / "config.json").read_text())


def _network_fields(file: dict[str, Any]) -> dict[str, Any]:
    """The configuration of the backbone for a published file: transformers'
    ``Ministral3Config`` with the file's values (a size that the file lacks
    has the 8B's). The YaRN factor of the computation is the ratio of the two
    contexts, not the factor of the file."""
    published = {**_PINNED_SHARED, **_PINNED_OWN["nemotron-labs-sigma-8b"], **file}
    sizes = {
        name: published[name]
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "rms_norm_eps",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
            "embed_dim",
        )
    }
    rope = {key: value for key, value in ROPE.items() if key != "type"}
    rope["factor"] = published["max_position_embeddings"] / 16384
    return {
        **PreTrainedConfig().to_dict(),
        **sizes,
        "hidden_act": "silu",
        "initializer_range": 0.02,
        "use_cache": False,
        "tie_word_embeddings": False,
        "rope_parameters": rope,
        "sliding_window": None,
        "attention_dropout": 0.0,
        "is_causal": False,
        **{
            name: published.get(name)
            for name in ("native_family", "native_nfe", "sampling_gamma_bounds")
        },
        "model_type": "dlmkit_nemotron_sigma",
    }


def _comparable(config: Any) -> dict[str, Any]:
    return {**config.to_dict(), "_name_or_path": None}


# --- what is refused -------------------------------------------------------------


def _only(implemented: object) -> str:
    return f"; the port implements only {implemented}"


_PARAMETERIZATION = _only(
    "'projected_bernstein' (the ends of the noise level stored as one pair, "
    "gamma_bounds.endpoint_values)"
)
_UNKNOWN = "; they may change the network"

# The field, the value, and what the message says after naming the two.
REFUSED_VALUES: list[tuple[str, object, str]] = [
    ("hidden_act", "gelu", _only("'silu'")),
    ("replaid_selfcond", False, _only("True")),
    ("replaid_disable_output_prior", True, _only("False")),
    ("replaid_disable_time_conditioning", True, _only("False")),
    ("tie_word_embeddings", True, _only("False")),
    ("rope_parameters", {**ROPE, "beta_fast": 16.0}, _only(ROPE)),
    # The factor of the computation is not the file's.
    ("rope_parameters", {**ROPE, "factor": 0.25}, _only(ROPE)),
    ("rope_scaling", {**ROPE, "factor": 8.0}, _only(ROPE)),
    ("rope_scaling", None, _only(ROPE)),
    ("rope_theta", 10000.0, _only("1000000.0")),
    ("schedule_parameterization", "legacy", _PARAMETERIZATION),
    ("schedule_parameterization", None, _PARAMETERIZATION),
    ("schedule_degree", 16, _only("32")),
    ("block_size", 64, _only("32")),
    ("native_family", "other", "; the port accepts only 'phased_dmd'"),
    ("native_nfe", 3, "; the port accepts only 2 or 4 or 8 or 16"),
    (
        "sampling_gamma_bounds",
        [-2.0, 5.0],
        "; the port accepts only None or [-3.0, 6.0]",
    ),
    ("phased_dmd_training_config", {"steps": 1}, "; the port accepts only None"),
    ("include_ar_head", "yes", "; the port accepts only True or False"),
    (
        "max_position_embeddings",
        32768,
        "; the port implements at most 16384 (beyond it, the published network "
        "scales the queries by the position in its cache, and transformers' by "
        "the position id)",
    ),
    # Fields of transformers' Ministral 3 that the published files lack.
    ("attention_dropout", 0.1, _UNKNOWN),
    ("sliding_window", 4096, _UNKNOWN),
    ("is_causal", True, _UNKNOWN),
    ("unknown_field", 1, _UNKNOWN),
]


def test_the_refused_values_cover_every_checked_field() -> None:
    assert set(_REFUSED) <= {key for key, _, _ in REFUSED_VALUES}


@pytest.mark.parametrize(("key", "value", "reason"), REFUSED_VALUES)
def test_a_value_that_is_not_implemented_is_refused_with_its_message(
    tmp_path: Path, key: str, value: object, reason: str
) -> None:
    named = f"{key} = {value!r}"
    if reason == _UNKNOWN:
        named = f"fields the port does not know: ['{key}']"
    with pytest.raises(ValueError, match=key) as error:
        _from_file(tmp_path, _tiny(**{key: value}))
    assert str(error.value) == f"the published configuration has {named}{reason}"
    with pytest.raises(ValueError, match=key):
        NemotronLabsSigmaConfig(**{key: value})


NFE_WITHOUT_FAMILY = (
    "NemotronLabsSigmaConfig takes native_nfe only with native_family, got "
    "native_nfe 4 without it"
)


def test_a_number_of_steps_without_the_family_is_refused_with_its_message(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="native_nfe") as error:
        _from_file(tmp_path, _tiny(native_nfe=4))
    assert str(error.value) == NFE_WITHOUT_FAMILY
    with pytest.raises(ValueError, match="native_nfe"):
        NemotronLabsSigmaConfig(native_nfe=4)


@pytest.mark.parametrize("missing", ["native_nfe", "native_family"])
def test_half_of_the_distilled_pair_is_refused(tmp_path: Path, missing: str) -> None:
    """Absent or null."""
    config = _tiny(**DISTILLED)
    with pytest.raises(ValueError, match=r"native_nfe .*native_family"):
        _from_file(tmp_path, {**config, missing: None})
    del config[missing]
    with pytest.raises(ValueError, match=r"native_nfe .*native_family"):
        _from_file(tmp_path, config)


def test_a_file_without_the_parameterization_is_refused(tmp_path: Path) -> None:
    config = _tiny()
    del config["schedule_parameterization"]
    with pytest.raises(ValueError, match="schedule_parameterization = None"):
        _from_file(tmp_path, config)
    # Built in code, it takes the published value, which the save writes.
    built = NemotronLabsSigmaConfig()
    assert _saved(built, tmp_path)["schedule_parameterization"] == (
        "projected_bernstein"
    )


def test_the_field_that_trainer_writes_is_refused(tmp_path: Path) -> None:
    """transformers' ``Trainer`` sets ``use_cache`` on the configuration of any
    model it is given. This configuration does not know the field: a save that
    states it is written and cannot be read back. Pins today's behaviour, a
    known limitation of a model that is for inference only."""
    for value in (False, True):
        with pytest.raises(ValueError, match=r"does not know.*use_cache"):
            NemotronLabsSigmaConfig(use_cache=value)
    config = NemotronLabsSigmaConfig()
    config.use_cache = False
    config.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["use_cache"] is False
    for read in (NemotronLabsSigmaConfig, AutoConfig):
        with pytest.raises(ValueError, match=r"does not know.*use_cache"):
            read.from_pretrained(tmp_path)


# --- accepted ------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(_PINNED_OWN))
def test_the_published_files_give_their_network_and_keep_their_fields(
    tmp_path: Path, name: str
) -> None:
    published = {**_PINNED_SHARED, **_PINNED_OWN[name]}
    new = _from_file(tmp_path / "published", published)
    assert type(new) is NemotronLabsSigmaConfig
    computed = new.network_config()
    assert type(computed) is NemotronSigmaNetworkConfig
    assert computed.to_dict() == _network_fields(published)
    # The file's nominal factor is kept; the computation's is the ratio.
    assert new.rope_parameters["factor"] == 16.0
    assert new.dtype == torch.bfloat16

    saved = _saved(new, tmp_path / "saved")
    # transformers writes torch_dtype as dtype, and the rotary settings once.
    renamed = {"torch_dtype", "rope_scaling", "rope_theta"}
    assert saved["dtype"] == published["torch_dtype"]
    for key in set(published) - renamed:
        assert saved[key] == published[key], key
    added = {"dtype", "transformers_version"}
    if "native_family" not in published:
        added |= {"native_family", "native_nfe", "sampling_gamma_bounds"}
        assert {saved[key] for key in added - {"dtype", "transformers_version"}} == (
            {None}
        )
    assert set(saved) == (set(published) - renamed) | added
    again = AutoConfig.from_pretrained(tmp_path / "saved")
    assert type(again) is NemotronLabsSigmaConfig
    assert _comparable(again) == _comparable(new)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("replaid_clean_ar_embedding", False),
        ("initializer_range", 0.5),
        ("include_ar_head", True),
        ("transformers_version", "4.57.6"),
    ],
)
def test_an_ignored_field_is_kept_and_changes_nothing(
    tmp_path: Path, key: str, value: object
) -> None:
    new = _from_file(tmp_path, _tiny(**{key: value}))
    assert getattr(new, key) == value
    assert new.network_config().to_dict() == _network_fields(_tiny())
    # Nor the initialisation of new weights.
    models = []
    for config in (new, NemotronLabsSigmaConfig.from_dict(_tiny())):
        torch.manual_seed(0)
        models.append(NemotronLabsSigmaModel(config).state_dict())
    for name, tensor in models[0].items():
        assert torch.equal(tensor, models[1][name]), name


@pytest.mark.parametrize(
    "key", sorted(PUBLISHER_FIELDS - {"model_type", "schedule_parameterization"})
)
def test_an_absent_field_takes_the_published_value(tmp_path: Path, key: str) -> None:
    published = {**_PINNED_SHARED, **_PINNED_OWN["nemotron-labs-sigma-3b-instruct"]}
    published.pop(key, None)
    new = _from_file(tmp_path, published)
    assert new.network_config().to_dict() == _network_fields(published)


# What the loading adds that the published files have not.
ADDED_WHILE_LOADING: dict[str, Any] = {
    "experts_implementation": None,
    "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
    "name_or_path": "somewhere",
    "quantization_config": {"quant_method": "torchao", "quant_type": {"default": {}}},
    "return_dict": False,
}


def test_the_fields_of_transformers_are_not_the_publishers() -> None:
    assert not PUBLISHER_FIELDS & TRANSFORMERS_FIELDS
    assert set(PreTrainedConfig().to_dict()) <= PUBLISHER_FIELDS | TRANSFORMERS_FIELDS
    assert set(ADDED_WHILE_LOADING) <= TRANSFORMERS_FIELDS


@pytest.mark.parametrize("key", sorted(ADDED_WHILE_LOADING))
def test_a_loading_field_is_accepted(tmp_path: Path, key: str) -> None:
    config = _tiny(**{key: ADDED_WHILE_LOADING[key]})
    NemotronLabsSigmaModel(_from_file(tmp_path, config))


# --- built in code ---------------------------------------------------------------


def test_the_defaults_are_the_published_8b_values(tmp_path: Path) -> None:
    config = NemotronLabsSigmaConfig()
    published = {**_PINNED_SHARED, **_PINNED_OWN["nemotron-labs-sigma-8b"]}
    for key in (_READ | set(_REFUSED)) - {"rope_scaling", "rope_theta"}:
        assert getattr(config, key) == published.get(key), key
    assert config.network_config().to_dict() == _network_fields({})
    config.save_pretrained(tmp_path)
    again = NemotronLabsSigmaConfig.from_pretrained(tmp_path)
    assert _comparable(again) == _comparable(config)


def test_two_configurations_share_no_rotary_settings() -> None:
    given = copy.deepcopy(ROPE)
    first, second = NemotronLabsSigmaConfig(), NemotronLabsSigmaConfig()
    third = NemotronLabsSigmaConfig(rope_parameters=given)
    for config in (first, third):
        config.rope_parameters["factor"] = 1.0
    assert second.rope_parameters == given == ROPE == _REFUSED["rope_parameters"]


# --- values set after construction -----------------------------------------------

MUTATIONS: dict[str, tuple[Callable[[Any], None], str]] = {
    "assign_prior": (
        lambda c: setattr(c, "replaid_disable_output_prior", True),
        "replaid_disable_output_prior",
    ),
    "assign_tie": (lambda c: setattr(c, "tie_word_embeddings", True), "tie_word"),
    "assign_factor": (
        lambda c: c.rope_parameters.update(factor=0.25),
        "rope_parameters",
    ),
    "assign_steps": (lambda c: setattr(c, "native_nfe", 4), "native_nfe"),
    "update_unknown": (lambda c: c.update({"new_option": 1}), "new_option"),
}


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_a_configuration_changed_into_a_refused_state_builds_no_model(
    mutation: str,
) -> None:
    change, match = MUTATIONS[mutation]
    config = NemotronLabsSigmaConfig.from_dict(_tiny())
    NemotronLabsSigmaModel(config)
    change(config)
    with pytest.raises(ValueError, match=match):
        config.network_config()
    with pytest.raises(ValueError, match=match):
        NemotronLabsSigmaModel(config)


@pytest.mark.parametrize(
    "override", [{"replaid_selfcond": False}, {"block_size": 8}, {"native_nfe": 4}]
)
def test_an_override_at_loading_is_refused_when_the_model_is_built(
    tmp_path: Path, override: dict[str, Any]
) -> None:
    write_published(tmp_path)
    (key,) = override
    for load in (NemotronLabsSigmaModel, AutoModel):
        with pytest.raises(ValueError, match=key):
            load.from_pretrained(tmp_path, **override)


def test_another_attention_implementation_is_refused(tmp_path: Path) -> None:
    write_published(tmp_path)
    match = "NemotronLabsSigmaModel .*attn_implementation='eager'"
    with pytest.raises(ValueError, match=match):
        NemotronLabsSigmaModel.from_pretrained(tmp_path, attn_implementation="eager")
    model = NemotronLabsSigmaModel.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match=match):
        model.set_attn_implementation("eager")
    for config in (model.config, model.encoder.config):
        assert config._attn_implementation == "dlmkit_nemotron_sigma"
