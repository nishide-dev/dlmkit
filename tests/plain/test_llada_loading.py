"""Loading and saving the LLaDA network under the publishers' names.

A small checkpoint in the published layout (``config.json`` and safetensors
under the publishers' tensor names) is read with ``from_pretrained`` alone:
no renaming, no conversion. The loading information is checked explicitly
to be empty, the tensors are the published ones and hold the values of the
network with transformers' Llama names given the same weights, the default
save writes the published names and values, and reading the save back is
again empty and equal.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoModel, PreTrainedModel

from dlmkit.models import LLaDAModel
from dlmkit.models._network import DiffusionNetwork
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.llada._rotary import LLaDARotary
from dlmkit.models.llada.published import LLADA_KEY_MAPPING
from tests.models.ports.test_ports import (
    _llada_published_names,
    _rename,
    _write_published,
)

Register = Callable[[Callable[[], object]], None]

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")


def _assert_empty(info: dict[str, Any]) -> None:
    assert set(info) == set(LOADING_INFO)
    for kind in LOADING_INFO:
        assert len(info[kind]) == 0, (kind, info[kind])


def _load_auto(directory: Path) -> LLaDAModelLM:
    model, info = AutoModel.from_pretrained(directory, output_loading_info=True)
    _assert_empty(info)
    assert type(model) is LLaDAModelLM
    return model


def test_a_published_checkpoint_loads_with_nothing_missing_unexpected_or_mismatched(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    state, reference = _write_published(tmp_path / "published", "llada")
    model = _load_auto(tmp_path / "published")
    assert type(model.config) is LLaDAConfig
    # The tensors are the published ones, under the published names.
    names = _llada_published_names(model.config.n_layers)
    assert sorted(model.state_dict()) == sorted(names) == sorted(state)
    reference_state = reference.state_dict()
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name]), name
        # The value of the network with Llama names under the mapped name.
        assert torch.equal(value, reference_state[_rename(name, LLADA_KEY_MAPPING)])


def test_the_class_loads_the_checkpoint_without_a_registration(tmp_path: Path) -> None:
    state, _ = _write_published(tmp_path / "published", "llada")
    # transformers' annotation (the model alone) does not describe the pair.
    model, info = cast(
        tuple[LLaDAModelLM, dict[str, Any]],
        LLaDAModelLM.from_pretrained(tmp_path / "published", output_loading_info=True),
    )
    _assert_empty(info)
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name]), name


@pytest.mark.parametrize("original_format", [None, True, False])
def test_the_save_writes_the_published_names_and_values(
    tmp_path: Path, plain_auto: Register, original_format: bool | None
) -> None:
    """The base class of the networks makes ``save_original_format`` False by
    default; with no renaming at loading, the save writes the published
    names whatever its value (and by default)."""
    plain_auto(register_plain_models)
    state, _ = _write_published(tmp_path / "published", "llada")
    model = _load_auto(tmp_path / "published")
    if original_format is None:
        model.save_pretrained(tmp_path / "saved")
    else:
        model.save_pretrained(tmp_path / "saved", save_original_format=original_format)
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert sorted(saved) == sorted(state)
    for name, value in state.items():
        assert saved[name].dtype == value.dtype, name
        assert torch.equal(saved[name], value), name


def test_a_saved_model_reads_back_with_nothing_missing_and_the_same_values(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    _write_published(tmp_path / "published", "llada")
    model = _load_auto(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    again = _load_auto(tmp_path / "saved")
    assert sorted(again.state_dict()) == sorted(model.state_dict())
    for name, value in model.state_dict().items():
        assert torch.equal(again.state_dict()[name], value), name
    assert again.config.to_dict() | {"_name_or_path": None} == (
        model.config.to_dict() | {"_name_or_path": None}
    )


def test_the_network_base_is_kept_since_its_save_writes_the_published_names() -> None:
    # The decision the save test above supports: the network keeps the base
    # of DLMKit's networks (whose save defaults to the model's own names),
    # because those names are the publishers'.
    assert issubclass(LLaDAModelLM, DiffusionNetwork)
    assert issubclass(LLaDAModelLM, OwnNamesOnSave)
    assert issubclass(LLaDAModelLM, LLaDARotary)


def test_the_declarations_of_the_network() -> None:
    assert LLaDAModelLM.config_class is LLaDAConfig
    assert LLaDAModelLM.base_model_prefix == "model"
    assert LLaDAModelLM._no_split_modules == ["LLaDABlock"]
    assert LLaDAModelLM._tied_weights_keys == {
        "model.transformer.ff_out.weight": "model.transformer.wte.weight"
    }
    assert LLaDAModelLM.supports_gradient_checkpointing is True
    assert LLaDAModelLM._init_weights is PreTrainedModel._init_weights
    assert LLaDAModelLM.reads_time is False
    assert LLaDAModelLM.capabilities == LLaDAModel.capabilities
    assert LLaDAModelLM.state_type is LLaDAModel.state_type
    assert LLaDAModelLM.cache_layer_types == LLaDAModel.cache_layer_types


def test_the_network_does_not_generate() -> None:
    config = LLaDAConfig(
        d_model=32, n_layers=1, n_heads=4, mlp_hidden_size=48, vocab_size=64,
        embedding_size=64, mask_token_id=63, pad_token_id=0, eos_token_id=0,
    )  # fmt: skip
    model = LLaDAModelLM(config)
    assert not model.can_generate()
    assert not hasattr(model, "generate")


def test_the_embeddings_are_the_published_modules() -> None:
    config = LLaDAConfig(
        d_model=32, n_layers=1, n_heads=4, mlp_hidden_size=48, vocab_size=64,
        embedding_size=96, mask_token_id=63, pad_token_id=0, eos_token_id=0,
    )  # fmt: skip
    model = LLaDAModelLM(config)
    assert model.get_input_embeddings() is model.model.transformer.wte
    assert model.get_output_embeddings() is model.model.transformer.ff_out
    # The network's vocabulary is the embedding size.
    assert model.vocab_size == 96
    assert model.get_input_embeddings().weight.shape == (96, 32)


def test_the_registry_holds_the_llada_pair_and_registers_only_when_called(
    plain_auto: Register,
) -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    assert PLAIN_MODELS.count((LLaDAConfig, LLaDAModelLM)) == 1
    assert "llada" not in CONFIG_MAPPING
    plain_auto(register_plain_models)
    assert CONFIG_MAPPING["llada"] is LLaDAConfig
    assert AutoModel._model_mapping[LLaDAConfig] is LLaDAModelLM
    # Calling it again changes nothing.
    register_plain_models()
    assert CONFIG_MAPPING["llada"] is LLaDAConfig


def test_the_llama_named_network_takes_its_rotary_table_from_the_shared_mixin() -> None:
    # The rotary table was moved, not changed: both networks use one code.
    assert issubclass(LLaDAModel, LLaDARotary)
    for name in ("_cpu_rotary", "rotary_table", "rotary_at"):
        assert getattr(LLaDAModel, name) is getattr(LLaDARotary, name)
        assert getattr(LLaDAModelLM, name) is getattr(LLaDARotary, name)
        assert name not in LLaDAModel.__dict__


def test_the_registration_refuses_another_llada_configuration(
    plain_auto: Register,
) -> None:
    from transformers import AutoConfig, PreTrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    class ThirdPartyConfig(PreTrainedConfig):
        model_type = "llada"

    plain_auto(lambda: AutoConfig.register("llada", ThirdPartyConfig))
    with pytest.raises(ValueError, match="llada"):
        register_plain_models()
    # Nothing was replaced or added.
    assert CONFIG_MAPPING["llada"] is ThirdPartyConfig
    assert LLaDAConfig not in AutoModel._model_mapping


def test_the_registration_refuses_another_model_for_the_configuration(
    plain_auto: Register,
) -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    class ThirdPartyModel(LLaDAModelLM):
        pass

    plain_auto(lambda: AutoModel.register(LLaDAConfig, ThirdPartyModel))
    with pytest.raises(ValueError, match="already registered"):
        register_plain_models()
    assert AutoModel._model_mapping[LLaDAConfig] is ThirdPartyModel
    assert "llada" not in CONFIG_MAPPING
