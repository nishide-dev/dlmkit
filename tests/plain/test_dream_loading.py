"""Loading and saving the Dream network under the publishers' names.

A small checkpoint in the published layout (``config.json`` and safetensors
under the publishers' tensor names) is read with ``from_pretrained`` alone:
no conversion. The loading information is checked explicitly to be empty,
the tensors are the published ones, the default save writes the published
names and values, and reading the save back is again empty and equal. The
network's output is compared bit for bit with the port's on the same
weights.

The small file says ``torch_dtype: bfloat16``, as the published ones do, and
holds float32 tensors, so the tests that compare values ask for float32.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import AutoConfig, AutoModel, DynamicCache, PreTrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel

import dlmkit.models
from dlmkit.models import DreamModel as PortedDreamModel
from dlmkit.models._network import DiffusionNetwork
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.dream._network_call import DreamNetworkCall
from dlmkit.models.dream._plain_configuration import DreamConfig
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.protocols import _effective_capabilities
from tests.models.ports.test_ports import (
    _tiny_dream_published,
    _tokens,
    _write_published,
)
from tests.support.bits import assert_same_bits

Register = Callable[[Callable[[], object]], None]

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")


def _assert_empty(info: dict[str, Any]) -> None:
    assert set(info) == set(LOADING_INFO)
    for kind in LOADING_INFO:
        assert len(info[kind]) == 0, (kind, info[kind])


def _load_auto(directory: Path) -> DreamModel:
    model, info = AutoModel.from_pretrained(
        directory, dtype=torch.float32, output_loading_info=True
    )
    _assert_empty(info)
    assert type(model) is DreamModel
    return model


def test_a_published_checkpoint_loads_with_nothing_missing_unexpected_or_mismatched(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    state, reference = _write_published(tmp_path / "published", "dream")
    model = _load_auto(tmp_path / "published")
    assert type(model.config) is DreamConfig
    # The tensors are the published ones, under the published names.
    assert sorted(model.state_dict()) == sorted(state)
    assert sorted(state) == sorted(reference.state_dict())
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name], name)


def test_the_class_loads_the_checkpoint_without_a_registration(tmp_path: Path) -> None:
    state, _ = _write_published(tmp_path / "published", "dream")
    # transformers' annotation (the model alone) does not describe the pair.
    model, info = cast(
        tuple[DreamModel, dict[str, Any]],
        DreamModel.from_pretrained(
            tmp_path / "published", dtype=torch.float32, output_loading_info=True
        ),
    )
    _assert_empty(info)
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name], name)


@pytest.mark.parametrize("original_format", [None, True, False])
def test_the_save_writes_the_published_names_and_values(
    tmp_path: Path, plain_auto: Register, original_format: bool | None
) -> None:
    """With no renaming at loading, the save writes the published names
    whatever the value of ``save_original_format`` (and by default)."""
    plain_auto(register_plain_models)
    state, _ = _write_published(tmp_path / "published", "dream")
    model = _load_auto(tmp_path / "published")
    if original_format is None:
        model.save_pretrained(tmp_path / "saved")
    else:
        model.save_pretrained(tmp_path / "saved", save_original_format=original_format)
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert sorted(saved) == sorted(state)
    for name, value in state.items():
        assert_same_bits(saved[name], value, name)


def test_a_saved_model_reads_back_with_nothing_missing_and_the_same_values(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    _write_published(tmp_path / "published", "dream")
    model = _load_auto(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    again = _load_auto(tmp_path / "saved")
    assert sorted(again.state_dict()) == sorted(model.state_dict())
    for name, value in model.state_dict().items():
        assert_same_bits(again.state_dict()[name], value, name)
    assert again.config.to_dict() | {"_name_or_path": None} == (
        model.config.to_dict() | {"_name_or_path": None}
    )


def test_the_default_precision_is_the_files(tmp_path: Path) -> None:
    """transformers loads in the precision the configuration names; the
    port's conversion ignores the field."""
    state, _ = _write_published(tmp_path / "published", "dream")
    model = DreamModel.from_pretrained(tmp_path / "published")
    assert model.dtype == torch.bfloat16
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name].to(torch.bfloat16), name)
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert {value.dtype for value in saved.values()} == {torch.bfloat16}


# --- The outputs are the port's ----------------------------------------------


def _padding() -> Tensor:
    """Valid positions of two rows of 12: the first padded on the left."""
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[0, :3] = False
    return valid


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize("padded", [False, True], ids=["full", "padded"])
@pytest.mark.parametrize("shift_logits", [True, False], ids=["shifted", "unshifted"])
def test_the_outputs_are_the_ports_bit_for_bit(
    tmp_path: Path, shift_logits: bool, padded: bool, attention: str
) -> None:
    _, port = _write_published(tmp_path / "published", "dream")
    port.set_attn_implementation(attention)
    port.config.shift_logits = shift_logits
    model = DreamModel.from_pretrained(
        tmp_path / "published",
        dtype=torch.float32,
        attn_implementation=attention,
        shift_logits=shift_logits,
    ).eval()
    # The file's use_cache is kept, and differs from the port's.
    assert model.config.use_cache is True
    assert port.config.use_cache is False
    mask = _padding() if padded else None
    tokens = _tokens()
    with torch.no_grad():
        actual = model(input_ids=tokens, attention_mask=mask).logits
        expected = port(input_ids=tokens, attention_mask=mask).logits
    assert bool(expected.isfinite().all())
    assert_same_bits(actual, expected, "logits")


@pytest.mark.parametrize("call", ["shifted", "structured", "cached"])
@pytest.mark.parametrize("kind", ["plain", "ported"])
def test_the_call_does_not_depend_on_return_dict(
    tmp_path: Path, kind: str, call: str
) -> None:
    """transformers' backbone returns a tuple under ``return_dict=False``;
    each of the call's three paths asks it for an output with names."""
    _, port = _write_published(tmp_path, "dream")
    model: Any = port
    if kind == "plain":
        model = DreamModel.from_pretrained(tmp_path, dtype=torch.float32).eval()
    model.config.shift_logits = call == "shifted"
    structure = torch.ones(12, 12, dtype=torch.bool).tril(3).expand(2, 1, 12, 12)
    logits = []
    for return_dict in (True, False):
        model.config.return_dict = return_dict
        arguments: dict[str, Any] = {
            "shifted": {},
            "structured": {"attention_mask": structure},
            "cached": {"cache": DynamicCache()},
        }[call]
        with torch.no_grad():
            logits.append(model(input_ids=_tokens(), **arguments).logits)
    assert_same_bits(logits[1], logits[0], "logits")


def test_the_backbone_creates_no_cache_though_the_file_asks_for_one(
    tmp_path: Path,
) -> None:
    _write_published(tmp_path / "published", "dream")
    model = DreamModel.from_pretrained(tmp_path / "published").eval()
    assert model.config.use_cache is True
    given: list[object] = []
    model.model.layers[0].register_forward_pre_hook(
        lambda module, args, kwargs: given.append(kwargs["cache"]), with_kwargs=True
    )
    with torch.no_grad():
        model(input_ids=_tokens())
        # transformers' own backbone reads the field and creates one: the
        # hook would see it.
        Qwen2Model.forward(model.model, input_ids=_tokens())
    assert given[0] is None
    assert given[1] is not None


# --- The declarations --------------------------------------------------------


def _tiny() -> DreamConfig:
    return DreamConfig(**_tiny_dream_published())


def test_the_network_shares_the_ports_call_without_its_class() -> None:
    assert DreamModel.__bases__ == (
        DreamNetworkCall,
        DiffusionNetwork,
        Qwen2PreTrainedModel,
    )
    assert issubclass(DreamModel, OwnNamesOnSave)
    # The composed class can be removed without this one.
    assert not issubclass(DreamModel, PortedDreamModel)
    for name in ("capabilities", "forward"):
        assert vars(DreamModel)[name] is vars(DreamNetworkCall)[name], name


def test_the_declarations_of_the_network() -> None:
    assert DreamModel.config_class is DreamConfig
    assert DreamModel.base_model_prefix == "model"
    assert DreamModel._no_split_modules == ["Qwen2DecoderLayer"]
    assert DreamModel._tied_weights_keys == PortedDreamModel._tied_weights_keys
    assert DreamModel.supports_gradient_checkpointing is True
    assert DreamModel._init_weights is Qwen2PreTrainedModel._init_weights
    assert DreamModel.reads_time is False
    assert DreamModel.reads_tokens is True
    assert DreamModel.state_type is PortedDreamModel.state_type
    assert DreamModel.cache_layer_types == PortedDreamModel.cache_layer_types


def test_the_capabilities_follow_the_shift_and_are_the_ports(tmp_path: Path) -> None:
    _, port = _write_published(tmp_path, "dream")
    model = DreamModel(_tiny())
    for shift in (True, False):
        model.config.shift_logits = port.config.shift_logits = shift
        assert model.capabilities == port.capabilities
        # Declared by this class for its own forward.
        assert _effective_capabilities(model, "forward")[0] == port.capabilities
    assert "prefix_cache" in model.capabilities


def test_the_network_does_not_generate() -> None:
    model = DreamModel(_tiny())
    assert not model.can_generate()
    assert not hasattr(model, "generate")


def test_the_embeddings_are_the_published_modules() -> None:
    model = DreamModel(_tiny())
    assert model.get_input_embeddings() is model.model.embed_tokens
    assert model.get_output_embeddings() is model.lm_head
    assert model.vocab_size == 64
    assert model.lm_head.weight is not model.model.embed_tokens.weight


# --- The registration --------------------------------------------------------


def test_the_registry_holds_the_dream_pair_and_registers_only_when_called(
    plain_auto: Register,
) -> None:
    assert (DreamConfig, DreamModel) in PLAIN_MODELS
    assert "Dream" not in CONFIG_MAPPING
    plain_auto(register_plain_models)
    assert CONFIG_MAPPING["Dream"] is DreamConfig
    assert AutoModel._model_mapping[DreamConfig] is DreamModel
    # Calling it again changes nothing.
    register_plain_models()
    assert CONFIG_MAPPING["Dream"] is DreamConfig


def test_the_registration_refuses_another_dream_configuration(
    plain_auto: Register,
) -> None:
    class ThirdPartyConfig(PreTrainedConfig):
        model_type = "Dream"

    plain_auto(lambda: AutoConfig.register("Dream", ThirdPartyConfig))
    with pytest.raises(ValueError, match="Dream"):
        register_plain_models()
    # Nothing was replaced or added, for the other pairs either.
    assert CONFIG_MAPPING["Dream"] is ThirdPartyConfig
    for config, _ in PLAIN_MODELS:
        assert config not in AutoModel._model_mapping


def test_the_public_names_are_still_the_ports() -> None:
    assert dlmkit.models.DreamModel is PortedDreamModel
    assert dlmkit.models.DreamModel is not DreamModel
    assert dlmkit.models.DreamConfig is not DreamConfig
    assert dlmkit.models.DreamConfig.model_type == "dlmkit_dream"
