"""Loading and saving UDLM's and Duo's networks under the publishers' names.

Small checkpoints in the published layouts (the published ``config.json`` at
small sizes, seeded random weights) are read with ``from_pretrained`` alone:
no renaming, no conversion. The predictions are compared, bit for bit on the
CPU, with those of the network of the composed presets (``udlm_config``,
``duo_config``) with the same weights in the same process. No published
weights are read.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import DDiTModel
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.ddit._plain_modeling import BD3LM
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from tests.models.test_udlm_duo import _published_layout
from tests.plain.ddit_layouts import checks, udlm_duo
from tests.support.auto_registry import call_registration, restored_auto_registry
from tests.support.bits import assert_same_bits, same_bits
from tests.support.copies import on_copies
from tests.support.stored_frequencies import check_stored_frequencies
from tests.support.stored_time_range import NAMES

Register = Callable[[Callable[[], object]], None]

FILES = list(udlm_duo.PUBLISHED)


def _change(directory: Path, change: Callable[[Tensor], Tensor]) -> None:
    """Rewrite the stored rotary frequencies of the file."""
    tensors = udlm_duo.read(directory)
    tensors[udlm_duo.FREQUENCIES] = change(tensors[udlm_duo.FREQUENCIES]).contiguous()
    udlm_duo.rewrite(directory, tensors)


# --- the save check -------------------------------------------------------------


@pytest.mark.parametrize("name", FILES)
def test_a_published_checkpoint_is_read_saved_and_read_back(
    tmp_path: Path, plain_auto: Register, name: str
) -> None:
    plain_auto(register_plain_models)
    tensors, network = udlm_duo.write(tmp_path / "published", name)
    model = checks.load(tmp_path / "published")
    assert type(model) is udlm_duo.CLASSES[name]
    checks.assert_same_tensors(model.state_dict(), tensors)
    again = checks.assert_saves_as_published(model, tmp_path / "saved", tensors)
    for read in (model, again):
        checks.assert_same_predictions(
            read, network, udlm_duo.VOCAB[name], time_conditioning=True
        )
    for directory in ("published", "saved"):
        check_stored_frequencies(
            tmp_path / directory / "model.safetensors",
            udlm_duo.FREQUENCIES,
            udlm_duo.HEAD_DIM,
        )


@pytest.mark.parametrize("name", FILES)
def test_the_class_loads_the_checkpoint_without_a_registration(
    tmp_path: Path, name: str
) -> None:
    tensors, _ = udlm_duo.write(tmp_path, name)
    assert udlm_duo.PUBLISHED[name]["model_type"] not in CONFIG_MAPPING
    model = udlm_duo.CLASSES[name].from_pretrained(tmp_path)
    checks.assert_same_tensors(model.state_dict(), tensors)


def test_the_names_and_shapes_are_the_published_ones() -> None:
    """The names and shapes of the safetensors headers, 131 in each file."""
    with torch.device("meta"):
        models = {30522: UDLM(UDLMConfig()), 50258: DUO(DUOConfig())}
    for vocab_size, model in models.items():
        shapes = {name: tuple(v.shape) for name, v in model.state_dict().items()}
        assert shapes == _published_layout(vocab_size) and len(shapes) == 131


@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_a_tensor_that_does_not_fit_is_reported(
    tmp_path: Path, plain_auto: Register, name: str
) -> None:
    """``cond_map`` is what a UDLM trained with labels also holds."""
    plain_auto(register_plain_models)
    tensors, _ = udlm_duo.write(tmp_path, name)
    stray, missing = "backbone.cond_map.embedding_table.weight", "sigma_map.mlp.0.bias"
    del tensors[f"backbone.{missing}"]
    udlm_duo.rewrite(tmp_path, {**tensors, stray: torch.zeros(2, 8)})
    _, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert set(info["unexpected_keys"]) == {stray}
    assert set(info["missing_keys"]) == {f"backbone.{missing}"}
    assert not info["mismatched_keys"]


# --- the stored rotary frequencies ---------------------------------------------------


@pytest.mark.parametrize("info", [False, True])
@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize(
    "change",
    [
        lambda v: v * 1.01,
        lambda v: v * torch.nan,
        # One value of 32, past the tolerance of 2^-20.
        lambda v: torch.cat([v[:-1], v[-1:] * (1 + 2**-18)]),
    ],
    ids=["scaled", "nan", "one_value"],
)
def test_deviating_frequencies_fail_the_load(
    tmp_path: Path,
    plain_auto: Register,
    name: str,
    change: Callable[[Tensor], Tensor],
    info: bool,
) -> None:
    plain_auto(register_plain_models)
    udlm_duo.write(tmp_path, name)
    checks.load(tmp_path)
    _change(tmp_path, change)
    for entry in (AutoModel, udlm_duo.CLASSES[name]):
        with pytest.raises(ValueError, match="inv_freq deviates"):
            entry.from_pretrained(tmp_path, output_loading_info=info)


@pytest.mark.parametrize("offload_buffers", [False, True])
def test_deviating_frequencies_fail_a_load_with_a_device_map(
    tmp_path: Path, offload_buffers: bool
) -> None:
    """Also when ``offload_buffers`` leaves the stored values on the disk."""
    pytest.importorskip("accelerate")
    directory = tmp_path / "model"
    udlm_duo.write(directory, "duo")
    places = dict.fromkeys(
        ("vocab_embed", "sigma_map", "blocks", "output_layer"), "cpu"
    )
    options: dict[str, Any] = {
        "device_map": {
            f"backbone.{module}": place
            for module, place in {**places, "rotary_emb": "disk"}.items()
        },
        "offload_folder": str(tmp_path / "offload"),
        "offload_buffers": offload_buffers,
    }
    model = DUO.from_pretrained(directory, **options)
    assert model.backbone.rotary_emb.inv_freq.is_meta == offload_buffers
    _change(directory, lambda v: v * 1.01)
    with pytest.raises(ValueError, match="inv_freq deviates"):
        DUO.from_pretrained(directory, **options)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_the_stored_values_keep_their_bits_when_the_file_is_read_in_a_dtype(
    tmp_path: Path, name: str, dtype: torch.dtype
) -> None:
    tensors, _ = udlm_duo.write(tmp_path, name)
    model = udlm_duo.CLASSES[name].from_pretrained(tmp_path, dtype=dtype)
    assert {p.dtype for p in model.parameters()} == {dtype}
    stored = udlm_duo.FREQUENCIES
    assert_same_bits(model.state_dict()[stored], tensors[stored], stored)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_a_model_cast_and_saved_is_read_back(
    tmp_path: Path, name: str, dtype: torch.dtype
) -> None:
    """``Module.to(dtype)`` casts the stored frequencies with the weights; the
    rounded formula is not taken for another one."""
    udlm_duo.write(tmp_path / "published", name)
    model_class = udlm_duo.CLASSES[name]
    model: torch.nn.Module = model_class.from_pretrained(tmp_path / "published")
    model.to(dtype)
    assert isinstance(model, model_class)
    model.save_pretrained(tmp_path / "cast")
    assert udlm_duo.read(tmp_path / "cast")[udlm_duo.FREQUENCIES].dtype == dtype
    model_class.from_pretrained(tmp_path / "cast")
    _change(tmp_path / "cast", lambda v: v * 1.05)
    with pytest.raises(ValueError, match="inv_freq deviates"):
        model_class.from_pretrained(tmp_path / "cast")


# --- the output, the time and the rotary expression ----------------------------------


@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_the_logits_are_the_last_layers_output(tmp_path: Path, name: str) -> None:
    udlm_duo.write(tmp_path, name)
    model = udlm_duo.CLASSES[name].from_pretrained(tmp_path)
    outputs: list[Tensor] = []
    model.get_output_embeddings().register_forward_hook(
        lambda _module, _inputs, output: outputs.append(output)
    )
    call = next(iter(checks.inputs(udlm_duo.VOCAB[name], time_conditioning=True)))
    with torch.no_grad():
        assert_same_bits(model(**call).logits, outputs[0], "logits")


@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_the_time_and_the_rotary_expression_change_the_logits(
    tmp_path: Path, name: str
) -> None:
    """So the comparisons with the composed network tell another time and the
    other float32 expression apart."""
    udlm_duo.write(tmp_path, name)
    model = udlm_duo.CLASSES[name].from_pretrained(tmp_path)
    other = udlm_duo.composed_network(name, rotary_frequencies="negative_power")
    call = next(iter(checks.inputs(udlm_duo.VOCAB[name], time_conditioning=True)))
    with torch.no_grad():
        logits, others, later = on_copies(
            call,
            lambda own: model(**own).logits,
            lambda own: other(**own).logits,
            lambda own: model(**own | {"timestep": own["timestep"] + 1}).logits,
        )
    assert not same_bits(logits, others)
    assert not same_bits(logits, later)


# --- the classes and their registration --------------------------------------------


@pytest.mark.parametrize("name", FILES)
def test_the_names_are_those_the_published_file_points_to(name: str) -> None:
    published, model_class = udlm_duo.PUBLISHED[name], udlm_duo.CLASSES[name]
    config_class = model_class.config_class
    assert config_class is not None
    assert published["architectures"] == [model_class.__name__]
    assert published["model_type"] == config_class.model_type
    assert published["auto_map"]["AutoConfig"].endswith(f".{config_class.__name__}")
    # Private: no public name of the package.
    for private in (model_class.__name__, config_class.__name__):
        assert private not in dlmkit.models.__all__
        assert not hasattr(dlmkit.models, private)


@pytest.mark.parametrize("name", ["udlm-lm1b", "duo"])
def test_the_declarations_of_the_network(tmp_path: Path, name: str) -> None:
    _, network = udlm_duo.write(tmp_path, name)
    model: Any = udlm_duo.CLASSES[name].from_pretrained(tmp_path)
    assert isinstance(model, OwnNamesOnSave) and not isinstance(model, DDiTModel)
    for declared in ("capabilities", "reads_tokens", "reads_time", "vocab_size"):
        assert getattr(model, declared) == getattr(network, declared), declared
    assert not model.can_generate() and not hasattr(model, "generate")
    with pytest.raises(ValueError, match="needs timestep"):
        model(torch.zeros(2, 4, dtype=torch.long))


@pytest.mark.parametrize("plain_first", [False, True])
def test_the_pairs_are_registered_only_when_called_and_in_either_order(
    tmp_path: Path, plain_first: bool
) -> None:
    for pair in ((UDLMConfig, UDLM), (DUOConfig, DUO)):
        assert PLAIN_MODELS.count(pair) == 1
        assert pair[0].model_type not in CONFIG_MAPPING
    for name in FILES:
        udlm_duo.write(tmp_path / name, name)
    udlm_duo.composed_network("duo").save_pretrained(tmp_path / "today")
    order = [dlmkit.models._register, register_plain_models]
    with restored_auto_registry():
        CONFIG_MAPPING._extra_content.clear()
        AutoModel._model_mapping._extra_content.clear()
        for register in reversed(order) if plain_first else order:
            call_registration(register)
        for name in FILES:
            assert type(checks.load(tmp_path / name)) is udlm_duo.CLASSES[name]
        assert type(checks.load(tmp_path / "today")) is DDiTModel


@pytest.mark.parametrize("trust_remote_code", [None, False, True])
@pytest.mark.parametrize("name", FILES)
def test_the_registered_classes_come_before_the_publishers_code(
    tmp_path: Path, plain_auto: Register, name: str, trust_remote_code: bool | None
) -> None:
    """The file's ``auto_map`` names modules that are not in the directory, so
    following it would fail. transformers prefers a registered class that is
    not its own, whatever ``trust_remote_code`` says."""
    plain_auto(register_plain_models)
    udlm_duo.write(tmp_path, name)
    assert "AutoConfig" in udlm_duo.small_config(name)["auto_map"]
    options = {"trust_remote_code": trust_remote_code}
    config = AutoConfig.from_pretrained(tmp_path, **options)
    assert type(config) is udlm_duo.CLASSES[name].config_class
    assert type(checks.load(tmp_path, **options)) is udlm_duo.CLASSES[name]
    # The other Auto class that the file's auto_map names is not registered.
    assert type(config) not in AutoModelForMaskedLM._model_mapping


def test_a_duo_file_goes_to_its_own_class_and_not_to_bd3lms(
    tmp_path: Path, plain_auto: Register
) -> None:
    """``BD3LMConfig`` accepts every field of Duo's file. The Auto classes go
    by the ``model_type``, so they give Duo's class. Read with ``BD3LM`` all
    the same, the file gives a network that does not read the time, and the
    loading information reports BD3-LM's two scalars as missing."""
    udlm_duo.write(tmp_path, "duo")
    plain_auto(register_plain_models)
    assert type(AutoConfig.from_pretrained(tmp_path)) is DUOConfig
    model: Any = checks.load(tmp_path)
    assert type(model) is DUO and model.reads_time
    loaded: Any = BD3LM.from_pretrained(tmp_path, output_loading_info=True)
    forced, info = loaded
    assert not forced.reads_time
    assert set(info["missing_keys"]) == set(NAMES)
    assert not info["unexpected_keys"] and not info["mismatched_keys"]
