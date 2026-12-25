"""Loading and saving MDLM's network under the publisher's names.

A small checkpoint in the published layout (``config.json`` and safetensors
under the publisher's tensor names, with seeded weights) is read with
``from_pretrained`` alone: no renaming, no conversion. The loading
information is empty; the save writes the published names and values, the
stored rotary frequencies included; and reading it back is again empty and
equal. The network does not compute with the stored frequencies, so their
values are checked against the formula separately, on the file.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import DDiTModel
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.ddit._plain_configuration import MDLMConfig
from dlmkit.models.ddit._plain_modeling import MDLM, VocabEmbedding
from tests.models.test_udlm_duo import _published_layout
from tests.plain.ddit_layouts import checks, files
from tests.support.bits import assert_same_bits
from tests.support.stored_frequencies import check_stored_frequencies

Register = Callable[[Callable[[], object]], None]

FREQUENCIES = "backbone.rotary_emb.inv_freq"
HEAD_DIM = files.WIDTH // files.HEADS


def _rewrite(directory: Path, tensors: dict[str, Tensor]) -> Path:
    file = directory / "model.safetensors"
    save_file(tensors, file, metadata={"format": "pt"})
    return file


def _tiny() -> MDLM:
    torch.manual_seed(0)
    return MDLM(MDLMConfig(**files.SIZES))


# --- the save check -------------------------------------------------------------


def test_a_published_checkpoint_is_read_saved_and_read_back(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    tensors, network = files.write(tmp_path / "published", "mdlm")
    check_stored_frequencies(
        tmp_path / "published" / "model.safetensors", FREQUENCIES, HEAD_DIM
    )
    model = checks.load(tmp_path / "published")
    assert type(model) is MDLM and type(model.config) is MDLMConfig
    assert not model.training
    checks.assert_same_tensors(model.state_dict(), tensors)
    again = checks.assert_saves_as_published(model, tmp_path / "saved", tensors)
    check_stored_frequencies(
        tmp_path / "saved" / "model.safetensors", FREQUENCIES, HEAD_DIM
    )
    for read in (model, again):
        checks.assert_same_predictions(
            read, network, files.VOCAB, time_conditioning=False
        )


def test_the_class_loads_the_checkpoint_without_a_registration(tmp_path: Path) -> None:
    tensors, _ = files.write(tmp_path, "mdlm")
    assert "mdlm" not in CONFIG_MAPPING
    checks.assert_same_tensors(MDLM.from_pretrained(tmp_path).state_dict(), tensors)


@pytest.mark.parametrize("original_format", [True, False])
def test_the_save_writes_the_published_names_in_either_format(
    tmp_path: Path, original_format: bool
) -> None:
    tensors, _ = files.write(tmp_path / "published", "mdlm")
    MDLM.from_pretrained(tmp_path / "published").save_pretrained(
        tmp_path / "saved", save_original_format=original_format
    )
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    checks.assert_same_tensors(saved, tensors)


def test_every_published_name_and_shape_is_the_models() -> None:
    """Against the names and shapes of the real file's header."""
    with torch.device("meta"):
        model = MDLM(MDLMConfig())
    shapes = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    assert shapes == _published_layout(50258)


@pytest.mark.parametrize(
    "stray", ["backbone.extra", "vocab_embed.embedding\n", "extra"]
)
def test_a_tensor_the_model_does_not_hold_is_reported(
    tmp_path: Path, plain_auto: Register, stray: str
) -> None:
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path, "mdlm")
    _rewrite(tmp_path, {**tensors, stray: torch.zeros(2)})
    _, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert set(info["unexpected_keys"]) == {stray}
    assert not info["missing_keys"] and not info["mismatched_keys"]


def test_transformers_leaves_out_other_frequencies_and_the_save_shows_it(
    tmp_path: Path, plain_auto: Register
) -> None:
    """transformers drops every unexpected name that contains
    ``rotary_emb.inv_freq`` from the loading information of a model with such
    a buffer. The comparison of the saved names with the file's finds it."""
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path / "published", "mdlm")
    stray = "backbone.blocks.0.rotary_emb.inv_freq"
    extended = {**tensors, stray: torch.zeros(2)}
    _rewrite(tmp_path / "published", extended)
    checks.load(tmp_path / "published").save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert set(extended) - set(saved) == {stray}


# --- the stored rotary frequencies ------------------------------------------------


def _deviating(values: Tensor) -> dict[str, Tensor]:
    one = values.clone()
    one[-1] *= 1 + 2.0**-19
    nan = values.clone()
    nan[3] = torch.nan
    return {"all": values * 1.01, "one_value": one, "nan": nan}


@pytest.mark.parametrize("case", ["all", "one_value", "nan"])
def test_deviating_frequencies_load_and_save_unnoticed_and_fail_the_check(
    tmp_path: Path, plain_auto: Register, case: str
) -> None:
    """The load itself cannot tell: that is why the values are checked."""
    plain_auto(register_plain_models)
    tensors, network = files.write(tmp_path / "published", "mdlm")
    tensors[FREQUENCIES] = _deviating(tensors[FREQUENCIES])[case]
    file = _rewrite(tmp_path / "published", tensors)
    model = checks.load(tmp_path / "published")
    checks.assert_same_tensors(model.state_dict(), tensors)
    # The save writes the deviating values as they are, and they read back.
    again = checks.assert_saves_as_published(model, tmp_path / "saved", tensors)
    for read in (model, again):
        checks.assert_same_predictions(
            read, network, files.VOCAB, time_conditioning=False
        )
    for checked in (file, tmp_path / "saved" / "model.safetensors"):
        with pytest.raises(ValueError, match=r"inv_freq deviates"):
            check_stored_frequencies(checked, FREQUENCIES, HEAD_DIM)


def test_the_value_check_refuses_another_dtype_or_shape_and_a_missing_tensor(
    tmp_path: Path,
) -> None:
    tensors, _ = files.write(tmp_path, "mdlm")
    values = tensors.pop(FREQUENCIES)
    for stored, match in (
        ({FREQUENCIES: values.double()}, "expected torch.float32"),
        ({FREQUENCIES: values[:-1].clone()}, "has shape"),
        ({}, "has no"),
    ):
        file = _rewrite(tmp_path, {**tensors, **stored})
        with pytest.raises(ValueError, match=match):
            check_stored_frequencies(file, FREQUENCIES, HEAD_DIM)


def test_both_float32_expressions_pass_the_value_check(tmp_path: Path) -> None:
    """The file stores the reciprocal expression; a new model's buffer holds
    the one it computes with. They differ in their last bits only."""
    model = _tiny()
    model.save_pretrained(tmp_path)
    check_stored_frequencies(tmp_path / "model.safetensors", FREQUENCIES, HEAD_DIM)
    assert not torch.equal(
        model.backbone.rotary_emb.inv_freq, files.stored_frequencies()
    )


def test_missing_frequencies_are_reported_and_computed(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path, "mdlm")
    del tensors[FREQUENCIES]
    _rewrite(tmp_path, tensors)
    model, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert set(info["missing_keys"]) == {FREQUENCIES}
    rotary = model.backbone.rotary_emb
    assert_same_bits(rotary.inv_freq, rotary.computed(), "frequencies")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_the_stored_frequencies_keep_their_bits_in_another_dtype(
    tmp_path: Path, plain_auto: Register, dtype: torch.dtype
) -> None:
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path / "published", "mdlm")
    model = checks.load(tmp_path / "published", dtype=dtype)
    assert {p.dtype for p in model.parameters()} == {dtype}
    assert [name for name, _ in model.named_buffers()] == [FREQUENCIES]
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    for state in (model.state_dict(), saved):
        assert_same_bits(state[FREQUENCIES], tensors[FREQUENCIES], "frequencies")


def test_casting_the_module_rounds_the_stored_frequencies(tmp_path: Path) -> None:
    """``Module.to(dtype)`` casts every floating-point buffer. The logits,
    which compute the frequencies, stay today's; a save made after the cast
    no longer has the published values."""
    _, network = files.write(tmp_path / "published", "mdlm")
    model = MDLM.from_pretrained(tmp_path / "published").to(torch.bfloat16)
    checks.assert_same_predictions(
        model, network.to(torch.bfloat16), files.VOCAB, time_conditioning=False
    )
    model.save_pretrained(tmp_path / "saved")
    with pytest.raises(ValueError, match="bfloat16"):
        check_stored_frequencies(
            tmp_path / "saved" / "model.safetensors", FREQUENCIES, HEAD_DIM
        )


# --- the class ------------------------------------------------------------------


def test_the_names_are_those_the_published_file_points_to() -> None:
    published = files.LAYOUTS["mdlm"].config
    assert published["architectures"] == [MDLM.__name__]
    assert published["model_type"] == MDLMConfig.model_type
    assert published["auto_map"]["AutoConfig"].endswith(f".{MDLMConfig.__name__}")
    # Private: no public name of the package.
    for name in ("MDLM", "MDLMConfig"):
        assert name not in dlmkit.models.__all__
        assert not hasattr(dlmkit.models, name)


def test_the_declarations_of_the_network() -> None:
    model = _tiny()
    today = files.todays_network()
    assert issubclass(MDLM, OwnNamesOnSave) and not issubclass(MDLM, DDiTModel)
    for name in ("capabilities", "reads_tokens", "reads_time", "vocab_size"):
        assert getattr(model, name) == getattr(today, name), name
    for name in ("state_type", "state_inputs", "cache_layer_types"):
        assert getattr(MDLM, name) is getattr(DDiTModel, name), name
    assert MDLM.supports_gradient_checkpointing is (
        DDiTModel.supports_gradient_checkpointing
    )
    assert model.config._attn_implementation == "sdpa"
    assert not model.can_generate() and not hasattr(model, "generate")


def test_the_embeddings_are_not_replaced_nor_resized() -> None:
    model = _tiny()
    assert type(model.get_input_embeddings()) is VocabEmbedding
    assert model.get_output_embeddings() is model.backbone.output_layer.linear
    for network in (model, model.backbone):
        with pytest.raises(NotImplementedError, match="vocabulary"):
            network.resize_token_embeddings(files.VOCAB + 8)
        with pytest.raises(NotImplementedError, match="vocabulary"):
            network.set_input_embeddings(nn.Embedding(files.VOCAB, files.WIDTH))
        with pytest.raises(NotImplementedError, match="output layer"):
            network.set_output_embeddings(nn.Linear(files.WIDTH, files.VOCAB))


def test_a_new_model_starts_with_the_rules_of_todays_network() -> None:
    state = _tiny().state_dict()
    zero = {name for name, value in state.items() if not value.any()}
    modulated = ["blocks.0", "blocks.1", "output_layer"]
    assert zero == {
        f"backbone.{module}.{part}"
        for module in (
            *(f"{m}.adaLN_modulation" for m in modulated),
            "output_layer.linear",
        )
        for part in ("weight", "bias")
    }
    for name, value in state.items():
        if "norm" in name:
            assert torch.equal(value, torch.ones_like(value)), name
    table = state["backbone.vocab_embed.embedding"]
    bound = files.WIDTH**-0.5
    assert 0.9 * bound < table.abs().max() <= bound


# --- the registration -----------------------------------------------------------


def test_the_registry_holds_the_pair_and_registers_only_when_called(
    plain_auto: Register,
) -> None:
    assert PLAIN_MODELS.count((MDLMConfig, MDLM)) == 1
    assert "mdlm" not in CONFIG_MAPPING
    plain_auto(register_plain_models)
    # Calling it again changes nothing.
    register_plain_models()
    assert CONFIG_MAPPING["mdlm"] is MDLMConfig
    assert AutoModel._model_mapping[MDLMConfig] is MDLM


def test_the_registration_refuses_another_configuration_and_registers_nothing(
    plain_auto: Register,
) -> None:
    class ThirdPartyConfig(PreTrainedConfig):
        model_type = "mdlm"

    plain_auto(lambda: AutoConfig.register("mdlm", ThirdPartyConfig))
    with pytest.raises(ValueError, match="mdlm"):
        register_plain_models()
    assert CONFIG_MAPPING["mdlm"] is ThirdPartyConfig
    for config, _ in PLAIN_MODELS:
        assert config not in AutoModel._model_mapping, config


def test_loading_options_do_not_change_the_loaded_values(tmp_path: Path) -> None:
    tensors, _ = files.write(tmp_path, "mdlm")
    options: dict[str, Any] = {"low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
    model = MDLM.from_pretrained(tmp_path, **options)
    checks.assert_same_tensors(model.state_dict(), tensors)
