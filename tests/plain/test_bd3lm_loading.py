"""Loading and saving BD3-LM's network under the publisher's names, and
reading from the model what a checkpoint says of its method.

A small checkpoint in the published layout (seeded random weights) is read
with ``from_pretrained`` alone: no renaming, no conversion. The loading
information is empty; the save writes the published names and values, the
stored rotary frequencies and the stored range of training times included;
and reading it back is again empty and equal. The values that the network
does not compute with are checked separately, on the file: a file with
others loads without a message.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import DDiTModel
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.ddit._plain_configuration import BD3LMConfig
from dlmkit.models.ddit._plain_modeling import BD3LM
from tests.models.test_udlm_duo import _published_layout
from tests.plain.ddit_layouts import checks, files
from tests.support.bits import assert_same_bits
from tests.support.stored_frequencies import check_stored_frequencies
from tests.support.stored_time_range import (
    NAMES,
    PUBLISHED_RANGES,
    check_stored_time_range,
)

Register = Callable[[Callable[[], object]], None]

FREQUENCIES = "backbone.rotary_emb.inv_freq"
HEAD_DIM = files.WIDTH // files.HEADS


def _rewrite(directory: Path, tensors: dict[str, Tensor]) -> Path:
    file = directory / "model.safetensors"
    save_file(tensors, file, metadata={"format": "pt"})
    return file


def _with_range(
    directory: Path, low: Tensor, high: Tensor
) -> tuple[Path, dict[str, Tensor]]:
    """A published file that stores ``low`` and ``high``, and its tensors."""
    tensors, _ = files.write(directory, "bd3lm")
    tensors |= dict(zip(NAMES, (low, high), strict=True))
    return _rewrite(directory, tensors), tensors


# --- the save check -------------------------------------------------------------


def test_a_published_checkpoint_is_read_saved_and_read_back(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    tensors, network = files.write(tmp_path / "published", "bd3lm")
    model = checks.load(tmp_path / "published")
    assert type(model) is BD3LM and type(model.config) is BD3LMConfig
    checks.assert_same_tensors(model.state_dict(), tensors)
    again = checks.assert_saves_as_published(model, tmp_path / "saved", tensors)
    for read in (model, again):
        checks.assert_same_predictions(
            read, network, files.VOCAB, time_conditioning=False
        )
    for directory in ("published", "saved"):
        file = tmp_path / directory / "model.safetensors"
        check_stored_frequencies(file, FREQUENCIES, HEAD_DIM)
        check_stored_time_range(file, files.STORED_RANGE)


def test_the_class_loads_the_checkpoint_without_a_registration(tmp_path: Path) -> None:
    tensors, _ = files.write(tmp_path, "bd3lm")
    assert "bd3lm" not in CONFIG_MAPPING
    checks.assert_same_tensors(BD3LM.from_pretrained(tmp_path).state_dict(), tensors)


def test_the_names_and_shapes_are_mdlms_and_the_two_scalars() -> None:
    """The headers of the four published files hold the names of
    ``mdlm-owt``'s and the two scalars."""
    with torch.device("meta"):
        model = BD3LM(BD3LMConfig())
    shapes = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    assert shapes == _published_layout(50258) | dict.fromkeys(NAMES, ())


@pytest.mark.parametrize("stray", ["backbone.extra", "sampling_eps_mid", "extra"])
def test_a_tensor_the_model_does_not_hold_is_reported(
    tmp_path: Path, plain_auto: Register, stray: str
) -> None:
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path, "bd3lm")
    _rewrite(tmp_path, {**tensors, stray: torch.zeros(2)})
    _, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert set(info["unexpected_keys"]) == {stray}
    assert not info["missing_keys"] and not info["mismatched_keys"]


def test_other_frequencies_are_left_out_and_the_saved_names_show_it(
    tmp_path: Path, plain_auto: Register
) -> None:
    """transformers does not report an unexpected name that contains
    ``rotary_emb.inv_freq``; comparing the saved names with the file's finds
    it."""
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path / "published", "bd3lm")
    stray = "backbone.blocks.0.rotary_emb.inv_freq"
    _rewrite(tmp_path / "published", {**tensors, stray: torch.zeros(2)})
    checks.load(tmp_path / "published").save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert {*tensors, stray} - set(saved) == {stray}


# --- the values the network does not compute with ----------------------------------


def test_deviating_values_load_and_save_unnoticed_and_fail_the_checks(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    tensors, network = files.write(tmp_path / "published", "bd3lm")
    tensors[FREQUENCIES] = tensors[FREQUENCIES] * 1.01
    low = torch.tensor(files.STORED_RANGE[0])
    tensors[NAMES[0]] = torch.nextafter(low, torch.tensor(1.0))
    file = _rewrite(tmp_path / "published", tensors)
    model = checks.load(tmp_path / "published")
    checks.assert_saves_as_published(model, tmp_path / "saved", tensors)
    checks.assert_same_predictions(model, network, files.VOCAB, time_conditioning=False)
    for checked in (file, tmp_path / "saved" / "model.safetensors"):
        with pytest.raises(ValueError, match="inv_freq deviates"):
            check_stored_frequencies(checked, FREQUENCIES, HEAD_DIM)
        with pytest.raises(ValueError, match="sampling_eps_min is"):
            check_stored_time_range(checked, files.STORED_RANGE)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda value: value.double(), "expected torch.float32"),
        (lambda value: value.to(torch.bfloat16), "expected torch.float32"),
        (lambda value: value[None], "has shape"),
        (lambda value: value * torch.nan, "is nan"),
        (lambda value: value * 0.999, "in float32"),
        (None, "has no"),
    ],
)
def test_the_range_check_refuses_another_tensor(
    tmp_path: Path, name: str, change: Callable[[Tensor], Tensor] | None, match: str
) -> None:
    tensors, _ = files.write(tmp_path, "bd3lm")
    value = tensors.pop(name)
    if change is not None:
        tensors[name] = change(value).clone()
    file = _rewrite(tmp_path, tensors)
    with pytest.raises(ValueError, match=rf"{name}.*{match}|{match} {name}"):
        check_stored_time_range(file, files.STORED_RANGE)


# --- what a method takes from the model ---------------------------------------------


@pytest.mark.parametrize("block_size", list(PUBLISHED_RANGES))
def test_the_range_read_from_the_model_is_the_files(
    tmp_path: Path, block_size: int
) -> None:
    expected = PUBLISHED_RANGES[block_size]
    stored = [torch.tensor(value, dtype=torch.float32) for value in expected]
    file, _ = _with_range(tmp_path, *stored)
    check_stored_time_range(file, expected)
    read = BD3LM.from_pretrained(tmp_path).time_range()
    assert read == expected
    assert all(type(value) is float for value in read)
    for value, tensor in zip(read, stored, strict=True):
        assert_same_bits(torch.tensor(value, dtype=torch.float32), tensor, "range")


def test_any_stored_float32_is_read_exactly(tmp_path: Path) -> None:
    """Also values that no short decimal names: rounded to float32, what is
    read has the stored bits."""
    generator = torch.Generator().manual_seed(3)
    model = BD3LM(BD3LMConfig(**files.SIZES))
    for pair in torch.rand(200, 2, generator=generator).sort(dim=1).values:
        stored = dict(zip(NAMES, pair, strict=True))
        model.load_state_dict(stored, strict=False)
        read = model.time_range()
        assert read is not None
        assert_same_bits(torch.tensor(read, dtype=torch.float32), pair, "range")


def test_the_block_length_is_read_from_the_configuration(tmp_path: Path) -> None:
    files.write(tmp_path, "bd3lm", block_size=8)
    assert BD3LM.from_pretrained(tmp_path).config.block_size == 8


@pytest.mark.parametrize("name", ["bfloat16", "half", "double"])
def test_the_range_is_read_before_a_cast_and_refused_after_it(
    tmp_path: Path, name: str
) -> None:
    """``Module.to(dtype)`` casts the scalars with every other buffer."""
    files.write(tmp_path, "bd3lm")
    model = BD3LM.from_pretrained(tmp_path)
    assert model.time_range() == files.STORED_RANGE
    getattr(model, name)()
    dtype = model.sampling_eps_min.dtype
    assert dtype != torch.float32
    with pytest.raises(ValueError, match="sampling_eps_min") as refused:
        model.time_range()
    assert str(refused.value) == (
        f"sampling_eps_min is {dtype}, not the torch.float32 the checkpoint "
        "stores: the range may have been rounded; read it before casting the model"
    )


def test_a_cast_to_bfloat16_and_back_rounds_the_range_unnoticed(
    tmp_path: Path,
) -> None:
    """A known limit, pinned and not wanted: the scalars are float32 again
    with rounded values, and the model holds no trace of it. A file saved
    from it fails the check of the values."""
    files.write(tmp_path / "published", "bd3lm")
    model = BD3LM.from_pretrained(tmp_path / "published")
    model.to(torch.bfloat16).to(torch.float32)
    # The bfloat16 neighbours of 0.45 and 0.95, exact in float32.
    assert model.time_range() == (0.44921875, 0.94921875)
    model.save_pretrained(tmp_path / "saved")
    with pytest.raises(ValueError, match=r"sampling_eps_min is 0\.44921875"):
        check_stored_time_range(
            tmp_path / "saved" / "model.safetensors", files.STORED_RANGE
        )


@pytest.mark.parametrize(
    "dtype", [None, torch.float32, torch.bfloat16, torch.float16, torch.float64]
)
def test_reading_the_file_in_another_dtype_keeps_the_stored_values(
    tmp_path: Path, plain_auto: Register, dtype: torch.dtype | None
) -> None:
    """An ordinary load (not quantized, nothing offloaded) in the dtypes
    listed. For bfloat16 and float16, transformers' loader applies the
    class's list of names to keep in float32; for a tensor without such an
    entry it takes the dtype of the model's own tensor, float32 for these
    buffers. The two agree here, so this does not tell which one acted. Other
    ways to load are not tested. Without ``dtype`` the weights have the
    file's, float32 too."""
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path, "bd3lm")
    options = {} if dtype is None else {"dtype": dtype}
    model = checks.load(tmp_path, **options)
    weights = dtype or torch.float32
    assert {p.dtype for p in model.parameters()} == {weights}
    assert {name for name, _ in model.named_buffers()} == {FREQUENCIES, *NAMES}
    assert isinstance(model, BD3LM)
    for name, value in model.named_buffers():
        assert_same_bits(value, tensors[name], name)
    assert model.time_range() == files.STORED_RANGE


def test_a_range_of_another_dtype_is_refused(tmp_path: Path) -> None:
    """``load_state_dict(assign=True)`` puts the tensors given in place."""
    tensors, _ = files.write(tmp_path, "bd3lm")
    model = BD3LM.from_pretrained(tmp_path)
    rounded = {name: tensors[name].to(torch.bfloat16) for name in NAMES}
    model.load_state_dict(rounded, strict=False, assign=True)
    with pytest.raises(ValueError, match=r"sampling_eps_min is torch\.bfloat16"):
        model.time_range()


def test_a_file_that_says_it_stores_no_range_has_none(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path / "published", "bd3lm", var_min=False)
    kept = {name: value for name, value in tensors.items() if name not in NAMES}
    _rewrite(tmp_path / "published", kept)
    model = checks.load(tmp_path / "published")
    assert isinstance(model, BD3LM)
    assert model.time_range() is None
    checks.assert_saves_as_published(model, tmp_path / "saved", kept)
    # With the scalars in it, that file has two tensors the model does not hold.
    _rewrite(tmp_path / "published", tensors)
    _, info = AutoModel.from_pretrained(
        tmp_path / "published", output_loading_info=True
    )
    assert set(info["unexpected_keys"]) == set(NAMES)


@pytest.mark.parametrize("missing", [NAMES, NAMES[:1]])
def test_a_missing_bound_is_reported_and_takes_the_configurations(
    tmp_path: Path, plain_auto: Register, missing: tuple[str, ...]
) -> None:
    plain_auto(register_plain_models)
    tensors, _ = files.write(tmp_path, "bd3lm")
    _rewrite(tmp_path, {n: v for n, v in tensors.items() if n not in missing})
    model, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert set(info["missing_keys"]) == set(missing)
    high = 0.999 if len(missing) == 2 else files.STORED_RANGE[1]
    assert model.time_range() == (0.001, high)


def test_a_new_model_has_the_configurations_range() -> None:
    config = BD3LMConfig(**files.SIZES, sampling_eps_min=0.2, sampling_eps_max=0.7)
    assert BD3LM(config).time_range() == (0.2, 0.7)
    assert BD3LM(BD3LMConfig(**files.SIZES, var_min=False)).time_range() is None


# --- the class ------------------------------------------------------------------


def test_the_names_are_those_the_published_file_points_to() -> None:
    published = files.LAYOUTS["bd3lm"].config
    assert published["architectures"] == [BD3LM.__name__]
    assert published["model_type"] == BD3LMConfig.model_type
    assert published["auto_map"]["AutoConfig"].endswith(f".{BD3LMConfig.__name__}")
    # Private: no public name of the package.
    for name in ("BD3LM", "BD3LMConfig"):
        assert name not in dlmkit.models.__all__
        assert not hasattr(dlmkit.models, name)


def test_the_declarations_of_the_network() -> None:
    model = BD3LM(BD3LMConfig(**files.SIZES))
    today = files.todays_network(rotary_frequencies="reciprocal")
    assert issubclass(BD3LM, OwnNamesOnSave) and not issubclass(BD3LM, DDiTModel)
    for name in ("capabilities", "reads_tokens", "reads_time", "vocab_size"):
        assert getattr(model, name) == getattr(today, name), name
    assert not model.can_generate() and not hasattr(model, "generate")


def test_the_registry_holds_the_pair_and_registers_only_when_called(
    plain_auto: Register,
) -> None:
    assert PLAIN_MODELS.count((BD3LMConfig, BD3LM)) == 1
    assert "bd3lm" not in CONFIG_MAPPING
    plain_auto(register_plain_models)
    assert CONFIG_MAPPING["bd3lm"] is BD3LMConfig
    assert AutoModel._model_mapping[BD3LMConfig] is BD3LM
