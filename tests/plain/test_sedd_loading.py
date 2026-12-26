"""SEDD's networks from files in the two published layouts: the conversion of
``sedd-small``'s, and ``sedd-noeos-owt``'s read as it is.

The files are small, with seeded random weights; no published weights are
read. The predictions are compared, bit for bit on the CPU, with those of the
composed models' network (``DDiTModel``) with the same weights in the same
process. The outputs that the earlier implementation recorded for its small
SEDD cases were made with the other float32 expression of the rotary
frequencies, which only the test classes of ``ddit_layouts/sedd.py`` select.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import AutoModel, PreTrainedModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import DDiTModel, convert_checkpoint
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.ddit._plain_configuration import BD3LMConfig, SEDDConfig
from dlmkit.models.ddit._plain_conversion import convert_sedd_checkpoint
from dlmkit.models.ddit._plain_modeling import BD3LM, SEDD
from tests.golden import golden
from tests.models.test_udlm_duo import _published_layout
from tests.plain.ddit_layouts import checks, files, sedd
from tests.support.auto_registry import call_registration, restored_auto_registry
from tests.support.bits import assert_same_bits, same_bits
from tests.support.copies import on_copies
from tests.support.golden_models import golden_model
from tests.support.stored_frequencies import check_stored_frequencies
from tests.support.stored_time_range import NAMES

Register = Callable[[Callable[[], object]], None]

PREFIXED = f"backbone.{sedd.FREQUENCIES}"


def _saved_model(directory: Path, layout: str) -> tuple[Path, str]:
    """A directory that ``from_pretrained`` reads, in one of the layouts, and
    the name of its rotary frequencies."""
    if layout == "noeos":
        sedd.write_noeos(directory)
        return directory, PREFIXED
    sedd.write_small(directory / "published")
    convert_sedd_checkpoint(directory / "published").save_pretrained(directory)
    return directory, sedd.FREQUENCIES


def _change(directory: Path, name: str, change: Callable[[Tensor], Tensor]) -> None:
    file = directory / "model.safetensors"
    tensors = load_file(file)
    tensors[name] = change(tensors[name]).contiguous()
    save_file(tensors, file, metadata={"format": "pt"})


# --- the save checks -------------------------------------------------------------


def test_the_converted_checkpoint_is_saved_and_read_back(
    tmp_path: Path, plain_auto: Register
) -> None:
    tensors, network = sedd.write_small(tmp_path / "published")
    model = convert_sedd_checkpoint(tmp_path / "published")
    assert type(model) is SEDD and not model.training
    assert {name: getattr(model.config, name) for name in files.SIZES} == files.SIZES
    checks.assert_same_tensors(model.state_dict(), tensors)
    plain_auto(register_plain_models)
    again = checks.assert_saves_as_published(model, tmp_path / "saved", tensors)
    for read in (model, again):
        checks.assert_same_predictions(
            read, network, files.VOCAB, time_conditioning=True
        )
    check_stored_frequencies(
        tmp_path / "saved" / "model.safetensors", sedd.FREQUENCIES, sedd.HEAD_DIM
    )


def test_the_file_with_the_prefix_is_read_saved_and_read_back(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    tensors, network = sedd.write_noeos(tmp_path / "published")
    model = checks.load(tmp_path / "published")
    assert type(model) is BD3LM and model.reads_time
    assert model.time_range() == files.STORED_RANGE
    checks.assert_same_tensors(model.state_dict(), tensors)
    again = checks.assert_saves_as_published(model, tmp_path / "saved", tensors)
    for read in (model, again):
        checks.assert_same_predictions(
            read, network, files.VOCAB, time_conditioning=True
        )


def test_the_names_and_shapes_are_the_published_ones() -> None:
    """The names and shapes read from the headers: 131 in ``sedd-small``,
    ``duo``'s without the prefix; 133 in ``sedd-noeos-owt``, ``duo``'s and the
    two scalars."""
    with torch.device("meta"):
        small = SEDD(SEDDConfig())
        noeos = BD3LM(
            BD3LMConfig(time_conditioning=True, block_size=1024, cross_attn=False)
        )
    layout = _published_layout(50258)
    expected = {name.removeprefix("backbone."): size for name, size in layout.items()}
    shapes = {name: tuple(value.shape) for name, value in small.state_dict().items()}
    assert shapes == expected and len(shapes) == 131
    shapes = {name: tuple(value.shape) for name, value in noeos.state_dict().items()}
    assert shapes == layout | dict.fromkeys(NAMES, ()) and len(shapes) == 133


# --- what the conversion refuses ---------------------------------------------------


@pytest.mark.parametrize(
    ("name", "change", "match"),
    [
        ("sigma_map.mlp.0.bias", None, r"missing \['sigma_map\.mlp\.0\.bias'\]"),
        (sedd.FREQUENCIES, None, r"missing \['rotary_emb\.inv_freq'\]"),
        ("extra", lambda _: torch.zeros(2), r"unexpected \['extra'\]"),
        ("blocks.0.norm1.weight", lambda v: v[:-1], "has shape"),
        ("blocks.0.norm1.weight", lambda v: v.double(), r"is torch\.float64"),
        ("blocks.0.norm1.weight", lambda _: 3, "is int"),
        (sedd.FREQUENCIES, lambda v: v * 1.01, "inv_freq deviates"),
        (sedd.FREQUENCIES, lambda v: v * torch.nan, "inv_freq deviates"),
        # One value of 32, past the tolerance of 2^-20.
        (
            sedd.FREQUENCIES,
            lambda v: torch.cat([v[:-1], v[-1:] * (1 + 2**-18)]),
            "inv_freq deviates",
        ),
        (sedd.FREQUENCIES, lambda v: v.to(torch.bfloat16), r"is torch\.bfloat16"),
    ],
)
def test_a_checkpoint_that_does_not_fit_is_not_converted(
    tmp_path: Path, name: str, change: Callable[[Any], Any] | None, match: str
) -> None:
    tensors: dict[str, Any] = dict(sedd.write_small(tmp_path)[0])
    value = tensors.pop(name, None)
    if change is not None:
        tensors[name] = change(value)
    torch.save(tensors, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match=match):
        convert_sedd_checkpoint(tmp_path)


class _Other:
    """An object that a pickle can hold and a weights-only read refuses."""


def test_a_pickle_with_another_object_is_not_read(tmp_path: Path) -> None:
    tensors, _ = sedd.write_small(tmp_path)
    torch.save({**tensors, "extra": _Other()}, tmp_path / "pytorch_model.bin")
    with pytest.raises(Exception, match="Weights only load failed"):
        convert_sedd_checkpoint(tmp_path)


def test_settings_the_network_does_not_implement_are_not_converted(
    tmp_path: Path,
) -> None:
    sedd.write_small(tmp_path)
    settings = sedd.small_settings()
    settings["graph"]["type"] = "uniform"
    (tmp_path / "config.json").write_text(json.dumps(settings))
    with pytest.raises(ValueError, match=r"graph\.type = 'uniform'"):
        convert_sedd_checkpoint(tmp_path)


def test_the_existing_conversion_has_the_published_size_whatever_the_settings_say(
    tmp_path: Path,
) -> None:
    """``convert_checkpoint("sedd-small", ...)`` with a ``config.json`` that
    states the small sizes: a checkpoint of the published size is converted,
    and one of the stated size is refused."""
    sedd.write_small(tmp_path)
    with pytest.raises(
        ValueError, match=r"does not fit sedd-small: missing .*blocks\.11\."
    ):
        convert_checkpoint("sedd-small", tmp_path)
    # Each tensor repeats one stored number, so the file is small.
    layout = {
        name.removeprefix("backbone."): size
        for name, size in _published_layout(50258).items()
    }
    tensors = {
        name: torch.tensor(float(index)).expand(size)
        for index, (name, size) in enumerate(layout.items())
    }
    tensors[sedd.FREQUENCIES] = files.stored_frequencies()
    torch.save(tensors, tmp_path / "pytorch_model.bin")
    network = convert_checkpoint("sedd-small", tmp_path).network
    found = {
        files.published_name(name, ""): value
        for name, value in network.state_dict().items()
    }
    assert found.keys() == tensors.keys() - {sedd.FREQUENCIES}
    for name, value in found.items():
        assert value.shape == layout[name], name
        assert bool((value == tensors[name]).all()), name


# --- the stored rotary frequencies ---------------------------------------------------


@pytest.mark.parametrize("info", [False, True])
@pytest.mark.parametrize("layout", ["small", "noeos"])
@pytest.mark.parametrize(
    "change",
    [
        lambda v: v * 1.01,
        lambda v: v * torch.nan,
        lambda v: torch.cat([v[:-1], v[-1:] * (1 + 2**-18)]),
    ],
    ids=["scaled", "nan", "one_value"],
)
def test_deviating_frequencies_fail_the_load(
    tmp_path: Path,
    plain_auto: Register,
    layout: str,
    change: Callable[[Tensor], Tensor],
    info: bool,
) -> None:
    plain_auto(register_plain_models)
    directory, name = _saved_model(tmp_path, layout)
    checks.load(directory)
    _change(directory, name, change)
    for entry in (AutoModel, SEDD if layout == "small" else BD3LM):
        with pytest.raises(ValueError, match="inv_freq deviates"):
            entry.from_pretrained(directory, output_loading_info=info)


@pytest.mark.parametrize(
    ("place", "offload_buffers"), [("cpu", False), ("disk", False), ("disk", True)]
)
def test_deviating_frequencies_fail_a_load_with_a_device_map(
    tmp_path: Path, place: str, offload_buffers: bool
) -> None:
    """Also when ``offload_buffers`` leaves the stored values on the disk."""
    pytest.importorskip("accelerate")
    directory, name = _saved_model(tmp_path / "model", "small")
    places = dict.fromkeys(
        ("vocab_embed", "sigma_map", "blocks", "output_layer"), "cpu"
    )
    options: dict[str, Any] = {
        "device_map": {**places, "rotary_emb": place},
        "offload_folder": str(tmp_path / "offload"),
        "offload_buffers": offload_buffers,
    }
    model = SEDD.from_pretrained(directory, **options)
    assert model.rotary_emb.inv_freq.is_meta == offload_buffers
    _change(directory, name, lambda v: v * 1.01)
    with pytest.raises(ValueError, match="inv_freq deviates"):
        SEDD.from_pretrained(directory, **options)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
@pytest.mark.parametrize("layout", ["small", "noeos"])
def test_the_stored_values_keep_their_bits_when_the_file_is_read_in_a_dtype(
    tmp_path: Path, layout: str, dtype: torch.dtype
) -> None:
    directory, name = _saved_model(tmp_path, layout)
    model = (SEDD if layout == "small" else BD3LM).from_pretrained(
        directory, dtype=dtype
    )
    assert {p.dtype for p in model.parameters()} == {dtype}
    assert_same_bits(model.state_dict()[name], files.stored_frequencies(), name)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
@pytest.mark.parametrize("layout", ["small", "noeos"])
def test_a_model_cast_and_saved_is_read_back(
    tmp_path: Path, layout: str, dtype: torch.dtype
) -> None:
    """``Module.to(dtype)`` casts the stored frequencies with the weights; the
    rounded formula is not taken for another one. The model read back has the
    cast model's weights and predictions, and its frequencies in float32."""
    directory, name = _saved_model(tmp_path / "model", layout)
    model_class = SEDD if layout == "small" else BD3LM
    cast = model_class.from_pretrained(directory).to(dtype)
    cast.save_pretrained(tmp_path / "cast")
    stored = load_file(tmp_path / "cast" / "model.safetensors")
    checks.assert_same_tensors(stored, cast.state_dict())
    assert {value.dtype for value in stored.values()} == {dtype}
    again = model_class.from_pretrained(tmp_path / "cast")
    checks.assert_same_tensors(
        dict(again.named_parameters()), dict(cast.named_parameters())
    )
    assert_same_bits(again.state_dict()[name], stored[name].float(), name)
    checks.assert_same_predictions(again, cast, files.VOCAB, time_conditioning=True)
    _change(tmp_path / "cast", name, lambda v: v * 1.05)
    with pytest.raises(ValueError, match="inv_freq deviates"):
        model_class.from_pretrained(tmp_path / "cast")


# --- the output and the rotary expression ------------------------------------------


def test_the_logits_are_not_scaled_by_the_noise(tmp_path: Path) -> None:
    """The entries of the input tokens are not set to 0, and the logits are
    the last layer's output."""
    sedd.write_small(tmp_path)
    model = convert_sedd_checkpoint(tmp_path)
    outputs: list[Tensor] = []
    model.output_layer.linear.register_forward_hook(
        lambda _module, _inputs, output: outputs.append(output)
    )
    call = next(iter(checks.inputs(files.VOCAB, time_conditioning=True)))
    with torch.no_grad():
        logits = model(**call).logits
    assert_same_bits(logits, outputs[0], "logits")
    assert bool((logits.gather(-1, call["input_ids"][..., None]) != 0).all())


NEGATIVE_POWER: dict[str, type[PreTrainedModel]] = {
    "small": sedd.NegativePowerSEDD,
    "noeos": sedd.NegativePowerBD3LM,
}


@pytest.mark.parametrize("layout", list(NEGATIVE_POWER))
def test_the_two_rotary_expressions_are_told_apart(tmp_path: Path, layout: str) -> None:
    """The classes compute the publisher's expression; the test classes, the
    one of the composed preset's default. Each gives the logits of the
    composed network with the same expression and not of the other."""
    directory, _ = _saved_model(tmp_path, layout)
    plain = (SEDD if layout == "small" else BD3LM).from_pretrained(directory)
    other = NEGATIVE_POWER[layout].from_pretrained(directory)
    networks = [
        files.todays_network(time_conditioning=True, rotary_frequencies=expression)
        for expression in ("reciprocal", "negative_power")
    ]
    for model, network in zip((plain, other), networks, strict=True):
        checks.assert_same_predictions(
            model, network, files.VOCAB, time_conditioning=True
        )
    call = next(iter(checks.inputs(files.VOCAB, time_conditioning=True)))
    with torch.no_grad():
        assert not same_bits(
            *on_copies(
                call,
                lambda own: plain(**own).logits,
                lambda own: other(**own).logits,
            )
        )


@pytest.mark.parametrize("key", ["a", "b", "c"])
@pytest.mark.parametrize("name", ["sedd_absorbing_ddit", "sedd_uniform_ddit"])
@pytest.mark.parametrize("layout", list(NEGATIVE_POWER))
def test_the_golden_network_outputs_by_the_goldens_rule(
    golden_case, layout: str, name: str, key: str
) -> None:
    """With the expression the outputs were recorded with, which the product
    classes do not have. ``golden.assert_matches`` compares bit for bit only
    under the recorded torch release with one intra-op thread; otherwise it
    allows a tolerance."""
    case = golden_case(name)
    today = golden_model(case).network
    assert isinstance(today, DDiTModel)
    config = today.config
    assert config.rotary_frequencies == "negative_power"
    sizes: dict[str, Any] = {
        "vocab_size": config.vocab_size,
        "hidden_dim": config.hidden_size,
        "n_blocks": config.num_layers,
        "n_heads": config.num_heads,
        "cond_dim": config.cond_dim,
        "dropout": config.dropout,
    }
    one_block = sedd.NOEOS | {"block_size": 1024, "var_min": False}
    model = (
        sedd.NegativePowerSEDD(sedd.NegativePowerSEDDConfig(**sizes))
        if layout == "small"
        else sedd.NegativePowerBD3LM(
            sedd.NegativePowerBD3LMConfig(**sizes, **one_block)
        )
    ).eval()
    prefix = "backbone." if layout == "noeos" else ""
    missing, unexpected = model.load_state_dict(
        {files.published_name(n, prefix): v for n, v in today.state_dict().items()},
        strict=False,
    )
    assert missing == [prefix + sedd.FREQUENCIES] and not unexpected
    recorded = f"predict/{key}"
    state = case.with_prefix(f"{recorded}/state")
    with torch.no_grad():
        logits = model(
            state["x"],
            case.tensor(f"{recorded}/denoiser/input/total_noise"),
            state.get("attention_mask"),
        ).logits
    golden.assert_matches(
        logits, case.tensor(f"{recorded}/denoiser/output"), what="network output"
    )


# --- the class and its registration ------------------------------------------------


def test_the_declarations_of_the_network() -> None:
    model = SEDD(SEDDConfig(**files.SIZES))
    today = files.todays_network(time_conditioning=True)
    assert issubclass(SEDD, OwnNamesOnSave) and not issubclass(SEDD, DDiTModel)
    for name in ("capabilities", "reads_tokens", "reads_time", "vocab_size"):
        assert getattr(model, name) == getattr(today, name), name
    assert not model.can_generate() and not hasattr(model, "generate")
    with pytest.raises(ValueError, match="needs timestep"):
        model(torch.zeros(2, 4, dtype=torch.long))
    # Private: no public name of the package.
    for name in ("SEDD", "SEDDConfig"):
        assert name not in dlmkit.models.__all__
        assert not hasattr(dlmkit.models, name)


@pytest.mark.parametrize("plain_first", [False, True])
def test_the_pair_is_registered_only_when_called_and_in_either_order(
    tmp_path: Path, plain_first: bool
) -> None:
    assert PLAIN_MODELS.count((SEDDConfig, SEDD)) == 1
    assert "sedd" not in CONFIG_MAPPING
    small, _ = _saved_model(tmp_path / "small", "small")
    noeos, _ = _saved_model(tmp_path / "noeos", "noeos")
    files.todays_network(time_conditioning=True).save_pretrained(tmp_path / "today")
    order = [dlmkit.models._register, register_plain_models]
    with restored_auto_registry():
        CONFIG_MAPPING._extra_content.clear()
        AutoModel._model_mapping._extra_content.clear()
        for register in reversed(order) if plain_first else order:
            call_registration(register)
        assert type(checks.load(small)) is SEDD
        assert type(checks.load(noeos)) is BD3LM
        assert type(checks.load(tmp_path / "today")) is DDiTModel
