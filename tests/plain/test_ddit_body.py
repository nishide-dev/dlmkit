"""The shared body of the published DDiT networks, in both arrangements.

One body reads and writes the layouts with and without the prefix
``backbone.``, with either expression of the rotary frequencies and with or
without time conditioning. The classes in use fix those settings and have
tests of their own (``test_mdlm_*.py``, ``test_bd3lm_*.py``,
``test_sedd_*.py``, ``test_udlm_duo_*.py``). Here ``BD3LM`` reads the BD3-LM
layout with four tokens per block, and trial classes over the same body
(``tests/plain/ddit_layouts``) read the layouts of SEDD, UDLM and Duo, which
shows that the body takes them unchanged. The trial SEDD layouts have the
rotary expression of ``sedd_config``'s default (``negative_power``), where
``SEDD`` and ``BD3LM``, which reads the time with one block only, compute the
publishers' (``reciprocal``). The files are small, with random weights; their
names are those of the published files (``tests/plain/ddit_layouts/files.py``
says where each list comes from). What is compared: the loading information
of ``AutoModel``, the names and bits of the save, and the logits of today's
``DDiTModel`` with the same weights, on the CPU. No published weights are
read.
"""

import itertools
import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel, DynamicCache, PreTrainedModel

import dlmkit.models
from dlmkit.models import DDiTModel, DiffusionLanguageModel
from dlmkit.models.ddit._plain_modeling import (
    BD3LM,
    MDLM,
    DDiTBody,
    VocabEmbedding,
)
from dlmkit.registry import to_config
from dlmkit.schedules import ClippedUniformTimeSampler
from tests.plain.ddit_layouts import checks, files
from tests.plain.ddit_layouts.trial_modeling import (
    CLIPPING,
    TrialDDiT,
    TrialDDiTConfig,
    TrialPrefixedDDiT,
    TrialPrefixedDDiTConfig,
)
from tests.support.auto_registry import call_registration, restored_auto_registry
from tests.support.bits import assert_same_bits, same_bits

CLASSES = {
    "bd3lm": BD3LM,
    "sedd_small": TrialDDiT,
    "sedd_noeos": TrialPrefixedDDiT,
    "udlm": TrialPrefixedDDiT,
    "duo": TrialPrefixedDDiT,
}


@pytest.fixture(autouse=True)
def registered(plain_auto) -> None:
    plain_auto(checks.register)


# --- one body, with and without the prefix -------------------------------------


@pytest.mark.parametrize("layout", list(CLASSES))
def test_a_layout_is_read_saved_and_read_back_with_todays_predictions(
    layout: str, tmp_path: Path
) -> None:
    tensors, network = files.write(tmp_path / "published", layout)
    spec = files.LAYOUTS[layout]
    model = checks.load(tmp_path / "published")
    assert type(model) is CLASSES[layout]
    checks.assert_same_tensors(model.state_dict(), tensors)
    again = checks.assert_saves_as_published(model, tmp_path / "saved", tensors)
    for read in (model, again):
        checks.assert_same_predictions(
            read,
            network,
            spec.config["vocab_size"],
            time_conditioning=spec.time_conditioning,
        )


def test_the_layout_without_the_prefix_is_read_from_a_pickle_too(
    tmp_path: Path,
) -> None:
    """``sedd-small`` is published as ``pytorch_model.bin``."""
    tensors, _ = files.write(tmp_path / "published", "sedd_small")
    (tmp_path / "published" / "model.safetensors").unlink()
    torch.save(tensors, tmp_path / "published" / "pytorch_model.bin")
    model = checks.load(tmp_path / "published")
    checks.assert_saves_as_published(model, tmp_path / "saved", tensors)


def test_the_same_body_is_under_both_arrangements(tmp_path: Path) -> None:
    files.write(tmp_path / "with", "mdlm")
    files.write(tmp_path / "without", "sedd_small")
    prefixed, bare = checks.load(tmp_path / "with"), checks.load(tmp_path / "without")
    assert type(prefixed.backbone) is DDiTBody
    assert isinstance(bare, DDiTBody)
    body = set(prefixed.backbone.state_dict())
    assert body == set(bare.state_dict())


def test_one_class_reads_the_other_arrangement_but_saves_its_own(
    tmp_path: Path,
) -> None:
    """transformers adds or strips ``base_model_prefix`` when it reads, and
    not when it saves: one class for both arrangements would read a file and
    not write it back under the file's names."""
    for source, target, read_by, config_class in (
        ("sedd_small", "mdlm", TrialPrefixedDDiT, TrialPrefixedDDiTConfig),
        ("duo", "sedd_small", TrialDDiT, TrialDDiTConfig),
    ):
        directory = tmp_path / source
        tensors, _ = files.write(directory, source)
        config = AutoConfig.from_pretrained(directory).to_dict()
        config.pop("model_type")
        # transformers' annotation (the model alone) does not describe the pair.
        model, info = cast(
            tuple[PreTrainedModel, dict[str, Any]],
            read_by.from_pretrained(
                directory, config=config_class(**config), output_loading_info=True
            ),
        )
        assert not any(info.values())
        model.save_pretrained(directory / "saved")
        saved = load_file(directory / "saved" / "model.safetensors")
        assert not set(saved) & set(tensors)
        prefix, other = files.LAYOUTS[source].prefix, files.LAYOUTS[target].prefix
        renamed = {
            other + name.removeprefix(prefix): value for name, value in tensors.items()
        }
        checks.assert_same_tensors(saved, renamed)


# --- predictions ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("time_conditioning", [False, True])
@pytest.mark.parametrize("expression", ["negative_power", "reciprocal"])
@pytest.mark.parametrize("layout", ["duo", "sedd_small"])
def test_predictions_equal_todays_in_both_expressions_and_time_settings(
    layout: str,
    expression: str,
    time_conditioning: bool,
    dtype: torch.dtype,
    tmp_path: Path,
) -> None:
    _, network = files.write(
        tmp_path / "published",
        layout,
        rotary_frequencies=expression,
        time_conditioning=time_conditioning,
    )
    network.save_pretrained(tmp_path / "today")
    today = DDiTModel.from_pretrained(tmp_path / "today", dtype=dtype)
    model = checks.load(tmp_path / "published", dtype=dtype)
    assert {p.dtype for p in model.parameters()} == {dtype}
    checks.assert_same_predictions(
        model, today, files.VOCAB, time_conditioning=time_conditioning
    )


def test_the_comparison_separates_the_two_expressions(tmp_path: Path) -> None:
    settings = {"rotary_frequencies": "negative_power", "time_conditioning": False}
    _, network = files.write(tmp_path / "published", "duo", **settings)
    other = checks.load(tmp_path / "published", rotary_frequencies="reciprocal")
    call = next(iter(checks.inputs(files.VOCAB, time_conditioning=False)))
    with torch.no_grad():
        assert not same_bits(other(**call).logits, network(**call).logits)


def test_the_cached_prefix_gives_todays_predictions(tmp_path: Path) -> None:
    _, network = files.write(tmp_path / "published", "bd3lm")
    model = checks.load(tmp_path / "published")
    tokens = next(iter(checks.inputs(files.VOCAB, time_conditioning=False)))
    clean, rest = tokens["input_ids"][:, :8], tokens["input_ids"][:, 8:]
    outputs = []
    for read in (model, network):
        cache = DynamicCache()
        with torch.no_grad():
            first = read(input_ids=clean, cache=cache).logits
            second = read(input_ids=rest, cache=cache).logits
        outputs.append((first, second))
    for actual, expected in zip(*outputs, strict=True):
        assert_same_bits(actual, expected, "cached")


def _gradients(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    gradients = {name: p.grad for name, p in model.named_parameters()}
    found = {name: value for name, value in gradients.items() if value is not None}
    assert len(found) == len(gradients)
    return found


@pytest.mark.parametrize("layout", ["duo", "sedd_small"])
def test_gradients_equal_todays(layout: str, tmp_path: Path) -> None:
    _, network = files.write(tmp_path / "published", layout)
    spec = files.LAYOUTS[layout]
    model = checks.load(tmp_path / "published")
    for read in (model, network):
        call = next(
            iter(checks.inputs(files.VOCAB, time_conditioning=spec.time_conditioning))
        )
        read(**call).logits.square().mean().backward()
    actual = _gradients(model)
    expected = {
        files.published_name(name, spec.prefix): gradient
        for name, gradient in _gradients(network).items()
    }
    checks.assert_same_tensors(actual, expected)


# --- the raw parameter ----------------------------------------------------------


@pytest.mark.parametrize("layout", ["mdlm", "sedd_small"])
def test_the_input_embedding_is_the_module_of_the_raw_parameter(
    layout: str, tmp_path: Path
) -> None:
    tensors, _ = files.write(tmp_path / "published", layout)
    model = checks.load(tmp_path / "published")
    embedding = model.get_input_embeddings()
    assert type(embedding) is VocabEmbedding
    assert isinstance(embedding, torch.nn.Embedding)
    assert [name for name, _ in embedding.named_parameters()] == ["embedding"]
    assert embedding.weight is embedding.embedding
    prefix = files.LAYOUTS[layout].prefix
    assert_same_bits(
        embedding.weight.detach(), tensors[f"{prefix}vocab_embed.embedding"], "table"
    )
    tokens = torch.tensor([[3, 0, 5]])
    assert_same_bits(embedding(tokens), embedding.embedding[tokens], "lookup")
    # The limit of the arrangement: a new parameter goes under its own name.
    table = torch.nn.Parameter(torch.zeros(files.VOCAB, files.WIDTH))
    with pytest.raises(KeyError, match="weight"):
        # The refused assignment is what is tested.
        embedding.weight = table  # ty: ignore[invalid-assignment]
    output = model.get_output_embeddings()
    assert output.weight.shape == (files.VOCAB, files.WIDTH)


def test_a_missing_table_is_initialised_and_reported(tmp_path: Path) -> None:
    tensors, _ = files.write(tmp_path / "published", "mdlm")
    del tensors["backbone.vocab_embed.embedding"]
    save_file(
        tensors, tmp_path / "published" / "model.safetensors", metadata={"format": "pt"}
    )
    model, info = AutoModel.from_pretrained(
        tmp_path / "published", output_loading_info=True
    )
    assert set(info["missing_keys"]) == {"backbone.vocab_embed.embedding"}
    table = model.get_input_embeddings().weight
    assert 0 < table.abs().max() <= files.WIDTH**-0.5


# --- the stored values ------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_the_stored_values_keep_their_bits_when_the_weights_change_dtype(
    dtype: torch.dtype, tmp_path: Path
) -> None:
    tensors, _ = files.write(tmp_path / "published", "bd3lm")
    model = checks.load(tmp_path / "published", dtype=dtype)
    assert {p.dtype for p in model.parameters()} == {dtype}
    buffers = dict(model.named_buffers())
    assert set(buffers) == {"backbone.rotary_emb.inv_freq", *CLIPPING}
    for name, value in buffers.items():
        assert_same_bits(value, tensors[name], name)
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    for name in buffers:
        assert_same_bits(saved[name], tensors[name], name)


def test_casting_the_module_rounds_the_stored_values(tmp_path: Path) -> None:
    """``Module.to(dtype)`` casts every floating-point buffer: the stored
    range is rounded, while the logits, which compute the frequencies, stay
    today's. The range configures the time sampler of the BD3-LM method, so a
    method built from the values after such a cast can have another time
    distribution; the effect on training or generation is not measured."""
    tensors, network = files.write(tmp_path / "published", "bd3lm")
    model = checks.load(tmp_path / "published").to(torch.bfloat16)
    for name, value in model.named_buffers():
        assert value.dtype == torch.bfloat16
        assert_same_bits(value, tensors[name].to(torch.bfloat16), name)
    assert float(model.sampling_eps_min) != float(tensors["sampling_eps_min"])
    checks.assert_same_predictions(
        model, network.to(torch.bfloat16), files.VOCAB, time_conditioning=False
    )


def test_a_file_without_the_stored_values_takes_the_configured_ones(
    tmp_path: Path,
) -> None:
    tensors, _ = files.write(tmp_path / "published", "bd3lm")
    names = {"backbone.rotary_emb.inv_freq", *CLIPPING}
    save_file(
        {name: value for name, value in tensors.items() if name not in names},
        tmp_path / "published" / "model.safetensors",
        metadata={"format": "pt"},
    )
    model, info = AutoModel.from_pretrained(
        tmp_path / "published", output_loading_info=True
    )
    assert set(info["missing_keys"]) == names
    assert_same_bits(
        model.backbone.rotary_emb.inv_freq, files.stored_frequencies(), "frequencies"
    )
    assert_same_bits(model.sampling_eps_min, torch.tensor(0.001), "low")
    assert_same_bits(model.sampling_eps_max, torch.tensor(0.999), "high")


def test_a_bd3lm_file_that_says_it_stores_no_range_has_none(tmp_path: Path) -> None:
    tensors, _ = files.write(tmp_path / "published", "bd3lm", var_min=False)
    kept = {name: value for name, value in tensors.items() if name not in CLIPPING}
    save_file(
        kept, tmp_path / "published" / "model.safetensors", metadata={"format": "pt"}
    )
    model = checks.load(tmp_path / "published")
    checks.assert_saves_as_published(model, tmp_path / "saved", kept)


# --- the thin classes --------------------------------------------------------------


ORDERS = list(itertools.permutations(["mdlm", "bd3lm", "today"]))


@pytest.mark.parametrize("order", ORDERS, ids="-".join)
def test_the_thin_classes_coexist_in_every_registration_order(
    order: tuple[str, ...], tmp_path: Path
) -> None:
    """``today`` is what ``import dlmkit.models`` registers. Each file is read
    with its own class. The composed model read from the BD3-LM file has the
    same network output, process, objective (its block size and time
    distribution included) and sampler as one read with no thin class
    registered."""
    networks = {name: files.write(tmp_path / name, name) for name in ("mdlm", "bd3lm")}
    networks["mdlm"][1].save_pretrained(tmp_path / "today")
    with restored_auto_registry():
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        CONFIG_MAPPING._extra_content.clear()
        AutoModel._model_mapping._extra_content.clear()
        with restored_auto_registry():
            call_registration(dlmkit.models._register)
            before = DiffusionLanguageModel.from_pretrained(tmp_path / "bd3lm")
        for name in order:
            if name == "today":
                call_registration(dlmkit.models._register)
            else:
                checks.register(name)
        for name, expected in (
            ("mdlm", MDLM),
            ("bd3lm", BD3LM),
            ("today", DDiTModel),
        ):
            model = checks.load(tmp_path / name)
            assert type(model) is expected
            network = networks["mdlm" if name == "today" else name][1]
            checks.assert_same_predictions(
                model, network, files.VOCAB, time_conditioning=False
            )
        composed = DiffusionLanguageModel.from_pretrained(tmp_path / "bd3lm")
        assert type(composed.network) is type(before.network) is DDiTModel
        checks.assert_same_predictions(
            composed.network, before.network, files.VOCAB, time_conditioning=False
        )
        objective = to_config(composed.objective)
        assert objective == to_config(before.objective)
        assert objective["block_size"] == 4
        assert objective["time_sampler"] == to_config(
            ClippedUniformTimeSampler(*files.STORED_RANGE)
        )
        assert to_config(composed.process) == to_config(before.process)
        assert composed.config.sampler == before.config.sampler


def test_the_thin_configuration_keeps_the_published_fields(tmp_path: Path) -> None:
    files.write(tmp_path / "bd3lm", "bd3lm")
    published = json.loads((tmp_path / "bd3lm" / "config.json").read_text())
    checks.load(tmp_path / "bd3lm").save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    assert saved["model_type"] == "bd3lm"
    for field in {*files.SIZES, "time_conditioning", "block_size", "cross_attn"} | {
        "var_min",
        *CLIPPING,
    }:
        assert saved[field] == published[field], field


# --- the calls that are refused ----------------------------------------------------


def test_the_call_with_time_conditioning_is_checked(tmp_path: Path) -> None:
    files.write(tmp_path / "published", "sedd_small")
    model = checks.load(tmp_path / "published")
    tokens = torch.zeros(2, 4, dtype=torch.long)
    assert model.capabilities == ("attention_structure", "position_ids")
    with pytest.raises(ValueError, match=r"TrialDDiT with .* needs timestep"):
        model(tokens)
    with pytest.raises(ValueError, match="one time per row"):
        model(tokens, torch.zeros(2, 4))
    with pytest.raises(ValueError, match="does not take a cache"):
        model(tokens, torch.zeros(2), cache=DynamicCache())
