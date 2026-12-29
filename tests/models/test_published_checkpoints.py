"""The data of the table of published checkpoints (``docs/models/loading.md``,
``tests/models/published_checkpoints.json``). That the table is the data is
checked in ``tests/test_docs.py``.

No weights are read. For every row the class named is the one that transformers
builds from the configuration of its family, and the method and the sampler
named are built and accept a small random model of that class with the published
vocabulary: the sampler runs its checks and is stopped at its first call of the
network. ``generate`` with the arguments of the row is stopped there too. This does not show that they are the publisher's settings, nor that the
files load."""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import (
    AutoModel,
    DiffusionGemmaConfig,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.methods
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionGemmaForBlockDiffusion, convert_checkpoint
from tests.models import test_udlm_duo
from tests.models.ports import test_diffusion_gemma as gemma
from tests.support.published_checkpoints import (
    CHECKPOINTS,
    generate_arguments,
    made,
)

pytestmark = pytest.mark.filterwarnings("error")

ROWS = {row["name"]: row for row in CHECKPOINTS}
each_row = pytest.mark.parametrize("name", list(ROWS))

DDIT = {"hidden_dim": 32, "n_blocks": 1, "n_heads": 2, "cond_dim": 8}
STANDARD = {
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
}
ENCODER = {"d_model": 16, "d_kv": 4, "d_ff": 32, "num_layers": 1, "num_heads": 4}
# Each class that reads a checkpoint: its model_type, and the sizes of a small
# model. The vocabulary is not given: the default is the published one.
SMALL: dict[str, tuple[str, dict[str, Any]]] = {
    "LLaDAModelLM": (
        "llada",
        {"d_model": 32, "n_layers": 1, "n_heads": 4, "mlp_hidden_size": 48},
    ),
    "DreamModel": ("Dream", STANDARD),
    "NemotronLabsDiffusionModel": ("nemotron_labs_diffusion", STANDARD),
    "NemotronLabsSigmaModel": ("nemotron_labs_sigma", STANDARD),
    "FlungModel": ("flung", {"d_model": 32, "depth": 2, "n_heads": 4}),
    "MDLM": ("mdlm", DDIT),
    "BD3LM": ("bd3lm", DDIT),
    "SEDD": ("sedd", DDIT),
    "UDLM": ("udlm", DDIT),
    "DUO": ("DUO", DDIT),
    "ELF": (
        "elf",
        {
            "hidden_size": 32,
            "num_layers": 1,
            "num_heads": 2,
            "bottleneck_dim": 8,
            "encoder": {"vocab_size": 32100, **ENCODER},
            "allow_random_encoder": True,
        },
    ),
}

WITHOUT_A_PROMPT = {"MDLM", "BD3LM", "SEDD", "UDLM", "DUO", "ELF"}


def _number(pattern: str, name: str) -> int | None:
    found = re.search(pattern, name)
    return None if found is None else int(found[1])


def _small_model(name: str) -> Any:
    """A small random model of the class of the row, with the fields of its
    configuration that the repository's name states."""
    row = ROWS[name]
    torch.manual_seed(0)
    if row["model"] == "DiffusionGemmaForBlockDiffusion":
        config = DiffusionGemmaConfig(
            text_config={**gemma.TEXT, "vocab_size": 262144},
            vision_config=dict(gemma.VISION),
            canvas_length=256,
        )
        return DiffusionGemmaForBlockDiffusion(config)
    model_type, sizes = SMALL[row["model"]]
    fields = dict(sizes)
    if (block_size := _number(r"block-size(\d+)", name)) is not None:
        fields |= {"block_size": block_size, "cross_attn": block_size < 1024}
    if name == "sedd-noeos-owt":  # one block, and the network reads the time
        fields |= {"time_conditioning": True, "block_size": 1024, "cross_attn": False}
    if (steps := _number(r"nfe(\d+)", name)) is not None:
        fields |= {"native_family": "phased_dmd", "native_nfe": steps}
    return AutoModel.from_config(CONFIG_MAPPING[model_type](**fields))


class _FirstCall(Exception):
    """The sampler has passed its checks and calls the network."""


def _start(sampler: Any, bound: Any, **options: Any) -> None:
    def stop(module: object, arguments: object) -> None:
        raise _FirstCall

    handle = bound.model.register_forward_pre_hook(stop)
    try:
        with pytest.raises(_FirstCall):
            sampler.sample_bound(bound, **options)
    finally:
        handle.remove()


def test_there_are_39_checkpoints_each_pinned_once() -> None:
    assert Counter(row["model"] for row in CHECKPOINTS) == {
        "LLaDAModelLM": 3,
        "DreamModel": 5,
        "NemotronLabsDiffusionModel": 6,
        "MDLM": 1,
        "BD3LM": 5,
        "SEDD": 1,
        "UDLM": 1,
        "DUO": 2,
        "ELF": 1,
        "DiffusionGemmaForBlockDiffusion": 1,
        "FlungModel": 1,
        "NemotronLabsSigmaModel": 12,
    }
    assert len(CHECKPOINTS) == 39
    for field in ("name", "repository", "revision"):
        assert len({row[field] for row in CHECKPOINTS}) == 39, field
    for row in CHECKPOINTS:
        assert re.fullmatch(r"[0-9a-f]{40}", row["revision"]), row["name"]


@each_row
def test_the_way_to_load_is_the_one_that_takes_the_checkpoint(
    name: str, tmp_path: Path
) -> None:
    """``convert_checkpoint`` takes exactly the rows that name it (here it then
    finds no files), and DiffusionGemma alone names its class. That
    ``AutoModel`` gives the class of the row is in the next test."""
    row = ROWS[name]
    with pytest.raises((ValueError, OSError)) as raised:
        convert_checkpoint(name, tmp_path)
    refused = "convert_checkpoint converts only" in str(raised.value)
    assert refused is (row["loaded_with"] != "convert_checkpoint")
    named = row["model"] == "DiffusionGemmaForBlockDiffusion"
    assert named is (row["loaded_with"] == "DiffusionGemmaForBlockDiffusion")


@each_row
def test_the_method_and_the_sampler_are_built_and_accept_the_model(name: str) -> None:
    model = _small_model(name)
    assert type(model).__module__.startswith("dlmkit.models.")
    assert type(model).__name__ == ROWS[name]["model"]
    bound = made(ROWS[name]["method"], model).bind(model)
    sampler = made(ROWS[name]["sampler"], model)
    options: dict[str, Any]
    if ROWS[name]["model"] in WITHOUT_A_PROMPT:
        # The published context; any whole number of blocks.
        options = {"batch_size": 1, "seq_len": model.config.max_position_embeddings}
    else:
        new = getattr(sampler, "max_new_tokens", 256)
        options = {"prompt_ids": torch.tensor([[5, 6, 7, 8]]), "seq_len": 4 + new}
    _start(sampler, bound, **options)


@each_row
def test_generate_takes_exactly_the_arguments_of_the_row(name: str) -> None:
    """With them a module of the model is called; without one of them ``TypeError`` is
    raised before. A row without a call is one whose class has no
    ``generate``. DiffusionGemma's is transformers' own, and runs here with the
    generation settings recorded of the published file."""
    row, model = ROWS[name], _small_model(name)
    if row["generate"] is None:
        assert not hasattr(model, "generate")
        return
    if row["model"] == "DiffusionGemmaForBlockDiffusion":
        recorded = row["files"]["generation_config.json"]["values"]
        model.generation_config = type(model.generation_config).from_dict(recorded)
    prompt = torch.tensor([[5, 6, 7, 8]])
    arguments = generate_arguments(row, 32)
    calls = []

    def stop(module: object, arguments: object) -> None:
        calls.append(module)
        raise _FirstCall

    for module in model.modules():  # transformers' own calls the inner ones
        module.register_forward_pre_hook(stop)
    for missing in arguments:
        others = {key: arguments[key] for key in arguments if key != missing}
        with pytest.raises(TypeError, match=missing):
            model.generate(prompt, **others)
    assert not calls
    with pytest.raises(_FirstCall):
        model.generate(prompt, **arguments)


def test_a_sampler_of_other_checkpoints_does_not_reach_the_network() -> None:
    """The check above is not empty: a distilled checkpoint refuses the
    sampler of another number of steps."""
    name = "nemotron-labs-sigma-distill-8b-nfe4"
    model = _small_model(name)
    bound = made(ROWS[name]["method"], model).bind(model)
    other = made(ROWS[name.replace("nfe4", "nfe8")]["sampler"], model)
    with pytest.raises(IncompatibleComponentsError, match="exactly 4 steps"):
        other.sample_bound(bound, prompt_ids=torch.tensor([[5, 6]]), seq_len=2 + 128)


def test_the_values_no_model_checks() -> None:
    """The settings that a wrong row would give without an error: the sampler
    of DiffuCoder and of ``duo-distilled``, whose classes other checkpoints
    share, and the end-of-sequence id of the Nemotron-Labs-Diffusion Base
    models."""
    samplers = {name: made(row["sampler"], None) for name, row in ROWS.items()}
    for name, sampler in samplers.items():
        if ROWS[name]["model"] == "DreamModel":
            assert sampler.eps == (1e-12 if "diffucoder" in name else 1e-3), name
        if ROWS[name]["model"] == "NemotronLabsDiffusionModel":
            eos = 2 if name.endswith("-base") else 11
            assert (sampler.eos_token_id, sampler.pad_token_id) == (eos, eos), name
    steps = [samplers[n].time_grid.num_steps for n in ("duo", "duo-distilled")]
    assert steps == [1024, 8]


# The method and the samplers of the checkpoints of each class.
PRESETS: dict[str, tuple[set[str], set[str]]] = {
    "LLaDAModelLM": ({"llada_method"}, {"llada_sampler"}),
    "DreamModel": ({"dream_method"}, {"dream_sampler", "diffucoder_sampler"}),
    "NemotronLabsDiffusionModel": (
        {"nemotron_diffusion_method"},
        {"nemotron_diffusion_sampler"},
    ),
    "MDLM": ({"mdlm_method"}, {"mdlm_sampler"}),
    # The class also reads SEDD's checkpoint without an end-of-sequence id.
    "BD3LM": ({"bd3lm_method", "sedd_method"}, {"bd3lm_sampler", "sedd_sampler"}),
    "SEDD": ({"sedd_method"}, {"sedd_sampler"}),
    "UDLM": ({"udlm_method"}, {"udlm_sampler"}),
    "DUO": ({"duo_method"}, {"duo_sampler", "duo_distilled_sampler"}),
    "ELF": ({"elf_method"}, {"elf_sampler"}),
    "DiffusionGemmaForBlockDiffusion": (
        {"diffusion_gemma_method"},
        {"diffusion_gemma_sampler"},
    ),
    "FlungModel": ({"flung_method"}, {"flung_sampler"}),
    "NemotronLabsSigmaModel": (
        {"nemotron_sigma_method"},
        {"nemotron_sigma_sampler", "nemotron_sigma_distilled_sampler"},
    ),
}


def test_the_rows_name_the_presets_of_their_class() -> None:
    """Every one of :data:`PRESETS` is used by a row of its class, and no
    other."""
    used: dict[str, tuple[set[str], set[str]]] = {}
    for row in CHECKPOINTS:
        methods, samplers = used.setdefault(row["model"], (set(), set()))
        methods.add(row["method"]["function"])
        samplers.add(row["sampler"]["function"])
    assert used == PRESETS


RECORDED_FILES = (
    "mdlm-owt",
    "sedd-small",
    "sedd-noeos-owt",
    "udlm-lm1b",
    "duo",
    "duo-distilled",
    "elf-b",
)


def test_the_rows_are_pinned_where_their_files_were_recorded() -> None:
    """:data:`RECORDED_FILES`: the revisions of the recorded reference outputs and
    of the published files that the tests of UDLM and Duo name."""
    golden = Path(__file__).resolve().parents[1] / "golden/published/manifest.json"
    recorded: dict[str, str] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if "repository" in value and "revision" in value:
                recorded[value["repository"]] = value["revision"]
            value = list(value.values())
        if isinstance(value, list):
            for item in value:
                visit(item)

    visit(json.loads(golden.read_text(encoding="utf-8")))
    recorded |= {c[0]: c[1] for c in test_udlm_duo.CHECKPOINTS.values()}
    for name in RECORDED_FILES:
        row = ROWS[name]
        assert recorded[row["repository"]] == row["revision"], name


def test_every_preset_of_a_published_model_is_used() -> None:
    """A preset without a row is one for which no weights are published here:
    a new preset is either in the table or in this list."""
    used = {
        row[part]["function"] for row in CHECKPOINTS for part in ("method", "sampler")
    }
    presets: set[str] = {
        name
        for name in dlmkit.methods.__all__
        if name.endswith(("_method", "_sampler"))
    }
    assert presets - used == {
        "gaussian_ancestral_sampler",
        "gaussian_embedding_method",
        "gaussian_ode_sampler",
        "sedd_uniform_method",
    }
