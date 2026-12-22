"""The published BD3-LM format (``kuleshov-group/bd3lm-owt-block_size*``):
recognition from ``config.json``, the conversion to a DDiT without time
conditioning, the renaming of the tensors, the ignored tensors, the method
options read from the checkpoint (the block size and the stored clipping
range), and the strict checks, on tiny checkpoints in the publisher's layout
(CPU, no network)."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    KnownCheckpoint,
    bd3lm_config,
)
from dlmkit.models import _published as published
from dlmkit.models.ddit import published as bd3lm_published
from dlmkit.models.ddit.modeling_ddit import DDiTBackbone
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.registry import to_config
from dlmkit.samplers import BlockDiffusionSampler
from dlmkit.schedules import ClippedUniformTimeSampler, UniformTimeSampler

VOCAB, LENGTH, HIDDEN, HEADS = 12, 16, 16, 2


def published_config(**changes: Any) -> dict[str, Any]:
    """A tiny ``config.json`` of the publisher's layout."""
    config = {
        "_name_or_path": "kuleshov-group/bd3lm-owt-block_size4",
        "adaln": True,
        "architectures": ["BD3LM"],
        "attn_backend": "flex",
        "auto_map": {
            "AutoConfig": "configuration_bd3lm.BD3LMConfig",
            "AutoModelForMaskedLM": "modeling_bd3lm.BD3LM",
        },
        "block_size": 4,
        "causal": False,
        "cond_dim": 8,
        "cross_attn": True,
        "dropout": 0.1,
        "hidden_dim": HIDDEN,
        "model_length": LENGTH,
        "model_type": "bd3lm",
        "n_blocks": 1,
        "n_heads": HEADS,
        "return_dict": False,
        "sampling_eps_max": 0.999,
        "sampling_eps_min": 0.001,
        "time_conditioning": False,
        "torch_dtype": "float32",
        "transformers_version": "4.49.0",
        "var_min": True,
        "vocab_size": VOCAB,
    }
    config.update(changes)
    return config


def _rotary(head_dim: int) -> Tensor:
    exponents = torch.arange(0, head_dim, 2).float() / head_dim
    return 1.0 / (10_000**exponents)


def write_published(
    directory: Path,
    *,
    clipping: tuple[float, float] | None = (0.45, 0.95),
    **changes: Any,
) -> tuple[dict[str, Tensor], DDiTModel]:
    """A checkpoint in the publisher's layout with random tensors, and the
    DDiT that holds the same weights."""
    config = published_config(**changes)
    torch.manual_seed(1)
    reference = DDiTModel(
        DDiTConfig(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            num_layers=config["n_blocks"],
            num_heads=HEADS,
            cond_dim=8,
            dropout=0.1,
            time_conditioning=False,
            rotary_frequencies="reciprocal",
        )
    ).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.normal_(0, 0.3)
    state: dict[str, Tensor] = {}
    for key, value in reference.state_dict().items():
        if key == "embedding.weight":
            name = "backbone.vocab_embed.embedding"
        elif key.startswith("head."):
            name = "backbone.output_layer.linear." + key.removeprefix("head.")
        else:
            name = key
        state[name] = value.clone()
    state["backbone.rotary_emb.inv_freq"] = _rotary(HIDDEN // HEADS)
    if clipping is not None:
        state["sampling_eps_min"] = torch.tensor(clipping[0])
        state["sampling_eps_max"] = torch.tensor(clipping[1])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    save_file(state, directory / "model.safetensors")
    return state, reference


def _same_network(model: DiffusionLanguageModel, reference: DDiTModel) -> None:
    assert type(model.network) is DDiTModel
    for key, value in reference.state_dict().items():
        assert torch.equal(model.network.state_dict()[key], value), key


# --- recognition, conversion, method options -------------------------------------


def test_a_published_checkpoint_is_read_with_its_stored_method(tmp_path: Path) -> None:
    _, reference = write_published(tmp_path)
    model, info = DiffusionLanguageModel.from_pretrained(
        tmp_path, output_loading_info=True
    )
    _same_network(model, reference)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    network = model.network.config
    assert network.time_conditioning is False
    assert network.rotary_frequencies == "reciprocal"
    assert network.max_position_embeddings == LENGTH
    objective = model.objective
    assert isinstance(objective, BlockDiffusionObjective) and objective.block_size == 4
    assert to_config(objective.time_sampler) == to_config(
        ClippedUniformTimeSampler(0.45, 0.95)
    )
    assert model.config.sampler == to_config(BlockDiffusionSampler(4))
    assert model.process.mask_token_id == VOCAB - 1
    origin = model.checkpoint_origin
    assert origin is not None and origin.format == "bd3lm"
    assert origin.method == "format_default" and origin.preset == "bd3lm"
    tokens = torch.randint(0, VOCAB - 1, (2, LENGTH), generator=torch.Generator())
    with torch.no_grad():
        assert torch.equal(
            model.network(input_ids=tokens).logits,
            reference(input_ids=tokens).logits,
        )


def test_the_stored_clipping_range_is_read_at_its_decimal_value(
    tmp_path: Path,
) -> None:
    # The checkpoint stores float32 scalars; the sampler gets the shortest
    # decimal that rounds to them (0.35, not 0.3499999940395355).
    write_published(tmp_path, clipping=(0.35, 0.85), block_size=8)
    model = DiffusionLanguageModel.from_pretrained(tmp_path)
    sampler = model.objective.time_sampler
    assert isinstance(sampler, ClippedUniformTimeSampler)
    assert (sampler.low, sampler.high) == (0.35, 0.85)
    assert model.objective.block_size == 8


def test_a_whole_sequence_block_is_the_pretrained_layout(tmp_path: Path) -> None:
    # The block-size-1024 pretrain: one block over the context, no
    # two-stream attention, the full time range stored.
    write_published(
        tmp_path,
        clipping=(0.001, 1.0),
        block_size=LENGTH,
        cross_attn=False,
        attn_backend="sdpa",
    )
    model = DiffusionLanguageModel.from_pretrained(tmp_path)
    assert model.objective.block_size == LENGTH
    sampler = model.objective.time_sampler
    assert (sampler.low, sampler.high) == (0.001, 1.0)


def test_without_the_stored_range_the_preset_s_times_are_used(tmp_path: Path) -> None:
    write_published(tmp_path, clipping=None, var_min=False)
    model = DiffusionLanguageModel.from_pretrained(tmp_path)
    assert to_config(model.objective.time_sampler) == to_config(
        UniformTimeSampler(eps=1e-3, independent_strata=True)
    )


def test_a_named_preset_gets_the_options_and_an_own_preset_does_not(
    tmp_path: Path,
) -> None:
    write_published(tmp_path)
    named = DiffusionLanguageModel.from_pretrained(tmp_path, preset="bd3lm")
    assert named.objective.block_size == 4
    assert named.checkpoint_origin is not None
    assert named.checkpoint_origin.method == "preset"
    received: list[dict[str, Any]] = []

    def own(**options: Any):
        received.append(options)
        return bd3lm_config(block_size=2, **options)

    model = DiffusionLanguageModel.from_pretrained(tmp_path, preset=own)
    assert list(received[0]) == ["network"]
    assert model.objective.block_size == 2


# --- what is ignored, and the strict checks ------------------------------------


def test_only_the_listed_tensors_are_ignored(tmp_path: Path) -> None:
    state, _ = write_published(tmp_path)
    state["backbone.extra.weight"] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="unexpected_keys"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_missing_or_misshapen_tensor_is_refused(tmp_path: Path) -> None:
    state, _ = write_published(tmp_path)
    missing = dict(state)
    del missing["backbone.blocks.0.norm1.weight"]
    save_file(missing, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing_keys"):
        DiffusionLanguageModel.from_pretrained(tmp_path)
    state["backbone.output_layer.linear.bias"] = torch.zeros(VOCAB + 1)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="mismatched"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_rotary_frequencies_that_differ_from_the_formula_are_refused(
    tmp_path: Path,
) -> None:
    # They are ignored because the network computes them from the formula;
    # a checkpoint whose stored ones differ is refused rather than ignored.
    state, _ = write_published(tmp_path)
    state["backbone.rotary_emb.inv_freq"] = state["backbone.rotary_emb.inv_freq"] * 2
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="inv_freq"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"time_conditioning": True}, "time_conditioning"),
        ({"adaln": False}, "adaln"),
        ({"causal": True}, "causal"),
        ({"cross_attn": False}, "cross_attn"),
        ({"block_size": 5}, "whole number of blocks"),
        ({"new_option": 1}, "new_option"),
    ],
)
def test_a_configuration_the_port_does_not_implement_is_refused(
    tmp_path: Path, changes: dict[str, Any], match: str
) -> None:
    write_published(tmp_path, **changes)
    with pytest.raises(ValueError, match=match):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_stored_range_outside_zero_one_is_refused(tmp_path: Path) -> None:
    write_published(tmp_path, clipping=(0.0, 0.5))
    with pytest.raises(ValueError, match="low"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


# --- the format's declarations --------------------------------------------------


def test_the_known_checkpoints() -> None:
    fmt = bd3lm_published.FORMAT
    assert fmt.name == "bd3lm" and fmt.tokenizer_class == "GPT2TokenizerFast"
    assert {c.name: (c.repository, c.revision) for c in fmt.checkpoints} == {
        "bd3lm-owt-block-size4": (
            "kuleshov-group/bd3lm-owt-block_size4",
            "6c644588fb54b81052e5bb9f059408a16d6d63ec",
        ),
        "bd3lm-owt-block-size8": (
            "kuleshov-group/bd3lm-owt-block_size8",
            "a3a72f0c67993b60a53fd09e85374b777b409f98",
        ),
        "bd3lm-owt-block-size16": (
            "kuleshov-group/bd3lm-owt-block_size16",
            "70129eacd09fe73158c81e46e9f4041d1c521ef6",
        ),
        "bd3lm-owt-block-size1024-pretrain": (
            "kuleshov-group/bd3lm-owt-block_size1024-pretrain",
            "745abdce30b29e338dc50467422cf70a4e69cfd0",
        ),
    }
    assert fmt.ignored_keys == (
        "backbone.rotary_emb.inv_freq",
        "sampling_eps_min",
        "sampling_eps_max",
    )


def test_the_other_formats_keep_the_defaults() -> None:
    for fmt in published.published_formats():
        if fmt.name == "bd3lm":
            continue
        # FLUNG 8B ignores its velocity head, Nemotron-Labs-Sigma the noise
        # schedule and the autoregressive head; they read or check nothing.
        ignored = {
            "flung": ("flow_velocity_head.weight", "flow_velocity_head.bias"),
            "nemotron_sigma": ("noise_schedule.increment_values", "ar_head.weight"),
        }.get(fmt.name, ())
        assert fmt.ignored_keys == ignored and fmt.checkpoint_tensors == ()
        assert fmt.check_checkpoint is None and fmt.method_options is None


def _hub(cache: Path, repository: str, commit: str) -> DDiTModel:
    """A Hub cache holding ``repository`` at ``commit`` (its main branch)."""
    folder = cache / f"models--{repository.replace('/', '--')}"
    _, reference = write_published(folder / "snapshots" / commit)
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(commit)
    return reference


def test_a_known_repository_is_recorded_with_its_validation(tmp_path: Path) -> None:
    checkpoint = bd3lm_published.FORMAT.checkpoints[0]
    reference = _hub(tmp_path, checkpoint.repository, checkpoint.revision)
    model = DiffusionLanguageModel.from_pretrained(
        checkpoint.repository, cache_dir=tmp_path, local_files_only=True
    )
    _same_network(model, reference)
    origin = model.checkpoint_origin
    assert origin is not None and origin.checkpoint == checkpoint.name
    assert origin.method == "repository" and origin.commit == checkpoint.revision
    assert origin.verified is checkpoint.validated
    assert model.objective.block_size == 4


def test_a_read_checkpoint_saves_and_reads_back(tmp_path: Path) -> None:
    write_published(tmp_path / "published")
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    again = DiffusionLanguageModel.from_pretrained(tmp_path / "saved")
    assert again.checkpoint_origin is None
    assert again.config.objective == model.config.objective
    assert again.config.sampler == model.config.sampler
    assert again.network.config.rotary_frequencies == "reciprocal"
    for key, value in model.state_dict().items():
        assert torch.equal(again.state_dict()[key], value), key


def test_the_format_selects_the_publisher_s_rotary_frequencies() -> None:
    network = bd3lm_published.bd3lm_network_from_published(published_config())
    assert network.rotary_frequencies == "reciprocal"


def test_the_from_scratch_preset_keeps_the_library_s_rotary_frequencies() -> None:
    network = bd3lm_config().network
    assert isinstance(network, DDiTConfig)
    assert network.rotary_frequencies == "negative_power"


def test_the_preset_takes_the_publisher_s_rotary_frequencies_as_an_option() -> None:
    model = DiffusionLanguageModel(
        bd3lm_config(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            num_layers=1,
            num_heads=HEADS,
            rotary_frequencies="reciprocal",
        )
    )
    assert model.network.config.rotary_frequencies == "reciprocal"
    backbone = model.network.backbone
    assert isinstance(backbone, DDiTBackbone)
    assert backbone.rotary_frequencies == "reciprocal"


# --- the checks of the checkpoint run on every load ----------------------------


def _corrupt_rotary(directory: Path) -> None:
    state, _ = write_published(directory)
    state["backbone.rotary_emb.inv_freq"] = state["backbone.rotary_emb.inv_freq"] * 2
    save_file(state, directory / "model.safetensors")


def _bd3lm(**options: Any):
    network = bd3lm_published.bd3lm_network_from_published(published_config())
    return bd3lm_config(network=network, **options)


@pytest.mark.parametrize("how", ["nothing", "preset name", "preset function", "config"])
def test_a_corrupted_rotary_buffer_is_refused_whatever_chooses_the_method(
    tmp_path: Path, how: str
) -> None:
    _corrupt_rotary(tmp_path)
    options: dict[str, Any] = {
        "nothing": {},
        "preset name": {"preset": "bd3lm"},
        "preset function": {"preset": lambda network: _bd3lm()},
        "config": {"config": _bd3lm()},
    }[how]
    with pytest.raises(ValueError, match="inv_freq"):
        DiffusionLanguageModel.from_pretrained(tmp_path, **options)


@pytest.mark.parametrize(
    ("options", "match"),
    [({"variant": "fp16"}, "variant"), ({"use_safetensors": False}, "use_safetensors")],
)
def test_loads_that_would_read_other_files_are_refused(
    tmp_path: Path, options: dict[str, Any], match: str
) -> None:
    write_published(tmp_path)
    with pytest.raises(ValueError, match=match):
        DiffusionLanguageModel.from_pretrained(tmp_path, **options)


def test_a_sharded_checkpoint_is_refused(tmp_path: Path) -> None:
    state, _ = write_published(tmp_path)
    (tmp_path / "model.safetensors").unlink()
    names = sorted(state)
    halves = {"model-00001-of-00002.safetensors": names[::2]}
    halves["model-00002-of-00002.safetensors"] = names[1::2]
    weight_map = {}
    for file, keys in halves.items():
        save_file({key: state[key] for key in keys}, tmp_path / file)
        weight_map.update(dict.fromkeys(keys, file))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    with pytest.raises(ValueError, match=r"no model\.safetensors"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


# --- every route to another weights file ----------------------------------------


def _alternate(directory: Path) -> None:
    """A second weights file with a corrupted rotary buffer next to the
    clean ``model.safetensors``."""
    state, _ = write_published(directory)
    state["backbone.rotary_emb.inv_freq"] = state["backbone.rotary_emb.inv_freq"] * 2
    save_file(state, directory / "other.safetensors")


def test_a_configuration_naming_another_weights_file_is_refused(
    tmp_path: Path,
) -> None:
    _alternate(tmp_path)
    config = _bd3lm()
    config.transformers_weights = "other.safetensors"
    with pytest.raises(ValueError, match="transformers_weights"):
        DiffusionLanguageModel.from_pretrained(tmp_path, config=config)
    saved = tmp_path / "config_dir"
    config.save_pretrained(saved)
    raw = json.loads((saved / "config.json").read_text())
    raw["transformers_weights"] = "other.safetensors"
    (saved / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="transformers_weights"):
        DiffusionLanguageModel.from_pretrained(tmp_path, config=str(saved))
    with pytest.raises(ValueError, match="transformers_weights"):
        DiffusionLanguageModel.from_pretrained(
            tmp_path, transformers_weights="other.safetensors"
        )


def test_a_publisher_configuration_naming_another_file_is_refused(
    tmp_path: Path,
) -> None:
    _alternate(tmp_path)
    raw = json.loads((tmp_path / "config.json").read_text())
    raw["transformers_weights"] = "other.safetensors"
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="transformers_weights"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_distributed_checkpoint_next_to_the_weights_is_refused(
    tmp_path: Path,
) -> None:
    state, _ = write_published(tmp_path)
    save_file(state, tmp_path / "shard-00001-model-00001-of-00001.safetensors")
    with pytest.raises(ValueError, match="distributed"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_gguf_file_is_refused(tmp_path: Path) -> None:
    write_published(tmp_path)
    with pytest.raises(ValueError, match="gguf_file"):
        DiffusionLanguageModel.from_pretrained(tmp_path, gguf_file="model.gguf")


def test_a_state_dict_with_a_checkpoint_is_refused_by_transformers(
    tmp_path: Path,
) -> None:
    state, _ = write_published(tmp_path)
    with pytest.raises(ValueError, match="state_dict"):
        DiffusionLanguageModel.from_pretrained(tmp_path, state_dict=state)


def test_an_index_next_to_the_single_file_leaves_the_single_file_loaded(
    tmp_path: Path,
) -> None:
    # transformers prefers model.safetensors to the index, so the checked
    # file is the loaded one.
    _, reference = write_published(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {}})
    )
    model = DiffusionLanguageModel.from_pretrained(tmp_path)
    _same_network(model, reference)


def test_a_subfolder_is_checked_where_it_is_loaded(tmp_path: Path) -> None:
    _corrupt_rotary(tmp_path / "inner")
    write_published(tmp_path)
    with pytest.raises(ValueError, match="inv_freq"):
        DiffusionLanguageModel.from_pretrained(tmp_path, subfolder="inner")


@pytest.mark.parametrize("checkpoint", bd3lm_published.FORMAT.checkpoints)
def test_the_known_checkpoints_are_validated_and_log_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, checkpoint: KnownCheckpoint
) -> None:
    import logging

    assert checkpoint.validated
    _hub(tmp_path, checkpoint.repository, checkpoint.revision)
    with caplog.at_level(logging.INFO, logger="dlmkit.models"):
        model = DiffusionLanguageModel.from_pretrained(
            checkpoint.repository, cache_dir=tmp_path, local_files_only=True
        )
    origin = model.checkpoint_origin
    assert origin is not None and origin.verified
    assert not [r for r in caplog.records if r.name == "dlmkit.models"]
