"""The entry points by name: ``load_published`` (a known checkpoint at its
pinned revision, through ``from_pretrained``) and ``convert_checkpoint`` (the
checkpoints that are not in transformers' layout)."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from dlmkit.models import (
    CheckpointOrigin,
    DiffusionLanguageModel,
    conversion,
    convert_checkpoint,
    load_published,
    mdlm_config,
)
from dlmkit.models.conversion import _CHECKPOINTS, _convert_ddit, _Published
from tests.models.ports import test_ports as port_case
from tests.support.published import checkpoints

DIFFUCODER = checkpoints()["diffucoder-7b-cpgrpo"]


def _hub(cache: Path, repository: str, commit: str) -> None:
    folder = cache / f"models--{repository.replace('/', '--')}"
    port_case._write_published(folder / "snapshots" / commit, "dream")
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(commit)


def test_load_published_reads_the_checked_revision_with_the_checkpoint_s_preset(
    tmp_path: Path,
) -> None:
    _hub(tmp_path, DIFFUCODER.repository, DIFFUCODER.revision)
    model, info = load_published(
        "diffucoder-7b-cpgrpo",
        cache_dir=tmp_path,
        local_files_only=True,
        output_loading_info=True,
    )
    assert isinstance(model, DiffusionLanguageModel)
    assert info["checkpoint_origin"] == CheckpointOrigin(
        format="dream",
        source=DIFFUCODER.repository,
        revision=DIFFUCODER.revision,
        commit=DIFFUCODER.revision,
        verified=True,
        checkpoint="diffucoder-7b-cpgrpo",
        method="preset",
        preset="diffucoder",
    )
    alone = load_published(
        "diffucoder-7b-cpgrpo", cache_dir=tmp_path, local_files_only=True
    )
    assert alone.checkpoint_origin == model.checkpoint_origin


def test_a_revision_replaces_the_checked_one(tmp_path: Path) -> None:
    other = "0123456789abcdef0123456789abcdef01234567"
    _hub(tmp_path, DIFFUCODER.repository, other)
    model = load_published(
        "diffucoder-7b-cpgrpo",
        revision=other,
        cache_dir=tmp_path,
        local_files_only=True,
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.revision, origin.commit, origin.verified) == (other, other, False)


def test_the_flattened_tables_are_gone() -> None:
    for name in ("PORTS", "PublishedPort", "PUBLISHED"):
        assert not hasattr(conversion, name), name


# --- convert_checkpoint -------------------------------------------------------------


def _tiny_mdlm(monkeypatch: pytest.MonkeyPatch) -> DiffusionLanguageModel:
    tiny = _Published(
        "model.safetensors",
        lambda: mdlm_config(
            vocab_size=64, hidden_size=32, num_layers=2, num_heads=2, cond_dim=16
        ),
        _convert_ddit("backbone."),
    )
    monkeypatch.setitem(_CHECKPOINTS, "mdlm-owt", tiny)
    torch.manual_seed(0)
    return DiffusionLanguageModel(tiny.config())


def _published_names(model: DiffusionLanguageModel) -> dict[str, torch.Tensor]:
    state = {}
    for key, value in model.state_dict().items():
        rest = key.removeprefix("network.")
        if rest == "embedding.weight":
            name = "backbone.vocab_embed.embedding"
        elif rest.startswith("head."):
            name = "backbone.output_layer.linear." + rest.removeprefix("head.")
        else:
            name = "backbone." + rest.removeprefix("backbone.")
        state[name] = value.clone().contiguous()
    head_dim = 32 // 2
    state["backbone.rotary_emb.inv_freq"] = 1.0 / 10_000.0 ** (
        torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    )
    return state


def test_convert_checkpoint_reads_a_checkpoint_into_its_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = _tiny_mdlm(monkeypatch)
    save_file(_published_names(reference), tmp_path / "model.safetensors")
    model = convert_checkpoint("mdlm-owt", tmp_path)
    assert not model.training
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert {p.device.type for p in model.parameters()} == {"cpu"}
    for key, value in reference.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key
    assert model.checkpoint_origin is None


@pytest.mark.parametrize("change", ["missing", "unexpected", "misshapen", "rotary"])
def test_convert_checkpoint_refuses_what_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    state = _published_names(_tiny_mdlm(monkeypatch))
    if change == "missing":
        del state["backbone.output_layer.linear.weight"]
    elif change == "unexpected":
        state["backbone.extra"] = torch.zeros(2)
    elif change == "misshapen":
        state["backbone.output_layer.linear.bias"] = torch.zeros(3)
    else:
        state["backbone.rotary_emb.inv_freq"] = (
            state["backbone.rotary_emb.inv_freq"] * 2
        )
    save_file(state, tmp_path / "model.safetensors")
    match = {
        "missing": "missing",
        "unexpected": "unexpected",
        "misshapen": "shape",
        "rotary": "deviates",
    }[change]
    with pytest.raises(ValueError, match=match):
        convert_checkpoint("mdlm-owt", tmp_path)


# --- known checkpoints and output validation ---------------------------------------

REFERENCES = Path(__file__).parent / "ports" / "references"


def test_the_validated_checkpoints_are_those_with_reference_files() -> None:
    from dlmkit.models._published import published_formats
    from tests.models.ports.test_published_bd3lm import COMPARED_NOT_VALIDATED

    known = {
        checkpoint.name: checkpoint
        for fmt in published_formats()
        for checkpoint in fmt.checkpoints
    }
    # References recorded for a comparison that did not meet its criterion:
    # each exempt name is a known, unvalidated checkpoint with references.
    for name in COMPARED_NOT_VALIDATED:
        assert name in known, name
        assert not known[name].validated, name
        assert any(REFERENCES.glob(f"{name}.*.json")), name
    for name, checkpoint in known.items():
        if name in COMPARED_NOT_VALIDATED:
            continue
        has_references = any(REFERENCES.glob(f"{name}.*.json"))
        assert checkpoint.validated == has_references, name


def test_a_known_but_unvalidated_checkpoint_is_not_verified(tmp_path: Path) -> None:
    base = checkpoints()["diffucoder-7b-base"]
    assert not base.validated
    _hub(tmp_path, base.repository, base.revision)
    model = load_published(
        "diffucoder-7b-base", cache_dir=tmp_path, local_files_only=True
    )
    origin = model.checkpoint_origin
    assert origin is not None
    # The table gives its name, revision and preset; its outputs were never
    # compared with the publisher's, so the files are not verified.
    assert (origin.checkpoint, origin.commit, origin.preset, origin.verified) == (
        "diffucoder-7b-base",
        base.revision,
        "diffucoder",
        False,
    )


def test_load_published_refuses_a_preset() -> None:
    with pytest.raises(TypeError, match=r"from_pretrained\(repository, preset="):
        load_published("llada-8b-instruct", preset="llada")


def test_a_legacy_name_with_a_path_points_to_convert_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="convert_checkpoint"):
        load_published("mdlm-owt", tmp_path)
    with pytest.raises(ValueError, match="convert_checkpoint"):
        load_published("mdlm-owt")
