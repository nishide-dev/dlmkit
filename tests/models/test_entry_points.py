"""The entry points: a known published checkpoint read with
``from_pretrained`` at its pinned revision, and ``_convert_composed_checkpoint`` (the
checkpoints that are not in transformers' layout)."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import dlmkit.models
from dlmkit.models import (
    CheckpointOrigin,
    DiffusionLanguageModel,
    conversion,
    mdlm_config,
)
from dlmkit.models.conversion import (
    _CHECKPOINTS,
    _convert_composed_checkpoint,
    _convert_ddit,
    _Published,
)
from tests.models.ports import test_ports as port_case
from tests.support.published import checkpoints

DIFFUCODER = checkpoints()["diffucoder-7b-cpgrpo"]


def _hub(cache: Path, repository: str, commit: str) -> None:
    folder = cache / f"models--{repository.replace('/', '--')}"
    port_case._write_published(folder / "snapshots" / commit, "dream")
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(commit)


def test_a_known_repository_at_its_pinned_revision_is_verified_with_its_preset(
    tmp_path: Path,
) -> None:
    _hub(tmp_path, DIFFUCODER.repository, DIFFUCODER.revision)
    model, info = DiffusionLanguageModel.from_pretrained(
        DIFFUCODER.repository,
        revision=DIFFUCODER.revision,
        cache_dir=tmp_path,
        local_files_only=True,
        output_loading_info=True,
    )
    assert isinstance(model, DiffusionLanguageModel)
    assert not model.training
    assert info["checkpoint_origin"] == CheckpointOrigin(
        format="dream",
        source=DIFFUCODER.repository,
        revision=DIFFUCODER.revision,
        commit=DIFFUCODER.revision,
        verified=True,
        checkpoint="diffucoder-7b-cpgrpo",
        method="repository",
        preset="diffucoder",
    )


def test_another_revision_of_a_known_repository_is_not_verified(
    tmp_path: Path,
) -> None:
    other = "0123456789abcdef0123456789abcdef01234567"
    _hub(tmp_path, DIFFUCODER.repository, other)
    model = DiffusionLanguageModel.from_pretrained(
        DIFFUCODER.repository,
        revision=other,
        cache_dir=tmp_path,
        local_files_only=True,
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.revision, origin.commit, origin.verified, origin.checkpoint) == (
        other,
        other,
        False,
        None,
    )
    # The repository still gives the method.
    assert (origin.method, origin.preset) == ("repository", "diffucoder")


def test_no_function_reads_a_checkpoint_by_a_short_name() -> None:
    # A repository id is the name of the weights, as in transformers.
    assert not hasattr(dlmkit.models, "load_published")
    assert not hasattr(conversion, "load_published")


def test_the_flattened_tables_are_gone() -> None:
    for name in ("PORTS", "PublishedPort", "PUBLISHED"):
        assert not hasattr(conversion, name), name


# --- _convert_composed_checkpoint --------------------------------------------------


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


def test_the_composed_conversion_reads_a_checkpoint_into_its_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = _tiny_mdlm(monkeypatch)
    save_file(_published_names(reference), tmp_path / "model.safetensors")
    model = _convert_composed_checkpoint("mdlm-owt", tmp_path)
    assert not model.training
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert {p.device.type for p in model.parameters()} == {"cpu"}
    for key, value in reference.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key
    assert model.checkpoint_origin is None


@pytest.mark.parametrize(
    "change", ["missing", "unexpected", "misshapen", "rotary", "no rotary"]
)
def test_the_composed_conversion_refuses_what_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    state = _published_names(_tiny_mdlm(monkeypatch))
    if change == "missing":
        del state["backbone.output_layer.linear.weight"]
    elif change == "unexpected":
        state["backbone.extra"] = torch.zeros(2)
    elif change == "misshapen":
        state["backbone.output_layer.linear.bias"] = torch.zeros(3)
    elif change == "rotary":
        state["backbone.rotary_emb.inv_freq"] = (
            state["backbone.rotary_emb.inv_freq"] * 2
        )
    else:
        # The published DDiT files all store the buffer; without it the
        # frequencies would go unchecked.
        del state["backbone.rotary_emb.inv_freq"]
    save_file(state, tmp_path / "model.safetensors")
    match = {
        "missing": "missing",
        "unexpected": "unexpected",
        "misshapen": "shape",
        "rotary": "deviates",
        "no rotary": r"rotary_emb\.inv_freq",
    }[change]
    with pytest.raises(ValueError, match=match):
        _convert_composed_checkpoint("mdlm-owt", tmp_path)


# --- known checkpoints and output validation ---------------------------------------

REFERENCES = Path(__file__).parent / "ports" / "references"


def _compared_by_manifests() -> set[str]:
    """The checkpoints a passing records manifest names in its
    ``checkpoints`` (a comparison that covers several checkpoints)."""
    compared = set()
    for path in REFERENCES.glob("*.records-manifest.json"):
        manifest = json.loads(path.read_text())
        if manifest["summary"]["overall"]["verdict"] == "pass":
            compared |= set(manifest.get("checkpoints", ()))
    return compared


def test_the_validated_checkpoints_are_those_with_reference_files() -> None:
    from dlmkit.models._published import published_formats

    compared = _compared_by_manifests()
    for fmt in published_formats():
        for checkpoint in fmt.checkpoints:
            has_references = (
                any(REFERENCES.glob(f"{checkpoint.name}.*.json"))
                or checkpoint.name in compared
            )
            assert checkpoint.validated == has_references, checkpoint.name


def test_a_known_but_unvalidated_checkpoint_is_not_verified(tmp_path: Path) -> None:
    base = checkpoints()["diffucoder-7b-base"]
    assert not base.validated
    _hub(tmp_path, base.repository, base.revision)
    model = DiffusionLanguageModel.from_pretrained(
        base.repository,
        revision=base.revision,
        cache_dir=tmp_path,
        local_files_only=True,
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
