"""Reading publishers' checkpoints with ``DiffusionLanguageModel.from_pretrained``:
recognition of the published formats from ``config.json``, the method's
precedence, the recorded origin and the strict tensor checks, on tiny
checkpoints in each publisher's layout (no network: Hub repositories are
read from a local Hub cache with ``local_files_only``)."""

import copy
import json
import logging
import pickle
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

import dlmkit.models
from dlmkit.models import (
    CheckpointOrigin,
    DDiTModel,
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    DreamModel,
    FLUNGModel,
    KnownCheckpoint,
    LLaDAModel,
    NemotronDiffusionModel,
    NemotronSigmaModel,
    PublishedFormat,
    diffucoder_config,
    dream_config,
    llada_config,
)
from dlmkit.models import _published as published
from dlmkit.models.dream import published as dream_published
from dlmkit.models.llada.published import llada_config_from_published
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import to_config
from dlmkit.samplers import DreamSampler
from dlmkit.schedules import UniformTimeSampler
from tests.models import test_bd3lm_published as bd3lm_case
from tests.models.ports import composed_ports
from tests.models.ports import test_diffusion_gemma_published as gemma_case
from tests.models.ports import test_flung_published as flung_case
from tests.models.ports import test_nemotron_diffusion as nemotron_case
from tests.models.ports import test_nemotron_sigma_published as sigma_case
from tests.models.ports import test_ports as port_case
from tests.support.published import from_directory

DIFFUCODER = "apple/DiffuCoder-7B-cpGRPO"
DIFFUCODER_REVISION = "98bc42bfd871eeec92fd0a8439ab34f75b405204"
OTHER_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _write(directory: Path, family: str) -> tuple[dict[str, Tensor], Any]:
    if family == "nemotron_diffusion":
        return nemotron_case._write_published(directory)
    if family == "bd3lm":
        return bd3lm_case.write_published(directory)
    if family == "diffusion_gemma":
        state, publisher = gemma_case.write_published(directory)
        return state, composed_ports.gemma_reference_network(publisher)
    if family == "flung":
        return flung_case.write_published(directory), flung_case.reference_network()
    if family == "nemotron_sigma":
        state = sigma_case.write_published(directory)
        return state, sigma_case.reference_network()
    return port_case._write_published(directory, family)


def _hub(
    cache: Path, repository: str, family: str, commit: str
) -> tuple[dict[str, Tensor], Any]:
    """A Hub cache holding ``repository`` at ``commit`` (its main branch)."""
    folder = cache / f"models--{repository.replace('/', '--')}"
    state, reference = _write(folder / "snapshots" / commit, family)
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(commit)
    return state, reference


def _same_network(model: DiffusionLanguageModel, reference: Any) -> None:
    assert type(model.network) is type(reference)
    for key, value in reference.state_dict().items():
        assert torch.equal(model.network.state_dict()[key], value), key


# --- the formats and their registration ---------------------------------------


def test_importing_the_models_does_not_import_the_published_formats() -> None:
    code = (
        "import sys, dlmkit.models\n"
        "print([m for m in sys.modules if m.endswith('.published')])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"


def test_the_listed_formats_are_the_ported_families() -> None:
    formats = published.published_formats()
    assert [fmt.name for fmt in formats] == [
        "llada",
        "dream",
        "nemotron_diffusion",
        "bd3lm",
        "diffusion_gemma",
        "flung",
        "nemotron_sigma",
    ]
    assert all(isinstance(fmt, PublishedFormat) for fmt in formats)
    names = [c.name for fmt in formats for c in fmt.checkpoints]
    assert len(names) == len(set(names)) == 32
    assert dream_published.FORMAT.default_preset == "dream"
    assert {c.name: c.preset for c in dream_published.FORMAT.checkpoints} == {
        "dream-v0-base-7b": "dream",
        "dream-v0-instruct-7b": "dream",
        "diffucoder-7b-base": "diffucoder",
        "diffucoder-7b-instruct": "diffucoder",
        "diffucoder-7b-cpgrpo": "diffucoder",
    }


def test_a_known_checkpoint_must_name_a_preset_of_its_format() -> None:
    with pytest.raises(ValueError, match="does not have"):
        replace(
            dream_published.FORMAT,
            checkpoints=(KnownCheckpoint("x", "org/x", "0" * 40, "other", False),),
        )


def test_two_formats_may_not_share_a_name_or_a_preset() -> None:
    llada, dream_format, *_ = published.published_formats()
    with pytest.raises(ValueError, match="preset 'dream'"):
        published._check_unique((dream_format, replace(dream_format, name="copy")))
    with pytest.raises(ValueError, match="format 'llada'"):
        published._check_unique((llada, replace(dream_format, name="llada")))


@pytest.mark.parametrize(
    "family",
    [
        "llada",
        "dream",
        "nemotron_diffusion",
        "bd3lm",
        "diffusion_gemma",
        "flung",
        "nemotron_sigma",
    ],
)
def test_each_family_is_recognised_from_its_config(tmp_path: Path, family: str) -> None:
    _, reference = _write(tmp_path, family)
    raw = json.loads((tmp_path / "config.json").read_text())
    matched = [fmt.name for fmt in published.published_formats() if fmt.matches(raw)]
    assert matched == [family]
    model = DiffusionLanguageModel.from_pretrained(tmp_path)
    _same_network(model, reference)
    expected = {
        "llada": LLaDAModel,
        "dream": DreamModel,
        "nemotron_diffusion": NemotronDiffusionModel,
        "bd3lm": DDiTModel,
        "diffusion_gemma": DiffusionGemmaModel,
        "flung": FLUNGModel,
        "nemotron_sigma": NemotronSigmaModel,
    }[family]
    assert type(model.network) is expected
    assert not model.training


# --- DLMKit's format and unknown formats ----------------------------------------


def test_a_dlmkit_checkpoint_takes_the_usual_path(tmp_path: Path) -> None:
    _write(tmp_path / "published", "dream")
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    assert saved["model_type"] == "dlmkit_diffusion_language_model"
    assert "checkpoint_origin" not in saved
    reloaded, info = DiffusionLanguageModel.from_pretrained(
        tmp_path / "saved", output_loading_info=True
    )
    assert reloaded.checkpoint_origin is None
    assert info["checkpoint_origin"] is None
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    assert sorted(load_file(tmp_path / "saved" / "model.safetensors")) == sorted(
        model.state_dict()
    )


def test_an_unknown_format_names_what_was_found_and_what_is_read(
    tmp_path: Path,
) -> None:
    config = {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="'gpt2'") as raised:
        DiffusionLanguageModel.from_pretrained(tmp_path)
    for name in ("llada", "dream", "nemotron_diffusion", "dlmkit_diffusion_language"):
        assert name in str(raised.value)


def test_a_known_model_type_with_other_architectures_is_unknown(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "llada")
    raw = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(
        json.dumps({**raw, "architectures": ["SomethingElse"]})
    )
    with pytest.raises(ValueError, match="SomethingElse"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


@pytest.mark.parametrize("model_type", [["llada"], {"name": "llada"}])
def test_a_model_type_that_is_not_a_string_is_of_no_format(
    tmp_path: Path, model_type: object
) -> None:
    _write(tmp_path, "llada")
    raw = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**raw, "model_type": model_type}))
    with pytest.raises(ValueError, match="which DLMKit does not read"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_an_option_the_port_does_not_implement_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "llada")
    raw = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**raw, "alibi": True}))
    with pytest.raises(ValueError, match="alibi"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_config_two_formats_claim_needs_a_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, reference = _write(tmp_path, "dream")
    dream_format = dream_published.FORMAT
    twin = replace(
        dream_format,
        name="twin",
        presets={"twin": dream_config},
        checkpoints=(),
    )
    monkeypatch.setattr(published, "_FORMATS", (dream_format, twin))
    with pytest.raises(ValueError, match="dream, twin") as raised:
        DiffusionLanguageModel.from_pretrained(tmp_path)
    assert "preset=" in str(raised.value)
    model = DiffusionLanguageModel.from_pretrained(tmp_path, preset="twin")
    assert model.checkpoint_origin is not None
    assert model.checkpoint_origin.format == "twin"
    _same_network(model, reference)


# --- the method ----------------------------------------------------------------


def test_a_local_directory_gets_the_format_default(tmp_path: Path) -> None:
    _, reference = _write(tmp_path, "dream")
    model, info = DiffusionLanguageModel.from_pretrained(
        tmp_path, output_loading_info=True
    )
    _same_network(model, reference)
    assert model.config.sampler == to_config(DreamSampler())
    origin = model.checkpoint_origin
    assert origin == CheckpointOrigin(
        format="dream",
        source=str(tmp_path),
        revision=None,
        commit=None,
        verified=False,
        checkpoint=None,
        method="format_default",
        preset="dream",
    )
    assert info["checkpoint_origin"] is origin


@pytest.mark.parametrize(
    ("preset", "name"),
    [("diffucoder", "diffucoder"), (diffucoder_config, "diffucoder")],
)
def test_a_preset_chooses_the_method(tmp_path: Path, preset: Any, name: str) -> None:
    _, reference = _write(tmp_path, "dream")
    model = DiffusionLanguageModel.from_pretrained(tmp_path, preset=preset)
    _same_network(model, reference)
    assert model.config.sampler == to_config(DreamSampler(eps=1e-12))
    assert model.checkpoint_origin is not None
    assert (model.checkpoint_origin.method, model.checkpoint_origin.preset) == (
        "preset",
        name,
    )


def test_a_preset_function_of_its_own_is_recorded_without_a_name(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "dream")

    def mine(*, network: Any) -> Any:
        return dream_config(network=network, sampler=DreamSampler(16))

    model = DiffusionLanguageModel.from_pretrained(tmp_path, preset=mine)
    assert model.config.sampler == to_config(DreamSampler(16))
    assert model.checkpoint_origin is not None
    assert (model.checkpoint_origin.method, model.checkpoint_origin.preset) == (
        "preset",
        None,
    )


def test_a_preset_the_format_does_not_have_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "llada")
    # The preset's name chooses its format (Dream's), whose conversion refuses
    # a LLaDA configuration.
    with pytest.raises(ValueError, match="dream format, chosen by preset 'diffucoder'"):
        DiffusionLanguageModel.from_pretrained(tmp_path, preset="diffucoder")


def test_a_config_is_used_as_given_and_read_with_the_format_s_renaming(
    tmp_path: Path,
) -> None:
    # The renaming comes from the format, also when the configuration is
    # given: without it, every tensor would be reported missing.
    _, reference = _write(tmp_path, "llada")
    objective = MDLMObjective(UniformTimeSampler(eps=1e-2, low_discrepancy=True))
    network = llada_config_from_published(
        json.loads((tmp_path / "config.json").read_text())
    )
    config = llada_config(network=network, objective=objective)
    model, info = DiffusionLanguageModel.from_pretrained(
        tmp_path, config=config, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    _same_network(model, reference)
    assert model.config.objective == to_config(objective)
    assert model.checkpoint_origin is not None
    assert (model.checkpoint_origin.method, model.checkpoint_origin.preset) == (
        "config",
        None,
    )


def test_config_and_preset_together_are_refused(tmp_path: Path) -> None:
    _write(tmp_path, "dream")
    with pytest.raises(TypeError, match="config or preset"):
        DiffusionLanguageModel.from_pretrained(
            tmp_path, config=diffucoder_config(), preset="dream"
        )


def test_a_preset_for_a_dlmkit_checkpoint_is_refused(tmp_path: Path) -> None:
    _write(tmp_path / "published", "dream")
    DiffusionLanguageModel.from_pretrained(tmp_path / "published").save_pretrained(
        tmp_path / "saved"
    )
    # The one exception to a preset choosing its format: a DLMKit checkpoint
    # holds its method.
    for preset in ("dream", "llada", "diffucoder"):
        with pytest.raises(TypeError, match=r"DLMKit checkpoint.*exception"):
            DiffusionLanguageModel.from_pretrained(tmp_path / "saved", preset=preset)


def test_a_key_mapping_for_a_published_checkpoint_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "llada")
    with pytest.raises(TypeError, match="key_mapping"):
        DiffusionLanguageModel.from_pretrained(tmp_path, key_mapping={"a": "b"})


# --- Hub repositories, known repositories and verification -----------------------


def test_a_known_repository_at_its_checked_commit_is_verified(tmp_path: Path) -> None:
    _, reference = _hub(tmp_path, DIFFUCODER, "dream", DIFFUCODER_REVISION)
    model = DiffusionLanguageModel.from_pretrained(
        DIFFUCODER, cache_dir=tmp_path, local_files_only=True
    )
    _same_network(model, reference)
    # The repository's preset: DiffuCoder's sampler, not Dream's default.
    assert model.config.sampler == to_config(DreamSampler(eps=1e-12))
    assert model.checkpoint_origin == CheckpointOrigin(
        format="dream",
        source=DIFFUCODER,
        revision=None,
        commit=DIFFUCODER_REVISION,
        verified=True,
        checkpoint="diffucoder-7b-cpgrpo",
        method="repository",
        preset="diffucoder",
    )


def test_a_known_repository_at_another_commit_is_not_verified(tmp_path: Path) -> None:
    _hub(tmp_path, DIFFUCODER, "dream", OTHER_COMMIT)
    model = DiffusionLanguageModel.from_pretrained(
        DIFFUCODER, cache_dir=tmp_path, local_files_only=True
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.commit, origin.verified, origin.checkpoint) == (
        OTHER_COMMIT,
        False,
        None,
    )
    # The repository still decides the method.
    assert (origin.method, origin.preset) == ("repository", "diffucoder")


def test_the_revision_passed_is_recorded(tmp_path: Path) -> None:
    _hub(tmp_path, DIFFUCODER, "dream", DIFFUCODER_REVISION)
    model = DiffusionLanguageModel.from_pretrained(
        DIFFUCODER,
        revision=DIFFUCODER_REVISION,
        cache_dir=tmp_path,
        local_files_only=True,
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.revision, origin.commit, origin.verified) == (
        DIFFUCODER_REVISION,
        DIFFUCODER_REVISION,
        True,
    )


def test_an_unknown_repository_of_a_known_format_gets_the_format_default(
    tmp_path: Path,
) -> None:
    _, reference = _hub(tmp_path, "someone/llada-finetune", "llada", OTHER_COMMIT)
    model = DiffusionLanguageModel.from_pretrained(
        "someone/llada-finetune", cache_dir=tmp_path, local_files_only=True
    )
    _same_network(model, reference)
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.commit, origin.verified, origin.method, origin.preset) == (
        OTHER_COMMIT,
        False,
        "format_default",
        "llada",
    )


def test_a_local_copy_of_a_checked_repository_is_not_verified(tmp_path: Path) -> None:
    _hub(tmp_path / "cache", DIFFUCODER, "dream", DIFFUCODER_REVISION)
    snapshot = (
        tmp_path
        / "cache"
        / f"models--{DIFFUCODER.replace('/', '--')}"
        / "snapshots"
        / DIFFUCODER_REVISION
    )
    shutil.copytree(snapshot, tmp_path / "copy")
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "copy")
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.commit, origin.verified, origin.method) == (
        None,
        False,
        "format_default",
    )


# --- the INFO line ---------------------------------------------------------------


def test_a_guessed_method_or_unverified_files_are_logged_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(tmp_path / "local", "dream")
    with caplog.at_level(logging.INFO, logger="dlmkit.models"):
        DiffusionLanguageModel.from_pretrained(tmp_path / "local")
    records = [r for r in caplog.records if r.name == "dlmkit.models"]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    message = records[0].getMessage()
    assert "not a known checkpoint at its pinned revision" in message
    assert "default preset 'dream'" in message
    assert "preset=" in message


def test_a_known_checkpoint_that_is_not_validated_is_logged_as_such(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (checkpoint,) = [
        c for c in dream_published.FORMAT.checkpoints if c.name == "diffucoder-7b-base"
    ]
    assert not checkpoint.validated
    _hub(tmp_path, checkpoint.repository, "dream", checkpoint.revision)
    with caplog.at_level(logging.INFO, logger="dlmkit.models"):
        DiffusionLanguageModel.from_pretrained(
            checkpoint.repository, cache_dir=tmp_path, local_files_only=True
        )
    (record,) = [r for r in caplog.records if r.name == "dlmkit.models"]
    message = record.getMessage()
    assert f"the known checkpoint {checkpoint.name}" in message
    assert "not output-validated" in message


def test_a_verified_checkpoint_read_with_its_preset_logs_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _hub(tmp_path, DIFFUCODER, "dream", DIFFUCODER_REVISION)
    with caplog.at_level(logging.INFO, logger="dlmkit.models"):
        DiffusionLanguageModel.from_pretrained(
            DIFFUCODER, cache_dir=tmp_path, local_files_only=True
        )
    assert not [r for r in caplog.records if r.name == "dlmkit.models"]


# --- tensors and loading options -------------------------------------------------


@pytest.mark.parametrize(
    "family",
    [
        "llada",
        "dream",
        "nemotron_diffusion",
        "bd3lm",
        "diffusion_gemma",
        "flung",
        "nemotron_sigma",
    ],
)
def test_a_missing_tensor_is_refused(tmp_path: Path, family: str) -> None:
    state, _ = _write(tmp_path, family)
    del state[sorted(state)[0]]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing_keys"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


@pytest.mark.parametrize(
    "family",
    [
        "llada",
        "dream",
        "nemotron_diffusion",
        "bd3lm",
        "diffusion_gemma",
        "flung",
        "nemotron_sigma",
    ],
)
def test_an_unexpected_tensor_is_refused(tmp_path: Path, family: str) -> None:
    state, _ = _write(tmp_path, family)
    state["model.extra.weight"] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="unexpected_keys"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_misshapen_tensor_is_refused(tmp_path: Path) -> None:
    state, _ = _write(tmp_path, "dream")
    key = "model.norm.weight"
    state[key] = torch.zeros(state[key].numel() + 1)
    save_file(state, tmp_path / "model.safetensors")
    # transformers raises for a shape mismatch itself.
    with pytest.raises(RuntimeError, match="mismatched"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_the_loading_info_is_returned_only_when_asked(tmp_path: Path) -> None:
    _write(tmp_path, "llada")
    alone = DiffusionLanguageModel.from_pretrained(tmp_path)
    assert isinstance(alone, DiffusionLanguageModel)
    model, info = DiffusionLanguageModel.from_pretrained(
        tmp_path, output_loading_info=True
    )
    assert isinstance(model, DiffusionLanguageModel)
    assert info["checkpoint_origin"] is model.checkpoint_origin
    assert not info["missing_keys"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_dtype_is_passed_to_transformers(tmp_path: Path, dtype: Any) -> None:
    _write(tmp_path, "llada")
    model = DiffusionLanguageModel.from_pretrained(tmp_path, dtype=dtype)
    assert {p.dtype for p in model.parameters()} == {dtype}


def test_a_saved_publisher_checkpoint_reads_back_without_its_origin(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "published", "llada")
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "published")
    assert model.checkpoint_origin is not None
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert sorted(saved) == sorted(model.state_dict())
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path / "saved")
    assert reloaded.checkpoint_origin is None
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key


def test_a_new_model_has_no_origin() -> None:
    model = DiffusionLanguageModel(diffucoder_config(network=port_case._dream()))
    assert model.checkpoint_origin is None


# --- what selects other files than the checked ones ------------------------------


def test_a_subfolder_of_a_checked_repository_is_not_verified(tmp_path: Path) -> None:
    folder = tmp_path / f"models--{DIFFUCODER.replace('/', '--')}"
    _write(folder / "snapshots" / DIFFUCODER_REVISION / "sub", "dream")
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(DIFFUCODER_REVISION)
    model = DiffusionLanguageModel.from_pretrained(
        DIFFUCODER, subfolder="sub", cache_dir=tmp_path, local_files_only=True
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.commit, origin.subfolder, origin.verified, origin.checkpoint) == (
        DIFFUCODER_REVISION,
        "sub",
        False,
        None,
    )


def test_a_variant_of_a_checked_repository_is_not_verified(tmp_path: Path) -> None:
    state, _ = _hub(tmp_path, DIFFUCODER, "dream", DIFFUCODER_REVISION)
    snapshot = (
        tmp_path / f"models--{DIFFUCODER.replace('/', '--')}" / "snapshots"
    ) / DIFFUCODER_REVISION
    save_file(state, snapshot / "model.fp16.safetensors")
    model = DiffusionLanguageModel.from_pretrained(
        DIFFUCODER, variant="fp16", cache_dir=tmp_path, local_files_only=True
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.variant, origin.verified, origin.checkpoint) == (
        "fp16",
        False,
        None,
    )


def test_a_checked_repository_read_without_safetensors_is_not_verified(
    tmp_path: Path,
) -> None:
    state, _ = _hub(tmp_path, DIFFUCODER, "dream", DIFFUCODER_REVISION)
    snapshot = (
        tmp_path / f"models--{DIFFUCODER.replace('/', '--')}" / "snapshots"
    ) / DIFFUCODER_REVISION
    torch.save(state, snapshot / "pytorch_model.bin")
    model = DiffusionLanguageModel.from_pretrained(
        DIFFUCODER, use_safetensors=False, cache_dir=tmp_path, local_files_only=True
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.commit, origin.verified) == (DIFFUCODER_REVISION, False)


# --- revision resolution -----------------------------------------------------------


def _unreachable(*args: Any, **kwargs: Any) -> Any:
    raise OSError("the Hub cannot be reached and nothing is cached")


def test_an_unresolved_revision_leaves_the_checkpoint_to_transformers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    _hub(tmp_path, "GSAI-ML/LLaDA-8B-Instruct", "llada", OTHER_COMMIT)
    monkeypatch.setattr(huggingface_hub, "resolve_revision", _unreachable)
    # Nothing is read at an unresolved revision: transformers reads the
    # publisher's config.json as its own, as it does without DLMKit, and its
    # error says why DLMKit did not inspect the checkpoint.
    with pytest.raises(ValueError, match="has no network") as raised:
        DiffusionLanguageModel.from_pretrained(
            "GSAI-ML/LLaDA-8B-Instruct", cache_dir=tmp_path, local_files_only=True
        )
    notes = " ".join(getattr(raised.value, "__notes__", []))
    assert "could not resolve the revision of GSAI-ML/LLaDA-8B-Instruct" in notes
    assert "cannot be reached" in notes
    assert isinstance(raised.value.__cause__, OSError)


def test_an_unresolved_revision_is_raised_when_a_preset_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    _hub(tmp_path, DIFFUCODER, "dream", DIFFUCODER_REVISION)
    monkeypatch.setattr(huggingface_hub, "resolve_revision", _unreachable)
    with pytest.raises(OSError, match="cannot be reached"):
        DiffusionLanguageModel.from_pretrained(
            DIFFUCODER, preset="diffucoder", cache_dir=tmp_path, local_files_only=True
        )


def test_a_dlmkit_checkpoint_on_the_hub_loads_when_the_revision_is_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    _write(tmp_path / "published", "dream")
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "published")
    folder = tmp_path / "cache" / "models--someone--saved"
    model.save_pretrained(folder / "snapshots" / OTHER_COMMIT)
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(OTHER_COMMIT)
    monkeypatch.setattr(huggingface_hub, "resolve_revision", _unreachable)
    reloaded = DiffusionLanguageModel.from_pretrained(
        "someone/saved", cache_dir=tmp_path / "cache", local_files_only=True
    )
    assert reloaded.checkpoint_origin is None
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key


# --- config and keyword arguments, as transformers takes them ----------------------


def test_a_config_path_is_read_as_the_composed_model_s_configuration(
    tmp_path: Path,
) -> None:
    _, reference = _write(tmp_path / "published", "dream")
    network = dream_published.dream_config_from_published(
        json.loads((tmp_path / "published" / "config.json").read_text())
    )
    diffucoder_config(network=network).save_pretrained(tmp_path / "config")
    model = DiffusionLanguageModel.from_pretrained(
        tmp_path / "published", config=str(tmp_path / "config")
    )
    _same_network(model, reference)
    assert model.config.sampler == to_config(DreamSampler(eps=1e-12))
    assert model.checkpoint_origin is not None
    assert model.checkpoint_origin.method == "config"


def test_keyword_arguments_go_to_the_constructor_for_a_publisher_checkpoint(
    tmp_path: Path,
) -> None:
    # DLMKit passes a configuration object for a publisher's checkpoint, so
    # transformers hands the remaining keyword arguments to the constructor;
    # configuration attributes are changed with config= or after loading.
    _write(tmp_path, "dream")
    with pytest.raises(TypeError, match="output_attentions"):
        DiffusionLanguageModel.from_pretrained(tmp_path, output_attentions=True)
    # Set after loading instead; transformers takes output_attentions only
    # under eager attention, which the Dream network runs when asked to.
    model = DiffusionLanguageModel.from_pretrained(
        tmp_path, attn_implementation="eager"
    )
    model.config.output_attentions = True
    assert model.config.output_attentions is True


def test_other_keyword_arguments_go_to_the_constructor_as_in_transformers(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "published", "dream")
    with pytest.raises(TypeError, match="unexpected_argument"):
        DiffusionLanguageModel.from_pretrained(
            tmp_path / "published", unexpected_argument=1
        )
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    with pytest.raises(TypeError, match="unexpected_argument"):
        DiffusionLanguageModel.from_pretrained(
            tmp_path / "saved", unexpected_argument=1
        )


def test_a_configuration_object_takes_no_overrides_as_in_transformers(
    tmp_path: Path,
) -> None:
    # With a configuration object, transformers passes the keyword arguments to
    # the constructor.
    _write(tmp_path, "dream")
    network = dream_published.dream_config_from_published(
        json.loads((tmp_path / "config.json").read_text())
    )
    with pytest.raises(TypeError, match="output_attentions"):
        DiffusionLanguageModel.from_pretrained(
            tmp_path, config=dream_config(network=network), output_attentions=True
        )


def test_a_dlmkit_configuration_for_another_config_json_loads_as_before(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "published", "dream")
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    (tmp_path / "saved" / "config.json").write_text(
        json.dumps({"model_type": "something_else"})
    )
    reloaded = DiffusionLanguageModel.from_pretrained(
        tmp_path / "saved", config=model.config
    )
    assert reloaded.checkpoint_origin is None
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key


# --- a preset decides the method, not the network -----------------------------------


def test_a_preset_function_must_return_a_composed_configuration(tmp_path: Path) -> None:
    _write(tmp_path, "dream")

    def wrong(*, network: Any) -> Any:
        return network

    with pytest.raises(TypeError, match="DiffusionLanguageModelConfig"):
        DiffusionLanguageModel.from_pretrained(tmp_path, preset=wrong)


def test_a_preset_function_may_not_change_the_network(tmp_path: Path) -> None:
    _write(tmp_path, "dream")

    def other_rope(*, network: Any) -> Any:
        changed = copy.deepcopy(network)
        changed.rms_norm_eps = network.rms_norm_eps * 10
        return dream_config(network=changed)

    with pytest.raises(ValueError, match="rms_norm_eps"):
        DiffusionLanguageModel.from_pretrained(tmp_path, preset=other_rope)


# --- an explicit format wins over recognition ---------------------------------------


@pytest.mark.parametrize("change", ["missing", "changed"])
def test_a_named_format_reads_a_checkpoint_with_other_architectures(
    tmp_path: Path, change: str
) -> None:
    _, reference = _write(tmp_path, "llada")
    raw = json.loads((tmp_path / "config.json").read_text())
    if change == "missing":
        del raw["architectures"]
    else:
        raw["architectures"] = ["MyLLaDA"]
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="preset="):
        DiffusionLanguageModel.from_pretrained(tmp_path)
    by_preset = DiffusionLanguageModel.from_pretrained(tmp_path, preset="llada")
    _same_network(by_preset, reference)
    by_name = from_directory("llada-8b-instruct", tmp_path)
    _same_network(by_name, reference)


# --- the listed formats are those in the tree ----------------------------------------


def test_every_published_module_is_listed() -> None:
    root = Path(dlmkit.models.__file__).parent
    present = sorted(
        "dlmkit.models." + path.parent.name + ".published"
        for path in root.glob("*/published.py")
    )
    assert sorted(dlmkit.models._PUBLISHED_FORMATS) == present


# --- the origin through copies and swaps ---------------------------------------------


def test_the_origin_survives_copies_pickling_and_swaps(tmp_path: Path) -> None:
    _write(tmp_path, "dream")
    model = DiffusionLanguageModel.from_pretrained(tmp_path)
    origin = model.checkpoint_origin
    assert origin is not None
    assert copy.deepcopy(model).checkpoint_origin == origin
    assert pickle.loads(pickle.dumps(model)).checkpoint_origin == origin
    model.swap(objective=MDLMObjective(UniformTimeSampler(eps=1e-2)))
    assert model.checkpoint_origin is origin


def test_a_preset_function_that_mutates_its_network_in_place_is_refused(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "dream")

    def in_place(*, network: Any) -> Any:
        network.rms_norm_eps = network.rms_norm_eps * 10
        return dream_config(network=network)

    with pytest.raises(ValueError, match="rms_norm_eps"):
        DiffusionLanguageModel.from_pretrained(tmp_path, preset=in_place)


@pytest.mark.parametrize(
    "adapter_kwargs",
    [{"revision": "main"}, {"_adapter_model_path": "somewhere/adapter_config.json"}],
)
def test_an_explicit_adapter_selection_reaches_transformers_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter_kwargs: dict[str, Any]
) -> None:
    from transformers import PreTrainedModel

    _write(tmp_path, "dream")
    received: list[dict[str, Any]] = []

    class Stop(Exception):
        pass

    def recording(cls: Any, *args: Any, **kwargs: Any) -> Any:
        received.append(kwargs)
        raise Stop

    def no_inspection(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("config.json was inspected")

    monkeypatch.setattr(PreTrainedModel, "from_pretrained", classmethod(recording))
    monkeypatch.setattr(published.PreTrainedConfig, "get_config_dict", no_inspection)
    monkeypatch.setattr(published, "_is_adapter", no_inspection)
    with pytest.raises(Stop):
        DiffusionLanguageModel.from_pretrained(
            tmp_path, adapter_kwargs=adapter_kwargs, dtype=torch.float32
        )
    assert received == [
        {
            "adapter_kwargs": adapter_kwargs,
            "dtype": torch.float32,
            "output_loading_info": True,
        }
    ]
    with pytest.raises(TypeError, match="adapter_kwargs"):
        DiffusionLanguageModel.from_pretrained(
            tmp_path, adapter_kwargs=adapter_kwargs, preset="dream"
        )


def test_an_empty_adapter_selection_is_the_same_as_none(tmp_path: Path) -> None:
    # transformers' default for adapter_kwargs is empty: it selects nothing.
    _, reference = _write(tmp_path, "dream")
    model = DiffusionLanguageModel.from_pretrained(tmp_path, adapter_kwargs={})
    _same_network(model, reference)
    assert model.checkpoint_origin == (
        DiffusionLanguageModel.from_pretrained(tmp_path).checkpoint_origin
    )


def test_the_note_names_the_resolution_error_and_keeps_transformers_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub
    from transformers import PreTrainedModel

    class Original(Exception):
        pass

    def failing(cls: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            raise Original("the reason transformers gives")
        except Original as reason:
            raise OSError("transformers could not load it") from reason

    monkeypatch.setattr(huggingface_hub, "resolve_revision", _unreachable)
    monkeypatch.setattr(PreTrainedModel, "from_pretrained", classmethod(failing))
    with pytest.raises(OSError, match="transformers could not load it") as raised:
        DiffusionLanguageModel.from_pretrained("someone/repository")
    notes = " ".join(getattr(raised.value, "__notes__", []))
    assert "could not resolve the revision of someone/repository" in notes
    assert "OSError: the Hub cannot be reached and nothing is cached" in notes
    assert isinstance(raised.value.__cause__, Original)
