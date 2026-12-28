"""``read_complete`` on a small checkpoint of every kind of the table: a whole
one gives the row's model, and one with a missing, an unexpected or a
mismatched tensor is refused, whichever entry reads it."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma
from dlmkit.models.ddit.modeling_published_ddit import SEDD
from dlmkit.models.elf.modeling_elf import ELF
from tests.models import small_models
from tests.models.ports.complete_loading import IncompleteCheckpoint, read_complete
from tests.support import elf_checkpoint, published_checkpoints, small_diffusion_gemma
from tests.support.ddit_layouts import sedd
from tests.support.published_checkpoints import CHECKPOINTS

CHANGES = ("missing", "unexpected", "mismatched")
FAMILIES = {small_models.model_class(n).__name__: n for n in small_models.NAMES}
# One checkpoint for each class that ``AutoModel`` gives.
OF_CLASS = {
    row["model"]: row["name"]
    for row in reversed(CHECKPOINTS)
    if row["loaded_with"] == "AutoModel"
}


def _change(state: dict[str, Tensor], change: str) -> str:
    """Change one tensor of ``state``; its name."""
    name = max(state, key=lambda key: state[key].numel())
    if change == "missing":
        del state[name]
    elif change == "unexpected":
        name = "another.weight"
        state[name] = torch.zeros(2)
    else:
        state[name] = torch.zeros(2, 3)
    return name


def _change_file(directory: Path, change: str) -> str:
    state = load_file(directory / "model.safetensors")
    name = _change(state, change)
    save_file(state, directory / "model.safetensors", metadata={"format": "pt"})
    return name


def _refused(
    name: str, directory: Path, change: str, changed: str, **options: Any
) -> None:
    if change == "mismatched":
        # Without it transformers raises an error of its own.
        options["ignore_mismatched_sizes"] = True
    with pytest.raises(IncompleteCheckpoint) as caught:
        read_complete(name, directory, **options)
    assert f"{change}_keys" in str(caught.value) and changed in str(caught.value)


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("model", sorted(OF_CLASS))
def test_a_checkpoint_read_by_automodel(
    model: str, change: str, tmp_path: Path
) -> None:
    family = FAMILIES[model]
    model_class = small_models.model_class(family)
    torch.manual_seed(0)
    model_class(small_models.config(family)).save_pretrained(tmp_path)
    assert type(read_complete(OF_CLASS[model], tmp_path)) is model_class
    changed = _change_file(tmp_path, change)
    _refused(OF_CLASS[model], tmp_path, change, changed)


@pytest.mark.parametrize("change", CHANGES)
def test_the_checkpoint_read_by_its_own_class(change: str, tmp_path: Path) -> None:
    name = "diffusiongemma-26b-a4b-it"
    small_diffusion_gemma.upstream(torch.float32).save_pretrained(tmp_path)
    assert type(read_complete(name, tmp_path)) is OwnDiffusionGemma
    changed = _change_file(tmp_path, change)
    _refused(name, tmp_path, change, changed)


def _write_sedd(root: Path, monkeypatch: pytest.MonkeyPatch, change: str | None) -> str:
    tensors, _ = sedd.write_small(root)
    changed = "" if change is None else _change(tensors, change)
    torch.save(tensors, root / "pytorch_model.bin")
    return changed


def _write_elf(root: Path, monkeypatch: pytest.MonkeyPatch, change: str | None) -> str:
    elf_checkpoint.save_encoder(root / "t5")
    elf_checkpoint.know_the_small_names(monkeypatch, root / "t5")
    tensors = elf_checkpoint.random_tensors(0)
    changed = "" if change is None else _change(tensors, change)
    elf_checkpoint.write(root, tensors)
    return changed


CONVERTED: dict[str, tuple[type, Callable[..., str]]] = {
    "sedd-small": (SEDD, _write_sedd),
    "elf-b": (ELF, _write_elf),
}


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("name", sorted(CONVERTED))
def test_a_checkpoint_that_is_converted(
    name: str, change: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_class, write = CONVERTED[name]
    write(tmp_path, monkeypatch, None)
    assert type(read_complete(name, tmp_path)) is model_class
    changed = write(tmp_path, monkeypatch, change)
    with pytest.raises(ValueError, match=changed):
        read_complete(name, tmp_path)


def test_every_row_is_of_a_kind_tested_here() -> None:
    others = {r["name"] for r in CHECKPOINTS if r["loaded_with"] != "AutoModel"}
    assert others == {*CONVERTED, "diffusiongemma-26b-a4b-it"}


def test_another_name_or_entry_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="'another' is not a checkpoint of the table"):
        read_complete("another", tmp_path)
    row = {"name": "another", "loaded_with": "another_entry"}
    monkeypatch.setattr(published_checkpoints, "CHECKPOINTS", [row])
    with pytest.raises(ValueError, match="'another_entry', which is not checked here"):
        read_complete("another", tmp_path)
