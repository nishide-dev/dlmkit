"""``device_map`` on the DDiT with the published names: the classes of
MDLM and BD3-LM, and a trial class (``tests/support/ddit_layouts``) of the same
body without the prefix.

The published files are read onto the CPU, with the raw table, the stored
frequencies and a block put on the disk, and with ``"auto"`` under a CPU
limit that leaves a part on the disk. The predictions are compared with those
of today's ``DDiTModel`` with the same weights. No GPU is used.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from transformers import PreTrainedModel

from dlmkit.models import DDiTModel
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, VocabEmbedding
from tests.support.auto_registry import restored_auto_registry
from tests.support.ddit_layouts import checks, files
from tests.support.ddit_layouts.trial_modeling import CLIPPING

LAYOUTS = ["mdlm", "bd3lm", "sedd_small"]


@pytest.fixture(autouse=True)
def registered() -> Iterator[None]:
    with restored_auto_registry():
        checks.register()
        yield


def _disk_map(layout: str) -> dict[str, str]:
    spec = files.LAYOUTS[layout]
    places = {
        "vocab_embed": "disk",
        "rotary_emb": "disk",
        "sigma_map": "cpu",
        "blocks.0": "cpu",
        "blocks.1": "disk",
        "output_layer": "cpu",
    }
    scalars = dict.fromkeys(CLIPPING, "cpu") if spec.clipping else {}
    return {spec.prefix + name: place for name, place in places.items()} | scalars


def _load_split(layout: str, directory: Path, **options: Any) -> PreTrainedModel:
    """Read with a map that has several places. Such a map names the two
    scalars of the BD3-LM file, which are registered on the network itself
    and not on a module, and Accelerate warns about names that are not
    modules'."""
    if not files.LAYOUTS[layout].clipping:
        return checks.load(directory, **options)
    with pytest.warns(UserWarning, match="do not match any submodules") as caught:
        model = checks.load(directory, **options)
    assert len(caught) == 1
    assert all(name in str(caught[0].message) for name in CLIPPING)
    return model


def _assert_as_today(
    model: PreTrainedModel,
    layout: str,
    tensors: dict[str, torch.Tensor],
    network: DDiTModel,
    saved: Path,
) -> None:
    """The mapped model predicts as today's network and saves the published
    names and bits, the offloaded tensors included."""
    checks.assert_same_predictions(
        model,
        network,
        files.VOCAB,
        time_conditioning=files.LAYOUTS[layout].time_conditioning,
    )
    if any(value.device.type == "meta" for value in model.state_dict().values()):
        with pytest.warns(UserWarning, match="offloaded modules"):
            model.save_pretrained(saved)
    else:
        model.save_pretrained(saved)
    checks.assert_same_tensors(load_file(saved / "model.safetensors"), tensors)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_model_mapped_to_the_cpu_predicts_and_saves_as_published(
    layout: str, tmp_path: Path
) -> None:
    tensors, network = files.write(tmp_path / "published", layout)
    model = checks.load(tmp_path / "published", device_map="cpu")
    _assert_as_today(model, layout, tensors, network, tmp_path / "saved")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_table_and_a_block_on_the_disk_predict_and_save_as_published(
    layout: str, tmp_path: Path
) -> None:
    tensors, network = files.write(tmp_path / "published", layout)
    model = _load_split(
        layout,
        tmp_path / "published",
        device_map=_disk_map(layout),
        offload_folder=str(tmp_path / "offload"),
    )
    table = model.get_input_embeddings()
    assert isinstance(table, VocabEmbedding)
    assert table.embedding.device == torch.device("meta")
    _assert_as_today(model, layout, tensors, network, tmp_path / "saved")


def test_a_map_has_to_name_the_two_scalars_only_when_the_model_has_them(
    tmp_path: Path,
) -> None:
    places = {k: v for k, v in _disk_map("bd3lm").items() if k not in CLIPPING}
    options: dict[str, Any] = {
        "device_map": places,
        "offload_folder": str(tmp_path / "offload"),
    }
    files.write(tmp_path / "with", "bd3lm")
    with pytest.raises(ValueError, match="does not give any device") as refused:
        checks.load(tmp_path / "with", **options)
    assert all(name in str(refused.value) for name in CLIPPING)
    files.write(tmp_path / "without", "bd3lm", var_min=False)
    model = BD3LM.from_pretrained(tmp_path / "without", **options)
    assert model.time_range() is None


@pytest.mark.parametrize("layout", LAYOUTS)
def test_an_automatic_map_keeps_the_blocks_whole(layout: str, tmp_path: Path) -> None:
    tensors, network = files.write(tmp_path / "published", layout)
    whole = sum(value.numel() * value.element_size() for value in tensors.values())
    model = _load_split(
        layout,
        tmp_path / "published",
        device_map="auto",
        max_memory={"cpu": whole * 2 // 3},
        offload_folder=str(tmp_path / "offload"),
    )
    places = cast(dict[str, str], model.hf_device_map)
    assert set(places.values()) == {"cpu", "disk"}
    prefix = f"{files.LAYOUTS[layout].prefix}blocks."
    assert not any(
        name.startswith(prefix) and "." in name.removeprefix(prefix) for name in places
    )
    _assert_as_today(model, layout, tensors, network, tmp_path / "saved")
