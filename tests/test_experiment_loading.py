"""How the experiments' scripts load their checkpoints: only the pinned
``config.json``, and only a file whose tensors are exactly the network's. Tiny
files in the published layouts, on the CPU; no network."""

import hashlib
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import huggingface_hub
import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.support import published_layouts, udlm_duo_checkpoint
from tests.support.ddit_layouts import files

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
CPU = torch.device("cpu")
BLOCKS = "bd3lm-owt-block-size4"


def _script(name: str) -> ModuleType:
    path = EXPERIMENTS / name
    spec = importlib.util.spec_from_file_location(f"loading_{path.parent.name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mdlm(directory: Path) -> None:
    files.write(directory, "mdlm")


def _duo(directory: Path) -> None:
    udlm_duo_checkpoint.write(directory, "duo")


def _udlm(directory: Path) -> None:
    udlm_duo_checkpoint.write(directory, "udlm-lm1b")


def _bd3lm(directory: Path) -> None:
    files.write(directory, "bd3lm")


def _entry(name: str, directory: Path) -> dict[str, Any]:
    return {
        "name": name,
        "repository": "test/tiny",
        "revision": "0" * 40,
        "file": "model.safetensors",
        "model_sha256": _sha256(directory / "model.safetensors"),
    }


# For each loader: the script, the published layout, the key of its hash (None
# for a script with one checkpoint) and the call. ``Any`` is the script.
Load = Callable[[Any, Path], Any]


def _checkpoint(run: Any, entry: dict[str, Any]) -> Any:
    run.CONFIG["checkpoint"] = entry
    return run._model()


def _blocks(run: Any, directory: Path, *, local: bool) -> Any:
    run.CONFIG["checkpoints"][BLOCKS] = _entry(BLOCKS, directory) | {"block_size": 4}
    return run._model(BLOCKS, str(directory.parent) if local else None)


LOADERS: dict[str, tuple[str, Callable[[Path], None], str | None, Load]] = {
    "duo_owt_bound": (
        "duo_owt_bound/run.py",
        _duo,
        None,
        lambda run, d: run._model(_entry("duo", d), CPU),
    ),
    "udlm_lm1b_bound": (
        "udlm_lm1b_bound/run.py",
        _udlm,
        None,
        lambda run, d: run.load_model(_entry("udlm-lm1b", d), CPU),
    ),
    "zero_shot": (
        "zero_shot/run.py",
        _mdlm,
        None,
        lambda run, d: run._model(_entry("mdlm-owt", d), CPU),
    ),
    "mdlm_owt_bound": (
        "mdlm_owt_bound/run.py",
        _mdlm,
        None,
        lambda run, d: _checkpoint(run, _entry("mdlm-owt", d)),
    ),
    "remdm": (
        "remdm/run.py",
        _mdlm,
        "mdlm-owt",
        lambda run, d: run._model(_entry("mdlm-owt", d), CPU),
    ),
    "remdm-duo": (
        "remdm/run.py",
        _duo,
        "duo",
        lambda run, d: run._model(_entry("duo", d), CPU),
    ),
    "bd3lm_table4-hub": (
        "bd3lm_table4/run.py",
        _bd3lm,
        BLOCKS,
        lambda run, d: _blocks(run, d, local=False),
    ),
    "bd3lm_table4-local": (
        "bd3lm_table4/run.py",
        _bd3lm,
        BLOCKS,
        lambda run, d: _blocks(run, d, local=True),
    ),
}


@pytest.fixture(params=LOADERS)
def loader(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Callable[[], None], Callable[[], Any]]:
    """The directory of a tiny checkpoint, a call that pins its
    ``config.json``, and the loader's call on it."""
    script, write, key, load = LOADERS[request.param]
    directory = tmp_path / BLOCKS
    write(directory)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repository, file, revision: str(directory / file),
    )
    run = _script(script)

    def pin() -> None:
        digest = _sha256(directory / "config.json")
        if key is None:
            run.__dict__["MODEL_CONFIG_SHA256"] = digest
        else:
            run.__dict__["MODEL_CONFIG_SHA256"][key] = digest

    return directory, pin, lambda: load(run, directory)


def _change_tensors(
    directory: Path, change: Callable[[dict[str, torch.Tensor]], object]
) -> None:
    path = directory / "model.safetensors"
    tensors = load_file(path)
    change(tensors)
    save_file(tensors, path, metadata={"format": "pt"})


def test_another_config_is_refused(loader: Any) -> None:
    directory, pin, load = loader
    pin()
    path = directory / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"dropout": 0.0}))
    with pytest.raises(ValueError, match=r"another config\.json"):
        load()


def test_a_missing_tensor_is_refused(loader: Any) -> None:
    directory, pin, load = loader
    pin()
    _change_tensors(directory, lambda t: t.pop("backbone.output_layer.linear.bias"))
    with pytest.raises(ValueError, match=r"does not fit.*output_layer\.linear\.bias"):
        load()


def test_an_unexpected_tensor_is_refused(loader: Any) -> None:
    directory, pin, load = loader
    pin()
    _change_tensors(directory, lambda t: t.update({"extra": torch.zeros(1)}))
    with pytest.raises(ValueError, match=r"does not fit.*extra"):
        load()


def test_llada_with_other_tensors_is_refused(tmp_path: Path) -> None:
    run: Any = _script("model_comparison.py")
    published_layouts.write_published(tmp_path, "llada")
    _change_tensors(tmp_path, lambda t: t.update({"extra": torch.zeros(1)}))
    with pytest.raises(ValueError, match=r"does not fit.*extra"):
        run.load_model("llada", {"llada": tmp_path}, CPU)
    _change_tensors(
        tmp_path, lambda t: (t.pop("extra"), t.pop("model.transformer.ln_f.weight"))
    )
    with pytest.raises(ValueError, match=r"does not fit.*ln_f"):
        run.load_model("llada", {"llada": tmp_path}, CPU)


def test_sudoku_reads_its_own_checkpoints_only(tmp_path: Path) -> None:
    run: Any = _script("sudoku_validation/run.py")
    run.CONFIG["model"].update(hidden_size=16, num_layers=1, num_heads=2, cond_dim=8)
    directory = tmp_path / "step0000001"
    network = run._network(0)
    network.save_pretrained(directory)
    read = run._read(directory).network.state_dict()
    assert read.keys() == network.state_dict().keys()
    assert all(torch.equal(read[k].cpu(), v) for k, v in network.state_dict().items())

    config = directory / "config.json"
    kept = config.read_text()
    config.write_text(
        json.dumps({"model_type": "dlmkit_diffusion_language_model", "network": {}})
    )
    with pytest.raises(ValueError, match="Train again"):
        run._read(directory)

    config.write_text(kept)
    _change_tensors(directory, lambda t: t.pop("head.bias"))
    with pytest.raises(ValueError, match=r"does not fit.*head\.bias"):
        run._read(directory)
