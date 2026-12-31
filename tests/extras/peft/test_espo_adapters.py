"""The loading of a published LoRA adapter by experiments/espo_adapters/run.py,
on a tiny LLaDA and an adapter whose configuration states the task type of a
causal language model, as the published ones do. CPU only."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

from tests.support.published_layouts import MASK, write_published

SCRIPT = Path(__file__).resolve().parents[3] / "experiments/espo_adapters/run.py"


@pytest.fixture(scope="module")
def run() -> Any:
    spec = importlib.util.spec_from_file_location("espo_adapters_run_peft", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _adapter(run: Any, base: Path, directory: Path) -> None:
    model = get_peft_model(
        run.load_base(base, torch.device("cpu")),
        LoraConfig(r=2, target_modules=["q_proj", "k_proj", "v_proj", "up_proj"]),
    )
    generator = torch.Generator().manual_seed(1)
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, generator=generator)
    model.save_pretrained(str(directory))
    path = directory / "adapter_config.json"
    path.write_text(
        json.dumps(json.loads(path.read_text()) | {"task_type": "CAUSAL_LM"})
    )


def test_the_adapter_is_loaded_and_changes_the_output(run: Any, tmp_path: Path) -> None:
    write_published(tmp_path / "base", "llada")
    _adapter(run, tmp_path / "base", tmp_path / "adapter")
    tokens = torch.randint(0, MASK, (1, 8), generator=torch.Generator().manual_seed(0))
    network = run.load_base(tmp_path / "base", torch.device("cpu"))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        base = network(tokens).logits
        adapted = run.add_adapter(network, tmp_path / "adapter")(tokens).logits
    assert not torch.equal(base, adapted)


def test_an_adapter_that_does_not_fit_is_refused(run: Any, tmp_path: Path) -> None:
    write_published(tmp_path / "base", "llada")
    _adapter(run, tmp_path / "base", tmp_path / "adapter")
    path = tmp_path / "adapter" / "adapter_model.safetensors"
    tensors = load_file(path)
    tensors["base_model.model.other.lora_A.weight"] = torch.zeros(1)
    save_file(tensors, path)
    network = run.load_base(tmp_path / "base", torch.device("cpu"))
    with (
        pytest.warns(UserWarning, match="unexpected adapter keys"),
        pytest.raises(ValueError, match="does not fit"),
    ):
        run.add_adapter(network, tmp_path / "adapter")
