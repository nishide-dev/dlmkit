"""PEFT adapters and ``DiffusionLanguageModel.from_pretrained``: an adapter
directory is left to transformers' own adapter loading, a preset is refused for
one, and a model read from a publisher's checkpoint keeps its origin when PEFT
wraps it."""

import json
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.models import DiffusionLanguageModel
from tests.models.ports import test_ports as port_case

TARGETS = ["q_proj", "v_proj"]


def _adapter(tmp_path: Path) -> Path:
    """A DLMKit base model and a LoRA adapter saved for it."""
    port_case._write_published(tmp_path / "published", "dream")
    DiffusionLanguageModel.from_pretrained(tmp_path / "published").save_pretrained(
        tmp_path / "base"
    )
    base = DiffusionLanguageModel.from_pretrained(tmp_path / "base")
    model = get_peft_model(base, LoraConfig(r=2, target_modules=TARGETS))
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, generator=torch.Generator().manual_seed(1))
    model.save_pretrained(str(tmp_path / "adapter"))
    adapter_config = json.loads(
        (tmp_path / "adapter" / "adapter_config.json").read_text()
    )
    assert adapter_config["base_model_name_or_path"] == str(tmp_path / "base")
    return tmp_path / "adapter"


def test_an_adapter_directory_is_left_to_transformers(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    loaded = DiffusionLanguageModel.from_pretrained(adapter)
    reference = PeftModel.from_pretrained(
        DiffusionLanguageModel.from_pretrained(tmp_path / "base"), adapter
    )
    assert loaded.checkpoint_origin is None
    tokens = port_case._tokens()
    t = torch.full((tokens.shape[0],), 0.5)
    with torch.no_grad():
        assert torch.equal(
            loaded(input_ids=tokens, timestep=t).logits,
            reference(input_ids=tokens, timestep=t).logits,
        )


def test_a_preset_for_an_adapter_directory_is_refused(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    with pytest.raises(TypeError, match="adapter"):
        DiffusionLanguageModel.from_pretrained(adapter, preset="dream")


def test_peft_keeps_the_origin_of_a_publisher_checkpoint(tmp_path: Path) -> None:
    port_case._write_published(tmp_path, "dream")
    model = DiffusionLanguageModel.from_pretrained(tmp_path)
    origin = model.checkpoint_origin
    assert origin is not None
    wrapped = get_peft_model(model, LoraConfig(r=2, target_modules=TARGETS))
    inner = wrapped.get_base_model()
    assert isinstance(inner, DiffusionLanguageModel)
    assert inner.checkpoint_origin is origin
