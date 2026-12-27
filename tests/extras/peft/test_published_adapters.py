"""An adapter directory given to ``from_pretrained`` of a publisher-named model
is left to transformers' own adapter loading."""

import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.methods import dream_method
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.types import DiffusionState
from tests.support.published_layouts import MASK, write_published


def test_an_adapter_directory_is_left_to_transformers(tmp_path: Path) -> None:
    write_published(tmp_path / "base", "dream", torch_dtype="float32")
    model = get_peft_model(
        DreamModel.from_pretrained(tmp_path / "base"),
        LoraConfig(r=2, target_modules=["q_proj", "v_proj"]),
    )
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, generator=torch.Generator().manual_seed(1))
    adapter = tmp_path / "adapter"
    model.save_pretrained(str(adapter))
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    assert adapter_config["base_model_name_or_path"] == str(tmp_path / "base")

    base = DreamModel.from_pretrained(tmp_path / "base")
    models = {
        "loaded": DreamModel.from_pretrained(adapter),
        "base": DreamModel.from_pretrained(tmp_path / "base"),
        "reference": PeftModel.from_pretrained(base, adapter),
    }
    assert isinstance(models["loaded"], DreamModel)
    tokens = torch.randint(0, MASK, (2, 12), generator=torch.Generator().manual_seed(0))
    state = DiffusionState(x=tokens, t=torch.full((2,), 0.5))
    method = dream_method(mask_token_id=MASK)
    with torch.no_grad():
        logits = {n: method.bind(m).predict(state).logits for n, m in models.items()}
    assert logits["loaded"] is not None and logits["reference"] is not None
    assert logits["base"] is not None
    assert torch.equal(logits["loaded"], logits["reference"])
    assert not torch.equal(logits["loaded"], logits["base"])
