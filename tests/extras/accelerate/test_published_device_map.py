"""A checkpoint in LLaDA's published layout read with ``device_map``: the option
reaches transformers, with parts offloaded to the disk."""

from pathlib import Path
from typing import Any, cast

import torch

from dlmkit.methods import llada_method
from dlmkit.models import LLaDAModelLM
from dlmkit.types import DiffusionState
from tests.support.published_layouts import MASK, write_published


def test_a_publisher_checkpoint_loads_with_a_device_map(tmp_path: Path) -> None:
    write_published(tmp_path / "published", "llada")
    whole = LLaDAModelLM.from_pretrained(tmp_path / "published")
    device_map = {
        "model.transformer.wte": "cpu",
        "model.transformer.blocks": "cpu",
        "model.transformer.ln_f": "cpu",
        "model.transformer.ff_out": "disk",
    }
    offloaded = LLaDAModelLM.from_pretrained(
        tmp_path / "published",
        device_map=device_map,
        offload_folder=str(tmp_path / "offload"),
    )
    assert cast(Any, offloaded).hf_device_map == device_map
    tokens = torch.randint(0, MASK, (2, 12), generator=torch.Generator().manual_seed(0))
    state = DiffusionState(x=tokens, t=torch.full((2,), 0.5))
    method = llada_method(mask_token_id=MASK)
    with torch.no_grad():
        actual, expected = (
            method.bind(model).predict(state).logits for model in (offloaded, whole)
        )
    assert actual is not None and expected is not None
    assert torch.equal(actual, expected)
