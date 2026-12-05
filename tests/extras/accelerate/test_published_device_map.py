"""A publisher's checkpoint read with ``device_map``: the option reaches
transformers, with parts offloaded to the disk."""

from pathlib import Path

import torch

from dlmkit.models import DiffusionLanguageModel
from tests.models.ports import test_ports as port_case


def test_a_publisher_checkpoint_loads_with_a_device_map(tmp_path: Path) -> None:
    port_case._write_published(tmp_path / "published", "llada")
    plain = DiffusionLanguageModel.from_pretrained(tmp_path / "published")
    device_map = {
        "network.model.embed_tokens": "cpu",
        "network.model.layers": "cpu",
        "network.model.norm": "cpu",
        "network.lm_head": "disk",
        "process": "cpu",
        "parameterization": "cpu",
        "objective": "cpu",
    }
    offloaded = DiffusionLanguageModel.from_pretrained(
        tmp_path / "published",
        device_map=device_map,
        offload_folder=str(tmp_path / "offload"),
    )
    assert offloaded.hf_device_map == device_map
    assert offloaded.checkpoint_origin == plain.checkpoint_origin
    tokens = port_case._tokens()
    t = torch.full((tokens.shape[0],), 0.5)
    with torch.no_grad():
        assert torch.equal(
            offloaded(input_ids=tokens, timestep=t).logits,
            plain(input_ids=tokens, timestep=t).logits,
        )
