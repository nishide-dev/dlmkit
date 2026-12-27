"""The two LLaDA configurations side by side.

``import dlmkit.models`` registers the configuration with transformers' Llama
names (``model_type`` ``"dlmkit_llada"``) and the one with the publishers'
names (``"llada"``). Both classes are named ``LLaDAConfig``, and transformers
looks some registrations up by the class's name. Each configuration file is
read with its own classes.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from dlmkit.models import LLaDAConfig as LlamaNamedConfig
from dlmkit.models import LLaDAModel
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from tests.models.ports.test_ports import _write_published


@pytest.fixture
def files(tmp_path: Path) -> Iterator[dict[str, Path]]:
    """A file of each configuration: the published layout, and a save of the
    network with Llama names."""
    _write_published(tmp_path / "published", "llada")
    torch.manual_seed(0)
    llama_named = LlamaNamedConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=64,
        mask_token_id=63,
        pad_token_id=0,
        eos_token_id=0,
        max_position_embeddings=32,
    )
    LLaDAModel(llama_named).save_pretrained(tmp_path / "llama_named")
    yield {"published": tmp_path / "published", "llama_named": tmp_path / "llama_named"}


def test_each_file_is_read_with_its_own_classes(files: dict[str, Path]) -> None:
    assert CONFIG_MAPPING["llada"] is LLaDAConfig
    assert CONFIG_MAPPING["dlmkit_llada"] is LlamaNamedConfig
    assert LLaDAConfig.__name__ == LlamaNamedConfig.__name__
    assert LLaDAConfig is not LlamaNamedConfig

    published = AutoConfig.from_pretrained(files["published"])
    llama_named = AutoConfig.from_pretrained(files["llama_named"])
    assert type(published) is LLaDAConfig
    assert type(llama_named) is LlamaNamedConfig

    for config, model_class in (
        (published, LLaDAModelLM),
        (llama_named, LLaDAModel),
    ):
        assert type(AutoModel.from_config(config)) is model_class
    for name, model_class in (
        ("published", LLaDAModelLM),
        ("llama_named", LLaDAModel),
    ):
        model, info = AutoModel.from_pretrained(files[name], output_loading_info=True)
        assert type(model) is model_class
        for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
            assert len(info[kind]) == 0, (name, kind, info[kind])
        assert len(info["error_msgs"]) == 0
