"""The two LLaDA configurations side by side.

``import dlmkit.models`` registers the configuration with transformers' Llama
names (``model_type`` ``"dlmkit_llada"``); ``register_plain_models()``
registers the one with the publishers' names (``"llada"``). Both classes are
named ``LLaDAConfig``, and transformers looks some registrations up by the
class's name. In either order of the two registrations, each configuration
file is read with its own classes.
"""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import LLaDAConfig as LlamaNamedConfig
from dlmkit.models import LLaDAModel
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from tests.models.ports.test_ports import _write_published
from tests.support.auto_registry import restored_auto_registry


def _unregister_both() -> None:
    """Remove both LLaDA registrations (inside the restored tables)."""
    for model_type in ("llada", "dlmkit_llada"):
        CONFIG_MAPPING._extra_content.pop(model_type, None)
    for config in (LLaDAConfig, LlamaNamedConfig):
        AutoModel._model_mapping._extra_content.pop(config, None)


def _register_at_import() -> None:
    # What ``import dlmkit.models`` does (it has run already in this process).
    dlmkit.models._register()


ORDERS = {
    "import_then_plain": (_register_at_import, register_plain_models),
    "plain_then_import": (register_plain_models, _register_at_import),
}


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


@pytest.mark.parametrize("order", list(ORDERS))
def test_each_file_is_read_with_its_own_classes_in_either_order(
    files: dict[str, Path], order: str
) -> None:
    with restored_auto_registry():
        _unregister_both()
        for register in ORDERS[order]:
            register()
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
            model, info = AutoModel.from_pretrained(
                files[name], output_loading_info=True
            )
            assert type(model) is model_class
            for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
                assert len(info[kind]) == 0, (name, kind, info[kind])
            assert len(info["error_msgs"]) == 0


def test_importing_dlmkit_registers_the_old_llada_only() -> None:
    """A process that imports DLMKit, the publisher-named classes and their
    registry, without calling ``register_plain_models()``, has no ``llada``
    registration."""
    code = (
        "from transformers import AutoModel\n"
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
        "import dlmkit.models\n"
        "import dlmkit.models._plain_registry as registry\n"
        "from dlmkit.models.llada._plain_configuration import LLaDAConfig\n"
        "print('llada' in CONFIG_MAPPING, 'dlmkit_llada' in CONFIG_MAPPING,\n"
        "      LLaDAConfig in AutoModel._model_mapping)\n"
        "registry.register_plain_models()\n"
        "print('llada' in CONFIG_MAPPING, CONFIG_MAPPING['llada'] is LLaDAConfig)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "True", "False", "True", "True"]
