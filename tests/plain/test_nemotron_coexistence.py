"""The two Nemotron-Labs-Diffusion configurations side by side, and the other
families of the registry with them.

``import dlmkit.models`` registers the composed ports' configurations
(``model_type`` ``"dlmkit_nemotron_diffusion"`` and the others);
``register_plain_models()`` registers those with the publishers' names. In
either order of the two registrations, every registered pair resolves to its
own classes, and each configuration file is read with them. The orders are
simulated in one process: both sides are unregistered, then registered again.
"""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import (
    DreamConfig,
    DreamModel,
    LLaDAConfig,
    LLaDAModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
)
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from tests.models.ports.test_nemotron_diffusion import _network, _write_published
from tests.models.ports.test_ports import _write_published as _write_other
from tests.support.auto_registry import restored_auto_registry

COMPOSED = (
    (DreamConfig, DreamModel),
    (LLaDAConfig, LLaDAModel),
    (NemotronDiffusionConfig, NemotronDiffusionModel),
)


def _unregister_all() -> None:
    """Remove both sides' registrations (inside the restored tables)."""
    for config, _ in (*COMPOSED, *PLAIN_MODELS):
        CONFIG_MAPPING._extra_content.pop(config.model_type, None)
        AutoModel._model_mapping._extra_content.pop(config, None)


def _register_at_import() -> None:
    # What ``import dlmkit.models`` does (it has run already in this process).
    dlmkit.models._register()


ORDERS = {
    "import_then_plain": (_register_at_import, register_plain_models),
    "plain_then_import": (register_plain_models, _register_at_import),
}


@pytest.fixture
def files(tmp_path: Path) -> Iterator[dict[str, tuple[Path, type[PreTrainedModel]]]]:
    """A checkpoint of each side, with the class that reads it: the published
    layouts of Nemotron-Labs-Diffusion and LLaDA, and saves of the composed
    ports' networks."""
    _write_published(tmp_path / "nemotron")
    _, llada = _write_other(tmp_path / "llada", "llada")
    _, dream = _write_other(tmp_path / "dream", "dream")
    _network().save_pretrained(tmp_path / "composed_nemotron")
    llada.save_pretrained(tmp_path / "composed_llada")
    dream.save_pretrained(tmp_path / "composed_dream")
    yield {
        "nemotron": (tmp_path / "nemotron", NemotronLabsDiffusionModel),
        "llada": (tmp_path / "llada", LLaDAModelLM),
        "composed_nemotron": (tmp_path / "composed_nemotron", NemotronDiffusionModel),
        "composed_llada": (tmp_path / "composed_llada", LLaDAModel),
        "composed_dream": (tmp_path / "composed_dream", DreamModel),
    }


@pytest.mark.parametrize("order", list(ORDERS))
def test_each_file_is_read_with_its_own_classes_in_either_order(
    files: dict[str, tuple[Path, type[PreTrainedModel]]], tmp_path: Path, order: str
) -> None:
    with restored_auto_registry():
        _unregister_all()
        for register in ORDERS[order]:
            register()
        for config, model_class in (*COMPOSED, *PLAIN_MODELS):
            assert CONFIG_MAPPING[config.model_type] is config
            assert AutoModel._model_mapping[config] is model_class
        # The published Dream file is read by whichever class the registry
        # holds for it.
        plain = {config.model_type: model for config, model in PLAIN_MODELS}
        model_type = json.loads((tmp_path / "dream/config.json").read_text())[
            "model_type"
        ]
        if model_type in plain:
            files["dream"] = (tmp_path / "dream", plain[model_type])
        for name, (directory, model_class) in files.items():
            config = AutoConfig.from_pretrained(directory)
            assert type(config) is model_class.config_class, name
            assert type(AutoModel.from_config(config)) is model_class, name
            model, info = AutoModel.from_pretrained(directory, output_loading_info=True)
            assert type(model) is model_class, name
            for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
                assert len(info[kind]) == 0, (name, kind, info[kind])
            assert len(info["error_msgs"]) == 0, name
            tokens = torch.randint(0, 60, (1, 4))
            with torch.no_grad():
                assert model(input_ids=tokens).logits.shape[:2] == (1, 4), name


def test_importing_dlmkit_registers_the_composed_configuration_only() -> None:
    """A process that imports DLMKit, the publisher-named classes and their
    registry, without calling ``register_plain_models()``, has no
    ``nemotron_labs_diffusion`` registration."""
    code = (
        "from transformers import AutoModel\n"
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
        "import dlmkit.models._plain_registry as registry\n"
        "import dlmkit.models\n"
        "from dlmkit.models.nemotron_diffusion._plain_configuration import (\n"
        "    NemotronLabsDiffusionConfig as Config)\n"
        "key = 'nemotron_labs_diffusion'\n"
        "print(key in CONFIG_MAPPING, 'dlmkit_nemotron_diffusion' in CONFIG_MAPPING,\n"
        "      Config in AutoModel._model_mapping)\n"
        "registry.register_plain_models()\n"
        "print(key in CONFIG_MAPPING, CONFIG_MAPPING[key] is Config)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "True", "False", "True", "True"]
