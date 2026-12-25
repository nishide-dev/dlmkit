"""MDLM's configuration under the publisher's names beside DLMKit's own.

``import dlmkit.models`` registers DLMKit's DDiT (``model_type``
``"dlmkit_ddit"``); ``register_plain_models()`` registers MDLM's class
(``"mdlm"``). In either order of the two registrations, each file is read
with its own classes. The orders are simulated in one process: both sides
are unregistered, then registered again.
"""

import subprocess
import sys
from pathlib import Path

import pytest
from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.ddit._plain_configuration import MDLMConfig
from dlmkit.models.ddit._plain_modeling import MDLM
from tests.plain.ddit_layouts import checks, files
from tests.support.auto_registry import call_registration, restored_auto_registry

PAIRS = ((DDiTConfig, DDiTModel), (MDLMConfig, MDLM))
ORDERS = {
    # The first is what ``import dlmkit.models`` does (it has run already).
    "import_then_plain": (dlmkit.models._register, register_plain_models),
    "plain_then_import": (register_plain_models, dlmkit.models._register),
}


@pytest.mark.parametrize("order", list(ORDERS))
def test_each_file_is_read_with_its_own_classes_in_either_order(
    tmp_path: Path, order: str
) -> None:
    _, network = files.write(tmp_path / "mdlm", "mdlm")
    network.save_pretrained(tmp_path / "dlmkit_ddit")
    with restored_auto_registry():
        for config, _ in PAIRS:
            CONFIG_MAPPING._extra_content.pop(config.model_type, None)
            AutoModel._model_mapping._extra_content.pop(config, None)
        for register in ORDERS[order]:
            call_registration(register)
        for config_class, model_class in PAIRS:
            directory = tmp_path / config_class.model_type
            config = AutoConfig.from_pretrained(directory)
            assert type(config) is config_class
            assert type(AutoModel.from_config(config)) is model_class
            model = checks.load(directory)
            assert type(model) is model_class
            checks.assert_same_predictions(
                model, network, files.VOCAB, time_conditioning=False
            )


def test_importing_dlmkit_registers_its_own_configuration_only() -> None:
    """A process that imports DLMKit, the publisher-named classes and their
    registry, without calling ``register_plain_models()``, has no ``mdlm``
    registration."""
    code = (
        "from transformers import AutoModel\n"
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
        "import dlmkit.models._plain_registry as registry\n"
        "import dlmkit.models\n"
        "from dlmkit.models.ddit._plain_configuration import MDLMConfig\n"
        "print('mdlm' in CONFIG_MAPPING, 'dlmkit_ddit' in CONFIG_MAPPING,\n"
        "      MDLMConfig in AutoModel._model_mapping)\n"
        "registry.register_plain_models()\n"
        "print('mdlm' in CONFIG_MAPPING, CONFIG_MAPPING['mdlm'] is MDLMConfig)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "True", "False", "True", "True"]
