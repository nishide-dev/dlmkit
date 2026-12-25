"""The two Nemotron-Labs-Sigma configurations side by side.

``import dlmkit.models`` registers DLMKit's configuration (``model_type``
``"dlmkit_nemotron_sigma"``); ``register_plain_models()`` registers the one
with the publisher's names (``"nemotron_labs_sigma"``). In either order of the
two registrations, each configuration file is read with its own classes. The
orders are simulated in one process: both sides are unregistered, then
registered again.
"""

import subprocess
import sys
from pathlib import Path

import pytest
from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import NemotronSigmaConfig, NemotronSigmaModel
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from tests.models.ports.test_nemotron_sigma_published import (
    reference_network,
    write_published,
)
from tests.support.auto_registry import restored_auto_registry

PAIRS = (
    (NemotronSigmaConfig, NemotronSigmaModel),
    (NemotronLabsSigmaConfig, NemotronLabsSigmaModel),
)


def _register_at_import() -> None:
    # What ``import dlmkit.models`` does (it has run already in this process).
    dlmkit.models._register()


ORDERS = {
    "import_then_plain": (_register_at_import, register_plain_models),
    "plain_then_import": (register_plain_models, _register_at_import),
}


@pytest.mark.parametrize("order", list(ORDERS))
def test_each_file_is_read_with_its_own_classes_in_either_order(
    tmp_path: Path, order: str
) -> None:
    write_published(tmp_path / "nemotron_labs_sigma")
    reference_network().save_pretrained(tmp_path / "dlmkit_nemotron_sigma")
    with restored_auto_registry():
        for config, _ in PAIRS:
            CONFIG_MAPPING._extra_content.pop(config.model_type, None)
            AutoModel._model_mapping._extra_content.pop(config, None)
        for register in ORDERS[order]:
            register()
        for config_class, model_class in PAIRS:
            assert CONFIG_MAPPING[config_class.model_type] is config_class
            directory = tmp_path / config_class.model_type
            config = AutoConfig.from_pretrained(directory)
            assert type(config) is config_class
            assert type(AutoModel.from_config(config)) is model_class
            model, info = AutoModel.from_pretrained(directory, output_loading_info=True)
            assert type(model) is model_class
            for kind, keys in info.items():
                assert len(keys) == 0, (kind, keys)


def test_importing_dlmkit_registers_the_composed_configuration_only() -> None:
    """A process that imports DLMKit, the publisher-named classes and their
    registry, without calling ``register_plain_models()``, has no
    ``nemotron_labs_sigma`` registration."""
    code = (
        "from transformers import AutoModel\n"
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
        "import dlmkit.models._plain_registry as registry\n"
        "import dlmkit.models\n"
        "from dlmkit.models.nemotron_sigma._plain_configuration import (\n"
        "    NemotronLabsSigmaConfig as Config)\n"
        "name = 'nemotron_labs_sigma'\n"
        "print(name in CONFIG_MAPPING, 'dlmkit_nemotron_sigma' in CONFIG_MAPPING,\n"
        "      Config in AutoModel._model_mapping)\n"
        "registry.register_plain_models()\n"
        "print(name in CONFIG_MAPPING, CONFIG_MAPPING[name] is Config)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "True", "False", "True", "True"]
