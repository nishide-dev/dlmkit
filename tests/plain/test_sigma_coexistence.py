"""The two Nemotron-Labs-Sigma configurations side by side.

``import dlmkit.models`` registers DLMKit's configuration (``model_type``
``"dlmkit_nemotron_sigma"``) and the one with the publisher's names
(``"nemotron_labs_sigma"``). Each configuration file is read with its own classes.
"""

from pathlib import Path

from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from dlmkit.models import NemotronSigmaConfig, NemotronSigmaModel
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from tests.models.ports.test_nemotron_sigma_published import (
    reference_network,
    write_published,
)

PAIRS = (
    (NemotronSigmaConfig, NemotronSigmaModel),
    (NemotronLabsSigmaConfig, NemotronLabsSigmaModel),
)


def test_each_file_is_read_with_its_own_classes(tmp_path: Path) -> None:
    write_published(tmp_path / "nemotron_labs_sigma")
    reference_network().save_pretrained(tmp_path / "dlmkit_nemotron_sigma")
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
