"""The two FLUNG configurations side by side.

``import dlmkit.models`` registers DLMKit's configuration (``model_type``
``"dlmkit_flung"``) and the one with the publisher's names
(``"flung"``). Each configuration file is read with its own classes.
"""

from pathlib import Path

from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from dlmkit.models import FLUNGConfig, FLUNGModel
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from tests.models.ports.test_flung_published import (
    reference_network,
    write_published,
)

PAIRS = ((FLUNGConfig, FLUNGModel), (FlungConfig, FlungModel))


def test_each_file_is_read_with_its_own_classes(tmp_path: Path) -> None:
    write_published(tmp_path / "flung")
    reference_network().save_pretrained(tmp_path / "dlmkit_flung")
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
