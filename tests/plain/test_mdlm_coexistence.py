"""MDLM's configuration under the publisher's names beside DLMKit's own.

``import dlmkit.models`` registers DLMKit's DDiT (``model_type``
``"dlmkit_ddit"``) and MDLM's class (``"mdlm"``). Each file is read with its
own classes.
"""

from pathlib import Path

from transformers import AutoConfig, AutoModel

from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.models.ddit._plain_configuration import MDLMConfig
from dlmkit.models.ddit._plain_modeling import MDLM
from tests.plain.ddit_layouts import checks, files

PAIRS = ((DDiTConfig, DDiTModel), (MDLMConfig, MDLM))


def test_each_file_is_read_with_its_own_classes(tmp_path: Path) -> None:
    _, network = files.write(tmp_path / "mdlm", "mdlm")
    network.save_pretrained(tmp_path / "dlmkit_ddit")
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
