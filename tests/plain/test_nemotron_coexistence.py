"""The two Nemotron-Labs-Diffusion configurations side by side, and the other
registered models with them.

``import dlmkit.models`` registers the composed ports' configurations
(``model_type`` ``"dlmkit_nemotron_diffusion"`` and the others) and those with
the publishers' names. Every registered pair resolves to its own classes, and
each configuration file is read with them.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import (
    DreamModel,
    LLaDAModel,
    NemotronDiffusionModel,
)
from dlmkit.models.dream._plain_modeling import DreamModel as PublishedDreamModel
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from tests.models.ports.test_nemotron_diffusion import _network, _write_published
from tests.models.ports.test_ports import _write_published as _write_other


@pytest.fixture
def files(tmp_path: Path) -> Iterator[dict[str, tuple[Path, type[PreTrainedModel]]]]:
    """A checkpoint of each side, with the class that reads it: the published
    layouts of Nemotron-Labs-Diffusion, LLaDA and Dream, and saves of the composed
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
        "dream": (tmp_path / "dream", PublishedDreamModel),
        "composed_nemotron": (tmp_path / "composed_nemotron", NemotronDiffusionModel),
        "composed_llada": (tmp_path / "composed_llada", LLaDAModel),
        "composed_dream": (tmp_path / "composed_dream", DreamModel),
    }


def test_each_file_is_read_with_its_own_classes(
    files: dict[str, tuple[Path, type[PreTrainedModel]]],
) -> None:
    for config, model_class in dlmkit.models._MODELS:
        assert CONFIG_MAPPING[config.model_type] is config
        assert AutoModel._model_mapping[config] is model_class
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
