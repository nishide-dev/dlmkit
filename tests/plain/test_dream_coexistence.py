"""The two Dream configurations side by side.

``import dlmkit.models`` registers the port's configuration (``model_type``
``"dlmkit_dream"``); ``register_plain_models()`` registers the one with the
publishers' ``model_type`` (``"Dream"``). Both configurations are named
``DreamConfig`` and both networks ``DreamModel``, and transformers looks some
registrations up by the class's name. In either order of the two
registrations, each configuration file is read with its own classes.
"""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import DreamConfig as PortedConfig
from dlmkit.models import DreamModel as PortedModel
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.dream._plain_configuration import DreamConfig
from dlmkit.models.dream._plain_modeling import DreamModel
from tests.models.ports.test_ports import _tokens, _write_published
from tests.support.auto_registry import restored_auto_registry
from tests.support.bits import assert_same_bits


def _unregister_both() -> None:
    """Remove both Dream registrations (inside the restored tables)."""
    for model_type in ("Dream", "dlmkit_dream"):
        CONFIG_MAPPING._extra_content.pop(model_type, None)
    for config in (DreamConfig, PortedConfig):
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
    """A file of each configuration with the same weights: the published
    layout, and a save of the port."""
    _, port = _write_published(tmp_path / "published", "dream")
    port.save_pretrained(tmp_path / "ported")
    yield {"published": tmp_path / "published", "ported": tmp_path / "ported"}


@pytest.mark.parametrize("order", list(ORDERS))
def test_each_file_is_read_with_its_own_classes_in_either_order(
    files: dict[str, Path], order: str
) -> None:
    with restored_auto_registry():
        _unregister_both()
        for register in ORDERS[order]:
            register()
        assert CONFIG_MAPPING["Dream"] is DreamConfig
        assert CONFIG_MAPPING["dlmkit_dream"] is PortedConfig
        assert DreamConfig.__name__ == PortedConfig.__name__
        assert DreamModel.__name__ == PortedModel.__name__
        assert DreamConfig is not PortedConfig

        published = AutoConfig.from_pretrained(files["published"])
        ported = AutoConfig.from_pretrained(files["ported"])
        assert type(published) is DreamConfig
        assert type(ported) is PortedConfig

        for config, model_class in ((published, DreamModel), (ported, PortedModel)):
            assert type(AutoModel.from_config(config)) is model_class
        logits = []
        for name, model_class in (("published", DreamModel), ("ported", PortedModel)):
            model, info = AutoModel.from_pretrained(
                files[name], dtype=torch.float32, output_loading_info=True
            )
            assert type(model) is model_class
            for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
                assert len(info[kind]) == 0, (name, kind, info[kind])
            assert len(info["error_msgs"]) == 0
            with torch.no_grad():
                logits.append(model.eval()(input_ids=_tokens()).logits)
        # Both are usable, and are the same network.
        assert_same_bits(logits[0], logits[1], "logits")


def test_each_class_saves_its_own_model_type_under_the_same_architecture(
    files: dict[str, Path], tmp_path: Path
) -> None:
    DreamModel.from_pretrained(files["published"]).save_pretrained(tmp_path / "again")
    plain = json.loads((tmp_path / "again" / "config.json").read_text())
    ported = json.loads((files["ported"] / "config.json").read_text())
    assert plain["architectures"] == ported["architectures"] == ["DreamModel"]
    assert (plain["model_type"], ported["model_type"]) == ("Dream", "dlmkit_dream")


def test_importing_dlmkit_registers_the_old_dream_only() -> None:
    """A process that imports DLMKit, the publisher-named classes and their
    registry, without calling ``register_plain_models()``, has no ``Dream``
    registration."""
    code = (
        "from transformers import AutoModel\n"
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
        "import dlmkit.models\n"
        "import dlmkit.models._plain_registry as registry\n"
        "from dlmkit.models.dream._plain_configuration import DreamConfig\n"
        "print('Dream' in CONFIG_MAPPING, 'dlmkit_dream' in CONFIG_MAPPING,\n"
        "      DreamConfig in AutoModel._model_mapping)\n"
        "registry.register_plain_models()\n"
        "print('Dream' in CONFIG_MAPPING, CONFIG_MAPPING['Dream'] is DreamConfig)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "True", "False", "True", "True"]
