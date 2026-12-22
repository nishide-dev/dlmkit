"""The isolation of transformers' Auto registrations in the tests.

Registering a configuration or a model class with ``AutoConfig`` and
``AutoModel`` changes process-wide tables, which every later test of the
same pytest-xdist worker would see. ``restored_auto_registry()`` restores
them when it exits, and the fixture ``plain_auto`` registers inside it for
one test. These tests use only classes made here and the classes that
``dlmkit.models`` registers when it is imported.
"""

import subprocess
import sys
from collections.abc import Callable, Iterator

import pytest
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig, PreTrainedModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models  # noqa: F401  (registers the current classes)
from tests.support.auto_registry import restored_auto_registry

MODEL_TYPE = "dlmkit_registry_isolation_probe"


def _classes() -> tuple[type[PreTrainedConfig], type[PreTrainedModel]]:
    """A new configuration and model class, made for one test."""

    class ProbeConfig(PreTrainedConfig):
        model_type = MODEL_TYPE

    class ProbeModel(PreTrainedModel):
        config_class = ProbeConfig

        def __init__(self, config: ProbeConfig) -> None:
            super().__init__(config)
            self.weight = nn.Parameter(nn.init.zeros_(nn.Linear(2, 2).weight))
            self.post_init()

    return ProbeConfig, ProbeModel


def _register(config: type[PreTrainedConfig], model: type[PreTrainedModel]) -> None:
    AutoConfig.register(MODEL_TYPE, config)
    AutoModel.register(config, model)


def _registered(config: type[PreTrainedConfig]) -> tuple[bool, bool]:
    """Whether the model type is in the configuration mapping, and whether
    the configuration class is in AutoModel's mapping."""
    return MODEL_TYPE in CONFIG_MAPPING, config in AutoModel._model_mapping


def test_a_registration_inside_is_gone_after_the_exit() -> None:
    config, model = _classes()
    assert _registered(config) == (False, False)
    with restored_auto_registry():
        _register(config, model)
        assert _registered(config) == (True, True)
        assert isinstance(AutoModel.from_config(config()), model)
    assert _registered(config) == (False, False)


def test_a_registration_inside_is_gone_after_an_exception() -> None:
    config, model = _classes()
    with pytest.raises(RuntimeError, match="inside"), restored_auto_registry():
        _register(config, model)
        raise RuntimeError("inside")
    assert _registered(config) == (False, False)


def test_the_registrations_made_before_are_kept() -> None:
    before_configs = dict(CONFIG_MAPPING._extra_content)
    before_models = dict(AutoModel._model_mapping._extra_content)
    assert "dlmkit_transformer" in before_configs
    with restored_auto_registry():
        _register(*_classes())
        del CONFIG_MAPPING._extra_content["dlmkit_transformer"]
    assert CONFIG_MAPPING._extra_content == before_configs
    assert AutoModel._model_mapping._extra_content == before_models


class _Probe:
    """The classes that one test registers through the fixture."""

    def __init__(self) -> None:
        self.config, self.model = _classes()


@pytest.fixture
def probe_checked_after_plain_auto() -> Iterator[_Probe]:
    """Set up before ``plain_auto`` when a test asks for it first, and so
    torn down after it: its teardown sees what ``plain_auto`` left."""
    probe = _Probe()
    yield probe
    assert _registered(probe.config) == (False, False)


def test_the_fixture_registers_for_the_test_only(
    probe_checked_after_plain_auto: _Probe,
    plain_auto: Callable[[Callable[[], None]], None],
) -> None:
    probe = probe_checked_after_plain_auto
    plain_auto(lambda: _register(probe.config, probe.model))
    assert _registered(probe.config) == (True, True)


def test_importing_dlmkit_models_adds_no_llada_model_type() -> None:
    """DLMKit's import registers its own ``dlmkit_*`` types only: the
    ``llada`` entry of the configuration mapping is the same before and after
    ``import dlmkit.models`` (whatever transformers itself provides)."""
    code = (
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
        "def entry():\n"
        "    return CONFIG_MAPPING['llada'] if 'llada' in CONFIG_MAPPING else None\n"
        "before = entry()\n"
        "import dlmkit.models\n"
        "print(entry() is before, 'dlmkit_llada' in CONFIG_MAPPING)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["True", "True"]
