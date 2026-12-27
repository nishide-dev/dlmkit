"""The isolation of transformers' Auto registrations in the tests.

Registering a configuration or a model class with ``AutoConfig`` and
``AutoModel`` changes process-wide tables, which every later test of the
same pytest-xdist worker would see. ``restored_auto_registry()`` restores
them when it exits. These tests use only classes made here and the classes that
``dlmkit.models`` registers when it is imported.
"""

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
