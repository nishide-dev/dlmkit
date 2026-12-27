"""What ``import dlmkit.models`` does when it registers its classes with
transformers' ``AutoConfig`` and ``AutoModel``.

Which classes it registers is pinned in ``tests/test_public_names.py``. Here:
a registration made elsewhere under the same ``model_type`` stops it with an
error that names both classes, before anything is registered; running it again
does not. The registration is run again inside
:func:`~tests.support.auto_registry.restored_auto_registry`, and in a fresh
interpreter where the import itself has to fail.
"""

import importlib
import subprocess
import sys
from collections.abc import Iterator

import pytest
from transformers import AutoConfig, AutoModel, PreTrainedConfig, PreTrainedModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from tests.support.auto_registry import restored_auto_registry

PAIRS = {config.model_type: (config, model) for config, model in dlmkit.models._MODELS}


def _tables() -> tuple[dict[str, type], dict[type, type]]:
    return (
        dict(CONFIG_MAPPING._extra_content),
        dict(AutoModel._model_mapping._extra_content),
    )


@pytest.fixture
def empty_tables() -> Iterator[None]:
    """The tables without what ``import dlmkit.models`` registered, for the
    test only."""
    with restored_auto_registry():
        CONFIG_MAPPING._extra_content.clear()
        AutoModel._model_mapping._extra_content.clear()
        yield


@pytest.mark.parametrize("model_type", sorted(PAIRS))
def test_a_configuration_registered_elsewhere_is_neither_replaced_nor_skipped(
    empty_tables: None, model_type: str
) -> None:
    class ThirdPartyConfig(PreTrainedConfig):
        pass

    ThirdPartyConfig.model_type = model_type
    AutoConfig.register(model_type, ThirdPartyConfig)
    before = _tables()
    with pytest.raises(ValueError) as raised:
        dlmkit.models._register()
    own = PAIRS[model_type][0]
    for named in (
        repr(model_type),
        f"{__name__}.{ThirdPartyConfig.__qualname__}",
        f"{own.__module__}.{own.__qualname__}",
    ):
        assert named in str(raised.value)
    assert _tables() == before


def test_a_configuration_of_transformers_itself_is_not_replaced(
    empty_tables: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BertConfig(PreTrainedConfig):
        model_type = "bert"

    monkeypatch.setattr(dlmkit.models, "_MODELS", ((BertConfig, PreTrainedModel),))
    with pytest.raises(ValueError, match=r"'bert'.*transformers\.models\.bert\."):
        dlmkit.models._register()
    assert _tables() == ({}, {})


def test_another_model_for_a_configuration_is_not_replaced(empty_tables: None) -> None:
    class ThirdPartyModel(LLaDAModelLM):
        pass

    AutoModel.register(LLaDAConfig, ThirdPartyModel)
    before = _tables()
    with pytest.raises(ValueError) as raised:
        dlmkit.models._register()
    for cls in (LLaDAConfig, ThirdPartyModel, LLaDAModelLM):
        assert f"{cls.__module__}.{cls.__qualname__}" in str(raised.value)
    assert _tables() == before


def test_registering_again_and_reloading_the_package_change_nothing() -> None:
    before = _tables()
    dlmkit.models._register()
    importlib.reload(dlmkit.models)
    assert _tables() == before


def test_another_class_of_the_same_name_is_not_taken_for_dlmkits(
    empty_tables: None,
) -> None:
    same_name = type(
        LLaDAConfig.__name__,
        (PreTrainedConfig,),
        {"model_type": "llada", "__module__": LLaDAConfig.__module__},
    )
    AutoConfig.register("llada", same_name)
    before = _tables()
    with pytest.raises(ValueError, match="'llada' is already registered"):
        dlmkit.models._register()
    assert _tables() == before


def test_the_import_fails_when_a_model_type_is_taken() -> None:
    """In a fresh interpreter, where another library came first: the import
    raises each time it is tried, and leaves the other registration alone."""
    code = (
        "from transformers import AutoConfig, AutoModel, PreTrainedConfig\n"
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
        "class OtherConfig(PreTrainedConfig):\n"
        "    model_type = 'llada'\n"
        "AutoConfig.register('llada', OtherConfig)\n"
        "for _ in range(2):\n"
        "    try:\n"
        "        import dlmkit.models\n"
        "    except ValueError as error:\n"
        "        print(error)\n"
        "assert CONFIG_MAPPING._extra_content == {'llada': OtherConfig}\n"
        "assert not AutoModel._model_mapping._extra_content\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == 2 and lines[0] == lines[1]
    assert "__main__.OtherConfig" in lines[0]
    assert "dlmkit.models.llada._plain_configuration.LLaDAConfig" in lines[0]
