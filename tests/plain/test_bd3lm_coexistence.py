"""BD3-LM's class under the publisher's names beside DLMKit's own reading of
the same files.

``register_plain_models()`` registers ``bd3lm`` (and ``mdlm``) with
transformers' Auto classes; ``DiffusionLanguageModel.from_pretrained`` reads
the same ``config.json`` into the composed model with DLMKit's DDiT. In
either order of that registration and of what ``import dlmkit.models``
registers, each entry gives its own model, and the two hold the same method.
Every order of ``mdlm``, ``bd3lm`` and DLMKit's own is tested in
``test_ddit_body.py``.
"""

import subprocess
import sys
from pathlib import Path

import pytest
from transformers import AutoModel
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit._methods.presets import bd3lm_method, bd3lm_sampler
from dlmkit.models import DDiTModel, DiffusionLanguageModel
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models.ddit._plain_modeling import BD3LM, MDLM
from dlmkit.registry import to_config
from tests.plain.ddit_layouts import checks, files
from tests.support.auto_registry import call_registration, restored_auto_registry

ORDERS = {
    # The first is what ``import dlmkit.models`` does (it has run already).
    "import_then_plain": (dlmkit.models._register, register_plain_models),
    "plain_then_import": (register_plain_models, dlmkit.models._register),
}


@pytest.mark.parametrize("order", list(ORDERS))
def test_each_entry_reads_the_file_into_its_own_model(
    tmp_path: Path, order: str
) -> None:
    networks = {
        name: files.write(tmp_path / name, name)[1] for name in ("mdlm", "bd3lm")
    }
    with restored_auto_registry():
        CONFIG_MAPPING._extra_content.clear()
        AutoModel._model_mapping._extra_content.clear()
        for register in ORDERS[order]:
            call_registration(register)
        assert set(CONFIG_MAPPING._extra_content) >= {
            config.model_type for config, _ in PLAIN_MODELS
        }
        for name, expected in (("mdlm", MDLM), ("bd3lm", BD3LM)):
            model = checks.load(tmp_path / name)
            assert type(model) is expected
            checks.assert_same_predictions(
                model, networks[name], files.VOCAB, time_conditioning=False
            )
        composed = DiffusionLanguageModel.from_pretrained(tmp_path / "bd3lm")
    assert type(composed.network) is DDiTModel
    checks.assert_same_predictions(
        composed.network, networks["bd3lm"], files.VOCAB, time_conditioning=False
    )
    model = BD3LM.from_pretrained(tmp_path / "bd3lm")
    method = bd3lm_method(
        mask_token_id=files.VOCAB - 1,
        block_size=model.config.block_size,
        time_range=model.time_range(),
    )
    for name in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, name)) == to_config(getattr(composed, name))
    sampler = bd3lm_sampler(block_size=model.config.block_size)
    assert to_config(sampler) == composed.config.sampler


def test_importing_dlmkit_registers_no_bd3lm() -> None:
    code = (
        "from transformers.models.auto.configuration_auto import CONFIG_MAPPING\n"
        "import dlmkit.models._plain_registry as registry\n"
        "import dlmkit._methods.presets\n"
        "print('bd3lm' in CONFIG_MAPPING)\n"
        "registry.register_plain_models()\n"
        "print('bd3lm' in CONFIG_MAPPING)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "True"]
