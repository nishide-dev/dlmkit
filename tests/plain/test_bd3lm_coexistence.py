"""BD3-LM's class under the publisher's names beside DLMKit's own reading of
the same files.

``import dlmkit.models`` registers ``bd3lm`` (and ``mdlm``) with
transformers' Auto classes; ``DiffusionLanguageModel.from_pretrained`` reads
the same ``config.json`` into the composed model with DLMKit's DDiT. Each entry
gives its own model, and the two hold the same method.
"""

from pathlib import Path

from dlmkit.methods.presets import bd3lm_method, bd3lm_sampler
from dlmkit.models import DDiTModel, DiffusionLanguageModel
from dlmkit.models.ddit._plain_modeling import BD3LM, MDLM
from dlmkit.registry import to_config
from tests.plain.ddit_layouts import checks, files


def test_each_entry_reads_the_file_into_its_own_model(tmp_path: Path) -> None:
    networks = {
        name: files.write(tmp_path / name, name)[1] for name in ("mdlm", "bd3lm")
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
