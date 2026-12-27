"""PEFT's LoRA on the DDiT with the published names: the classes of MDLM, SEDD
and UDLM, and a trial class (``tests/support/ddit_layouts``) of the body without
the prefix.

The adapters target layers of the blocks and the token table, whose only
parameter is the raw ``embedding``. The reference is today's ``DDiTModel``
with the same weights and the same adapters.
"""

from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import AutoConfig, AutoModel

from dlmkit.models.ddit.configuration_published_ddit import SEDDConfig
from dlmkit.models.ddit.conversion_published_ddit import convert_sedd_checkpoint
from dlmkit.models.ddit.modeling_published_ddit import SEDD
from dlmkit.models.ddit.modeling_udlm_duo import UDLM, UDLMConfig
from tests.support import udlm_duo_checkpoint as udlm_duo
from tests.support.auto_registry import restored_auto_registry
from tests.support.bits import assert_same_bits
from tests.support.copies import on_copies
from tests.support.ddit_layouts import checks, files, sedd

LINEAR = ["attn_qkv", "attn_out"]
LAYOUTS = ["mdlm", "sedd_small", "sedd", "udlm"]
"""``sedd`` and ``udlm`` are the classes in use; ``sedd_small`` is the trial."""
PREFIXES = {"mdlm": "backbone.", "udlm": "backbone.", "sedd": "", "sedd_small": ""}
VOCAB = dict.fromkeys(LAYOUTS, files.VOCAB) | {"udlm": udlm_duo.VOCAB["udlm-lm1b"]}

MERGE_RTOL = 16 * torch.finfo(torch.float32).eps
"""An empirical threshold: the largest difference between the logits of the
merged and the adapted model, over the largest logit. The merged weight adds
the adapter's product before the layer, the adapted model after it, so the
two round differently. How far that travels is not derived: over 100 seeded
random adapters for each layout, at torch 2.15.0 on one CPU, the largest was
6.4 ``eps`` (UDLM; 5.4 for the others), and the adapters' own effect at least
530,000 ``eps``. No evidence for other models, inputs or kernels."""
EFFECT_FACTOR = 10
"""The adapters must change the base model's logits by more than this many
thresholds, so that the comparison after merging can see them."""


@pytest.fixture(autouse=True)
def registered() -> Iterator[None]:
    with restored_auto_registry():
        checks.register()
        for config, model in ((SEDDConfig, SEDD), (UDLMConfig, UDLM)):
            AutoConfig.register(config.model_type, config)
            AutoModel.register(config, model)
        yield


def _write(layout: str, directory: Path) -> tuple[dict[str, torch.Tensor], nn.Module]:
    """A checkpoint that ``checks.load`` reads (SEDD's after its conversion);
    its tensors and today's network with the same weights."""
    if layout == "udlm":
        return udlm_duo.write(directory, "udlm-lm1b")
    if layout == "sedd":
        tensors, network = sedd.write_small(directory / "downloaded")
        convert_sedd_checkpoint(directory / "downloaded").save_pretrained(directory)
        return tensors, network
    return files.write(directory, layout)


def _lora(targets: list[str]) -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets)


def _loss(model: nn.Module, call: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(**call).logits.square().mean()


def _adapted(layout: str, directory: Path):
    """The model and today's network with the same random adapters."""
    tensors, network = _write(layout, directory)
    model = checks.load(directory)
    adapted = get_peft_model(model, _lora([*LINEAR, "vocab_embed"])).eval()
    today = get_peft_model(network, _lora([*LINEAR, "embedding"])).eval()
    prefix = PREFIXES[layout]

    def renamed(name: str) -> str:
        name = name.removeprefix("base_model.model.")
        if name.startswith("embedding."):
            return f"base_model.model.{prefix}vocab_embed.{name.split('.', 1)[1]}"
        return f"base_model.model.{prefix}{name.removeprefix('backbone.')}"

    mine = dict(adapted.named_parameters())
    generator = torch.Generator().manual_seed(3)
    pairs = {}
    with torch.no_grad():
        for name, theirs in today.named_parameters():
            if "lora_" in name:
                theirs.normal_(0, 0.1, generator=generator)
                pairs[name] = mine[renamed(name)]
                pairs[name].copy_(theirs)
    trained = {name for name, p in adapted.named_parameters() if p.requires_grad}
    assert trained == {renamed(name) for name in pairs}
    assert any("vocab_embed.lora_embedding_A" in name for name in trained)
    return tensors, adapted, today, pairs


@pytest.mark.parametrize("layout", LAYOUTS)
def test_adapters_predict_and_train_as_on_todays_network(
    layout: str, tmp_path: Path
) -> None:
    _, adapted, today, pairs = _adapted(layout, tmp_path / "published")
    timed = layout != "mdlm"
    checks.assert_same_predictions(
        adapted, today, VOCAB[layout], time_conditioning=timed
    )
    call = next(iter(checks.inputs(VOCAB[layout], time_conditioning=timed)))
    theirs = dict(today.named_parameters())

    def step(model: nn.Module, given: dict[str, torch.Tensor]) -> torch.Tensor:
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=0.1
        )
        loss = _loss(model, given)
        loss.backward()
        optimizer.step()
        return loss.detach()

    actual, expected = on_copies(call, partial(step, adapted), partial(step, today))
    assert_same_bits(actual, expected, "loss")
    for name, parameter in pairs.items():
        assert parameter.grad.abs().max() > 0, name
        assert_same_bits(parameter.grad, theirs[name].grad, name)
        assert_same_bits(parameter.detach(), theirs[name].detach(), name)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_saved_adapters_reload_and_merge_under_the_published_names(
    layout: str, tmp_path: Path
) -> None:
    tensors, adapted, _, _ = _adapted(layout, tmp_path / "published")
    timed = layout != "mdlm"
    adapted.save_pretrained(str(tmp_path / "adapter"))
    base = checks.load(tmp_path / "published")
    again = PeftModel.from_pretrained(base, str(tmp_path / "adapter")).eval()
    checks.assert_same_predictions(
        again, adapted, VOCAB[layout], time_conditioning=timed
    )
    merged = again.merge_and_unload()
    state = merged.state_dict()
    assert sorted(state) == sorted(tensors)
    table = f"{PREFIXES[layout]}vocab_embed.embedding"
    assert not torch.equal(state[table], tensors[table])
    read = checks.assert_saves_as_published(merged, tmp_path / "merged", state)
    call = next(iter(checks.inputs(VOCAB[layout], time_conditioning=timed)))
    with torch.no_grad():
        actual, expected, without = on_copies(
            call,
            *(
                lambda given, model=model: model(**given).logits
                for model in (read, adapted, checks.load(tmp_path / "published"))
            ),
        )
    largest = expected.abs().max().item()
    threshold = MERGE_RTOL * largest
    difference = (actual - expected).abs().max().item()
    effect = (expected - without).abs().max().item()
    assert difference <= threshold, f"{difference} > {threshold}"
    assert effect > EFFECT_FACTOR * threshold, f"{effect}: the adapters do little"


def test_all_linear_leaves_out_the_output_projection(tmp_path: Path) -> None:
    files.write(tmp_path / "published", "mdlm")
    adapted = get_peft_model(
        checks.load(tmp_path / "published"),
        LoraConfig(r=2, target_modules="all-linear"),
    )
    names = {name for name, _ in adapted.named_parameters() if "lora_" in name}
    assert any("attn_qkv" in name for name in names)
    assert not any("output_layer.linear" in name for name in names)


def test_the_whole_table_can_be_trained_beside_the_adapters(
    tmp_path: Path, recwarn: pytest.WarningsRecorder
) -> None:
    files.write(tmp_path / "published", "mdlm")
    adapted = get_peft_model(
        checks.load(tmp_path / "published"),
        LoraConfig(r=2, target_modules=LINEAR, modules_to_save=["vocab_embed"]),
    ).eval()
    call = next(iter(checks.inputs(files.VOCAB, time_conditioning=False)))
    _loss(adapted, call).backward()
    (trained,) = (
        parameter
        for name, parameter in adapted.named_parameters()
        if name.endswith("vocab_embed.modules_to_save.default.embedding")
    )
    assert trained.grad is not None and trained.grad.abs().max() > 0
    with torch.no_grad():
        trained.mul_(1.5)
    adapted.save_pretrained(str(tmp_path / "adapter"))
    again = PeftModel.from_pretrained(
        checks.load(tmp_path / "published"), str(tmp_path / "adapter")
    ).eval()
    checks.assert_same_predictions(again, adapted, files.VOCAB, time_conditioning=False)
    assert not recwarn.list
