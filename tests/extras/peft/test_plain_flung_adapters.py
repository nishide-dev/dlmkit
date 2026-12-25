"""PEFT's LoRA on the publisher-named FLUNG 8B network (``FlungModel``) bound
to ``flung_8b_method``, for inference, at a tiny size with random weights on
the CPU: with seeded random adapters, the predictions and the samples are bit
for bit those of the composed model of ``flung_8b_config`` with the same
adapters, and adapters saved with ``PeftModel.save_pretrained`` read back to
the same predictions.

Nothing is trained: the method's objective refuses the loss. The adapters are
on linear layers. One on the embedding table itself is refused by the
sampler, as on the composed model (PEFT's layer is not an ``nn.Embedding``).
"""

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import Linear as LoraLinear
from torch import Tensor
from transformers import DynamicCache

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import flung_8b_method
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.types import DiffusionState, Prediction
from tests.models.ports import test_flung_generation as generation
from tests.models.ports.test_flung_published import write_published
from tests.plain.baseline import cases
from tests.plain.test_flung_method import composed_name
from tests.plain.test_nemotron_method import (
    _assert_same_samples,
    assert_same,
    assert_same_prediction,
)

pytestmark = pytest.mark.filterwarnings("error")

TARGETS = [
    "self_cond_proj",
    "attn.qkv",
    "attn.proj",
    "mlp.0",
    "mlp.2",
    "output_head.proj",
]
COMPOSED_TARGETS = [
    "self_condition_proj",
    "qkv",
    "attention_out",
    "mlp_in",
    "mlp_out",
    "network.head",
]
"""The same layers under the composed model's names."""

PEFT_PREFIX = "base_model.model."
DTYPES = [torch.float32, torch.bfloat16]
WIDTH = 64


def _lora(targets: list[str]) -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets)


def _composed(peft_model: PeftModel) -> DiffusionLanguageModel:
    model = peft_model.get_base_model()
    assert isinstance(model, DiffusionLanguageModel)
    return model


def adapted(
    directory: Path,
    dtype: torch.dtype = torch.float32,
    targets: list[str] = TARGETS,
    composed_targets: list[str] = COMPOSED_TARGETS,
) -> tuple[PeftModel, PeftModel]:
    """The plain and the composed model read from one file in the published
    layout, with the same seeded random adapters, in eval mode."""
    write_published(directory, dtype)
    plain = get_peft_model(FlungModel.from_pretrained(directory), _lora(targets))
    composed = get_peft_model(
        DiffusionLanguageModel.from_pretrained(directory), _lora(composed_targets)
    )
    assert isinstance(plain, PeftModel) and isinstance(composed, PeftModel)
    theirs = {n: p for n, p in composed.named_parameters() if "lora_" in n}
    generator = torch.Generator().manual_seed(8)
    copied = set()
    with torch.no_grad():
        for name, parameter in plain.named_parameters():
            if "lora_" not in name:
                continue
            # A name of an adapter, renamed as the weight of its layer is.
            layer, _, rest = name.removeprefix(PEFT_PREFIX).partition(".lora_")
            other = composed_name(f"{layer}.weight").removesuffix(".weight")
            target = f"{PEFT_PREFIX}{other}.lora_{rest}"
            parameter.copy_(0.1 * torch.randn(parameter.shape, generator=generator))
            theirs[target].copy_(parameter)
            copied.add(target)
    assert copied == set(theirs)
    return plain.eval(), composed.eval()


def _bound(model: Any) -> BoundMethod:
    return flung_8b_method().bind(model)


def _states(model: Any) -> list[tuple[str, DiffusionState, int | None]]:
    """The calls of a run on a cache, then calls with one time per row."""
    with torch.no_grad():
        clean = model.representation.encode(cases.tokens(2, 12, seed=30))
    rows = cases.flung_row_states(2, 6, WIDTH, seed=32)
    return [
        *cases.flung_states(clean, cases.BLOCK, seed=31),
        *((name, state, 0) for name, state in rows.items()),
    ]


def _predictions(
    model: Any, states: list[tuple[str, DiffusionState, int | None]]
) -> list[Prediction]:
    cache = DynamicCache()
    predictions = []
    with torch.no_grad():
        for _, state, keep in states:
            predictions.append(model.predict(state))
            if keep != 0:
                predictions.append(model.predict(state, cache=cache, commit_until=keep))
    return predictions


def _assert_same(actual: list[Prediction], expected: list[Prediction]) -> None:
    for mine, theirs in zip(actual, expected, strict=True):
        assert_same_prediction(mine, theirs)


@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "bfloat16"])
def test_the_adapted_model_predicts_as_the_adapted_composed_model(
    dtype: torch.dtype, tmp_path: Path
) -> None:
    plain, composed = adapted(tmp_path, dtype)
    layers = [n for n, m in plain.named_modules() if isinstance(m, LoraLinear)]
    assert len(layers) == 2 + 2 * 4  # two blocks
    bound = _bound(plain)
    assert isinstance(bound.network, FlungModel)
    assert bound.model is plain
    states = _states(bound)
    mine = _predictions(bound, states)
    _assert_same(mine, _predictions(_composed(composed), states))
    base = _predictions(_bound(FlungModel.from_pretrained(tmp_path).eval()), states)
    for with_adapters, without in zip(mine, base, strict=True):
        assert not torch.equal(
            cast(Tensor, with_adapters.logits), cast(Tensor, without.logits)
        )
    with plain.disable_adapter():
        _assert_same(_predictions(bound, states), base)


@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "bfloat16"])
def test_the_adapted_model_samples_as_the_adapted_composed_model(
    dtype: torch.dtype, tmp_path: Path
) -> None:
    plain, composed = adapted(tmp_path, dtype)
    case = generation.CASES["plain-weights-two-token-block"]
    outputs = []
    for model in (_bound(plain), _composed(composed)):
        generator = torch.Generator().manual_seed(9)
        out = generation._sampler(case).sample(
            cast(Any, model),
            prompt_ids=cases.tokens(1, 5, seed=33),
            seq_len=5 + case.max_new_tokens,
            generator=generator,
        )
        outputs.append((out, generator.get_state()))
    _assert_same_samples(*outputs)


def test_a_saved_adapter_reads_back_to_the_same_predictions(tmp_path: Path) -> None:
    plain, _ = adapted(tmp_path / "published")
    plain.save_pretrained(str(tmp_path / "adapter"))
    base = FlungModel.from_pretrained(tmp_path / "published")
    again = PeftModel.from_pretrained(base, str(tmp_path / "adapter")).eval()
    before = {n: p for n, p in plain.named_parameters() if "lora_" in n}
    after = {n: p for n, p in again.named_parameters() if "lora_" in n}
    assert before.keys() == after.keys()
    for name, value in before.items():
        assert_same(after[name], value, name)
    states = _states(_bound(plain))
    _assert_same(
        _predictions(_bound(again), states), _predictions(_bound(plain), states)
    )


def test_the_loss_of_the_adapted_model_is_refused(tmp_path: Path) -> None:
    plain, _ = adapted(tmp_path)
    calls: list[int] = []
    plain.get_base_model().register_forward_pre_hook(lambda *_: calls.append(1))
    with pytest.raises(ValueError, match="for inference only: its objective"):
        _bound(plain)(input_ids=cases.tokens(2, 6, seed=50))
    assert calls == []


def test_an_adapter_on_the_table_is_refused_by_the_sampler_alike(
    tmp_path: Path,
) -> None:
    plain, composed = adapted(
        tmp_path, targets=["embed_table"], composed_targets=["representation.embedding"]
    )
    sampler = generation._sampler(generation.CASES["no-prompt"])
    for model in (_bound(plain), _composed(composed)):
        with pytest.raises(IncompatibleComponentsError, match="without them"):
            sampler.check(cast(Any, model))
