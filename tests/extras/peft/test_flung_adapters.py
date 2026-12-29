"""PEFT's LoRA on the publisher-named FLUNG network (``FlungModel``) bound
to ``flung_method``, for inference, at a tiny size with random weights on
the CPU: seeded random adapters change the predictions and the samples, which
are bit for bit the base model's while the adapters are disabled, and adapters
saved with ``PeftModel.save_pretrained`` read back to the same predictions.

Nothing is trained: the method's objective refuses the loss. The adapters are
on linear layers. One on the embedding table itself is refused by the
sampler (PEFT's layer is not an ``nn.Embedding``).
"""

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import Linear as LoraLinear
from torch import Tensor
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import flung_method
from dlmkit.models.flung.modeling_flung import FlungModel
from dlmkit.samplers import FLUNGBlockSampler, SamplerOutput
from dlmkit.types import DiffusionState, Prediction
from tests.baseline import inputs
from tests.models.ports import test_flung_generation as generation
from tests.models.ports.test_flung_published import write_published
from tests.support.comparisons import (
    assert_same,
    assert_same_prediction,
    assert_same_samples,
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
DTYPES = [torch.float32, torch.bfloat16]
WIDTH = 64


def _lora(targets: list[str]) -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets)


def adapted(
    directory: Path,
    dtype: torch.dtype = torch.float32,
    targets: list[str] = TARGETS,
) -> PeftModel:
    """The model read from a file in the published layout, with seeded random
    adapters, in eval mode."""
    write_published(directory, dtype)
    model = get_peft_model(FlungModel.from_pretrained(directory), _lora(targets))
    assert isinstance(model, PeftModel)
    generator = torch.Generator().manual_seed(8)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.copy_(0.1 * torch.randn(parameter.shape, generator=generator))
    return model.eval()


def _bound(model: Any) -> BoundMethod:
    return flung_method().bind(model)


def _states(model: Any) -> list[tuple[str, DiffusionState, int | None]]:
    """The calls of a run on a cache, then calls with one time per row."""
    with torch.no_grad():
        clean = model.representation.encode(inputs.tokens(2, 12, seed=30))
    rows = inputs.flung_row_states(2, 6, WIDTH, seed=32)
    return [
        *inputs.flung_states(clean, inputs.BLOCK, seed=31),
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
def test_the_adapters_change_the_predictions(
    dtype: torch.dtype, tmp_path: Path
) -> None:
    peft_model = adapted(tmp_path, dtype)
    layers = [n for n, m in peft_model.named_modules() if isinstance(m, LoraLinear)]
    assert len(layers) == 2 + 2 * 4  # two blocks
    bound = _bound(peft_model)
    assert isinstance(bound.network, FlungModel)
    assert bound.model is peft_model
    states = _states(bound)
    mine = _predictions(bound, states)
    base = _predictions(_bound(FlungModel.from_pretrained(tmp_path).eval()), states)
    for with_adapters, without in zip(mine, base, strict=True):
        assert not torch.equal(
            cast(Tensor, with_adapters.logits), cast(Tensor, without.logits)
        )
    with peft_model.disable_adapter():
        _assert_same(_predictions(bound, states), base)


@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "bfloat16"])
def test_the_adapters_change_the_samples(dtype: torch.dtype, tmp_path: Path) -> None:
    peft_model = adapted(tmp_path, dtype)
    case = generation.CASES["plain-weights-two-token-block"]

    def sample(model: BoundMethod) -> tuple[SamplerOutput, Tensor]:
        generator = torch.Generator().manual_seed(9)
        out = generation._sampler(case).sample_bound(
            model,
            prompt_ids=inputs.tokens(1, 5, seed=33),
            seq_len=5 + case.max_new_tokens,
            generator=generator,
        )
        return out, generator.get_state()

    bound = _bound(peft_model)
    mine = sample(bound)
    base = sample(_bound(FlungModel.from_pretrained(tmp_path).eval()))
    assert not torch.equal(mine[0].tokens, base[0].tokens)
    with peft_model.disable_adapter():
        assert_same_samples(sample(bound), base)


def test_the_adapted_model_generates_with_its_class_defaults(tmp_path: Path) -> None:
    """Without a method, the sampler and ``generate`` (which PEFT hands to the
    model inside) give the tokens of the method written; ``generate`` cuts them
    where the row ends."""
    peft_model = adapted(tmp_path)
    prompt = inputs.tokens(1, 5, seed=33)
    settings: dict[str, Any] = {"stable_stop": 0, "max_new_tokens": 12}
    settings |= {"eos_token_id": 3, "pad_token_id": 0}
    sampler = FLUNGBlockSampler(4, **settings)

    def sample(**given: Any) -> tuple[SamplerOutput, Tensor]:
        generator = torch.Generator().manual_seed(9)
        options: dict[str, Any] = {"prompt_ids": prompt, "seq_len": 17, **given}
        out = sampler.sample(peft_model, generator=generator, **options)
        return out, generator.get_state()

    assert_same_samples(sample(), sample(method=flung_method()))
    declared, _ = sample()
    assert declared.lengths is not None
    options: dict[str, Any] = {"steps": 4, **settings}
    options["generator"] = torch.Generator().manual_seed(9)
    generated = peft_model.generate(prompt, **options)
    assert_same(generated, declared.tokens[:, : int(declared.lengths[0])], "tokens")
    with peft_model.disable_adapter():
        options["generator"] = torch.Generator().manual_seed(9)
        assert not torch.equal(peft_model.generate(prompt, **options), generated)


def test_a_saved_adapter_reads_back_to_the_same_predictions(tmp_path: Path) -> None:
    peft_model = adapted(tmp_path / "published")
    peft_model.save_pretrained(str(tmp_path / "adapter"))
    base = FlungModel.from_pretrained(tmp_path / "published")
    again = PeftModel.from_pretrained(base, str(tmp_path / "adapter")).eval()
    before = {n: p for n, p in peft_model.named_parameters() if "lora_" in n}
    after = {n: p for n, p in again.named_parameters() if "lora_" in n}
    assert before.keys() == after.keys()
    for name, value in before.items():
        assert_same(after[name], value, name)
    states = _states(_bound(peft_model))
    _assert_same(
        _predictions(_bound(again), states), _predictions(_bound(peft_model), states)
    )


def test_the_loss_of_the_adapted_model_is_refused(tmp_path: Path) -> None:
    peft_model = adapted(tmp_path)
    calls: list[int] = []
    peft_model.get_base_model().register_forward_pre_hook(lambda *_: calls.append(1))
    with pytest.raises(ValueError, match="for inference only: its objective"):
        _bound(peft_model)(input_ids=inputs.tokens(2, 6, seed=50))
    assert calls == []


def test_an_adapter_on_the_table_is_refused_by_the_sampler(tmp_path: Path) -> None:
    peft_model = adapted(tmp_path, targets=["embed_table"])
    sampler = generation._sampler(generation.CASES["no-prompt"])
    with pytest.raises(IncompatibleComponentsError, match="without them"):
        sampler.check(_bound(peft_model))
