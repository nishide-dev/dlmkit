"""``DiffusionLanguageModel.generate``: a thin entry point that hands the
call to a sampler (the model's default one, or the one given), so that it
gives exactly what that sampler's ``sample`` gives; and adding it does not
make transformers treat the model as one of its generative models."""

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.models import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    bd3lm_config,
    mdlm_config,
)
from dlmkit.registry import to_config
from dlmkit.samplers import (
    ConfidenceUnmaskingSampler,
    GaussianAncestralSampler,
    MaskedAncestralSampler,
    SamplerOutput,
    StepSampler,
    default_sampler,
)
from dlmkit.schedules import LinearTimeGrid
from tests.support.golden_models import CASES


def _gaussian() -> DiffusionLanguageModelConfig:
    config = CASES["gaussian_transformer"]()
    config.sampler = to_config(GaussianAncestralSampler(LinearTimeGrid(6)))
    return config


def _mdlm() -> DiffusionLanguageModelConfig:
    config = mdlm_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
    )
    # The preset's sampler with fewer steps, to keep the test fast.
    config.sampler = to_config(
        MaskedAncestralSampler(LinearTimeGrid(6, t_end=1e-5), final_step="argmax")
    )
    return config


CONFIGS = {
    "masked": _mdlm,
    "block": lambda: bd3lm_config(
        block_size=4, vocab_size=16, hidden_size=16, num_layers=1, num_heads=2
    ),
    "gaussian": _gaussian,
    "elf": CASES["elf"],
}


def _model(name: str) -> DiffusionLanguageModel:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(CONFIGS[name]())
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    return model


def _seed() -> torch.Generator:
    return torch.Generator().manual_seed(11)


def _assert_same(first: SamplerOutput, second: SamplerOutput) -> None:
    assert torch.equal(first.tokens, second.tokens)
    assert first.nfe == second.nfe
    for name in ("final_state", "num_masked"):
        a, b = getattr(first, name), getattr(second, name)
        assert (a is None) == (b is None)
        if isinstance(a, Tensor):
            assert torch.equal(a, b)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_it_gives_the_default_samplers_output_bit_for_bit(name: str) -> None:
    model = _model(name)
    out = model.generate(batch_size=2, seq_len=8, generator=_seed())
    expected = default_sampler(model).sample(
        model, batch_size=2, seq_len=8, generator=_seed()
    )
    assert isinstance(out, SamplerOutput)
    _assert_same(out, expected)
    if name in ("gaussian", "elf"):
        assert out.final_state is not None


def test_it_passes_a_prompt_and_its_padding_to_the_sampler() -> None:
    model = _model("masked")
    prompt = torch.tensor([[5, 6, 7], [1, 8, 9]])
    padding = torch.tensor([[1, 1, 1], [0, 1, 1]])
    arguments: dict[str, Any] = {
        "prompt_ids": prompt,
        "attention_mask": padding,
        "seq_len": 8,
        "device": "cpu",
    }
    out = model.generate(**arguments, generator=_seed())
    expected = default_sampler(model).sample(model, **arguments, generator=_seed())
    _assert_same(out, expected)
    assert torch.equal(out.tokens[:, :3], prompt)

    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, ::2] = True
    canvas = torch.randint(0, 15, (2, 8), generator=torch.Generator().manual_seed(1))
    out = model.generate(prompt_ids=canvas, prompt_mask=mask, generator=_seed())
    expected = default_sampler(model).sample(
        model, prompt_ids=canvas, prompt_mask=mask, generator=_seed()
    )
    _assert_same(out, expected)


def test_a_prompted_block_model_gives_the_default_samplers_output() -> None:
    model = _model("block")
    prompt = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])
    out = model.generate(prompt_ids=prompt, seq_len=12, generator=_seed())
    expected = default_sampler(model).sample(
        model, prompt_ids=prompt, seq_len=12, generator=_seed()
    )
    _assert_same(out, expected)
    assert out.nfe == 8


@pytest.mark.parametrize("loop", [False, True])
def test_a_given_sampler_is_used_instead_of_the_default(loop: bool) -> None:
    model = _model("masked")
    sampler = ConfidenceUnmaskingSampler(4)
    used = StepSampler(sampler.scheduler(model)) if loop else sampler
    out = model.generate(sampler=used, batch_size=2, seq_len=8, generator=_seed())
    expected = used.sample(model, batch_size=2, seq_len=8, generator=_seed())
    _assert_same(out, expected)
    assert out.nfe == 4


class RecordingSampler:
    """A sampler written as any object with ``sample``: records the call and
    returns a sentinel."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.result = object()

    def sample(self, model: Any, **arguments: Any) -> Any:
        self.calls.append((model, arguments))
        return self.result


def test_every_argument_reaches_the_sampler_and_its_output_comes_back() -> None:
    model = _model("masked")
    sampler = RecordingSampler()
    arguments: dict[str, Any] = {
        "batch_size": 3,
        "seq_len": 7,
        "prompt_ids": torch.ones(3, 2, dtype=torch.long),
        "prompt_mask": torch.ones(3, 2, dtype=torch.bool),
        "attention_mask": torch.ones(3, 2, dtype=torch.long),
        "generator": torch.Generator().manual_seed(5),
        "device": torch.device("cpu"),
    }
    out = model.generate(sampler=sampler, **arguments)  # ty: ignore[invalid-argument-type] - any object with the sample call is taken
    assert out is sampler.result
    assert len(sampler.calls) == 1
    called_model, called = sampler.calls[0]
    assert called_model is model
    assert called.keys() == arguments.keys()
    for name, value in arguments.items():
        assert called[name] is value, name


@pytest.mark.parametrize(
    "sampler",
    [
        {"type": "masked_ancestral"},
        "masked_ancestral",
        type("NotCallable", (), {"sample": 1})(),
    ],
    ids=["configuration", "name", "sample-not-callable"],
)
def test_something_without_a_sample_call_is_refused_first(sampler: Any) -> None:
    config = _mdlm()
    # Without a default sampler too: the type is refused before anything else.
    config.sampler = None
    model = DiffusionLanguageModel(config).train()
    with pytest.raises(TypeError, match=r"sampler object.*Sampler\.from_config"):
        model.generate(sampler=sampler, batch_size=1, seq_len=4)
    assert all(module.training for module in model.modules())


def test_a_given_sampler_needs_no_default_sampler() -> None:
    config = _mdlm()
    config.sampler = None
    model = DiffusionLanguageModel(config)
    out = model.generate(sampler=ConfidenceUnmaskingSampler(2), batch_size=1, seq_len=4)
    assert out.tokens.shape == (1, 4)


def test_a_model_without_a_default_sampler_says_so() -> None:
    config = _mdlm()
    config.sampler = None
    model = DiffusionLanguageModel(config)
    with pytest.raises(ValueError, match="names no sampler"):
        model.generate(batch_size=1, seq_len=4)


def test_the_samplers_checks_and_mode_restoring_apply() -> None:
    model = _model("masked").train()
    with pytest.raises(ValueError, match="give batch_size and seq_len"):
        model.generate(batch_size=2)
    model.generate(batch_size=1, seq_len=4, generator=_seed())
    assert all(module.training for module in model.modules())


def test_transformers_generation_arguments_are_not_taken() -> None:
    model = _model("masked")
    with pytest.raises(TypeError, match="max_new_tokens"):
        model.generate(batch_size=1, seq_len=4, max_new_tokens=4)  # ty: ignore[unknown-argument] - a transformers argument on purpose
    with pytest.raises(TypeError):
        model.generate(torch.zeros(1, 4, dtype=torch.long))  # ty: ignore[too-many-positional-arguments] - the arguments are keyword-only


def test_transformers_does_not_treat_the_model_as_generative(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
        warnings.simplefilter("error")
        assert not DiffusionLanguageModel.can_generate()
        model = _model("masked")
    assert not caplog.records
    assert not hasattr(model, "generation_config")
    model.save_pretrained(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "config.json",
        "model.safetensors",
    ]
    saved = json.loads((tmp_path / "config.json").read_text())
    assert not any("generat" in key for key in saved)
