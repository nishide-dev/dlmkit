"""The samplers' preflight hook, ``check_canvas(model, canvas)``: it refuses
every canvas that ``sample`` refuses because of the canvas, without drawing a
random number or calling the model, for the samplers that own their loop and
for the generic loop (which asks its scheduler)."""

from typing import Any

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, llada_config, mdlm_config
from dlmkit.samplers import (
    ConfidenceUnmaskingSampler,
    GaussianAncestralSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    StepSampler,
)
from dlmkit.samplers.base import Canvas, make_canvas
from dlmkit.schedules import LinearTimeGrid

MASK = 63


class _Counted(DiffusionLanguageModel):
    """Counts its predictions."""

    calls = 0

    def predict(self, state: Any, **options: Any) -> Any:
        type(self).calls += 1
        return super().predict(state, **options)


def _llada() -> _Counted:
    torch.manual_seed(0)
    return _Counted(
        llada_config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=64,
            mask_token_id=MASK,
            pad_token_id=0,
            eos_token_id=0,
        )
    )


def _mdlm() -> _Counted:
    torch.manual_seed(0)
    return _Counted(
        mdlm_config(vocab_size=64, hidden_size=16, num_layers=1, num_heads=2)
    )


def _prefix(free: int, prompt: int = 2) -> Canvas:
    ids = torch.arange(1, prompt + 1).repeat(2, 1)
    return make_canvas(
        batch_size=None,
        seq_len=prompt + free,
        prompt_ids=ids,
        prompt_mask=None,
        device=torch.device("cpu"),
    )


def _unequal() -> Canvas:
    ids = torch.tensor([[1, 2, 0, 0], [1, 0, 0, 0]])
    return make_canvas(
        batch_size=None,
        seq_len=None,
        prompt_ids=ids,
        prompt_mask=ids != 0,
        device=torch.device("cpu"),
    )


def _refused(
    runner: Any, model: _Counted, canvas: Canvas, error: type[Exception], match: str
) -> None:
    _Counted.calls = 0
    state = torch.random.get_rng_state()
    with pytest.raises(error, match=match):
        runner.check_canvas(model, canvas)
    assert _Counted.calls == 0
    assert torch.equal(torch.random.get_rng_state(), state)


def test_llada_blocks_are_checked_before_sampling() -> None:
    model = _llada()
    sampler = LLaDASampler(4, block_length=4)
    sampler.check_canvas(model, _prefix(8))
    _refused(sampler, model, _prefix(6), ValueError, "block_length")
    _refused(
        LLaDASampler(3, block_length=4), model, _prefix(8), ValueError, "num_steps"
    )
    loop = StepSampler(sampler.scheduler(model))
    loop.check_canvas(model, _prefix(8))
    _refused(loop, model, _prefix(6), ValueError, "block_length")
    # The loop's own number of steps replaces the sampler's.
    _refused(
        StepSampler(sampler.scheduler(model), num_inference_steps=3),
        model,
        _prefix(8),
        ValueError,
        "num_steps",
    )


def test_unequal_free_positions_are_checked_before_sampling() -> None:
    model = _mdlm()
    for runner in (
        ConfidenceUnmaskingSampler(4),
        StepSampler(ConfidenceUnmaskingSampler(4).scheduler(model)),
        LLaDASampler(4),
    ):
        target = _llada() if isinstance(runner, LLaDASampler) else model
        _refused(runner, target, _unequal(), ValueError, "same number of free")
    # The ancestral sampler takes rows with different numbers of free positions.
    MaskedAncestralSampler(LinearTimeGrid(2)).check_canvas(model, _unequal())


def test_length_and_prompt_support_are_checked_before_sampling() -> None:
    model = _mdlm()
    model.network.config.max_position_embeddings = 4
    sampler = MaskedAncestralSampler(LinearTimeGrid(2))
    for runner in (sampler, StepSampler(sampler.scheduler(model))):
        _refused(runner, model, _prefix(4), ValueError, "max_position_embeddings")
    _refused(
        GaussianAncestralSampler(LinearTimeGrid(2)),
        model,
        _prefix(1),
        IncompatibleComponentsError,
        "does not take a prompt",
    )


def test_mask_token_padding_is_checked_before_sampling() -> None:
    model = _mdlm()
    ids = torch.tensor([[MASK, 1, 2], [3, 4, 5]])
    canvas = make_canvas(
        batch_size=None,
        seq_len=5,
        prompt_ids=ids,
        prompt_mask=None,
        device=torch.device("cpu"),
        attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
    )
    _refused(
        MaskedAncestralSampler(LinearTimeGrid(2)),
        model,
        canvas,
        ValueError,
        "padding holds the mask token",
    )
    # LLaDA tells fixed positions by position: such padding is accepted.
    LLaDASampler(3).check_canvas(_llada(), canvas)


def test_sample_refuses_through_the_same_check() -> None:
    class Refusing(MaskedAncestralSampler):
        def check_canvas(self, model: Any, canvas: Canvas) -> None:
            super().check_canvas(model, canvas)
            raise ValueError("refused by the subclass")

    model = _mdlm()
    _Counted.calls = 0
    with pytest.raises(ValueError, match="refused by the subclass"):
        Refusing(LinearTimeGrid(2)).sample(model, batch_size=1, seq_len=4)
    assert _Counted.calls == 0


def test_padding_needs_the_declared_capability() -> None:
    model = _mdlm()
    ids = torch.tensor([[1, 1, 2], [3, 4, 5]])
    canvas = make_canvas(
        batch_size=None,
        seq_len=5,
        prompt_ids=ids,
        prompt_mask=None,
        device=torch.device("cpu"),
        attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
    )

    class NoPadding(MaskedAncestralSampler):
        supports_padding = False

    assert MaskedAncestralSampler.supports_padding
    _refused(
        NoPadding(LinearTimeGrid(2)),
        model,
        canvas,
        IncompatibleComponentsError,
        "does not take padding",
    )
    scheduler = MaskedAncestralSampler(LinearTimeGrid(2)).scheduler(model)
    loop = StepSampler(scheduler)
    assert loop.supports_padding
    loop.check_canvas(model, canvas)
    scheduler.supports_padding = False  # a step form without padding support
    _refused(loop, model, canvas, IncompatibleComponentsError, "does not take padding")
