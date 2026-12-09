"""Padding of a batch of prompts (``attention_mask``) for the samplers of
absorbing diffusion: padding is fixed, not generated, not counted among the
positions to generate and not attended to; a mask without padding changes
nothing; the arguments are checked."""

from typing import Any

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.samplers import (
    ConfidenceUnmaskingSampler,
    GaussianAncestralSampler,
    InterpolatingAncestralSampler,
    MaskedAncestralSampler,
    StepSampler,
)
from dlmkit.samplers.steps import StepOutput
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState

VOCAB = 32
MASK = VOCAB - 1
PROMPT = torch.tensor([[4, 5, 6], [0, 7, 8], [0, 0, 9]])
VALID = torch.tensor([[1, 1, 1], [0, 1, 1], [0, 0, 1]])
SEQ_LEN = 8


def _model() -> DiffusionLanguageModel:
    torch.manual_seed(0)
    return DiffusionLanguageModel(
        mdlm_config(vocab_size=VOCAB, hidden_size=32, num_layers=2, num_heads=2)
    ).eval()


SAMPLERS = {
    "ancestral": lambda: MaskedAncestralSampler(LinearTimeGrid(6)),
    "ancestral_argmax": lambda: MaskedAncestralSampler(
        LinearTimeGrid(6, t_end=0.01), final_step="argmax"
    ),
    "confidence": lambda: ConfidenceUnmaskingSampler(3),
    "interpolating": lambda: InterpolatingAncestralSampler(
        LinearTimeGrid(6, t_end=0.0)
    ),
}


def _recording(model: DiffusionLanguageModel) -> list[DiffusionState]:
    states: list[DiffusionState] = []
    predict = model.predict

    def recording(state: DiffusionState, **options: Any) -> Any:
        states.append(state)
        return predict(state, **options)

    model.predict = recording
    return states


def _run(runner: Any, model: Any, **options: Any) -> Any:
    arguments: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": SEQ_LEN, **options}
    return runner.sample(model, generator=torch.Generator().manual_seed(0), **arguments)


@pytest.mark.parametrize("label", list(SAMPLERS))
@pytest.mark.parametrize("form", ["loop", "steps"])
def test_a_mask_without_padding_changes_nothing(label: str, form: str) -> None:
    model, sampler = _model(), SAMPLERS[label]()

    def runner() -> Any:
        return sampler if form == "loop" else StepSampler(sampler.scheduler(model))

    states = _recording(model)
    plain = _run(runner(), model)
    count = len(states)
    masked = _run(runner(), model, attention_mask=torch.ones_like(PROMPT))
    assert torch.equal(plain.tokens, masked.tokens) and plain.nfe == masked.nfe
    assert all(state.attention_mask is None for state in states[count:])


@pytest.mark.parametrize("label", list(SAMPLERS))
@pytest.mark.parametrize("form", ["loop", "steps"])
def test_padding_is_fixed_and_not_attended(label: str, form: str) -> None:
    model, sampler = _model(), SAMPLERS[label]()
    runner = sampler if form == "loop" else StepSampler(sampler.scheduler(model))
    states = _recording(model)
    out = _run(runner, model, attention_mask=VALID)
    assert torch.equal(out.tokens[:, :3], PROMPT)
    assert not bool((out.tokens == MASK).any())
    valid = torch.cat([VALID.bool(), torch.ones(3, SEQ_LEN - 3, dtype=torch.bool)], 1)
    for state in states:
        assert state.attention_mask is not None
        assert torch.equal(state.attention_mask, valid)
        assert torch.equal(state.x[:, :3], PROMPT)


def test_padding_is_not_counted_among_the_positions_to_generate() -> None:
    # A full canvas: rows with padding and prompts of different lengths, the
    # same number of positions to generate in every row.
    model = _model()
    prompt_mask = torch.tensor(
        [[True, True, False, False, False], [False, True, False, False, False]]
    )
    ids = torch.tensor([[4, 5, 0, 0, 0], [0, 6, 0, 0, 0]])
    valid = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]])
    out = ConfidenceUnmaskingSampler(3).sample(
        model,
        prompt_ids=ids,
        prompt_mask=prompt_mask,
        attention_mask=valid,
        generator=torch.Generator().manual_seed(0),
    )
    assert out.nfe == 3
    assert out.tokens[1, 0] == 0 and out.tokens[1, 1] == 6


class _UserScheduler:
    """A scheduler of the protocol whose ``model_state`` takes no mask."""

    supports_prompt = True

    def __init__(self) -> None:
        self.timesteps = torch.empty(0)

    def set_timesteps(
        self, num_inference_steps: Any = None, device: Any = None
    ) -> None:
        self.timesteps = torch.tensor([1.0, 0.5])

    def model_state(
        self, sample: torch.Tensor, timestep: torch.Tensor, *, generator: Any = None
    ) -> DiffusionState:
        return DiffusionState(x=sample, t=timestep.expand(sample.shape[0]))

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
        *,
        generator: Any = None,
        return_dict: bool = True,
    ) -> Any:
        return StepOutput(prev_sample=sample.masked_fill(sample == MASK, 1))


def test_the_generic_loop_sets_the_mask_on_a_user_schedulers_state() -> None:
    model = _model()
    states = _recording(model)
    _run(StepSampler(_UserScheduler()), model, attention_mask=VALID)
    assert len(states) == 2
    for state in states:
        assert state.attention_mask is not None
        assert torch.equal(state.attention_mask[:, :3], VALID.bool())


def test_the_arguments_are_checked() -> None:
    model = _model()
    sampler = SAMPLERS["ancestral"]()
    with pytest.raises(ValueError, match="needs prompt_ids"):
        sampler.sample(model, batch_size=3, seq_len=4, attention_mask=VALID)
    with pytest.raises(ValueError, match="shape"):
        _run(sampler, model, attention_mask=VALID[:, :2])
    with pytest.raises(TypeError, match="bool or integer"):
        _run(sampler, model, attention_mask=VALID.float())
    with pytest.raises(ValueError, match="every position"):
        _run(
            sampler,
            model,
            prompt_mask=torch.zeros(3, 3, dtype=torch.bool),
            seq_len=None,
            attention_mask=torch.zeros(3, 3, dtype=torch.long),
        )


def test_samplers_without_prompts_refuse_padding() -> None:
    model = _model()
    with pytest.raises(IncompatibleComponentsError):
        GaussianAncestralSampler(LinearTimeGrid(4)).sample(
            model, prompt_ids=PROMPT, seq_len=SEQ_LEN, attention_mask=VALID
        )


def test_samplers_that_find_masks_by_token_refuse_mask_padding() -> None:
    # Padding holding the mask token's id would be generated by the samplers
    # that find the positions to generate by the mask token.
    model = _model()
    padded = PROMPT.masked_fill(VALID == 0, MASK)
    for label in SAMPLERS:
        with pytest.raises(ValueError, match="padding holds the mask token"):
            _run(SAMPLERS[label](), model, prompt_ids=padded, attention_mask=VALID)


class _DoublingScheduler(_UserScheduler):
    """A user scheduler whose ``model_state`` doubles the batch without
    taking the padding mask."""

    def model_state(
        self, sample: torch.Tensor, timestep: torch.Tensor, *, generator: Any = None
    ) -> DiffusionState:
        doubled = torch.cat([sample, sample])
        return DiffusionState(x=doubled, t=timestep.expand(doubled.shape[0]))


def test_the_generic_loop_refuses_a_mask_that_does_not_fit_the_state() -> None:
    with pytest.raises(ValueError, match="must take an attention_mask"):
        _run(StepSampler(_DoublingScheduler()), _model(), attention_mask=VALID)


def test_the_generic_loop_exposes_its_schedulers_declarations() -> None:
    from dlmkit.models import DiffusionLanguageModel, llada_config
    from dlmkit.samplers import LLaDASampler

    model = DiffusionLanguageModel(
        llada_config(
            vocab_size=VOCAB,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            mask_token_id=MASK,
            pad_token_id=0,
            eos_token_id=0,
        )
    )
    loop = StepSampler(LLaDASampler(4).scheduler(model))
    assert loop.supports_prompt and loop.fixed_by_position
    assert not StepSampler(_UserScheduler()).fixed_by_position
