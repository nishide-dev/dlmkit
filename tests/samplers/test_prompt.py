"""Prompt conditioning of the samplers of absorbing diffusion: the prompt's
positions are fixed, the model sees them as clean context at every call, and
with exact predictions the free positions follow the conditional distribution
given the prompt. A prompt is rejected where it cannot be kept."""

import itertools
from typing import Any, cast

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.samplers import (
    ConfidenceUnmaskingSampler,
    InterpolatingAncestralSampler,
    MaskedAncestralSampler,
    Sampler,
    StepSampler,
)
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from tests.support.golden_methods import golden_method
from tests.support.golden_samplers import SAMPLERS, recording_predict

MASK = 2
LENGTH = 3
# A correlated distribution over {0, 1}^3 (no factorization over positions).
OUTCOMES = list(itertools.product((0, 1), repeat=LENGTH))
WEIGHTS = torch.tensor(
    [0.30, 0.02, 0.05, 0.13, 0.04, 0.16, 0.10, 0.20], dtype=torch.float64
)


class OracleModel:
    """Predicts, at each masked position, the exact conditional distribution of
    its clean token given the positions that are not masked (the prediction
    of a perfectly trained masked diffusion model)."""

    def __init__(self) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
        self.representation = None
        self.parameterization = SUBSParameterization()

    def predict(self, state: DiffusionState) -> Prediction:
        x = state.x
        outcomes = torch.tensor(OUTCOMES)  # [8, L]
        visible = x != MASK  # [B, L]
        agree = (outcomes[None] == x[:, None]) | ~visible[:, None]  # [B, 8, L]
        weights = WEIGHTS[None] * agree.all(-1)  # [B, 8]
        weights = weights / weights.sum(-1, keepdim=True)
        probs = torch.zeros(x.shape[0], LENGTH, 3, dtype=torch.float64)
        for token in (0, 1):
            probs[..., token] = (weights[:, :, None] * (outcomes[None] == token)).sum(1)
        return Prediction(log_probs=probs.log().float())


def _conditional(first: int) -> dict[tuple[int, ...], float]:
    total = sum(
        float(w) for o, w in zip(OUTCOMES, WEIGHTS, strict=True) if o[0] == first
    )
    return {
        o: float(w) / total
        for o, w in zip(OUTCOMES, WEIGHTS, strict=True)
        if o[0] == first
    }


EXACT = {
    # One position per step: exact (an any-order autoregressive sampler).
    "confidence": lambda: ConfidenceUnmaskingSampler(LENGTH),
    # Many steps: two reveals in one step are rare.
    "ancestral": lambda: MaskedAncestralSampler(LinearTimeGrid(256)),
    "interpolating": lambda: InterpolatingAncestralSampler(
        LinearTimeGrid(256, t_end=0.0)
    ),
}


@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("label", list(EXACT))
def test_free_positions_follow_the_conditional_given_the_prompt(
    label: str, form: str
) -> None:
    model = OracleModel()
    sampler = EXACT[label]()
    sample = (
        sampler.sample_bound
        if form == "loop"
        else StepSampler(sampler.scheduler_bound(model)).sample_bound
    )
    n = 4000
    out = sample(
        model,
        prompt_ids=torch.ones(n, 1, dtype=torch.long),
        seq_len=LENGTH,
        generator=torch.Generator().manual_seed(0),
    )
    tokens = out.tokens
    assert bool((tokens[:, 0] == 1).all())
    expected = _conditional(1)
    for outcome, p in expected.items():
        frequency = float((tokens == torch.tensor(outcome)).all(-1).double().mean())
        # Five standard deviations of a frequency over n draws, plus the
        # ancestral samplers' error from two reveals in one step (below 1e-2
        # with 256 steps over 2 free positions).
        bound = 5 * (p * (1 - p) / n) ** 0.5 + (0.0 if label == "confidence" else 1e-2)
        assert abs(frequency - p) < bound, (outcome, frequency, p)


ABSORBING = [
    ("mdlm_transformer", "masked_reveal"),
    ("mdlm_transformer", "mdlm_preset"),
    ("mdlm_transformer", "masked_float64"),
    ("mdlm_transformer", "confidence"),
    ("mdlm_transformer", "interpolating"),
    ("sedd_absorbing_ddit", "analytic_to_zero"),
    ("sedd_absorbing_ddit", "sedd_preset"),
    ("sedd_absorbing_ddit", "analytic_float64"),
]


@pytest.mark.parametrize(("name", "label"), ABSORBING)
def test_the_prompt_is_kept_and_seen_as_context(
    golden_case, name: str, label: str
) -> None:
    model = golden_method(golden_case(name))
    ids = torch.tensor([[5, 0, 0, 7, 0, 9, 0, 2], [1, 2, 0, 0, 3, 0, 0, 4]])
    mask = ids != 0
    with recording_predict(model) as states:
        out = SAMPLERS[label]().sample_bound(
            model,
            prompt_ids=ids,
            prompt_mask=mask,
            generator=torch.Generator().manual_seed(1),
        )
    assert torch.equal(out.tokens[mask], ids[mask])
    assert not bool((out.tokens == 63).any())
    for state in states:
        assert torch.equal(state.x[mask], ids[mask])
        assert state.attention_mask is None


def test_confidence_counts_only_the_free_positions(golden_case) -> None:
    model = golden_method(golden_case("mdlm_transformer"))
    with recording_predict(model) as states:
        out = ConfidenceUnmaskingSampler(10).sample_bound(
            model,
            prompt_ids=torch.tensor([[3, 4, 5, 6]]),
            seq_len=8,
            generator=torch.Generator().manual_seed(0),
        )
    # Four free positions: four steps of one reveal, at the times of masked
    # fractions 1, 3/4, 1/2 and 1/4 of the free positions.
    assert out.nfe == 4
    schedule = cast(MaskedDiffusion, model.process).schedule
    for state, fraction in zip(states, (1.0, 0.75, 0.5, 0.25), strict=True):
        expected = schedule.time_at_masked_fraction(torch.full((1,), fraction))
        assert torch.equal(state.t, expected)


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("uniform_transformer", "interpolating"),
        ("sedd_uniform_ddit", "sedd_preset"),
        ("gaussian_transformer", "ancestral"),
        ("gaussian_transformer", "ode_euler"),
        ("elf", "elf_preset"),
    ],
)
def test_a_prompt_is_rejected_where_it_cannot_be_kept(
    golden_case, name: str, label: str
) -> None:
    model = golden_method(golden_case(name))
    sampler = SAMPLERS[label]()
    prompt: dict[str, Any] = {"prompt_ids": torch.tensor([[3]]), "seq_len": 4}
    with recording_predict(model) as states, pytest.raises(IncompatibleComponentsError):
        sampler.sample_bound(model, **prompt)
    with pytest.raises(IncompatibleComponentsError):
        StepSampler(sampler.scheduler_bound(model)).sample_bound(model, **prompt)
    assert not states


@pytest.mark.parametrize(
    ("prompt", "error"),
    [
        ({"prompt_ids": torch.tensor([[63]]), "seq_len": 4}, "mask token"),
        ({"prompt_ids": torch.tensor([[64]]), "seq_len": 4}, "vocabulary"),
        ({"prompt_ids": torch.tensor([[-1]]), "seq_len": 4}, "vocabulary"),
        ({"prompt_ids": torch.tensor([[1, 2]]), "seq_len": 2}, "nothing to generate"),
        ({"prompt_ids": torch.tensor([[1, 2]])}, "needs seq_len"),
        (
            {
                "prompt_ids": torch.tensor([[1, 2]]),
                "prompt_mask": torch.tensor([[True, True]]),
            },
            "every position",
        ),
        (
            {
                "prompt_ids": torch.tensor([[1, 2]]),
                "prompt_mask": torch.tensor([[True]]),
            },
            "same shape",
        ),
        (
            {
                "prompt_ids": torch.tensor([[1, 2, 3]]),
                "prompt_mask": torch.tensor([[True, False, False]]),
                "seq_len": 4,
            },
            "differs",
        ),
        ({"prompt_ids": torch.tensor([[1]]), "seq_len": 4, "batch_size": 2}, "differs"),
        (
            {"prompt_mask": torch.tensor([[True]]), "seq_len": 4, "batch_size": 1},
            "needs",
        ),
    ],
)
def test_invalid_prompts_are_rejected_before_any_call(
    golden_case, prompt: dict[str, Any], error: str
) -> None:
    model = golden_method(golden_case("mdlm_ddit"))
    with recording_predict(model) as states, pytest.raises(ValueError, match=error):
        MaskedAncestralSampler(LinearTimeGrid(2)).sample_bound(model, **prompt)
    assert not states


def test_a_prompt_must_be_long_integers(golden_case) -> None:
    model = golden_method(golden_case("mdlm_ddit"))
    with pytest.raises(TypeError, match=r"torch\.long"):
        MaskedAncestralSampler(LinearTimeGrid(2)).sample_bound(
            model, prompt_ids=torch.tensor([[1.0]]), seq_len=4
        )
    with pytest.raises(TypeError, match=r"torch\.bool"):
        MaskedAncestralSampler(LinearTimeGrid(2)).sample_bound(
            model, prompt_ids=torch.tensor([[1, 2]]), prompt_mask=torch.tensor([[1, 0]])
        )


def test_confidence_needs_equal_free_positions(golden_case) -> None:
    model = golden_method(golden_case("mdlm_ddit"))
    ids = torch.tensor([[1, 2, 0, 0], [1, 0, 0, 0]])
    sampler: Sampler = ConfidenceUnmaskingSampler(4)
    with pytest.raises(ValueError, match="same number of free positions"):
        sampler.sample_bound(model, prompt_ids=ids, prompt_mask=ids != 0)


class SoftmaxOracleModel(OracleModel):
    """The oracle with a parameterization that does not guarantee a zero
    probability for the mask token."""

    def __init__(self) -> None:
        super().__init__()
        self.parameterization = SoftmaxParameterization()


@pytest.mark.parametrize("form", ["loop", "steps"])
def test_confidence_needs_a_zero_mask_probability(form: str) -> None:
    model = SoftmaxOracleModel()
    sampler = ConfidenceUnmaskingSampler(LENGTH)
    with pytest.raises(IncompatibleComponentsError, match="zero_mask_probability"):
        if form == "loop":
            sampler.sample_bound(model, batch_size=2, seq_len=LENGTH)
        else:
            StepSampler(sampler.scheduler_bound(model)).sample_bound(
                model, batch_size=2, seq_len=LENGTH
            )
