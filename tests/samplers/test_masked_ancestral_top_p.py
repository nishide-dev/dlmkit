"""Nucleus filtering in the masked ancestral sampler.

With ``top_p`` unset or 1 the sampler draws exactly as without the option.
Below 1, the tokens of each prediction at a masked position are drawn from the
nucleus of ``dlmkit.functional.remasking.top_p_filter`` (the rule of
``BlockDiffusionSampler``), renormalised: tokens are ordered by decreasing
probability and a token is kept when the probability of the tokens before it
is at most ``top_p``. Frequencies are compared within ``Z`` binomial standard
errors, ``Z`` the two-sided normal quantile at a family-wise level of
``1e-4`` with a Bonferroni correction over the quantities tested.
"""

import math
from typing import Any, cast

import pytest
import torch

from dlmkit.methods import BoundMethod
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import (
    BlockDiffusionSampler,
    MaskedAncestralSampler,
    StepSampler,
)
from dlmkit.samplers._options import nucleus
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from tests.samplers.networks import mdlm

MASK = 4
F64 = torch.float64
FAMILY_WISE = 1e-4


def _z(tests: int) -> float:
    quantile = torch.tensor(1 - FAMILY_WISE / (2 * tests), dtype=F64)
    return float(torch.special.ndtri(quantile))


class ConstantPrediction:
    """Predicts the same distribution over the four clean tokens at every
    masked position (the mask token gets probability zero, as under SUBS) and
    the current token at the other positions, as log-probabilities in
    ``dtype``."""

    def __init__(self, probs: list[float], dtype: torch.dtype = torch.float32) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.representation = None
        self.parameterization = SUBSParameterization()
        self.probs = torch.tensor([*probs, 0.0], dtype=F64)
        self.dtype = dtype

    def predict(self, state: DiffusionState) -> Prediction:
        x = state.x
        log_probs = self.probs.log().to(self.dtype).expand(*x.shape, MASK + 1).clone()
        unmasked = x != MASK
        one_hot = torch.nn.functional.one_hot(x, MASK + 1).bool()
        log_probs[unmasked] = torch.where(one_hot[unmasked], 0.0, -math.inf).to(
            self.dtype
        )
        return Prediction(log_probs=log_probs)


def _tiny_model() -> BoundMethod:
    torch.manual_seed(3)
    return mdlm(
        16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8, dropout=0.0
    ).eval()


def _kept(log_probs: torch.Tensor) -> list[int]:
    return torch.isfinite(log_probs).nonzero().flatten().tolist()


# --- The nucleus --------------------------------------------------------------------


def test_the_nucleus_is_the_renormalised_most_probable_tokens() -> None:
    log_probs = torch.tensor([0.5, 0.3, 0.15, 0.05, 0.0]).log()
    filtered = nucleus(log_probs, 0.6)
    # The mass before token 1 is 0.5 <= 0.6, before token 2 it is 0.8 > 0.6.
    assert _kept(filtered) == [0, 1]
    torch.testing.assert_close(
        filtered.softmax(-1), torch.tensor([0.625, 0.375, 0.0, 0.0, 0.0])
    )


def test_a_token_whose_preceding_mass_equals_top_p_is_kept() -> None:
    log_probs = torch.tensor([0.5, 0.25, 0.25, 0.0, 0.0], dtype=F64).log()
    # The mass before token 1 is exactly 0.5; before token 2 it is 0.75.
    assert _kept(nucleus(log_probs, 0.5)) == [0, 1]


def test_of_tied_tokens_the_nucleus_keeps_those_its_order_reaches() -> None:
    log_probs = torch.tensor([0.4, 0.4, 0.2, 0.0, 0.0]).log()
    # The first token in the order is always kept; the mass before the second
    # (0.4) is above 0.3, so exactly one of the tied pair is kept.
    kept = _kept(nucleus(log_probs, 0.3))
    assert len(kept) == 1 and kept[0] in (0, 1)
    assert _kept(nucleus(log_probs, 0.4)) == [0, 1]


def test_the_mask_token_never_enters_the_nucleus_with_probability() -> None:
    log_probs = torch.tensor([0.7, 0.2, 0.1, 0.0, 0.0]).log()
    filtered = nucleus(log_probs, 1 - 1e-7)
    assert filtered[MASK] == -math.inf
    assert filtered[3] == -math.inf


def test_a_one_hot_row_and_a_row_with_infinite_entries_keep_their_support() -> None:
    one_hot = torch.tensor([0.0, -math.inf, -math.inf, -math.inf, -math.inf])
    filtered = nucleus(one_hot, 0.5)
    assert torch.equal(filtered, one_hot)
    partial = torch.tensor([0.5, 0.0, 0.5, 0.0, 0.0]).log()
    filtered = nucleus(partial, 0.9)
    assert not bool(filtered.isnan().any())
    assert _kept(filtered) == [0, 2]


def test_the_block_sampler_uses_the_same_nucleus() -> None:
    from dlmkit.samplers import block_diffusion

    assert block_diffusion.nucleus is nucleus


# --- Without filtering nothing changes ----------------------------------------------


@pytest.mark.parametrize("final_step", ["reveal", "argmax"])
@pytest.mark.parametrize("sampling_dtype", [None, "float32", "float64"])
def test_top_p_of_one_draws_as_without_the_option(
    sampling_dtype: str | None, final_step: str
) -> None:
    model = _tiny_model()
    outputs = []
    for top_p in (None, 1.0):
        sampler = MaskedAncestralSampler(
            LinearTimeGrid(6),
            top_p=top_p,
            sampling_dtype=sampling_dtype,
            final_step=final_step,  # ty: ignore[invalid-argument-type] - one of the two
        )
        generator = torch.Generator().manual_seed(5)
        out = sampler.sample_bound(model, batch_size=3, seq_len=8, generator=generator)
        outputs.append((out.tokens, out.nfe, torch.rand(4, generator=generator)))
    (tokens, nfe, after), (tokens_one, nfe_one, after_one) = outputs
    assert torch.equal(tokens, tokens_one)
    assert nfe == nfe_one
    assert torch.equal(after, after_one)


# --- The draws follow the nucleus ---------------------------------------------------


@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
def test_tokens_are_drawn_from_the_renormalised_nucleus(
    sampling_dtype: str | None,
) -> None:
    model = ConstantPrediction([0.5, 0.3, 0.15, 0.05])
    # One step from all masks reveals every position from the prediction.
    sampler = MaskedAncestralSampler(
        LinearTimeGrid(1), top_p=0.6, sampling_dtype=sampling_dtype
    )
    out = sampler.sample_bound(
        model,
        batch_size=200,
        seq_len=200,
        generator=torch.Generator().manual_seed(0),
    )
    tokens = out.tokens.flatten()
    n = tokens.numel()
    counts = torch.bincount(tokens, minlength=MASK + 1)
    # Outside the nucleus nothing is drawn, the mask included.
    assert counts[2:].sum() == 0
    expected = torch.tensor([0.625, 0.375], dtype=F64)
    frequency = counts[:2].double() / n
    bound = _z(2) * (expected * (1 - expected) / n).sqrt()
    assert bool(((frequency - expected).abs() <= bound).all()), frequency


def test_a_token_at_the_boundary_is_drawn_and_the_next_is_not() -> None:
    model = ConstantPrediction([0.5, 0.25, 0.25, 0.0])
    sampler = MaskedAncestralSampler(LinearTimeGrid(1), top_p=0.5)
    out = sampler.sample_bound(
        model,
        batch_size=50,
        seq_len=50,
        generator=torch.Generator().manual_seed(1),
    )
    counts = torch.bincount(out.tokens.flatten(), minlength=MASK + 1)
    assert counts[1] > 0
    assert counts[2:].sum() == 0


@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_half_precision_prediction_is_filtered_without_nan(
    dtype: torch.dtype, sampling_dtype: str | None
) -> None:
    model = ConstantPrediction([0.5, 0.3, 0.15, 0.05], dtype=dtype)
    sampler = MaskedAncestralSampler(
        LinearTimeGrid(2), top_p=0.6, sampling_dtype=sampling_dtype
    )
    out = sampler.sample_bound(
        model, batch_size=20, seq_len=50, generator=torch.Generator().manual_seed(3)
    )
    counts = torch.bincount(out.tokens.flatten(), minlength=MASK + 1)
    # In the prediction's dtype the nucleus at 0.6 is still the first two.
    assert counts[0] > 0 and counts[1] > 0
    assert counts[2:].sum() == 0


def test_a_one_hot_prediction_gives_its_token() -> None:
    out = MaskedAncestralSampler(LinearTimeGrid(3), top_p=0.3).sample_bound(
        ConstantPrediction([0.0, 0.0, 1.0, 0.0]),
        batch_size=4,
        seq_len=6,
        generator=torch.Generator().manual_seed(0),
    )
    assert bool((out.tokens == 2).all())


@pytest.mark.parametrize("form", ["prefix", "mask"])
def test_fixed_positions_are_kept_with_a_nucleus(form: str) -> None:
    model = _tiny_model()
    sampler = MaskedAncestralSampler(LinearTimeGrid(4), top_p=0.3)
    generator = torch.Generator().manual_seed(6)
    if form == "prefix":
        prompt = torch.tensor([[3, 4], [5, 6]])
        out = sampler.sample_bound(
            model, prompt_ids=prompt, seq_len=8, generator=generator
        )
        assert torch.equal(out.tokens[:, :2], prompt)
    else:
        ids = torch.zeros(2, 8, dtype=torch.long)
        fixed = torch.zeros(2, 8, dtype=torch.bool)
        ids[:, [1, 5]] = torch.tensor([[7, 9], [11, 13]])
        fixed[:, [1, 5]] = True
        out = sampler.sample_bound(
            model, prompt_ids=ids, prompt_mask=fixed, generator=generator
        )
        assert torch.equal(out.tokens[fixed], ids[fixed])
    mask = cast(MaskedDiffusion, model.process).mask_token_id
    assert not bool(out.tokens.eq(mask).any())


# --- Forms, configuration and refusals ----------------------------------------------


@pytest.mark.parametrize("final_step", ["reveal", "argmax"])
def test_the_loop_and_the_step_form_agree_bit_for_bit(final_step: str) -> None:
    model = _tiny_model()
    sampler = MaskedAncestralSampler(
        LinearTimeGrid(5),
        top_p=0.7,
        sampling_dtype="float64",
        final_step=final_step,  # ty: ignore[invalid-argument-type] - one of the two
    )
    options: dict[str, Any] = {"batch_size": 2, "seq_len": 8}
    loop_generator = torch.Generator().manual_seed(2)
    loop = sampler.sample_bound(model, generator=loop_generator, **options)
    step_generator = torch.Generator().manual_seed(2)
    steps = StepSampler(sampler.scheduler_bound(model)).sample_bound(
        model, generator=step_generator, **options
    )
    assert torch.equal(loop.tokens, steps.tokens)
    assert loop.nfe == steps.nfe
    # The same random numbers were consumed.
    assert torch.equal(loop_generator.get_state(), step_generator.get_state())


def test_the_nucleus_changes_the_draws() -> None:
    model = _tiny_model()
    tokens = [
        MaskedAncestralSampler(LinearTimeGrid(4), top_p=top_p)
        .sample_bound(model, batch_size=8, seq_len=8, generator=torch.Generator())
        .tokens
        for top_p in (None, 0.2)
    ]
    assert not torch.equal(tokens[0], tokens[1])


def test_top_p_is_written_to_the_configuration_only_when_set() -> None:
    plain = to_config(MaskedAncestralSampler(LinearTimeGrid(4)))
    assert "top_p" not in plain
    again = from_config(plain)
    assert isinstance(again, MaskedAncestralSampler)
    assert again.top_p is None
    config = to_config(MaskedAncestralSampler(LinearTimeGrid(4), top_p=0.9))
    assert config["top_p"] == 0.9
    rebuilt = from_config(config)
    assert isinstance(rebuilt, MaskedAncestralSampler)
    assert rebuilt.top_p == 0.9


def test_a_top_p_of_one_is_written_and_filters_nothing() -> None:
    config = to_config(MaskedAncestralSampler(LinearTimeGrid(4), top_p=1))
    assert config["top_p"] == 1.0
    rebuilt = from_config(config)
    assert isinstance(rebuilt, MaskedAncestralSampler)
    assert rebuilt.top_p == 1.0
    model = _tiny_model()
    outputs = [
        sampler.sample_bound(
            model, batch_size=2, seq_len=8, generator=torch.Generator().manual_seed(4)
        ).tokens
        for sampler in (rebuilt, MaskedAncestralSampler(LinearTimeGrid(4)))
    ]
    assert torch.equal(outputs[0], outputs[1])


@pytest.mark.parametrize("top_p", [0.0, -0.5, 1.5, math.nan])
@pytest.mark.parametrize(
    "build",
    [
        lambda top_p: MaskedAncestralSampler(LinearTimeGrid(2), top_p=top_p),
        lambda top_p: BlockDiffusionSampler(4, top_p=top_p),
    ],
)
def test_a_top_p_outside_the_unit_interval_is_refused(build: Any, top_p: float) -> None:
    with pytest.raises(ValueError, match="top_p"):
        build(top_p)
