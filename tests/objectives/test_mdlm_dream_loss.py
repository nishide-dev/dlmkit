"""Tests for the options of the MDLM objective that give Dream's SFT loss.

Dream 7B (Ye et al., 2025, arXiv:2508.15487) weights each masked token by
the context-adaptive weight of equation 5 (CART) instead of the time weight
(``cart_p``), and its published training code divides the batch's weighted
sum by the number of masked tokens (``normalization="masked"``).

The fixtures are those of ``test_mdlm_normalization``: three sequences of
length 6 with context, padding and a fixed masking pattern.
"""

import inspect
import math

import pytest
import torch
from torch import Tensor, nn

from dlmkit.functional.masked import cart_weight, masked_nll
from dlmkit.objectives.base import Objective, keep_context
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from tests.objectives.test_mdlm_normalization import (
    ATTENTION,
    MASK,
    MASKED,
    NLL,
    TARGETS,
    TIMES,
    VOCAB,
    X0,
    _FixedMasking,
    _FixedModel,
    _Times,
)

P = 0.5

# By hand, with p = 0.5. The clean valid positions after the context is
# restored are row 0: 0, 1, 3, 5; row 1: 0, 2 (4 and 5 are padding); row 2:
# none. Weight of a masked position n: 1/2 sum over clean i of
# p (1 - p)^(|n - i| - 1).
#   row 0, n = 2: i = 0, 1, 3, 5 at 2, 1, 1, 3 -> (0.25 + 0.5 + 0.5 + 0.125) / 2
#   row 0, n = 4: i = 0, 1, 3, 5 at 4, 3, 1, 1 -> (0.0625 + 0.125 + 0.5 + 0.5) / 2
#   row 1, n = 1: i = 0, 2 at 1, 1 -> (0.5 + 0.5) / 2
#   row 1, n = 3: i = 0, 2 at 3, 1 -> (0.125 + 0.5) / 2
#   row 2: no clean token, weight 0.
CART_SUM = 0.6875 * 1.0 + 0.59375 * 2.0 + 0.5 * 0.5 + 0.3125 * 1.5
# Masked scored tokens: 2 in row 0, 2 in row 1, 6 in row 2.
NUM_MASKED = 10
# Scored tokens: 4 + 3 + 6.
NUM_SCORED = 13
# The time weight 1 / t times each row's masked NLL.
TIME_SUM = 2.0 * 3.0 + 4.0 * 2.0 + 1.0 * 1.5


def _loss(objective: MDLMObjective) -> Tensor:
    model = _FixedModel(_FixedMasking(MASKED.bool()), X0, NLL)
    return objective(model, X0, ATTENTION.bool(), target_mask=TARGETS.bool()).loss


def test_the_hand_computed_sums() -> None:
    assert CART_SUM == 2.59375
    assert TIME_SUM == 15.5


def test_cart_with_the_masked_normalisation_matches_the_hand_computation() -> None:
    objective = MDLMObjective(_Times(TIMES), normalization="masked", cart_p=P)
    torch.testing.assert_close(_loss(objective), torch.tensor(CART_SUM / NUM_MASKED))


def test_cart_with_the_token_normalisation_matches_the_hand_computation() -> None:
    objective = MDLMObjective(_Times(TIMES), cart_p=P)
    torch.testing.assert_close(_loss(objective), torch.tensor(CART_SUM / NUM_SCORED))


def test_the_masked_normalisation_divides_by_the_masked_tokens() -> None:
    objective = MDLMObjective(_Times(TIMES), normalization="masked")
    torch.testing.assert_close(_loss(objective), torch.tensor(TIME_SUM / NUM_MASKED))


def test_cart_does_not_depend_on_the_time() -> None:
    a = MDLMObjective(_Times(TIMES), normalization="masked", cart_p=P)
    b = MDLMObjective(_Times([0.9, 0.1, 0.3]), normalization="masked", cart_p=P)
    assert torch.equal(_loss(a), _loss(b))


def test_padding_is_not_a_clean_token() -> None:
    # A padding position left unmasked by the process holds a real token but
    # is not part of the sequence: it gives no weight.
    x0 = torch.tensor([[1, 2, 3, 4]])
    masked = torch.tensor([[False, True, False, False]])
    attention = torch.tensor([[True, True, True, False]])
    nll = torch.ones(1, 4)
    model = _FixedModel(_FixedMasking(masked), x0, nll)

    loss = MDLMObjective(_Times([0.5]), normalization="masked", cart_p=P)(
        model, x0, attention
    ).loss

    # n = 1: clean valid i = 0, 2 at distance 1 -> (0.5 + 0.5) / 2.
    torch.testing.assert_close(loss, torch.tensor(0.5))


class _ParameterModel(nn.Module):
    """Predicts from a learnable logit tensor, so that gradients can be read."""

    def __init__(self, process: MaskedDiffusion | _FixedMasking) -> None:
        super().__init__()
        self.process = process
        self.representation = None
        self.logits = nn.Parameter(
            torch.randn(3, 6, VOCAB, generator=torch.Generator().manual_seed(0))
        )

    def predict(self, state: DiffusionState) -> Prediction:
        return Prediction(log_probs=torch.log_softmax(self.logits, -1))


@pytest.mark.parametrize("cart_p", [None, P])
def test_no_masked_token_gives_a_zero_loss_and_gradient(cart_p: float | None) -> None:
    model = _ParameterModel(_FixedMasking(torch.zeros(3, 6, dtype=torch.bool)))
    objective = MDLMObjective(_Times(TIMES), normalization="masked", cart_p=cart_p)

    out = objective(model, X0, ATTENTION.bool(), target_mask=TARGETS.bool())
    out.loss.backward()

    assert torch.equal(out.loss, torch.tensor(0.0))
    assert torch.equal(out.metrics["diffusion_loss"], torch.tensor(0.0))
    assert model.logits.grad is not None
    assert torch.equal(model.logits.grad, torch.zeros_like(model.logits))


def test_the_options_do_not_change_the_random_draws() -> None:
    # The weight and the denominator draw nothing: the corrupted state, and
    # the generator's state after the call, are those of the default.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
    states = []
    for objective in (
        MDLMObjective(),
        MDLMObjective(normalization="masked"),
        MDLMObjective(cart_p=0.1),
        MDLMObjective(normalization="masked", cart_p=0.1),
    ):
        generator = torch.Generator().manual_seed(3)
        objective(
            _ParameterModel(process),
            X0,
            ATTENTION.bool(),
            target_mask=TARGETS.bool(),
            generator=generator,
        )
        states.append(generator.get_state())
    for state in states[1:]:
        assert torch.equal(state, states[0])


def test_the_cart_loss_is_the_formula_on_a_real_masking_process() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
    model = _ParameterModel(process)
    attention, targets = ATTENTION.bool(), TARGETS.bool()
    objective = MDLMObjective(normalization="masked", cart_p=0.1)

    loss = objective(
        model,
        X0,
        attention,
        target_mask=targets,
        generator=torch.Generator().manual_seed(1),
    ).loss

    replay = torch.Generator().manual_seed(1)
    t = objective.time_sampler.sample(3, device=X0.device, generator=replay)
    state = process.corrupt(X0, t, attention_mask=attention, generator=replay).state
    state = keep_context(state, X0, targets)
    scored = attention & targets
    is_masked = state.x == MASK
    weight = cart_weight(~is_masked & attention, 0.1)
    log_probs = torch.log_softmax(model.logits, -1)
    nll = masked_nll(log_probs, X0, state.x, MASK, scored, weight=weight)
    expected = nll.sum() / int((is_masked & scored).sum())
    assert int((is_masked & scored).sum()) > 0
    assert torch.equal(loss, expected)


def test_the_defaults_are_unchanged() -> None:
    objective = MDLMObjective()
    assert objective.cart_p is None
    assert objective.normalization == "token"
    # The new option is left out of a default configuration, so configurations
    # saved before it existed read back unchanged.
    assert "cart_p" not in to_config(objective)


def test_the_default_of_cart_p_stays_none() -> None:
    # A configuration without ``cart_p`` is read with this default, so it must
    # never change.
    assert inspect.signature(MDLMObjective).parameters["cart_p"].default is None
    assert MDLMObjective._config_omitted_defaults == ("cart_p",)
    config = to_config(MDLMObjective())
    rebuilt = from_config(config, kind=Objective)
    assert isinstance(rebuilt, MDLMObjective)
    assert rebuilt.cart_p is None


def test_the_options_round_trip_through_the_registry() -> None:
    config = to_config(MDLMObjective(normalization="masked", cart_p=0.1))
    assert config["normalization"] == "masked"
    assert config["cart_p"] == 0.1
    rebuilt = from_config(config, kind=Objective)
    assert isinstance(rebuilt, MDLMObjective)
    assert rebuilt.normalization == "masked"
    assert rebuilt.cart_p == 0.1


@pytest.mark.parametrize("p", [0.0, -0.1, 1.5, math.nan])
def test_cart_p_outside_the_range_is_rejected(p: float) -> None:
    with pytest.raises(ValueError, match="cart_p"):
        MDLMObjective(cart_p=p)


def test_cart_p_must_be_a_number() -> None:
    with pytest.raises(TypeError, match="cart_p"):
        # A string on purpose.
        MDLMObjective(cart_p="0.1")  # ty: ignore[invalid-argument-type]


def test_an_infinite_nll_where_the_cart_weight_is_zero_stays_out() -> None:
    # Row 2 has no clean token, so its weights are 0; an infinite NLL there
    # contributes nothing.
    nll = NLL.clone()
    nll[2] = torch.inf
    model = _FixedModel(_FixedMasking(MASKED.bool()), X0, nll)
    objective = MDLMObjective(_Times(TIMES), normalization="masked", cart_p=P)
    loss = objective(model, X0, ATTENTION.bool(), target_mask=TARGETS.bool()).loss
    torch.testing.assert_close(loss, torch.tensor(CART_SUM / NUM_MASKED))
