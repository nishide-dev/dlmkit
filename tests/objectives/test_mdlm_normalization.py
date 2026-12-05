"""Tests for the normalisations of the MDLM objective's loss.

``"token"`` (the default) divides the batch's weighted NLL by the number of
scored tokens. ``"sequence"`` is the normalisation of LLaDA's supervised
fine-tuning (Nie et al., 2025, arXiv:2502.09992, Algorithm 2 of Appendix A.3,
the estimator of Eq. 5 divided by the response length ``L'``): each
sequence's weighted NLL is divided by its own number of scored tokens, and
the results are averaged over the sequences.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.objectives.base import Objective
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.registry import from_config, to_config
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.schedules.time_samplers import UniformTimeSampler
from dlmkit.types import CorruptionOutput, DiffusionState, Prediction

VOCAB = 10
MASK = 9


class _Times(UniformTimeSampler):
    """Returns fixed per-sequence times."""

    def __init__(self, times: list[float]) -> None:
        super().__init__()
        self.times = times

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return torch.tensor(self.times[:batch_size], device=device)


class _FixedMasking:
    """A masking process whose corruption is a fixed pattern, so that the
    expected loss can be computed by hand. ``alpha(t) = 1 - t``, so the MDLM
    weight is ``1 / t``."""

    def __init__(self, masked: Tensor) -> None:
        self.mask_token_id = MASK
        self.schedule = LogLinearInterpolatingSchedule(eps=0.0)
        self.masked = masked

    def corrupt(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> CorruptionOutput:
        x = torch.where(self.masked, MASK, x0)
        return CorruptionOutput(DiffusionState(x=x, t=t, attention_mask=attention_mask))


class _FixedModel:
    """Predicts ``log p(x_0^i) = -nll[b, i]`` at every position."""

    def __init__(self, process: _FixedMasking, x0: Tensor, nll: Tensor) -> None:
        self.process = process
        self.representation = None
        self.x0 = x0
        self.nll = nll

    def predict(self, state: DiffusionState) -> Prediction:
        # The clean token gets probability exp(-nll); the rest of the mass is
        # spread over the other non-mask tokens.
        p = torch.exp(-self.nll)
        probs = ((1 - p) / (VOCAB - 2)).unsqueeze(-1).expand(*self.x0.shape, VOCAB)
        probs = probs.clone()
        probs[..., MASK] = 0.0
        probs.scatter_(-1, self.x0.unsqueeze(-1), p.unsqueeze(-1))
        return Prediction(log_probs=probs.log())


# Three sequences of length 6.
# Row 0: context at 0-1 (labels -100), response 2-5 (L' = 4), t = 0.5,
#        masked responses at 2 and 4 with NLL 1.0 and 2.0.
# Row 1: context at 0, response 1-3 (L' = 3), padding at 4-5, t = 0.25,
#        masked responses at 1 and 3 with NLL 0.5 and 1.5; the process also
#        masks the context position 0 (restored clean by the objective) and
#        the padding (never scored).
# Row 2: no context, response 0-5 (L' = 6), t = 1.0, every position masked,
#        NLL 0.25 each.
X0 = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 0, 0], [6, 5, 4, 3, 2, 1]])
ATTENTION = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
TARGETS = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
MASKED = torch.tensor([[0, 0, 1, 0, 1, 0], [1, 1, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
NLL = torch.tensor(
    [
        [3.0, 3.0, 1.0, 3.0, 2.0, 3.0],
        [3.0, 0.5, 3.0, 1.5, 3.0, 3.0],
        [0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
    ]
)
TIMES = [0.5, 0.25, 1.0]

# By hand: (1 / t) * (sum of the masked responses' NLL) / L' per row.
ROW_0 = 2.0 * (1.0 + 2.0) / 4  # 1.5
ROW_1 = 4.0 * (0.5 + 1.5) / 3  # 8 / 3
ROW_2 = 1.0 * (6 * 0.25) / 6  # 0.25
SEQUENCE_LOSS = (ROW_0 + ROW_1 + ROW_2) / 3
# The default divides the weighted sum by every scored token (4 + 3 + 6).
TOKEN_LOSS = (2.0 * 3.0 + 4.0 * 2.0 + 1.0 * 1.5) / 13


def _loss(objective: MDLMObjective, rows: slice = slice(None)) -> Tensor:
    model = _FixedModel(_FixedMasking(MASKED[rows].bool()), X0[rows], NLL[rows])
    return objective(
        model,
        X0[rows],
        ATTENTION[rows].bool(),
        target_mask=TARGETS[rows].bool(),
    ).loss


def test_sequence_normalisation_matches_the_hand_computation() -> None:
    objective = MDLMObjective(_Times(TIMES), normalization="sequence")

    loss = _loss(objective)

    assert math.isclose(SEQUENCE_LOSS, 1.4722222222222223)
    torch.testing.assert_close(loss, torch.tensor(SEQUENCE_LOSS))


def test_token_normalisation_matches_the_hand_computation() -> None:
    for objective in (
        MDLMObjective(_Times(TIMES)),
        MDLMObjective(_Times(TIMES), normalization="token"),
    ):
        torch.testing.assert_close(_loss(objective), torch.tensor(TOKEN_LOSS))


def test_the_metrics_report_the_loss_of_the_chosen_normalisation() -> None:
    objective = MDLMObjective(_Times(TIMES), normalization="sequence")
    model = _FixedModel(_FixedMasking(MASKED.bool()), X0, NLL)

    out = objective(model, X0, ATTENTION.bool(), target_mask=TARGETS.bool())

    torch.testing.assert_close(out.metrics["diffusion_loss"], out.loss.detach())
    torch.testing.assert_close(
        out.metrics["diffusion_loss_bits"], out.loss.detach() / math.log(2)
    )


def test_a_sequence_without_a_scored_token_is_left_out_of_the_average() -> None:
    # A fourth row that is all context contributes no term and is not
    # counted in the number of sequences.
    x0 = torch.cat([X0, torch.tensor([[1, 1, 1, 1, 1, 1]])])
    attention = torch.cat([ATTENTION, torch.ones(1, 6, dtype=torch.long)]).bool()
    targets = torch.cat([TARGETS, torch.zeros(1, 6, dtype=torch.long)]).bool()
    masked = torch.cat([MASKED, torch.ones(1, 6, dtype=torch.long)]).bool()
    nll = torch.cat([NLL, torch.ones(1, 6)])
    objective = MDLMObjective(_Times([*TIMES, 0.5]), normalization="sequence")

    loss = objective(
        _FixedModel(_FixedMasking(masked), x0, nll), x0, attention, target_mask=targets
    ).loss

    torch.testing.assert_close(loss, torch.tensor(SEQUENCE_LOSS))


def test_the_normalisations_agree_when_every_response_has_the_same_length() -> None:
    # Rows 0 and 2 truncated to the same response length: with equal L', the
    # mean of the per-row means is the pooled mean.
    targets = torch.ones(2, 6, dtype=torch.bool)
    masked = MASKED[[0, 2]].bool()
    x0, nll = X0[[0, 2]], NLL[[0, 2]]
    model = _FixedModel(_FixedMasking(masked), x0, nll)
    times = _Times([TIMES[0], TIMES[2]])

    sequence = MDLMObjective(times, normalization="sequence")(
        model, x0, target_mask=targets
    ).loss
    token = MDLMObjective(times)(model, x0, target_mask=targets).loss

    torch.testing.assert_close(sequence, token)


def test_sequence_normalisation_without_masks_uses_the_full_length() -> None:
    # No attention or target mask: every position is scored, L' = L.
    model = _FixedModel(_FixedMasking(MASKED[[2]].bool()), X0[[2]], NLL[[2]])
    loss = MDLMObjective(_Times([1.0]), normalization="sequence")(model, X0[[2]]).loss
    torch.testing.assert_close(loss, torch.tensor(ROW_2))


def test_the_default_loss_is_bitwise_the_token_normalised_sum() -> None:
    # The default must stay exactly what it was: the weighted masked NLL
    # summed over the batch and divided by the number of scored tokens, in
    # that order of operations, on a real masking process.
    from dlmkit.functional.masked import masked_nll, mdlm_weight
    from dlmkit.objectives.base import keep_context
    from dlmkit.processes import MaskedDiffusion

    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 6, VOCAB, generator=generator)

    class Model:
        def __init__(self) -> None:
            self.process = process
            self.representation = None

        def predict(self, state: DiffusionState) -> Prediction:
            return Prediction(log_probs=torch.log_softmax(logits, -1))

    attention, targets = ATTENTION.bool(), TARGETS.bool()
    for objective in (MDLMObjective(), MDLMObjective(normalization="token")):
        loss = objective(
            Model(),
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
        weight = mdlm_weight(process.schedule.alpha(t), process.schedule.alpha_prime(t))
        nll = masked_nll(torch.log_softmax(logits, -1), X0, state.x, MASK, scored)
        expected = (weight * nll).sum() / int(scored.sum())
        assert torch.equal(loss, expected)


def test_the_normalisation_round_trips_through_the_registry() -> None:
    objective = MDLMObjective(normalization="sequence")
    config = to_config(objective)

    assert config["normalization"] == "sequence"
    rebuilt = from_config(config)
    assert isinstance(rebuilt, MDLMObjective)
    assert rebuilt.normalization == "sequence"


def test_a_saved_configuration_without_the_option_keeps_the_token_normalisation() -> (
    None
):
    # Configurations written before the option existed have no entry for it.
    config = to_config(MDLMObjective())
    del config["normalization"]
    rebuilt = from_config(config, kind=Objective)
    assert isinstance(rebuilt, MDLMObjective)
    assert rebuilt.normalization == "token"


@pytest.mark.parametrize("value", ["tokens", "response", ""])
def test_an_unknown_normalisation_is_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="normalization"):
        # A value outside the accepted literals, on purpose.
        MDLMObjective(normalization=value)  # ty: ignore[invalid-argument-type]
