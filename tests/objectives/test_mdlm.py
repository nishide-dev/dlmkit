"""Tests for the MDLM training objective."""

import math
from collections.abc import Callable

import pytest
import torch
from doubles import Backbone, Batch, ComposedModel, TokenDenoiser, create_mdlm
from torch import Tensor, nn

from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.schedules.interpolating import (
    InterpolatingSchedule,
    LogLinearInterpolatingSchedule,
)
from dlmkit.schedules.time_samplers import UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction

VOCAB_SIZE = 8
MASK_ID = VOCAB_SIZE - 1
EPS = 1e-3


class _FixedTimeSampler(UniformTimeSampler):
    """Returns the same time for every sequence."""

    def __init__(self, t: float) -> None:
        super().__init__()
        self.t = t

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return torch.full((batch_size,), self.t, device=device)


def _model(
    *,
    t: float | None = None,
    schedule: InterpolatingSchedule | None = None,
    hidden_size: int = 16,
    num_layers: int = 1,
) -> ComposedModel:
    torch.manual_seed(0)
    backbone = Backbone(hidden_size=hidden_size, num_layers=num_layers, num_heads=2)
    model = create_mdlm(
        backbone=backbone,
        vocab_size=VOCAB_SIZE,
        mask_token_id=MASK_ID,
        schedule=schedule,
    )
    if t is not None:
        model.objective = MDLMObjective(time_sampler=_FixedTimeSampler(t))
    return model


def _tokens(shape: tuple[int, ...], seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, MASK_ID, shape, generator=generator)


def test_objective_uses_predict(
    monkeypatch: pytest.MonkeyPatch,
    randomize_parameters: Callable[[nn.Module], nn.Module],
) -> None:
    model = _model(t=0.5)
    # Randomized, so that the model's own prediction is not uniform: a fresh
    # denoiser may predict uniformly, as the patched predict does.
    randomize_parameters(model.denoiser)
    batch = Batch(input_ids=_tokens((4, 16)))
    torch.manual_seed(1)
    original = model.compute_loss(batch).loss

    seen: list[DiffusionState] = []

    def uniform_predict(state: DiffusionState) -> Prediction:
        seen.append(state)
        log_probs = torch.full((*state.x.shape, VOCAB_SIZE), -math.log(MASK_ID))
        log_probs[..., MASK_ID] = -torch.inf
        return Prediction(log_probs=log_probs)

    def fail(state: DiffusionState) -> Tensor:
        raise AssertionError("the objective called the denoiser directly")

    monkeypatch.setattr(model, "predict", uniform_predict)
    monkeypatch.setattr(model.denoiser, "forward", fail)
    torch.manual_seed(1)
    patched = model.compute_loss(batch).loss

    assert not torch.allclose(patched, original)
    # A uniform prediction costs log(V - 1) per masked token, and the MDLM
    # weight at t = 0.5 is exactly 2 for the log-linear schedule.
    (state,) = seen
    num_masked = (state.x == MASK_ID).sum()
    expected = 2 * math.log(MASK_ID) * num_masked / batch.input_ids.numel()
    torch.testing.assert_close(patched, expected.float())


@pytest.mark.parametrize("t", [EPS, 1.0])
def test_loss_is_finite_at_time_boundaries(
    randomize_parameters: Callable[[nn.Module], nn.Module], t: float
) -> None:
    model = _model(t=t)
    randomize_parameters(model.denoiser)
    batch = Batch(input_ids=_tokens((4, 32)))

    out = model.compute_loss(batch)

    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("t", [0.0, -0.5])
def test_rejects_times_outside_the_supported_range(t: float) -> None:
    # At t = 0 the MDLM weight is infinite and no token is masked, so the loss
    # would be nan; the objective refuses instead.
    model = _model(t=t)
    batch = Batch(input_ids=_tokens((4, 8)))

    with pytest.raises(ValueError, match="t > 0"):
        model.compute_loss(batch)


def test_loss_normalization_with_padding(
    randomize_parameters: Callable[[nn.Module], nn.Module],
) -> None:
    # With eps = 0, t = 1 masks every valid token and the MDLM weight is 1, so
    # the corruption is deterministic and only the normalization is tested.
    model = _model(t=1.0, schedule=LogLinearInterpolatingSchedule(eps=0.0))
    randomize_parameters(model.denoiser)
    model.eval()
    input_ids = _tokens((2, 6))
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()
    extra = 5
    padded_ids = torch.cat([input_ids, torch.zeros(2, extra, dtype=torch.long)], 1)
    padded_mask = torch.cat([attention_mask, torch.zeros(2, extra).bool()], 1)

    loss = model.compute_loss(Batch(input_ids, attention_mask)).loss
    padded_loss = model.compute_loss(Batch(padded_ids, padded_mask)).loss

    torch.testing.assert_close(padded_loss, loss)
    # The loss is per valid token: equal to the mean NLL over the 10 valid tokens.
    state = DiffusionState(
        x=torch.where(attention_mask, MASK_ID, input_ids),
        t=torch.ones(2),
        attention_mask=attention_mask,
    )
    log_probs = model.predict(state).log_probs
    assert log_probs is not None
    nll = -log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(loss, nll[attention_mask].mean())


def test_diffusion_loss_bits_is_diffusion_loss_over_ln2() -> None:
    model = _model()
    torch.manual_seed(0)

    out = model.compute_loss(Batch(input_ids=_tokens((4, 16))))

    assert set(out.metrics) == {"diffusion_loss", "diffusion_loss_bits"}
    torch.testing.assert_close(out.metrics["diffusion_loss"], out.loss.detach())
    torch.testing.assert_close(
        out.metrics["diffusion_loss_bits"], out.metrics["diffusion_loss"] / math.log(2)
    )


def _mean_loss(model: ComposedModel, batch: Batch, repeats: int = 16) -> float:
    torch.manual_seed(123)
    with torch.no_grad():
        return sum(model.compute_loss(batch).loss.item() for _ in range(repeats)) / (
            repeats
        )


def test_overfit_single_batch(
    randomize_parameters: Callable[[nn.Module], nn.Module],
) -> None:
    model = _model(hidden_size=32, num_layers=2)
    # The embedding and the output projection randomized, so that the starting
    # point does not depend on how a fresh TokenDenoiser initializes them.
    denoiser = model.denoiser
    assert isinstance(denoiser, TokenDenoiser)
    randomize_parameters(denoiser.embedding)
    randomize_parameters(denoiser.head)
    batch = Batch(input_ids=_tokens((4, 8)))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    initial = _mean_loss(model, batch)

    torch.manual_seed(0)
    for _ in range(200):
        optimizer.zero_grad()
        model.compute_loss(batch).loss.backward()
        optimizer.step()

    final = _mean_loss(model, batch)
    # Seeded run: about 2.37 -> 1.15 nats per token.
    assert final < 0.7 * initial


def test_loss_is_determined_by_generator() -> None:
    model = _model()
    batch = Batch(input_ids=_tokens((4, 16)))

    torch.manual_seed(0)
    first = model.compute_loss(batch, generator=torch.Generator().manual_seed(5))
    torch.manual_seed(1)  # a different global RNG state must not matter
    second = model.compute_loss(batch, generator=torch.Generator().manual_seed(5))
    other = model.compute_loss(batch, generator=torch.Generator().manual_seed(6))

    torch.testing.assert_close(first.loss, second.loss, rtol=0, atol=0)
    assert not torch.allclose(first.loss, other.loss)


def test_rejects_batch_without_valid_tokens() -> None:
    model = _model()
    batch = Batch(
        input_ids=_tokens((2, 4)), attention_mask=torch.zeros(2, 4, dtype=torch.bool)
    )

    with pytest.raises(ValueError, match="valid token"):
        model.compute_loss(batch)


def test_rejects_mask_token_in_input() -> None:
    model = _model()
    input_ids = _tokens((2, 4))
    input_ids[1, 2] = MASK_ID

    with pytest.raises(ValueError, match="mask token"):
        model.compute_loss(Batch(input_ids=input_ids))


def test_mask_token_at_padding_is_allowed() -> None:
    model = _model()
    input_ids = _tokens((2, 4))
    input_ids[0, 3] = MASK_ID
    attention_mask = torch.ones(2, 4, dtype=torch.bool)
    attention_mask[0, 3] = False

    out = model.compute_loss(Batch(input_ids=input_ids, attention_mask=attention_mask))

    assert torch.isfinite(out.loss)
