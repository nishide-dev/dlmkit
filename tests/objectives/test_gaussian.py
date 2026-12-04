"""Tests for the Gaussian embedding diffusion objective."""

import math
from collections.abc import Callable

import pytest
import torch
from doubles import (
    Backbone,
    Batch,
    ComposedModel,
    EmbeddingDenoiser,
    EmbeddingRepresentation,
)
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.objectives.gaussian import GaussianX0Objective
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.parameterizations.x0 import X0Parameterization
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.schedules.gaussian import CosineGaussianSchedule
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.schedules.time_samplers import UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction

VOCAB_SIZE = 8
DIM = 16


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
    normalize: bool = True,
    rounding_weight: float = 1.0,
    hidden_size: int = 16,
    num_layers: int = 1,
) -> ComposedModel:
    torch.manual_seed(0)
    backbone = Backbone(hidden_size=hidden_size, num_layers=num_layers, num_heads=2)
    time_sampler = None if t is None else _FixedTimeSampler(t)
    return ComposedModel(
        process=GaussianDiffusion(CosineGaussianSchedule()),
        denoiser=EmbeddingDenoiser(backbone, embedding_dim=DIM),
        parameterization=X0Parameterization(),
        objective=GaussianX0Objective(
            rounding_weight=rounding_weight, time_sampler=time_sampler
        ),
        representation=EmbeddingRepresentation(VOCAB_SIZE, DIM, normalize=normalize),
    )


def _representation(model: ComposedModel) -> EmbeddingRepresentation:
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    return representation


def _tokens(shape: tuple[int, ...], seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB_SIZE, shape, generator=generator)


def _loss(model: ComposedModel, batch: Batch, seed: int = 0) -> Tensor:
    return model.compute_loss(batch, generator=torch.Generator().manual_seed(seed)).loss


def test_objective_and_decode_share_embedding() -> None:
    model = _model()
    representation = _representation(model)
    batch = Batch(input_ids=_tokens((2, 8)))
    x = torch.randn(2, 8, DIM, generator=torch.Generator().manual_seed(1))
    loss, decoded = _loss(model, batch), representation.decode(x)

    # Changing the one table changes both what the objective trains on and what
    # decode returns.
    with torch.no_grad():
        representation.embedding.weight.copy_(
            torch.randn(VOCAB_SIZE, DIM, generator=torch.Generator().manual_seed(2))
        )

    assert not torch.allclose(_loss(model, batch), loss)
    assert not torch.equal(representation.decode(x), decoded)
    # The representation's table is the only one in the model, and the loss
    # trains it.
    tables = [m for m in model.modules() if isinstance(m, nn.Embedding)]
    assert tables == [representation.embedding]
    model.zero_grad()
    _loss(model, batch).backward()
    grad = representation.embedding.weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_objective_uses_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(rounding_weight=0.5)
    batch = Batch(input_ids=_tokens((4, 16)))
    original = _loss(model, batch)
    seen: list[DiffusionState] = []

    def zero_predict(state: DiffusionState) -> Prediction:
        seen.append(state)
        return Prediction(x0=torch.zeros_like(state.x))

    def fail(state: DiffusionState) -> Tensor:
        raise AssertionError("the objective called the denoiser directly")

    monkeypatch.setattr(model, "predict", zero_predict)
    monkeypatch.setattr(model.denoiser, "forward", fail)
    out = model.compute_loss(batch, generator=torch.Generator().manual_seed(0))

    (state,) = seen
    assert state.x.shape == (4, 16, DIM)
    assert not torch.allclose(out.loss, original)
    # Normalized embeddings have norm sqrt(D), so predicting zero costs exactly
    # 1 per coordinate, and zero is equally far from every embedding, so the
    # rounding loss is log V.
    torch.testing.assert_close(out.metrics["mse"], torch.tensor(1.0))
    torch.testing.assert_close(
        out.metrics["rounding_ce"], torch.tensor(math.log(VOCAB_SIZE))
    )
    torch.testing.assert_close(out.loss, torch.tensor(1 + 0.5 * math.log(VOCAB_SIZE)))


def test_loss_normalization_with_padding(
    randomize_parameters: Callable[[nn.Module], nn.Module],
) -> None:
    # At t = 0, sigma = 0: the corruption is deterministic, so only the
    # normalization is tested.
    model = _model(t=0.0)
    randomize_parameters(model.denoiser)
    model.eval()
    input_ids = _tokens((2, 6))
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()
    extra = 5
    padded_ids = torch.cat([input_ids, torch.zeros(2, extra, dtype=torch.long)], 1)
    padded_mask = torch.cat([attention_mask, torch.zeros(2, extra).bool()], 1)

    out = model.compute_loss(Batch(input_ids, attention_mask))
    padded = model.compute_loss(Batch(padded_ids, padded_mask))

    torch.testing.assert_close(padded.loss, out.loss)
    # Each term is a mean over the 10 valid tokens.
    representation = _representation(model)
    x0 = representation.encode(input_ids)
    state = DiffusionState(x=x0, t=torch.zeros(2), attention_mask=attention_mask)
    x0_pred = model.predict(state).x0
    assert x0_pred is not None
    mse = ((x0_pred - x0) ** 2).mean(-1)[attention_mask].mean()
    ce = nn.functional.cross_entropy(
        representation.decode_logits(x0_pred)[attention_mask],
        input_ids[attention_mask],
    )
    torch.testing.assert_close(out.metrics["mse"], mse)
    torch.testing.assert_close(out.metrics["rounding_ce"], ce)
    torch.testing.assert_close(out.loss, mse + ce)


def _mean_loss(model: ComposedModel, batch: Batch, repeats: int = 16) -> float:
    with torch.no_grad():
        return sum(_loss(model, batch, seed=100 + i).item() for i in range(repeats)) / (
            repeats
        )


def _train(model: ComposedModel, batch: Batch, steps: int, lr: float) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(0)
    for _ in range(steps):
        optimizer.zero_grad()
        model.compute_loss(batch, generator=generator).loss.backward()
        optimizer.step()


def test_overfit_single_batch() -> None:
    model = _model(hidden_size=32, num_layers=2)
    batch = Batch(input_ids=_tokens((4, 8)))
    initial = _mean_loss(model, batch)

    _train(model, batch, steps=200, lr=3e-3)

    final = _mean_loss(model, batch)
    # Seeded run: about 4.59 -> 0.64.
    assert final < 0.7 * initial


def _min_pairwise_distance(model: ComposedModel) -> float:
    representation = _representation(model)
    with torch.no_grad():
        table = representation.encode(torch.arange(VOCAB_SIZE))
        distances = torch.cdist(table, table)
    distances.fill_diagonal_(torch.inf)
    return distances.min().item()


@pytest.mark.parametrize("rounding_weight", [1.0, 0.0])
def test_embeddings_do_not_collapse(rounding_weight: float) -> None:
    # Without the rounding loss (weight 0) only the detached target keeps the
    # squared error from pulling the embeddings together; with it, the rounding
    # loss alone already keeps them apart.
    model = _model(hidden_size=32, num_layers=2, rounding_weight=rounding_weight)
    batch = Batch(input_ids=_tokens((8, 16)))
    initial = _min_pairwise_distance(model)

    _train(model, batch, steps=300, lr=1e-2)

    final = _min_pairwise_distance(model)
    # The distances are on the scale of the unit noise, so a collapse shows as
    # a value near zero. Seeded runs: weight 1, about 3.8 -> 5.0; weight 0,
    # about 3.8 -> 4.4. With a target that is not detached, weight 0
    # collapses to about 0.006, which this assertion catches.
    assert final > 0.5 * initial


@pytest.mark.parametrize("t", [0.0, 1.0])
def test_loss_is_finite_at_time_boundaries(t: float) -> None:
    # Unlike the MDLM weight, nothing in this loss divides by a function of t:
    # at t = 0 the state is the clean embedding and the loss stays finite.
    model = _model(t=t)
    batch = Batch(input_ids=_tokens((4, 8)))

    out = model.compute_loss(batch)

    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_incompatible_components_rejected() -> None:
    backbone = Backbone(hidden_size=16, num_layers=1, num_heads=2)

    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        ComposedModel(
            process=GaussianDiffusion(CosineGaussianSchedule()),
            denoiser=EmbeddingDenoiser(backbone, embedding_dim=DIM),
            parameterization=SUBSParameterization(),
            objective=MDLMObjective(),
        )


def test_gaussian_objective_rejects_masked_process() -> None:
    # MaskedDiffusion has a `schedule` attribute, but not a Gaussian one.
    backbone = Backbone(hidden_size=16, num_layers=1, num_heads=2)

    with pytest.raises(IncompatibleComponentsError, match="HasGaussianSchedule"):
        ComposedModel(
            process=MaskedDiffusion(LogLinearInterpolatingSchedule(), VOCAB_SIZE - 1),
            denoiser=EmbeddingDenoiser(backbone, embedding_dim=DIM),
            parameterization=X0Parameterization(),
            objective=GaussianX0Objective(),
            representation=EmbeddingRepresentation(VOCAB_SIZE, DIM),
        )


class _RepresentationWithoutRounding(nn.Module):
    """Embeds and rounds to tokens, but gives no rounding logits."""

    embedding_dim = DIM

    def encode(self, input_ids: Tensor) -> Tensor:
        raise NotImplementedError

    def decode(self, x: Tensor) -> Tensor:
        raise NotImplementedError


def test_gaussian_objective_rejects_representation_without_rounding_logits() -> None:
    backbone = Backbone(hidden_size=16, num_layers=1, num_heads=2)

    with pytest.raises(IncompatibleComponentsError, match="HasTokenEncoding") as info:
        ComposedModel(
            process=GaussianDiffusion(CosineGaussianSchedule()),
            denoiser=EmbeddingDenoiser(backbone, embedding_dim=DIM),
            parameterization=X0Parameterization(),
            objective=GaussianX0Objective(),
            representation=_RepresentationWithoutRounding(),
        )
    assert "method 'decode_logits' is missing" in str(info.value)


def test_gaussian_objective_requires_representation() -> None:
    backbone = Backbone(hidden_size=16, num_layers=1, num_heads=2)

    with pytest.raises(IncompatibleComponentsError, match="representation"):
        ComposedModel(
            process=GaussianDiffusion(CosineGaussianSchedule()),
            denoiser=EmbeddingDenoiser(backbone, embedding_dim=DIM),
            parameterization=X0Parameterization(),
            objective=GaussianX0Objective(),
        )


def test_loss_is_determined_by_generator() -> None:
    model = _model()
    batch = Batch(input_ids=_tokens((4, 16)))

    torch.manual_seed(0)
    first = _loss(model, batch, seed=5)
    torch.manual_seed(1)  # a different global RNG state must not matter
    second = _loss(model, batch, seed=5)
    other = _loss(model, batch, seed=6)

    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert not torch.allclose(first, other)


def test_rejects_batch_without_valid_tokens() -> None:
    model = _model()
    batch = Batch(
        input_ids=_tokens((2, 4)), attention_mask=torch.zeros(2, 4, dtype=torch.bool)
    )

    with pytest.raises(ValueError, match="valid token"):
        model.compute_loss(batch)


@pytest.mark.parametrize(
    ("rounding_weight", "shown"),
    [(-1.0, "-1.0"), (-1e-9, "-1e-09"), (math.nan, "nan"), (math.inf, "inf")],
)
def test_rejects_rounding_weight_that_is_negative_or_not_finite(
    rounding_weight: float, shown: str
) -> None:
    with pytest.raises(
        ValueError, match=rf"rounding_weight must be finite and at least 0, got {shown}"
    ):
        GaussianX0Objective(rounding_weight=rounding_weight)


@pytest.mark.parametrize("rounding_weight", ["1.0", None])
def test_rejects_rounding_weight_that_is_not_a_number(rounding_weight: object) -> None:
    with pytest.raises(TypeError, match=r"rounding_weight must be a real number"):
        GaussianX0Objective(rounding_weight=rounding_weight)  # ty: ignore[invalid-argument-type]  # the wrong type is the test


@pytest.mark.parametrize("rounding_weight", [0.0, 0, 2, 0.5, torch.tensor(0.5)])
def test_accepts_finite_nonnegative_rounding_weight(rounding_weight: object) -> None:
    # Kept as given, so the loss is computed exactly as before the check.
    objective = GaussianX0Objective(rounding_weight=rounding_weight)  # ty: ignore[invalid-argument-type]  # a tensor or int worked before the check

    assert objective.rounding_weight is rounding_weight


@pytest.mark.parametrize("rounding_weight", [True, False])
def test_accepts_bool_rounding_weight_on_purpose(rounding_weight: bool) -> None:
    # A bool weight worked before the check (True * ce == ce, False drops the
    # rounding loss) and gives a correct loss, so the check does not reject it.
    objective = GaussianX0Objective(rounding_weight=rounding_weight)

    assert objective.rounding_weight is rounding_weight
