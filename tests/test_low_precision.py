"""The dtype boundary between the components and a low-precision network.

Corruption returns states in the clean state's dtype, so a bf16 or fp16
embedding stays in that dtype on its way to the network; the network
computes in its own dtype; probability normalisation and losses are computed
in float32. These tests run without autocast.
"""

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

from dlmkit.functional.gaussian import gaussian_corrupt
from dlmkit.objectives import ELFObjective, ELFState, GaussianX0Objective
from dlmkit.parameterizations import VelocityParameterization, X0Parameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.schedules import CosineGaussianSchedule, LinearGaussianSchedule
from dlmkit.types import DiffusionState

LOW = [torch.bfloat16, torch.float16]
VOCAB, DIM = 7, 4


def _ids() -> Tensor:
    return torch.randint(0, VOCAB, (3, 5), generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("dtype", LOW)
def test_gaussian_corrupt_keeps_the_dtype_of_the_clean_state(
    dtype: torch.dtype,
) -> None:
    x0 = torch.randn(2, 3, DIM).to(dtype)
    # float32 coefficients, as the time samplers produce them.
    alpha, sigma = torch.tensor([0.9, 0.4]), torch.tensor([0.43, 0.91])
    xt, noise = gaussian_corrupt(
        x0, alpha, sigma, generator=torch.Generator().manual_seed(1)
    )
    assert xt.dtype == dtype and noise.dtype == dtype
    # The coefficients multiply in float32 and the result is rounded once.
    expected = (alpha[:, None, None] * x0 + sigma[:, None, None] * noise).to(dtype)
    assert torch.equal(xt, expected)


@pytest.mark.parametrize("dtype", LOW)
def test_the_process_keeps_the_dtype_with_and_without_a_mask(
    dtype: torch.dtype,
) -> None:
    process = GaussianDiffusion(CosineGaussianSchedule())
    x0 = torch.randn(2, 3, DIM).to(dtype)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    for attention_mask in (None, mask):
        out = process.corrupt(
            x0, torch.tensor([0.3, 0.8]), attention_mask=attention_mask
        )
        assert out.state.x.dtype == dtype
        assert out.noise is not None and out.noise.dtype == dtype


def test_float32_and_float64_corruption_is_unchanged() -> None:
    for dtype in (torch.float32, torch.float64):
        x0 = torch.randn(2, 3, DIM, dtype=dtype)
        alpha, sigma = torch.tensor([0.9, 0.4]), torch.tensor([0.43, 0.91])
        xt, noise = gaussian_corrupt(
            x0, alpha, sigma, generator=torch.Generator().manual_seed(1)
        )
        assert xt.dtype == dtype
        assert torch.equal(xt, alpha[:, None, None] * x0 + sigma[:, None, None] * noise)


def test_a_float32_state_with_float64_coefficients_is_promoted_as_before() -> None:
    x0 = torch.randn(2, 3, DIM)
    alpha = torch.tensor([0.9, 0.4], dtype=torch.float64)
    sigma = torch.tensor([0.43, 0.91], dtype=torch.float64)
    xt, noise = gaussian_corrupt(
        x0, alpha, sigma, generator=torch.Generator().manual_seed(1)
    )
    assert xt.dtype == torch.float64 and noise.dtype == torch.float32
    assert torch.equal(xt, alpha[:, None, None] * x0 + sigma[:, None, None] * noise)


class _Recording(nn.Module):
    """Wraps a network and records the dtypes of the states it is given."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.embedding_dim = DIM
        self.seen: list[torch.dtype] = []

    def forward(self, state: DiffusionState) -> Tensor:
        self.seen.append(state.x.dtype)
        return self.inner(state)


@pytest.mark.parametrize("dtype", LOW)
def test_a_low_precision_embedding_model_trains_without_autocast(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    network = _Recording(EmbeddingDenoiser(Backbone(8, 1, 2), DIM).to(dtype))
    model = ComposedModel(
        process=GaussianDiffusion(CosineGaussianSchedule()),
        denoiser=network,
        parameterization=X0Parameterization(),
        objective=GaussianX0Objective(),
        representation=EmbeddingRepresentation(VOCAB, DIM).to(dtype),
    )
    out = model.compute_loss(Batch(_ids()), generator=torch.Generator().manual_seed(1))

    assert network.seen == [dtype]
    assert out.loss.dtype == torch.float32 and bool(torch.isfinite(out.loss))
    out.loss.backward()
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
        if p.requires_grad
    )


class _LowPrecisionLogits(EmbeddingRepresentation):
    """Returns the rounding logits in the table's dtype instead of float32."""

    def decode_logits(self, x: Tensor) -> Tensor:
        return super().decode_logits(x).to(self.embedding.weight.dtype)


def test_the_rounding_cross_entropy_is_computed_in_float32() -> None:
    torch.manual_seed(0)
    representation = _LowPrecisionLogits(VOCAB, DIM).to(torch.bfloat16)
    model = ComposedModel(
        process=GaussianDiffusion(CosineGaussianSchedule()),
        denoiser=EmbeddingDenoiser(Backbone(8, 1, 2), DIM).to(torch.bfloat16),
        parameterization=X0Parameterization(),
        objective=GaussianX0Objective(),
        representation=representation,
    )
    seen: list[Tensor] = []
    original = torch.nn.functional.cross_entropy

    def recording(logits: Tensor, *args: object, **kwargs: object) -> Tensor:
        seen.append(logits)
        return original(logits, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.nn.functional, "cross_entropy", recording)
        out = model.compute_loss(
            Batch(_ids()), generator=torch.Generator().manual_seed(1)
        )
    assert [logits.dtype for logits in seen] == [torch.float32]
    assert out.metrics["rounding_ce"].dtype == torch.float32


class _ELFLowPrecision(nn.Module):
    """A position-wise ELF stand-in whose parameters are in a low precision."""

    state_type = ELFState

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.linear = nn.Linear(DIM, DIM).to(dtype)
        self.seen: list[torch.dtype] = []

    def forward(self, state: DiffusionState) -> Tensor:
        assert isinstance(state, ELFState)
        self.seen += [state.x.dtype, state.self_condition.dtype]
        return self.linear(state.x + state.self_condition)


class _ELFRepresentation(nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.table = nn.Embedding(VOCAB, DIM).to(dtype)
        self.unembedding = nn.Linear(DIM, VOCAB).to(dtype)

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        return self.table(input_ids)

    def unembed_logits(self, y: Tensor) -> Tensor:
        return self.unembedding(y)

    def unembed(self, y: Tensor) -> Tensor:
        return self.unembed_logits(y).argmax(-1)


@pytest.mark.parametrize("dtype", LOW)
def test_a_low_precision_elf_model_trains_without_autocast(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    network = _ELFLowPrecision(dtype)
    representation = _ELFRepresentation(dtype)
    model = ComposedModel(
        process=GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        denoiser=network,
        parameterization=X0Parameterization(),
        objective=ELFObjective(decode_probability=0.5, self_condition_probability=1.0),
        representation=representation,
    )
    out = model.compute_loss(Batch(_ids()), generator=torch.Generator().manual_seed(2))

    assert set(network.seen) == {dtype}
    assert out.loss.dtype == torch.float32 and bool(torch.isfinite(out.loss))
    out.loss.backward()
    # The encoded data is detached, so the embedding table gets no gradient.
    trained = [*network.parameters(), *representation.unembedding.parameters()]
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in trained
    )


class _LinearRounding(nn.Module):
    """A representation whose rounding logits come from a linear layer, so
    that its input must be in the layer's dtype (no autocast)."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.embedding = nn.Embedding(VOCAB, DIM).to(dtype)
        self.head = nn.Linear(DIM, VOCAB).to(dtype)

    def encode(self, input_ids: Tensor) -> Tensor:
        return self.embedding(input_ids)

    def decode_logits(self, x: Tensor) -> Tensor:
        return self.head(x)

    def decode(self, x: Tensor) -> Tensor:
        return self.decode_logits(x).argmax(-1)


@pytest.mark.parametrize("dtype", LOW)
def test_a_low_precision_velocity_model_trains_without_autocast(
    dtype: torch.dtype,
) -> None:
    # VelocityParameterization computes x0 in float32; the objective hands it to the
    # representation in the representation's (the clean state's) dtype.
    torch.manual_seed(0)
    model = ComposedModel(
        process=GaussianDiffusion(LinearGaussianSchedule()),
        denoiser=EmbeddingDenoiser(Backbone(8, 1, 2), DIM).to(dtype),
        parameterization=VelocityParameterization(),
        objective=GaussianX0Objective(weighting="velocity"),
        representation=_LinearRounding(dtype),
    )
    out = model.compute_loss(Batch(_ids()), generator=torch.Generator().manual_seed(1))
    assert out.loss.dtype == torch.float32 and bool(torch.isfinite(out.loss))
    out.loss.backward()
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
    )


class _Float64Logits(EmbeddingRepresentation):
    def decode_logits(self, x: Tensor) -> Tensor:
        return super().decode_logits(x).double()


def test_float64_rounding_logits_keep_float64() -> None:
    torch.manual_seed(0)
    model = ComposedModel(
        process=GaussianDiffusion(CosineGaussianSchedule()),
        denoiser=EmbeddingDenoiser(Backbone(8, 1, 2), DIM),
        parameterization=X0Parameterization(),
        objective=GaussianX0Objective(),
        representation=_Float64Logits(VOCAB, DIM),
    )
    seen: list[Tensor] = []
    original = torch.nn.functional.cross_entropy

    def recording(logits: Tensor, *args: object, **kwargs: object) -> Tensor:
        seen.append(logits)
        return original(logits, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.nn.functional, "cross_entropy", recording)
        model.compute_loss(Batch(_ids()), generator=torch.Generator().manual_seed(1))
    assert [logits.dtype for logits in seen] == [torch.float64]


class _Float32Network(nn.Module):
    """An ELF stand-in that computes and returns float32 whatever its input."""

    state_type = ELFState

    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.linear = nn.Linear(DIM, DIM)

    def forward(self, state: DiffusionState) -> Tensor:
        assert isinstance(state, ELFState)
        return self.linear((state.x + state.self_condition).float())


@pytest.mark.parametrize("dtype", LOW)
def test_elf_hands_the_unembedding_the_clean_states_dtype(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    model = ComposedModel(
        process=GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        denoiser=_Float32Network(),
        parameterization=X0Parameterization(),
        objective=ELFObjective(decode_probability=0.5, self_condition_probability=1.0),
        representation=_ELFRepresentation(dtype),
    )
    out = model.compute_loss(Batch(_ids()), generator=torch.Generator().manual_seed(2))
    assert bool(torch.isfinite(out.loss))
    out.loss.backward()
