"""The ELF (Embedded Language Flows) objective, with stand-in components.

The denoiser and the representation here are small stand-ins whose outputs
are simple functions of their inputs, so that the loss can be recomputed by
hand from the states the objective hands ``model.predict``. The ELF network
and representation themselves are not part of this package.
Statistical tests fix their seeds and take their tolerances from the sample
size (Hoeffding's and the Dvoretzky-Kiefer-Wolfowitz inequality, both
``2 exp(-2 n eps^2)``).
"""

import math
from dataclasses import dataclass
from typing import TypedDict

import pytest
import torch
import torch.nn.functional as F
from doubles import Batch, ComposedModel, Denoiser
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.gaussian import (
    sample_elf_guidance_scale,
    sample_logit_normal,
)
from dlmkit.objectives.elf import ELFObjective, ELFState
from dlmkit.parameterizations.base import Parameterization
from dlmkit.parameterizations.velocity import VelocityParameterization
from dlmkit.parameterizations.x0 import X0Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.schedules.gaussian import (
    CosineGaussianSchedule,
    LinearGaussianSchedule,
)
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

VOCAB, DIM = 7, 3
FAILURE_PROBABILITY = 1e-6


def _tolerance(n: int) -> float:
    return math.sqrt(math.log(2 / FAILURE_PROBABILITY) / (2 * n))


class StandInDenoiser(Denoiser):
    """``a x + b self_condition + c omega + d (1 - t)``, plus ``e`` in a
    decoding row; every coefficient is a parameter."""

    state_type = ELFState

    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.coefficients = nn.Parameter(torch.tensor([0.5, 0.25, 0.1, -0.3, 0.7]))

    def forward(self, state: DiffusionState) -> Tensor:
        assert isinstance(state, ELFState)
        a, b, c, d, e = self.coefficients
        column = (slice(None), None, None)
        return (
            a * state.x
            + b * state.self_condition
            + c * state.guidance_scale[column]
            + d * (1 - state.t)[column]
            + e * state.decode.float()[column]
        )


class StandInRepresentation(nn.Module):
    """A fixed embedding table and a learned unembedding."""

    table: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = DIM
        table = torch.randn(VOCAB, DIM, generator=torch.Generator().manual_seed(0))
        self.register_buffer("table", table)
        self.unembedding = nn.Linear(DIM, VOCAB)
        self.masks: list[Tensor | None] = []

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        self.masks.append(attention_mask)
        return self.table[input_ids]

    def unembed_logits(self, y: Tensor) -> Tensor:
        return self.unembedding(y)

    def unembed(self, y: Tensor) -> Tensor:
        return self.unembed_logits(y).argmax(-1)


@dataclass
class Call:
    state: ELFState
    x0: Tensor
    grad_enabled: bool


class RecordingModel(ComposedModel):
    """Records each state given to ``predict`` and the prediction returned."""

    calls: list[Call]

    def predict(self, state: DiffusionState) -> Prediction:
        prediction = super().predict(state)
        assert isinstance(state, ELFState)
        assert prediction.x0 is not None
        self.__dict__.setdefault("calls", []).append(
            Call(state, prediction.x0.detach().clone(), torch.is_grad_enabled())
        )
        return prediction


def _model(objective: ELFObjective | None = None, **kwargs: object) -> RecordingModel:
    arguments: dict = {
        "process": GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        "denoiser": StandInDenoiser(),
        "parameterization": X0Parameterization(),
        "objective": ELFObjective() if objective is None else objective,
        "representation": StandInRepresentation(),
        **kwargs,
    }
    return RecordingModel(**arguments)


def _batch(batch: int, length: int, *, padded: bool = False) -> Batch:
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, VOCAB, (batch, length), generator=generator)
    mask = None
    if padded:
        lengths = torch.randint(1, length + 1, (batch,), generator=generator)
        mask = torch.arange(length)[None, :] < lengths[:, None]
    return Batch(input_ids=ids, attention_mask=mask)


def _loss(model: RecordingModel, batch: Batch, seed: int = 0) -> Tensor:
    model.__dict__["calls"] = []
    return model.compute_loss(batch, generator=torch.Generator().manual_seed(seed)).loss


# Construction.


def test_declarations() -> None:
    objective = ELFObjective()
    assert objective.state_type is ELFState
    assert objective.requires_prediction == ("x0",)


def test_defaults_are_the_published_settings() -> None:
    objective = ELFObjective()
    assert objective.decode_probability == 0.2
    assert objective.self_condition_probability == 0.5
    assert objective.min_time == 0.05
    assert (objective.time_mean, objective.time_std) == (1.5, 0.8)
    assert (objective.guidance_low, objective.guidance_high) == (0.5, 5.0)
    assert (objective.decode_signal_mean, objective.decode_signal_std) == (0.8, 0.8)
    assert objective.decode_noise_scale == 5.0


@pytest.mark.parametrize(
    "arguments",
    [
        {"decode_probability": -0.1},
        {"decode_probability": 1.5},
        {"self_condition_probability": math.nan},
        {"min_time": 0.0},
        {"time_std": 0.0},
        {"time_mean": math.inf},
        {"guidance_low": 2.0, "guidance_high": 1.0},
        {"guidance_low": -1.0},
        {"guidance_low": -0.5, "guidance_high": 1.0},
        {"guidance_low": 0.0},
        {"guidance_low": 1e-50},
        {"guidance_high": 1e39},
        {"decode_signal_std": -1.0},
        {"decode_noise_scale": 0.0},
    ],
)
def test_rejects_bad_settings(arguments: dict) -> None:
    with pytest.raises(ValueError):
        ELFObjective(**arguments)


def test_accepts_the_stand_in_components() -> None:
    _model()


def test_rejects_a_representation_that_cannot_unembed() -> None:
    class EncodeOnly(nn.Module):
        embedding_dim = DIM

        def encode(
            self, input_ids: Tensor, attention_mask: Tensor | None = None
        ) -> Tensor:
            return torch.zeros(*input_ids.shape, DIM)

    with pytest.raises(IncompatibleComponentsError, match="HasUnembedding"):
        _model(representation=EncodeOnly())
    with pytest.raises(IncompatibleComponentsError, match="HasUnembedding"):
        _model(representation=None)


def test_rejects_a_representation_that_cannot_encode() -> None:
    class UnembedOnly(nn.Module):
        embedding_dim = DIM

        def __init__(self) -> None:
            super().__init__()
            self.unembedding = nn.Linear(DIM, VOCAB)

        def unembed_logits(self, y: Tensor) -> Tensor:
            return self.unembedding(y)

        def unembed(self, y: Tensor) -> Tensor:
            return self.unembed_logits(y).argmax(-1)

    with pytest.raises(IncompatibleComponentsError, match="encode"):
        _model(representation=UnembedOnly())


class _UnembeddingOnly(nn.Module):
    """The stand-in representation without its encoder."""

    table: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.register_buffer("table", torch.randn(VOCAB, DIM))
        self.unembedding = nn.Linear(DIM, VOCAB)

    def unembed_logits(self, y: Tensor) -> Tensor:
        return self.unembedding(y)

    def unembed(self, y: Tensor) -> Tensor:
        return self.unembed_logits(y).argmax(-1)


def test_rejects_a_representation_whose_encode_takes_no_mask() -> None:
    # The objective calls encode(input_ids, attention_mask): an encoder that
    # takes the ids alone is refused when the model is assembled, not at the
    # first loss.
    class IdsOnly(_UnembeddingOnly):
        def encode(self, input_ids: Tensor) -> Tensor:
            return self.table[input_ids]

    with pytest.raises(IncompatibleComponentsError, match="HasEncodingWithMask"):
        _model(representation=IdsOnly())


def test_accepts_an_encode_with_variadic_arguments() -> None:
    class Variadic(_UnembeddingOnly):
        def encode(self, *args: Tensor | None) -> Tensor:
            ids = args[0]
            assert ids is not None
            return self.table[ids]

    _model(representation=Variadic())


def test_rejects_a_process_without_a_gaussian_schedule() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), mask_token_id=0)
    with pytest.raises(IncompatibleComponentsError, match="HasGaussianSchedule"):
        _model(process=process)


def test_rejects_a_schedule_that_is_not_linear() -> None:
    # The velocity (x - z) / max(t, min_time) is that of the straight path.
    with pytest.raises(IncompatibleComponentsError, match="LinearGaussianSchedule"):
        _model(process=GaussianDiffusion(CosineGaussianSchedule()))


def test_reassigning_a_component_is_checked() -> None:
    model = _model()
    with pytest.raises(IncompatibleComponentsError, match="LinearGaussianSchedule"):
        model.process = GaussianDiffusion(CosineGaussianSchedule())
    assert isinstance(model.process.schedule, LinearGaussianSchedule)


def test_guidance_bounds_at_the_boundary() -> None:
    # The guided target divides by omega: the bounds must keep it positive
    # after rounding to float32. The smallest positive float32 is accepted,
    # a value that rounds to zero is not; equal bounds give a constant scale.
    tiny = float(torch.finfo(torch.float32).smallest_normal)
    ELFObjective(guidance_low=tiny, guidance_high=1.0)
    with pytest.raises(ValueError, match="guidance_low"):
        ELFObjective(guidance_low=1e-46, guidance_high=1.0)
    objective = ELFObjective(guidance_low=2.0, guidance_high=2.0)
    model = _model(objective)
    _loss(model, _batch(8, 2))
    assert torch.equal(model.calls[-1].state.guidance_scale, torch.full((8,), 2.0))


class ShiftedX0(X0Parameterization):
    """Provides x0, but not the denoiser's output unchanged."""

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return Prediction(x0=raw + 1)


@pytest.mark.parametrize("parameterization", [VelocityParameterization(), ShiftedX0()])
def test_rejects_a_parameterization_other_than_x0_prediction(
    parameterization: Parameterization,
) -> None:
    # Both heads are read from the raw output: the denoising head is the
    # clean state and the decoding head the input of the unembedding.
    with pytest.raises(IncompatibleComponentsError, match="X0Parameterization"):
        _model(parameterization=parameterization)
    model = _model()
    with pytest.raises(IncompatibleComponentsError, match="X0Parameterization"):
        model.parameterization = parameterization
    assert type(model.parameterization) is X0Parameterization


class BentSchedule(LinearGaussianSchedule):
    """A subclass that changes the path."""

    def alpha(self, t: Tensor) -> Tensor:
        return (1 - t) ** 2


def test_rejects_a_subclass_of_the_linear_schedule() -> None:
    with pytest.raises(IncompatibleComponentsError, match="LinearGaussianSchedule"):
        _model(process=GaussianDiffusion(BentSchedule(noise_scale=2.0)))
    model = _model()
    with pytest.raises(IncompatibleComponentsError, match="LinearGaussianSchedule"):
        model.process = GaussianDiffusion(BentSchedule(noise_scale=2.0))
    assert type(model.process.schedule) is LinearGaussianSchedule


# The loss, recomputed from the states the objective hands predict.


def _split(calls: list[Call]) -> tuple[Call | None, Call | None, Call]:
    if len(calls) == 1:
        return None, None, calls[0]
    assert len(calls) == 3
    return calls[0], calls[1], calls[2]


def _expected_loss(model: RecordingModel, batch: Batch) -> tuple[Tensor, Tensor]:
    """The loss and the mask of guided rows, from the recorded calls."""
    uncond, cond, main = _split(model.calls)
    state = main.state
    representation = model.representation
    assert isinstance(representation, StandInRepresentation)
    x = representation.table[batch.input_ids]
    valid = (
        torch.ones_like(batch.input_ids, dtype=torch.bool)
        if batch.attention_mask is None
        else batch.attention_mask
    )
    decode = state.decode
    clip = state.t.clamp_min(0.05)[:, None, None]
    z = state.x
    target = (x - z) / clip
    guided = state.self_condition.abs().sum(dim=(1, 2)) > 0
    if uncond is not None:
        assert cond is not None
        rows = guided.nonzero().squeeze(1)
        omega = state.guidance_scale[rows][:, None, None]
        v_c = (cond.x0 - z[rows]) / clip[rows]
        v_u = (uncond.x0 - z[rows]) / clip[rows]
        target[rows] = target[rows] + (1 - 1 / omega) * (v_c - v_u)
    v_pred = (main.x0 - z) / clip
    mse = (v_pred - target).pow(2).mean(-1)
    logits = representation.unembedding(main.x0)
    ce = F.cross_entropy(logits.transpose(1, 2), batch.input_ids, reduction="none")
    per_token = torch.where(decode[:, None], ce, mse)
    total = torch.where(valid, per_token, 0.0).sum() / valid.sum()
    return total, guided


@pytest.mark.parametrize("padded", [False, True])
def test_loss_matches_the_hand_computation(padded: bool) -> None:
    model = _model()
    batch = _batch(16, 5, padded=padded)
    loss = _loss(model, batch, seed=3)
    expected, guided = _expected_loss(model, batch)
    torch.testing.assert_close(loss.detach(), expected, rtol=1e-6, atol=1e-6)
    # The seed gives rows of both branches and guided rows.
    decode = model.calls[-1].state.decode
    assert bool(decode.any()) and bool((~decode).any()) and bool(guided.any())


def test_the_guided_rows_use_two_passes_without_gradient() -> None:
    model = _model(ELFObjective(decode_probability=0.0, self_condition_probability=1.0))
    batch = _batch(4, 3)
    _loss(model, batch)
    uncond, cond, main = _split(model.calls)
    assert uncond is not None and cond is not None
    assert not uncond.grad_enabled and not cond.grad_enabled and main.grad_enabled
    # The first pass is conditioned on zero, the second on the first pass's
    # prediction, and the training pass on the first pass's prediction too.
    assert torch.equal(uncond.state.self_condition, torch.zeros_like(uncond.x0))
    assert torch.equal(cond.state.self_condition, uncond.x0)
    assert torch.equal(main.state.self_condition, uncond.x0)
    for call in (uncond, cond):
        assert torch.equal(call.state.x, main.state.x)
        assert torch.equal(call.state.t, main.state.t)
        assert torch.equal(call.state.guidance_scale, main.state.guidance_scale)
        assert not bool(call.state.decode.any())


def test_without_self_conditioning_there_is_one_pass() -> None:
    model = _model(ELFObjective(self_condition_probability=0.0))
    _loss(model, _batch(8, 3))
    assert len(model.calls) == 1
    assert torch.equal(
        model.calls[0].state.self_condition, torch.zeros_like(model.calls[0].x0)
    )


def test_decoding_rows() -> None:
    # Time 0 here (ELF's time 1, data), no self-conditioning, the guidance
    # scale as drawn, and the loss is the cross-entropy of the unembedding.
    model = _model(ELFObjective(decode_probability=1.0, self_condition_probability=1.0))
    batch = _batch(6, 4)
    loss = _loss(model, batch)
    assert len(model.calls) == 1
    state = model.calls[0].state
    assert bool(state.decode.all())
    assert torch.equal(state.t, torch.zeros(6))
    assert torch.equal(state.self_condition, torch.zeros_like(state.x))
    assert float(state.guidance_scale.min()) >= 0.5
    assert float(state.guidance_scale.max()) <= 5.0
    representation = model.representation
    assert isinstance(representation, StandInRepresentation)
    logits = representation.unembedding(model.calls[0].x0)
    expected = F.cross_entropy(logits.transpose(1, 2), batch.input_ids)
    torch.testing.assert_close(loss.detach(), expected)


def test_decoding_logits_come_from_the_decoding_head() -> None:
    # The cross-entropy reads the denoiser's own output for the decoding
    # rows, not a conversion of it.
    model = _model(ELFObjective(decode_probability=1.0))
    batch = _batch(6, 4)
    loss = _loss(model, batch)
    state = model.calls[0].state
    representation = model.representation
    assert isinstance(representation, StandInRepresentation)
    with torch.no_grad():
        raw = model.denoiser(state)
        logits = representation.unembedding(raw)
    expected = F.cross_entropy(logits.transpose(1, 2), batch.input_ids)
    torch.testing.assert_close(loss.detach(), expected)


def test_decoding_input_from_the_documented_draws() -> None:
    # Draw order: branch, self-conditioning, guidance, time, the process's
    # noise, lambda per position, the decoding noise.
    batch_size, length = 12, 5
    model = _model(ELFObjective(decode_probability=1.0, self_condition_probability=0.0))
    batch = _batch(batch_size, length)
    _loss(model, batch, seed=21)
    state = model.calls[0].state
    representation = model.representation
    assert isinstance(representation, StandInRepresentation)
    x = representation.table[batch.input_ids]
    generator = torch.Generator().manual_seed(21)
    torch.rand(batch_size, generator=generator)
    torch.rand(batch_size, generator=generator)
    torch.rand(batch_size, generator=generator)
    torch.randn(batch_size, generator=generator)
    torch.randn(batch_size, length, DIM, generator=generator)
    lam = torch.sigmoid(
        0.8 + 0.8 * torch.randn(batch_size, length, 1, generator=generator)
    )
    noise = torch.randn(batch_size, length, DIM, generator=generator)
    torch.testing.assert_close(state.x, lam * x + (1 - lam) * 5.0 * noise)


def test_every_parameter_takes_part_in_each_branch_alone() -> None:
    # A batch of one branch still connects every trainable parameter (with
    # a zero gradient where the branch does not use it), and the term that
    # connects them adds exactly nothing to the loss.
    for decode_probability, metric in ((0.0, "velocity_mse"), (1.0, "decode_ce")):
        model = _model(ELFObjective(decode_probability=decode_probability))
        output = model.compute_loss(
            _batch(6, 3), generator=torch.Generator().manual_seed(0)
        )
        assert torch.equal(output.loss.detach(), output.metrics[metric])
        output.loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, (decode_probability, name)
        representation = model.representation
        assert isinstance(representation, StandInRepresentation)
        if decode_probability == 0.0:
            weight_grad = representation.unembedding.weight.grad
            assert weight_grad is not None
            assert bool((weight_grad == 0).all())


def test_the_attention_mask_reaches_the_encoder_and_the_states() -> None:
    model = _model()
    batch = _batch(5, 4, padded=True)
    _loss(model, batch)
    representation = model.representation
    assert isinstance(representation, StandInRepresentation)
    assert representation.masks[-1] is batch.attention_mask
    for call in model.calls:
        assert call.state.attention_mask is not None


def test_metrics() -> None:
    model = _model()
    batch = _batch(16, 5)
    output = model.compute_loss(batch, generator=torch.Generator().manual_seed(3))
    assert set(output.metrics) == {"velocity_mse", "decode_ce"}
    for value in output.metrics.values():
        assert not value.requires_grad
        assert bool(torch.isfinite(value))
    # The loss is the token-weighted sum of the two branch means.
    decode = model.calls[-1].state.decode
    n_decode = int(decode.sum()) * 5
    n_denoise = int((~decode).sum()) * 5
    combined = (
        output.metrics["velocity_mse"] * n_denoise
        + output.metrics["decode_ce"] * n_decode
    ) / (n_decode + n_denoise)
    torch.testing.assert_close(output.loss.detach(), combined)


def test_a_branch_without_rows_has_a_zero_metric() -> None:
    model = _model(ELFObjective(decode_probability=0.0))
    output = model.compute_loss(
        _batch(4, 3), generator=torch.Generator().manual_seed(0)
    )
    assert float(output.metrics["decode_ce"]) == 0.0


def test_loss_backpropagates() -> None:
    model = _model()
    loss = _loss(model, _batch(16, 5), seed=3)
    loss.backward()
    denoiser = model.denoiser
    representation = model.representation
    assert isinstance(denoiser, StandInDenoiser)
    assert isinstance(representation, StandInRepresentation)
    assert denoiser.coefficients.grad is not None
    assert bool(denoiser.coefficients.grad.ne(0).all())
    assert representation.unembedding.weight.grad is not None


def test_rejects_a_batch_without_valid_tokens() -> None:
    model = _model()
    batch = Batch(
        input_ids=torch.zeros(2, 3, dtype=torch.long),
        attention_mask=torch.zeros(2, 3, dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="no valid token"):
        model.compute_loss(batch)


# Reproducibility and distributions.


def test_reproducible_with_a_generator() -> None:
    model = _model()
    batch = _batch(16, 5)
    first = _loss(model, batch, seed=5)
    first_states = [call.state for call in model.calls]
    second = _loss(model, batch, seed=5)
    assert torch.equal(first, second)
    for a, b in zip(first_states, (call.state for call in model.calls), strict=True):
        for name in ("x", "t", "decode", "self_condition", "guidance_scale"):
            assert torch.equal(getattr(a, name), getattr(b, name))
    other = _loss(model, batch, seed=6)
    assert not torch.equal(first, other)


def test_branch_and_self_conditioning_ratios() -> None:
    n = 20_000
    model = _model()
    _loss(model, _batch(n, 1), seed=7)
    uncond, _, main = _split(model.calls)
    assert uncond is not None
    decode = main.state.decode
    tolerance = _tolerance(n)
    assert abs(float(decode.float().mean()) - 0.2) <= tolerance
    # Self-conditioning is drawn for every row, with probability 0.5; the
    # guided rows are the denoising rows that drew it.
    denoising = int((~decode).sum())
    guided = uncond.state.x.shape[0]
    assert abs(guided / denoising - 0.5) <= _tolerance(denoising)


def test_time_distribution() -> None:
    # Denoising rows: t = sigmoid(1.5 + 0.8 n) (ELF's time sigmoid(N(-1.5,
    # 0.8^2)), reversed), without a floor: F(t) = Phi((logit(t) - 1.5) / 0.8).
    n = 20_000
    model = _model(ELFObjective(decode_probability=0.0, self_condition_probability=0.0))
    _loss(model, _batch(n, 1), seed=8)
    t = model.calls[0].state.t.double()
    points = torch.linspace(0.02, 0.98, 49, dtype=torch.float64)
    empirical = (t[None, :] <= points[:, None]).double().mean(dim=1)
    expected = 0.5 * (1 + torch.erf((torch.logit(points) - 1.5) / 0.8 / math.sqrt(2)))
    assert float((empirical - expected).abs().max()) <= _tolerance(n)


def test_guidance_scale_distribution() -> None:
    n = 20_000
    model = _model(ELFObjective(self_condition_probability=0.0))
    _loss(model, _batch(n, 1), seed=9)
    omega = model.calls[0].state.guidance_scale.double()
    assert float(omega.min()) >= 0.5 and float(omega.max()) <= 5.0
    points = torch.linspace(0.5, 5.0, 46, dtype=torch.float64)
    empirical = (omega[None, :] <= points[:, None]).double().mean(dim=1)
    expected = torch.log((1 + points) / 1.5) / math.log(4)
    assert float((empirical - expected).abs().max()) <= _tolerance(n)


def test_denoising_states_follow_the_process() -> None:
    # z = (1 - t) x + 2 t noise with standard normal noise: (z - (1 - t) x) /
    # (2 t) has mean 0 and variance 1.
    n = 4_000
    model = _model(ELFObjective(decode_probability=0.0, self_condition_probability=0.0))
    batch = _batch(n, 1)
    _loss(model, batch, seed=10)
    state = model.calls[0].state
    representation = model.representation
    assert isinstance(representation, StandInRepresentation)
    x = representation.table[batch.input_ids]
    t = state.t[:, None, None]
    noise = ((state.x - (1 - t) * x) / (2 * t)).double().flatten()
    # Standard errors of the mean and of the variance of n * DIM draws.
    m = noise.numel()
    assert abs(float(noise.mean())) <= 6 / math.sqrt(m)
    assert abs(float(noise.var()) - 1) <= 6 * math.sqrt(2 / m)


# --- Whether padded positions are masked in the denoiser's input ------------


def _mask_batch() -> Batch:
    # Rows of different valid lengths, right-padded.
    generator = torch.Generator().manual_seed(3)
    ids = torch.randint(0, VOCAB, (16, 6), generator=generator)
    lengths = torch.tensor([6, 2, 3, 4, 5, 1, 6, 3] * 2)
    mask = torch.arange(6)[None, :] < lengths[:, None]
    return Batch(input_ids=ids, attention_mask=mask)


def _with_padded_ids(batch: Batch, value: int) -> Batch:
    assert batch.attention_mask is not None
    ids = torch.where(batch.attention_mask, batch.input_ids, value)
    return Batch(input_ids=ids, attention_mask=batch.attention_mask)


class AttentionStandIn(Denoiser):
    """The stand-in plus one attention layer across positions, which leaves
    out the positions that ``state.attention_mask`` marks invalid."""

    state_type = ELFState

    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.position_wise = StandInDenoiser()
        self.query = nn.Linear(DIM, DIM)
        self.key = nn.Linear(DIM, DIM)
        self.value = nn.Linear(DIM, DIM)

    def forward(self, state: DiffusionState) -> Tensor:
        h = self.position_wise(state)
        scores = self.query(h) @ self.key(h).transpose(1, 2) / math.sqrt(DIM)
        if state.attention_mask is not None:
            scores = scores.masked_fill(~state.attention_mask[:, None, :], -torch.inf)
        return h + scores.softmax(-1) @ self.value(h)


def _attention_denoiser() -> AttentionStandIn:
    torch.manual_seed(4)
    network = AttentionStandIn()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
    return network


def _denoising_draws(
    objective: ELFObjective, batch: Batch, seed: int = 0
) -> tuple[Tensor, Tensor]:
    """The time and the process's noise, drawn in the objective's order: the
    branch of each row, its self-conditioning, its guidance scale, its time,
    then the noise of the whole ``[B, L, D]`` state."""
    generator = torch.Generator().manual_seed(seed)
    size = batch.input_ids.shape[0]
    torch.rand(size, generator=generator)
    torch.rand(size, generator=generator)
    sample_elf_guidance_scale(
        size,
        low=objective.guidance_low,
        high=objective.guidance_high,
        device=torch.device("cpu"),
        generator=generator,
    )
    t = sample_logit_normal(
        (size,),
        mean=objective.time_mean,
        std=objective.time_std,
        device=torch.device("cpu"),
        generator=generator,
    )
    noise = torch.randn((*batch.input_ids.shape, DIM), generator=generator)
    return t, noise


class _Branches(TypedDict, total=False):
    decode_probability: float
    self_condition_probability: float


SC_AND_DECODE: _Branches = {
    "decode_probability": 0.5,
    "self_condition_probability": 1.0,
}


def test_the_publishers_setting_noises_padded_positions_and_passes_no_mask() -> None:
    objective = ELFObjective(**SC_AND_DECODE, mask_padding_in_denoiser=False)
    model = _model(objective)
    batch = _mask_batch()
    assert batch.attention_mask is not None
    _loss(model, batch)
    calls = model.calls
    # Two passes without gradient for the self-conditioned rows, then the
    # training pass over every row, decoding rows included.
    assert len(calls) == 3
    assert [call.grad_enabled for call in calls] == [False, False, True]
    assert all(call.state.attention_mask is None for call in calls)
    decode = calls[2].state.decode
    assert bool(decode.any()) and bool((~decode).any())
    # The denoising input is noised at every position, padded ones included.
    representation = model.representation
    assert isinstance(representation, StandInRepresentation)
    x0 = representation.table[batch.input_ids]
    t, noise = _denoising_draws(objective, batch)
    expected = (1 - t)[:, None, None] * x0 + 2.0 * t[:, None, None] * noise
    rows = ~decode
    padded = ~batch.attention_mask
    assert torch.allclose(calls[2].state.x[rows], expected[rows], atol=1e-6)
    guided = rows.nonzero().squeeze(1)
    for call in calls[:2]:
        assert torch.allclose(call.state.x, expected[guided], atol=1e-6)
    assert not torch.allclose(
        calls[2].state.x[rows & padded.any(1)], x0[rows & padded.any(1)]
    )
    # Self-conditioning carries the first prediction everywhere, padded
    # positions included.
    assert torch.equal(calls[1].state.self_condition, calls[0].x0)
    assert torch.equal(calls[2].state.self_condition[guided], calls[0].x0)
    # The encoder still receives the validity mask.
    assert len(representation.masks) == 1
    assert representation.masks[0] is batch.attention_mask


def test_the_default_keeps_padded_positions_clean_and_passes_the_mask() -> None:
    objective = ELFObjective(**SC_AND_DECODE)
    assert objective.mask_padding_in_denoiser is True
    model = _model(objective)
    batch = _mask_batch()
    assert batch.attention_mask is not None
    _loss(model, batch)
    calls = model.calls
    assert len(calls) == 3
    representation = model.representation
    assert isinstance(representation, StandInRepresentation)
    x0 = representation.table[batch.input_ids]
    padded = ~batch.attention_mask
    decode = calls[2].state.decode
    rows = (~decode)[:, None] & padded
    assert torch.equal(calls[2].state.x[rows], x0[rows])
    guided = (~decode).nonzero().squeeze(1)
    for call in calls[:2]:
        mask = call.state.attention_mask
        assert mask is not None
        assert torch.equal(mask, batch.attention_mask[guided])
        assert torch.equal(call.state.x[padded[guided]], x0[guided][padded[guided]])
    assert calls[2].state.attention_mask is batch.attention_mask


# Losses recorded with the stand-in components on the batch above (seed 6 for
# the model, 0 for the draws): (loss, velocity_mse, decode_ce). The objective
# must keep giving them bit for bit.
EARLIER = {
    "stand-in": (
        "0x1.144a080000000p+1",
        "0x1.1a00ac0000000p+1",
        "0x1.ff440e0000000p+0",
    ),
    "stand-in, self-conditioning and decoding": (
        "0x1.17c2720000000p+1",
        "0x1.1b7a640000000p+1",
        "0x1.16ecbe0000000p+1",
    ),
}


def _earlier_case(name: str, objective: ELFObjective) -> tuple[str, str, str]:
    torch.manual_seed(6)
    model = _model(objective)
    output = model.compute_loss(
        _mask_batch(), generator=torch.Generator().manual_seed(0)
    )
    return (
        float(output.loss.item()).hex(),
        float(output.metrics["velocity_mse"].item()).hex(),
        float(output.metrics["decode_ce"].item()).hex(),
    )


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("stand-in", {}),
        ("stand-in, self-conditioning and decoding", SC_AND_DECODE),
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_the_default_is_the_earlier_objective_bit_for_bit(
    name: str, settings: _Branches, explicit: bool
) -> None:
    options = {"mask_padding_in_denoiser": True} if explicit else {}
    assert _earlier_case(name, ELFObjective(**settings, **options)) == EARLIER[name]


@pytest.mark.parametrize("masked", [True, False])
def test_both_losses_leave_out_padded_positions_either_way(masked: bool) -> None:
    # The stand-in denoiser is position-wise, so a padded position can reach
    # the loss only through its own terms; they are left out either way.
    objective = ELFObjective(**SC_AND_DECODE, mask_padding_in_denoiser=masked)
    batch = _mask_batch()
    torch.manual_seed(6)
    first = _loss(_model(objective), _with_padded_ids(batch, 0))
    torch.manual_seed(6)
    second = _loss(_model(objective), _with_padded_ids(batch, VOCAB - 1))
    assert torch.equal(first, second)


def test_with_attention_padded_positions_reach_valid_ones_unless_masked() -> None:
    # With an attention-based denoiser, a valid position's prediction depends
    # on the padded positions when they are not masked (the publishers'
    # training) and does not when they are; the loss terms of padded
    # positions are left out in both cases.
    batch = _mask_batch()
    losses = {}
    for masked in (True, False):
        objective = ELFObjective(**SC_AND_DECODE, mask_padding_in_denoiser=masked)
        losses[masked] = [
            _loss(
                _model(objective, denoiser=_attention_denoiser()),
                _with_padded_ids(batch, v),
            )
            for v in (0, VOCAB - 1)
        ]
    assert torch.equal(losses[True][0], losses[True][1])
    assert not torch.equal(losses[False][0], losses[False][1])


def test_the_padding_option_must_be_a_bool() -> None:
    with pytest.raises(TypeError, match="mask_padding_in_denoiser"):
        ELFObjective(mask_padding_in_denoiser=1)  # ty: ignore[invalid-argument-type]
