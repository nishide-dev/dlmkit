"""Tests for ``LogScoreParameterization``: the network's output read as a log-score.

At the positions that use the score (valid, ``pi_{x_t} > 0``) the entry ``y
!= x_t`` is ``raw_y + c_t`` and the diagonal is 0; elsewhere the filler of
``log_score_from_x0`` (0 at ``x_t``, ``-inf`` elsewhere), with no gradient to
``raw``. ``c_t = 0``, or with ``scale_by_noise=True`` ``log a_t - log(V - 1)``
from the schedule in float64: the reference's ``-log(e^sigma_bar - 1) - log(V
- 1)`` with ``alpha_t = e^-sigma_bar``.

End to end. The model's loss in float32, and under
CPU bf16 autocast, is compared with a float64 reference computed here from
the same raw output (recorded with a hook), with the literal definition of the
score entropy. Tolerance, per sequence, before the division by the number of
tokens: the float32 rounding of ``raw + c_t`` moves ``log s_y`` by up to ``2
u32 (|raw_y| + |c_t|)`` (the rounding of ``c_t`` to float32 and of the sum),
and the term by ``|s_y - r_y|`` times that; the function's own rounding is
``k (V + L) u32`` times the magnitudes ``s_y + r_y (1 + |log s_y| + |log
r_y|)``, the budget of the function's tests (``k = 4``, chosen there from
measurements). Both are weighted by the rate ``sigma pi_{x_t}`` and summed over
the ``V - 1`` terms and the positions.
"""

import math

import pytest
import torch
from doubles import Backbone, Batch, ComposedModel, TokenDenoiser
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import score_entropy_from_log_score
from dlmkit.functional.masked import masked_nll, mdlm_weight
from dlmkit.objectives.score_entropy import ScoreEntropyObjective
from dlmkit.parameterizations import LogScoreParameterization
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.protocols import HasInterpolatingMarginal, HasMaskingSchedule
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.schedules.time_samplers import TimeSampler
from dlmkit.types import DiffusionState

F64 = torch.float64
U32 = 2.0**-24
VOCAB_SIZE = 6  # uniform's V; absorbing adds the mask
MASK_ID = VOCAB_SIZE
K_ERROR = 4


def _masked(eps: float = 1e-3) -> MaskedDiffusion:
    return MaskedDiffusion(LogLinearInterpolatingSchedule(eps=eps), MASK_ID)


def _uniform(eps: float = 1e-3) -> UniformDiffusion:
    return UniformDiffusion(LogLinearInterpolatingSchedule(eps=eps), VOCAB_SIZE)


def _raw(shape: tuple[int, ...], seed: int = 0) -> Tensor:
    return 2 * torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def test_declarations() -> None:
    plain = LogScoreParameterization()
    assert plain.provides == ("log_score",)
    assert plain.requires == (HasInterpolatingMarginal,)
    assert plain.guarantees == ("positionwise",)
    assert plain.scale_by_noise is False
    scaled = LogScoreParameterization(scale_by_noise=True)
    assert scaled.requires == (HasInterpolatingMarginal, HasMaskingSchedule)
    # Declared on the instance: the class and other instances keep theirs.
    assert LogScoreParameterization.requires == (HasInterpolatingMarginal,)
    assert plain.requires == (HasInterpolatingMarginal,)
    assert list(scaled.parameters()) == [] and scaled.state_dict() == {}


def test_scale_by_noise_is_keyword_only_and_boolean() -> None:
    with pytest.raises(TypeError):
        LogScoreParameterization(True)  # ty: ignore[too-many-positional-arguments]  # the keyword is required
    with pytest.raises(TypeError, match="scale_by_noise must be a bool"):
        LogScoreParameterization(scale_by_noise=1)  # ty: ignore[invalid-argument-type]  # a wrong type on purpose


@pytest.mark.parametrize("scale_by_noise", [False, True])
def test_filler_diagonal_and_gradients(scale_by_noise: bool) -> None:
    # Absorbing: the masked positions read raw (y != x_t), with the diagonal
    # 0; the unmasked and ignored positions get the filler, which does not
    # read raw (NaN there is harmless) and passes no gradient.
    process = _masked()
    xt = torch.tensor([[MASK_ID, 2, MASK_ID, 4]])
    mask = torch.tensor([[True, True, True, False]])
    raw = _raw((1, 4, VOCAB_SIZE + 1))
    raw[0, 1] = math.nan
    raw[0, 3] = math.nan
    raw.requires_grad_(True)
    state = DiffusionState(x=xt, t=torch.tensor([0.4]), attention_mask=mask)
    parameterization = LogScoreParameterization(scale_by_noise=scale_by_noise)

    log_score = parameterization(raw, state, process=process).log_score
    assert log_score is not None
    (gradient,) = torch.autograd.grad(log_score.nansum(), raw)
    log_score = log_score.detach()

    assert log_score.dtype == torch.float32
    for i in (1, 3):
        filler = torch.full((VOCAB_SIZE + 1,), -math.inf)
        filler[xt[0, i]] = 0.0
        assert torch.equal(log_score[0, i], filler)
        assert bool((gradient[0, i] == 0).all())
    for i in (0, 2):
        assert float(log_score[0, i, MASK_ID]) == 0.0
        assert float(gradient[0, i, MASK_ID]) == 0.0
        offset = log_score[0, i, :MASK_ID] - raw[0, i, :MASK_ID].detach()
        assert torch.allclose(offset, offset[:1].expand_as(offset))
        assert bool((gradient[0, i, :MASK_ID] == 1).all())


def test_uniform_reads_every_valid_position() -> None:
    xt = torch.tensor([[0, 3, 5]])
    raw = _raw((1, 3, VOCAB_SIZE))
    state = DiffusionState(x=xt, t=torch.tensor([0.7]))
    log_score = LogScoreParameterization()(raw, state, process=_uniform()).log_score
    assert log_score is not None
    expected = raw.clone()
    expected[0, torch.arange(3), xt[0]] = 0.0
    assert torch.equal(log_score, expected)


@pytest.mark.parametrize("t", [1e-12, 1e-6, 1e-3, 0.3, 1.0])
def test_the_scale_is_the_reference_form_also_at_small_times(t: float) -> None:
    # c_t = log a_t - log(V - 1) from alpha and one_minus_alpha in float64
    # equals -log(expm1(sigma_bar)) - log(V - 1); at t = 1e-12, 1 - alpha
    # computed by a subtraction would have lost every digit.
    process = _masked(eps=1e-3)
    xt = torch.full((1, 2), MASK_ID)
    raw = torch.zeros(1, 2, VOCAB_SIZE + 1)
    state = DiffusionState(x=xt, t=torch.tensor([t], dtype=F64))
    log_score = LogScoreParameterization(scale_by_noise=True)(
        raw, state, process=process
    ).log_score
    assert log_score is not None
    t64 = torch.tensor([t], dtype=F64)
    sigma_bar = -process.schedule.alpha(t64).log()
    if t < 1e-9:
        # alpha rounds to 1 in float64 here; sigma_bar from one_minus_alpha.
        sigma_bar = -torch.log1p(-process.schedule.one_minus_alpha(t64))
    reference = -torch.expm1(sigma_bar).log() - math.log(VOCAB_SIZE)
    assert float(log_score[0, 0, 0]) == pytest.approx(float(reference), rel=U32)


def test_a_time_with_alpha_or_one_minus_alpha_zero_is_rejected() -> None:
    xt = torch.full((2, 2), MASK_ID)
    raw = torch.zeros(2, 2, VOCAB_SIZE + 1)
    scaled = LogScoreParameterization(scale_by_noise=True)
    for t, process in ((0.0, _masked()), (1.0, _masked(eps=0.0))):
        state = DiffusionState(x=xt, t=torch.tensor([0.5, t]))
        with pytest.raises(ValueError, match=r"\[1\]"):
            scaled(raw, state, process=process)
    # Without the scale no schedule quantity is used.
    state = DiffusionState(x=xt, t=torch.tensor([0.5, 0.0]))
    assert (
        LogScoreParameterization()(raw, state, process=_masked()).log_score is not None
    )


def test_float32_also_under_autocast() -> None:
    xt = torch.tensor([[MASK_ID, 1]])
    raw = _raw((1, 2, VOCAB_SIZE + 1)).to(torch.bfloat16)
    state = DiffusionState(x=xt, t=torch.tensor([0.5]))
    for scale in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            log_score = LogScoreParameterization(scale_by_noise=scale)(
                raw, state, process=_masked()
            ).log_score
        assert log_score is not None and log_score.dtype == torch.float32


def test_scale_by_noise_rejects_a_uniform_process_at_construction() -> None:
    with pytest.raises(IncompatibleComponentsError, match="HasMaskingSchedule"):
        ComposedModel(
            process=_uniform(),
            denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
            parameterization=LogScoreParameterization(scale_by_noise=True),
            objective=ScoreEntropyObjective(score_from="log_score"),
        )


# --- End to end: the model's loss against a float64 reference -----------------------


def _backbone() -> Backbone:
    torch.manual_seed(0)
    return Backbone(hidden_size=16, num_layers=1, num_heads=2)


class _Times(TimeSampler):
    def __init__(self, t: list[float]) -> None:
        self.t = t

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return torch.tensor(self.t, device=device)


TIMES = [1e-3, 0.02, 0.3, 0.6, 0.9, 1.0]


def _model(process: str, scale_by_noise: bool) -> ComposedModel:
    if process == "absorbing":
        component, size = _masked(), VOCAB_SIZE + 1
    else:
        component, size = _uniform(), VOCAB_SIZE
    model = ComposedModel(
        process=component,
        denoiser=TokenDenoiser(_backbone(), size),
        parameterization=LogScoreParameterization(scale_by_noise=scale_by_noise),
        objective=ScoreEntropyObjective(_Times(TIMES), score_from="log_score"),
    )
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
    return model


def _reference(
    model: ComposedModel,
    raw: Tensor,
    state: DiffusionState,
    x0: Tensor,
    scale_by_noise: bool,
) -> tuple[float, float]:
    """The loss in float64 from the recorded raw output, and its tolerance."""
    process = model.process
    assert isinstance(process, MaskedDiffusion | UniformDiffusion)
    size = raw.shape[-1]
    absorbing = isinstance(process, MaskedDiffusion)
    t = state.t.double()
    alpha = process.schedule.alpha(t)
    one_minus_alpha = process.schedule.one_minus_alpha(t)
    alpha_prime = process.schedule.alpha_prime(t)
    raw64 = raw.double()
    c = torch.zeros_like(t)
    if scale_by_noise:
        c = alpha.log() - one_minus_alpha.log() - math.log(size - 1)
    log_s = raw64 + c[:, None, None]
    states = torch.arange(size)
    if absorbing:
        pi = (states == MASK_ID).double()
    else:
        pi = torch.full((size,), 1 / size, dtype=F64)
    xt = state.x
    q = (
        alpha[:, None, None] * (x0[..., None] == states)
        + one_minus_alpha[:, None, None] * pi
    )
    r = q / q.gather(-1, xt[..., None])
    s = log_s.exp()
    log_r = torch.where(r > 0, r, 1.0).log()
    terms = torch.where(r > 0, s - r * log_s + r * log_r - r, s)
    off = xt[..., None] != states
    rate = (-alpha_prime / alpha)[:, None] * pi[xt]
    used = rate > 0
    value = torch.where(used, rate * torch.where(off, terms, 0.0).sum(-1), 0.0).sum()
    magnitude = s + r * (1 + log_s.abs() + log_r.abs())
    input_error = (s - r).abs() * 2 * U32 * (raw64.abs() + c.abs()[:, None, None])
    budget = K_ERROR * (size + xt.shape[1]) * U32 * magnitude + input_error
    budget = torch.where(used, rate * torch.where(off, budget, 0.0).sum(-1), 0.0)
    tokens = x0.numel()
    return float(value) / tokens, float(budget.sum()) / tokens


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize(
    ("process", "scale_by_noise"),
    [("absorbing", False), ("absorbing", True), ("uniform", False)],
)
def test_the_model_loss_matches_a_float64_reference(
    process: str, scale_by_noise: bool, autocast: bool
) -> None:
    # The assembled model's loss against the float64 reference (and, with
    # the scaled output, the closed form of the scaled absorbing score).
    model = _model(process, scale_by_noise)
    data_vocab = VOCAB_SIZE
    x0 = torch.randint(
        0, data_vocab, (len(TIMES), 10), generator=torch.Generator().manual_seed(2)
    )
    seen: list[tuple[Tensor, DiffusionState]] = []

    def record(module: nn.Module, inputs: tuple, output: Tensor) -> None:
        seen.append((output.detach(), inputs[0]))

    handle = model.denoiser.register_forward_hook(record)
    generator = torch.Generator().manual_seed(3)
    if autocast:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model.compute_loss(Batch(input_ids=x0), generator=generator)
    else:
        out = model.compute_loss(Batch(input_ids=x0), generator=generator)
    handle.remove()
    raw, state = seen[0]
    assert raw.dtype == (torch.bfloat16 if autocast else torch.float32)
    assert out.loss.dtype == torch.float32

    expected, tolerance = _reference(model, raw, state, x0, scale_by_noise)
    loss = out.loss.item()
    assert abs(loss - expected) <= tolerance, (loss - expected, tolerance)
    assert tolerance < 1e-3 * abs(expected)


def test_the_scaled_absorbing_loss_with_normalized_scores_is_mdlm() -> None:
    # The closed form of the scaled absorbing score, through the
    # parameterization: with raw = log e + log
    # (V - 1) and e normalized over the clean tokens, the integrand is MDLM's.
    process = _masked()
    x0 = torch.randint(
        0, MASK_ID, (len(TIMES), 8), generator=torch.Generator().manual_seed(4)
    )
    t = torch.tensor(TIMES)
    xt = process.corrupt(x0, t, generator=torch.Generator().manual_seed(5)).state.x
    log_e = _raw((len(TIMES), 8, MASK_ID), seed=6).log_softmax(-1)
    raw = torch.cat([log_e + math.log(MASK_ID), torch.zeros(len(TIMES), 8, 1)], -1)
    log_score = LogScoreParameterization(scale_by_noise=True)(
        raw, DiffusionState(x=xt, t=t), process=process
    ).log_score
    assert log_score is not None
    t64 = t.double()
    schedule = process.schedule
    log_pi = process.prior_log_probs(MASK_ID + 1, dtype=torch.float32, device=t.device)
    value = score_entropy_from_log_score(
        log_score,
        x0,
        xt,
        schedule.alpha(t64).float(),
        schedule.one_minus_alpha(t64).float(),
        schedule.alpha_prime(t64).float(),
        log_pi,
    )
    log_probs = torch.cat([log_e, torch.full((len(TIMES), 8, 1), -math.inf)], -1)
    mdlm = mdlm_weight(schedule.alpha(t64), schedule.alpha_prime(t64)) * masked_nll(
        log_probs.double(), x0, xt, MASK_ID
    )
    weight = (-schedule.alpha_prime(t64) / schedule.one_minus_alpha(t64))[:, None]
    masked = xt == MASK_ID
    # Each masked position: the rounding of raw + c_t and of the function,
    # about (V + L) u32 per term of size up to 1 + |log e| + |c_t|.
    c = (schedule.alpha(t64).log() - schedule.one_minus_alpha(t64).log()).abs()
    size = 1 + log_e.double().abs().amax(-1) + c[:, None] + math.log(MASK_ID)
    budget = K_ERROR * (MASK_ID + 1 + 8) * U32 * torch.where(masked, weight * size, 0.0)
    assert bool(((value.double() - mdlm).abs() <= budget.sum(-1)).all())
