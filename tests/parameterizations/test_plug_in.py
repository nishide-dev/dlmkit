"""Tests for ``PlugInParameterization``: the network's output read as the
``x_theta`` of UDLM (Schiff et al., arXiv:2412.10193v3) and Duo (Sahoo et al.,
arXiv:2506.10892v3), with ``log_probs`` the reweighted prediction ``p^B``.

The references are written here from the papers' equations in float64, not
from the library's functions (except where a test checks that the
prediction *is* the library's pure functions):

- UDLM eq. 15, the plug-in reverse step ``p(x_s | x_t = j) = [V a_t e_j * x
  + (a_t / a_s - a_t) e_j + (a_s - a_t) x + (a_s - a_t)(1 - a_s) / (V a_s)]
  / (V a_t x_j + 1 - a_t)``;
- UDLM eq. 18, the integrand ``(a'_t / (V a_t)) [V / xbar_i - V / xbar_th_i
  - sum_{y != i} (xbar_y / xbar_i) log(xbar_th_i xbar_y / (xbar_th_y
  xbar_i))]`` with ``xbar = V a_t onehot(x_0) + 1 - a_t``, ``xbar_th = V a_t
  x + 1 - a_t`` and ``i = x_t``;
- the prior term ``KL(q(x_1 | x_0) || uniform)`` of the forward marginal.

Tolerances. The library computes in float32 (the parameterization casts the
output to float32, as its neighbours do) and the references in float64 from
the same float32 output, so the difference is the float32 rounding of the
library. Each bound is a multiple of the float32 unit roundoff ``u32 =
2^-24`` times the magnitudes of the quantities involved. The bounds on
probabilities are within a factor of ten of the measured errors; the bounds
on the score entropy are conservative by orders of magnitude (they take the
largest score and ratio of each row), and those tests also check that the
bound is below 1% of the value compared.
"""

import itertools
import math
from collections.abc import Callable

import pytest
import torch
from doubles import Backbone, Batch, ComposedModel, Denoiser, TokenDenoiser
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

import dlmkit.samplers.interpolating as interpolating_samplers
from dlmkit.evaluation import discrete_time_nelbo, score_entropy_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.uniform import plug_in_log_probs, plug_in_log_score
from dlmkit.models import DiffusionLanguageModel, sedd_config
from dlmkit.objectives import (
    BlockDiffusionObjective,
    D3PMObjective,
    GaussianX0Objective,
    MDLMObjective,
    ScoreEntropyObjective,
)
from dlmkit.objectives.base import Objective
from dlmkit.parameterizations import Parameterization, PlugInParameterization
from dlmkit.processes import MaskedDiffusion, UniformDiffusion
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasInterpolatingMarginal, declared_guarantees
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import (
    AnalyticScoreSampler,
    ConfidenceUnmaskingSampler,
    InterpolatingAncestralSampler,
    MaskedAncestralSampler,
)
from dlmkit.samplers.base import Sampler
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.schedules.time_samplers import TimeSampler
from dlmkit.types import DiffusionState, Prediction

F64 = torch.float64
U32 = 2.0**-24
VOCAB_SIZE = 5
MASK_ID = VOCAB_SIZE - 1


def _uniform(eps: float = 1e-3) -> UniformDiffusion:
    return UniformDiffusion(LogLinearInterpolatingSchedule(eps=eps), VOCAB_SIZE)


def _masked() -> MaskedDiffusion:
    return MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)


def _raw(shape: tuple[int, ...], seed: int = 0) -> Tensor:
    return 2 * torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _tokens(shape: tuple[int, ...], seed: int) -> Tensor:
    return torch.randint(
        0, VOCAB_SIZE, shape, generator=torch.Generator().manual_seed(seed)
    )


# --- Declarations and configuration --------------------------------------------------


def test_declarations() -> None:
    parameterization = PlugInParameterization()
    assert parameterization.provides == ("log_probs", "log_score", "logits")
    assert parameterization.requires == (HasInterpolatingMarginal,)
    assert declared_guarantees(parameterization) == ("positionwise",)
    # No parameters: the state dict is empty.
    assert dict(parameterization.state_dict()) == {}
    assert list(parameterization.parameters()) == []


def test_the_configuration_round_trips() -> None:
    config = to_config(PlugInParameterization())
    assert config == {"type": "plug_in"}
    assert type(from_config(config)) is PlugInParameterization
    assert type(Parameterization.from_config(config)) is PlugInParameterization


# --- The prediction ------------------------------------------------------------------


def _state(t: Tensor, mask: bool = True) -> DiffusionState:
    attention_mask = torch.ones(2, 4, dtype=torch.bool)
    if mask:
        attention_mask[1, 3] = False
    return DiffusionState(x=_tokens((2, 4), 1), t=t, attention_mask=attention_mask)


@pytest.mark.parametrize(
    "t",
    [torch.tensor(0.3), torch.tensor([0.4]), torch.tensor([0.2, 0.9])],
    ids=["single", "single-1d", "per-row"],
)
def test_the_prediction_is_the_pure_functions(t: Tensor) -> None:
    # log_probs is p^B and log_score the plug-in score, from the float32
    # log-softmax of the output and the schedule's float64 values; logits is
    # the output as given.
    process = _uniform()
    raw = _raw((2, 4, VOCAB_SIZE))
    state = _state(t)

    prediction = PlugInParameterization()(raw, state, process=process)

    t64 = t.double()
    alpha = process.schedule.alpha(t64)
    rest = process.schedule.one_minus_alpha(t64)
    log_p = raw.float().log_softmax(-1)
    mask = state.attention_mask
    expected_probs = plug_in_log_probs(log_p, state.x, alpha, rest, mask)
    expected_score = plug_in_log_score(log_p, state.x, alpha, rest, mask)
    assert prediction.log_probs is not None and prediction.log_score is not None
    assert torch.equal(prediction.log_probs, expected_probs)
    assert torch.equal(prediction.log_score, expected_score)
    assert prediction.logits is raw
    assert prediction.x0 is None


def test_the_prediction_is_not_the_networks_softmax() -> None:
    # The reweighting changes the distribution away from t = 1.
    raw = _raw((2, 4, VOCAB_SIZE))
    prediction = PlugInParameterization()(
        raw, _state(torch.tensor(0.3), mask=False), process=_uniform()
    )
    assert prediction.log_probs is not None
    softmax = raw.float().log_softmax(-1)
    assert float((prediction.log_probs - softmax).abs().max()) > 0.1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_float32_for_every_output_dtype(dtype: torch.dtype) -> None:
    raw = _raw((2, 4, VOCAB_SIZE)).to(dtype)
    prediction = PlugInParameterization()(
        raw, _state(torch.tensor([0.2, 0.9])), process=_uniform()
    )
    assert prediction.log_probs is not None and prediction.log_score is not None
    assert prediction.log_probs.dtype == torch.float32
    assert prediction.log_score.dtype == torch.float32
    assert prediction.logits is raw


def test_float32_under_autocast() -> None:
    raw = _raw((2, 4, VOCAB_SIZE))
    state = _state(torch.tensor([0.2, 0.9]))
    plain = PlugInParameterization()(raw, state, process=_uniform())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = PlugInParameterization()(raw, state, process=_uniform())
    assert cast.log_probs is not None and cast.log_score is not None
    assert cast.log_probs.dtype == torch.float32
    assert torch.equal(cast.log_probs, plain.log_probs)
    assert torch.equal(cast.log_score, plain.log_score)


def test_ignored_positions_get_the_filler_and_no_gradient() -> None:
    raw = _raw((2, 4, VOCAB_SIZE)).requires_grad_()
    state = _state(torch.tensor([0.2, 0.9]))
    prediction = PlugInParameterization()(raw, state, process=_uniform())
    assert prediction.log_probs is not None and prediction.log_score is not None
    xt = state.x[1, 3]
    filler = torch.full((VOCAB_SIZE,), -torch.inf)
    filler[xt] = 0.0
    assert torch.equal(prediction.log_probs[1, 3], filler)
    assert torch.equal(prediction.log_score[1, 3], filler)
    valid = state.attention_mask
    assert valid is not None
    total = (
        prediction.log_probs[valid].exp().sum()
        + prediction.log_score[valid].exp().sum()
    )
    total.backward()
    assert raw.grad is not None
    assert bool(raw.grad.isfinite().all())
    assert bool((raw.grad[1, 3] == 0).all())
    assert bool((raw.grad[0] != 0).any())


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda row: row.fill_(torch.nan), id="nan"),
        pytest.param(
            lambda row: row.index_fill_(0, torch.tensor([1]), torch.inf), id="inf"
        ),
        pytest.param(lambda row: row.fill_(-torch.inf), id="all-minus-inf"),
    ],
)
@pytest.mark.parametrize("field", ["log_probs", "log_score"])
def test_an_invalid_output_at_an_ignored_position_reaches_no_gradient(
    bad: Callable[[Tensor], Tensor], field: str
) -> None:
    # An ignored position may hold anything (a padded position of a network
    # that does not clean its output): the derived fields get the filler
    # there, and the gradient is finite at the valid positions and zero at
    # the ignored one. The output is returned as given.
    raw = _raw((2, 4, VOCAB_SIZE))
    with torch.no_grad():
        bad(raw[1, 3])
    raw.requires_grad_()
    state = _state(torch.tensor([0.2, 0.9]))
    prediction = PlugInParameterization()(raw, state, process=_uniform())
    assert prediction.logits is raw
    value = getattr(prediction, field)
    assert value is not None
    valid = state.attention_mask
    assert valid is not None
    assert not bool(value[valid].isnan().any())
    xt = state.x[1, 3]
    filler = torch.full((VOCAB_SIZE,), -torch.inf)
    filler[xt] = 0.0
    assert torch.equal(value[1, 3], filler)
    value[valid].exp().sum().backward()
    assert raw.grad is not None
    assert bool(raw.grad[valid].isfinite().all())
    assert bool((raw.grad[valid] != 0).any())
    assert bool((raw.grad[1, 3] == 0).all())


def test_a_float64_output_gives_float32_fields() -> None:
    # As the neighbours: the output is cast to float32 before its
    # log-softmax, whatever its dtype; the logits keep it.
    raw = _raw((2, 4, VOCAB_SIZE)).double()
    state = _state(torch.tensor([0.2, 0.9]))
    prediction = PlugInParameterization()(raw, state, process=_uniform())
    assert prediction.log_probs is not None and prediction.log_score is not None
    assert prediction.log_probs.dtype == torch.float32
    assert prediction.log_score.dtype == torch.float32
    assert prediction.logits is raw
    single = PlugInParameterization()(raw.float(), state, process=_uniform())
    assert torch.equal(prediction.log_probs, single.log_probs)
    assert torch.equal(prediction.log_score, single.log_score)


def test_at_alpha_zero_the_prediction_is_the_softmax_and_the_score_is_one() -> None:
    # With eps = 0 the schedule gives alpha(1) = 0: the marginal is uniform,
    # the reweighting constant, so p^B = p and every log-score is 0. The
    # parameterization computes this endpoint; the consumers that need
    # alpha(1) > 0 (the score-entropy objective with the log-score) refuse
    # such a schedule when the model is assembled, which is their rule, not
    # the parameterization's.
    process = _uniform(eps=0.0)
    raw = _raw((2, 4, VOCAB_SIZE))
    state = _state(torch.tensor([1.0, 1.0]), mask=False)
    assert float(process.schedule.alpha(torch.ones(1, dtype=F64))[0]) == 0.0
    prediction = PlugInParameterization()(raw, state, process=process)
    assert prediction.log_probs is not None and prediction.log_score is not None
    softmax = raw.float().log_softmax(-1)
    # log_softmax(log p - log V) against log p: a few float32 roundings.
    assert float((prediction.log_probs - softmax).abs().max()) <= 8 * U32 * (
        1 + float(softmax.abs().max())
    )
    assert torch.equal(prediction.log_score, torch.zeros_like(prediction.log_score))
    with pytest.raises(IncompatibleComponentsError, match="alpha"):
        _model(process, ScoreEntropyObjective(score_from="log_score"))


def test_a_tiny_one_minus_alpha_is_not_lost_to_float32() -> None:
    # 1 - alpha_t = 1e-50 is below float32's range: its logarithm is taken
    # in float64. A token with a tiny predicted probability then keeps the
    # score (1 - alpha) / (V alpha p(x_t)) of the uniform part, about e^-115
    # relative, which a float32 cast before the logarithm would make 0
    # (the score would fall to p(y) / p(x_t), about e^-200).
    rest = 1e-50
    eps = 1e-3
    process = _uniform(eps)
    t = torch.tensor([rest / (1 - eps)], dtype=F64)
    rest64 = process.schedule.one_minus_alpha(t)
    assert float(rest64[0]) > 0 and float(rest64.float()[0]) == 0.0
    raw = torch.zeros(1, 2, VOCAB_SIZE)
    raw[0, :, 2] = -200.0
    xt = torch.tensor([[0, 1]])
    state = DiffusionState(x=xt, t=t)
    prediction = PlugInParameterization()(raw, state, process=process)
    assert prediction.log_score is not None and prediction.log_probs is not None
    alpha = process.schedule.alpha(t)
    log_p = raw.double().log_softmax(-1)
    log_xbar = torch.logaddexp(
        (VOCAB_SIZE * alpha).log() + log_p, rest64.log().expand_as(log_p)
    )
    expected = log_xbar - log_xbar.gather(-1, xt[..., None])
    torch.testing.assert_close(
        prediction.log_score.double(), expected, rtol=4 * U32, atol=0.0
    )
    assert float(prediction.log_score[0, 0, 2]) > -120
    assert bool(prediction.log_probs.isfinite().all())


def test_the_optimal_prediction_gives_the_true_posterior() -> None:
    # By enumeration over two positions and three tokens with correlated
    # data: when the output is the posterior of a token given the other
    # position, log q(x_0^i | x_t^{-i}), log_probs is its posterior given
    # both positions, log q(x_0^i | x_t).
    size = 3
    process = UniformDiffusion(LogLinearInterpolatingSchedule(), size)
    data = torch.tensor(
        [[0.30, 0.05, 0.02], [0.04, 0.25, 0.06], [0.03, 0.05, 0.20]], dtype=F64
    )
    data = data / data.sum()
    t = torch.tensor([0.35])
    alpha = float(process.schedule.alpha(t.double())[0])
    rest = float(process.schedule.one_minus_alpha(t.double())[0])

    def q(j: int, v: int) -> float:
        return alpha * (j == v) + rest / size

    pairs = list(itertools.product(range(size), repeat=2))
    raw = torch.zeros(len(pairs), 2, size)
    full = torch.zeros(len(pairs), 2, size, dtype=F64)
    for row, (j0, j1) in enumerate(pairs):
        joint = torch.tensor(
            [
                [float(data[v0, v1]) * q(j0, v0) * q(j1, v1) for v1 in range(size)]
                for v0 in range(size)
            ],
            dtype=F64,
        )
        # Leave-one-out posteriors: position 0 given x_t^1, position 1 given x_t^0.
        loo0 = torch.tensor(
            [
                sum(float(data[v0, v1]) * q(j1, v1) for v1 in range(size))
                for v0 in range(size)
            ],
            dtype=F64,
        )
        loo1 = torch.tensor(
            [
                sum(float(data[v0, v1]) * q(j0, v0) for v0 in range(size))
                for v1 in range(size)
            ],
            dtype=F64,
        )
        raw[row, 0] = (loo0 / loo0.sum()).log().float()
        raw[row, 1] = (loo1 / loo1.sum()).log().float()
        full[row, 0] = joint.sum(1) / joint.sum()
        full[row, 1] = joint.sum(0) / joint.sum()
    xt = torch.tensor(pairs)
    state = DiffusionState(x=xt, t=t.expand(len(pairs)))
    prediction = PlugInParameterization()(raw, state, process=process)
    assert prediction.log_probs is not None
    # The float32 rounding of the output and of the reweighting, a few units
    # of u32 per entry (the measured error is below a quarter of 8 u32).
    error = (prediction.log_probs.double().exp() - full).abs().max()
    assert float(error) <= 8 * U32
    # Without the reweighting the output is the leave-one-out posterior, a
    # different distribution.
    assert float((raw.double().exp() - full).abs().max()) > 1e-2


# --- Refusals ------------------------------------------------------------------------


def test_refuses_an_absorbing_process_when_predicting() -> None:
    raw = _raw((2, 4, VOCAB_SIZE))
    with pytest.raises(IncompatibleComponentsError, match="absorbing"):
        PlugInParameterization()(raw, _state(torch.tensor(0.5)), process=_masked())


def test_refuses_a_time_per_position() -> None:
    raw = _raw((2, 4, VOCAB_SIZE))
    t = torch.full((2, 4), 0.5)
    with pytest.raises(ValueError, match="per position"):
        PlugInParameterization()(raw, _state(t), process=_uniform())


def test_refuses_a_time_where_one_minus_alpha_is_zero() -> None:
    raw = _raw((2, 4, VOCAB_SIZE))
    with pytest.raises(ValueError, match="one_minus_alpha"):
        PlugInParameterization()(
            raw, _state(torch.tensor([0.0, 0.5])), process=_uniform()
        )


def test_refuses_an_output_of_another_vocabulary() -> None:
    raw = _raw((2, 4, VOCAB_SIZE + 1))
    with pytest.raises(ValueError, match="vocab"):
        PlugInParameterization()(raw, _state(torch.tensor(0.5)), process=_uniform())


# --- Assembly: which combinations are built ----------------------------------------


class _Zeros(Denoiser):
    """Zero logits, counting its calls."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.vocab_size = VOCAB_SIZE

    def forward(self, state: DiffusionState) -> Tensor:
        self.calls += 1
        return torch.zeros(*state.x.shape, VOCAB_SIZE)


OBJECTIVES: dict[str, Callable[[], Objective]] = {
    "d3pm": lambda: D3PMObjective(num_steps=10),
    "score_entropy_log_probs": lambda: ScoreEntropyObjective(),
    "score_entropy_log_score": lambda: ScoreEntropyObjective(score_from="log_score"),
    "mdlm": lambda: MDLMObjective(),
    "block_diffusion": lambda: BlockDiffusionObjective(2),
    "gaussian_x0": lambda: GaussianX0Objective(),
}
ACCEPTED_OBJECTIVES = ("d3pm", "score_entropy_log_probs", "score_entropy_log_score")


def _model(process: GenerativeProcess, objective: Objective) -> ComposedModel:
    return ComposedModel(
        process=process,
        denoiser=_Zeros(),
        parameterization=PlugInParameterization(),
        objective=objective,
    )


@pytest.mark.parametrize("name", sorted(OBJECTIVES))
def test_assembly_with_a_uniform_process(name: str) -> None:
    if name in ACCEPTED_OBJECTIVES:
        model = _model(_uniform(), OBJECTIVES[name]())
        ids = _tokens((2, 4), 3)
        loss = model.compute_loss(
            Batch(ids), generator=torch.Generator().manual_seed(1)
        )
        assert bool(torch.isfinite(loss.loss))
    else:
        with pytest.raises(IncompatibleComponentsError):
            _model(_uniform(), OBJECTIVES[name]())


@pytest.mark.parametrize("name", sorted(OBJECTIVES))
def test_assembly_with_an_absorbing_process_is_refused(name: str) -> None:
    with pytest.raises(IncompatibleComponentsError):
        _model(_masked(), OBJECTIVES[name]())


@pytest.mark.parametrize(
    "name", ["d3pm", "score_entropy_log_probs", "score_entropy_log_score", "mdlm"]
)
def test_the_refusal_names_the_reading(name: str) -> None:
    # The objectives that take an absorbing process are refused for the
    # parameterization's reason, not for another one.
    with pytest.raises(IncompatibleComponentsError, match="PlugInParameterization"):
        _model(_masked(), OBJECTIVES[name]())


class _Subclass(PlugInParameterization):
    """A subclass that overrides ``forward`` (and so loses the refusal there)."""

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        raise AssertionError("not called")


def test_a_subclass_is_refused_with_an_absorbing_process() -> None:
    # The rule of the checks reads the class with isinstance, so a subclass
    # is refused when the model is assembled and when a sampler starts.
    with pytest.raises(IncompatibleComponentsError, match="PlugInParameterization"):
        ComposedModel(
            process=_masked(),
            denoiser=_Zeros(),
            parameterization=_Subclass(),
            objective=MDLMObjective(),
        )
    model = _model(_uniform(), ScoreEntropyObjective(score_from="log_score"))
    nn.Module.__setattr__(model, "parameterization", _Subclass())
    nn.Module.__setattr__(model, "process", _masked())
    with pytest.raises(IncompatibleComponentsError, match="PlugInParameterization"):
        SAMPLERS["masked_ancestral"]().sample(model, batch_size=2, seq_len=4)


def test_assigning_an_absorbing_process_is_refused_and_changes_nothing() -> None:
    model = _model(_uniform(), ScoreEntropyObjective(score_from="log_score"))
    process = model.process
    with pytest.raises(IncompatibleComponentsError, match="PlugInParameterization"):
        model.process = _masked()
    assert model.process is process


def test_the_composed_model_refuses_an_absorbing_process() -> None:
    config = sedd_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
    )
    model = DiffusionLanguageModel(config)
    parameterization = model.parameterization
    with pytest.raises(IncompatibleComponentsError, match="PlugInParameterization"):
        model.swap(parameterization=PlugInParameterization())
    assert model.parameterization is parameterization


SAMPLERS: dict[str, Callable[[], Sampler]] = {
    "interpolating_ancestral": lambda: InterpolatingAncestralSampler(
        LinearTimeGrid(4, t_end=0.0)
    ),
    "analytic_score": lambda: AnalyticScoreSampler(LinearTimeGrid(4, t_end=1e-5)),
    "masked_ancestral": lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
    "confidence_unmasking": lambda: ConfidenceUnmaskingSampler(2),
}
ACCEPTED_SAMPLERS = ("interpolating_ancestral", "analytic_score")


@pytest.mark.parametrize("name", sorted(SAMPLERS))
def test_samplers_with_a_uniform_process(name: str) -> None:
    model = _model(_uniform(), ScoreEntropyObjective(score_from="log_score"))
    sampler = SAMPLERS[name]()
    if name in ACCEPTED_SAMPLERS:
        out = sampler.sample(
            model, batch_size=2, seq_len=4, generator=torch.Generator().manual_seed(0)
        )
        assert out.tokens.shape == (2, 4)
    else:
        with pytest.raises(IncompatibleComponentsError):
            sampler.sample(model, batch_size=2, seq_len=4)


@pytest.mark.parametrize("name", sorted(SAMPLERS))
def test_samplers_refuse_an_absorbing_process_when_sampling_starts(name: str) -> None:
    # A model that was not checked when it was built (here the process is set
    # past the check) is refused by the sampler before the network is called.
    model = _model(_uniform(), ScoreEntropyObjective(score_from="log_score"))
    nn.Module.__setattr__(model, "process", _masked())
    with pytest.raises(IncompatibleComponentsError, match="PlugInParameterization"):
        SAMPLERS[name]().sample(model, batch_size=2, seq_len=4)
    assert isinstance(model.denoiser, _Zeros)
    assert model.denoiser.calls == 0


# --- With the existing components: UDLM's reverse step and bound -------------------


def _backbone() -> Backbone:
    torch.manual_seed(0)
    return Backbone(hidden_size=16, num_layers=1, num_heads=2)


def _trained(objective: Objective) -> ComposedModel:
    """A tiny uniform model with random weights."""
    model = ComposedModel(
        process=_uniform(),
        denoiser=TokenDenoiser(_backbone(), VOCAB_SIZE),
        parameterization=PlugInParameterization(),
        objective=objective,
    )
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.5 * torch.randn(parameter.shape, generator=generator))
    return model


def _record(
    model: ComposedModel,
) -> tuple[list[tuple[Tensor, DiffusionState]], RemovableHandle]:
    seen: list[tuple[Tensor, DiffusionState]] = []

    def hook(module: nn.Module, inputs: tuple, output: Tensor) -> None:
        seen.append((output.detach().clone(), inputs[0]))

    return seen, model.denoiser.register_forward_hook(hook)


def _udlm_eq15(x: Tensor, xt: Tensor, alpha_t: float, alpha_s: float) -> Tensor:
    """UDLM eq. 15 in float64: ``p(x_s | x_t)`` from ``x`` (``[..., V]``)."""
    size = x.shape[-1]
    onehot = torch.nn.functional.one_hot(xt, size).to(F64)
    x_j = (x * onehot).sum(-1, keepdim=True)
    numerator = (
        size * alpha_t * onehot * x
        + (alpha_t / alpha_s - alpha_t) * onehot
        + (alpha_s - alpha_t) * x
        + (alpha_s - alpha_t) * (1 - alpha_s) / (size * alpha_s)
    )
    return numerator / (size * alpha_t * x_j + 1 - alpha_t)


def test_one_step_of_the_ancestral_sampler_is_udlm_eq15(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each step of the existing InterpolatingAncestralSampler, given this
    # parameterization, draws from UDLM's plug-in step (eq. 15) of the
    # network's softmax.
    model = _trained(ScoreEntropyObjective(score_from="log_score"))
    process = model.process
    assert isinstance(process, UniformDiffusion)
    steps: list[Tensor] = []

    def capture(
        log_probs: Tensor, *, generator: torch.Generator | None = None
    ) -> Tensor:
        steps.append(log_probs.detach().clone())
        return log_probs.argmax(-1)

    monkeypatch.setattr(interpolating_samplers, "sample_categorical", capture)
    seen, handle = _record(model)
    grid = LinearTimeGrid(4, t_end=0.0)
    InterpolatingAncestralSampler(grid).sample(model, batch_size=3, seq_len=6)
    handle.remove()

    times = [1.0, 0.75, 0.5, 0.25, 0.0]
    assert len(steps) == len(seen) == 4
    for i, (step, (raw, state)) in enumerate(zip(steps, seen, strict=True)):
        t = torch.tensor([times[i]], dtype=F64)
        s = torch.tensor([times[i + 1]], dtype=F64)
        alpha_t = float(process.schedule.alpha(t)[0])
        alpha_s = float(process.schedule.alpha(s)[0])
        x = raw.double().softmax(-1)
        expected = _udlm_eq15(x, state.x, alpha_t, alpha_s)
        error = (step.double().exp() - expected).abs().max()
        # The float32 rounding of p^B and of the posterior mixture: the
        # family's normalization tolerance, 2 (V + 8) u32 (the measured error
        # is below a fifth of it).
        assert float(error) <= 2 * (VOCAB_SIZE + 8) * U32, (i, float(error))
        # Without the reweighting, the mixture of the raw softmax differs
        # (at t = 1, where alpha_t = eps, the reweighting is nearly constant).
        if i > 0:
            plain = _mixture_of_the_softmax(x, state.x, alpha_t, alpha_s)
            assert float((plain - expected).abs().max()) > 1e-3


def _mixture_of_the_softmax(
    x: Tensor, xt: Tensor, alpha_t: float, alpha_s: float
) -> Tensor:
    """(A) of the note, 3.4, of ``x`` itself: ``sum_v x(v) q(x_s | x_t, x_0 =
    v)``, written from the posterior of uniform diffusion (UDLM eq. 14)."""
    size = x.shape[-1]
    out = torch.zeros_like(x)
    for v in range(size):
        x0 = torch.full_like(xt, v)
        onehot0 = torch.nn.functional.one_hot(x0, size).to(F64)
        out = out + x[..., v : v + 1] * _udlm_eq15(onehot0, xt, alpha_t, alpha_s)
    return out


def _udlm_eq18(
    raw: Tensor,
    x0: Tensor,
    xt: Tensor,
    alpha: Tensor,
    rest: Tensor,
    slope: Tensor,
    *,
    wrong: str | None = None,
) -> Tensor:
    """UDLM eq. 18 per position in float64 (``[B, L]``), from the softmax of
    ``raw``; ``alpha``, ``rest = 1 - alpha`` and ``slope = alpha'`` per row.

    ``wrong`` selects a plausible mistake, for the negative controls:
    ``"xbar"`` drops the factor ``V`` from ``xbar_th`` (``alpha x + 1 -
    alpha``, the marginal without its normaliser), ``"weight"`` drops the
    ``1 / V`` of the weight."""
    size = raw.shape[-1]
    a, r, d = alpha[:, None, None], rest[:, None, None], slope[:, None]
    x = raw.double().softmax(-1)
    xbar_theta = (1 if wrong == "xbar" else size) * a * x + r
    xbar = size * a * torch.nn.functional.one_hot(x0, size).to(F64) + r
    i = xt[..., None]
    xbar_i = xbar.gather(-1, i)
    theta_i = xbar_theta.gather(-1, i)
    off = torch.arange(size) != i
    logs = (theta_i * xbar / (xbar_theta * xbar_i)).log()
    total = torch.where(off, xbar / xbar_i * logs, 0.0).sum(-1)
    bracket = size / xbar_i[..., 0] - size / theta_i[..., 0] - total
    weight = d / alpha[:, None] if wrong == "weight" else d / (size * alpha[:, None])
    return weight * bracket


WRONG = ("xbar", "weight")


def _score_tolerance(raw: Tensor, alpha: Tensor, rest: Tensor, slope: Tensor) -> Tensor:
    """A bound on the float32 error of the score entropy per position.

    Each log-score is formed from the float32 log-softmax and the logarithms
    of ``V alpha`` and ``1 - alpha`` with a few roundings, each of at most
    ``u32`` relative: an error of at most ``8 u32 m`` with ``m = 2 + max |raw|
    + log V + |log V alpha| + |log(1 - alpha)|``. The integrand's derivative
    in ``log s_y`` is ``sigma / V (s_y - r_y)``, at most ``sigma / V (s_y +
    r_y)``, so the ``V`` entries move it by at most ``sigma (s_max + r_max)``
    times that error; the function's own rounding is covered by the factor
    ``4 (V + 8)``."""
    size = raw.shape[-1]
    m = (
        2
        + raw.abs().amax(dim=(-1, -2)).double()
        + math.log(size)
        + (size * alpha).log().abs()
        + rest.log().abs()
    )
    sigma = -slope / alpha
    x = raw.double().softmax(-1)
    a, r = alpha[:, None, None], rest[:, None, None]
    xbar_theta = size * a * x + r
    s_max = (xbar_theta.amax(-1) / xbar_theta.amin(-1)).amax(-1)
    r_max = (size * alpha + rest) / rest
    return 4 * (size + 8) * 8 * U32 * m * sigma * (s_max + r_max)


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


TIMES = [1e-3, 0.05, 0.3, 0.6, 0.9, 1.0]


def test_the_score_entropy_objective_is_udlm_eq18() -> None:
    # ScoreEntropyObjective(score_from="log_score") with this parameterization
    # computes UDLM's continuous-time integrand (eq. 18), averaged over the
    # tokens.
    model = _trained(ScoreEntropyObjective(_Times(TIMES), score_from="log_score"))
    process = model.process
    assert isinstance(process, UniformDiffusion)
    x0 = _tokens((len(TIMES), 6), 2)
    seen, handle = _record(model)
    out = model.compute_loss(
        Batch(input_ids=x0), generator=torch.Generator().manual_seed(3)
    )
    handle.remove()
    ((raw, state),) = seen
    t = state.t.double()
    alpha = process.schedule.alpha(t)
    rest = process.schedule.one_minus_alpha(t)
    slope = process.schedule.alpha_prime(t)
    per_position = _udlm_eq18(raw, x0, state.x, alpha, rest, slope)
    expected = float(per_position.sum()) / x0.numel()
    budget = _score_tolerance(raw, alpha, rest, slope)
    tolerance = float((budget * x0.shape[1]).sum()) / x0.numel()
    assert abs(out.loss.item() - expected) <= tolerance, (out.loss.item(), expected)
    assert tolerance < 1e-2 * abs(expected)
    # Negative controls: the same comparison fails for the plausible mistakes.
    for wrong in WRONG:
        other = _udlm_eq18(raw, x0, state.x, alpha, rest, slope, wrong=wrong)
        assert abs(out.loss.item() - float(other.sum()) / x0.numel()) > tolerance


def test_the_score_entropy_bound_is_udlm_eq18_plus_the_prior_term() -> None:
    # The existing continuous-time bound with this parameterization: the
    # prior term KL(q(x_1 | x_0) || uniform), exact, plus the strata of the
    # integral of UDLM's eq. 18 at the drawn states.
    model = _trained(ScoreEntropyObjective(score_from="log_score"))
    process = model.process
    assert isinstance(process, UniformDiffusion)
    x0 = _tokens((3, 6), 4)
    strata = 4
    seen, handle = _record(model)
    bound = score_entropy_nelbo(
        model,
        x0,
        num_time_samples=strata,
        num_replicates=1,
        generator=torch.Generator().manual_seed(5),
    )
    handle.remove()
    assert len(seen) == strata

    one = torch.ones(1, dtype=F64)
    alpha_1 = float(process.schedule.alpha(one)[0])
    rest_1 = float(process.schedule.one_minus_alpha(one)[0])
    on = alpha_1 + rest_1 / VOCAB_SIZE
    off = rest_1 / VOCAB_SIZE
    kl = on * math.log(on * VOCAB_SIZE) + (VOCAB_SIZE - 1) * off * math.log(
        off * VOCAB_SIZE
    )
    expected_prior = torch.full((3,), 6 * kl, dtype=F64)
    assert torch.allclose(bound.prior, expected_prior, rtol=1e-12, atol=0.0)

    expected = torch.zeros(3, dtype=F64)
    tolerance = torch.zeros(3, dtype=F64)
    mistaken = {wrong: torch.zeros(3, dtype=F64) for wrong in WRONG}
    for raw, state in seen:
        t = state.t.double()
        alpha = process.schedule.alpha(t)
        rest = process.schedule.one_minus_alpha(t)
        slope = process.schedule.alpha_prime(t)
        expected += _udlm_eq18(raw, x0, state.x, alpha, rest, slope).sum(-1) / strata
        for wrong in WRONG:
            mistaken[wrong] += (
                _udlm_eq18(raw, x0, state.x, alpha, rest, slope, wrong=wrong).sum(-1)
                / strata
            )
        tolerance += _score_tolerance(raw, alpha, rest, slope) * 6 / strata
    error = (bound.diffusion[0] - expected).abs()
    assert bool((error <= tolerance).all()), (error, tolerance)
    assert bool((tolerance < 1e-2 * expected.abs()).all())
    # Negative controls: the same comparison fails for the plausible mistakes.
    for wrong in WRONG:
        assert bool(((bound.diffusion[0] - mistaken[wrong]).abs() > tolerance).all())


def _log_error(raw: Tensor, rest: float) -> Tensor:
    """A bound on the float32 error of ``log p^B`` per row (``[B]``): two
    log-softmaxes and a sum of float32 values of magnitude at most ``m = 2 +
    max |raw| + log V + |log((1 - alpha) / V)|``, a few roundings of ``u32``
    relative each; ``8 u32 m``. A mixture of ``p^B`` with positive weights
    has at most the same relative error, so the log of the chain's step
    does too, and a KL against a fixed distribution moves by at most that."""
    m = (
        2
        + raw.abs().amax(dim=(-1, -2)).double()
        + math.log(VOCAB_SIZE)
        + abs(math.log(rest / VOCAB_SIZE))
    )
    return 8 * U32 * m


def _kl(p: Tensor, q: Tensor) -> Tensor:
    """``KL(p || q)`` over the last dimension, summed over the positions."""
    return torch.where(p > 0, p * (p / q).log(), 0.0).sum(-1).sum(-1)


def test_the_discrete_time_bound_is_the_kl_of_udlm_eq14_and_eq15() -> None:
    # The existing discrete-time bound with this parameterization, at the
    # states it drew: the prior term KL(q(x_1 | x_0) || uniform), the KL of
    # the posterior (UDLM eq. 14) to the plug-in step (eq. 15) at each step
    # but the last, and -log of eq. 15 at x_0 for the last step to s = 0. All
    # written here in float64 from the papers' equations.
    model = _trained(ScoreEntropyObjective(score_from="log_score"))
    process = model.process
    assert isinstance(process, UniformDiffusion)
    x0 = _tokens((3, 6), 6)
    sampler = InterpolatingAncestralSampler(LinearTimeGrid(4, t_end=0.0))
    seen, handle = _record(model)
    bound = discrete_time_nelbo(
        model,
        x0,
        sampler=sampler,
        num_replicates=1,
        generator=torch.Generator().manual_seed(7),
    )
    handle.remove()
    times = bound.times
    # The chain's times and the calls, fixed independently of the estimator:
    # one call per step, at each grid time but the last, in order.
    assert times == (1.0, 0.75, 0.5, 0.25, 0.0)
    called = [state.t.tolist() for _, state in seen]
    assert called == [[1.0] * 3, [0.75] * 3, [0.5] * 3, [0.25] * 3]

    one = torch.ones(1, dtype=F64)
    alpha_1 = float(process.schedule.alpha(one)[0])
    rest_1 = float(process.schedule.one_minus_alpha(one)[0])
    on = alpha_1 + rest_1 / VOCAB_SIZE
    off = rest_1 / VOCAB_SIZE
    kl = on * math.log(on * VOCAB_SIZE) + (VOCAB_SIZE - 1) * off * math.log(
        off * VOCAB_SIZE
    )
    expected_prior = torch.full((3,), 6 * kl, dtype=F64)
    assert torch.allclose(bound.prior, expected_prior, rtol=1e-12, atol=0.0)

    diffusion = torch.zeros(3, dtype=F64)
    reconstruction = torch.zeros(3, dtype=F64)
    plain = torch.zeros(3, dtype=F64)
    tolerance = torch.zeros(3, dtype=F64)
    onehot = torch.nn.functional.one_hot(x0, VOCAB_SIZE).to(F64)
    for raw, state in seen:
        t = float(state.t[0])
        assert bool((state.t == t).all())
        s = times[times.index(t) + 1]
        alpha_t = float(process.schedule.alpha(torch.tensor([t], dtype=F64))[0])
        rest_t = float(
            process.schedule.one_minus_alpha(torch.tensor([t], dtype=F64))[0]
        )
        alpha_s = float(process.schedule.alpha(torch.tensor([s], dtype=F64))[0])
        x = raw.double().softmax(-1)
        step = _udlm_eq15(x, state.x, alpha_t, alpha_s)
        unweighted = _mixture_of_the_softmax(x, state.x, alpha_t, alpha_s)
        if s == 0.0:
            reconstruction -= step.gather(-1, x0[..., None])[..., 0].log().sum(-1)
            plain -= unweighted.gather(-1, x0[..., None])[..., 0].log().sum(-1)
        else:
            posterior = _udlm_eq15(onehot, state.x, alpha_t, alpha_s)

            diffusion += _kl(posterior, step)
            plain += _kl(posterior, unweighted)
        tolerance += 6 * _log_error(raw, rest_t)
    total = bound.diffusion[0] + bound.reconstruction[0]
    expected = diffusion + reconstruction
    error = (total - expected).abs()
    assert bool((error <= tolerance).all()), (error, tolerance)
    assert bool((tolerance < 1e-2 * expected).all())
    error_d = (bound.diffusion[0] - diffusion).abs()
    assert bool((error_d <= tolerance).all())
    # Negative control: the chain of (A) of the raw softmax gives other terms.
    assert bool(((total - plain).abs() > tolerance).all())
