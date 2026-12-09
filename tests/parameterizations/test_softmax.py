"""Tests for the plain softmax parameterization."""

import pytest
import torch

from dlmkit.functional.interpolating import reverse_log_probs
from dlmkit.parameterizations.softmax import SoftmaxParameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.schedules.gaussian import CosineGaussianSchedule
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState

VOCAB_SIZE = 27  # text8 without a mask token


def _tolerance(dtype: torch.dtype) -> float:
    """The family's normalization tolerance ``(V + 8) eps_d``, as in the
    support rules of :mod:`dlmkit.functional.interpolating`."""
    return (VOCAB_SIZE + 8) * torch.finfo(dtype).eps


def _raw_and_state(
    dtype: torch.dtype = torch.float32, scale: float = 1.0
) -> tuple[torch.Tensor, DiffusionState]:
    generator = torch.Generator().manual_seed(0)
    raw = scale * torch.randn(4, 16, VOCAB_SIZE, generator=generator)
    xt = torch.randint(0, VOCAB_SIZE, (4, 16), generator=generator)
    return raw.to(dtype), DiffusionState(x=xt, t=torch.full((4,), 0.5))


def _process() -> UniformDiffusion:
    return UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB_SIZE)


def test_declarations() -> None:
    assert SoftmaxParameterization.provides == ("log_probs", "logits")
    assert SoftmaxParameterization.requires == ()
    # It may put probability on any token, the mask of an absorbing process
    # included, so it promises nothing.
    assert SoftmaxParameterization.guarantees == ("positionwise",)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_returns_float32_log_softmax(dtype: torch.dtype) -> None:
    raw, state = _raw_and_state(dtype)

    prediction = SoftmaxParameterization()(raw, state, process=_process())

    assert prediction.x0 is None
    log_probs = prediction.log_probs
    assert log_probs is not None
    assert log_probs.dtype == torch.float32
    assert torch.equal(log_probs, raw.float().log_softmax(dim=-1))


def test_is_normalized_with_positive_probability_everywhere() -> None:
    # Every position, every token: the support of a uniform process's
    # prediction is the whole vocabulary.
    raw, state = _raw_and_state()

    log_probs = SoftmaxParameterization()(raw, state, process=_process()).log_probs

    assert log_probs is not None
    assert bool((log_probs.exp() > 0).all())
    assert log_probs.logsumexp(dim=-1).abs().max().item() <= _tolerance(torch.float32)


def test_large_logits_keep_finite_log_probabilities() -> None:
    # Logits far apart make some probabilities underflow in float32, but the
    # log-probabilities stay finite: no token is given probability exactly 0.
    raw, state = _raw_and_state(scale=100.0)

    log_probs = SoftmaxParameterization()(raw, state, process=_process()).log_probs

    assert log_probs is not None
    assert bool((log_probs.exp() == 0).any())  # the case is exercised
    assert bool(torch.isfinite(log_probs).all())
    assert log_probs.logsumexp(dim=-1).abs().max().item() <= _tolerance(torch.float32)


def test_is_float32_under_autocast() -> None:
    raw, state = _raw_and_state(torch.bfloat16)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        log_probs = SoftmaxParameterization()(raw, state, process=_process()).log_probs

    assert log_probs is not None
    assert log_probs.dtype == torch.float32
    assert log_probs.logsumexp(dim=-1).abs().max().item() <= _tolerance(torch.float32)


@pytest.mark.parametrize(
    "process",
    [
        _process(),
        GaussianDiffusion(CosineGaussianSchedule()),
    ],
    ids=["uniform", "gaussian"],
)
def test_does_not_read_the_process(process: GenerativeProcess) -> None:
    raw, state = _raw_and_state()

    first = SoftmaxParameterization()(raw, state, process=process).log_probs
    second = SoftmaxParameterization()(raw, state, process=_process()).log_probs

    assert first is not None and second is not None
    assert torch.equal(first, second)


def test_passes_the_family_support_check_with_a_uniform_prior() -> None:
    # The family's functions check at their entrance that the prediction is
    # normalized at every valid position of a uniform process.
    raw, state = _raw_and_state()
    process = _process()
    log_probs = SoftmaxParameterization()(raw, state, process=process).log_probs
    assert log_probs is not None
    schedule = process.schedule
    s = torch.full((4,), 0.25, dtype=torch.float64)
    t = torch.full((4,), 0.5, dtype=torch.float64)
    sched = (
        schedule.alpha(s),
        schedule.one_minus_alpha(s),
        schedule.alpha(t),
        schedule.one_minus_alpha(t),
        schedule.one_minus_alpha(t) - schedule.one_minus_alpha(s),
    )

    reverse = reverse_log_probs(
        log_probs,
        state.x,
        *(value.float() for value in sched),
        log_pi=process.prior_log_probs(
            VOCAB_SIZE, dtype=torch.float32, device=torch.device("cpu")
        ),
    )

    assert reverse.logsumexp(dim=-1).abs().max().item() <= 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_keeps_the_logits_as_given(dtype: torch.dtype) -> None:
    raw, state = _raw_and_state(dtype)
    prediction = SoftmaxParameterization()(raw, state, process=_process())
    assert prediction.logits is raw


def test_the_log_probabilities_are_computed_only_when_read() -> None:
    # A sampler that reads only the logits (the published routines' samplers)
    # must not pay for a float32 log-softmax over the vocabulary, which for a
    # large vocabulary is the largest tensor of a step.
    raw, state = _raw_and_state(torch.bfloat16)
    prediction = SoftmaxParameterization()(raw, state, process=_process())
    assert prediction.logits is raw
    assert prediction.has("log_probs") and prediction.has("logits")
    assert not prediction.has("x0")
    assert prediction.computed() == ()
    log_probs = prediction.log_probs
    assert prediction.computed() == ("log_probs",)
    assert log_probs is not None and log_probs.dtype == torch.float32
    assert torch.equal(log_probs, raw.float().log_softmax(dim=-1))
    assert prediction.log_probs is log_probs  # computed once


def test_predict_does_not_compute_the_log_probabilities() -> None:
    from dlmkit.models import DiffusionLanguageModel, LLaDAConfig, llada_config

    torch.manual_seed(0)
    network = LLaDAConfig(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        mask_token_id=39,
        bos_token_id=36,
        eos_token_id=37,
        pad_token_id=38,
    )
    model = DiffusionLanguageModel(llada_config(network=network))
    state = DiffusionState(x=torch.full((2, 8), 39), t=torch.ones(2))
    prediction = model.predict(state)
    assert prediction.computed() == ()


def _grad_raw_and_state() -> tuple[torch.Tensor, DiffusionState]:
    raw, state = _raw_and_state()
    return raw.clone().requires_grad_(True), state


def test_a_prediction_made_with_grad_keeps_the_graph_when_first_read_without() -> None:
    raw, state = _grad_raw_and_state()
    prediction = SoftmaxParameterization()(raw, state, process=_process())
    with torch.no_grad():
        first = prediction.log_probs
    assert first is not None and first.requires_grad
    first.sum().backward()
    assert raw.grad is not None


def test_a_prediction_made_without_grad_has_no_graph_when_first_read_with() -> None:
    raw, state = _grad_raw_and_state()
    with torch.no_grad():
        prediction = SoftmaxParameterization()(raw, state, process=_process())
    log_probs = prediction.log_probs
    assert log_probs is not None and not log_probs.requires_grad


def test_the_prediction_behaves_as_a_dataclass_before_and_after_reading() -> None:
    import dataclasses

    raw, state = _raw_and_state()
    prediction = SoftmaxParameterization()(raw, state, process=_process())
    assert "derived from logits" in repr(prediction)
    assert prediction.computed() == ()  # repr does not compute
    # Assignment replaces the derived value, as for the plain field.
    other = SoftmaxParameterization()(raw, state, process=_process())
    other.log_probs = None
    assert other.log_probs is None and not other.has("log_probs")
    replacement = torch.zeros_like(raw)
    other.log_probs = replacement
    assert other.log_probs is replacement
    # replace() gives a valid prediction before and after the first read.
    copied = dataclasses.replace(prediction, x0=None)
    assert torch.equal(copied.log_probs, raw.float().log_softmax(-1))
    assert torch.equal(prediction.log_probs, copied.log_probs)
    assert "derived from logits" not in repr(prediction)
    again = dataclasses.replace(prediction)
    assert again.logits is raw
    assert dataclasses.asdict(again)["logits"] is not None


def test_has_reads_only_prediction_fields() -> None:
    from dlmkit.types import Prediction

    prediction = Prediction(logits=torch.zeros(1))
    assert prediction.has("logits") and not prediction.has("log_probs")
    with pytest.raises(ValueError, match="not a field"):
        prediction.has("has")


def test_an_assigned_none_survives_replace() -> None:
    import dataclasses

    raw, state = _raw_and_state()
    prediction = SoftmaxParameterization()(raw, state, process=_process())
    prediction.log_probs = None
    assert dataclasses.replace(prediction).log_probs is None
    fresh = SoftmaxParameterization()(raw, state, process=_process())
    assert dataclasses.replace(fresh, log_probs=None).log_probs is None
