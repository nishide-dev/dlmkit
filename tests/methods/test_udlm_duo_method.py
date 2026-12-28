"""UDLM and Duo through ``udlm_method``, ``duo_method``, ``udlm_sampler`` and
``duo_sampler`` bound to the publisher-named networks (``UDLM``, ``DUO``),
against the same method over DLMKit's own ``DDiTModel`` in the same process
with the same weights under the mapped names, bit for bit: every field of the
prediction, with padding, a structure and positions, in float64, float32 and
bfloat16 on the CPU; the loss, the metrics and the gradients; the tokens, the
time input of every network call and the generator afterwards of
``InterpolatingAncestralSampler`` with each of its last steps (``"greedy"`` in
the loop form only: it has no step form); the estimates of the score-entropy
and the discrete-time likelihood bounds. The two share the method, so a
regression of its code does not show here; one test computes the reading of
the output from the formulas instead.

``tests/baseline/test_weighted_baseline.py`` compares the two with the recorded
baseline, cases ``udlm`` and ``duo`` with their ``_sampler`` and ``_bound``.
It is the only recorded reference of the two methods: ``tests/golden/tiny``
has no case of them, and the baseline has none of ``duo-distilled``, whose
last step (``"greedy"``, 8 steps, float64) is recorded in ``duo_sampler``.

The networks have no gradient checkpointing: enabling it is refused.
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import PreTrainedModel

from dlmkit.evaluation import discrete_time_nelbo, score_entropy_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import (
    duo_distilled_sampler,
    duo_method,
    duo_sampler,
    udlm_method,
    udlm_sampler,
)
from dlmkit.models.ddit.modeling_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import InterpolatingAncestralSampler
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.baseline import inputs, procedures, weighted
from tests.methods.test_sedd_method import (
    _assert_same_samples,
    _enable,
    _enable_by_the_older_name,
    _enable_non_reentrant,
    _sample,
)
from tests.support import udlm_duo_checkpoint as udlm_duo
from tests.support.bound_families import with_dropout
from tests.support.comparisons import assert_same, assert_same_prediction
from tests.support.copies import on_copies
from tests.support.ddit_layouts import files
from tests.support.ddit_reference import assert_same_training, over_ddit
from tests.support.likelihood_bounds import assert_same_bounds

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
WEIGHTED = {"udlm": weighted.udlm, "duo": weighted.duo}
METHODS = {"udlm": udlm_method, "duo": duo_method}
PRESET_SAMPLERS = {"udlm": udlm_sampler, "duo": duo_sampler}
CLASSES: dict[str, tuple[type[Any], type[Any]]] = {
    "udlm": (UDLMConfig, UDLM),
    "duo": (DUOConfig, DUO),
}
SAMPLING_DTYPES = {"udlm": None, "duo": "float64"}
"""The precision of each preset's sampler, and of its recorded samples."""

each_family = pytest.mark.parametrize("family", ["udlm", "duo"])


# --- the pair: the method over DDiTModel and over the published network ---------


def pair(
    family: str,
    seed: int = 9,
    dtype: torch.dtype = torch.float32,
    *,
    dropout: float = 0.0,
) -> tuple[BoundMethod, BoundMethod]:
    """The preset method over ``DDiTModel`` and over the published network,
    with the weights of ``weighted.udlm`` or ``weighted.duo``."""
    bound = with_dropout(WEIGHTED[family](seed), dropout).to(dtype)
    return over_ddit(bound), bound


def _assert_the_presets_components(method: Any, eps: float = 1e-3) -> None:
    assert to_config(method.process) == {
        "type": "uniform",
        "schedule": {"type": "log_linear", "eps": eps},
        "vocab_size": method.process.vocab_size,
    }
    assert to_config(method.parameterization) == {"type": "plug_in"}
    assert to_config(method.objective) == {
        "type": "score_entropy",
        "time_sampler": {
            "type": "uniform",
            "eps": 1e-3,
            "low_discrepancy": True,
            "independent_strata": False,
        },
        "score_from": "log_score",
    }
    assert method.time_input == "total_noise"


@each_family
def test_the_methods_components(family: str) -> None:
    bound = WEIGHTED[family](9)
    _assert_the_presets_components(bound)
    assert cast(Any, bound.process).vocab_size == inputs.VOCAB
    assert type(bound.network) is CLASSES[family][1]


def test_the_two_presets_differ_in_the_sampler_only() -> None:
    udlm, duo = (METHODS[f](vocab_size=inputs.VOCAB) for f in ("udlm", "duo"))
    for name in ("process", "parameterization", "objective"):
        assert to_config(getattr(udlm, name)) == to_config(getattr(duo, name))
    assert udlm.time_input == duo.time_input
    samplers = udlm_sampler(), duo_sampler()
    for sampler, steps in zip(samplers, (128, 1024), strict=True):
        grid = LinearTimeGrid(steps, t_end=1e-5)
        assert to_config(sampler.time_grid) == to_config(grid)
    assert [s.final_step for s in samplers] == ["stop", "denoise"]
    assert [s.sampling_dtype for s in samplers] == [None, "float64"]


@each_family
def test_another_schedule_replaces_the_presets(family: str) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-2)
    method = METHODS[family](vocab_size=inputs.VOCAB, schedule=schedule)
    _assert_the_presets_components(method, eps=1e-2)
    default = METHODS[family](vocab_size=inputs.VOCAB)
    assert to_config(method.process) != to_config(default.process)


@each_family
def test_the_vocabulary_is_the_callers_and_must_be_the_networks(family: str) -> None:
    preset: Any = METHODS[family]
    with pytest.raises(TypeError, match=r"missing 1 .* argument: 'vocab_size'"):
        preset()
    _, bound = pair(family)
    refusal = (
        f"{CLASSES[family][1].__name__} has vocab_size 32 but "
        "UniformDiffusion has vocab_size 31"
    )
    with pytest.raises(IncompatibleComponentsError, match=refusal):
        preset(vocab_size=inputs.VOCAB - 1).bind(bound.network)


@each_family
def test_absorbing_diffusion_is_refused(family: str) -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), inputs.MASK)
    method = METHODS[family](vocab_size=inputs.VOCAB)
    refusal = (
        "PlugInParameterization reads the network's output under the marginal of "
        "uniform diffusion, but MaskedDiffusion is an absorbing process"
    )
    with pytest.raises(IncompatibleComponentsError, match=refusal):
        method.swap(process=process)


# --- predictions -----------------------------------------------------------------


def states() -> dict[str, DiffusionState]:
    plain = inputs.uniform_state(inputs.tokens(2, 12, seed=40), seed=41)
    noisy = inputs.uniform_state(inputs.tokens(2, 12, seed=42), seed=43)
    return {
        "plain": plain,
        "padded": inputs.with_right_padding(noisy, [3, 0]),
        "column_time": DiffusionState(x=plain.x, t=plain.t[:, None]),
        "structure": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_structure=torch.ones(12, 12, dtype=torch.bool).tril()[None, None],
            position_ids=torch.arange(12)[None] + 2,
        ),
    }


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(states()))
@each_family
def test_the_prediction_is_that_over_the_ddit_model(
    family: str, name: str, dtype: str
) -> None:
    reference, bound = pair(family, dtype=DTYPES[dtype])
    state = states()[name]
    with torch.no_grad():
        prediction, expected = on_copies(
            state, bound.eval().predict, reference.eval().predict
        )
    assert_same_prediction(prediction, expected)
    for field in ("log_probs", "log_score", "logits"):
        assert getattr(prediction, field) is not None, field


@each_family
def test_the_output_is_read_as_the_plug_in_prediction(family: str) -> None:
    """From the formulas, without the shared code: the network is given the
    total noise ``-log(alpha)`` and returns raw logits, read as ``x_theta =
    softmax(logits)``; ``log_probs`` is ``x_theta(v) q(x_t | v)`` normalized,
    and ``log_score`` the log-ratio of ``V alpha x_theta + 1 - alpha`` to its
    value at ``x_t``."""
    _, bound = pair(family)
    bound.eval()
    seen: list[tuple[Tensor, Tensor]] = []
    bound.network.register_forward_hook(
        lambda _module, _args, kwargs, output: seen.append(
            (kwargs["timestep"], output.logits)
        ),
        with_kwargs=True,
    )
    state = states()["plain"]
    with torch.no_grad():
        prediction = bound.predict(state)
    ((noise, logits),) = seen
    alpha = 1 - (1 - 1e-3) * state.t.double()
    torch.testing.assert_close(noise.double(), -alpha.log(), rtol=1e-6, atol=0)
    assert prediction.logits is not None
    assert_same(prediction.logits, logits, "logits")

    x_theta = logits.double().softmax(-1)
    alpha = alpha[:, None, None]
    at_input = torch.nn.functional.one_hot(state.x, inputs.VOCAB).double()
    joint = x_theta * (alpha * at_input + (1 - alpha) / inputs.VOCAB)
    log_probs = (joint / joint.sum(-1, keepdim=True)).log()
    mean = inputs.VOCAB * alpha * x_theta + 1 - alpha
    log_score = (mean / mean.gather(-1, state.x[..., None])).log()
    # The reweighting is not the network's softmax.
    assert bool(((log_probs - x_theta.log()).abs() > 0.1).any())
    for actual, expected in (
        (prediction.log_probs, log_probs),
        (prediction.log_score, log_score),
    ):
        assert actual is not None
        torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-5)


# --- the loss, the metrics and the gradients --------------------------------------


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@each_family
def test_the_loss_metrics_and_gradients_are_those_over_the_ddit_model(
    family: str, dtype: str, index: int, dropout: float
) -> None:
    reference, bound = pair(family, dtype=DTYPES[dtype], dropout=dropout)
    assert_same_training(bound, reference, inputs.whole_batches()[index], seed=12)


# --- networks read from files -------------------------------------------------------


def _distilled_sampler() -> InterpolatingAncestralSampler:
    """The few-step setting of ``duo-distilled``."""
    return InterpolatingAncestralSampler(
        LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="greedy"
    )


@pytest.mark.parametrize("name", list(udlm_duo.PUBLISHED))
def test_a_network_read_from_a_file_gives_the_results_over_the_ddit_model(
    tmp_path: Path, name: str
) -> None:
    """The three published layouts, ``duo-distilled`` with its own sampling
    setting, the others with their preset's at 8 steps."""
    family = "udlm" if name == "udlm-lm1b" else "duo"
    _, today = udlm_duo.write(tmp_path, name)
    network: Any = udlm_duo.CLASSES[name].from_pretrained(tmp_path)
    vocab_size = network.config.vocab_size
    assert vocab_size == udlm_duo.VOCAB[name]
    bound = METHODS[family](vocab_size=vocab_size).bind(network)
    reference = bound.method.bind(today)
    _assert_the_presets_components(bound)
    clean = inputs.tokens(2, 12, seed=36) % vocab_size
    state = DiffusionState(x=clean, t=torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        assert_same_prediction(
            *on_copies(state, bound.eval().predict, reference.eval().predict)
        )

    def sampler() -> InterpolatingAncestralSampler:
        if name == "duo-distilled":
            return _distilled_sampler()
        label = "stop" if family == "udlm" else "denoise"
        return inputs.interpolating_samplers(SAMPLING_DTYPES[family])[label]

    options = {"batch_size": 2, "seq_len": 12}
    actual = _sample(sampler(), bound, "loop", **options)
    _assert_same_samples(actual, _sample(sampler(), reference, "loop", **options))
    assert len(actual[2]) == (8 if name == "udlm-lm1b" else 9)
    assert_same_training(bound, reference, {"input_ids": clean}, seed=12)


# --- gradient checkpointing: refused ----------------------------------------------


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
@each_family
def test_enabling_gradient_checkpointing_is_refused(
    family: str, enable: Callable[[PreTrainedModel], None]
) -> None:
    """In transformers' default mode, with ``use_reentrant=False`` given, and
    by the older name (in the default mode). Nothing is enabled, and the loss
    and the gradients afterwards are those over ``DDiTModel``, which refuses
    it too."""
    reference, bound = pair(family)
    network: Any = bound.network
    name = type(network).__name__
    with pytest.raises(
        ValueError, match=f"{name} does not support activation checkpointing"
    ):
        enable(network)
    with pytest.raises(ValueError, match="DDiTModel does not support activation"):
        cast(Any, reference.network).activation_checkpointing_enable()
    assert not network.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in network.modules())
    assert_same_training(bound, reference, inputs.whole_batches()[0], seed=12)


@each_family
def test_a_configuration_asking_for_gradient_checkpointing_is_refused(
    family: str,
) -> None:
    """As a field that the network does not implement, when the configuration
    is built with it and when a network is built from one changed since."""
    config_class, model_class = CLASSES[family]
    refusal = r"fields the port does not know: \['gradient_checkpointing'\]"
    with pytest.raises(ValueError, match=refusal):
        config_class(**files.SIZES, gradient_checkpointing=True)
    config = config_class(**files.SIZES)
    config.gradient_checkpointing = True
    with pytest.raises(ValueError, match=refusal):
        model_class(config)


# --- the sampler ------------------------------------------------------------------

LAST_STEPS = ["to_zero", "stop", "denoise", "greedy"]
CALLS = {"to_zero": 8, "stop": 8, "denoise": 9, "greedy": 9}


@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
@pytest.mark.parametrize(
    ("label", "form"),
    [
        *((label, "loop") for label in LAST_STEPS),
        # "greedy" has no step form.
        *((label, "step") for label in LAST_STEPS if label != "greedy"),
    ],
)
@each_family
def test_the_sampler_gives_the_samples_over_the_ddit_model(
    family: str, label: str, form: str, sampling_dtype: str | None
) -> None:
    reference, bound = pair(family, seed=10)
    samplers = [inputs.interpolating_samplers(sampling_dtype) for _ in range(2)]
    assert list(samplers[0]) == LAST_STEPS
    options = {"batch_size": 2, "seq_len": 14}
    actual = _sample(samplers[0][label], bound, form, **options)
    expected = _sample(samplers[1][label], reference, form, **options)
    _assert_same_samples(actual, expected)
    assert len(actual[2]) == CALLS[label]


@each_family
def test_the_greedy_step_form_and_a_prompt_are_refused(
    family: str,
) -> None:
    sampler = _distilled_sampler()
    calls: list[tuple[type[Exception], str, Callable[[Any], object]]] = [
        (ValueError, "'greedy' has no step form", sampler.scheduler_bound),
        (
            IncompatibleComponentsError,
            "keeps a prompt fixed under absorbing diffusion only",
            lambda model: sampler.sample_bound(
                model, prompt_ids=inputs.tokens(2, 3, seed=37), seq_len=14
            ),
        ),
    ]
    for error, reason, call in calls:
        messages = set()
        for model in pair(family):
            with pytest.raises(error, match=reason) as refused:
                call(model)
            messages.add(str(refused.value))
        assert len(messages) == 1


@each_family
def test_the_preset_sampler_gives_the_samples_over_the_ddit_model(family: str) -> None:
    reference, bound = pair(family, seed=10)
    options = {"batch_size": 2, "seq_len": 8}
    actual = _sample(PRESET_SAMPLERS[family](), bound, "loop", **options)
    expected = _sample(PRESET_SAMPLERS[family](), reference, "loop", **options)
    _assert_same_samples(actual, expected)
    assert len(actual[2]) == {"udlm": 128, "duo": 1025}[family]
    # The last call: at the last but one time of the grid, or at its end.
    last = {"udlm": 1 - 127 / 128 * (1 - 1e-5), "duo": 1e-5}[family]
    noise = torch.full((2,), -math.log1p(-(1 - 1e-3) * last)).double()
    torch.testing.assert_close(actual[2][-1].double(), noise, rtol=1e-3, atol=0)


def test_the_distilled_preset_ends_with_the_argmax_of_a_ninth_call() -> None:
    """Eight steps over even times from 1 to ``1e-5`` in float64, then the
    token with the largest logit at every position of one more call there.
    The other presets end otherwise."""
    sampler = duo_distilled_sampler()
    assert to_config(sampler) == to_config(_distilled_sampler())
    assert to_config(sampler) != to_config(duo_sampler())
    _, bound = pair("duo", seed=10)
    logits: list[Tensor] = []
    handle = bound.network.register_forward_hook(
        lambda _module, _args, output: logits.append(output.logits)
    )
    try:
        output, _, calls = _sample(sampler, bound, "loop", batch_size=2, seq_len=8)
    finally:
        handle.remove()
    assert output.nfe == len(calls) == len(logits) == 9
    assert torch.equal(output.tokens, logits[-1].argmax(-1))
    times = 1 - torch.arange(9, dtype=torch.float64) / 8 * (1 - 1e-5)
    noise = -torch.log1p(-(1 - 1e-3) * times)
    expected = noise[:, None].expand(9, 2)
    torch.testing.assert_close(calls.double(), expected, rtol=1e-3, atol=0)


@pytest.mark.parametrize(("family", "length"), [("udlm", 128), ("duo", 1024)])
def test_the_canvas_is_bounded_by_the_published_context(
    family: str, length: int
) -> None:
    """``model_length`` is read as ``max_position_embeddings``, the length
    samplers bound their canvas by. ``DDiTModel``'s states none; given the
    same bound, it is refused with the same message."""
    reference, bound = pair(family)
    assert bound.config.max_position_embeddings == length
    assert not hasattr(reference.network.config, "max_position_embeddings")
    cast(Any, reference.network.config).max_position_embeddings = length
    messages = set()
    for model in (reference, bound):
        with pytest.raises(
            ValueError, match=f"seq_len {length + 1} is above the {length}"
        ) as refused:
            PRESET_SAMPLERS[family]().sample_bound(
                model, batch_size=1, seq_len=length + 1
            )
        messages.add(str(refused.value))
    assert len(messages) == 1


# --- the likelihood bounds --------------------------------------------------------


def _score_entropy(model: Any, generator: torch.Generator) -> Any:
    return score_entropy_nelbo(
        model.model,
        inputs.tokens(2, 10, seed=66),
        method=model.method,
        num_time_samples=3,
        num_replicates=2,
        generator=generator,
    )


def _discrete_time(steps: int | None) -> Callable[[Any, torch.Generator], Any]:
    return lambda model, generator: discrete_time_nelbo(
        model.model,
        inputs.tokens(2, 10, seed=66),
        method=model.method,
        sampler=inputs.bound_sampler(),
        num_step_samples=steps,
        num_replicates=2,
        generator=generator,
    )


@pytest.mark.parametrize(
    "estimate",
    [
        pytest.param(_score_entropy, id="score_entropy"),
        pytest.param(_discrete_time(None), id="discrete_time_every_step"),
        pytest.param(_discrete_time(3), id="discrete_time_sampled_steps"),
    ],
)
@each_family
def test_the_likelihood_bound_is_that_over_the_ddit_model(
    family: str, estimate: Callable[[Any, torch.Generator], Any]
) -> None:
    results = []
    for model in pair(family, seed=10):
        generator = procedures.seeded(67)
        results.append((estimate(model, generator), generator.get_state()))
    (expected, expected_state), (actual, actual_state) = results
    assert_same_bounds(actual, expected)
    assert torch.equal(actual_state, expected_state)
