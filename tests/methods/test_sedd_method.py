"""SEDD through ``sedd_method``, ``sedd_uniform_method`` and ``sedd_sampler``
bound to the publisher-named networks. Three variants: ``SEDD`` on absorbing
and on uniform diffusion, and ``BD3LM`` with time conditioning and one block
(the layout of ``sedd-noeos-owt``) on absorbing diffusion. Two references:

- the same method over DLMKit's own ``DDiTModel`` in the same process with the
  same weights under the mapped names and the publisher's rotary expression
  (``rotary_frequencies="reciprocal"``), bit for bit: every field of the
  prediction, with padding, a structure and positions, in float64, float32
  and bfloat16 on the CPU; the loss, the metrics and the gradients, with
  independent times on ``[1e-3, 1]`` and on a stored range; the tokens, the
  time input of every network call and the generator afterwards of
  ``AnalyticScoreSampler``, in the loop form and the step form; the
  score-entropy estimate of the likelihood bound. The two share the method, so
  a regression of its code does not show here;
- the golden outputs of the earlier implementation
  (``tests/golden/tiny/sedd_absorbing_ddit`` and ``sedd_uniform_ddit``): the
  predictions, the losses and the samples, compared by the goldens' own rule
  (bit for bit only under the recorded torch release with one intra-op
  thread, otherwise within a tolerance). They were recorded with the other
  float32 expression of the rotary frequencies, which only the test classes
  of ``ddit_layouts/sedd.py`` compute, so they say nothing of the product
  classes' expression.

``tests/baseline/test_weighted_baseline.py`` compares ``SEDD`` with the recorded
baseline, cases ``sedd`` and ``sedd_uniform`` with their ``_sampler`` and
``_bound``, and ``BD3LM`` with the three of ``sedd``.

The networks have no gradient checkpointing: enabling it is refused.
"""

import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import PreTrainedModel

from dlmkit.evaluation import ScoreEntropyBound, score_entropy_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.methods.presets import (
    bd3lm_method,
    sedd_method,
    sedd_sampler,
    sedd_uniform_method,
)
from dlmkit.models import DDiTModel
from dlmkit.models.ddit.configuration_published_ddit import BD3LMConfig, SEDDConfig
from dlmkit.models.ddit.conversion_published_ddit import convert_sedd_checkpoint
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, SEDD
from dlmkit.objectives import (
    D3PMObjective,
    MDLMObjective,
    Objective,
    ScoreEntropyObjective,
)
from dlmkit.registry import to_config
from dlmkit.samplers import AnalyticScoreSampler, Sampler, StepSampler
from dlmkit.schedules import (
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState
from tests.baseline import inputs, procedures, weighted
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.methods.test_transformer_mdlm import _collated_labels
from tests.support.bound_families import with_dropout
from tests.support.comparisons import assert_same, assert_same_prediction
from tests.support.copies import on_copies
from tests.support.ddit_layouts import files, sedd
from tests.support.ddit_reference import (
    assert_same_training,
    load_from_ddit,
    over_ddit,
)
from tests.support.golden_methods import golden_method
from tests.support.golden_samplers import SAMPLERS, run
from tests.support.likelihood_bounds import assert_same_bounds
from tests.support.states import sedd_states as states

pytestmark = pytest.mark.filterwarnings("error")

RANGE = (0.45, 0.95)
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
VARIANTS: dict[str, tuple[str, Any]] = {
    "sedd-absorbing": ("small", "absorbing"),
    "sedd-uniform": ("small", "uniform"),
    "bd3lm-absorbing": ("noeos", "absorbing"),
}
"""The published layout of the network, and the process."""

each_variant = pytest.mark.parametrize("variant", list(VARIANTS))
each_layout = pytest.mark.parametrize("layout", ["small", "noeos"])

CLASSES: dict[tuple[str, str], tuple[type[Any], type[Any]]] = {
    ("small", "reciprocal"): (SEDDConfig, SEDD),
    ("noeos", "reciprocal"): (BD3LMConfig, BD3LM),
    # Test only: the expression the goldens were recorded with.
    ("small", "negative_power"): (sedd.NegativePowerSEDDConfig, sedd.NegativePowerSEDD),
    ("noeos", "negative_power"): (
        sedd.NegativePowerBD3LMConfig,
        sedd.NegativePowerBD3LM,
    ),
}


# --- the pair: the method over DDiTModel and over the published network ---------


def published_network(today: DDiTModel, layout: str) -> Any:
    """The published network in the layout, with the weights, the dtype, the
    mode and the rotary expression of ``today``."""
    config = today.config
    config_class, model_class = CLASSES[layout, config.rotary_frequencies]
    fields: dict[str, Any] = {
        "vocab_size": config.vocab_size,
        "hidden_dim": config.hidden_size,
        "n_blocks": config.num_layers,
        "n_heads": config.num_heads,
        "cond_dim": config.cond_dim,
        "dropout": config.dropout,
    }
    if layout == "noeos":
        fields |= sedd.NOEOS | {"block_size": 1024, "var_min": False}
    network = model_class(config_class(**fields)).to(next(today.parameters()).dtype)
    load_from_ddit(network, today)
    return network.train(today.training)


def method_for(
    graph: str, vocab_size: int, time_range: tuple[float, float] | None = None
) -> DiffusionMethod:
    if graph == "uniform":
        assert time_range is None
        return sedd_uniform_method(vocab_size=vocab_size)
    return sedd_method(mask_token_id=vocab_size - 1, time_range=time_range)


def pair(
    variant: str,
    seed: int = 9,
    dtype: torch.dtype = torch.float32,
    *,
    dropout: float = 0.0,
    time_range: tuple[float, float] | None = None,
) -> tuple[BoundMethod, BoundMethod]:
    """The preset method over ``DDiTModel`` and over the published network,
    with the weights of ``weighted.sedd``."""
    layout, graph = VARIANTS[variant]
    made = with_dropout(weighted.sedd(seed, graph), dropout).to(dtype)
    bound = method_for(graph, inputs.VOCAB, time_range).bind(made.network)
    reference = over_ddit(bound)
    today = reference.network
    assert isinstance(today, DDiTModel)
    assert today.config.rotary_frequencies == "reciprocal"
    if layout == "noeos":
        bound = bound.method.bind(published_network(today, layout))
    return reference, bound


def _objective(times: dict[str, Any]) -> dict[str, Any]:
    """With independent times."""
    return {
        "type": "score_entropy",
        "time_sampler": times | {"low_discrepancy": False, "independent_strata": False},
        "score_from": "log_score",
    }


def _clipped(low: float, high: float) -> dict[str, Any]:
    return _objective({"type": "clipped_uniform", "low": low, "high": high})


def _process(graph: str, eps: float) -> dict[str, Any]:
    schedule = {"type": "log_linear", "eps": eps}
    if graph == "uniform":
        return {"type": "uniform", "schedule": schedule, "vocab_size": inputs.VOCAB}
    return {"type": "masked", "schedule": schedule, "mask_token_id": inputs.MASK}


@pytest.mark.parametrize(
    ("variant", "time_range"),
    [*((variant, None) for variant in VARIANTS), ("bd3lm-absorbing", RANGE)],
)
def test_the_method_and_the_samplers_components(
    variant: str, time_range: tuple[float, float] | None
) -> None:
    _, bound = pair(variant, time_range=time_range)
    graph = VARIANTS[variant][1]
    assert to_config(bound.process) == _process(graph, 1e-3)
    assert to_config(bound.parameterization) == {
        "type": "log_score",
        "scale_by_noise": graph == "absorbing",
    }
    assert to_config(bound.objective) == (
        _objective({"type": "uniform", "eps": 1e-3})
        if time_range is None
        else _clipped(*time_range)
    )
    assert bound.time_input == "total_noise"
    assert to_config(sedd_sampler()) == {
        "type": "analytic_score",
        "time_grid": {
            "type": "linear_time_grid",
            "num_steps": 1024,
            "t_start": 1.0,
            "t_end": 1e-5,
        },
        "sampling_dtype": None,
        "final_step": "denoise",
    }
    assert type(bound.network) is (BD3LM if variant.startswith("bd3lm") else SEDD)


def test_another_schedule_replaces_the_presets() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-2)
    for graph, method in (
        (
            "absorbing",
            sedd_method(mask_token_id=31, time_range=None, schedule=schedule),
        ),
        ("uniform", sedd_uniform_method(vocab_size=32, schedule=schedule)),
    ):
        assert to_config(method.process) == _process(graph, 1e-2)


def test_the_method_needs_what_the_caller_knows() -> None:
    """Each value is required, so none is replaced by a default unnoticed;
    another objective comes with ``swap``."""
    given: dict[str, Any] = {"mask_token_id": 5, "time_range": None}
    for name in given:
        with pytest.raises(TypeError, match=rf"missing 1 .* argument: '{name}'"):
            sedd_method(**{k: v for k, v in given.items() if k != name})
    with pytest.raises(TypeError, match=r"missing 1 .* argument: 'vocab_size'"):
        sedd_uniform_method()  # ty: ignore[missing-argument] - missing on purpose
    with pytest.raises(ValueError, match="range must satisfy 0 < low <= high"):
        sedd_method(mask_token_id=5, time_range=(0.0, 0.5))
    stratified = ScoreEntropyObjective(score_from="log_score")
    swapped = sedd_method(**given).swap(objective=stratified)
    assert to_config(swapped.objective) == to_config(stratified)


def test_bd3lms_own_method_is_refused_for_the_network_that_reads_the_time() -> None:
    """The class and the ``model_type`` of ``sedd-noeos-owt`` are BD3-LM's."""
    _, bound = pair("bd3lm-absorbing")
    network: Any = bound.network
    method = bd3lm_method(
        mask_token_id=inputs.MASK,
        block_size=network.config.block_size,
        time_range=network.time_range(),
    )
    refusal = "BlockDiffusionObjective requires a network with positionwise_time"
    with pytest.raises(IncompatibleComponentsError, match=refusal):
        method.bind(network)


# --- predictions -----------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(states("absorbing")))
@each_variant
def test_the_prediction_is_that_over_the_ddit_model(
    variant: str, name: str, dtype: str
) -> None:
    reference, bound = pair(variant, dtype=DTYPES[dtype])
    state = states(VARIANTS[variant][1])[name]
    with torch.no_grad():
        prediction, expected = on_copies(
            state, bound.eval().predict, reference.eval().predict
        )
    assert_same_prediction(prediction, expected)
    assert prediction.log_score is not None


@each_variant
def test_the_noise_scales_the_score_once_and_only_on_absorbing_diffusion(
    variant: str,
) -> None:
    """The network is given the total noise and returns raw logits; at a masked
    position the method adds ``-log(expm1(noise)) - log(V - 1)`` to them, and
    on uniform diffusion nothing. The entry of the input token is 0."""
    _, bound = pair(variant)
    bound.eval()
    seen: list[tuple[Tensor, Tensor]] = []
    bound.network.register_forward_hook(
        lambda _module, _args, kwargs, output: seen.append(
            (kwargs["timestep"], output.logits)
        ),
        with_kwargs=True,
    )
    graph = VARIANTS[variant][1]
    state = states(graph)["plain"]
    with torch.no_grad():
        log_score = bound.predict(state).log_score
    ((noise, logits),) = seen
    expected_noise = -torch.log1p(-(1 - 1e-3) * state.t.double())
    torch.testing.assert_close(noise.double(), expected_noise, rtol=1e-6, atol=0)
    scale = -torch.log(torch.expm1(expected_noise)) - math.log(inputs.VOCAB - 1)
    assert bool((scale.abs() > 0.1).all())
    expected = logits.double()
    if graph == "absorbing":
        expected = expected + scale[:, None, None]
    expected = expected.scatter(-1, state.x[..., None], 0.0)
    used = state.x == inputs.MASK if graph == "absorbing" else state.x >= 0
    assert log_score is not None and bool(used.any())
    torch.testing.assert_close(
        log_score[used].double(), expected[used], rtol=1e-5, atol=1e-5
    )


# --- the loss, the metrics and the gradients --------------------------------------


def _batches(variant: str) -> list[dict[str, Tensor]]:
    """With context on absorbing diffusion; uniform diffusion takes none."""
    if VARIANTS[variant][1] == "absorbing":
        return inputs.batches()
    return inputs.whole_batches()


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@each_variant
def test_the_loss_metrics_and_gradients_are_those_over_the_ddit_model(
    variant: str, dtype: str, index: int, dropout: float
) -> None:
    reference, bound = pair(variant, dtype=DTYPES[dtype], dropout=dropout)
    assert_same_training(bound, reference, _batches(variant)[index], seed=12)


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_loss_on_a_stored_range_is_that_over_the_ddit_model(dtype: str) -> None:
    reference, bound = pair("bd3lm-absorbing", dtype=DTYPES[dtype], time_range=RANGE)
    assert_same_training(bound, reference, inputs.batches()[0], seed=12)


def _loss(time_range: tuple[float, float] | None) -> Tensor:
    _, bound = pair("bd3lm-absorbing", time_range=time_range)
    return bound(**inputs.batches()[0], generator=procedures.seeded(12)).loss


def test_the_range_of_times_changes_the_loss_unless_it_is_the_presets() -> None:
    """``(0.001, 1.0)`` gives the times of ``None``, bit for bit, so such a
    file is trained as the preset trains; an upper end of 0.999, the
    ``config.json`` value of ``sedd-noeos-owt``, does not."""
    default = _loss(None)
    assert_same(_loss((0.001, 1.0)), default, "loss")
    for other in ((0.001, 0.999), RANGE):
        assert not torch.equal(_loss(other), default)


# --- networks read from files -------------------------------------------------------


def _read(directory: Path, layout: str) -> tuple[Any, DDiTModel]:
    """The network read from a small file in the published layout (the SEDD
    one converted, saved and read back), and today's with its weights."""
    if layout == "noeos":
        _, today = sedd.write_noeos(directory)
        return BD3LM.from_pretrained(directory), today
    _, today = sedd.write_small(directory / "published")
    convert_sedd_checkpoint(directory / "published").save_pretrained(directory)
    return SEDD.from_pretrained(directory), today


@each_layout
def test_a_network_read_from_a_file_gives_the_results_over_the_ddit_model(
    tmp_path: Path, layout: str
) -> None:
    """The caller reads the range that the layout of ``sedd-noeos-owt`` stores
    (another one than its ``config.json`` states) and passes it on."""
    network, today = _read(tmp_path, layout)
    time_range = network.time_range() if layout == "noeos" else None
    assert time_range == (files.STORED_RANGE if layout == "noeos" else None)
    if time_range is not None:
        config = network.config
        assert (config.sampling_eps_min, config.sampling_eps_max) != time_range
    bound = method_for("absorbing", files.VOCAB, time_range).bind(network)
    reference = bound.method.bind(today)
    assert to_config(bound.objective) == (
        _objective({"type": "uniform", "eps": 1e-3})
        if time_range is None
        else _clipped(*time_range)
    )
    clean = inputs.tokens(2, 12, seed=36) % (files.VOCAB - 1)
    x = clean.masked_fill(torch.arange(12) % 3 == 0, files.VOCAB - 1)
    state = DiffusionState(x=x, t=torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        assert_same_prediction(
            *on_copies(state, bound.eval().predict, reference.eval().predict)
        )
    options = {"batch_size": 2, "seq_len": 12}
    _assert_same_samples(
        _sample(_short_preset(), bound, "loop", **options),
        _sample(_short_preset(), reference, "loop", **options),
    )
    assert_same_training(bound, reference, {"input_ids": clean}, seed=12)


# --- gradient checkpointing: refused ----------------------------------------------


def _enable(model: PreTrainedModel) -> None:
    model.activation_checkpointing_enable()


def _enable_non_reentrant(model: PreTrainedModel) -> None:
    model.activation_checkpointing_enable({"use_reentrant": False})


def _enable_by_the_older_name(model: PreTrainedModel) -> None:
    with pytest.warns(FutureWarning, match="gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
@each_variant
def test_enabling_gradient_checkpointing_is_refused(
    variant: str, enable: Callable[[PreTrainedModel], None]
) -> None:
    """In transformers' default mode, with ``use_reentrant=False`` given, and
    by the older name (in the default mode). Nothing is enabled, and the loss
    and the gradients afterwards are those over ``DDiTModel``, which refuses
    it too."""
    reference, bound = pair(variant)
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
    assert_same_training(bound, reference, _batches(variant)[0], seed=12)


def test_a_configuration_asking_for_gradient_checkpointing_is_refused() -> None:
    """As a field that the network does not implement, when the configuration
    is built with it and when a network is built from one changed since."""
    refusal = r"fields the port does not know: \['gradient_checkpointing'\]"
    with pytest.raises(ValueError, match=refusal):
        SEDDConfig(**files.SIZES, gradient_checkpointing=True)
    config = SEDDConfig(**files.SIZES)
    config.gradient_checkpointing = True
    with pytest.raises(ValueError, match=refusal):
        SEDD(config)


# --- the sampler ------------------------------------------------------------------


def _short_preset() -> AnalyticScoreSampler:
    """The options of the preset sampler at 8 steps."""
    return AnalyticScoreSampler(LinearTimeGrid(8, t_end=1e-5), final_step="denoise")


SAMPLER_CALLS: dict[str, dict[str, Any]] = {
    "unconditional": {"batch_size": 2, "seq_len": 14},
    "prompted": {"prompt_ids": inputs.tokens(2, 3, seed=37), "seq_len": 14},
}


def _sample(
    sampler: Sampler, model: Any, form: str, **options: Any
) -> tuple[Any, Tensor, Tensor]:
    """The output, the generator afterwards and the time input of every call
    of the network, ``[calls, B]``."""
    calls: list[Tensor] = []
    handle = model.network.register_forward_hook(
        lambda _module, _args, kwargs, _output: calls.append(kwargs["timestep"]),
        with_kwargs=True,
    )
    sample = sampler.sample_bound
    if form == "step":
        sample = StepSampler(sampler.scheduler_bound(model)).sample_bound
    generator = procedures.seeded(38)
    try:
        output = sample(model, generator=generator, **options)
    finally:
        handle.remove()
    return output, generator.get_state(), torch.stack(calls)


def _assert_same_samples(actual: Any, expected: Any) -> None:
    (mine, my_state, my_calls), (theirs, their_state, their_calls) = actual, expected
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert_same(mine.num_masked, theirs.num_masked, "num_masked")
    assert_same(my_calls, their_calls, "time inputs")
    assert len(my_calls) == mine.nfe == theirs.nfe
    assert torch.equal(my_state, their_state)


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", list(inputs.analytic_samplers()))
@pytest.mark.parametrize(
    ("variant", "call"),
    [
        ("sedd-absorbing", "unconditional"),
        ("sedd-absorbing", "prompted"),
        # Uniform diffusion takes no prompt.
        ("sedd-uniform", "unconditional"),
        ("bd3lm-absorbing", "unconditional"),
        ("bd3lm-absorbing", "prompted"),
    ],
)
def test_the_sampler_gives_the_samples_over_the_ddit_model(
    variant: str, call: str, label: str, form: str
) -> None:
    reference, bound = pair(variant, seed=10)
    sampler, theirs = (inputs.analytic_samplers()[label] for _ in range(2))
    actual, expected = on_copies(
        SAMPLER_CALLS[call],
        lambda own: _sample(sampler, bound, form, **own),
        lambda own: _sample(theirs, reference, form, **own),
    )
    _assert_same_samples(actual, expected)
    # 8 steps, and one more prediction for the last denoising step.
    assert len(actual[2]) == (9 if sampler.final_step == "denoise" else 8)


@each_variant
def test_the_preset_sampler_gives_the_samples_over_the_ddit_model(variant: str) -> None:
    reference, bound = pair(variant, seed=10)
    options = {"batch_size": 2, "seq_len": 8}
    actual = _sample(sedd_sampler(), bound, "loop", **options)
    _assert_same_samples(actual, _sample(sedd_sampler(), reference, "loop", **options))
    assert len(actual[2]) == 1025


@each_variant
def test_the_canvas_is_bounded_by_the_published_context(variant: str) -> None:
    """``model_length`` is read as ``max_position_embeddings``, the length
    samplers bound their canvas by. ``DDiTModel``'s states none; given the
    same bound, it is refused with the same message."""
    reference, bound = pair(variant)
    assert bound.config.max_position_embeddings == 1024
    assert not hasattr(reference.network.config, "max_position_embeddings")
    options = {"batch_size": 1, "seq_len": 1025}
    cast(Any, reference.network.config).max_position_embeddings = 1024
    messages = set()
    for model in (reference, bound):
        with pytest.raises(
            ValueError, match="seq_len 1025 is above the 1024"
        ) as refused:
            _sample(_short_preset(), model, "loop", **options)
        messages.add(str(refused.value))
    assert len(messages) == 1


# --- the likelihood bound ---------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "context"),
    [
        ("sedd-absorbing", False),
        ("sedd-absorbing", True),
        # Uniform diffusion takes no context.
        ("sedd-uniform", False),
        ("bd3lm-absorbing", False),
        ("bd3lm-absorbing", True),
    ],
)
def test_the_likelihood_bound_is_that_over_the_ddit_model(
    variant: str, context: bool
) -> None:
    ids = inputs.tokens(2, 10, seed=66)
    given = (ids, inputs.bound_context(ids) if context else None)

    def estimate(
        model: Any, own: tuple[Tensor, Tensor | None]
    ) -> tuple[ScoreEntropyBound, Tensor]:
        generator = procedures.seeded(67)
        bound = score_entropy_nelbo(
            model.model,
            own[0],
            method=model.method,
            target_mask=own[1],
            num_time_samples=3,
            num_replicates=2,
            generator=generator,
        )
        return bound, generator.get_state()

    (expected, expected_state), (actual, actual_state) = on_copies(
        given, *(partial(estimate, model) for model in pair(variant, seed=10))
    )
    assert_same_bounds(actual, expected)
    assert torch.equal(actual_state, expected_state)


# --- the goldens of the earlier implementation ------------------------------------

GOLDENS = {
    "sedd-absorbing": "sedd_absorbing_ddit",
    "sedd-uniform": "sedd_uniform_ddit",
    "bd3lm-absorbing": "sedd_absorbing_ddit",
}


def _stratified() -> Objective:
    return ScoreEntropyObjective(score_from="log_score")


def _golden_losses(variant: str) -> dict[str, Callable[[], Objective] | None]:
    """The recorded losses, with the objective to swap in: the absorbing case
    was recorded from the preset, whose times are independent; the uniform
    case's own objective has the stratified ones."""
    return {
        "model": _stratified if variant == "sedd-uniform" else None,
        "score_entropy_log_score": _stratified,
        "score_entropy_independent": None,
    }


REFUSED: dict[str, Callable[[], Objective]] = {
    "d3pm": lambda: D3PMObjective(16),
    "mdlm": MDLMObjective,
    "mdlm_strata": lambda: MDLMObjective(
        UniformTimeSampler(eps=1e-3, independent_strata=True)
    ),
    "score_entropy": ScoreEntropyObjective,
}
GOLDEN_SAMPLERS = ["analytic_to_zero", "sedd_preset", "analytic_float64"]


def golden_bound(case: GoldenCase, variant: str) -> BoundMethod:
    """The test-only published network, with the rotary expression and the weights
    of the case, bound to the preset method, in eval mode."""
    layout, graph = VARIANTS[variant]
    reference = golden_method(case)
    today = reference.network
    assert isinstance(today, DDiTModel)
    network = published_network(today, layout)
    assert network.config.rotary_frequencies == "negative_power"
    bound = method_for(graph, network.vocab_size).bind(network).eval()
    assert to_config(bound.process) == to_config(reference.process)
    return bound


@each_variant
def test_the_golden_scope_is_the_recorded_one(variant: str) -> None:
    """Every recorded loss and sample of the cases is compared."""
    meta = golden.load_tiny_case(GOLDENS[variant]).meta
    refused = {k for k, entry in meta["losses"].items() if "incompatible" in entry}
    assert refused == set(REFUSED)
    assert set(meta["losses"]) - refused == set(_golden_losses(variant))
    assert {
        label for label, entry in meta["samples"].items() if "incompatible" not in entry
    } == set(GOLDEN_SAMPLERS)


@pytest.mark.parametrize("key", ["a", "b", "c"])
@each_variant
def test_the_golden_predictions(golden_case, variant: str, key: str) -> None:
    case = golden_case(GOLDENS[variant])
    bound = golden_bound(case, variant)
    seen: list[tuple[Any, Any]] = []
    bound.network.register_forward_hook(
        lambda _module, _args, kwargs, output: seen.append((kwargs, output)),
        with_kwargs=True,
    )
    prefix = f"predict/{key}"
    fields = case.with_prefix(f"{prefix}/state")
    state = DiffusionState(
        x=fields["x"], t=fields["t"], attention_mask=fields.get("attention_mask")
    )
    with torch.no_grad():
        prediction = bound.predict(state)
    ((kwargs, output),) = seen
    for value, name in (
        (kwargs["timestep"], "input/total_noise"),
        (output.logits, "output"),
    ):
        golden.assert_matches(value, case.tensor(f"{prefix}/denoiser/{name}"))
    recorded = case.with_prefix(f"{prefix}/prediction")
    assert "log_score" in recorded
    for field in ("log_probs", "x0", "log_score"):
        value = getattr(prediction, field)
        if field in recorded:
            golden.assert_matches(value, recorded[field], what=f"prediction {field}")
        else:
            assert value is None, field


@pytest.mark.parametrize("labelled", [False, True], ids=["no_labels", "labels"])
@pytest.mark.parametrize("label", list(_golden_losses("sedd-uniform")))
@each_variant
def test_the_golden_losses(
    golden_case, variant: str, label: str, labelled: bool
) -> None:
    case = golden_case(GOLDENS[variant])
    entry = case.meta["losses"][label]
    bound = golden_bound(case, variant)
    objective = _golden_losses(variant)[label]
    if objective is not None:
        bound = bound.method.swap(objective=objective()).bind(bound.model)
    assert type(bound.objective).__name__ == entry["class"]
    bound.train()
    for key in ("plain", "padded"):
        batch = case.with_prefix(f"batch/{key}")
        input_ids, attention_mask = batch["input_ids"], batch.get("attention_mask")
        generator = procedures.seeded(3)
        out = bound(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=_collated_labels(input_ids, attention_mask) if labelled else None,
            generator=generator,
        )
        prefix = f"loss/{label}/{key}"
        golden.assert_matches(out.loss, case.tensor(f"{prefix}/loss"), what=prefix)
        assert sorted(out.metrics) == entry[key]["metric_names"]
        for metric, value in out.metrics.items():
            golden.assert_matches(
                value, case.tensor(f"{prefix}/metrics/{metric}"), what=metric
            )
        following = torch.cat(
            [torch.rand(4, generator=generator), torch.randn(4, generator=generator)]
        )
        golden.assert_matches(following, case.tensor(f"{prefix}/generator_next"))


@pytest.mark.parametrize("label", list(REFUSED))
@each_variant
def test_the_golden_refusals_of_objectives(
    golden_case, variant: str, label: str
) -> None:
    case = golden_case(GOLDENS[variant])
    method = golden_bound(case, variant).method
    with pytest.raises(IncompatibleComponentsError) as caught:
        method.swap(objective=REFUSED[label]())
    assert str(caught.value) == case.meta["losses"][label]["incompatible"]


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", GOLDEN_SAMPLERS)
@each_variant
def test_the_golden_samples(golden_case, variant: str, label: str, form: str) -> None:
    case = golden_case(GOLDENS[variant])
    bound = golden_bound(case, variant)
    sampler = SAMPLERS[label]()
    sample = sampler.sample_bound
    if form == "step":
        sample = StepSampler(sampler.scheduler_bound(bound)).sample_bound
    result = run(sample, bound)
    entry = case.meta["samples"][label]
    prefix = f"sample/{label}"
    output = result.output
    golden.assert_matches(output.tokens, case.tensor(f"{prefix}/tokens"), what="tokens")
    assert output.nfe == entry["nfe"]
    assert len(result.calls) == entry["model_calls"]
    golden.assert_matches(
        result.call_times, case.tensor(f"{prefix}/call_times"), what="call times"
    )
    assert output.final_state is None
    golden.assert_matches(
        result.generator_next, case.tensor(f"{prefix}/generator_next"), what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]
