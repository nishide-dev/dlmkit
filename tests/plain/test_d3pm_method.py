"""D3PM (absorbing and uniform diffusion, the discrete-time objective on ``T``
steps) as a method bound to DLMKit's own ``TransformerModel`` reproduces the
composed model, against three references:

- the composed model in the same process with the same weights, bit for bit
  (equal dtype, shape and bit patterns, and no NaN): every field of the
  prediction, the loss, the metrics and the gradients with the network in
  float64, float32 and bfloat16 on the CPU; and, in float32, the tokens, the
  number of network calls and the generator afterwards of
  ``InterpolatingAncestralSampler`` with each last step the process allows, in
  the loop form and the step form (``"greedy"`` has none), and the
  discrete-time likelihood bound of that sampler's chain. The two models share
  the prediction, the loss and the network, so a regression of that shared
  code does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``d3pm_absorbing`` and ``d3pm_uniform`` with their ``_sampler`` and
  ``_bound``, bit for bit, compared only where the environment is the recorded
  one (else skipped as not run);
- the golden outputs of the earlier implementation (``tests/golden/tiny``),
  compared by the goldens' own rule. ``absorbing_d3pm_transformer`` is this
  method on 16 steps: the predictions, the losses of D3PM's and MDLM's
  objectives and the samples. ``uniform_transformer`` was built with another
  objective but records D3PM's loss too: its predictions, that loss and the
  sample. The goldens hold no gradients and no likelihood bound.

The components are those of the composed model, built from the public classes
and ``mdlm_method``: no composed preset is D3PM's, so there is none here.
"""

from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import mdlm_method
from dlmkit.evaluation.metrics.discrete_time import (
    DiscreteTimeBound,
    discrete_time_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, TransformerConfig, TransformerModel
from dlmkit.objectives import D3PMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import InterpolatingAncestralSampler, StepSampler
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.plain.baseline import cases, record
from tests.plain.test_transformer_mdlm import (
    GOLDEN_LOSSES,
    GOLDEN_SAMPLERS,
    _collated_labels,
    _compare_with_baseline,
    assert_same,
    assert_same_prediction,
    network_weights,
)
from tests.support.copies import on_copies
from tests.support.golden_models import VOCAB, golden_model
from tests.support.golden_samplers import CALL_OPTIONS, SAMPLERS, run
from tests.support.likelihood_bounds import assert_same_bounds

pytestmark = pytest.mark.filterwarnings("error")

GRAPHS = ("absorbing", "uniform")
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the composed model and the bound plain model ---------------------


def d3pm(graph: str, vocab_size: int, num_steps: int) -> DiffusionMethod:
    """D3PM on ``num_steps`` steps, with a schedule that ends in the prior.
    The mask token of absorbing diffusion is the last id."""
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    objective = D3PMObjective(num_steps)
    if graph == "absorbing":
        return mdlm_method(
            mask_token_id=vocab_size - 1, schedule=schedule, objective=objective
        )
    return DiffusionMethod(
        UniformDiffusion(schedule, vocab_size), SoftmaxParameterization(), objective
    )


def bound_of(composed: DiffusionLanguageModel, method: DiffusionMethod) -> BoundMethod:
    """The plain Transformer with the weights, the dtype and the mode of the
    composed model's network, bound to ``method``."""
    today = composed.network
    assert isinstance(today, TransformerModel)
    assert isinstance(today.config, TransformerConfig)
    network = TransformerModel(today.config).to(next(today.parameters()).dtype)
    network.load_state_dict(network_weights(composed), strict=True)
    return method.bind(network.train(composed.training))


def pair(
    graph: str, seed: int = 30, dtype: str = "float32", dropout: float = 0.0
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The baseline's composed model and the plain Transformer with the same
    weights, bound to :func:`d3pm`."""
    composed = cases.d3pm(seed, cast(Any, graph))
    if dropout:
        network = composed.config.network
        assert isinstance(network, TransformerConfig)
        network.dropout = dropout
        weights = composed.state_dict()
        composed = DiffusionLanguageModel(composed.config)
        composed.load_state_dict(weights, strict=True)
    composed = composed.to(DTYPES[dtype])
    return composed, bound_of(composed, d3pm(graph, cases.VOCAB, cases.D3PM_STEPS))


@pytest.mark.parametrize("graph", GRAPHS)
def test_the_method_has_the_composed_models_components(graph: str) -> None:
    composed, bound = pair(graph)
    for mine, theirs in (
        (bound.process, composed.process),
        (bound.parameterization, composed.parameterization),
        (bound.objective, composed.objective),
    ):
        assert mine is not theirs
        assert type(mine) is type(theirs)
        assert to_config(mine) == to_config(theirs)
    assert bound.time_input == composed.config.time_input
    assert type(bound.network) is TransformerModel


# --- predictions -----------------------------------------------------------------

STATES = ("plain", "padded", "column_time", "structure")


def noisy(graph: str, batch: int, length: int, seed: int) -> DiffusionState:
    clean = cases.tokens(batch, length, seed=seed)
    draw = cases.masked_state if graph == "absorbing" else cases.uniform_state
    return draw(clean, seed + 1)


def state_of(graph: str, name: str) -> DiffusionState:
    length = 10
    plain = noisy(graph, 3, length, seed=40)
    if name == "padded":
        mask = torch.ones(3, length, dtype=torch.bool)
        mask[0, :2] = False
        mask[1, 7:] = False
        return DiffusionState(x=plain.x, t=plain.t, attention_mask=mask)
    if name == "column_time":
        return DiffusionState(x=plain.x, t=plain.t[:, None])
    if name == "structure":
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        return DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_structure=causal[None, None],
            position_ids=torch.arange(length)[None] + 2,
        )
    return plain


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", STATES)
@pytest.mark.parametrize("graph", GRAPHS)
def test_the_prediction_is_the_composed_models(
    graph: str, name: str, dtype: str
) -> None:
    composed, bound = pair(graph, dtype=dtype)
    state = state_of(graph, name)
    with torch.no_grad():
        actual, expected = on_copies(
            state, bound.eval().predict, composed.eval().predict
        )
    assert_same_prediction(actual, expected)
    # The network computes in its dtype; the log-probabilities are float32.
    assert next(bound.network.parameters()).dtype == DTYPES[dtype]
    assert actual.log_probs is not None and actual.log_probs.dtype == torch.float32


# --- the loss, the metrics and the gradients --------------------------------------


def batches(graph: str) -> list[dict[str, Tensor]]:
    """Two padded batches; with context where the objective takes it."""
    return cases.batches() if graph == "absorbing" else cases.whole_batches()


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("graph", GRAPHS)
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    graph: str, dtype: str, index: int, dropout: float
) -> None:
    composed, bound = pair(graph, dtype=dtype, dropout=dropout)
    batch = batches(graph)[index]
    composed.train()
    bound.train()
    generators = (record.seeded(12), record.seeded(12))

    # Dropout draws from the global generator, seeded alike.
    def theirs_on(own: dict[str, Tensor]) -> Any:
        torch.manual_seed(5)
        output = composed(**own, generator=generators[0])
        output.loss.backward()
        return output

    def mine_on(own: dict[str, Tensor]) -> Any:
        torch.manual_seed(5)
        output = bound.method.loss(bound.model, own, generator=generators[1])
        output.loss.backward()
        return output

    expected, actual = on_copies(batch, theirs_on, mine_on)
    assert torch.equal(generators[1].get_state(), generators[0].get_state())
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None and actual.metrics is not None
    assert set(expected.metrics) == {"nll_bound", "bpc", "aux_ce"}
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    mine = {name: p.grad for name, p in bound.network.named_parameters()}
    theirs = {name: p.grad for name, p in composed.network.named_parameters()}
    assert mine.keys() == theirs.keys()
    for name, gradient in theirs.items():
        assert gradient is not None, name
        assert_same(mine[name], gradient, name)
        assert bool(gradient.any()), name


def _messages(
    models: tuple[Any, ...], call: Callable[[Any], Any], error: type[Exception]
) -> set[str]:
    messages = set()
    for model in models:
        with pytest.raises(error) as refused:
            call(model)
        messages.add(str(refused.value))
    return messages


def test_uniform_diffusion_refuses_a_context_alike() -> None:
    models = pair("uniform")
    batch = cases.batches()[0]
    assert bool((batch["labels"][batch["attention_mask"].bool()] == -100).any())
    (message,) = _messages(models, lambda model: model(**batch), ValueError)
    assert "D3PMObjective does not support a target mask" in message
    assert "under uniform diffusion a clean context position" in message


# --- the sampler ------------------------------------------------------------------

ENDINGS = {
    "absorbing": ("to_zero", "denoise"),
    "uniform": ("to_zero", "stop", "denoise", "greedy"),
}
PROMPT = cases.tokens(2, 3, seed=50)
SAMPLES = [
    pytest.param(graph, final_step, prompted, form, id="-".join(label))
    for graph in GRAPHS
    for final_step in ENDINGS[graph]
    # A prompt is taken under absorbing diffusion only.
    for prompted in ((False, True) if graph == "absorbing" else (False,))
    for form in (("loop",) if final_step == "greedy" else ("loop", "step"))
    for label in [(graph, final_step, "prompt" if prompted else "free", form)]
]


def _sample(
    sampler: InterpolatingAncestralSampler, model: Any, prompted: bool, form: str
) -> tuple[Any, Tensor, int]:
    """The output, the generator afterwards and the number of network calls."""
    calls: list[None] = []
    handle = model.network.register_forward_hook(lambda *_: calls.append(None))
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(model)).sample
    generator = record.seeded(51)
    options: dict[str, Any] = (
        {"prompt_ids": PROMPT.clone()} if prompted else {"batch_size": 2}
    )
    try:
        output = sample(model, seq_len=12, generator=generator, **options)
    finally:
        handle.remove()
    return output, generator.get_state(), len(calls)


@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
@pytest.mark.parametrize(("graph", "final_step", "prompted", "form"), SAMPLES)
def test_the_sampler_gives_the_composed_models_samples(
    graph: str, final_step: str, prompted: bool, form: str, sampling_dtype: str | None
) -> None:
    composed, bound = pair(graph, seed=31)
    sampler, reference = (
        cases.interpolating_samplers(sampling_dtype)[final_step] for _ in range(2)
    )
    mine, my_state, my_calls = _sample(sampler, bound, prompted, form)
    theirs, their_state, their_calls = _sample(reference, composed, prompted, form)
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert_same(mine.num_masked, theirs.num_masked, "num_masked")
    assert torch.equal(my_state, their_state)
    # 8 steps, and one more prediction at the last time for two of the ends.
    expected = 9 if final_step in ("denoise", "greedy") else 8
    assert my_calls == their_calls == mine.nfe == theirs.nfe == expected


@pytest.mark.parametrize(
    ("final_step", "reason"),
    [
        (
            "stop",
            "final_step 'stop' may leave mask tokens in the output under the "
            "absorbing process MaskedDiffusion",
        ),
        # SUBS gives no logits, which is found before the last step's own rule.
        ("greedy", "requires a prediction with logits, but SUBSParameterization"),
    ],
)
def test_absorbing_diffusion_refuses_two_last_steps_alike(
    final_step: str, reason: str
) -> None:
    sampler = cases.interpolating_samplers(None)[final_step]
    (message,) = _messages(
        pair("absorbing"),
        lambda model: sampler.sample(model, batch_size=1, seq_len=4),
        IncompatibleComponentsError,
    )
    assert reason in message


def test_uniform_diffusion_refuses_a_prompt_alike() -> None:
    sampler = cases.interpolating_samplers(None)["to_zero"]
    (message,) = _messages(
        pair("uniform"),
        lambda model: sampler.sample(model, prompt_ids=PROMPT, seq_len=12),
        IncompatibleComponentsError,
    )
    assert "keeps a prompt fixed under absorbing diffusion only" in message
    assert message.endswith("but the model has UniformDiffusion")


# --- the discrete-time likelihood bound ---------------------------------------------


def _likelihood(
    model: Any, context: bool, steps: int | None, seed: int
) -> tuple[DiscreteTimeBound, Tensor]:
    ids = cases.tokens(2, 10, seed=60)
    generator = record.seeded(seed)
    bound = discrete_time_nelbo(
        model,
        ids,
        sampler=cases.bound_sampler(),
        target_mask=cases.bound_context(ids) if context else None,
        num_step_samples=steps,
        num_replicates=2,
        generator=generator,
    )
    return bound, generator.get_state()


@pytest.mark.parametrize("steps", [None, 3])
@pytest.mark.parametrize(
    ("graph", "context"),
    [("absorbing", False), ("absorbing", True), ("uniform", False)],
)
def test_the_likelihood_bound_is_the_composed_models(
    graph: str, context: bool, steps: int | None
) -> None:
    composed, bound = pair(graph, seed=31)
    expected, expected_state = _likelihood(composed, context, steps, seed=61)
    actual, actual_state = _likelihood(bound, context, steps, seed=61)
    assert expected.absorbing is (graph == "absorbing")
    assert expected.num_steps == cases.D3PM_STEPS
    assert torch.isfinite(expected.sequence_estimates).all()
    assert_same_bounds(actual, expected)
    assert torch.equal(actual_state, expected_state)


# --- the baseline recorded at the pinned commit -----------------------------------


def _add_training(outputs: record.Outputs, bound: BoundMethod, seed: int) -> None:
    """``record.add_training`` with the bound object; the gradients are named
    as the composed model's (``network.`` and the name)."""
    bound.train()
    graph = "uniform" if isinstance(bound.process, UniformDiffusion) else "absorbing"
    for index, batch in enumerate(batches(graph)):
        bound.zero_grad(set_to_none=True)
        output = bound(**batch, generator=record.seeded(seed + index))
        outputs.add(
            f"train/{index}/output", {"loss": output.loss, "metrics": output.metrics}
        )
        output.loss.backward()
        without = []
        for name, parameter in bound.network.named_parameters():
            if parameter.grad is None:
                without.append(f"network.{name}")
            else:
                key = f"train/{index}/grad/network.{name}"
                outputs.tensors[key] = parameter.grad.clone()
        outputs.values[f"train/{index}/without_gradient"] = without


@pytest.mark.recorded_environment
def test_the_bound_absorbing_outputs_match_the_baseline() -> None:
    # The procedure of record.d3pm_absorbing, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair("absorbing", seed=30)
        bound.eval()
        state = cases.masked_state(cases.tokens(2, 12, seed=380), seed=381)
        padded = cases.padded_state(cases.tokens(2, 12, seed=382), [3, 0], seed=383)
        with torch.no_grad():
            record.add_prediction(outputs, "predict", bound.predict(state))
            record.add_prediction(outputs, "padded", bound.predict(padded))
        _add_training(outputs, bound, seed=384)
    _compare_with_baseline("d3pm_absorbing", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_uniform_outputs_match_the_baseline() -> None:
    # The procedure of record.d3pm_uniform, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair("uniform", seed=32)
        bound.eval()
        state = cases.uniform_state(cases.tokens(2, 12, seed=400), seed=401)
        other = cases.uniform_state(cases.tokens(2, 12, seed=402), seed=403)
        padded = cases.with_right_padding(other, [3, 0])
        with torch.no_grad():
            record.add_prediction(outputs, "predict", bound.predict(state))
            record.add_prediction(outputs, "padded", bound.predict(padded))
        _add_training(outputs, bound, seed=404)
    _compare_with_baseline("d3pm_uniform", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_absorbing_samples_match_the_baseline() -> None:
    # The procedure of record.d3pm_absorbing_sampler, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair("absorbing", seed=31)
        every = cases.interpolating_samplers(None)
        samplers: dict[str, Any] = {name: every[name] for name in ENDINGS["absorbing"]}
        prompt = cases.tokens(2, 3, seed=386)
        record.add_canvas_samples(
            outputs, cast(Any, bound), samplers, prompt, seq_len=12, seed=387
        )
    _compare_with_baseline("d3pm_absorbing_sampler", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_uniform_samples_match_the_baseline() -> None:
    # The procedure of record.d3pm_uniform_sampler, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair("uniform", seed=33)
        samplers: dict[str, Any] = dict(cases.interpolating_samplers(None))
        record.add_samples(outputs, cast(Any, bound), samplers, seq_len=12, seed=406)
    _compare_with_baseline("d3pm_uniform_sampler", record.finish(outputs))


@pytest.mark.recorded_environment
@pytest.mark.parametrize(
    ("graph", "model_seed", "seed"),
    [
        pytest.param("absorbing", 31, 396, id="absorbing"),
        pytest.param("uniform", 33, 410, id="uniform"),
    ],
)
def test_the_bound_likelihood_matches_the_baseline(
    graph: str, model_seed: int, seed: int
) -> None:
    # The procedures of record.d3pm_absorbing_bound and
    # record.d3pm_uniform_bound, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(graph, seed=model_seed)
        record.add_discrete_time_bound(
            outputs, cast(Any, bound), context=graph == "absorbing", seed=seed
        )
    _compare_with_baseline(f"d3pm_{graph}_bound", record.finish(outputs))


# --- the goldens of the earlier implementation ------------------------------------

GOLDEN_STEPS = 16
GOLDENS = {
    "absorbing": "absorbing_d3pm_transformer",
    "uniform": "uniform_transformer",
}
# "model" is the loss of the case's own objective: D3PM's for the absorbing
# case only.
D3PM_LOSSES = [("absorbing", "model"), ("absorbing", "d3pm"), ("uniform", "d3pm")]
OTHER_LOSSES = [("absorbing", "mdlm"), ("absorbing", "mdlm_strata")]
D3PM_SAMPLES = [
    *(("absorbing", label) for label in GOLDEN_SAMPLERS),
    ("uniform", "interpolating"),
]


def golden_bound(graph: str, case: GoldenCase) -> BoundMethod:
    """The plain Transformer with the case's recorded weights, bound to D3PM
    on 16 steps, in eval mode."""
    return bound_of(golden_model(case), d3pm(graph, VOCAB, GOLDEN_STEPS)).eval()


def _compatible(entries: dict[str, Any]) -> set[str]:
    return {label for label, entry in entries.items() if "incompatible" not in entry}


def test_the_golden_scope_is_the_recorded_one() -> None:
    """Every compatible recorded sample of the two cases is compared, and
    every compatible loss but those of the score-entropy objective."""
    for graph, name in GOLDENS.items():
        meta = golden.load_tiny_case(name).meta
        assert _compatible(meta["samples"]) == {
            label for each, label in D3PM_SAMPLES if each == graph
        }
        compared = {
            label for each, label in D3PM_LOSSES + OTHER_LOSSES if each == graph
        }
        left_out = _compatible(meta["losses"]) - compared
        assert compared <= _compatible(meta["losses"])
        assert {meta["losses"][label]["class"] for label in left_out} == {
            "ScoreEntropyObjective"
        }
        assert meta["losses"]["d3pm"]["objective"] == (
            f"D3PMObjective(num_steps={GOLDEN_STEPS})"
        )


@pytest.mark.parametrize("key", ["a", "b", "c"])
@pytest.mark.parametrize("graph", GRAPHS)
def test_the_golden_predictions(golden_case, graph: str, key: str) -> None:
    case = golden_case(GOLDENS[graph])
    prefix = f"predict/{key}"
    fields = case.with_prefix(f"{prefix}/state")
    state = DiffusionState(
        x=fields["x"], t=fields["t"], attention_mask=fields.get("attention_mask")
    )
    with torch.no_grad():
        prediction = golden_bound(graph, case).predict(state)
    recorded = case.with_prefix(f"{prefix}/prediction")
    assert "log_probs" in recorded
    for field in ("log_probs", "x0", "log_score"):
        value = getattr(prediction, field)
        if field in recorded:
            golden.assert_matches(value, recorded[field], what=f"prediction {field}")
        else:
            assert value is None, field


@pytest.mark.parametrize("labelled", [False, True], ids=["no_labels", "labels"])
@pytest.mark.parametrize(("graph", "label"), D3PM_LOSSES + OTHER_LOSSES)
def test_the_golden_losses(golden_case, graph: str, label: str, labelled: bool) -> None:
    case = golden_case(GOLDENS[graph])
    entry = case.meta["losses"][label]
    bound = golden_bound(graph, case)
    if (graph, label) in OTHER_LOSSES:
        objective = GOLDEN_LOSSES[label]
        assert objective is not None
        bound = bound.method.swap(objective=objective()).bind(bound.model)
    assert type(bound.objective).__name__ == entry["class"]
    bound.train()
    for key in ("plain", "padded"):
        batch = case.with_prefix(f"batch/{key}")
        input_ids, attention_mask = batch["input_ids"], batch.get("attention_mask")
        generator = record.seeded(3)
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


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize(("graph", "label"), D3PM_SAMPLES)
def test_the_golden_samples(golden_case, graph: str, label: str, form: str) -> None:
    case = golden_case(GOLDENS[graph])
    bound = golden_bound(graph, case)
    sampler = SAMPLERS[label]()
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(bound)).sample
    result = run(sample, bound, **CALL_OPTIONS.get(label, {}))
    entry = case.meta["samples"][label]
    prefix = f"sample/{label}"
    output = result.output
    golden.assert_matches(output.tokens, case.tensor(f"{prefix}/tokens"), what="tokens")
    assert output.nfe == entry["nfe"]
    assert len(result.calls) == entry["model_calls"]
    golden.assert_matches(
        result.call_times, case.tensor(f"{prefix}/call_times"), what="call times"
    )
    golden.assert_matches(
        result.generator_next, case.tensor(f"{prefix}/generator_next"), what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]
