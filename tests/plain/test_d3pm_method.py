"""D3PM (absorbing and uniform diffusion, the discrete-time objective on ``T``
steps) as a method bound to DLMKit's own ``TransformerModel``.

``tests/plain/test_weighted_baseline.py`` compares the prediction, the loss,
the metrics, the gradients, the samples in the loop form and the discrete-time
likelihood bound with the recorded baseline, cases ``d3pm_absorbing`` and
``d3pm_uniform`` with their ``_sampler`` and ``_bound``. Here:

- the prediction against the network's own output, read by the formula of the
  parameterization; a loss in float32 and bfloat16 against the one in float64;
  the step form of ``InterpolatingAncestralSampler`` against its loop form,
  with each last step the process allows (``"greedy"`` has no step form);
- the golden outputs of the earlier implementation (``tests/golden/tiny``),
  compared by the goldens' own rule. ``absorbing_d3pm_transformer`` is this
  method on 16 steps: the predictions, the losses of D3PM's and MDLM's
  objectives and the samples. ``uniform_transformer`` was built with another
  objective but records D3PM's loss too: its predictions, that loss and the
  sample. The goldens hold no gradients and no likelihood bound.

The method is built from the public classes and ``mdlm_method``: no preset is
D3PM's.
"""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation.metrics.discrete_time import (
    DiscreteTimeBound,
    discrete_time_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.methods.presets import mdlm_method
from dlmkit.models import TransformerModel
from dlmkit.objectives import D3PMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import InterpolatingAncestralSampler, StepSampler
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.plain.baseline import inputs, procedures, weighted
from tests.plain.test_transformer_mdlm import (
    GOLDEN_LOSSES,
    GOLDEN_SAMPLERS,
    _collated_labels,
)
from tests.support.comparisons import assert_same, assert_same_prediction
from tests.support.golden_methods import VOCAB, golden_method
from tests.support.golden_samplers import CALL_OPTIONS, SAMPLERS, run
from tests.support.states import D3PM_STATES as STATES
from tests.support.states import d3pm_state as state_of

pytestmark = pytest.mark.filterwarnings("error")

GRAPHS = ("absorbing", "uniform")
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the method -------------------------------------------------------------------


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


def bound_model(graph: str, seed: int = 30, dtype: str = "float32") -> BoundMethod:
    return weighted.d3pm(seed, graph).to(DTYPES[dtype])


@pytest.mark.parametrize("graph", GRAPHS)
def test_the_components(graph: str) -> None:
    bound = bound_model(graph)
    schedule = {"type": "log_linear", "eps": 0.0}
    absorbing = graph == "absorbing"
    assert to_config(bound.process) == (
        {"type": "masked", "schedule": schedule, "mask_token_id": inputs.MASK}
        if absorbing
        else {"type": "uniform", "schedule": schedule, "vocab_size": inputs.VOCAB}
    )
    assert to_config(bound.parameterization) == {
        "type": "subs" if absorbing else "softmax"
    }
    steps = inputs.D3PM_STEPS
    assert to_config(bound.objective) == {
        "type": "d3pm",
        "num_steps": steps,
        "aux_weight": 0.01,
        "time_sampler": {
            "type": "discrete",
            "num_steps": steps,
            "low_discrepancy": True,
        },
    }
    assert bound.time_input == "t"
    assert type(bound.network) is TransformerModel
    built = d3pm(graph, inputs.VOCAB, steps)
    for name in ("process", "parameterization", "objective"):
        assert to_config(getattr(built, name)) == to_config(getattr(bound, name))


# --- predictions -----------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", STATES)
@pytest.mark.parametrize("graph", GRAPHS)
def test_the_prediction_is_read_from_the_networks_output(
    graph: str, name: str, dtype: str
) -> None:
    """The network called by itself with the state's tensors gives the logits.
    On uniform diffusion their softmax is the prediction. On absorbing
    diffusion the mask token has no probability, and a token that is not the
    mask is itself."""
    bound = bound_model(graph, dtype=dtype).eval()
    state = state_of(graph, name)
    structure = state.attention_structure
    batch, length = state.x.shape
    mask = state.attention_mask
    if structure is not None:
        mask = structure.expand(batch, 1, length, length)
    with torch.no_grad():
        prediction = bound.predict(state)
        output: Any = bound.network(
            input_ids=state.x,
            timestep=state.t.flatten(),
            attention_mask=mask,
            position_ids=state.position_ids,
        )
    logits = output.logits
    # The network computes in its dtype; the log-probabilities are float32.
    assert next(bound.network.parameters()).dtype == DTYPES[dtype]
    log_probs = prediction.log_probs
    assert log_probs is not None and log_probs.dtype == torch.float32
    logits = logits.double()
    if graph == "absorbing":
        assert prediction.logits is None
        expected = logits.index_fill(-1, torch.tensor(inputs.MASK), -torch.inf)
        expected = expected.log_softmax(-1)
        kept = state.x != inputs.MASK
        itself = torch.nn.functional.one_hot(state.x, inputs.VOCAB).double().log()
        expected = torch.where(kept[..., None], itself, expected)
    else:
        assert_same(prediction.logits, output.logits, "logits")
        expected = logits.log_softmax(-1)
    torch.testing.assert_close(log_probs.double(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("graph", GRAPHS)
def test_a_time_per_row_may_be_a_column(graph: str, dtype: str) -> None:
    bound = bound_model(graph, dtype=dtype).eval()
    with torch.no_grad():
        column, plain = (
            bound.predict(state_of(graph, name)) for name in ("column_time", "plain")
        )
    assert_same_prediction(column, plain)


# --- the loss, the metrics and the gradients --------------------------------------


def batches(graph: str) -> list[dict[str, Tensor]]:
    """Two padded batches; with context where the objective takes it."""
    return inputs.batches() if graph == "absorbing" else inputs.whole_batches()


def _train(graph: str, dtype: str, index: int) -> tuple[Any, dict[str, Any]]:
    bound = bound_model(graph, dtype=dtype).train()
    output = bound(**batches(graph)[index], generator=procedures.seeded(12))
    output.loss.backward()
    return output, {name: p.grad for name, p in bound.network.named_parameters()}


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(("dtype", "tolerance"), [("float32", 1e-5), ("bfloat16", 0.1)])
@pytest.mark.parametrize("graph", GRAPHS)
def test_the_loss_and_the_metrics_are_those_in_float64(
    graph: str, dtype: str, tolerance: float, index: int
) -> None:
    """Within the precision of the dtype, with the same draws; every
    parameter has a gradient."""
    output, gradients = _train(graph, dtype, index)
    exact, _ = _train(graph, "float64", index)
    assert set(output.metrics) == set(exact.metrics) == {"nll_bound", "bpc", "aux_ce"}
    found, expected = (
        {"loss": out.loss.detach(), **out.metrics} for out in (output, exact)
    )
    for name, value in expected.items():
        torch.testing.assert_close(
            torch.as_tensor(found[name]).double(),
            torch.as_tensor(value).double(),
            rtol=tolerance,
            atol=tolerance,
        )
    for name, gradient in gradients.items():
        assert gradient is not None and bool(gradient.any()), name


def _message(call: Callable[[], Any], error: type[Exception]) -> str:
    with pytest.raises(error) as refused:
        call()
    return str(refused.value)


def test_uniform_diffusion_refuses_a_context() -> None:
    bound = bound_model("uniform")
    batch = inputs.batches()[0]
    assert bool((batch["labels"][batch["attention_mask"].bool()] == -100).any())
    message = _message(lambda: bound(**batch), ValueError)
    assert "D3PMObjective does not support a target mask" in message
    assert "under uniform diffusion a clean context position" in message


# --- the sampler ------------------------------------------------------------------

ENDINGS = {
    "absorbing": ("to_zero", "denoise"),
    "uniform": ("to_zero", "stop", "denoise", "greedy"),
}
PROMPT = inputs.tokens(2, 3, seed=50)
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
    generator = procedures.seeded(51)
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
def test_the_sampler_gives_the_loop_forms_samples(
    graph: str, final_step: str, prompted: bool, form: str, sampling_dtype: str | None
) -> None:
    """In each form; the loop form's own are checked for the number of calls,
    the prompt and the tokens, and against the record elsewhere."""
    bound = bound_model(graph, seed=31)
    sampler, again = (
        inputs.interpolating_samplers(sampling_dtype)[final_step] for _ in range(2)
    )
    mine, my_state, my_calls = _sample(sampler, bound, prompted, form)
    loop, loop_state, loop_calls = _sample(again, bound, prompted, "loop")
    assert mine.keys() == loop.keys()
    assert_same(mine.tokens, loop.tokens, "tokens")
    assert_same(mine.num_masked, loop.num_masked, "num_masked")
    assert torch.equal(my_state, loop_state)
    # 8 steps, and one more prediction at the last time for two of the ends.
    expected = 9 if final_step in ("denoise", "greedy") else 8
    assert my_calls == loop_calls == mine.nfe == loop.nfe == expected
    assert mine.tokens.shape == (2, 12)
    if graph == "absorbing":
        assert not bool((mine.tokens == inputs.MASK).any())
    if prompted:
        assert torch.equal(mine.tokens[:, :3], PROMPT)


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
def test_absorbing_diffusion_refuses_two_last_steps(
    final_step: str, reason: str
) -> None:
    sampler = inputs.interpolating_samplers(None)[final_step]
    bound = bound_model("absorbing")
    message = _message(
        lambda: sampler.sample(bound, batch_size=1, seq_len=4),
        IncompatibleComponentsError,
    )
    assert reason in message


def test_uniform_diffusion_refuses_a_prompt() -> None:
    sampler = inputs.interpolating_samplers(None)["to_zero"]
    bound = bound_model("uniform")
    message = _message(
        lambda: sampler.sample(bound, prompt_ids=PROMPT, seq_len=12),
        IncompatibleComponentsError,
    )
    assert "keeps a prompt fixed under absorbing diffusion only" in message
    assert message.endswith("but the model has UniformDiffusion")


# --- the discrete-time likelihood bound ---------------------------------------------


def _likelihood(
    model: Any, context: bool, steps: int | None, seed: int
) -> tuple[DiscreteTimeBound, Tensor]:
    ids = inputs.tokens(2, 10, seed=60)
    generator = procedures.seeded(seed)
    bound = discrete_time_nelbo(
        model,
        ids,
        sampler=inputs.bound_sampler(),
        target_mask=inputs.bound_context(ids) if context else None,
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
def test_the_likelihood_bound_in_float32_is_that_in_float64(
    graph: str, context: bool, steps: int | None
) -> None:
    (found, state), (exact, exact_state) = (
        _likelihood(bound_model(graph, 31, dtype), context, steps, seed=61)
        for dtype in ("float32", "float64")
    )
    assert found.absorbing is (graph == "absorbing")
    assert found.num_steps == inputs.D3PM_STEPS
    assert torch.isfinite(found.sequence_estimates).all()
    torch.testing.assert_close(
        found.sequence_estimates.double(),
        exact.sequence_estimates.double(),
        rtol=1e-4,
        atol=1e-4,
    )
    assert torch.equal(state, exact_state)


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
    return d3pm(graph, VOCAB, GOLDEN_STEPS).bind(golden_method(case).model).eval()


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
