"""MDLM through ``mdlm_method`` bound to DLMKit's own ``TransformerModel``
against the golden outputs of the earlier implementation
(``tests/golden/tiny/mdlm_transformer``): the predictions of states a, b
and c, the losses ``model``, ``mdlm`` and ``mdlm_strata`` (the others are
the D3PM objective, which the case records as refused, and the
score-entropy objectives, which are not MDLM's) and the recorded
samplers, in the loop form and the step form. These are compared by the
goldens' own rule (``golden.assert_matches``): integer
tensors exactly; floating-point tensors with NaN at the same positions
(their payloads not compared) and, with the torch release the goldens were
recorded with and one thread, every other value with equal bits; with
another torch release (the predictions, the losses and the samples all
also run at the lower bounds) within the goldens' stated tolerance.

``tests/baseline/test_weighted_baseline.py`` compares the prediction, the loss,
the gradients and the samples (in both forms) with the recorded baseline,
cases ``transformer_mdlm`` and ``transformer_mdlm_sampler``. Here, beside the
goldens: the two forms of the preset sampler against each other, and the loss
through the method against the bound object's. The prediction is also compared
with the network's own output, and the loss, the metrics and the gradients with
those in float64, which is no reference for their values.
"""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.presets import mdlm_sampler
from dlmkit.objectives import D3PMObjective, MDLMObjective
from dlmkit.samplers import Sampler, StepSampler
from dlmkit.schedules import UniformTimeSampler
from dlmkit.types import DiffusionState
from tests.baseline import inputs, weighted
from tests.golden import golden
from tests.support.bound_families import with_dropout
from tests.support.comparisons import assert_same, assert_same_samples
from tests.support.golden_methods import golden_method
from tests.support.golden_samplers import CALL_OPTIONS, SAMPLERS, run
from tests.support.precision import assert_trains_as_in_float64
from tests.support.states import transformer_states as states


def test_the_loss_through_the_method_is_the_bound_objects() -> None:
    bound = weighted.transformer_mdlm()
    batch = inputs.batches()[0]
    expected = bound(**batch, generator=torch.Generator().manual_seed(3))
    out = bound.method.loss(
        bound.model, batch, generator=torch.Generator().manual_seed(3)
    )
    assert_same(out.loss, expected.loss, "loss")


@pytest.mark.parametrize("name", ["plain", "padded", "column_time", "structure"])
def test_the_prediction_is_read_from_the_networks_output(name: str) -> None:
    """The network called by itself with the state's tensors gives the logits:
    the mask token has no probability, and a token that is not the mask is
    itself."""
    bound = weighted.transformer_mdlm().eval()
    state = states()[name]
    batch, length = state.x.shape
    mask = state.attention_mask
    if state.attention_structure is not None:
        assert mask is None
        mask = state.attention_structure.expand(batch, 1, length, length)
    with torch.no_grad():
        prediction = bound.predict(state)
        output: Any = bound.network(
            input_ids=state.x,
            timestep=state.t.flatten(),
            attention_mask=mask,
            position_ids=state.position_ids,
        )
    logits = output.logits.double()
    expected = logits.index_fill(-1, torch.tensor(inputs.MASK), -torch.inf)
    itself = torch.nn.functional.one_hot(state.x, inputs.VOCAB).double().log()
    kept = state.x != inputs.MASK
    expected = torch.where(kept[..., None], itself, expected.log_softmax(-1))
    assert prediction.log_probs is not None and prediction.logits is None
    torch.testing.assert_close(
        prediction.log_probs.double(), expected, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
def test_the_loss_metrics_and_gradients_are_those_in_float64(
    index: int, dropout: float
) -> None:
    assert_trains_as_in_float64(
        lambda dtype: with_dropout(weighted.transformer_mdlm(), dropout).to(dtype),
        torch.float32,
        inputs.batches()[index],
        seed=12,
    )


def _sample(
    form: str, sampler: Sampler, model: Any, **options: Any
) -> tuple[Any, Tensor]:
    generator = torch.Generator().manual_seed(30)
    if form == "step":
        output = StepSampler(sampler.scheduler_bound(model)).sample_bound(
            model, generator=generator, **options
        )
    else:
        output = sampler.sample_bound(model, generator=generator, **options)
    return output, generator.get_state()


SAMPLER_CALLS = {
    "unconditional": {"batch_size": 2, "seq_len": 8},
    "prompted": {"prompt_ids": inputs.tokens(2, 3, seed=32), "seq_len": 8},
}


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
def test_the_two_forms_of_the_preset_sampler_give_the_same_samples(call: str) -> None:
    bound = weighted.transformer_mdlm()
    options = SAMPLER_CALLS[call]
    loop, step = (
        _sample(form, mdlm_sampler(), bound, **options) for form in ("loop", "step")
    )
    assert_same_samples(step, loop)
    assert loop[0].nfe == 1001


# --- the goldens of the earlier implementation ------------------------------------

GOLDEN = "mdlm_transformer"
GOLDEN_LOSSES: dict[str, Callable[[], Any] | None] = {
    "model": None,
    "mdlm": MDLMObjective,
    "mdlm_strata": lambda: MDLMObjective(
        UniformTimeSampler(eps=1e-3, independent_strata=True)
    ),
}
GOLDEN_SAMPLERS = [
    "masked_reveal",
    "mdlm_preset",
    "masked_float64",
    "confidence",
    "interpolating",
]


def test_the_golden_scope_is_the_recorded_one() -> None:
    meta = golden.load_tiny_case(GOLDEN).meta
    assert set(GOLDEN_LOSSES) < set(meta["losses"])
    # The losses left out: D3PM, which the case records as refused, and the
    # score-entropy objectives, which are not MDLM's objective (the case
    # records two of the three as refused with SUBS).
    left_out = set(meta["losses"]) - set(GOLDEN_LOSSES)
    assert left_out == {
        "d3pm",
        "score_entropy",
        "score_entropy_log_score",
        "score_entropy_independent",
    }
    assert "incompatible" in meta["losses"]["d3pm"]
    compatible = {
        label for label, entry in meta["samples"].items() if "incompatible" not in entry
    }
    assert compatible == set(GOLDEN_SAMPLERS)


@pytest.mark.parametrize("key", ["a", "b", "c"])
def test_the_golden_predictions(golden_case, key: str) -> None:
    case = golden_case(GOLDEN)
    bound = golden_method(case)
    seen: dict[str, Any] = {}

    def hook(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
        seen["network"] = (kwargs, output)

    handle = bound.network.register_forward_hook(hook, with_kwargs=True)
    fields = case.with_prefix(f"predict/{key}/state")
    state = DiffusionState(
        x=fields["x"], t=fields["t"], attention_mask=fields.get("attention_mask")
    )
    torch.manual_seed(0)
    with torch.no_grad():
        prediction = bound.predict(state)
    handle.remove()
    prefix = f"predict/{key}"
    kwargs, output = seen["network"]
    golden.assert_matches(
        kwargs["timestep"], case.tensor(f"{prefix}/denoiser/input/t"), what="time"
    )
    golden.assert_matches(
        output.logits, case.tensor(f"{prefix}/denoiser/output"), what="network output"
    )
    recorded = case.with_prefix(f"{prefix}/prediction")
    for field in ("log_probs", "x0", "log_score"):
        value = getattr(prediction, field)
        if field in recorded:
            golden.assert_matches(value, recorded[field], what=f"prediction {field}")
        else:
            assert value is None, field


def _collated_labels(input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
    if attention_mask is None:
        return input_ids.clone()
    return torch.where(
        attention_mask.bool(), input_ids, torch.full_like(input_ids, -100)
    )


@pytest.mark.parametrize("labelled", [False, True], ids=["no_labels", "labels"])
@pytest.mark.parametrize("label", list(GOLDEN_LOSSES))
def test_the_golden_losses(golden_case, label: str, labelled: bool) -> None:
    case = golden_case(GOLDEN)
    entry = case.meta["losses"][label]
    bound = golden_method(case)
    objective = GOLDEN_LOSSES[label]
    if objective is not None:
        bound = bound.method.swap(objective=objective()).bind(bound.model)
    assert type(bound.objective).__name__ == entry["class"]
    bound.train()
    for key in ("plain", "padded"):
        batch = case.with_prefix(f"batch/{key}")
        input_ids, attention_mask = batch["input_ids"], batch.get("attention_mask")
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(3)
        labels = _collated_labels(input_ids, attention_mask) if labelled else None
        out = bound(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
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


def test_the_golden_refusal_of_d3pm(golden_case) -> None:
    case = golden_case(GOLDEN)
    method = golden_method(case).method
    with pytest.raises(IncompatibleComponentsError) as caught:
        method.swap(objective=D3PMObjective(16))
    assert str(caught.value) == case.meta["losses"]["d3pm"]["incompatible"]


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", golden.confidence_marked(GOLDEN_SAMPLERS))
def test_the_golden_samples(golden_case, label: str, form: str) -> None:
    case = golden_case(GOLDEN)
    bound = golden_method(case)
    sampler = SAMPLERS[label]()
    sample = sampler.sample_bound
    if form == "step":
        sample = StepSampler(sampler.scheduler_bound(bound)).sample_bound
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
    assert output.final_state is None
    golden.assert_matches(
        result.generator_next, case.tensor(f"{prefix}/generator_next"), what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]
