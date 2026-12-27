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

``tests/plain/test_weighted_baseline.py`` compares the prediction, the loss,
the gradients and the samples (in both forms) with the recorded baseline,
cases ``transformer_mdlm`` and ``transformer_mdlm_sampler``. Here, beside the
goldens: the two forms of the preset sampler against each other, and the loss
through the method against the bound object's.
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
from tests.golden import golden
from tests.plain.baseline import inputs, weighted
from tests.support.comparisons import assert_same, assert_same_samples
from tests.support.golden_methods import golden_method
from tests.support.golden_samplers import CALL_OPTIONS, SAMPLERS, run


def test_the_loss_through_the_method_is_the_bound_objects() -> None:
    bound = weighted.transformer_mdlm()
    batch = inputs.batches()[0]
    expected = bound(**batch, generator=torch.Generator().manual_seed(3))
    out = bound.method.loss(
        bound.model, batch, generator=torch.Generator().manual_seed(3)
    )
    assert_same(out.loss, expected.loss, "loss")


def _sample(
    form: str, sampler: Sampler, model: Any, **options: Any
) -> tuple[Any, Tensor]:
    generator = torch.Generator().manual_seed(30)
    if form == "step":
        output = StepSampler(sampler.scheduler(model)).sample(
            model, generator=generator, **options
        )
    else:
        output = sampler.sample(model, generator=generator, **options)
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
@pytest.mark.parametrize("label", GOLDEN_SAMPLERS)
def test_the_golden_samples(golden_case, label: str, form: str) -> None:
    case = golden_case(GOLDEN)
    bound = golden_method(case)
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
    assert output.final_state is None
    golden.assert_matches(
        result.generator_next, case.tensor(f"{prefix}/generator_next"), what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]
