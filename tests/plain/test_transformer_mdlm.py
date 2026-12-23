"""MDLM through ``mdlm_method`` bound to DLMKit's own ``TransformerModel``
reproduces the composed model, against three references:

- the composed model in the same process
  (``DiffusionLanguageModel(mdlm_config(network=<the same TransformerConfig>))``
  with the same weights), bit for bit (equal dtype, shape and bit patterns,
  and no NaN): every field of the prediction, the loss and the metrics, the
  gradients (by parameter name, without the composed model's ``network.``
  prefix), and the sampler's tokens, number of calls and the generator
  afterwards, in the loop form and the step form;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``transformer_mdlm`` and ``transformer_mdlm_sampler``, bit for bit
  likewise, compared only where the environment is the recorded one (else
  skipped as not run);
- the golden outputs of the earlier implementation
  (``tests/golden/tiny/mdlm_transformer``): the predictions of states a, b
  and c, the losses ``model``, ``mdlm`` and ``mdlm_strata`` (the others are
  the D3PM objective, which the case records as refused, and the
  score-entropy objectives, which are not MDLM's) and the recorded
  samplers, in both forms. These are compared by the goldens' own rule
  (``golden.assert_matches``), not bit for bit in the sense above: integer
  tensors exactly; floating-point tensors with NaN at the same positions
  (their payloads not compared) and, with the torch release the goldens were
  recorded with and one thread (the losses and samples run only in the
  recorded environment, so there), every other value with equal bits; with
  another torch release (the predictions, which also run at the lower
  bounds) within the goldens' stated tolerance.

Both the composed model and the bound object call the same prediction and
loss functions, so the same-process comparison does not catch a regression
of those functions; the baseline and the goldens do.
"""

import json
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import mdlm_method, mdlm_sampler
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, TransformerConfig, TransformerModel
from dlmkit.objectives import D3PMObjective, MDLMObjective
from dlmkit.samplers import Sampler, StepSampler
from dlmkit.schedules import UniformTimeSampler
from dlmkit.types import DiffusionState, Prediction
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.plain.baseline import cases, manifest, record
from tests.support.bits import assert_same_bits, same_values
from tests.support.golden_models import (
    CASES,
    VOCAB,
    convert_recorded_state_dict,
    golden_model,
)
from tests.support.golden_samplers import CALL_OPTIONS, SAMPLERS, run

FIELDS = ("log_probs", "x0", "log_score", "logits")


def network_weights(composed: DiffusionLanguageModel) -> dict[str, Tensor]:
    """The composed model's weights under the plain network's names; the
    composed model holds no other tensor."""
    state_dict = composed.state_dict()
    assert all(name.startswith("network.") for name in state_dict)
    return {name.removeprefix("network."): value for name, value in state_dict.items()}


def pair(
    seed: int = 0, dropout: float = 0.0
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The composed model of the baseline's MDLM case and the plain
    Transformer with the same weights, bound to ``mdlm_method``."""
    composed = cases.transformer_mdlm(seed=seed, dropout=dropout)
    network = TransformerModel(cases.transformer_network(dropout))
    network.load_state_dict(network_weights(composed), strict=True)
    return composed, mdlm_method(mask_token_id=cases.MASK).bind(network)


def assert_same(actual: Tensor | None, expected: Tensor | None, what: str) -> None:
    if expected is None:
        assert actual is None, what
        return
    assert actual is not None, what
    assert_same_bits(actual, expected, what)
    # Equal bits let a NaN match a NaN with the same payload; none of these
    # comparisons expects a NaN, and the composed and the plain path share
    # the prediction and loss code, so a NaN on both sides must still fail.
    if expected.is_floating_point() or expected.is_complex():
        assert not bool(expected.isnan().any()), f"{what}: NaN"


def assert_same_prediction(actual: Prediction, expected: Prediction) -> None:
    for field in FIELDS:
        assert_same(getattr(actual, field), getattr(expected, field), field)


# --- the composed model in the same process --------------------------------------


def states() -> dict[str, DiffusionState]:
    clean = cases.tokens(3, 10, seed=10)
    plain = cases.masked_state(clean, seed=11)
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[1, 7:] = False
    length = 8
    return {
        "plain": plain,
        "padded": DiffusionState(x=plain.x, t=plain.t, attention_mask=mask),
        "column_time": DiffusionState(x=plain.x, t=plain.t[:, None]),
        "structure": DiffusionState(
            x=plain.x[:, :length],
            t=plain.t,
            attention_structure=torch.ones(length, length, dtype=torch.bool).tril()[
                None, None
            ],
            position_ids=torch.arange(length)[None] + 2,
        ),
    }


@pytest.mark.parametrize("name", ["plain", "padded", "column_time", "structure"])
def test_the_prediction_is_the_composed_models(name: str) -> None:
    composed, bound = pair()
    composed.eval()
    bound.eval()
    state = states()[name]
    with torch.no_grad():
        assert_same_prediction(bound.predict(state), composed.predict(state))


def _gradients(model: torch.nn.Module, prefix: str) -> dict[str, Tensor | None]:
    return {
        name.removeprefix(prefix): parameter.grad
        for name, parameter in model.named_parameters()
    }


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    index: int, dropout: float
) -> None:
    # With dropout, both draw it from the global generator, seeded alike.
    composed, bound = pair(dropout=dropout)
    batch = cases.batches()[index]
    composed.train()
    bound.train()
    torch.manual_seed(5)
    expected = composed(**batch, generator=torch.Generator().manual_seed(12))
    expected.loss.backward()
    torch.manual_seed(5)
    actual = bound(**batch, generator=torch.Generator().manual_seed(12))
    actual.loss.backward()
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    plain = _gradients(bound.network, "")
    reference = _gradients(composed, "network.")
    assert plain.keys() == reference.keys()
    for name, gradient in reference.items():
        assert_same(plain[name], gradient, name)
    assert any(gradient is not None for gradient in plain.values())


def test_the_loss_through_the_method_is_the_bound_objects() -> None:
    composed, bound = pair()
    batch = cases.batches()[0]
    expected = composed(**batch, generator=torch.Generator().manual_seed(3))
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
    "prompted": {"prompt_ids": cases.tokens(2, 3, seed=32), "seq_len": 8},
}


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("form", ["loop", "step"])
def test_the_preset_sampler_gives_the_composed_models_samples(
    form: str, call: str
) -> None:
    composed, bound = pair()
    options = SAMPLER_CALLS[call]
    expected, expected_state = _sample(form, mdlm_sampler(), composed, **options)
    actual, actual_state = _sample(form, mdlm_sampler(), bound, **options)
    assert_same(actual.tokens, expected.tokens, "tokens")
    assert actual.nfe == expected.nfe == 1001
    assert_same(actual.num_masked, expected.num_masked, "num_masked")
    assert torch.equal(actual_state, expected_state)


# --- the baseline recorded at the pinned commit -----------------------------------

BASELINE = Path(record.__file__).resolve().parent
MANIFEST = manifest.load(BASELINE)


def _holder(case: str) -> str:
    (part,) = [p["name"] for p in MANIFEST["parts"] if case in p["cases"]]
    return part


@cache
def _file(part: str) -> dict[str, Any]:
    return json.loads((BASELINE / f"{part}.json").read_text())


@cache
def _tensors(part: str) -> dict[str, Tensor]:
    return load_file(BASELINE / f"{part}.safetensors")


def _compare_with_baseline(case: str, outputs: record.Outputs) -> None:
    part = _holder(case)
    with record.one_thread():
        here = record.environment()
    recorded = _file(part)["provenance"]["environment"]
    differences = [
        f"{name}: recorded {recorded.get(name)!r}, here {here.get(name)!r}"
        for name in sorted(set(recorded) | set(here))
        if recorded.get(name) != here.get(name)
    ]
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )
    entry = _file(part)["cases"][case]
    assert sorted(outputs.tensors) == entry["tensors"]
    tensors = _tensors(part)
    for key, value in outputs.tensors.items():
        assert_same(value, tensors[f"{case}/{key}"], key)
    assert same_values(outputs.values, entry["values"])


@pytest.mark.recorded_environment
def test_the_bound_prediction_loss_and_gradients_match_the_baseline() -> None:
    # The procedure of record.transformer_mdlm, with the bound object; the
    # gradients are named as the composed model's (network. and the name).
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=0)
        bound.eval()
        state = cases.masked_state(cases.tokens(3, 10, seed=10), seed=11)
        with torch.no_grad():
            record.add_prediction(outputs, "predict", bound.predict(state))
        bound.train()
        bound.zero_grad(set_to_none=True)
        output = bound(**cases.batches()[0], generator=record.seeded(12))
        outputs.add("train/output", {"loss": output.loss, "metrics": output.metrics})
        output.loss.backward()
        without = []
        for name, parameter in bound.network.named_parameters():
            if parameter.grad is None:
                without.append(f"network.{name}")
            else:
                outputs.tensors[f"train/grad/network.{name}"] = parameter.grad.clone()
        outputs.values["train/without_gradient"] = without
    _compare_with_baseline("transformer_mdlm", outputs)


@pytest.mark.recorded_environment
@pytest.mark.parametrize("form", ["loop", "step"])
def test_the_bound_samples_match_the_baseline(form: str) -> None:
    # The procedure of record.transformer_mdlm_sampler, with the bound
    # object; the step form, driven by the generic loop, gives the same
    # record.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=0)
        sampler = cases.ancestral_sampler()
        sample = sampler.sample if form == "loop" else None
        if sample is None:
            sample = StepSampler(sampler.scheduler(bound)).sample
        generator = record.seeded(30)
        out = sample(bound, batch_size=3, seq_len=10, generator=generator)
        record.add_sample(outputs, "unconditional", out, generator)
        generator = record.seeded(31)
        prompt = cases.tokens(2, 3, seed=32)
        out = sample(bound, prompt_ids=prompt, seq_len=10, generator=generator)
        record.add_sample(outputs, "prompted", out, generator)
    _compare_with_baseline("transformer_mdlm_sampler", outputs)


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


def golden_bound(case: GoldenCase) -> BoundMethod:
    """The plain Transformer of the golden case with its recorded weights,
    bound to ``mdlm_method`` (the case's composed model is
    ``mdlm_config(network=...)``, whose mask token is the last id), in eval
    mode."""
    config = CASES[GOLDEN]()
    torch.manual_seed(0)
    assert isinstance(config.network, TransformerConfig)
    assert isinstance(config.process, dict)
    network = TransformerModel(config.network)
    weights = convert_recorded_state_dict(case.state_dict)
    network.load_state_dict(
        {name.removeprefix("network."): value for name, value in weights.items()},
        strict=True,
    )
    mask_token_id = VOCAB - 1
    assert config.process["mask_token_id"] == mask_token_id
    method = mdlm_method(mask_token_id=mask_token_id)
    return method.bind(network).eval()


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


@pytest.mark.recorded_environment
@pytest.mark.parametrize("key", ["a", "b", "c"])
def test_the_golden_predictions(golden_case, key: str) -> None:
    case = golden_case(GOLDEN)
    bound = golden_bound(case)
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


@pytest.mark.recorded_environment
@pytest.mark.parametrize("labelled", [False, True], ids=["no_labels", "labels"])
@pytest.mark.parametrize("label", list(GOLDEN_LOSSES))
def test_the_golden_losses(golden_case, label: str, labelled: bool) -> None:
    case = golden_case(GOLDEN)
    entry = case.meta["losses"][label]
    bound = golden_bound(case)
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
    method = golden_bound(case).method
    with pytest.raises(IncompatibleComponentsError) as caught:
        method.swap(objective=D3PMObjective(16))
    assert str(caught.value) == case.meta["losses"]["d3pm"]["incompatible"]


@pytest.mark.recorded_environment
@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", GOLDEN_SAMPLERS)
def test_the_golden_samples(golden_case, label: str, form: str) -> None:
    case = golden_case(GOLDEN)
    bound = golden_bound(case)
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


def test_the_golden_bound_and_composed_models_hold_the_same_weights(
    golden_case,
) -> None:
    case = golden_case(GOLDEN)
    bound = golden_bound(case)
    composed = golden_model(case)
    plain = bound.network.state_dict()
    assert network_weights(composed).keys() == plain.keys()
    for name, value in network_weights(composed).items():
        assert torch.equal(plain[name], value), name
