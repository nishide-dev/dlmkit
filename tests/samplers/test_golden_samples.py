"""The samplers reproduce the earlier implementation's recorded samples
(tests/golden/tiny, ``sample/...``): for every case and every sampler that was
recorded on it, the tokens, the number of model calls, the time of every
call, the final continuous state of continuous methods, and the generator's
state and next draws afterwards. The samplers the earlier implementation
rejected are rejected when sampling starts. The step forms, driven by the
generic loop, reproduce the same records."""

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.samplers import StepSampler
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.models.test_golden_tiny import _model
from tests.samplers.golden_samplers import CALL_OPTIONS, SAMPLERS, run

NAMES = golden.tiny_case_names()
RECORDED = [
    (name, label)
    for name in NAMES
    for label in golden.load_tiny_case(name).meta["samples"]
]


def test_every_recorded_sampler_has_a_construction() -> None:
    assert {label for _, label in RECORDED} == set(SAMPLERS)


def _check(case: GoldenCase, label: str, result) -> None:
    entry = case.meta["samples"][label]
    prefix = f"sample/{label}"
    output = result.output
    golden.assert_matches(output.tokens, case.tensor(f"{prefix}/tokens"), what="tokens")
    assert output.nfe == entry["nfe"]
    assert len(result.calls) == entry["model_calls"]
    golden.assert_matches(
        result.call_times, case.tensor(f"{prefix}/call_times"), what="call times"
    )
    final_state = case.tensors.get(f"{prefix}/final_state")
    if final_state is None:
        assert output.final_state is None
    else:
        golden.assert_matches(output.final_state, final_state, what="final state")
    golden.assert_matches(
        result.generator_next, case.tensor(f"{prefix}/generator_next"), what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]


@pytest.mark.parametrize(("name", "label"), RECORDED)
def test_samples_match(golden_case, name: str, label: str) -> None:
    case = golden_case(name)
    model = _model(case)
    sampler = SAMPLERS[label]()
    options = CALL_OPTIONS.get(label, {})
    if "incompatible" in case.meta["samples"][label]:
        with pytest.raises(IncompatibleComponentsError):
            run(sampler.sample, model, **options)
        return
    _check(case, label, run(sampler.sample, model, **options))


@pytest.mark.parametrize(("name", "label"), RECORDED)
def test_step_forms_match(golden_case, name: str, label: str) -> None:
    case = golden_case(name)
    model = _model(case)
    sampler = SAMPLERS[label]()
    if "incompatible" in case.meta["samples"][label]:
        with pytest.raises(IncompatibleComponentsError):
            sampler.scheduler(model)
        return
    loop = StepSampler(sampler.scheduler(model))
    _check(case, label, run(loop.sample, model, **CALL_OPTIONS.get(label, {})))


def test_sampling_leaves_the_global_generator_alone(golden_case) -> None:
    case = golden_case("mdlm_ddit")
    model = _model(case)
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    SAMPLERS["masked_reveal"]().sample(
        model, batch_size=2, seq_len=16, generator=torch.Generator().manual_seed(5)
    )
    assert torch.equal(torch.random.get_rng_state(), before)
