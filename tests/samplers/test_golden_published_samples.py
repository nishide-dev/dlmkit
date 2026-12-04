"""The presets' samplers reproduce the earlier implementation's short samples
of the published weights (tests/golden/published): tokens, number of model
calls, the time of every call, ELF's final state, and the generator
afterwards, both as loop-owning samplers and as step forms driven by the
generic loop.

Marked ``golden_published``: these need the recorded outputs and the
published weights (see tests/models/test_golden_published.py); without them
the tests are skipped.
"""

import pytest

from dlmkit.samplers import (
    StepSampler,
    default_sampler,
)
from tests.golden import golden
from tests.support.golden_models import WEIGHTS, published_model
from tests.support.golden_samplers import PUBLISHED_SAMPLERS, run

pytestmark = pytest.mark.golden_published


@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("name", list(WEIGHTS))
def test_published_samples_match(published_golden, name: str, form: str) -> None:
    recorded = published_golden(name)
    model = published_model(name)
    sampler = PUBLISHED_SAMPLERS[name]()
    # The preset's default sampler is the same method at its full step count.
    preset = default_sampler(model)
    assert type(preset) is type(sampler)
    sample = (
        sampler.sample
        if form == "loop"
        else StepSampler(sampler.scheduler(model)).sample
    )
    entry = recorded.entry["sample"]
    result = run(
        sample, model, batch_size=entry["batch_size"], seq_len=entry["seq_len"]
    )
    tensors = recorded.tensors
    golden.assert_matches(result.output.tokens, tensors["sample/tokens"], what="tokens")
    assert result.output.nfe == entry["nfe"]
    assert len(result.calls) == entry["model_calls"]
    golden.assert_matches(result.call_times, tensors["sample/call_times"], what="times")
    if "sample/final_state" in tensors:
        golden.assert_matches(
            result.output.final_state, tensors["sample/final_state"], what="final state"
        )
    else:
        assert result.output.final_state is None
    golden.assert_matches(
        result.generator_next, tensors["sample/generator_next"], what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]
