"""Nemotron-Labs-Sigma through ``nemotron_sigma_method`` and
``NemotronSigmaSampler`` bound to the publisher-named
``NemotronLabsSigmaModel``, at small sizes with seeded random weights, on the
CPU with one intra-op thread: whole runs of the sampler are compared bit for
bit with the references recorded from the publisher's own ``generate``
(``tests/models/ports/test_nemotron_sigma_generation.py`` describes them),
where the environment is the recorded one (else skipped as not run).

``tests/baseline/test_weighted_baseline.py`` compares the predictions of the calls
of a generation and the samples with the recorded baseline (cases ``sigma`` and
``sigma_sampler``). The method computes no loss: the refusal is tested.
"""

import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import (
    llada_method,
    nemotron_sigma_distilled_sampler,
    nemotron_sigma_method,
    nemotron_sigma_sampler,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import NemotronLabsSigmaModel
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronSigmaSampler, SamplerOutput, nemotron_sigma
from tests.baseline import inputs, procedures, weighted
from tests.methods.test_flung_method import REFUSAL
from tests.models.ports import sigma_cases
from tests.models.ports import test_nemotron_sigma_generation as generation
from tests.models.ports.test_nemotron_sigma_published import write_published
from tests.models.test_sigma_network import _skip_in_another_environment

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    with procedures.one_thread():
        yield


# --- the method and the samplers -------------------------------------------------


def test_the_components_and_the_samplers_defaults() -> None:
    method = nemotron_sigma_method()
    assert to_config(method.process) == {
        "type": "gaussian",
        "schedule": {"type": "cosine_gaussian"},
    }
    assert to_config(method.parameterization) == {"type": "softmax"}
    assert to_config(method.objective) == {"type": "inference_only"}
    assert method.time_input == "t"
    assert to_config(nemotron_sigma_sampler()) == {
        "type": "nemotron_sigma",
        "steps": 32,
        "method": "ddpm",
        "block_length": 64,
        "score_temp": 0.75,
        "guidance_scale": 1.0,
        "sampling_gamma_bounds": None,
        "max_new_tokens": 128,
    }


@pytest.mark.parametrize("steps", [2, 4, 8, 16])
def test_the_distilled_samplers_settings(steps: int) -> None:
    assert to_config(nemotron_sigma_distilled_sampler(steps)) == {
        "type": "nemotron_sigma",
        "steps": steps,
        "method": "fresh_x0",
        "block_length": 32,
        "score_temp": 1.0,
        "guidance_scale": 1.0,
        "sampling_gamma_bounds": None,
        "max_new_tokens": 128,
    }


@pytest.mark.parametrize("distilled", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_what_the_sampler_reads_of_a_published_file(
    tmp_path: Path, distilled: bool, dtype: str
) -> None:
    """The fields of the configuration (the last three None when the file
    lacks them) and the two methods."""
    state = write_published(tmp_path, DTYPES[dtype], distilled=distilled)
    network = NemotronLabsSigmaModel.from_pretrained(tmp_path).eval()
    network.requires_grad_(False)
    config = network.config
    assert config.vocab_size == sigma_cases.BASE.vocab
    assert config.embed_dim == sigma_cases.EMBED_DIM
    expected = ("phased_dmd", 4, [-3.0, 6.0]) if distilled else (None, None, None)
    assert (
        config.native_family,
        config.native_nfe,
        config.sampling_gamma_bounds,
    ) == expected
    assert config.rope_parameters["original_max_position_embeddings"] == 16384
    matrix = state["replaid_embedding_matrix.matrix"].to(DTYPES[dtype])
    table = network.normalized_embedding_matrix()
    assert table.shape == matrix.shape
    tolerance = 2**-6 if dtype == "bfloat16" else 1e-6
    torch.testing.assert_close(
        table.float(),
        torch.nn.functional.normalize(matrix.float(), dim=-1),
        rtol=0.0,
        atol=tolerance,
    )
    ends = state["gamma_bounds.endpoint_values"].to(DTYPES[dtype])
    for mine, theirs in zip(network.gamma_endpoints(), ends, strict=True):
        assert mine.item() == theirs.item()


# --- the runs of the sampler ------------------------------------------------------


def _sample(model: BoundMethod, sampler: NemotronSigmaSampler) -> SamplerOutput:
    return sampler.sample_bound(
        model,
        prompt_ids=inputs.tokens(1, 3, seed=260),
        seq_len=3 + sampler.max_new_tokens,
        generator=torch.Generator().manual_seed(5),
    )


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_number_of_calls_of_the_samplers(dtype: str) -> None:
    """3 blocks of 5 calls (10 with guidance), and 3 writes."""
    expected = {
        "ddpm": 18,
        "ddpm/guided": 33,
        "ddim": 18,
        "ddim/guided": 33,
        "fresh_x0": 18,
    }
    samplers = {
        **inputs.sigma_samplers(),
        "fresh_x0": inputs.distilled_sigma_sampler(),
    }
    assert samplers.keys() == expected.keys()
    for name, sampler in samplers.items():
        model = weighted.sigma(seed=21, distilled=name == "fresh_x0")
        out = _sample(model.to(DTYPES[dtype]), sampler)
        assert out.nfe == expected[name], name
        assert out.tokens.shape == (1, 3 + inputs.SIGMA_NEW_TOKENS)


# --- the publisher's generation ------------------------------------------------------

EVERY_RUN = pytest.mark.parametrize("name", sorted(generation.CASES))
EVERY_DTYPE = pytest.mark.parametrize("dtype", sorted(generation.DTYPES))


@pytest.mark.recorded_environment
@EVERY_DTYPE
@EVERY_RUN
def test_the_generation_gives_the_publishers_bits(name: str, dtype: str) -> None:
    """The tokens, the number of calls, every step, the backbone's inputs and
    outputs, the cache after each write, the table and the ends."""
    recorded = generation._reference(generation.CASES[name])
    _skip_in_another_environment(recorded["environment"])
    generation.test_the_run_gives_the_publishers_bits(name, dtype, None)


# --- the refusals ---------------------------------------------------------------------


def _watch(model: nn.Module) -> list[str]:
    """The names of the modules that run, as they start."""
    ran: list[str] = []
    for name, module in model.named_modules():
        module.register_forward_pre_hook(lambda *_, name=name: ran.append(name))
    return ran


def _message(error: type[Exception], call: Callable[[], object]) -> str:
    with pytest.raises(error) as raised:
        call()
    return str(raised.value)


def test_the_loss_is_refused_before_any_computation() -> None:
    """From both entries: no module of the network runs and nothing is
    drawn."""
    bound = weighted.sigma(seed=20).train()
    ran = _watch(bound.model)
    batch = {"input_ids": inputs.tokens(2, 11, seed=1)}
    generator = torch.Generator().manual_seed(2)
    before, default = generator.get_state(), torch.random.get_rng_state()
    messages = {
        _message(ValueError, call)
        for call in (
            lambda: bound(**batch, generator=generator),
            lambda: bound.method.loss(bound.model, batch, generator),
        )
    }
    assert messages == {REFUSAL}
    assert ran == []
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.random.get_rng_state(), default)


@pytest.mark.parametrize(
    ("distilled", "sampler", "match"),
    [
        (False, {"steps": 2, "method": "fresh_x0"}, "native_family 'phased_dmd'"),
        (True, {"steps": 2, "method": "fresh_x0"}, "exactly 4 steps"),
        (True, {"steps": 32}, "exactly 4 steps"),
    ],
)
def test_a_sampler_that_the_configuration_does_not_fit_is_refused(
    distilled: bool, sampler: dict[str, Any], match: str
) -> None:
    bound = weighted.sigma(seed=21, distilled=distilled).eval()
    ran = _watch(bound.model)
    built = NemotronSigmaSampler(block_length=4, max_new_tokens=4, **sampler)
    message = _message(IncompatibleComponentsError, lambda: _sample(bound, built))
    assert re.search(match, message)
    assert ran == []


class _OtherNetwork(nn.Module):
    """A network that declares every capability the sampler uses, but is not
    a Sigma network."""

    capabilities = nemotron_sigma._REQUIRED_NETWORK
    vocab_size = inputs.VOCAB
    state_type = NemotronLabsSigmaModel.state_type

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        **fields: Any,
    ) -> None:
        raise AssertionError("called")


def test_another_network_is_refused_with_the_message_of_before() -> None:
    bound = nemotron_sigma_method().bind(_OtherNetwork())
    message = _message(
        IncompatibleComponentsError,
        lambda: nemotron_sigma_sampler().check(cast(Any, bound)),
    )
    assert message == (
        "NemotronSigmaSampler is the generation of the Nemotron-Labs-Sigma "
        "network and reads its embedding table and noise-level ends; the model's "
        "network is _OtherNetwork"
    )


def test_another_method_is_refused_by_the_sampler() -> None:
    """``bind`` compares declarations, and those of a masked method fit; the
    sampler refuses its process before the network runs."""
    bound = weighted.sigma(seed=20).eval()
    ran = _watch(bound.model)
    other = llada_method(mask_token_id=inputs.MASK).bind(bound.model)
    with pytest.raises(IncompatibleComponentsError, match="process is MaskedDiffusion"):
        _sample(other, NemotronSigmaSampler(2, block_length=4, max_new_tokens=4))
    assert ran == []
