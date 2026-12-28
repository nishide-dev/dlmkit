"""FLUNG through ``flung_method`` bound to the publisher-named
``FlungModel``, which holds the embedding table and declares how it is read,
at small sizes with random weights on the CPU, against the references recorded
from the publisher's generation routine
(``tests/models/ports/test_flung_generation.py`` describes them), bit for bit,
the model read from a file in the published layout. That comparison is made
only where the environment is the recorded one (else skipped as not run).

``tests/baseline/test_weighted_baseline.py`` compares the predictions of the calls
of the block generation and the samples with the recorded baseline (cases
``flung`` and ``flung_sampler``).

The method does not train: its objective refuses the loss before anything is
computed.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.methods.presets import flung_method, flung_sampler
from dlmkit.models.flung.configuration_flung import FlungConfig
from dlmkit.models.flung.modeling_flung import FlungModel
from dlmkit.objectives import GaussianCrossEntropyObjective, InferenceOnlyObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import FLUNGBlockSampler, SamplerOutput
from dlmkit.schedules import LinearGaussianSchedule
from tests.baseline import inputs, weighted
from tests.baseline.procedures import one_thread as single_threaded
from tests.models.ports import flung_cases
from tests.models.ports import test_flung_generation as generation
from tests.models.ports.test_flung_published import write_published
from tests.models.test_flung_network import _skip_in_another_environment
from tests.support.comparisons import assert_same

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def network_of(bound: BoundMethod) -> FlungModel:
    assert isinstance(bound.network, FlungModel)
    return bound.network


# --- the method and the sampler ---------------------------------------------------


def test_the_components_and_the_samplers_defaults() -> None:
    method = flung_method()
    process = method.process
    assert isinstance(process, GaussianDiffusion)
    assert to_config(process) == to_config(
        GaussianDiffusion(LinearGaussianSchedule(noise_scale=1.0))
    )
    assert isinstance(method.parameterization, SoftmaxParameterization)
    assert isinstance(method.objective, InferenceOnlyObjective)
    assert method.time_input == "t"
    assert to_config(flung_sampler()) == {
        "type": "flung_block",
        "max_new_tokens": 2048,
        "steps": 64,
        "temperature": 0.3,
        "top_p": 0.9,
        "stable_stop": 4,
        "eos_token_id": 151645,
        "pad_token_id": 151643,
    }


def test_a_gaussian_cross_entropy_objective_is_refused_at_bind() -> None:
    """It needs a representation that rounds (``decode_logits``), which the
    model's declaration does not have: the method is built, and bind
    refuses."""
    method = flung_method()
    swapped = method.swap(objective=GaussianCrossEntropyObjective())
    built = DiffusionMethod(
        method.process, method.parameterization, GaussianCrossEntropyObjective()
    )
    model = FlungModel(FlungConfig(vocab_size=16, d_model=16, depth=1, n_heads=2))
    for other in (swapped, built):
        with pytest.raises(
            IncompatibleComponentsError,
            match=r"^GaussianCrossEntropyObjective requires a representation "
            r"satisfying HasTokenEncoding, but FlungTokenRepresentation does not: "
            r".*method 'decode_logits' is missing",
        ):
            other.bind(model)


# --- the table --------------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_bound_representation_reads_the_models_table(dtype: str) -> None:
    bound = weighted.flung(seed=1).to(DTYPES[dtype])
    representation = cast(Any, bound.representation)
    table = network_of(bound).embed_table
    assert representation.embedding is table
    assert representation.vocab_size == inputs.VOCAB
    assert representation.embedding_dim == 16
    assert representation.normalize is True
    assert representation._row_scale() == 1.2
    ids = inputs.tokens(2, 7, seed=3)
    with torch.no_grad():
        # A clean state is a row rescaled to the norm 1.2.
        rows = F.normalize(table.weight, dim=-1)
        assert rows.dtype == DTYPES[dtype]
        assert_same(representation.encode(ids), 1.2 * rows[ids], "encode")
        # The rows the estimate averages are the learned ones; it normalises
        # them itself.
        assert_same(representation._rows(torch.device("cpu")), table.weight, "rows")


def test_the_row_norm_is_the_one_value_that_a_configuration_can_have() -> None:
    norm = cast(Any, weighted.flung(seed=1).representation)._row_scale()
    assert FlungConfig(embed_scale=norm).embed_scale == norm
    with pytest.raises(ValueError, match="embed_scale"):
        FlungConfig(embed_scale=2 * norm)


def test_the_declaration_adds_nothing_to_the_model() -> None:
    bound = weighted.flung(seed=1)
    model = network_of(bound)
    names, modules = list(model.state_dict()), dict(model.named_modules())
    assert bound.representation is not None
    assert list(model.state_dict()) == names
    assert dict(model.named_modules()) == modules
    assert set(bound._modules) == {"model", "method"}


def test_the_table_is_read_through_the_embedding_modules_call() -> None:
    """So that the hooks and adapters on it apply, and a change of the
    weights is seen."""
    bound = weighted.flung(seed=1)
    table = network_of(bound).embed_table
    calls: list[int] = []
    handle = table.register_forward_hook(lambda *_: calls.append(1))
    representation = cast(Any, bound.representation)
    with torch.no_grad():
        before = representation.encode(torch.arange(4)[None])
        rows = representation._rows(torch.device("cpu"))
        assert len(calls) == 2
        handle.remove()
        table.weight.mul_(-1)
        assert_same(representation.encode(torch.arange(4)[None]), -before, "encode")
        assert_same(representation._rows(torch.device("cpu")), -rows, "rows")


class _WithoutTable(FlungModel):
    """A network that does not declare its table."""

    token_representation = None


def test_a_model_without_the_declaration_is_refused_by_the_sampler() -> None:
    model = _WithoutTable(FlungConfig(vocab_size=16, d_model=16, depth=1, n_heads=2))
    bound = flung_method().bind(model)
    assert bound.representation is None
    with pytest.raises(IncompatibleComponentsError, match="the model has NoneType"):
        flung_sampler().check(bound)


# --- predictions ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_target_time_and_the_estimate_enter(dtype: str) -> None:
    bound = weighted.flung(seed=1).to(DTYPES[dtype]).eval()
    with torch.no_grad():
        logits = [
            cast(Tensor, bound.predict(state).logits)
            for state in inputs.flung_row_states(2, 6, 16, seed=32).values()
        ]
    # No estimate, an estimate, and another target time: three results.
    assert not torch.equal(logits[0], logits[1])
    assert not torch.equal(logits[1], logits[2])


# --- the sampler --------------------------------------------------------------------


def _sample(
    model: BoundMethod, sampler: FLUNGBlockSampler, length: int, seed: int
) -> tuple[SamplerOutput, int]:
    """The output, and the number of calls of the network."""
    calls: list[int] = []
    handle = model.network.register_forward_hook(lambda *_: calls.append(1))
    out = sampler.sample(
        model,
        prompt_ids=inputs.tokens(1, length, seed=seed) if length else None,
        batch_size=None if length else 1,
        seq_len=length + sampler.max_new_tokens,
        generator=torch.Generator().manual_seed(seed),
    )
    handle.remove()
    return out, len(calls)


SAMPLERS = {
    **inputs.flung_samplers(),
    # The preset's settings (64 steps at most), but for a short reply.
    "defaults": (
        FLUNGBlockSampler(
            max_new_tokens=3, eos_token_id=inputs.ABSENT, pad_token_id=inputs.PAD
        ),
        5,
    ),
}


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("name", list(SAMPLERS))
def test_the_sampler_counts_its_calls_and_keeps_the_prompt(
    name: str, dtype: str
) -> None:
    sampler, length = SAMPLERS[name]
    bound = weighted.flung(seed=1).to(DTYPES[dtype])
    for seed in (40, 41):
        out, calls = _sample(bound, sampler, length, seed)
        assert out.nfe == calls > 0
        assert out.tokens.shape == (1, length + sampler.max_new_tokens)
        if length:
            prompt = inputs.tokens(1, length, seed=seed)
            assert torch.equal(out.tokens[:, :length], prompt)


@pytest.fixture
def one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    with single_threaded():
        yield


def _published(
    directory: Path, dtype: torch.dtype, setting: flung_cases.Setting
) -> BoundMethod:
    """The bound model read from a file in the published layout with the
    weights of the recorded runs."""
    write_published(directory, dtype, setting)
    model = FlungModel.from_pretrained(directory).eval()
    assert model.dtype == dtype
    return flung_method().bind(model)


@pytest.mark.recorded_environment
@pytest.mark.parametrize("dtype", sorted(generation.DTYPES))
@pytest.mark.parametrize("name", sorted(generation.CASES))
def test_the_tokens_and_calls_are_the_publishers(
    name: str,
    dtype: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    one_thread: None,
) -> None:
    """The comparison with the publisher's routine of
    ``test_flung_generation.py``, on a model read from a file."""
    _skip_in_another_environment(
        generation._reference(generation.CASES[name])["environment"]
    )
    built: list[BoundMethod] = []

    def model(*given: Any) -> BoundMethod:
        built.append(_published(tmp_path, *given))
        return built[-1]

    monkeypatch.setattr(generation, "_model", model)
    generation.test_the_tokens_and_calls_are_the_publishers(name, dtype, None)
    assert len(built) == 1


# --- the loss is refused ------------------------------------------------------------


def _refusal(model: nn.Module, **options: Any) -> str:
    """The message with which the loss is refused, after checking that no
    module but the model itself and its objective was called and that nothing
    was drawn."""
    calls: list[str] = []
    handles = [
        module.register_forward_pre_hook(lambda *_, name=name: calls.append(name))
        for name, module in model.named_modules()
        if name and not isinstance(module, InferenceOnlyObjective)
    ]
    generator = torch.Generator().manual_seed(0)
    before, default = generator.get_state(), torch.get_rng_state()
    with pytest.raises(ValueError, match="for inference only") as error:
        model(
            input_ids=inputs.tokens(2, 6, seed=50),
            generator=generator,
            **options,
        )
    for handle in handles:
        handle.remove()
    assert calls == []
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.get_rng_state(), default)
    return str(error.value)


REFUSAL = (
    "this method is for inference only: its objective (InferenceOnlyObjective) "
    "computes no loss; to train, build the method with another objective (for "
    "FLUNG, flung_method(objective=flung_objective(...)), which binds an "
    "EmbeddingDiffusionModel)"
)


def test_the_loss_is_refused_before_any_computation() -> None:
    bound = weighted.flung(seed=1)
    padding = torch.ones(2, 6, dtype=torch.long)
    padding[0, :2] = 0
    for options in ({}, {"attention_mask": padding}):
        assert _refusal(bound, **options) == REFUSAL
    with pytest.raises(ValueError, match="for inference only"):
        bound.method.loss(bound.model, {"input_ids": inputs.tokens(2, 6, seed=50)})
