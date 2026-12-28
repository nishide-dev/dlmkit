"""BD3-LM through ``bd3lm_method`` and ``bd3lm_sampler`` bound to the
publisher-named ``BD3LM``, against the same method over DLMKit's own
``DDiTModel`` in the same process with the same weights under the mapped
names, bit for bit: every field of the prediction, with padding, structures,
positions and a time per position, for the two-stream input of the objective,
and block by block with and without the cache of the clean prefix, and what
the cache holds; the loss, the metrics and the gradients, with the whole range
of times and with a clipped one; the output of ``BlockDiffusionSampler``, the
generator afterwards and the lengths of the network's inputs; the estimate of
the likelihood bound. The two share the method, so a regression of its code
does not show here: ``tests/baseline/test_weighted_baseline.py`` compares the
prediction, the loss, the gradients, the samples and the bound with the
recorded baseline, cases ``bd3lm``, ``bd3lm_sampler`` and ``bd3lm_bound``.

The block length and the range of times are read from the model and
passed to the presets: the method looks inside no model.

The network has no gradient checkpointing: enabling it is refused.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from dlmkit.functional.block import block_diffusion_structure, two_stream_position_ids
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.methods.presets import bd3lm_method, bd3lm_sampler
from dlmkit.models.ddit.modeling_published_ddit import BD3LM
from dlmkit.objectives import BlockDiffusionObjective, MDLMObjective
from dlmkit.registry import to_config
from dlmkit.samplers import BlockDiffusionSampler
from dlmkit.types import DiffusionState
from tests.baseline import inputs, procedures, weighted
from tests.methods.test_block_diffusion_method import (
    SAMPLER_CALLS,
    _assert_same_samples,
    _likelihood,
    _sample,
)
from tests.support.bound_families import with_dropout
from tests.support.comparisons import assert_same_prediction
from tests.support.ddit_layouts import files
from tests.support.ddit_reference import (
    Call,
    assert_same_calls,
    assert_same_training,
    over_ddit,
)
from tests.support.likelihood_bounds import assert_same_bounds
from tests.support.states import llada_states as states

pytestmark = pytest.mark.filterwarnings("error")

BLOCK = inputs.BLOCK
CLIPPED = (0.45, 0.95)
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the method over DDiTModel and over BD3LM -------------------------


def method_for(network: BD3LM, mask_token_id: int) -> DiffusionMethod:
    """The method, with what the model says of it read by the caller."""
    return bd3lm_method(
        mask_token_id=mask_token_id,
        block_size=network.config.block_size,
        time_range=network.time_range(),
    )


def pair(
    seed: int = 9,
    dtype: torch.dtype = torch.float32,
    *,
    clipped: bool = False,
    dropout: float = 0.0,
) -> tuple[BoundMethod, BoundMethod]:
    """The method over ``DDiTModel`` and over ``BD3LM``, with the weights of
    ``weighted.block_model``; with ``clipped``, ``BD3LM`` holds the range
    ``CLIPPED`` and the method draws the times in it."""
    bound = with_dropout(weighted.block_model("bd3lm", seed, clipped), dropout)
    bound = bound.to(dtype)
    return over_ddit(bound), bound


def published_pair(directory: Path, **options: Any) -> tuple[BoundMethod, BoundMethod]:
    """``BD3LM`` read from a file in the published layout, and ``DDiTModel``
    with the weights that were written."""
    _, today = files.write(directory, "bd3lm")
    network = BD3LM.from_pretrained(directory, **options)
    bound = method_for(network, files.VOCAB - 1).bind(network)
    today = today.to(options.get("dtype", torch.float32))
    return bound.method.bind(today), bound


def _objective(times: dict[str, Any]) -> dict[str, Any]:
    strata = {"low_discrepancy": True, "independent_strata": True}
    return {
        "type": "block_diffusion",
        "block_size": BLOCK,
        "time_sampler": times | strata,
        "resample": False,
    }


def _clipped(low: float, high: float) -> dict[str, Any]:
    return _objective({"type": "clipped_uniform", "low": low, "high": high})


@pytest.mark.parametrize("clipped", [False, True])
def test_the_method_and_the_samplers_components(clipped: bool) -> None:
    bound = weighted.block_model("bd3lm", 9, clipped)
    assert to_config(bound.process) == {
        "type": "masked",
        "schedule": {"type": "log_linear", "eps": 0.0},
        "mask_token_id": inputs.MASK,
    }
    assert to_config(bound.parameterization) == {"type": "subs"}
    assert to_config(bound.objective) == (
        _clipped(*CLIPPED) if clipped else _objective({"type": "uniform", "eps": 1e-3})
    )
    assert bound.time_input == "t"
    assert to_config(bd3lm_sampler(block_size=BLOCK)) == {
        "type": "block_diffusion",
        "block_size": BLOCK,
        "reveal": "first_hitting",
        "time_grid": None,
        "top_p": None,
        "sampling_dtype": "float64",
    }
    assert type(bound.network) is BD3LM


def test_the_method_needs_what_a_checkpoint_holds() -> None:
    """Each value is required, so none is replaced by a default unnoticed;
    another objective comes with ``swap``."""
    given: dict[str, Any] = {"mask_token_id": 5, "block_size": 8, "time_range": None}
    for name in given:
        with pytest.raises(TypeError, match=name):
            bd3lm_method(**{k: v for k, v in given.items() if k != name})
    with pytest.raises(TypeError, match="block_size"):
        bd3lm_sampler()  # ty: ignore[missing-argument] - missing on purpose
    with pytest.raises(ValueError, match="low"):
        bd3lm_method(mask_token_id=5, block_size=8, time_range=(0.0, 0.5))
    method = bd3lm_method(**given)
    objective = method.objective
    assert isinstance(objective, BlockDiffusionObjective) and objective.block_size == 8
    assert type(method.swap(objective=MDLMObjective()).objective) is MDLMObjective


@pytest.mark.parametrize("how", ["read_as_bfloat16", "read_before_the_cast"])
def test_the_method_of_a_bfloat16_model_has_the_stored_range(
    tmp_path: Path, how: str
) -> None:
    files.write(tmp_path, "bd3lm")
    if how == "read_as_bfloat16":
        network = BD3LM.from_pretrained(tmp_path, dtype=torch.bfloat16)
        method = method_for(network, files.VOCAB - 1)
    else:
        network = BD3LM.from_pretrained(tmp_path)
        method = method_for(network, files.VOCAB - 1)
        network.to(torch.bfloat16)
        with pytest.raises(ValueError, match="before casting the model"):
            method_for(network, files.VOCAB - 1)
    objective = method.bind(network).objective
    assert to_config(objective) == _clipped(*files.STORED_RANGE)


# --- predictions -----------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(states()))
def test_the_prediction_is_that_over_the_ddit_model(name: str, dtype: str) -> None:
    reference, bound = pair(dtype=DTYPES[dtype])
    state = states()[name]
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), reference.eval().predict(state)
        )


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_two_stream_prediction_is_that_over_the_ddit_model(dtype: str) -> None:
    """The input of the objective: the noisy tokens and then the clean ones,
    each half at the positions ``0 .. L - 1``, with padding."""
    reference, bound = pair(dtype=DTYPES[dtype])
    length = 12
    clean = inputs.tokens(2, length, seed=60)
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[1, -3:] = False
    clean = clean.masked_fill(~valid, inputs.PAD)
    noisy = torch.where(valid, inputs.masked_state(clean, seed=61).x, clean)
    times = torch.tensor([[0.2, 0.5, 0.9], [0.7, 0.1, 0.4]])
    state = DiffusionState(
        x=torch.cat([noisy, clean], dim=1),
        t=torch.cat(
            [times.repeat_interleave(BLOCK, dim=1), torch.zeros(2, length)], dim=1
        ),
        attention_mask=torch.cat([valid, valid], dim=1),
        attention_structure=block_diffusion_structure(length, BLOCK),
        position_ids=two_stream_position_ids(length),
    )
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), reference.eval().predict(state)
        )


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_block_by_block_predictions_are_those_over_the_ddit_model(dtype: str) -> None:
    """Each call with the cache is followed by the call without it on the
    same state."""
    reference, bound = pair(dtype=DTYPES[dtype])
    calls: list[Call] = []
    for state in inputs.block_states(inputs.tokens(2, 12, seed=62), BLOCK, seed=63):
        prefix = state.x.shape[1] - BLOCK
        calls += [(state, True, prefix), (state, False, None)]
    assert_same_calls(bound.eval(), reference.eval(), calls)


# --- the loss, the metrics and the gradients --------------------------------------


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("clipped", [False, True])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_loss_metrics_and_gradients_are_those_over_the_ddit_model(
    dtype: str, index: int, clipped: bool, dropout: float
) -> None:
    reference, bound = pair(dtype=DTYPES[dtype], clipped=clipped, dropout=dropout)
    assert_same_training(bound, reference, inputs.block_batches()[index], seed=70)


def test_the_range_passed_to_the_method_changes_the_loss() -> None:
    """So a method built with another range would fail the comparison."""
    losses = []
    for clipped in (False, True):
        _, bound = pair(clipped=clipped)
        batch = inputs.block_batches()[0]
        losses.append(bound(**batch, generator=procedures.seeded(70)).loss)
    assert not torch.equal(*losses)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_both_read_from_a_published_file_give_the_same_results(
    tmp_path: Path, dtype: str
) -> None:
    reference, bound = published_pair(tmp_path, dtype=DTYPES[dtype])
    assert to_config(bound.objective) == _clipped(*files.STORED_RANGE)
    tokens = inputs.tokens(2, 12, seed=36) % (files.VOCAB - 1)
    state = DiffusionState(
        x=tokens.masked_fill(torch.arange(12) % 3 == 0, files.VOCAB - 1),
        t=torch.tensor([0.3, 0.6]),
    )
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), reference.eval().predict(state)
        )
    network = cast(BD3LM, bound.network)
    sampler = bd3lm_sampler(block_size=network.config.block_size)
    _assert_same_samples(
        _sample(sampler, bound, "unconditional"),
        _sample(sampler, reference, "unconditional"),
    )
    assert_same_training(bound, reference, {"input_ids": tokens}, seed=70)


# --- gradient checkpointing: refused ----------------------------------------------


def _enable(model: BD3LM) -> None:
    model.activation_checkpointing_enable()


def _enable_non_reentrant(model: BD3LM) -> None:
    model.activation_checkpointing_enable({"use_reentrant": False})


def _enable_by_the_older_name(model: BD3LM) -> None:
    with pytest.warns(FutureWarning, match="gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
def test_enabling_gradient_checkpointing_is_refused(
    enable: Callable[[BD3LM], None],
) -> None:
    """In transformers' default mode, with ``use_reentrant=False`` given, and
    by the older name (in the default mode). Nothing is enabled, and the loss
    and the gradients afterwards are those over ``DDiTModel``, which refuses
    it too."""
    reference, bound = pair()
    network = cast(BD3LM, bound.network)
    with pytest.raises(ValueError, match=r"BD3LM does not support .*checkpointing"):
        enable(network)
    with pytest.raises(ValueError, match="DDiTModel does not support activation"):
        cast(Any, reference.network).activation_checkpointing_enable()
    assert not network.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in network.modules())
    assert_same_training(bound, reference, inputs.block_batches()[0], seed=70)


# --- the sampler ------------------------------------------------------------------


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", list(inputs.block_samplers()))
def test_the_sampler_gives_the_samples_over_the_ddit_model(
    label: str, call: str
) -> None:
    """Each way to reveal a block, without and with the cache. With the
    cache the network is not given the kept prefix again, on both models."""
    reference, bound = pair(seed=10)
    sampler = inputs.block_samplers()[label]
    expected = _sample(sampler, reference, call)
    _assert_same_samples(_sample(sampler, bound, call), expected)
    assert expected[2]
    assert (expected[2][-1] == 16) is not sampler.use_cache


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", ["first_hitting", "ancestral"])
def test_the_step_form_gives_the_same_samples(label: str, call: str) -> None:
    """The step form exists without the cache only."""
    reference, bound = pair(seed=10)
    sampler = inputs.block_samplers()[label]
    actual = _sample(sampler, bound, call, step=True)
    _assert_same_samples(actual, _sample(sampler, reference, call, step=True))
    _assert_same_samples(actual, _sample(sampler, bound, call))


def test_the_canvas_is_bounded_by_the_published_context(tmp_path: Path) -> None:
    """``model_length`` is read as ``max_position_embeddings``, the length
    samplers bound their canvas by. ``DDiTModel``'s states none; given the
    same bound, it is refused with the same message. The network itself is not
    bounded."""
    reference, bound = published_pair(tmp_path)
    assert bound.config.max_position_embeddings == files.LENGTH
    config = cast(Any, reference.network.config)
    assert not hasattr(config, "max_position_embeddings")
    config.max_position_embeddings = files.LENGTH
    sampler = BlockDiffusionSampler(BLOCK)
    messages = set()
    for model in (reference, bound):
        full = sampler.sample_bound(model, batch_size=1, seq_len=files.LENGTH)
        assert full.tokens.shape == (1, files.LENGTH)
        with pytest.raises(ValueError, match="max_position_embeddings") as refused:
            sampler.sample_bound(model, batch_size=1, seq_len=files.LENGTH + BLOCK)
        messages.add(str(refused.value))
    assert len(messages) == 1
    tokens = inputs.tokens(2, files.LENGTH + BLOCK, seed=39) % (files.VOCAB - 1)
    state = DiffusionState(x=tokens, t=torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), reference.eval().predict(state)
        )


# --- the likelihood bound ---------------------------------------------------------


@pytest.mark.parametrize("clipped", [False, True])
def test_the_likelihood_bound_is_that_over_the_ddit_model(clipped: bool) -> None:
    reference, bound = pair(seed=10, clipped=clipped)
    expected, expected_state = _likelihood(reference, seed=66)
    actual, actual_state = _likelihood(bound, seed=66)
    assert expected.block_size == BLOCK
    assert_same_bounds(actual, expected)
    assert torch.equal(actual_state, expected_state)
