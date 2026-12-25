"""BD3-LM through ``bd3lm_method`` and ``bd3lm_sampler`` bound to the
publisher-named ``BD3LM`` reproduces the composed BD3-LM over ``DDiTModel``,
against two references:

- the composed model in the same process with the same weights under the
  mapped names, bit for bit: every field of the prediction, with padding,
  structures, positions and a time per position, for the two-stream input of
  the objective, and block by block with and without the cache of the clean
  prefix, and what the cache holds; the loss, the metrics and the gradients,
  with the whole range of times and with a clipped one; the output of
  ``BlockDiffusionSampler``, the generator afterwards and the lengths of the
  network's inputs; the estimate of the likelihood bound. The two models
  share the prediction, the loss and the network's call, so a regression of
  that shared code does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``bd3lm``, ``bd3lm_sampler`` and ``bd3lm_bound``, bit for bit,
  compared only where the environment is the recorded one (else skipped as
  not run).

The block length and the range of times are read from the plain model and
passed to the presets: the method looks inside no model.

The network has no gradient checkpointing: enabling it is refused.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import bd3lm_method, bd3lm_sampler
from dlmkit.functional.block import block_diffusion_structure, two_stream_position_ids
from dlmkit.models import DDiTModel, DiffusionLanguageModel, bd3lm_config
from dlmkit.models.ddit._plain_configuration import BD3LMConfig
from dlmkit.models.ddit._plain_modeling import BD3LM
from dlmkit.objectives import BlockDiffusionObjective, MDLMObjective
from dlmkit.registry import to_config
from dlmkit.samplers import BlockDiffusionSampler
from dlmkit.schedules import ClippedUniformTimeSampler, UniformTimeSampler
from dlmkit.types import DiffusionState
from tests.plain.baseline import cases, record
from tests.plain.ddit_layouts import files
from tests.plain.test_block_diffusion_method import (
    LIKELIHOOD_TENSORS,
    SAMPLER_CALLS,
    _assert_same_samples,
    _likelihood,
    _sample,
)
from tests.plain.test_llada_method import (
    Call,
    _run_alike,
    assert_same,
    assert_same_prediction,
    states,
)
from tests.plain.test_transformer_mdlm import _compare_with_baseline

pytestmark = pytest.mark.filterwarnings("error")

BLOCK = cases.BLOCK
CLIPPED = (0.45, 0.95)
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the composed model and the bound plain model ---------------------


def method_for(network: BD3LM, mask_token_id: int) -> DiffusionMethod:
    """The method, with what the model says of it read by the caller."""
    return bd3lm_method(
        mask_token_id=mask_token_id,
        block_size=network.config.block_size,
        time_range=network.time_range(),
    )


def plain_network(composed: DiffusionLanguageModel, clipped: bool) -> BD3LM:
    """The plain network with the weights and the mode of the composed
    model's network; with ``clipped``, holding the range."""
    today = composed.network
    assert isinstance(today, DDiTModel)
    config = today.config
    stored: dict[str, Any] = {"var_min": clipped}
    if clipped:
        stored |= dict(
            zip(("sampling_eps_min", "sampling_eps_max"), CLIPPED, strict=True)
        )
    network = BD3LM(
        BD3LMConfig(
            vocab_size=config.vocab_size,
            hidden_dim=config.hidden_size,
            n_blocks=config.num_layers,
            n_heads=config.num_heads,
            cond_dim=config.cond_dim,
            dropout=config.dropout,
            block_size=BLOCK,
            **stored,
        )
    )
    missing, unexpected = network.load_state_dict(
        {files.published_name(n): value for n, value in today.state_dict().items()},
        strict=False,
    )
    # What the network does not compute with; today's holds no such tensors.
    assert not unexpected
    assert set(missing) == {
        "backbone.rotary_emb.inv_freq",
        *(name for name in stored if clipped and name != "var_min"),
    }
    return network.train(composed.training)


def pair(
    seed: int = 9,
    dtype: torch.dtype = torch.float32,
    *,
    clipped: bool = False,
    dropout: float = 0.0,
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The baseline's composed BD3-LM over the small DDiT with seeded
    weights, and the plain network with the same weights bound to
    ``bd3lm_method``."""
    config = cases.ddit_network("reciprocal")
    config.dropout = dropout
    composed = cases.block_model(config, seed, clipped=clipped)
    network = plain_network(composed, clipped)
    bound = method_for(network, cases.MASK).bind(network)
    return composed.to(dtype), bound.to(dtype)


def published_pair(
    directory: Path, **options: Any
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """Both read from one file in the published layout."""
    files.write(directory, "bd3lm")
    composed = DiffusionLanguageModel.from_pretrained(directory, **options)
    network = BD3LM.from_pretrained(directory, **options)
    return composed, method_for(network, files.VOCAB - 1).bind(network)


def _assert_same_components(bound: Any, composed: DiffusionLanguageModel) -> None:
    for name in ("process", "parameterization", "objective"):
        mine, theirs = getattr(bound, name), getattr(composed, name)
        assert mine is not theirs and type(mine) is type(theirs)
        assert to_config(mine) == to_config(theirs)


@pytest.mark.parametrize("clipped", [False, True])
def test_the_method_and_the_sampler_are_the_composed_presets(clipped: bool) -> None:
    composed, bound = pair(clipped=clipped)
    _assert_same_components(bound, composed)
    assert bound.time_input == composed.config.time_input
    assert to_config(bd3lm_sampler(block_size=BLOCK)) == composed.config.sampler
    assert type(bound.network) is BD3LM
    objective = bound.objective
    assert isinstance(objective, BlockDiffusionObjective)
    assert to_config(objective.time_sampler) == to_config(
        ClippedUniformTimeSampler(*CLIPPED)
        if clipped
        else UniformTimeSampler(eps=1e-3, independent_strata=True)
    )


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
    composed = DiffusionLanguageModel.from_pretrained(tmp_path)
    _assert_same_components(method.bind(network), composed)


# --- predictions -----------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(states()))
def test_the_prediction_is_the_composed_models(name: str, dtype: str) -> None:
    composed, bound = pair(dtype=DTYPES[dtype])
    state = states()[name]
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), composed.eval().predict(state)
        )


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_two_stream_prediction_is_the_composed_models(dtype: str) -> None:
    """The input of the objective: the noisy tokens and then the clean ones,
    each half at the positions ``0 .. L - 1``, with padding."""
    composed, bound = pair(dtype=DTYPES[dtype])
    length = 12
    clean = cases.tokens(2, length, seed=60)
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[1, -3:] = False
    clean = clean.masked_fill(~valid, cases.PAD)
    noisy = torch.where(valid, cases.masked_state(clean, seed=61).x, clean)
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
            bound.eval().predict(state), composed.eval().predict(state)
        )


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_block_by_block_predictions_are_the_composed_models(dtype: str) -> None:
    """Each call with the cache is followed by the call without it on the
    same state."""
    composed, bound = pair(dtype=DTYPES[dtype])
    calls: list[Call] = []
    for state in cases.block_states(cases.tokens(2, 12, seed=62), BLOCK, seed=63):
        prefix = state.x.shape[1] - BLOCK
        calls += [(state, True, prefix), (state, False, None)]
    _run_alike(composed.eval(), bound.eval(), calls)


# --- the loss, the metrics and the gradients --------------------------------------


def _gradients(bound: BoundMethod) -> dict[str, Tensor | None]:
    """The gradients of the plain network by the published names."""
    return {name: p.grad for name, p in bound.network.named_parameters()}


def _compare_losses(
    composed: DiffusionLanguageModel, bound: BoundMethod, batch: dict[str, Tensor]
) -> None:
    composed.train()
    bound.train()
    before = record.seeded(70).get_state()
    generators = (record.seeded(70), record.seeded(70))
    # Dropout draws from the global generator, seeded alike.
    torch.manual_seed(5)
    expected = composed(**batch, generator=generators[0])
    expected.loss.backward()
    torch.manual_seed(5)
    actual = bound.method.loss(bound.model, batch, generator=generators[1])
    actual.loss.backward()
    after = [generator.get_state() for generator in generators]
    assert torch.equal(after[1], after[0]) and not torch.equal(after[0], before)
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None and actual.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    mine = _gradients(bound)
    theirs = {
        files.published_name(name): p.grad
        for name, p in composed.network.named_parameters()
    }
    assert mine.keys() == theirs.keys()
    for name, gradient in theirs.items():
        assert gradient is not None, name
        assert_same(mine[name], gradient, name)


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("clipped", [False, True])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    dtype: str, index: int, clipped: bool, dropout: float
) -> None:
    composed, bound = pair(dtype=DTYPES[dtype], clipped=clipped, dropout=dropout)
    _compare_losses(composed, bound, cases.block_batches()[index])


def test_the_range_passed_to_the_method_changes_the_loss() -> None:
    """So a method built with another range would fail the comparison."""
    losses = []
    for clipped in (False, True):
        _, bound = pair(clipped=clipped)
        batch = cases.block_batches()[0]
        losses.append(bound(**batch, generator=record.seeded(70)).loss)
    assert not torch.equal(*losses)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_both_read_from_a_published_file_give_the_same_results(
    tmp_path: Path, dtype: str
) -> None:
    composed, bound = published_pair(tmp_path, dtype=DTYPES[dtype])
    _assert_same_components(bound, composed)
    tokens = cases.tokens(2, 12, seed=36) % (files.VOCAB - 1)
    state = DiffusionState(
        x=tokens.masked_fill(torch.arange(12) % 3 == 0, files.VOCAB - 1),
        t=torch.tensor([0.3, 0.6]),
    )
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), composed.eval().predict(state)
        )
    network = cast(BD3LM, bound.network)
    sampler = bd3lm_sampler(block_size=network.config.block_size)
    _assert_same_samples(
        _sample(sampler, bound, "unconditional"),
        _sample(sampler, composed, "unconditional"),
    )
    _compare_losses(composed, bound, {"input_ids": tokens})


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
    and the gradients afterwards are those of the composed model, which
    refuses it too."""
    composed, bound = pair()
    network = cast(BD3LM, bound.network)
    with pytest.raises(ValueError, match=r"BD3LM does not support .*checkpointing"):
        enable(network)
    with pytest.raises(ValueError, match="not compatible with gradient checkpointing"):
        composed.activation_checkpointing_enable()
    assert not network.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in network.modules())
    _compare_losses(composed, bound, cases.block_batches()[0])


# --- the sampler ------------------------------------------------------------------


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", list(cases.block_samplers()))
def test_the_sampler_gives_the_composed_models_samples(label: str, call: str) -> None:
    """Each way to reveal a block, without and with the cache. With the
    cache the network is not given the kept prefix again, on both models."""
    composed, bound = pair(seed=10)
    sampler = cases.block_samplers()[label]
    expected = _sample(sampler, composed, call)
    _assert_same_samples(_sample(sampler, bound, call), expected)
    assert expected[2]
    assert (expected[2][-1] == 16) is not sampler.use_cache


@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", ["first_hitting", "ancestral"])
def test_the_step_form_gives_the_same_samples(label: str, call: str) -> None:
    """The step form exists without the cache only."""
    composed, bound = pair(seed=10)
    sampler = cases.block_samplers()[label]
    actual = _sample(sampler, bound, call, step=True)
    _assert_same_samples(actual, _sample(sampler, composed, call, step=True))
    _assert_same_samples(actual, _sample(sampler, bound, call))


def test_the_canvas_is_bounded_by_the_published_context(tmp_path: Path) -> None:
    """``model_length`` is read as ``max_position_embeddings``, the length
    samplers bound their canvas by; the composed model read from the same
    file has the same bound and message. ``bd3lm_config``'s own network
    states none. The network itself is not bounded."""
    composed, bound = published_pair(tmp_path)
    assert bound.config.max_position_embeddings == files.LENGTH
    sampler = BlockDiffusionSampler(BLOCK)
    messages = set()
    for model in (composed, bound):
        full = sampler.sample(model, batch_size=1, seq_len=files.LENGTH)
        assert full.tokens.shape == (1, files.LENGTH)
        with pytest.raises(ValueError, match="max_position_embeddings") as refused:
            sampler.sample(model, batch_size=1, seq_len=files.LENGTH + BLOCK)
        messages.add(str(refused.value))
    assert len(messages) == 1
    assert not hasattr(bd3lm_config().network, "max_position_embeddings")
    tokens = cases.tokens(2, files.LENGTH + BLOCK, seed=39) % (files.VOCAB - 1)
    state = DiffusionState(x=tokens, t=torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), composed.eval().predict(state)
        )


# --- the likelihood bound ---------------------------------------------------------


@pytest.mark.parametrize("clipped", [False, True])
def test_the_likelihood_bound_is_the_composed_models(clipped: bool) -> None:
    composed, bound = pair(seed=10, clipped=clipped)
    expected, expected_state = _likelihood(composed, seed=66)
    actual, actual_state = _likelihood(bound, seed=66)
    assert actual.to_dict() == expected.to_dict()
    assert expected.block_size == BLOCK
    for key in LIKELIHOOD_TENSORS:
        assert_same(getattr(actual, key), getattr(expected, key), key)
    assert torch.equal(actual_state, expected_state)


# --- the baseline recorded at the pinned commit -----------------------------------


def _add_plain_training(
    outputs: record.Outputs, prefix: str, bound: BoundMethod, seed: int
) -> None:
    """``record.add_training`` of the block batches with the bound object;
    the gradients are named as the composed model's (``network.`` and the
    name of ``DDiTModel``)."""
    today = DDiTModel(cases.ddit_network("reciprocal"))
    names = {files.published_name(name): name for name, _ in today.named_parameters()}
    bound.train()
    for index, batch in enumerate(cases.block_batches()):
        bound.zero_grad(set_to_none=True)
        output = bound(**batch, generator=record.seeded(seed + index))
        outputs.add(
            f"{prefix}/{index}/output", {"loss": output.loss, "metrics": output.metrics}
        )
        output.loss.backward()
        gradients = _gradients(bound)
        assert gradients.keys() == names.keys()
        without = []
        for published, name in names.items():
            gradient = gradients[published]
            if gradient is None:
                without.append(f"network.{name}")
            else:
                key = f"{prefix}/{index}/grad/network.{name}"
                outputs.tensors[key] = gradient.clone()
        outputs.values[f"{prefix}/{index}/without_gradient"] = without


@pytest.mark.recorded_environment
def test_the_bound_predictions_losses_and_gradients_match_the_baseline() -> None:
    # The procedure of record.bd3lm, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=11)
        bound.eval()
        with torch.no_grad():
            record.add_block_predictions(outputs, cast(Any, bound), seed=200)
        _add_plain_training(outputs, "train", bound, seed=202)
        _, clipped = pair(seed=11, clipped=True)
        _add_plain_training(outputs, "clipped", clipped, seed=202)
    _compare_with_baseline("bd3lm", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_samples_match_the_baseline() -> None:
    # The procedure of record._block_samples, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=12)
        samplers: dict[str, Any] = dict(cases.block_samplers())
        prompt = cases.tokens(2, 6, seed=204)
        record.add_canvas_samples(
            outputs, cast(Any, bound), samplers, prompt, seq_len=16, seed=210
        )
    _compare_with_baseline("bd3lm_sampler", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_likelihood_matches_the_baseline() -> None:
    # The procedure of record._block_bound, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=12)
        likelihood, _ = _likelihood(bound, seed=220)
    outputs.values["bound"] = likelihood.to_dict()
    for key in LIKELIHOOD_TENSORS:
        outputs.tensors[key] = getattr(likelihood, key)
    _compare_with_baseline("bd3lm_bound", record.finish(outputs))
