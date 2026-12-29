"""MDLM through ``mdlm_method`` and ``mdlm_sampler`` bound to the
publisher-named ``MDLM``, against two references:

- the same method over DLMKit's own ``DDiTModel`` in the same process with
  the same weights under the mapped names, bit for bit: every field of the
  prediction, with padding, structures, positions and a time per position, and
  the predictions with the cache of a clean prefix and what the cache holds,
  in float64, float32 and bfloat16 on the CPU; the loss, the metrics and the
  gradients; the tokens, the number of network calls and the generator
  afterwards of ``MaskedAncestralSampler`` and ``ReMDMSampler``, in the loop
  form and the step form. The two share the method, so a regression of its
  code does not show here;
- the golden outputs of the earlier implementation
  (``tests/golden/tiny/mdlm_ddit``): the predictions, the losses of MDLM's
  objective and the samples, compared by the goldens' own rule. They hold no
  ``ReMDMSampler``, and the case with time conditioning is not compared: the
  class refuses that network.

``tests/baseline/test_weighted_baseline.py`` compares the prediction, the loss,
the gradients and the samples with the recorded baseline, cases ``ddit_mdlm``
and ``ddit_mdlm_sampler``.

One difference from ``DDiTModel`` is pinned: the published configuration
states the context (``model_length``), which bounds the samplers' canvas, and
``DDiTModel``'s states none.

The network has no gradient checkpointing: enabling it is refused.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import mdlm_method, mdlm_sampler
from dlmkit.models import DDiTModel
from dlmkit.models.ddit.configuration_published_ddit import MDLMConfig
from dlmkit.models.ddit.modeling_published_ddit import MDLM
from dlmkit.objectives import D3PMObjective
from dlmkit.registry import to_config
from dlmkit.samplers import MaskedAncestralSampler, Sampler, StepSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.baseline import inputs, procedures, weighted
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.methods.test_transformer_mdlm import (
    GOLDEN_LOSSES,
    GOLDEN_SAMPLERS,
    _collated_labels,
)
from tests.support.bound_families import with_dropout
from tests.support.comparisons import assert_same, assert_same_prediction
from tests.support.ddit_layouts import files
from tests.support.ddit_reference import (
    Call,
    assert_same_calls,
    assert_same_training,
    load_from_ddit,
    over_ddit,
)
from tests.support.golden_methods import golden_method
from tests.support.golden_samplers import CALL_OPTIONS, SAMPLERS, run
from tests.support.states import llada_states as states

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the method over DDiTModel and over MDLM --------------------------


def pair(
    seed: int = 9, dtype: torch.dtype = torch.float32, dropout: float = 0.0
) -> tuple[BoundMethod, BoundMethod]:
    """The method over ``DDiTModel`` and over ``MDLM``, with the weights of
    ``weighted.ddit_mdlm``."""
    bound = with_dropout(weighted.ddit_mdlm(seed), dropout).to(dtype)
    return over_ddit(bound), bound


def test_the_method_and_the_samplers_components() -> None:
    bound = weighted.ddit_mdlm(9)
    assert to_config(bound.process) == {
        "type": "masked",
        "schedule": {"type": "log_linear", "eps": 1e-3},
        "mask_token_id": inputs.MASK,
    }
    assert to_config(bound.parameterization) == {"type": "subs"}
    assert to_config(bound.objective) == {
        "type": "mdlm",
        "time_sampler": {
            "type": "uniform",
            "eps": 1e-3,
            "low_discrepancy": True,
            "independent_strata": True,
        },
        "normalization": "token",
    }
    assert bound.time_input == "t"
    assert to_config(mdlm_sampler()) == {
        "type": "masked_ancestral",
        "time_grid": {
            "type": "linear_time_grid",
            "num_steps": 1000,
            "t_start": 1.0,
            "t_end": 1e-5,
        },
        "sampling_dtype": None,
        "final_step": "argmax",
    }
    assert type(bound.network) is MDLM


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
def test_block_by_block_cached_predictions_are_those_over_the_ddit_model(
    dtype: str,
) -> None:
    """Each cached call is followed by the uncached call on the same state."""
    reference, bound = pair(dtype=DTYPES[dtype])
    calls: list[Call] = []
    for state in inputs.block_states(
        inputs.tokens(2, 12, seed=30), inputs.BLOCK, seed=31
    ):
        prefix = state.x.shape[1] - inputs.BLOCK
        calls += [(state, True, prefix), (state, False, None)]
    assert_same_calls(bound.eval(), reference.eval(), calls)


@pytest.mark.parametrize(
    "structured", [True, False], ids=["structure", "bidirectional"]
)
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_padding_and_own_positions_with_the_cache_are_those_over_the_ddit_model(
    dtype: str, structured: bool
) -> None:
    """A causal structure keeps a growing prefix; without a structure only
    the whole state can be kept."""
    reference, bound = pair(dtype=DTYPES[dtype])
    length = 12
    padded = inputs.padded_state(inputs.tokens(2, length, seed=32), [3, 0], seed=33)
    state = DiffusionState(
        x=padded.x,
        t=padded.t,
        attention_mask=padded.attention_mask,
        attention_structure=block_causal_structure(length, 1) if structured else None,
        position_ids=torch.stack(
            [torch.arange(length) - 3, torch.arange(length) * 2 + 5]
        ),
    )
    kept = (4, 8, None) if structured else (None, length)
    calls: list[Call] = [(state, False, None), *((state, True, k) for k in kept)]
    assert_same_calls(bound.eval(), reference.eval(), calls)


def test_a_bidirectional_prefix_is_refused_by_the_cache_alike() -> None:
    reference, bound = pair()
    plain = inputs.masked_state(inputs.tokens(2, 8, seed=34), seed=35)
    state = DiffusionState(x=plain.x, t=plain.t, position_ids=torch.arange(8)[None])
    messages = set()
    for model in (reference.eval(), bound.eval()):
        cache = DynamicCache()
        with torch.no_grad(), pytest.raises(ValueError, match="row 0") as refused:
            model.predict(state, cache=cache, commit_until=3)
        assert cache.get_seq_length() == 0
        messages.add(str(refused.value))
    assert len(messages) == 1


# --- the loss, the metrics and the gradients --------------------------------------


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_loss_metrics_and_gradients_are_those_over_the_ddit_model(
    dtype: str, index: int, dropout: float
) -> None:
    reference, bound = pair(dtype=DTYPES[dtype], dropout=dropout)
    assert_same_training(bound, reference, inputs.batches()[index], seed=12)


def test_a_network_read_from_a_published_file_predicts_and_trains_alike(
    tmp_path: Path,
) -> None:
    _, today = files.write(tmp_path, "mdlm")
    network = MDLM.from_pretrained(tmp_path)
    bound = mdlm_method(mask_token_id=network.config.vocab_size - 1).bind(network)
    reference = bound.method.bind(today)
    clean = inputs.tokens(2, 12, seed=36) % (files.VOCAB - 1)
    x = clean.masked_fill(torch.arange(12) % 3 == 0, files.VOCAB - 1)
    state = DiffusionState(x=x, t=torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), reference.eval().predict(state)
        )
    assert_same_training(bound, reference, {"input_ids": clean}, seed=12)


# --- gradient checkpointing: refused ----------------------------------------------


def _enable(model: MDLM) -> None:
    model.activation_checkpointing_enable()


def _enable_non_reentrant(model: MDLM) -> None:
    model.activation_checkpointing_enable({"use_reentrant": False})


def _enable_by_the_older_name(model: MDLM) -> None:
    with pytest.warns(FutureWarning, match="gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
def test_enabling_gradient_checkpointing_is_refused(
    enable: Callable[[MDLM], None],
) -> None:
    """As over ``DDiTModel``, transformers raises ``ValueError``; here the
    message names the class. Nothing is enabled, and the loss and the
    gradients afterwards are those over ``DDiTModel``."""
    reference, bound = pair()
    network = cast(MDLM, bound.network)
    with pytest.raises(ValueError, match=r"MDLM does not support .*checkpointing"):
        enable(network)
    with pytest.raises(ValueError, match="DDiTModel does not support activation"):
        cast(Any, reference.network).activation_checkpointing_enable()
    assert not network.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in network.modules())
    assert_same_training(bound, reference, inputs.batches()[0], seed=12)


def test_a_configuration_asking_for_gradient_checkpointing_is_refused() -> None:
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        MDLMConfig(**files.SIZES, gradient_checkpointing=True)
    config = MDLMConfig(**files.SIZES)
    config.gradient_checkpointing = True
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        MDLM(config)


# --- the samplers ------------------------------------------------------------------

SAMPLER_CALLS: dict[str, dict[str, Any]] = {
    "unconditional": {"batch_size": 2, "seq_len": 14},
    "prompted": {"prompt_ids": inputs.tokens(2, 3, seed=37), "seq_len": 14},
}


def _sample(
    sampler: Sampler, model: Any, form: str, **options: Any
) -> tuple[Any, Tensor, int]:
    """The output, the generator afterwards and the number of network calls."""
    calls: list[None] = []
    handle = model.network.register_forward_hook(lambda *_: calls.append(None))
    sample = sampler.sample_bound
    if form == "step":
        sample = StepSampler(sampler.scheduler_bound(model)).sample_bound
    generator = procedures.seeded(38)
    try:
        output = sample(model, generator=generator, **options)
    finally:
        handle.remove()
    return output, generator.get_state(), len(calls)


def _assert_same_samples(actual: Any, expected: Any) -> None:
    (mine, my_state, my_calls), (theirs, their_state, their_calls) = actual, expected
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert_same(mine.num_masked, theirs.num_masked, "num_masked")
    assert my_calls == their_calls == mine.nfe == theirs.nfe
    assert torch.equal(my_state, their_state)


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("call", list(SAMPLER_CALLS))
@pytest.mark.parametrize("label", list(inputs.ddit_mdlm_samplers()))
def test_the_sampler_gives_the_samples_over_the_ddit_model(
    label: str, call: str, form: str
) -> None:
    reference, bound = pair(seed=10)
    sampler = inputs.ddit_mdlm_samplers()[label]
    options = SAMPLER_CALLS[call]
    actual = _sample(sampler, bound, form, **options)
    _assert_same_samples(actual, _sample(sampler, reference, form, **options))
    # 8 steps, and one more prediction for the argmax of the last step.
    assert actual[2] == (9 if sampler.final_step == "argmax" else 8)


def test_the_preset_sampler_gives_the_samples_over_the_ddit_model() -> None:
    reference, bound = pair(seed=10)
    options = {"batch_size": 2, "seq_len": 8}
    actual = _sample(mdlm_sampler(), bound, "loop", **options)
    _assert_same_samples(actual, _sample(mdlm_sampler(), reference, "loop", **options))
    assert actual[2] == 1001


def test_the_samplers_canvas_is_bounded_by_the_published_context() -> None:
    """``model_length`` is read as ``max_position_embeddings``, the length
    samplers bound their canvas by. ``DDiTModel``'s states none, so over it a
    longer canvas is sampled; given the same bound, it is refused with the
    same message. The network itself is not bounded."""
    reference, bound = pair()
    config = cast(MDLM, bound.network).config
    assert config.max_position_embeddings == 1024
    assert not hasattr(reference.network.config, "max_position_embeddings")
    config.model_length = 8
    sampler = MaskedAncestralSampler(LinearTimeGrid(num_steps=2))
    options = {"batch_size": 1, "seq_len": 9}
    assert _sample(sampler, reference, "loop", **options)[2] == 2
    cast(Any, reference.network.config).max_position_embeddings = 8
    messages = set()
    for model in (reference, bound):
        with pytest.raises(ValueError, match="max_position_embeddings") as refused:
            _sample(sampler, model, "loop", **options)
        messages.add(str(refused.value))
    assert len(messages) == 1
    state = inputs.masked_state(inputs.tokens(2, 9, seed=39), seed=40)
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), reference.eval().predict(state)
        )


# --- the goldens of the earlier implementation ------------------------------------

GOLDEN = "mdlm_ddit"


def golden_bound(case: GoldenCase) -> BoundMethod:
    """The publisher-named network with the case's recorded weights, bound to
    ``mdlm_method``, in eval mode."""
    recorded = golden_method(case)
    today = recorded.network
    assert isinstance(today, DDiTModel)
    config = today.config
    network = MDLM(
        MDLMConfig(
            vocab_size=config.vocab_size,
            hidden_dim=config.hidden_size,
            n_blocks=config.num_layers,
            n_heads=config.num_heads,
            cond_dim=config.cond_dim,
            dropout=config.dropout,
        )
    )
    load_from_ddit(network, today)
    return recorded.method.bind(network).eval()


def test_the_golden_scope_is_the_recorded_one() -> None:
    """Every recorded sample of the case is compared, and every loss but
    those of other methods' objectives."""
    meta = golden.load_tiny_case(GOLDEN).meta
    assert set(meta["losses"]) - set(GOLDEN_LOSSES) == {
        "d3pm",
        "score_entropy",
        "score_entropy_log_score",
        "score_entropy_independent",
    }
    assert {
        label for label, entry in meta["samples"].items() if "incompatible" not in entry
    } == set(GOLDEN_SAMPLERS)


@pytest.mark.parametrize("key", ["a", "b", "c"])
def test_the_golden_predictions(golden_case, key: str) -> None:
    case = golden_case(GOLDEN)
    prefix = f"predict/{key}"
    fields = case.with_prefix(f"{prefix}/state")
    state = DiffusionState(
        x=fields["x"], t=fields["t"], attention_mask=fields.get("attention_mask")
    )
    with torch.no_grad():
        prediction = golden_bound(case).predict(state)
    recorded = case.with_prefix(f"{prefix}/prediction")
    assert "log_probs" in recorded
    for field in ("log_probs", "x0", "log_score"):
        value = getattr(prediction, field)
        if field in recorded:
            golden.assert_matches(value, recorded[field], what=f"prediction {field}")
        else:
            assert value is None, field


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


def test_the_golden_refusal_of_d3pm(golden_case) -> None:
    case = golden_case(GOLDEN)
    method = golden_bound(case).method
    with pytest.raises(IncompatibleComponentsError) as caught:
        method.swap(objective=D3PMObjective(16))
    assert str(caught.value) == case.meta["losses"]["d3pm"]["incompatible"]


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", golden.confidence_marked(GOLDEN_SAMPLERS))
def test_the_golden_samples(golden_case, label: str, form: str) -> None:
    case = golden_case(GOLDEN)
    bound = golden_bound(case)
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
