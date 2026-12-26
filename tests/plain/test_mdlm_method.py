"""MDLM through ``mdlm_method`` and ``mdlm_sampler`` bound to the
publisher-named ``MDLM`` reproduces the composed MDLM model over
``DDiTModel``, against three references:

- the composed model in the same process with the same weights under the
  mapped names, bit for bit: every field of the prediction, with padding,
  structures, positions and a time per position, and the predictions with the
  cache of a clean prefix and what the cache holds, in float64, float32 and
  bfloat16 on the CPU; the loss, the metrics and the gradients; the tokens,
  the number of network calls and the generator afterwards of
  ``MaskedAncestralSampler`` and ``ReMDMSampler``, in the loop form and the
  step form. The two models share the prediction, the loss and the network's
  call, so a regression of that shared code does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``ddit_mdlm`` and ``ddit_mdlm_sampler``, bit for bit, compared only
  where the environment is the recorded one (else skipped as not run);
- the golden outputs of the earlier implementation
  (``tests/golden/tiny/mdlm_ddit``): the predictions, the losses of MDLM's
  objective and the samples, compared by the goldens' own rule. They hold no
  ``ReMDMSampler``, and the case with time conditioning is not compared: the
  class refuses that network.

One difference from the composed preset is pinned: the published
configuration states the context (``model_length``), which bounds the
samplers' canvas, and the preset's network states none.

The network has no gradient checkpointing: enabling it is refused.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import mdlm_method, mdlm_sampler
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import DDiTModel, DiffusionLanguageModel, mdlm_config
from dlmkit.models.ddit._plain_configuration import MDLMConfig
from dlmkit.models.ddit._plain_modeling import MDLM
from dlmkit.objectives import D3PMObjective
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import MaskedAncestralSampler, Sampler, StepSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.plain.baseline import cases, record
from tests.plain.ddit_layouts import files
from tests.plain.test_llada_method import (
    Call,
    _run_alike,
    assert_same,
    assert_same_prediction,
    states,
)
from tests.plain.test_transformer_mdlm import (
    GOLDEN_LOSSES,
    GOLDEN_SAMPLERS,
    _collated_labels,
    _compare_with_baseline,
)
from tests.support.golden_models import golden_model
from tests.support.golden_samplers import CALL_OPTIONS, SAMPLERS, run

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# --- the pair: the composed model and the bound plain model ---------------------


def plain_network(composed: DiffusionLanguageModel) -> MDLM:
    """The plain network with the weights, the dtype and the mode of the
    composed model's network."""
    today = composed.network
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
    ).to(next(today.parameters()).dtype)
    missing, unexpected = network.load_state_dict(
        {files.published_name(n): value for n, value in today.state_dict().items()},
        strict=False,
    )
    # The network computes the frequencies; today's holds no such tensor.
    assert missing == ["backbone.rotary_emb.inv_freq"] and not unexpected
    return network.train(composed.training)


def bound_of(composed: DiffusionLanguageModel) -> BoundMethod:
    process = composed.process
    assert isinstance(process, MaskedDiffusion)
    bound = mdlm_method(mask_token_id=process.mask_token_id).bind(
        plain_network(composed)
    )
    return bound.to(next(composed.parameters()).dtype).train(composed.training)


def pair(
    seed: int = 9, dtype: torch.dtype = torch.float32, dropout: float = 0.0
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """``mdlm_config`` over the baseline's small DDiT with seeded weights,
    and the plain network with the same weights bound to ``mdlm_method``."""
    network = cases.ddit_network("negative_power")
    network.dropout = dropout
    composed = DiffusionLanguageModel(mdlm_config(network=network))
    cases.randomize(composed, seed)
    composed = composed.to(dtype)
    return composed, bound_of(composed)


def test_the_method_and_the_sampler_are_the_composed_presets() -> None:
    composed, bound = pair()
    for mine, theirs in (
        (bound.process, composed.process),
        (bound.parameterization, composed.parameterization),
        (bound.objective, composed.objective),
    ):
        assert mine is not theirs
        assert type(mine) is type(theirs)
        assert to_config(mine) == to_config(theirs)
    assert bound.time_input == composed.config.time_input
    assert to_config(mdlm_sampler()) == composed.config.sampler
    assert type(bound.network) is MDLM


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
def test_block_by_block_cached_predictions_are_the_composed_models(dtype: str) -> None:
    """Each cached call is followed by the uncached call on the same state."""
    composed, bound = pair(dtype=DTYPES[dtype])
    calls: list[Call] = []
    for state in cases.block_states(cases.tokens(2, 12, seed=30), cases.BLOCK, seed=31):
        prefix = state.x.shape[1] - cases.BLOCK
        calls += [(state, True, prefix), (state, False, None)]
    _run_alike(composed.eval(), bound.eval(), calls)


@pytest.mark.parametrize(
    "structured", [True, False], ids=["structure", "bidirectional"]
)
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_padding_and_own_positions_with_the_cache_are_the_composed_models(
    dtype: str, structured: bool
) -> None:
    """A causal structure keeps a growing prefix; without a structure only
    the whole state can be kept."""
    composed, bound = pair(dtype=DTYPES[dtype])
    length = 12
    padded = cases.padded_state(cases.tokens(2, length, seed=32), [3, 0], seed=33)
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
    _run_alike(composed.eval(), bound.eval(), calls)


def test_a_bidirectional_prefix_is_refused_by_the_cache_alike() -> None:
    composed, bound = pair()
    plain = cases.masked_state(cases.tokens(2, 8, seed=34), seed=35)
    state = DiffusionState(x=plain.x, t=plain.t, position_ids=torch.arange(8)[None])
    messages = set()
    for model in (composed.eval(), bound.eval()):
        cache = DynamicCache()
        with torch.no_grad(), pytest.raises(ValueError, match="row 0") as refused:
            model.predict(state, cache=cache, commit_until=3)
        assert cache.get_seq_length() == 0
        messages.add(str(refused.value))
    assert len(messages) == 1


# --- the loss, the metrics and the gradients --------------------------------------


def _gradients(bound: BoundMethod) -> dict[str, Tensor | None]:
    """The gradients of the plain network by the published names."""
    return {name: p.grad for name, p in bound.network.named_parameters()}


def _compare_losses(
    composed: DiffusionLanguageModel, bound: BoundMethod, batch: dict[str, Tensor]
) -> None:
    composed.train()
    bound.train()
    generators = (record.seeded(12), record.seeded(12))
    # Dropout draws from the global generator, seeded alike.
    torch.manual_seed(5)
    expected = composed(**batch, generator=generators[0])
    expected.loss.backward()
    torch.manual_seed(5)
    actual = bound.method.loss(bound.model, batch, generator=generators[1])
    actual.loss.backward()
    assert torch.equal(generators[1].get_state(), generators[0].get_state())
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
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    dtype: str, index: int, dropout: float
) -> None:
    composed, bound = pair(dtype=DTYPES[dtype], dropout=dropout)
    _compare_losses(composed, bound, cases.batches()[index])


def test_a_network_read_from_a_published_file_predicts_and_trains_alike(
    tmp_path: Path,
) -> None:
    _, today = files.write(tmp_path, "mdlm")
    composed = DiffusionLanguageModel(mdlm_config(network=today.config))
    composed.network.load_state_dict(today.state_dict(), strict=True)
    network = MDLM.from_pretrained(tmp_path)
    bound = mdlm_method(mask_token_id=network.config.vocab_size - 1).bind(network)
    clean = cases.tokens(2, 12, seed=36) % (files.VOCAB - 1)
    x = clean.masked_fill(torch.arange(12) % 3 == 0, files.VOCAB - 1)
    state = DiffusionState(x=x, t=torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), composed.eval().predict(state)
        )
    _compare_losses(composed, bound, {"input_ids": clean})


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
    """As over the composed model, transformers raises ``ValueError``; here
    the message names the class. Nothing is enabled, and the loss and the
    gradients afterwards are those of the composed model."""
    composed, bound = pair()
    network = cast(MDLM, bound.network)
    with pytest.raises(ValueError, match=r"MDLM does not support .*checkpointing"):
        enable(network)
    with pytest.raises(ValueError, match="not compatible with gradient checkpointing"):
        composed.activation_checkpointing_enable()
    assert not network.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in network.modules())
    _compare_losses(composed, bound, cases.batches()[0])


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
    "prompted": {"prompt_ids": cases.tokens(2, 3, seed=37), "seq_len": 14},
}


def _sample(
    sampler: Sampler, model: Any, form: str, **options: Any
) -> tuple[Any, Tensor, int]:
    """The output, the generator afterwards and the number of network calls."""
    calls: list[None] = []
    handle = model.network.register_forward_hook(lambda *_: calls.append(None))
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(model)).sample
    generator = record.seeded(38)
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
@pytest.mark.parametrize("label", list(cases.ddit_mdlm_samplers()))
def test_the_sampler_gives_the_composed_models_samples(
    label: str, call: str, form: str
) -> None:
    composed, bound = pair(seed=10)
    sampler = cases.ddit_mdlm_samplers()[label]
    options = SAMPLER_CALLS[call]
    actual = _sample(sampler, bound, form, **options)
    _assert_same_samples(actual, _sample(sampler, composed, form, **options))
    # 8 steps, and one more prediction for the argmax of the last step.
    assert actual[2] == (9 if sampler.final_step == "argmax" else 8)


def test_the_preset_sampler_gives_the_composed_models_samples() -> None:
    composed, bound = pair(seed=10)
    options = {"batch_size": 2, "seq_len": 8}
    actual = _sample(mdlm_sampler(), bound, "loop", **options)
    _assert_same_samples(actual, _sample(mdlm_sampler(), composed, "loop", **options))
    assert actual[2] == 1001


def test_the_samplers_canvas_is_bounded_by_the_published_context() -> None:
    """``model_length`` is read as ``max_position_embeddings``, the length
    samplers bound their canvas by. ``mdlm_config``'s network states none, so
    the composed model samples a longer canvas; given the same bound, it
    refuses it with the same message. The network itself is not bounded."""
    composed, bound = pair()
    config = cast(MDLM, bound.network).config
    assert config.max_position_embeddings == 1024
    assert not hasattr(composed.network.config, "max_position_embeddings")
    config.model_length = 8
    sampler = MaskedAncestralSampler(LinearTimeGrid(num_steps=2))
    options = {"batch_size": 1, "seq_len": 9}
    assert _sample(sampler, composed, "loop", **options)[2] == 2
    composed.network.config.max_position_embeddings = 8
    messages = set()
    for model in (composed, bound):
        with pytest.raises(ValueError, match="max_position_embeddings") as refused:
            _sample(sampler, model, "loop", **options)
        messages.add(str(refused.value))
    assert len(messages) == 1
    state = cases.masked_state(cases.tokens(2, 9, seed=39), seed=40)
    with torch.no_grad():
        assert_same_prediction(
            bound.eval().predict(state), composed.eval().predict(state)
        )


# --- the baseline recorded at the pinned commit -----------------------------------


def _add_plain_training(outputs: record.Outputs, bound: BoundMethod, seed: int) -> None:
    """``record.add_training`` of the two batches with the bound object; the
    gradients are named as the composed model's (``network.`` and the name of
    ``DDiTModel``)."""
    today = DDiTModel(cases.ddit_network("negative_power"))
    names = {files.published_name(name): name for name, _ in today.named_parameters()}
    bound.train()
    for index, batch in enumerate(cases.batches()):
        bound.zero_grad(set_to_none=True)
        output = bound(**batch, generator=record.seeded(seed + index))
        outputs.add(
            f"train/{index}/output", {"loss": output.loss, "metrics": output.metrics}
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
                outputs.tensors[f"train/{index}/grad/network.{name}"] = gradient.clone()
        outputs.values[f"train/{index}/without_gradient"] = without


@pytest.mark.recorded_environment
def test_the_bound_predictions_losses_and_gradients_match_the_baseline() -> None:
    # The procedure of record.ddit_mdlm, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=9)
        bound.eval()
        with torch.no_grad():
            state = cases.masked_state(cases.tokens(2, 12, seed=160), seed=161)
            record.add_prediction(outputs, "predict", bound.predict(state))
            padded = cases.padded_state(cases.tokens(2, 12, seed=162), [3, 0], seed=163)
            record.add_prediction(outputs, "padded", bound.predict(padded))
            record.add_block_predictions(outputs, cast(Any, bound), seed=164)
        _add_plain_training(outputs, bound, seed=166)
    _compare_with_baseline("ddit_mdlm", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_samples_match_the_baseline() -> None:
    # The procedure of record.ddit_mdlm_sampler, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=10)
        samplers: dict[str, Any] = dict(cases.ddit_mdlm_samplers())
        prompt = cases.tokens(2, 3, seed=168)
        record.add_canvas_samples(
            outputs, cast(Any, bound), samplers, prompt, seq_len=14, seed=180
        )
    _compare_with_baseline("ddit_mdlm_sampler", record.finish(outputs))


# --- the goldens of the earlier implementation ------------------------------------

GOLDEN = "mdlm_ddit"


def golden_bound(case: GoldenCase) -> BoundMethod:
    """The plain network with the case's recorded weights, bound to
    ``mdlm_method``, in eval mode."""
    return bound_of(golden_model(case)).eval()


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
        generator = record.seeded(3)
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
