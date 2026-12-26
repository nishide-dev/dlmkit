"""SEDD through ``sedd_method``, ``sedd_uniform_method`` and ``sedd_sampler``
bound to the plain networks reproduces the composed SEDD (``sedd_config``)
over ``DDiTModel``. Three variants: ``SEDD`` on absorbing and on uniform
diffusion, and ``BD3LM`` with time conditioning and one block (the layout of
``sedd-noeos-owt``) on absorbing diffusion. Three references:

- the composed model in the same process with the same weights under the
  mapped names and the publisher's rotary expression
  (``rotary_frequencies="reciprocal"``), bit for bit: every field of the
  prediction, with padding, a structure and positions, in float64, float32
  and bfloat16 on the CPU; the loss, the metrics and the gradients, with
  independent times on ``[1e-3, 1]`` and on a stored range; the tokens, the
  time input of every network call and the generator afterwards of
  ``AnalyticScoreSampler``, in the loop form and the step form; the
  score-entropy estimate of the likelihood bound. The two models share the
  prediction, the loss and the network's call, so a regression of that shared
  code does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``sedd`` and ``sedd_uniform`` with their ``_sampler`` and ``_bound``,
  bit for bit, compared only where the environment is the recorded one (else
  skipped as not run);
- the golden outputs of the earlier implementation
  (``tests/golden/tiny/sedd_absorbing_ddit`` and ``sedd_uniform_ddit``): the
  predictions, the losses and the samples, compared by the goldens' own rule
  (bit for bit only under the recorded torch release with one intra-op
  thread, otherwise within a tolerance). They were recorded with the other
  float32 expression of the rotary frequencies, which only the test classes
  of ``ddit_layouts/sedd.py`` compute, so they say nothing of the product
  classes' expression.

The networks have no gradient checkpointing: enabling it is refused.
"""

import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from transformers import PreTrainedModel

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import (
    bd3lm_method,
    sedd_method,
    sedd_sampler,
    sedd_uniform_method,
)
from dlmkit.evaluation import ScoreEntropyBound, score_entropy_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DDiTModel, DiffusionLanguageModel, sedd_config
from dlmkit.models.ddit._plain_configuration import BD3LMConfig, SEDDConfig
from dlmkit.models.ddit._plain_conversion import convert_sedd_checkpoint
from dlmkit.models.ddit._plain_modeling import BD3LM, SEDD
from dlmkit.objectives import (
    D3PMObjective,
    MDLMObjective,
    Objective,
    ScoreEntropyObjective,
)
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import AnalyticScoreSampler, Sampler, StepSampler
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.plain.baseline import cases, record
from tests.plain.ddit_layouts import files, sedd
from tests.plain.test_llada_method import assert_same, assert_same_prediction
from tests.plain.test_transformer_mdlm import _collated_labels, _compare_with_baseline
from tests.support.copies import on_copies
from tests.support.golden_models import golden_model
from tests.support.golden_samplers import SAMPLERS, run
from tests.support.likelihood_bounds import assert_same_bounds

pytestmark = pytest.mark.filterwarnings("error")

RANGE = (0.45, 0.95)
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
VARIANTS: dict[str, tuple[str, Any]] = {
    "sedd-absorbing": ("small", "absorbing"),
    "sedd-uniform": ("small", "uniform"),
    "bd3lm-absorbing": ("noeos", "absorbing"),
}
"""The published layout of the network, and the process."""

each_variant = pytest.mark.parametrize("variant", list(VARIANTS))
each_layout = pytest.mark.parametrize("layout", ["small", "noeos"])

CLASSES: dict[tuple[str, str], tuple[type[Any], type[Any]]] = {
    ("small", "reciprocal"): (SEDDConfig, SEDD),
    ("noeos", "reciprocal"): (BD3LMConfig, BD3LM),
    # Test only: the expression the goldens were recorded with.
    ("small", "negative_power"): (sedd.NegativePowerSEDDConfig, sedd.NegativePowerSEDD),
    ("noeos", "negative_power"): (
        sedd.NegativePowerBD3LMConfig,
        sedd.NegativePowerBD3LM,
    ),
}


# --- the pair: the composed model and the bound plain model ---------------------


def _prefix(layout: str) -> str:
    return "backbone." if layout == "noeos" else ""


def plain_network(composed: DiffusionLanguageModel, layout: str) -> Any:
    """The plain network in the layout, with the weights, the dtype, the mode
    and the rotary expression of the composed model's network."""
    today = composed.network
    assert isinstance(today, DDiTModel)
    config = today.config
    config_class, model_class = CLASSES[layout, config.rotary_frequencies]
    fields: dict[str, Any] = {
        "vocab_size": config.vocab_size,
        "hidden_dim": config.hidden_size,
        "n_blocks": config.num_layers,
        "n_heads": config.num_heads,
        "cond_dim": config.cond_dim,
        "dropout": config.dropout,
    }
    if layout == "noeos":
        fields |= sedd.NOEOS | {"block_size": 1024, "var_min": False}
    network = model_class(config_class(**fields)).to(next(today.parameters()).dtype)
    prefix = _prefix(layout)
    missing, unexpected = network.load_state_dict(
        {files.published_name(n, prefix): v for n, v in today.state_dict().items()},
        strict=False,
    )
    # The network computes the frequencies; today's holds no such tensor.
    assert missing == [prefix + sedd.FREQUENCIES] and not unexpected
    return network.train(composed.training)


def method_for(
    graph: str, vocab_size: int, time_range: tuple[float, float] | None = None
) -> DiffusionMethod:
    if graph == "uniform":
        assert time_range is None
        return sedd_uniform_method(vocab_size=vocab_size)
    return sedd_method(mask_token_id=vocab_size - 1, time_range=time_range)


def pair(
    variant: str,
    seed: int = 9,
    dtype: torch.dtype = torch.float32,
    *,
    dropout: float = 0.0,
    time_range: tuple[float, float] | None = None,
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """``sedd_config`` over the baseline's small DDiT with seeded weights (the
    model of ``cases.sedd``), and the plain network with the same weights
    bound to the preset method."""
    layout, graph = VARIANTS[variant]
    config = cases.noise_network()
    assert config.rotary_frequencies == "reciprocal"
    config.dropout = dropout
    composed = DiffusionLanguageModel(
        sedd_config(
            graph=graph,
            network=config,
            objective=None if time_range is None else clipped_objective(time_range),
        )
    )
    cases.randomize(composed, seed)
    composed = composed.to(dtype)
    method = method_for(graph, cases.VOCAB, time_range)
    return composed, method.bind(plain_network(composed, layout))


def clipped_objective(time_range: tuple[float, float]) -> ScoreEntropyObjective:
    """The preset's objective with the times on a range: still independent."""
    return ScoreEntropyObjective(
        ClippedUniformTimeSampler(
            *time_range, low_discrepancy=False, independent_strata=False
        ),
        score_from="log_score",
    )


def _assert_same_components(bound: BoundMethod, composed: Any) -> None:
    for name in ("process", "parameterization", "objective"):
        mine, theirs = getattr(bound, name), getattr(composed, name)
        assert mine is not theirs and type(mine) is type(theirs)
        assert to_config(mine) == to_config(theirs)
    assert bound.time_input == composed.config.time_input == "total_noise"


@pytest.mark.parametrize(
    ("variant", "time_range"),
    [*((variant, None) for variant in VARIANTS), ("bd3lm-absorbing", RANGE)],
)
def test_the_method_and_the_sampler_are_the_composed_presets(
    variant: str, time_range: tuple[float, float] | None
) -> None:
    composed, bound = pair(variant, time_range=time_range)
    _assert_same_components(bound, composed)
    assert to_config(sedd_sampler()) == composed.config.sampler
    assert type(bound.network) is (BD3LM if variant.startswith("bd3lm") else SEDD)


def test_another_schedule_is_the_composed_presets() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-2)
    network = cases.noise_network()
    for graph, method in (
        (
            "absorbing",
            sedd_method(mask_token_id=31, time_range=None, schedule=schedule),
        ),
        ("uniform", sedd_uniform_method(vocab_size=32, schedule=schedule)),
    ):
        config: Any = sedd_config(graph=graph, network=network, schedule=schedule)
        assert to_config(method.process) == config.process


def test_the_method_needs_what_the_caller_knows() -> None:
    """Each value is required, so none is replaced by a default unnoticed;
    another objective comes with ``swap``."""
    given: dict[str, Any] = {"mask_token_id": 5, "time_range": None}
    for name in given:
        with pytest.raises(TypeError, match=rf"missing 1 .* argument: '{name}'"):
            sedd_method(**{k: v for k, v in given.items() if k != name})
    with pytest.raises(TypeError, match=r"missing 1 .* argument: 'vocab_size'"):
        sedd_uniform_method()  # ty: ignore[missing-argument] - missing on purpose
    with pytest.raises(ValueError, match="range must satisfy 0 < low <= high"):
        sedd_method(mask_token_id=5, time_range=(0.0, 0.5))
    stratified = ScoreEntropyObjective(score_from="log_score")
    swapped = sedd_method(**given).swap(objective=stratified)
    assert to_config(swapped.objective) == to_config(stratified)


def test_bd3lms_own_method_is_refused_for_the_network_that_reads_the_time() -> None:
    """The class and the ``model_type`` of ``sedd-noeos-owt`` are BD3-LM's."""
    _, bound = pair("bd3lm-absorbing")
    network: Any = bound.network
    method = bd3lm_method(
        mask_token_id=cases.MASK,
        block_size=network.config.block_size,
        time_range=network.time_range(),
    )
    refusal = "BlockDiffusionObjective requires a network with positionwise_time"
    with pytest.raises(IncompatibleComponentsError, match=refusal):
        method.bind(network)


# --- predictions -----------------------------------------------------------------


def states(graph: str) -> dict[str, DiffusionState]:
    clean, noisy = cases.tokens(2, 12, seed=40), cases.tokens(2, 12, seed=42)
    if graph == "absorbing":
        plain = cases.masked_state(clean, seed=41)
        padded = cases.padded_state(noisy, [3, 0], seed=43)
    else:
        plain = cases.uniform_state(clean, seed=41)
        padded = cases.with_right_padding(cases.uniform_state(noisy, seed=43), [3, 0])
    return {
        "plain": plain,
        "padded": padded,
        "column_time": DiffusionState(x=plain.x, t=plain.t[:, None]),
        "structure": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_structure=torch.ones(12, 12, dtype=torch.bool).tril()[None, None],
            position_ids=torch.arange(12)[None] + 2,
        ),
    }


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(states("absorbing")))
@each_variant
def test_the_prediction_is_the_composed_models(
    variant: str, name: str, dtype: str
) -> None:
    composed, bound = pair(variant, dtype=DTYPES[dtype])
    state = states(VARIANTS[variant][1])[name]
    with torch.no_grad():
        prediction, expected = on_copies(
            state, bound.eval().predict, composed.eval().predict
        )
    assert_same_prediction(prediction, expected)
    assert prediction.log_score is not None


@each_variant
def test_the_noise_scales_the_score_once_and_only_on_absorbing_diffusion(
    variant: str,
) -> None:
    """The network is given the total noise and returns raw logits; at a masked
    position the method adds ``-log(expm1(noise)) - log(V - 1)`` to them, and
    on uniform diffusion nothing. The entry of the input token is 0."""
    _, bound = pair(variant)
    bound.eval()
    seen: list[tuple[Tensor, Tensor]] = []
    bound.network.register_forward_hook(
        lambda _module, _args, kwargs, output: seen.append(
            (kwargs["timestep"], output.logits)
        ),
        with_kwargs=True,
    )
    graph = VARIANTS[variant][1]
    state = states(graph)["plain"]
    with torch.no_grad():
        log_score = bound.predict(state).log_score
    ((noise, logits),) = seen
    expected_noise = -torch.log1p(-(1 - 1e-3) * state.t.double())
    torch.testing.assert_close(noise.double(), expected_noise, rtol=1e-6, atol=0)
    scale = -torch.log(torch.expm1(expected_noise)) - math.log(cases.VOCAB - 1)
    assert bool((scale.abs() > 0.1).all())
    expected = logits.double()
    if graph == "absorbing":
        expected = expected + scale[:, None, None]
    expected = expected.scatter(-1, state.x[..., None], 0.0)
    used = state.x == cases.MASK if graph == "absorbing" else state.x >= 0
    assert log_score is not None and bool(used.any())
    torch.testing.assert_close(
        log_score[used].double(), expected[used], rtol=1e-5, atol=1e-5
    )


# --- the loss, the metrics and the gradients --------------------------------------


def _gradients(bound: BoundMethod) -> dict[str, Tensor | None]:
    """The gradients of the plain network by the published names."""
    return {name: p.grad for name, p in bound.network.named_parameters()}


def _published_names(network: PreTrainedModel, bound: BoundMethod) -> dict[str, str]:
    """The plain network's name of each parameter of today's network."""
    prefix = _prefix("noeos" if isinstance(bound.network, BD3LM) else "small")
    return {files.published_name(n, prefix): n for n, _ in network.named_parameters()}


def _batches(variant: str) -> list[dict[str, Tensor]]:
    """With context on absorbing diffusion; uniform diffusion takes none."""
    if VARIANTS[variant][1] == "absorbing":
        return cases.batches()
    return cases.whole_batches()


def _compare_losses(
    composed: DiffusionLanguageModel, bound: BoundMethod, batch: dict[str, Tensor]
) -> None:
    composed.train()
    bound.train()
    before = record.seeded(12).get_state()
    generators = (record.seeded(12), record.seeded(12))

    # Dropout draws from the global generator, seeded alike.
    def theirs_on(own: dict[str, Tensor]) -> Any:
        torch.manual_seed(5)
        output = composed(**own, generator=generators[0])
        output.loss.backward()
        return output

    def mine_on(own: dict[str, Tensor]) -> Any:
        torch.manual_seed(5)
        output = bound.method.loss(bound.model, own, generator=generators[1])
        output.loss.backward()
        return output

    expected, actual = on_copies(batch, theirs_on, mine_on)
    after = [generator.get_state() for generator in generators]
    assert torch.equal(after[1], after[0]) and not torch.equal(after[0], before)
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None and actual.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    mine = _gradients(bound)
    theirs = {name: p.grad for name, p in composed.network.named_parameters()}
    names = _published_names(composed.network, bound)
    assert mine.keys() == names.keys()
    for published, name in names.items():
        gradient = theirs[name]
        assert gradient is not None and bool(gradient.any()), name
        assert_same(mine[published], gradient, name)


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@each_variant
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    variant: str, dtype: str, index: int, dropout: float
) -> None:
    composed, bound = pair(variant, dtype=DTYPES[dtype], dropout=dropout)
    _compare_losses(composed, bound, _batches(variant)[index])


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_loss_on_a_stored_range_is_the_composed_models(dtype: str) -> None:
    composed, bound = pair("bd3lm-absorbing", dtype=DTYPES[dtype], time_range=RANGE)
    _compare_losses(composed, bound, cases.batches()[0])


def _loss(time_range: tuple[float, float] | None) -> Tensor:
    _, bound = pair("bd3lm-absorbing", time_range=time_range)
    return bound(**cases.batches()[0], generator=record.seeded(12)).loss


def test_the_range_of_times_changes_the_loss_unless_it_is_the_presets() -> None:
    """``(0.001, 1.0)`` gives the times of ``None``, bit for bit, so such a
    file is trained as ``sedd_config`` trains; an upper end of 0.999, the
    ``config.json`` value of ``sedd-noeos-owt``, does not."""
    default = _loss(None)
    assert_same(_loss((0.001, 1.0)), default, "loss")
    for other in ((0.001, 0.999), RANGE):
        assert not torch.equal(_loss(other), default)


# --- networks read from files -------------------------------------------------------


def _read(directory: Path, layout: str) -> tuple[Any, DDiTModel]:
    """The network read from a small file in the published layout (the SEDD
    one converted, saved and read back), and today's with its weights."""
    if layout == "noeos":
        _, today = sedd.write_noeos(directory)
        return BD3LM.from_pretrained(directory), today
    _, today = sedd.write_small(directory / "published")
    convert_sedd_checkpoint(directory / "published").save_pretrained(directory)
    return SEDD.from_pretrained(directory), today


@each_layout
def test_a_network_read_from_a_file_gives_the_composed_results(
    tmp_path: Path, layout: str
) -> None:
    """The caller reads the range that the layout of ``sedd-noeos-owt`` stores
    (another one than its ``config.json`` states) and passes it on."""
    network, today = _read(tmp_path, layout)
    time_range = network.time_range() if layout == "noeos" else None
    assert time_range == (files.STORED_RANGE if layout == "noeos" else None)
    if time_range is not None:
        config = network.config
        assert (config.sampling_eps_min, config.sampling_eps_max) != time_range
    bound = method_for("absorbing", files.VOCAB, time_range).bind(network)
    composed = DiffusionLanguageModel(
        sedd_config(
            network=today.config,
            objective=None if time_range is None else clipped_objective(time_range),
        )
    )
    composed.network.load_state_dict(today.state_dict(), strict=True)
    _assert_same_components(bound, composed)
    clean = cases.tokens(2, 12, seed=36) % (files.VOCAB - 1)
    x = clean.masked_fill(torch.arange(12) % 3 == 0, files.VOCAB - 1)
    state = DiffusionState(x=x, t=torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        assert_same_prediction(
            *on_copies(state, bound.eval().predict, composed.eval().predict)
        )
    options = {"batch_size": 2, "seq_len": 12}
    _assert_same_samples(
        _sample(_short_preset(), bound, "loop", **options),
        _sample(_short_preset(), composed, "loop", **options),
    )
    _compare_losses(composed, bound, {"input_ids": clean})


# --- gradient checkpointing: refused ----------------------------------------------


def _enable(model: PreTrainedModel) -> None:
    model.activation_checkpointing_enable()


def _enable_non_reentrant(model: PreTrainedModel) -> None:
    model.activation_checkpointing_enable({"use_reentrant": False})


def _enable_by_the_older_name(model: PreTrainedModel) -> None:
    with pytest.warns(FutureWarning, match="gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
@each_variant
def test_enabling_gradient_checkpointing_is_refused(
    variant: str, enable: Callable[[PreTrainedModel], None]
) -> None:
    """In transformers' default mode, with ``use_reentrant=False`` given, and
    by the older name (in the default mode). Nothing is enabled, and the loss
    and the gradients afterwards are those of the composed model, which
    refuses it too."""
    composed, bound = pair(variant)
    network: Any = bound.network
    name = type(network).__name__
    with pytest.raises(
        ValueError, match=f"{name} does not support activation checkpointing"
    ):
        enable(network)
    with pytest.raises(ValueError, match="not compatible with gradient checkpointing"):
        composed.activation_checkpointing_enable()
    assert not network.is_activation_checkpointing
    assert not any(hasattr(m, "gradient_checkpointing") for m in network.modules())
    _compare_losses(composed, bound, _batches(variant)[0])


def test_a_configuration_asking_for_gradient_checkpointing_is_refused() -> None:
    """As a field that the network does not implement, when the configuration
    is built with it and when a network is built from one changed since."""
    refusal = r"fields the port does not know: \['gradient_checkpointing'\]"
    with pytest.raises(ValueError, match=refusal):
        SEDDConfig(**files.SIZES, gradient_checkpointing=True)
    config = SEDDConfig(**files.SIZES)
    config.gradient_checkpointing = True
    with pytest.raises(ValueError, match=refusal):
        SEDD(config)


# --- the sampler ------------------------------------------------------------------


def _short_preset() -> AnalyticScoreSampler:
    """The options of the preset sampler at 8 steps."""
    return AnalyticScoreSampler(LinearTimeGrid(8, t_end=1e-5), final_step="denoise")


SAMPLER_CALLS: dict[str, dict[str, Any]] = {
    "unconditional": {"batch_size": 2, "seq_len": 14},
    "prompted": {"prompt_ids": cases.tokens(2, 3, seed=37), "seq_len": 14},
}


def _sample(
    sampler: Sampler, model: Any, form: str, **options: Any
) -> tuple[Any, Tensor, Tensor]:
    """The output, the generator afterwards and the time input of every call
    of the network, ``[calls, B]``."""
    calls: list[Tensor] = []
    handle = model.network.register_forward_hook(
        lambda _module, _args, kwargs, _output: calls.append(kwargs["timestep"]),
        with_kwargs=True,
    )
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(model)).sample
    generator = record.seeded(38)
    try:
        output = sample(model, generator=generator, **options)
    finally:
        handle.remove()
    return output, generator.get_state(), torch.stack(calls)


def _assert_same_samples(actual: Any, expected: Any) -> None:
    (mine, my_state, my_calls), (theirs, their_state, their_calls) = actual, expected
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert_same(mine.num_masked, theirs.num_masked, "num_masked")
    assert_same(my_calls, their_calls, "time inputs")
    assert len(my_calls) == mine.nfe == theirs.nfe
    assert torch.equal(my_state, their_state)


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", list(cases.analytic_samplers()))
@pytest.mark.parametrize(
    ("variant", "call"),
    [
        ("sedd-absorbing", "unconditional"),
        ("sedd-absorbing", "prompted"),
        # Uniform diffusion takes no prompt.
        ("sedd-uniform", "unconditional"),
        ("bd3lm-absorbing", "unconditional"),
        ("bd3lm-absorbing", "prompted"),
    ],
)
def test_the_sampler_gives_the_composed_models_samples(
    variant: str, call: str, label: str, form: str
) -> None:
    composed, bound = pair(variant, seed=10)
    sampler, theirs = (cases.analytic_samplers()[label] for _ in range(2))
    actual, expected = on_copies(
        SAMPLER_CALLS[call],
        lambda own: _sample(sampler, bound, form, **own),
        lambda own: _sample(theirs, composed, form, **own),
    )
    _assert_same_samples(actual, expected)
    # 8 steps, and one more prediction for the last denoising step.
    assert len(actual[2]) == (9 if sampler.final_step == "denoise" else 8)


@each_variant
def test_the_preset_sampler_gives_the_composed_models_samples(variant: str) -> None:
    """The composed model samples with the sampler that ``sedd_config``
    stored, rebuilt from its configuration, and not with the plain preset's."""
    composed, bound = pair(variant, seed=10)
    stored = composed.config.sampler
    assert stored is not None
    theirs = from_config(stored, kind=Sampler)
    assert isinstance(theirs, Sampler)
    options = {"batch_size": 2, "seq_len": 8}
    actual = _sample(sedd_sampler(), bound, "loop", **options)
    _assert_same_samples(actual, _sample(theirs, composed, "loop", **options))
    assert len(actual[2]) == 1025


@each_variant
def test_the_canvas_is_bounded_by_the_published_context(variant: str) -> None:
    """``model_length`` is read as ``max_position_embeddings``, the length
    samplers bound their canvas by. ``sedd_config``'s network states none;
    given the same bound, the composed model refuses with the same message."""
    composed, bound = pair(variant)
    assert bound.config.max_position_embeddings == 1024
    assert not hasattr(composed.network.config, "max_position_embeddings")
    options = {"batch_size": 1, "seq_len": 1025}
    composed.network.config.max_position_embeddings = 1024
    messages = set()
    for model in (composed, bound):
        with pytest.raises(
            ValueError, match="seq_len 1025 is above the 1024"
        ) as refused:
            _sample(_short_preset(), model, "loop", **options)
        messages.add(str(refused.value))
    assert len(messages) == 1


# --- the likelihood bound ---------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "context"),
    [
        ("sedd-absorbing", False),
        ("sedd-absorbing", True),
        # Uniform diffusion takes no context.
        ("sedd-uniform", False),
        ("bd3lm-absorbing", False),
        ("bd3lm-absorbing", True),
    ],
)
def test_the_likelihood_bound_is_the_composed_models(
    variant: str, context: bool
) -> None:
    ids = cases.tokens(2, 10, seed=66)
    given = (ids, cases.bound_context(ids) if context else None)

    def estimate(
        model: Any, own: tuple[Tensor, Tensor | None]
    ) -> tuple[ScoreEntropyBound, Tensor]:
        generator = record.seeded(67)
        bound = score_entropy_nelbo(
            model,
            own[0],
            target_mask=own[1],
            num_time_samples=3,
            num_replicates=2,
            generator=generator,
        )
        return bound, generator.get_state()

    (expected, expected_state), (actual, actual_state) = on_copies(
        given, *(partial(estimate, model) for model in pair(variant, seed=10))
    )
    assert_same_bounds(actual, expected)
    assert torch.equal(actual_state, expected_state)


# --- the baseline recorded at the pinned commit -----------------------------------


def _baseline_bound(variant: str, seed: int) -> Any:
    """``cases.sedd(seed, graph)``'s weights in the bound plain network."""
    layout, graph = VARIANTS[variant]
    composed = cases.sedd(seed, graph)
    return method_for(graph, cases.VOCAB).bind(plain_network(composed, layout))


def _add_plain_training(
    outputs: record.Outputs,
    bound: BoundMethod,
    batches: list[dict[str, Tensor]],
    seed: int,
) -> None:
    """``record.add_training`` with the bound object; the gradients are named
    as the composed model's (``network.`` and the name of ``DDiTModel``)."""
    names = _published_names(DDiTModel(cases.noise_network()), bound)
    bound.train()
    for index, batch in enumerate(batches):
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


BASELINE_CASES = {
    "sedd-absorbing": "sedd",
    "sedd-uniform": "sedd_uniform",
    "bd3lm-absorbing": "sedd",
}


@pytest.mark.recorded_environment
@each_variant
def test_the_bound_predictions_losses_and_gradients_match_the_baseline(
    variant: str,
) -> None:
    # The procedures of record.sedd and record.sedd_uniform.
    with record.one_thread():
        outputs = record.Outputs()
        if variant == "sedd-uniform":
            seed, training, batches = 24, 324, cases.whole_batches()
            state = cases.uniform_state(cases.tokens(2, 12, seed=320), seed=321)
            padded = cases.with_right_padding(
                cases.uniform_state(cases.tokens(2, 12, seed=322), seed=323), [3, 0]
            )
        else:
            seed, training, batches = 22, 304, cases.batches()
            state = cases.masked_state(cases.tokens(2, 12, seed=300), seed=301)
            padded = cases.padded_state(cases.tokens(2, 12, seed=302), [3, 0], seed=303)
        record.add_discrete_predictions(
            outputs, lambda: _baseline_bound(variant, seed), state, padded
        )
        _add_plain_training(outputs, _baseline_bound(variant, seed), batches, training)
    _compare_with_baseline(BASELINE_CASES[variant], record.finish(outputs))


@pytest.mark.recorded_environment
@each_variant
def test_the_bound_samples_match_the_baseline(variant: str) -> None:
    # The procedures of record.sedd_sampler and record.sedd_uniform_sampler.
    samplers: dict[str, Any] = dict(cases.analytic_samplers())
    with record.one_thread():
        outputs = record.Outputs()
        if variant == "sedd-uniform":
            bound = _baseline_bound(variant, 25)
            record.add_samples(outputs, bound, samplers, seq_len=12, seed=326)
        else:
            bound = _baseline_bound(variant, 23)
            prompt = cases.tokens(2, 3, seed=306)
            record.add_canvas_samples(
                outputs, bound, samplers, prompt, seq_len=12, seed=307
            )
    _compare_with_baseline(f"{BASELINE_CASES[variant]}_sampler", record.finish(outputs))


@pytest.mark.recorded_environment
@each_variant
def test_the_bound_likelihood_matches_the_baseline(variant: str) -> None:
    # The procedures of record.sedd_bound and record.sedd_uniform_bound.
    with record.one_thread():
        outputs = record.Outputs()
        if variant == "sedd-uniform":
            record.add_score_entropy_bound(
                outputs, _baseline_bound(variant, 25), context=False, seed=330
            )
        else:
            record.add_score_entropy_bound(
                outputs, _baseline_bound(variant, 23), context=True, seed=315
            )
    _compare_with_baseline(f"{BASELINE_CASES[variant]}_bound", record.finish(outputs))


# --- the goldens of the earlier implementation ------------------------------------

GOLDENS = {
    "sedd-absorbing": "sedd_absorbing_ddit",
    "sedd-uniform": "sedd_uniform_ddit",
    "bd3lm-absorbing": "sedd_absorbing_ddit",
}


def _stratified() -> Objective:
    return ScoreEntropyObjective(score_from="log_score")


def _golden_losses(variant: str) -> dict[str, Callable[[], Objective] | None]:
    """The recorded losses, with the objective to swap in: the absorbing case
    was recorded from the preset, whose times are independent; the uniform
    case's own objective has the stratified ones."""
    return {
        "model": _stratified if variant == "sedd-uniform" else None,
        "score_entropy_log_score": _stratified,
        "score_entropy_independent": None,
    }


REFUSED: dict[str, Callable[[], Objective]] = {
    "d3pm": lambda: D3PMObjective(16),
    "mdlm": MDLMObjective,
    "mdlm_strata": lambda: MDLMObjective(
        UniformTimeSampler(eps=1e-3, independent_strata=True)
    ),
    "score_entropy": ScoreEntropyObjective,
}
GOLDEN_SAMPLERS = ["analytic_to_zero", "sedd_preset", "analytic_float64"]


def golden_bound(case: GoldenCase, variant: str) -> BoundMethod:
    """The test-only plain network, with the rotary expression and the weights
    of the case, bound to the preset method, in eval mode."""
    layout, graph = VARIANTS[variant]
    composed = golden_model(case)
    network = plain_network(composed, layout)
    assert network.config.rotary_frequencies == "negative_power"
    bound = method_for(graph, network.vocab_size).bind(network).eval()
    assert to_config(bound.process) == to_config(composed.process)
    return bound


@each_variant
def test_the_golden_scope_is_the_recorded_one(variant: str) -> None:
    """Every recorded loss and sample of the cases is compared."""
    meta = golden.load_tiny_case(GOLDENS[variant]).meta
    refused = {k for k, entry in meta["losses"].items() if "incompatible" in entry}
    assert refused == set(REFUSED)
    assert set(meta["losses"]) - refused == set(_golden_losses(variant))
    assert {
        label for label, entry in meta["samples"].items() if "incompatible" not in entry
    } == set(GOLDEN_SAMPLERS)


@pytest.mark.parametrize("key", ["a", "b", "c"])
@each_variant
def test_the_golden_predictions(golden_case, variant: str, key: str) -> None:
    case = golden_case(GOLDENS[variant])
    bound = golden_bound(case, variant)
    seen: list[tuple[Any, Any]] = []
    bound.network.register_forward_hook(
        lambda _module, _args, kwargs, output: seen.append((kwargs, output)),
        with_kwargs=True,
    )
    prefix = f"predict/{key}"
    fields = case.with_prefix(f"{prefix}/state")
    state = DiffusionState(
        x=fields["x"], t=fields["t"], attention_mask=fields.get("attention_mask")
    )
    with torch.no_grad():
        prediction = bound.predict(state)
    ((kwargs, output),) = seen
    for value, name in (
        (kwargs["timestep"], "input/total_noise"),
        (output.logits, "output"),
    ):
        golden.assert_matches(value, case.tensor(f"{prefix}/denoiser/{name}"))
    recorded = case.with_prefix(f"{prefix}/prediction")
    assert "log_score" in recorded
    for field in ("log_probs", "x0", "log_score"):
        value = getattr(prediction, field)
        if field in recorded:
            golden.assert_matches(value, recorded[field], what=f"prediction {field}")
        else:
            assert value is None, field


@pytest.mark.parametrize("labelled", [False, True], ids=["no_labels", "labels"])
@pytest.mark.parametrize("label", list(_golden_losses("sedd-uniform")))
@each_variant
def test_the_golden_losses(
    golden_case, variant: str, label: str, labelled: bool
) -> None:
    case = golden_case(GOLDENS[variant])
    entry = case.meta["losses"][label]
    bound = golden_bound(case, variant)
    objective = _golden_losses(variant)[label]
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


@pytest.mark.parametrize("label", list(REFUSED))
@each_variant
def test_the_golden_refusals_of_objectives(
    golden_case, variant: str, label: str
) -> None:
    case = golden_case(GOLDENS[variant])
    method = golden_bound(case, variant).method
    with pytest.raises(IncompatibleComponentsError) as caught:
        method.swap(objective=REFUSED[label]())
    assert str(caught.value) == case.meta["losses"][label]["incompatible"]


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", GOLDEN_SAMPLERS)
@each_variant
def test_the_golden_samples(golden_case, variant: str, label: str, form: str) -> None:
    case = golden_case(GOLDENS[variant])
    bound = golden_bound(case, variant)
    sampler = SAMPLERS[label]()
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(bound)).sample
    result = run(sample, bound)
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
