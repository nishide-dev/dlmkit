"""UDLM and Duo through ``udlm_method``, ``duo_method``, ``udlm_sampler`` and
``duo_sampler`` bound to the plain networks (``UDLM``, ``DUO``) reproduce the
composed models (``udlm_config``, ``duo_config``) over ``DDiTModel``. Two
references:

- the composed model in the same process with the same weights under the
  mapped names, bit for bit: every field of the prediction, with padding, a
  structure and positions, in float64, float32 and bfloat16 on the CPU; the
  loss, the metrics and the gradients; the tokens, the time input of every
  network call and the generator afterwards of
  ``InterpolatingAncestralSampler`` with each of its last steps (``"greedy"``
  in the loop form only: it has no step form); the estimates of the
  score-entropy and the discrete-time likelihood bounds. The two models share
  the prediction, the loss and the network's call, so a regression of that
  shared code does not show here; one test computes the reading of the output
  from the formulas instead;
- the baseline recorded at the pinned commit (``tests/plain/baseline``),
  cases ``udlm`` and ``duo`` with their ``_sampler`` and ``_bound``, bit for
  bit, compared only where the environment is the recorded one (else skipped
  as not run). It is the only recorded reference of the two methods:
  ``tests/golden/tiny`` has no case of them, and the baseline has none of
  ``duo-distilled``, whose last step (``"greedy"``, 8 steps, float64) is
  recorded in ``duo_sampler``.

The networks have no gradient checkpointing: enabling it is refused.
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from transformers import PreTrainedModel

from dlmkit.evaluation import discrete_time_nelbo, score_entropy_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import (
    duo_distilled_sampler,
    duo_method,
    duo_sampler,
    udlm_method,
    udlm_sampler,
)
from dlmkit.models import (
    DDiTModel,
    DiffusionLanguageModel,
    duo_config,
    udlm_config,
)
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM, DUOConfig, UDLMConfig
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import InterpolatingAncestralSampler, Sampler
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.plain.baseline import cases, record
from tests.plain.ddit_layouts import files, udlm_duo
from tests.plain.test_llada_method import assert_same, assert_same_prediction
from tests.plain.test_sedd_method import (
    _assert_same_samples,
    _enable,
    _enable_by_the_older_name,
    _enable_non_reentrant,
    _sample,
)
from tests.plain.test_transformer_mdlm import _compare_with_baseline
from tests.support.copies import on_copies
from tests.support.likelihood_bounds import assert_same_bounds

pytestmark = pytest.mark.filterwarnings("error")

DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
COMPOSED: dict[str, Callable[..., Any]] = {"udlm": udlm_config, "duo": duo_config}
METHODS = {"udlm": udlm_method, "duo": duo_method}
PRESET_SAMPLERS = {"udlm": udlm_sampler, "duo": duo_sampler}
CLASSES: dict[str, tuple[type[Any], type[Any]]] = {
    "udlm": (UDLMConfig, UDLM),
    "duo": (DUOConfig, DUO),
}
SAMPLING_DTYPES = {"udlm": None, "duo": "float64"}
"""The precision of each preset's sampler, and of its recorded samples."""

each_family = pytest.mark.parametrize("family", ["udlm", "duo"])


# --- the pair: the composed model and the bound plain model ---------------------


def plain_network(composed: DiffusionLanguageModel, family: str) -> Any:
    """The plain network with the weights, the dtype and the mode of the
    composed model's network."""
    today = composed.network
    assert isinstance(today, DDiTModel)
    config = today.config
    config_class, model_class = CLASSES[family]
    network = model_class(
        config_class(
            vocab_size=config.vocab_size,
            hidden_dim=config.hidden_size,
            n_blocks=config.num_layers,
            n_heads=config.num_heads,
            cond_dim=config.cond_dim,
            dropout=config.dropout,
        )
    ).to(next(today.parameters()).dtype)
    missing, unexpected = network.load_state_dict(
        {files.published_name(n): v for n, v in today.state_dict().items()},
        strict=False,
    )
    # The network computes the frequencies; today's holds no such tensor.
    assert missing == [udlm_duo.FREQUENCIES] and not unexpected
    return network.train(composed.training)


def pair(
    family: str,
    seed: int = 9,
    dtype: torch.dtype = torch.float32,
    *,
    dropout: float = 0.0,
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The composed preset over the baseline's small DDiT with seeded weights
    (the model of ``cases.udlm`` and ``cases.duo``), and the plain network
    with the same weights bound to the preset method."""
    config = cases.noise_network()
    config.dropout = dropout
    composed = DiffusionLanguageModel(COMPOSED[family](network=config))
    cases.randomize(composed, seed)
    composed = composed.to(dtype)
    method = METHODS[family](vocab_size=cases.VOCAB)
    return composed, method.bind(plain_network(composed, family))


def _assert_same_components(bound: BoundMethod, composed: Any) -> None:
    for name in ("process", "parameterization", "objective"):
        mine, theirs = getattr(bound, name), getattr(composed, name)
        assert mine is not theirs and type(mine) is type(theirs)
        assert to_config(mine) == to_config(theirs)
    assert bound.time_input == composed.config.time_input == "total_noise"


@each_family
def test_the_method_and_the_sampler_are_the_composed_presets(family: str) -> None:
    composed, bound = pair(family)
    _assert_same_components(bound, composed)
    assert to_config(PRESET_SAMPLERS[family]()) == composed.config.sampler
    assert type(bound.network) is CLASSES[family][1]


def test_the_two_presets_differ_in_the_sampler_only() -> None:
    """As the composed ones do, the default vocabularies apart."""
    udlm, duo = (METHODS[f](vocab_size=cases.VOCAB) for f in ("udlm", "duo"))
    for name in ("process", "parameterization", "objective"):
        assert to_config(getattr(udlm, name)) == to_config(getattr(duo, name))
    assert udlm.time_input == duo.time_input
    samplers = udlm_sampler(), duo_sampler()
    for sampler, steps in zip(samplers, (128, 1024), strict=True):
        grid = LinearTimeGrid(steps, t_end=1e-5)
        assert to_config(sampler.time_grid) == to_config(grid)
    assert [s.final_step for s in samplers] == ["stop", "denoise"]
    assert [s.sampling_dtype for s in samplers] == [None, "float64"]


@each_family
def test_another_schedule_is_the_composed_presets(family: str) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-2)
    method = METHODS[family](vocab_size=cases.VOCAB, schedule=schedule)
    config = COMPOSED[family](network=cases.noise_network(), schedule=schedule)
    for name in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, name)) == getattr(config, name), name
    assert method.time_input == config.time_input
    default = METHODS[family](vocab_size=cases.VOCAB)
    assert to_config(method.process) != to_config(default.process)


@each_family
def test_the_vocabulary_is_the_callers_and_must_be_the_networks(family: str) -> None:
    preset: Any = METHODS[family]
    with pytest.raises(TypeError, match=r"missing 1 .* argument: 'vocab_size'"):
        preset()
    _, bound = pair(family)
    refusal = (
        f"{CLASSES[family][1].__name__} has vocab_size 32 but "
        "UniformDiffusion has vocab_size 31"
    )
    with pytest.raises(IncompatibleComponentsError, match=refusal):
        preset(vocab_size=cases.VOCAB - 1).bind(bound.network)


@each_family
def test_absorbing_diffusion_is_refused(family: str) -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), cases.MASK)
    method = METHODS[family](vocab_size=cases.VOCAB)
    refusal = (
        "PlugInParameterization reads the network's output under the marginal of "
        "uniform diffusion, but MaskedDiffusion is an absorbing process"
    )
    with pytest.raises(IncompatibleComponentsError, match=refusal):
        method.swap(process=process)


# --- predictions -----------------------------------------------------------------


def states() -> dict[str, DiffusionState]:
    plain = cases.uniform_state(cases.tokens(2, 12, seed=40), seed=41)
    noisy = cases.uniform_state(cases.tokens(2, 12, seed=42), seed=43)
    return {
        "plain": plain,
        "padded": cases.with_right_padding(noisy, [3, 0]),
        "column_time": DiffusionState(x=plain.x, t=plain.t[:, None]),
        "structure": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_structure=torch.ones(12, 12, dtype=torch.bool).tril()[None, None],
            position_ids=torch.arange(12)[None] + 2,
        ),
    }


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", list(states()))
@each_family
def test_the_prediction_is_the_composed_models(
    family: str, name: str, dtype: str
) -> None:
    composed, bound = pair(family, dtype=DTYPES[dtype])
    state = states()[name]
    with torch.no_grad():
        prediction, expected = on_copies(
            state, bound.eval().predict, composed.eval().predict
        )
    assert_same_prediction(prediction, expected)
    for field in ("log_probs", "log_score", "logits"):
        assert getattr(prediction, field) is not None, field


@each_family
def test_the_output_is_read_as_the_plug_in_prediction(family: str) -> None:
    """From the formulas, without the shared code: the network is given the
    total noise ``-log(alpha)`` and returns raw logits, read as ``x_theta =
    softmax(logits)``; ``log_probs`` is ``x_theta(v) q(x_t | v)`` normalized,
    and ``log_score`` the log-ratio of ``V alpha x_theta + 1 - alpha`` to its
    value at ``x_t``."""
    _, bound = pair(family)
    bound.eval()
    seen: list[tuple[Tensor, Tensor]] = []
    bound.network.register_forward_hook(
        lambda _module, _args, kwargs, output: seen.append(
            (kwargs["timestep"], output.logits)
        ),
        with_kwargs=True,
    )
    state = states()["plain"]
    with torch.no_grad():
        prediction = bound.predict(state)
    ((noise, logits),) = seen
    alpha = 1 - (1 - 1e-3) * state.t.double()
    torch.testing.assert_close(noise.double(), -alpha.log(), rtol=1e-6, atol=0)
    assert prediction.logits is not None
    assert_same(prediction.logits, logits, "logits")

    x_theta = logits.double().softmax(-1)
    alpha = alpha[:, None, None]
    at_input = torch.nn.functional.one_hot(state.x, cases.VOCAB).double()
    joint = x_theta * (alpha * at_input + (1 - alpha) / cases.VOCAB)
    log_probs = (joint / joint.sum(-1, keepdim=True)).log()
    mean = cases.VOCAB * alpha * x_theta + 1 - alpha
    log_score = (mean / mean.gather(-1, state.x[..., None])).log()
    # The reweighting is not the network's softmax.
    assert bool(((log_probs - x_theta.log()).abs() > 0.1).any())
    for actual, expected in (
        (prediction.log_probs, log_probs),
        (prediction.log_score, log_score),
    ):
        assert actual is not None
        torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-5)


# --- the loss, the metrics and the gradients --------------------------------------


def _published_names(network: PreTrainedModel) -> dict[str, str]:
    """The plain network's name of each parameter of today's network."""
    return {files.published_name(n): n for n, _ in network.named_parameters()}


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
    mine = {name: p.grad for name, p in bound.network.named_parameters()}
    theirs = {name: p.grad for name, p in composed.network.named_parameters()}
    names = _published_names(composed.network)
    assert mine.keys() == names.keys()
    for published, name in names.items():
        gradient = theirs[name]
        assert gradient is not None and bool(gradient.any()), name
        assert_same(mine[published], gradient, name)


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@each_family
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    family: str, dtype: str, index: int, dropout: float
) -> None:
    composed, bound = pair(family, dtype=DTYPES[dtype], dropout=dropout)
    _compare_losses(composed, bound, cases.whole_batches()[index])


# --- networks read from files -------------------------------------------------------


def _distilled_sampler() -> InterpolatingAncestralSampler:
    """The few-step setting of ``duo-distilled``."""
    return InterpolatingAncestralSampler(
        LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="greedy"
    )


@pytest.mark.parametrize("name", list(udlm_duo.PUBLISHED))
def test_a_network_read_from_a_file_gives_the_composed_results(
    tmp_path: Path, name: str
) -> None:
    """The three published layouts, ``duo-distilled`` with its own sampling
    setting, the others with their preset's at 8 steps."""
    family = "udlm" if name == "udlm-lm1b" else "duo"
    _, today = udlm_duo.write(tmp_path, name)
    network: Any = udlm_duo.CLASSES[name].from_pretrained(tmp_path)
    vocab_size = network.config.vocab_size
    assert vocab_size == udlm_duo.VOCAB[name]
    bound = METHODS[family](vocab_size=vocab_size).bind(network)
    composed = DiffusionLanguageModel(COMPOSED[family](network=today.config))
    composed.network.load_state_dict(today.state_dict(), strict=True)
    _assert_same_components(bound, composed)
    clean = cases.tokens(2, 12, seed=36) % vocab_size
    state = DiffusionState(x=clean, t=torch.tensor([0.3, 0.6]))
    with torch.no_grad():
        assert_same_prediction(
            *on_copies(state, bound.eval().predict, composed.eval().predict)
        )

    def sampler() -> InterpolatingAncestralSampler:
        if name == "duo-distilled":
            return _distilled_sampler()
        label = "stop" if family == "udlm" else "denoise"
        return cases.interpolating_samplers(SAMPLING_DTYPES[family])[label]

    options = {"batch_size": 2, "seq_len": 12}
    actual = _sample(sampler(), bound, "loop", **options)
    _assert_same_samples(actual, _sample(sampler(), composed, "loop", **options))
    assert len(actual[2]) == (8 if name == "udlm-lm1b" else 9)
    _compare_losses(composed, bound, {"input_ids": clean})


# --- gradient checkpointing: refused ----------------------------------------------


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
@each_family
def test_enabling_gradient_checkpointing_is_refused(
    family: str, enable: Callable[[PreTrainedModel], None]
) -> None:
    """In transformers' default mode, with ``use_reentrant=False`` given, and
    by the older name (in the default mode). Nothing is enabled, and the loss
    and the gradients afterwards are those of the composed model, which
    refuses it too."""
    composed, bound = pair(family)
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
    _compare_losses(composed, bound, cases.whole_batches()[0])


@each_family
def test_a_configuration_asking_for_gradient_checkpointing_is_refused(
    family: str,
) -> None:
    """As a field that the network does not implement, when the configuration
    is built with it and when a network is built from one changed since."""
    config_class, model_class = CLASSES[family]
    refusal = r"fields the port does not know: \['gradient_checkpointing'\]"
    with pytest.raises(ValueError, match=refusal):
        config_class(**files.SIZES, gradient_checkpointing=True)
    config = config_class(**files.SIZES)
    config.gradient_checkpointing = True
    with pytest.raises(ValueError, match=refusal):
        model_class(config)


# --- the sampler ------------------------------------------------------------------

LAST_STEPS = ["to_zero", "stop", "denoise", "greedy"]
CALLS = {"to_zero": 8, "stop": 8, "denoise": 9, "greedy": 9}


@pytest.mark.parametrize("sampling_dtype", [None, "float64"])
@pytest.mark.parametrize(
    ("label", "form"),
    [
        *((label, "loop") for label in LAST_STEPS),
        # "greedy" has no step form.
        *((label, "step") for label in LAST_STEPS if label != "greedy"),
    ],
)
@each_family
def test_the_sampler_gives_the_composed_models_samples(
    family: str, label: str, form: str, sampling_dtype: str | None
) -> None:
    composed, bound = pair(family, seed=10)
    samplers = [cases.interpolating_samplers(sampling_dtype) for _ in range(2)]
    assert list(samplers[0]) == LAST_STEPS
    options = {"batch_size": 2, "seq_len": 14}
    actual = _sample(samplers[0][label], bound, form, **options)
    expected = _sample(samplers[1][label], composed, form, **options)
    _assert_same_samples(actual, expected)
    assert len(actual[2]) == CALLS[label]


@each_family
def test_the_greedy_step_form_and_a_prompt_are_refused_as_composed(
    family: str,
) -> None:
    sampler = _distilled_sampler()
    calls: list[tuple[type[Exception], str, Callable[[Any], object]]] = [
        (ValueError, "'greedy' has no step form", sampler.scheduler),
        (
            IncompatibleComponentsError,
            "keeps a prompt fixed under absorbing diffusion only",
            lambda model: sampler.sample(
                model, prompt_ids=cases.tokens(2, 3, seed=37), seq_len=14
            ),
        ),
    ]
    for error, reason, call in calls:
        messages = set()
        for model in pair(family):
            with pytest.raises(error, match=reason) as refused:
                call(model)
            messages.add(str(refused.value))
        assert len(messages) == 1


@each_family
def test_the_preset_sampler_gives_the_composed_models_samples(family: str) -> None:
    """The composed model samples with the sampler that its preset stored,
    rebuilt from its configuration, and not with the plain preset's."""
    composed, bound = pair(family, seed=10)
    stored = composed.config.sampler
    assert stored is not None
    theirs = from_config(stored, kind=Sampler)
    assert isinstance(theirs, Sampler)
    options = {"batch_size": 2, "seq_len": 8}
    actual = _sample(PRESET_SAMPLERS[family](), bound, "loop", **options)
    _assert_same_samples(actual, _sample(theirs, composed, "loop", **options))
    assert len(actual[2]) == {"udlm": 128, "duo": 1025}[family]
    # The last call: at the last but one time of the grid, or at its end.
    last = {"udlm": 1 - 127 / 128 * (1 - 1e-5), "duo": 1e-5}[family]
    expected = torch.full((2,), -math.log1p(-(1 - 1e-3) * last)).double()
    torch.testing.assert_close(actual[2][-1].double(), expected, rtol=1e-3, atol=0)


def test_the_distilled_preset_ends_with_the_argmax_of_a_ninth_call() -> None:
    """Eight steps over even times from 1 to ``1e-5`` in float64, then the
    token with the largest logit at every position of one more call there.
    The other presets end otherwise."""
    sampler = duo_distilled_sampler()
    assert to_config(sampler) == to_config(_distilled_sampler())
    assert to_config(sampler) != to_config(duo_sampler())
    _, bound = pair("duo", seed=10)
    logits: list[Tensor] = []
    handle = bound.network.register_forward_hook(
        lambda _module, _args, output: logits.append(output.logits)
    )
    try:
        output, _, calls = _sample(sampler, bound, "loop", batch_size=2, seq_len=8)
    finally:
        handle.remove()
    assert output.nfe == len(calls) == len(logits) == 9
    assert torch.equal(output.tokens, logits[-1].argmax(-1))
    times = 1 - torch.arange(9, dtype=torch.float64) / 8 * (1 - 1e-5)
    noise = -torch.log1p(-(1 - 1e-3) * times)
    expected = noise[:, None].expand(9, 2)
    torch.testing.assert_close(calls.double(), expected, rtol=1e-3, atol=0)


@pytest.mark.parametrize(("family", "length"), [("udlm", 128), ("duo", 1024)])
def test_the_canvas_is_bounded_by_the_published_context(
    family: str, length: int
) -> None:
    """``model_length`` is read as ``max_position_embeddings``, the length
    samplers bound their canvas by. The composed presets' network states
    none; given the same bound, the composed model refuses with the same
    message."""
    composed, bound = pair(family)
    assert bound.config.max_position_embeddings == length
    assert not hasattr(composed.network.config, "max_position_embeddings")
    composed.network.config.max_position_embeddings = length
    messages = set()
    for model in (composed, bound):
        with pytest.raises(
            ValueError, match=f"seq_len {length + 1} is above the {length}"
        ) as refused:
            PRESET_SAMPLERS[family]().sample(model, batch_size=1, seq_len=length + 1)
        messages.add(str(refused.value))
    assert len(messages) == 1


# --- the likelihood bounds --------------------------------------------------------


def _score_entropy(model: Any, generator: torch.Generator) -> Any:
    return score_entropy_nelbo(
        model,
        cases.tokens(2, 10, seed=66),
        num_time_samples=3,
        num_replicates=2,
        generator=generator,
    )


def _discrete_time(steps: int | None) -> Callable[[Any, torch.Generator], Any]:
    return lambda model, generator: discrete_time_nelbo(
        model,
        cases.tokens(2, 10, seed=66),
        sampler=cases.bound_sampler(),
        num_step_samples=steps,
        num_replicates=2,
        generator=generator,
    )


@pytest.mark.parametrize(
    "estimate",
    [
        pytest.param(_score_entropy, id="score_entropy"),
        pytest.param(_discrete_time(None), id="discrete_time_every_step"),
        pytest.param(_discrete_time(3), id="discrete_time_sampled_steps"),
    ],
)
@each_family
def test_the_likelihood_bound_is_the_composed_models(
    family: str, estimate: Callable[[Any, torch.Generator], Any]
) -> None:
    results = []
    for model in pair(family, seed=10):
        generator = record.seeded(67)
        results.append((estimate(model, generator), generator.get_state()))
    (expected, expected_state), (actual, actual_state) = results
    assert_same_bounds(actual, expected)
    assert torch.equal(actual_state, expected_state)


# --- the baseline recorded at the pinned commit -----------------------------------

# The seeds of record.udlm, record.duo and their _sampler and _bound.
MODEL_SEEDS = {"udlm": (26, 27), "duo": (28, 29)}
INPUT_SEEDS = {"udlm": 340, "duo": 360}


def _baseline_bound(family: str, seed: int) -> Any:
    """The weights of ``cases.udlm(seed)`` or ``cases.duo(seed)`` in the bound
    plain network."""
    composed = {"udlm": cases.udlm, "duo": cases.duo}[family](seed)
    method = METHODS[family](vocab_size=cases.VOCAB)
    return method.bind(plain_network(composed, family))


def _add_plain_training(outputs: record.Outputs, bound: BoundMethod, seed: int) -> None:
    """``record.add_training`` with the bound object; the gradients are named
    as the composed model's (``network.`` and the name of ``DDiTModel``)."""
    names = _published_names(DDiTModel(cases.noise_network()))
    bound.train()
    for index, batch in enumerate(cases.whole_batches()):
        bound.zero_grad(set_to_none=True)
        output = bound(**batch, generator=record.seeded(seed + index))
        outputs.add(
            f"train/{index}/output", {"loss": output.loss, "metrics": output.metrics}
        )
        output.loss.backward()
        gradients = {name: p.grad for name, p in bound.network.named_parameters()}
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
@each_family
def test_the_bound_predictions_losses_and_gradients_match_the_baseline(
    family: str,
) -> None:
    # The procedure of record.udlm and record.duo.
    seed, first = MODEL_SEEDS[family][0], INPUT_SEEDS[family]
    with record.one_thread():
        outputs = record.Outputs()
        state = cases.uniform_state(cases.tokens(2, 12, seed=first), seed=first + 1)
        padded = cases.with_right_padding(
            cases.uniform_state(cases.tokens(2, 12, seed=first + 2), seed=first + 3),
            [3, 0],
        )
        record.add_discrete_predictions(
            outputs, lambda: _baseline_bound(family, seed), state, padded
        )
        _add_plain_training(outputs, _baseline_bound(family, seed), seed=first + 4)
    _compare_with_baseline(family, record.finish(outputs))


@pytest.mark.recorded_environment
@each_family
def test_the_bound_samples_match_the_baseline(family: str) -> None:
    # The procedures of record.udlm_sampler and record.duo_sampler.
    samplers: dict[str, Any] = dict(
        cases.interpolating_samplers(SAMPLING_DTYPES[family])
    )
    with record.one_thread():
        outputs = record.Outputs()
        bound = _baseline_bound(family, MODEL_SEEDS[family][1])
        seed = INPUT_SEEDS[family] + 6
        record.add_samples(outputs, bound, samplers, seq_len=12, seed=seed)
    _compare_with_baseline(f"{family}_sampler", record.finish(outputs))


@pytest.mark.recorded_environment
@each_family
def test_the_bound_likelihoods_match_the_baseline(family: str) -> None:
    # The procedures of record.udlm_bound and record.duo_bound.
    first = INPUT_SEEDS[family]
    with record.one_thread():
        outputs = record.Outputs()
        bound = _baseline_bound(family, MODEL_SEEDS[family][1])
        record.add_score_entropy_bound(outputs, bound, context=False, seed=first + 10)
        record.add_discrete_time_bound(outputs, bound, context=False, seed=first + 13)
    _compare_with_baseline(f"{family}_bound", record.finish(outputs))
