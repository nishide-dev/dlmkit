"""ELF's method and sampler (``elf_method``, ``elf_sampler``) bound to the plain
``ELF`` reproduce the composed model of ``elf_config``, against three
references:

- the composed model in the same process with a copy of its weights, bit for
  bit (equal dtype, shape and bit patterns, and no NaN): the predictions of
  both modes, the encoded tokens and the logits of the unembedding, in float64,
  float32 and bfloat16; the loss, the metrics and the gradients with the
  preset's objective and with others (no self-conditioning, every row
  self-conditioned, every row decoded, the padding masked in the network); the
  tokens, the final state, the number of calls and the generator afterwards of
  ``ELFSampler``, in the loop and the step forms. In the loss and in sampling,
  every input of every call of the network and of the encoder is compared, and
  whether the call recorded gradients. The two models share the prediction,
  the loss and the network's computation, so a regression of that shared code
  does not show here;
- the baseline recorded at the pinned commit (``tests/plain/baseline``), cases
  ``elf`` and ``elf_sampler``, bit for bit, compared only where the environment
  is the recorded one (else skipped as not run);
- the golden outputs of the earlier implementation (``tests/golden/tiny/elf``),
  compared by the goldens' own rule: the network's output and the predictions,
  the representation's maps, the losses and metrics of the two recorded
  objectives, and the two recorded samplers. The goldens hold no gradients.

The networks and the T5 encoders are small, with random weights; no published
weights are read, and nothing here is compared with the publisher's code. The
conversion, the save and the frozen encoder are in ``test_elf_loading.py``.
"""

import copy
import dataclasses
import itertools
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, cast

import pytest
import torch
from torch import Tensor

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import elf_method, elf_sampler
from dlmkit.evaluation import (
    discrete_time_nelbo,
    masked_diffusion_nelbo,
    score_entropy_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DiffusionLanguageModel,
    ELFModel,
    ELFRepresentation,
    elf_config,
)
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_modeling import ELF, ELFTokenRepresentation
from dlmkit.objectives import (
    ELFObjective,
    ELFState,
    GaussianX0Objective,
    MDLMObjective,
)
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import (
    ELFSampler,
    InterpolatingAncestralSampler,
    Sampler,
    StepSampler,
)
from dlmkit.schedules import LinearGaussianSchedule, LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.golden import golden
from tests.golden.golden import GoldenCase
from tests.models.test_golden_tiny import (
    OBJECTIVES,
    _collated_labels,
)
from tests.models.test_golden_tiny import (
    _state as golden_state,
)
from tests.plain import elf_layout as layout
from tests.plain.baseline import cases, record
from tests.plain.test_embedding_diffusion_method import (
    DTYPES,
    _enable,
    _enable_by_the_older_name,
    _enable_non_reentrant,
)
from tests.plain.test_embedding_diffusion_method import pair as gaussian_pair
from tests.plain.test_transformer_mdlm import (
    _compare_with_baseline,
    assert_same,
    assert_same_prediction,
)
from tests.support.bits import same_values
from tests.support.copies import on_copies
from tests.support.golden_models import golden_model
from tests.support.golden_samplers import SAMPLERS, run

pytestmark = pytest.mark.filterwarnings("error")

WIDTH = 16
"""The width of the states of every small model here."""

PUBLISHED_OBJECTIVE: dict[str, Any] = {
    "decode_probability": 0.2,
    "self_condition_probability": 0.5,
    "min_time": 0.05,
    "time_mean": 1.5,
    "time_std": 0.8,
    "guidance_low": 0.5,
    "guidance_high": 5.0,
    "decode_signal_mean": 0.8,
    "decode_signal_std": 0.8,
    "decode_noise_scale": 5.0,
    "mask_padding_in_denoiser": False,
}
"""The arguments of the preset's objective, every one written out."""

VARIANTS: dict[str, dict[str, Any]] = {
    "preset": {},
    "never_self_conditioned": {"self_condition_probability": 0.0},
    "always_self_conditioned": {
        "decode_probability": 0.0,
        "self_condition_probability": 1.0,
    },
    "decoded": {"decode_probability": 1.0},
    "padding_masked": {"mask_padding_in_denoiser": True},
}
"""The objectives compared: what each changes of the preset's."""


# --- the pair: the composed model and the bound plain model ---------------------------


def composed_name(name: str) -> str:
    """The composed model's name of a tensor of :class:`ELF`."""
    if name.startswith("encoder."):
        return f"representation.{name}"
    return layout.todays_name(layout.KERNELS.get(name, name))


def plain_config(composed: DiffusionLanguageModel) -> ELFConfig:
    network, representation = composed.config.network, composed.config.representation
    assert network is not None and representation is not None
    sizes = ("hidden_size", "num_layers", "num_heads")
    given = {
        **{name: getattr(network, name) for name in sizes},
        "max_position_embeddings": network.max_position_embeddings,
        "bottleneck_dim": network.bottleneck_dim,
        "vocab_size": representation.vocab_size,
        "latent_mean": representation.latent_mean,
        "latent_std": representation.latent_std,
        "encoder": representation.encoder.to_dict(),
        "encoder_source": representation.encoder_source,
        "allow_random_encoder": representation.allow_random_encoder,
    }
    return ELFConfig(**given)


def plain_of(composed: DiffusionLanguageModel) -> ELF:
    """The plain model with a copy of the composed model's weights, in its
    dtype and mode."""
    model = ELF(plain_config(composed)).to(next(composed.parameters()).dtype)
    weights = composed.state_dict()
    names = {name: composed_name(name) for name in model.state_dict()}
    assert sorted(names.values()) == sorted(weights)
    model.load_state_dict({n: weights[theirs].clone() for n, theirs in names.items()})
    return model.train(composed.training)


def method_of(variant: str = "preset") -> DiffusionMethod:
    """The preset, with the variant's objective in place of its own."""
    changes = VARIANTS[variant]
    if not changes:
        return elf_method()
    return elf_method(objective=ELFObjective(**{**PUBLISHED_OBJECTIVE, **changes}))


def pair(
    variant: str = "preset", seed: int = 40, dtype: str = "float32"
) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The baseline's composed model, and the plain model with a copy of its
    weights bound to the preset. The composed side has the objective of
    ``elf_config``, or another instance of the variant's."""
    changes = VARIANTS[variant]
    objective = ELFObjective(**{**PUBLISHED_OBJECTIVE, **changes}) if changes else None
    composed = cases.elf(seed, objective).to(DTYPES[dtype])
    return composed, method_of(variant).bind(plain_of(composed))


class Call(NamedTuple):
    """One call of the network or of the encoder: its inputs, whether
    gradients were recorded, and its output."""

    module: str
    inputs: dict[str, Any]
    with_gradient: bool
    output: Tensor


def recorded(model: Any, run: Callable[[], Any]) -> tuple[Any, list[Call]]:
    """The result of ``run``, and the calls that it made of the network and of
    the T5 encoder inside ``model`` (composed or bound), in order."""
    network = model.network
    if isinstance(network, ELF):
        encoder = network.encoder
    else:
        assert type(network) is ELFModel
        encoder = model.representation.encoder
    calls: list[Call] = []

    def hook(name: str) -> Callable[..., None]:
        def keep(_module: Any, args: tuple[Any, ...], given: Any, output: Any) -> None:
            assert args == ()
            inputs = {
                key: value.detach().clone() if isinstance(value, Tensor) else value
                for key, value in given.items()
            }
            result = output.logits if name == "network" else output[0]
            calls.append(
                Call(name, inputs, torch.is_grad_enabled(), result.detach().clone())
            )

        return keep

    handles = [
        network.register_forward_hook(hook("network"), with_kwargs=True),
        encoder.register_forward_hook(hook("encoder"), with_kwargs=True),
    ]
    try:
        return run(), calls
    finally:
        for handle in handles:
            handle.remove()


NETWORK_INPUTS = {"latents", "timestep", "decode", "self_condition", "guidance_scale"}


def assert_same_calls(mine: list[Call], theirs: list[Call]) -> None:
    """The same calls with the same inputs, output and gradient mode."""
    assert [call.module for call in mine] == [call.module for call in theirs]
    for index, (call, expected) in enumerate(zip(mine, theirs, strict=True)):
        assert call.with_gradient == expected.with_gradient, index
        assert call.inputs.keys() == expected.inputs.keys(), index
        if call.module == "network":
            for name in NETWORK_INPUTS:
                assert isinstance(expected.inputs[name], Tensor), name
        for name, value in expected.inputs.items():
            what = f"{name} of call {index}"
            if isinstance(value, Tensor):
                assert_same(call.inputs[name], value, what)
            else:
                assert call.inputs[name] is value, what
        assert_same(call.output, expected.output, f"output of call {index}")


# --- the components -------------------------------------------------------------------


def _assert_same_components(method: Any, config: Any) -> None:
    for part in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, part)) == getattr(config, part), part
    assert method.time_input == config.time_input


def test_the_preset_is_the_composed_one_and_has_these_values() -> None:
    """At the composed preset's full-size defaults (a configuration only)."""
    composed = elf_config()
    method, sampler = elf_method(), elf_sampler()
    _assert_same_components(method, composed)
    assert type(sampler) is ELFSampler
    assert to_config(sampler) == composed.sampler
    # The values themselves, so that one change to both presets still fails.
    assert to_config(method.process) == {
        "type": "gaussian",
        "schedule": {"type": "linear_gaussian", "noise_scale": 2.0},
    }
    assert to_config(method.parameterization) == {"type": "x0"}
    assert to_config(method.objective) == {"type": "elf", **PUBLISHED_OBJECTIVE}
    assert method.time_input == "t"
    assert to_config(sampler) == {
        "type": "elf",
        "num_steps": 32,
        "gamma": 1.5,
        "guidance_scale": 3.0,
    }


def test_the_values_are_those_of_the_published_settings() -> None:
    """The fields of the publisher's ``config.yml`` that describe the method (the
    conversion requires them, and the model does not record them). ELF's time
    runs from noise to data, so its location changes sign. The file states
    neither the range of the guidance scale nor the padding mask."""
    settings, method = layout.PUBLISHED, elf_method()
    objective = cast(ELFObjective, method.objective)
    schedule = cast(LinearGaussianSchedule, cast(Any, method.process).schedule)
    assert schedule.noise_scale == settings["denoiser_noise_scale"]
    assert objective.time_mean == -settings["denoiser_p_mean"]
    for name, field in {
        "time_std": "denoiser_p_std",
        "min_time": "t_eps",
        "decode_probability": "decoder_prob",
        "decode_noise_scale": "decoder_noise_scale",
        "decode_signal_mean": "decoder_p_mean",
        "decode_signal_std": "decoder_p_std",
        "self_condition_probability": "self_cond_prob",
    }.items():
        assert getattr(objective, name) == settings[field], name


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_bound_model_has_the_composed_models_components(variant: str) -> None:
    composed, bound = pair(variant)
    _assert_same_components(bound, composed.config)
    for part in ("process", "parameterization", "objective"):
        assert getattr(bound, part) is not getattr(composed, part)
        assert type(getattr(bound, part)) is type(getattr(composed, part))
    representation = bound.representation
    assert type(representation) is ELFTokenRepresentation
    assert type(bound.network) is ELF and representation.model is bound.network


def test_each_call_builds_new_components_but_for_a_given_objective() -> None:
    first, second = elf_method(), elf_method()
    for part in ("process", "parameterization", "objective"):
        assert getattr(first, part) is not getattr(second, part)
    objective = ELFObjective(guidance_high=2.0)
    given = elf_method(objective=objective)
    again = elf_method(objective=objective)
    assert given.objective is objective and again.objective is objective
    for part in ("process", "parameterization"):
        components = [getattr(m, part) for m in (first, second, given, again)]
        assert len({id(component) for component in components}) == 4, part
        assert to_config(components[2]) == to_config(components[0]), part


# --- what bind and the construction refuse --------------------------------------------


class _WithoutSelfConditioning(ELF):
    capabilities = ()


class _WithAnotherState(ELF):
    state_type = DiffusionState


class _EncodingWithoutMask(torch.nn.Module):
    embedding_dim = WIDTH
    vocab_size = cases.VOCAB

    def encode(self, input_ids: Tensor) -> Tensor:
        raise NotImplementedError

    def unembed_logits(self, y: Tensor) -> Tensor:
        raise NotImplementedError

    def unembed(self, y: Tensor) -> Tensor:
        raise NotImplementedError


class _WithoutTheMask(ELF):
    @property
    def token_representation(self) -> Any:
        return _EncodingWithoutMask()


@pytest.mark.parametrize(
    ("network", "message"),
    [
        pytest.param(
            _WithoutSelfConditioning,
            "ELFObjective requires a network with self_condition",
            id="self_condition",
        ),
        pytest.param(
            _WithAnotherState,
            "_WithAnotherState reads DiffusionState but ELFObjective builds "
            "ELFState; they must be the same class",
            id="state_type",
        ),
        pytest.param(
            _WithoutTheMask,
            "ELFObjective requires a representation satisfying HasEncodingWithMask, "
            "but _EncodingWithoutMask",
            id="encoding_without_the_mask",
        ),
        pytest.param(
            None,
            "ELFObjective requires a representation satisfying HasUnembedding, but "
            "the model has none",
            id="the_composed_network_alone",
        ),
        pytest.param(
            "embedding",
            "ELFObjective requires a representation satisfying HasUnembedding, but "
            "EmbeddingRepresentation",
            id="another_representation",
        ),
    ],
)
def test_a_model_that_lacks_a_requirement_is_refused(
    network: Any, message: str
) -> None:
    """At ``bind`` and at the loss."""
    composed, _ = pair()
    if network is None:
        model: Any = composed.network
    elif network == "embedding":
        model = gaussian_pair("x0")[1].network
    else:
        model = network(plain_config(composed))
    method = elf_method()
    batch = cases.whole_batches()[0]
    for refuse in (lambda: method.bind(model), lambda: method.loss(model, batch)):
        with pytest.raises(IncompatibleComponentsError) as refused:
            refuse()
        assert str(refused.value).startswith(message)


def test_another_objective_is_checked_at_construction_and_at_bind() -> None:
    """What the process and the parameterization lack is refused when the method
    is built; what the model lacks, by ``bind``."""
    with pytest.raises(
        IncompatibleComponentsError, match=r"^MDLMObjective requires a process"
    ):
        elf_method(objective=MDLMObjective())
    method = elf_method(objective=GaussianX0Objective())
    with pytest.raises(
        IncompatibleComponentsError,
        match=r"^GaussianX0Objective requires a representation satisfying "
        "HasTokenEncoding",
    ):
        method.bind(pair()[1].network)


def test_bind_does_not_compare_the_methods_values_with_a_model() -> None:
    """Another method over the same model binds: the values of the training that
    a model comes from are not recorded in it."""
    _, bound = pair()
    objective = ELFObjective(guidance_low=0.1, guidance_high=9.0, time_mean=-1.5)
    other = elf_method(objective=objective).bind(bound.network)
    loss = other(**cases.whole_batches()[0], generator=record.seeded(1)).loss
    assert bool(loss.isfinite())


# --- predictions ----------------------------------------------------------------------

STATES = ("none", "estimate", "estimate/unguided", "decode", "mixed/padded")


@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("name", STATES)
def test_the_prediction_is_the_composed_models(name: str, dtype: str) -> None:
    """With states of the encoder's dtype, as the objective builds them."""
    composed, bound = pair(dtype=dtype)
    states = cases.elf_states(3, 10, WIDTH, seed=70)
    assert set(states) == set(STATES)
    state = states[name]
    state.x = state.x.to(DTYPES[dtype])
    state.self_condition = state.self_condition.to(DTYPES[dtype])
    theirs_representation = composed.representation
    assert isinstance(theirs_representation, ELFRepresentation)
    with torch.no_grad():
        (actual, mine), (expected, theirs) = on_copies(
            state,
            lambda own: recorded(bound, lambda: bound.eval().predict(own)),
            lambda own: recorded(composed, lambda: composed.eval().predict(own)),
        )
        assert_same_prediction(actual, expected)
        assert actual.x0 is not None and bool(actual.x0.std() > 0)
        representation = cast(ELFTokenRepresentation, bound.representation)
        logits = representation.unembed_logits(actual.x0)
        assert expected.x0 is not None
        assert_same(logits, theirs_representation.unembed_logits(expected.x0), "logits")
        assert bool(logits.std() > 0)
    assert_same_calls(mine, theirs)
    assert [call.module for call in mine] == ["network"]
    assert {p.dtype for p in bound.network.parameters()} == {DTYPES[dtype]}


def _encode(model: Any, given: tuple[Tensor, Tensor | None]) -> Tensor:
    return model.representation.encode(*given)


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_the_encoded_tokens_are_the_composed_models(dtype: str) -> None:
    composed, bound = pair(dtype=dtype)
    batch = cases.whole_batches()[0]
    ids, mask = batch["input_ids"], batch["attention_mask"].bool()
    assert not bool(mask.all())
    encoded = []
    for given in (None, mask):
        mine, theirs = on_copies(
            (ids, given),
            lambda own: recorded(bound, lambda: _encode(bound, own)),
            lambda own: recorded(composed, lambda: _encode(composed, own)),
        )
        assert_same(mine[0], theirs[0], "encoded")
        assert mine[0].dtype == DTYPES[dtype] and not mine[0].requires_grad
        assert_same_calls(mine[1], theirs[1])
        assert [call.module for call in mine[1]] == ["encoder"]
        encoded.append(mine[0])
    assert not torch.equal(encoded[0][mask], encoded[1][mask])


CHANGES: dict[str, Callable[[ELFState], Any]] = {
    "x": lambda state: state.x + 0.5,
    "t": lambda state: state.t * 0.5,
    "decode": lambda state: ~state.decode,
    "self_condition": lambda state: torch.zeros_like(state.self_condition),
    "guidance_scale": lambda state: state.guidance_scale / 3,
    "attention_mask": lambda state: torch.arange(10).expand(3, 10) < 7,
}


@pytest.mark.parametrize("field", list(CHANGES))
def test_the_prediction_reads_each_input_of_the_state(field: str) -> None:
    """Changing one field alone changes the prediction of every row, at the
    positions that stay valid."""
    _, bound = pair()
    state = cases.elf_states(3, 10, WIDTH, seed=70)["estimate"]
    changed = dataclasses.replace(state, **{field: CHANGES[field](state)})
    for name in CHANGES:
        same = same_values(getattr(changed, name), getattr(state, name))
        assert same == (name != field), name
    with torch.no_grad():
        (first,) = on_copies(state, lambda own: bound.eval().predict(own).x0)
        (second,) = on_copies(changed, lambda own: bound.predict(own).x0)
    assert first is not None and second is not None
    assert bool((first != second)[:, :7].flatten(1).any(dim=1).all())


# --- the loss, the metrics and the gradients ------------------------------------------

ROW_SEEDS = (4, 5)
"""The generator's seeds of the two batches: with the preset's probabilities,
each batch has a decoded row, a self-conditioned row and a denoised row without
self-conditioning (asserted below)."""


def _train(model: Any, batch: Any, seed: int) -> tuple[Any, Tensor, list[Call]]:
    """The training output with its gradients computed, the generator
    afterwards and the calls."""
    model.train()
    generator = record.seeded(seed)
    ((output, calls),) = on_copies(
        batch,
        lambda own: recorded(model, lambda: model(**own, generator=generator)),
    )
    output.loss.backward()
    return output, generator.get_state(), calls


def _assert_same_gradients(model: Any, composed: Any) -> dict[str, Tensor]:
    """Every parameter's gradient under the mapped names: none for the
    encoder's, which are frozen on both sides, and one for every other.
    Returns the gradients."""
    theirs = dict(composed.named_parameters())
    mine = dict(model.named_parameters())
    assert sorted(map(composed_name, mine)) == sorted(theirs)
    found = {}
    for name, parameter in mine.items():
        reference = theirs[composed_name(name)]
        trained = not name.startswith("encoder.")
        assert parameter.requires_grad == reference.requires_grad == trained, name
        if not trained:
            assert parameter.grad is None and reference.grad is None, name
            continue
        assert reference.grad is not None, name
        assert_same(parameter.grad, reference.grad, f"the gradient of {name}")
        found[name] = reference.grad
    assert len(found) == len(layout.SMALL)
    return found


DENOISING_HEAD = ("final_layer.linear.weight", "final_layer.linear.bias")
DECODING_HEAD = (
    "decode_proj.weight",
    "proj_bias",
    "unembedding.weight",
    "unembed_bias",
)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_loss_metrics_and_gradients_are_the_composed_models(
    variant: str, dtype: str, index: int
) -> None:
    """On two padded batches. The encoder runs once, without gradients; the
    network runs twice without gradients on the self-conditioned rows, if any,
    and once with gradients on the whole batch."""
    composed, bound = pair(variant, dtype=dtype)
    batch = cases.whole_batches()[index]
    assert not bool(batch["attention_mask"].all())
    expected, their_state, theirs = _train(composed, batch, ROW_SEEDS[index])
    actual, my_state, mine = _train(bound, batch, ROW_SEEDS[index])
    assert torch.equal(my_state, their_state)
    assert_same(actual.loss, expected.loss, "loss")
    assert set(expected.metrics) == {"velocity_mse", "decode_ce"}
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    gradients = _assert_same_gradients(bound.network, composed)
    assert_same_calls(mine, theirs)

    modules = [call.module for call in mine]
    modes = [call.with_gradient for call in mine]
    if variant in ("never_self_conditioned", "decoded"):
        assert modules == ["encoder", "network"] and modes == [False, True]
    else:
        assert modules == ["encoder"] + 3 * ["network"]
        assert modes == [False, False, False, True]
    # Which branches the batch had, by the heads that learned from it.
    denoised = variant != "decoded"
    decoded = variant != "always_self_conditioned"
    for heads, present in ((DENOISING_HEAD, denoised), (DECODING_HEAD, decoded)):
        for name in heads:
            assert bool(gradients[name].any()) == present, name
    assert bool(actual.metrics["velocity_mse"] > 0) == denoised
    assert bool(actual.metrics["decode_ce"] > 0) == decoded


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("variant", ["preset", "padding_masked"])
def test_each_pass_reads_what_the_pass_before_gave(variant: str, index: int) -> None:
    """In a batch with rows of the three kinds: the first pass takes the
    self-conditioned rows with zeros, the second the same states with the first
    one's output, and the training pass takes every row, with the first one's
    output at the same rows and zeros at the others; the decoded rows are at
    time 0. The padding mask reaches the encoder, and the network only when the
    objective masks the padding there."""
    _, bound = pair(variant)
    batch = cases.whole_batches()[index]
    _, _, (encoder, first, second, last) = _train(bound, batch, ROW_SEEDS[index])
    mask = batch["attention_mask"].bool()
    assert torch.equal(encoder.inputs["attention_mask"], mask.long())
    decode, given = last.inputs["decode"], last.inputs["self_condition"]
    chosen = given.flatten(1).any(dim=1)
    plain = ~chosen & ~decode
    assert bool(decode.any()) and bool(chosen.any()) and bool(plain.any())
    assert not bool((decode & chosen).any())

    assert not bool(first.inputs["self_condition"].any())
    assert_same(second.inputs["self_condition"], first.output, "the second estimate")
    assert_same(given[chosen], first.output, "the training pass's estimate")
    for name in ("latents", "timestep", "guidance_scale", "decode"):
        rows = last.inputs[name][chosen]
        assert_same(first.inputs[name], rows, name)
        assert_same(second.inputs[name], rows, name)
    time, scale = last.inputs["timestep"], last.inputs["guidance_scale"]
    assert not bool(time[decode].any()) and bool((time[~decode] > 0).all())
    assert bool(((scale >= 0.5) & (scale <= 5.0)).all()) and len(scale.unique()) > 1
    for call, rows in ((first, chosen), (second, chosen), (last, slice(None))):
        seen = call.inputs.get("attention_mask")
        if variant == "preset":
            assert seen is None
        else:
            assert seen is not None and torch.equal(seen.bool(), mask[rows])


def test_the_method_and_the_bound_model_give_one_loss() -> None:
    _, bound = pair()
    batch = cases.whole_batches()[0]
    direct, through = on_copies(
        batch,
        lambda own: bound(**own, generator=record.seeded(3)),
        lambda own: bound.method.loss(bound.network, own, record.seeded(3)),
    )
    assert_same(through.loss, direct.loss, "loss")


# --- the sampler ----------------------------------------------------------------------


def _short(**options: Any) -> ELFSampler:
    """The preset's sampler at the baseline's 4 steps, with ``options`` in place
    of its own."""
    preset = elf_sampler()
    settings = {name: getattr(preset, name) for name in ("gamma", "guidance_scale")}
    return ELFSampler(4, **{**settings, **options})


SHORT_SAMPLERS: dict[str, Callable[[], ELFSampler]] = {
    "guided": _short,
    "unguided": lambda: _short(guidance_scale=1.0),
    "deterministic": lambda: _short(gamma=0.0),
}


def test_the_short_samplers_are_the_baselines() -> None:
    recorded_samplers = cases.elf_samplers()
    assert recorded_samplers.keys() == SHORT_SAMPLERS.keys()
    for name, sampler in recorded_samplers.items():
        assert to_config(SHORT_SAMPLERS[name]()) == to_config(sampler), name


def _sample(sampler: Sampler, model: Any, form: str) -> tuple[Any, Tensor, list[Call]]:
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(model)).sample
    generator = record.seeded(71)
    output, calls = recorded(
        model, lambda: sample(model, batch_size=2, seq_len=10, generator=generator)
    )
    return output, generator.get_state(), calls


def _spread_the_tokens(composed: DiffusionLanguageModel, sampler: Sampler) -> None:
    """Set the bias of the unembedding so that it cancels the mean of the
    sampler's final states. The random weights give states that differ little
    between positions, so without this every position gets one token, and
    comparing the tokens would show little."""
    final = _sample(sampler, composed, "loop")[0].final_state
    unembedding = cast(ELFRepresentation, composed.representation).unembedding
    with torch.no_grad():
        unembedding.bias.copy_(-(unembedding.weight @ final.mean((0, 1))))


def _assert_same_samples(
    sampler: ELFSampler, reference: Sampler, bound: BoundMethod, composed: Any
) -> None:
    """In the loop and the step forms, which also give the same tokens."""
    assert sampler is not reference
    tokens = []
    for form in ("loop", "step"):
        mine, my_state, my_calls = _sample(sampler, bound, form)
        theirs, their_state, their_calls = _sample(reference, composed, form)
        assert mine.keys() == theirs.keys()
        assert_same(mine.tokens, theirs.tokens, "tokens")
        assert len(mine.tokens.unique()) > 3
        assert theirs.final_state is not None and bool(theirs.final_state.std() > 0)
        assert_same(mine.final_state, theirs.final_state, "final state")
        assert torch.equal(my_state, their_state)
        assert_same_calls(my_calls, their_calls)
        assert len(my_calls) == mine.nfe == theirs.nfe == sampler.num_steps + 1
        tokens.append(mine.tokens)
    assert_same(*tokens, "tokens of the two forms")


@pytest.mark.parametrize("name", ["stored", *SHORT_SAMPLERS])
def test_the_sampler_gives_the_composed_models_samples(name: str) -> None:
    """``stored`` is ``elf_sampler()`` as it is, on the composed side the sampler
    rebuilt from the composed model's own configuration; the others are the
    baseline's, built there without the preset."""
    composed = cases.elf(41)
    if name == "stored":
        assert composed.config.sampler is not None
        sampler = elf_sampler()
        assert sampler.num_steps == 32
        reference = cast(Sampler, from_config(composed.config.sampler, kind=Sampler))
    else:
        sampler, reference = SHORT_SAMPLERS[name](), cases.elf_samplers()[name]
    _spread_the_tokens(composed, reference)
    bound = elf_method().bind(plain_of(composed))
    _assert_same_samples(sampler, reference, bound, composed)


def test_the_guidance_scale_is_an_input_of_every_call() -> None:
    """ELF makes no second, unconditional call: each of the steps and the
    decoding call takes the scale as an input, and the scale changes the
    result. Each step reads the output of the one before as its
    self-conditioning input; the first step and the decoding call read zeros."""
    _, bound = pair(seed=41)
    finals = []
    for scale, sampler in ((3.0, _short()), (1.0, _short(guidance_scale=1.0))):
        output, _, calls = _sample(sampler, bound, "loop")
        finals.append(output.final_state)
        assert [call.module for call in calls] == 5 * ["network"]
        assert not any(call.with_gradient for call in calls)
        for call in calls:
            expected = torch.full((2,), scale, dtype=torch.float32)
            assert_same(call.inputs["guidance_scale"], expected, "scale")
        *steps, last = calls
        assert not bool(steps[0].inputs["self_condition"].any())
        for before, step in itertools.pairwise(steps):
            assert_same(step.inputs["self_condition"], before.output, "estimate")
        assert not any(bool(step.inputs["decode"].any()) for step in steps)
        assert bool(last.inputs["decode"].all())
        assert not bool(last.inputs["timestep"].any())
        assert not bool(last.inputs["self_condition"].any())
        assert_same(output.final_state, last.output, "final state")
    assert not torch.equal(*finals)


def test_sampling_restores_the_modes() -> None:
    """The network's training mode, and the evaluation mode of the frozen
    encoder, which the bound model reaches through the network."""
    _, bound = pair(seed=41)
    network = cast(ELF, bound.network)
    bound.train()
    before = {name: module.training for name, module in bound.named_modules()}
    assert network.blocks.training and not network.encoder.training
    _sample(_short(), bound, "loop")
    assert {n: module.training for n, module in bound.named_modules()} == before


# --- no vocabulary is declared --------------------------------------------------------


def _messages(models: tuple[Any, ...], call: Callable[[Any], Any]) -> list[str]:
    """The message with which each model refuses ``call``, before any call of
    the network or the encoder."""
    messages = []
    for model in models:

        def refuse(model: Any = model) -> str:
            with pytest.raises((ValueError, IncompatibleComponentsError)) as refused:
                call(model)
            return f"{type(refused.value).__name__}: {refused.value}"

        message, calls = recorded(model, refuse)
        assert calls == []
        messages.append(message)
    return messages


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param(
            {"prompt_ids": torch.full((2, 3), 5), "seq_len": 10},
            "ELFSampler does not take a prompt",
            id="prompt",
        ),
        pytest.param(
            {"batch_size": 2, "seq_len": 17},
            "seq_len 17 is above the 16 positions the model's network takes",
            id="length",
        ),
    ],
)
def test_the_canvases_refused_are_the_composed_models(
    options: dict[str, Any], message: str, form: str
) -> None:
    """Neither network declares a ``vocab_size``, which the check of a prompt
    would read: a prompt is refused before that. The length bound is read from
    both configurations."""
    composed, bound = pair(seed=41)
    for model in (composed, bound):
        assert not hasattr(model.network, "vocab_size")

    def call(model: Any) -> Any:
        sampler, own = _short(), copy.deepcopy(options)
        if form == "step":
            return StepSampler(sampler.scheduler(model)).sample(model, **own)
        return sampler.sample(model, **own)

    mine, theirs = _messages((bound, composed), call)
    assert mine == theirs
    if form == "step":
        message = message.replace("ELFSampler", "ELFScheduler")
    assert message in mine


BOUNDS: dict[str, Callable[..., Any]] = {
    "masked": lambda model, ids, generator: masked_diffusion_nelbo(
        model, ids, num_time_samples=2, generator=generator
    ),
    "score_entropy": lambda model, ids, generator: score_entropy_nelbo(
        model, ids, num_time_samples=2, generator=generator
    ),
    "discrete_time": lambda model, ids, generator: discrete_time_nelbo(
        model,
        ids,
        sampler=InterpolatingAncestralSampler(
            LinearTimeGrid(4, t_end=0.0), final_step="to_zero"
        ),
        generator=generator,
    ),
}


BOUND_REASONS = {
    "masked": "the masked-diffusion likelihood bound needs an absorbing (masked) "
    "process: GaussianDiffusion lacks HasMaskingSchedule (",
    "score_entropy": "the score-entropy likelihood bound needs the forward marginal "
    "and the prior of the process exactly; it is derived for MaskedDiffusion and "
    "UniformDiffusion (or subclasses keeping their forward process), got "
    "GaussianDiffusion",
    "discrete_time": "the discrete-time likelihood bound needs the forward marginal, "
    "the posterior and the prior of the process exactly; it is derived for "
    "MaskedDiffusion and UniformDiffusion (or subclasses keeping their forward "
    "process), got GaussianDiffusion. ",
}
"""How the refusal of each bound begins: its own name, what it needs of the
process, and the process it got."""


@pytest.mark.parametrize("name", list(BOUNDS))
def test_the_likelihood_bounds_refuse_both_models_alike(name: str) -> None:
    """For the process, before the vocabulary is read."""
    composed, bound = pair()
    ids = cases.tokens(2, 8, seed=5)
    mine, theirs = _messages(
        (bound, composed),
        lambda model: BOUNDS[name](model, ids.clone(), record.seeded(1)),
    )
    assert mine == theirs
    assert mine.startswith(f"IncompatibleComponentsError: {BOUND_REASONS[name]}")


# --- with an encoder that is referenced -----------------------------------------------


@pytest.fixture
def referenced(tmp_path: Path) -> tuple[DiffusionLanguageModel, ELF]:
    """The composed model and the plain one, saved and read back, that read a
    small random T5 encoder from a local directory. The encoder has 64 rows and
    the unembedding 60 tokens, as ELF-B's has fewer than T5-small, and the
    encoder's configuration has dropout."""
    source = tmp_path / "t5"
    layout.save_encoder(source)
    composed = layout.composed(layout.random_tensors(0), source)
    plain_of(composed).save_pretrained(tmp_path / "saved")
    model = ELF.from_pretrained(tmp_path / "saved")
    assert model.encoder_loaded and model.config.encoder_source == str(source)
    assert model.config.encoder.dropout_rate == 0.1
    return composed, model


def test_a_model_read_back_with_its_referenced_encoder(
    referenced: tuple[DiffusionLanguageModel, ELF],
) -> None:
    composed, model = referenced
    bound = elf_method().bind(model)
    ids, mask = layout.tokens()
    batch = {"input_ids": ids, "attention_mask": mask}
    kinds = set()
    for seed in (0, 1, 9, 11):
        composed.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        expected, _, theirs = _train(composed, batch, seed)
        actual, _, mine = _train(bound, batch, seed)
        assert_same(actual.loss, expected.loss, "loss")
        _assert_same_gradients(model, composed)
        assert_same_calls(mine, theirs)
        kinds.add(len(mine))
    assert kinds == {2, 4}  # without and with a self-conditioned row
    assert composed.config.sampler is not None
    reference = cast(Sampler, from_config(composed.config.sampler, kind=Sampler))
    _spread_the_tokens(composed, reference)
    unembedding = cast(ELFRepresentation, composed.representation).unembedding
    with torch.no_grad():
        model.unembed_bias.copy_(unembedding.bias)
    _assert_same_samples(elf_sampler(), reference, bound, composed)


def _output(model: Any, batch: dict[str, Tensor]) -> Any:
    return model(**batch, generator=record.seeded(2))


@pytest.mark.parametrize("variant", ["always_self_conditioned", "decoded"])
def test_a_token_past_the_unembedding_is_treated_as_in_the_composed_model(
    referenced: tuple[DiffusionLanguageModel, ELF], variant: str
) -> None:
    """Token 62 is a row of the encoder and none of the unembedding, and no
    declared vocabulary refuses it: a denoised row takes it, and the decoding
    loss fails on it, in both models."""
    composed, model = referenced
    objective = {**PUBLISHED_OBJECTIVE, **VARIANTS[variant]}
    composed.swap(objective=ELFObjective(**objective))
    bound = method_of(variant).bind(model)
    ids, mask = layout.tokens()
    ids[0, 0] = 62
    batch = {"input_ids": ids, "attention_mask": mask}
    if variant == "always_self_conditioned":
        actual, expected = on_copies(
            batch, partial(_output, bound), partial(_output, composed)
        )
        assert_same(actual.loss, expected.loss, "loss")
        return
    messages = []
    for each in (bound, composed):
        with pytest.raises(IndexError, match="Target 62 is out of bounds") as refused:
            _output(each, copy.deepcopy(batch))
        messages.append(str(refused.value))
    assert messages[0] == messages[1]


# --- gradient checkpointing: refused --------------------------------------------------


@pytest.mark.parametrize(
    "enable", [_enable, _enable_non_reentrant, _enable_by_the_older_name]
)
def test_enabling_gradient_checkpointing_is_refused(
    enable: Callable[[Any], None],
) -> None:
    """Enabling it on the bound model's network enables nothing, in the network
    or in the encoder: the loss, the gradients and the calls of the three
    passes afterwards are the composed model's."""
    composed, bound = pair("always_self_conditioned")
    model = cast(ELF, bound.network)
    with pytest.raises(
        ValueError, match=r"^ELF does not support activation checkpointing"
    ):
        enable(model)
    assert not model.is_activation_checkpointing
    batch = cases.whole_batches()[0]
    expected, _, theirs = _train(composed, batch, ROW_SEEDS[0])
    actual, _, mine = _train(bound, batch, ROW_SEEDS[0])
    assert_same(actual.loss, expected.loss, "loss")
    _assert_same_gradients(model, composed)
    assert_same_calls(mine, theirs)
    assert len(mine) == 4


def test_the_composed_elf_enables_gradient_checkpointing_in_its_encoder() -> None:
    """Unlike the plain model: transformers' T5 encoder has checkpointed layers,
    and the composed model does not refuse them. The network has none."""
    composed, _ = pair()
    composed.activation_checkpointing_enable()
    assert composed.is_activation_checkpointing
    enabled = {
        name.split(".")[0]
        for name, module in composed.named_modules()
        if getattr(module, "gradient_checkpointing", False)
    }
    assert enabled == {"representation"}


# --- the baseline recorded at the pinned commit ---------------------------------------


def _add_training(outputs: record.Outputs, prefix: str, bound: BoundMethod) -> None:
    """``record.add_training`` with the bound object; the gradients go under the
    composed model's names."""
    bound.train()
    for index, batch in enumerate(cases.whole_batches()):
        bound.zero_grad(set_to_none=True)
        output = bound(**batch, generator=record.seeded(452 + index))
        outputs.add(
            f"{prefix}/{index}/output", {"loss": output.loss, "metrics": output.metrics}
        )
        output.loss.backward()
        without = []
        for name, parameter in bound.network.named_parameters():
            theirs = composed_name(name)
            if parameter.grad is None:
                without.append(theirs)
            else:
                outputs.tensors[f"{prefix}/{index}/grad/{theirs}"] = (
                    parameter.grad.clone()
                )
        outputs.values[f"{prefix}/{index}/without_gradient"] = without


@pytest.mark.recorded_environment
def test_the_bound_predictions_losses_and_gradients_match_the_baseline() -> None:
    # The procedure of record.elf, with the bound object.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair()
        bound.eval()
        representation = cast(ELFTokenRepresentation, bound.representation)
        with torch.no_grad():
            ids = cases.tokens(2, 10, seed=450)
            valid = torch.arange(10)[None] < torch.tensor([7, 10])[:, None]
            outputs.tensors["encoded/whole"] = representation.encode(ids)
            outputs.tensors["encoded/padded"] = representation.encode(ids, valid)
            for name, state in cases.elf_states(2, 10, WIDTH, seed=451).items():
                prediction = bound.predict(state)
                record.add_prediction(outputs, f"predict/{name}", prediction)
                assert prediction.x0 is not None
                outputs.tensors[f"predict/{name}/unembedded"] = (
                    representation.unembed_logits(prediction.x0)
                )
        for name, objective in cases.elf_objectives().items():
            trained = elf_method(objective=objective).bind(plain_of(cases.elf(40)))
            _add_training(outputs, f"train/{name}", trained)
    _compare_with_baseline("elf", record.finish(outputs))


@pytest.mark.recorded_environment
def test_the_bound_samples_match_the_baseline() -> None:
    # The procedure of record.elf_sampler, with the bound object and the
    # preset's sampler at 4 steps.
    with record.one_thread():
        outputs = record.Outputs()
        _, bound = pair(seed=41)
        samplers: dict[str, Any] = {
            name: build() for name, build in SHORT_SAMPLERS.items()
        }
        record.add_samples(outputs, cast(Any, bound), samplers, seq_len=10, seed=456)
    _compare_with_baseline("elf_sampler", record.finish(outputs))


# --- the goldens of the earlier implementation ----------------------------------------

GOLDEN_LOSSES = ("model", "padding_masked")
GOLDEN_SAMPLERS: dict[str, Callable[[], ELFSampler]] = {
    "elf_preset": _short,
    "elf_deterministic": lambda: ELFSampler(3, gamma=0.0, guidance_scale=1.0),
}


def golden_bound(case: GoldenCase, label: str = "model") -> BoundMethod:
    """The plain model with the case's recorded weights, bound to the preset or
    to the preset with another recorded objective, in eval mode."""
    objective = None if label == "model" else OBJECTIVES[label]()
    method = elf_method(objective=objective)
    return method.bind(plain_of(golden_model(case))).eval()


def test_the_golden_scope_is_the_recorded_one() -> None:
    """Every recorded loss and sample of the case is compared, with the presets'
    components and sampler."""
    case = golden.load_tiny_case("elf")
    assert set(case.meta["losses"]) == set(GOLDEN_LOSSES)
    assert set(case.meta["samples"]) == set(GOLDEN_SAMPLERS)
    assert set(case.meta["predict"]) == {"a", "b", "c"}
    _assert_same_components(elf_method(), golden_model(case).config)
    for label, build in GOLDEN_SAMPLERS.items():
        assert to_config(build()) == to_config(SAMPLERS[label]()), label


@pytest.mark.parametrize("key", ["a", "b", "c"])
def test_the_golden_predictions(golden_case, key: str) -> None:
    case = golden_case("elf")
    bound = golden_bound(case)
    with torch.no_grad():
        prediction, (call,) = recorded(
            bound, lambda: bound.predict(golden_state(case, key))
        )
    prefix = f"predict/{key}"
    golden.assert_matches(
        call.output, case.tensor(f"{prefix}/denoiser/output"), what="network output"
    )
    fields = case.with_prefix(f"{prefix}/prediction")
    assert "x0" in fields
    for field in ("log_probs", "x0", "log_score"):
        value = getattr(prediction, field)
        if field in fields:
            golden.assert_matches(value, fields[field], what=f"prediction {field}")
        else:
            assert value is None, field


def test_the_golden_representation(golden_case) -> None:
    case = golden_case("elf")
    representation = cast(ELFTokenRepresentation, golden_bound(case).representation)
    ids, y = case.tensor("representation/input_ids"), case.tensor("representation/y")
    mask = case.tensor("representation/attention_mask")
    with torch.no_grad():
        actual = {
            "encode": representation.encode(ids),
            "encode_masked": representation.encode(ids, mask),
            "unembed_logits": representation.unembed_logits(y),
            "unembed": representation.unembed(y),
        }
    for what, value in actual.items():
        golden.assert_matches(value, case.tensor(f"representation/{what}"), what=what)


@pytest.mark.parametrize("labelled", [False, True], ids=["no_labels", "labels"])
@pytest.mark.parametrize("label", GOLDEN_LOSSES)
def test_the_golden_losses(golden_case, label: str, labelled: bool) -> None:
    case = golden_case("elf")
    entry = case.meta["losses"][label]
    bound = golden_bound(case, label).train()
    assert type(bound.objective).__name__ == entry["class"]
    for key in ("plain", "padded"):
        batch = case.with_prefix(f"batch/{key}")
        input_ids, attention_mask = batch["input_ids"], batch.get("attention_mask")
        generator = torch.Generator().manual_seed(3)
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


@pytest.mark.parametrize("form", ["loop", "step"])
@pytest.mark.parametrize("label", list(GOLDEN_SAMPLERS))
def test_the_golden_samples(golden_case, label: str, form: str) -> None:
    case = golden_case("elf")
    bound = golden_bound(case)
    sampler = GOLDEN_SAMPLERS[label]()
    sample = sampler.sample
    if form == "step":
        sample = StepSampler(sampler.scheduler(bound)).sample
    result = run(sample, bound)
    entry = case.meta["samples"][label]
    prefix = f"sample/{label}"
    output = result.output
    golden.assert_matches(output.tokens, case.tensor(f"{prefix}/tokens"), what="tokens")
    golden.assert_matches(
        output.final_state, case.tensor(f"{prefix}/final_state"), what="final state"
    )
    assert output.nfe == entry["nfe"]
    assert len(result.calls) == entry["model_calls"]
    golden.assert_matches(
        result.call_times, case.tensor(f"{prefix}/call_times"), what="call times"
    )
    golden.assert_matches(
        result.generator_next, case.tensor(f"{prefix}/generator_next"), what="draws"
    )
    if golden.comparison_mode() == "bitwise":
        assert result.generator_state_sha256 == entry["generator_state_sha256"]
