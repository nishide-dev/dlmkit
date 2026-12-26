"""SEDD (absorbing and uniform, in the layout without a prefix, and absorbing
in BD3-LM's layout), UDLM, Duo, the plain ``EmbeddingDiffusionModel`` (the
two Gaussian methods and ``flung_config``'s flow) and ELF (its encoder's
weights saved with the model) in the form that the tests of the entrances
share (training, evaluation, adapters, placement, saving).

Each :class:`Family` gives the composed model of the baseline's sizes and the
plain model with the same weights (the pairs of
``tests/plain/test_<family>_method.py``), the names of one's tensors in the
other, states to predict on, the tasks of evaluation, and a short sampler
twice: ``sampler`` is written here, for the plain model, and
``composed_sampler`` is the baseline's, for the composed one.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from dlmkit._methods.presets import gaussian_ancestral_sampler, gaussian_ode_sampler
from dlmkit.evaluation import (
    DiscreteTimeLikelihoodBound,
    HeldOutBatchOneLoss,
    ScoreEntropyLikelihoodBound,
    UnconditionalGeneration,
)
from dlmkit.models.ddit._plain_configuration import BD3LMConfig
from dlmkit.models.ddit._plain_modeling import BD3LM
from dlmkit.samplers import (
    AnalyticScoreSampler,
    ELFSampler,
    FLUNGSampler,
    InterpolatingAncestralSampler,
    Sampler,
)
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.plain import test_d3pm_method as d3pm
from tests.plain import test_elf_method as elf
from tests.plain import test_embedding_diffusion_method as gaussian
from tests.plain import test_embedding_flow_method as flow
from tests.plain import test_sedd_method as sedd
from tests.plain import test_udlm_duo_method as udlm_duo
from tests.plain.baseline import cases, inputs
from tests.support.published_families import Pair, ddit_network_name

# --- the tensors' names, the states and the tasks -------------------------------


def _in_the_network(name: str) -> str:
    return f"network.{ddit_network_name(name)}"


def _unprefixed_in_the_network(name: str) -> str:
    """As :func:`_in_the_network`, for the layout without ``backbone.``."""
    return _in_the_network(f"backbone.{name}")


def _same(name: str) -> str:
    return name


def _absorbing_states() -> dict[str, DiffusionState]:
    return sedd.states("absorbing")


def _uniform_states() -> dict[str, DiffusionState]:
    return sedd.states("uniform")


def _embedding_states() -> dict[str, DiffusionState]:
    return {name: gaussian.state_of(name) for name in gaussian.STATES}


def _flow_states() -> dict[str, DiffusionState]:
    return {name: flow.state_of(name) for name in flow.STATES}


def _loss_and_generation() -> dict[str, Any]:
    return {
        "heldout": HeldOutBatchOneLoss(cases.evaluation_sequences(), num_replicates=1),
        "uncond": UnconditionalGeneration(num_samples=2, seq_len=8),
    }


def _score_tasks() -> dict[str, Any]:
    return {
        "bound": ScoreEntropyLikelihoodBound(
            cases.evaluation_sequences(), num_time_samples=2, num_replicates=2
        ),
        **_loss_and_generation(),
    }


def _plug_in_tasks() -> dict[str, Any]:
    return {
        "discrete_bound": DiscreteTimeLikelihoodBound(
            cases.evaluation_sequences(),
            sampler=InterpolatingAncestralSampler(LinearTimeGrid(8, t_end=0.0)),
            num_replicates=2,
        ),
        **_score_tasks(),
    }


# --- the families -----------------------------------------------------------------


@dataclass(frozen=True)
class Family:
    pair: Callable[..., Pair]
    """``pair(seed=..., dropout=...)``."""
    composed_name: Callable[[str], str]
    """The composed model's name of a plain model's tensor, an adapter's
    included."""
    states: Callable[[], dict[str, DiffusionState]]
    sampler: Callable[[], Sampler]
    composed_sampler: Callable[[], Sampler]
    tasks: Callable[[], dict[str, Any]] = field(default=_loss_and_generation)
    takes_a_prompt: bool = False
    """Whether its sampler keeps a prompt (only under absorbing diffusion)."""


def _sedd(variant: str) -> Callable[..., Pair]:
    def pair(seed: int = 9, dropout: float = 0.0) -> Pair:
        return sedd.pair(variant, seed, dropout=dropout)

    return pair


def _sedd_noeos(seed: int = 9, dropout: float = 0.0) -> Pair:
    """SEDD in BD3-LM's layout, with the two scalars of the range of times
    that ``sedd-noeos-owt`` stores, from which the method is built."""
    composed, without = sedd.pair(
        "bd3lm-absorbing", seed, dropout=dropout, time_range=sedd.RANGE
    )
    assert isinstance(without.network, BD3LM)
    fields = without.network.config.to_dict() | {
        "var_min": True,
        "sampling_eps_min": sedd.RANGE[0],
        "sampling_eps_max": sedd.RANGE[1],
    }
    network = BD3LM(BD3LMConfig(**fields))
    missing, unexpected = network.load_state_dict(
        without.network.state_dict(), strict=False
    )
    assert set(missing) == {"sampling_eps_min", "sampling_eps_max"}
    assert not unexpected
    time_range = network.time_range()
    assert time_range == sedd.RANGE
    method = sedd.method_for("absorbing", cases.VOCAB, time_range)
    return composed, method.bind(network.train(composed.training))


def _udlm_duo(family: str) -> Callable[..., Pair]:
    def pair(seed: int = 9, dropout: float = 0.0) -> Pair:
        return udlm_duo.pair(family, seed, dropout=dropout)

    return pair


def _gaussian(prediction: str) -> Callable[..., Pair]:
    def pair(seed: int = 34, dropout: float = 0.0) -> Pair:
        return gaussian.pair(prediction, seed, dropout=dropout)

    return pair


def _flow(seed: int = 38, dropout: float = 0.0) -> Pair:
    return flow.pair("preset", seed, dropout=dropout)


def _elf(seed: int = 40, dropout: float = 0.0) -> Pair:
    """The preset and the baseline's small networks. ELF's network has no
    dropout, and its encoder, in evaluation mode, applies none."""
    del dropout
    return elf.pair(seed=seed)


def _elf_states() -> dict[str, DiffusionState]:
    return dict(cases.elf_states(3, 10, elf.WIDTH, seed=70))


def _analytic() -> Sampler:
    return AnalyticScoreSampler(LinearTimeGrid(8, t_end=1e-5), final_step="denoise")


def _recorded_analytic() -> Sampler:
    return cases.analytic_samplers()["denoise"]


FAMILIES: dict[str, Family] = {
    "sedd": Family(
        _sedd("sedd-absorbing"),
        _unprefixed_in_the_network,
        _absorbing_states,
        _analytic,
        _recorded_analytic,
        _score_tasks,
        takes_a_prompt=True,
    ),
    "sedd_uniform": Family(
        _sedd("sedd-uniform"),
        _unprefixed_in_the_network,
        _uniform_states,
        _analytic,
        _recorded_analytic,
        _score_tasks,
    ),
    "sedd_noeos": Family(
        _sedd_noeos,
        _in_the_network,
        _absorbing_states,
        _analytic,
        _recorded_analytic,
        _score_tasks,
        takes_a_prompt=True,
    ),
    "udlm": Family(
        _udlm_duo("udlm"),
        _in_the_network,
        _uniform_states,
        lambda: InterpolatingAncestralSampler(
            LinearTimeGrid(8, t_end=1e-5), final_step="stop"
        ),
        lambda: cases.interpolating_samplers(None)["stop"],
        _plug_in_tasks,
    ),
    "duo": Family(
        _udlm_duo("duo"),
        _in_the_network,
        _uniform_states,
        lambda: InterpolatingAncestralSampler(
            LinearTimeGrid(8, t_end=1e-5),
            sampling_dtype="float64",
            final_step="denoise",
        ),
        lambda: cases.interpolating_samplers("float64")["denoise"],
        _plug_in_tasks,
    ),
    "gaussian": Family(
        _gaussian("x0"),
        _same,
        _embedding_states,
        lambda: gaussian_ancestral_sampler(8),
        lambda: cases.gaussian_samplers()["ancestral"],
    ),
    "gaussian_velocity": Family(
        _gaussian("velocity"),
        _same,
        _embedding_states,
        lambda: gaussian_ode_sampler(8),
        lambda: cases.gaussian_samplers()["ode/euler"],
    ),
    "embedding_flow": Family(
        _flow,
        _same,
        _flow_states,
        lambda: FLUNGSampler(LinearTimeGrid(8, t_end=0.01)),
        lambda: cases.embedding_flow_samplers()["preset"],
    ),
    "elf": Family(
        _elf,
        elf.composed_name,
        _elf_states,
        lambda: ELFSampler(4, gamma=1.5, guidance_scale=3.0),
        lambda: cases.elf_samplers()["guided"],
    ),
}


def _d3pm(graph: str) -> Callable[..., Pair]:
    def pair(seed: int = 9) -> Pair:
        return d3pm.pair(graph, seed)

    return pair


def _whole_chain() -> Sampler:
    return InterpolatingAncestralSampler(LinearTimeGrid(cases.D3PM_STEPS, t_end=0.0))


def _d3pm_family(graph: str) -> Family:
    return Family(
        _d3pm(graph),
        lambda name: f"network.{name}",
        lambda: {name: d3pm.state_of(graph, name) for name in d3pm.STATES},
        _whole_chain,
        cases.bound_sampler,
        lambda: {
            name: task for name, task in _plug_in_tasks().items() if name != "bound"
        },
        takes_a_prompt=graph == "absorbing",
    )


EVALUATED = FAMILIES | {
    "d3pm": _d3pm_family("absorbing"),
    "d3pm_uniform": _d3pm_family("uniform"),
}
"""Those whose evaluation is compared: with D3PM's methods, whose network is
DLMKit's Transformer, a plain model that the other tests hold already."""

TRAINED = [
    "sedd",
    "sedd_uniform",
    "udlm",
    "gaussian",
    "gaussian_velocity",
    "embedding_flow",
    "elf",
]
"""The families whose training is compared. Duo's network and method are
UDLM's under another ``model_type``; ``sedd_noeos`` is ``BD3LM``, whose
training is compared with block diffusion."""

DDP = ["sedd", "sedd_uniform", "udlm", "gaussian", "embedding_flow", "elf"]
"""Those trained in two processes. ``gaussian_velocity`` is left out: its
class is ``gaussian``'s, and its network ``embedding_flow``'s."""


# --- the examples and the callbacks' tasks ------------------------------------------


def whole_examples() -> list[dict[str, list[int]]]:
    """Training examples without context, which only absorbing diffusion
    takes, of different lengths."""
    return [
        {"input_ids": [3, 4, 5, 6, 7, 8, 9, 10]},
        {"input_ids": [11, 12, 13, 14, 15]},
        {"input_ids": [2, 9, 4, 20, 21, 22]},
        {"input_ids": [27, 26, 25, 24, 23, 22, 21]},
        {"input_ids": [16, 17, 18, 19, 20, 21, 22, 23, 24]},
        {"input_ids": [7, 7, 8, 8, 9, 9]},
        {"input_ids": [1, 2, 3]},
        {"input_ids": [30, 29, 28, 27, 26, 25, 24, 23]},
    ]


def family_of(name: str) -> str | None:
    """The family that a test's parameter names: ``name`` itself, or the
    longest family's name that it starts with (``udlm_trainer``)."""
    found = [f for f in FAMILIES if name == f or name.startswith(f"{f}_")]
    return max(found, key=len, default=None)


def give_its_inputs(family: str, replace: Callable[[Any, str, Any], Any]) -> None:
    """Replace in ``cases`` what the procedures of ``record`` train and
    evaluate with, for the composed and the plain model alike: the examples
    (but for absorbing SEDD, which takes the baseline's, with context), the
    tasks of the callbacks, and the sampler, here the composed model's."""
    if not family.startswith("sedd") or family == "sedd_uniform":
        for module in (cases, inputs):
            replace(module, "examples", whole_examples)
    replace(cases, "training_tasks", FAMILIES[family].tasks)
    replace(cases, "ancestral_sampler", FAMILIES[family].composed_sampler)


def give_a_test_its_inputs(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """:func:`give_its_inputs` for a test with a parameter that names one of
    :data:`FAMILIES`."""
    call = getattr(request.node, "callspec", None)
    for value in call.params.values() if call is not None else ():
        family = family_of(value) if isinstance(value, str) else None
        if family is not None:
            give_its_inputs(family, monkeypatch.setattr)


def plain_sampler(kind: str) -> Sampler:
    """The sampler of the plain model's callbacks: a family's own, and the
    baseline's for the other models."""
    return FAMILIES[kind].sampler() if kind in FAMILIES else cases.ancestral_sampler()
