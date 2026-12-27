"""Each family's small random model bound to its method, in the form that the
tests of the entrances share (training, evaluation, adapters, placement,
saving): the model, states to predict on, and for the families whose training
or evaluation is tested, the tasks, a short sampler and the training examples.

The models are those of ``tests/plain/baseline/weighted.py`` (its sizes and its
recipe of the weights), so what they compute can be compared with its records.
``sedd_noeos`` and ``flung`` are not among those and are built here.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

from dlmkit.evaluation import (
    DiscreteTimeLikelihoodBound,
    HeldOutBatchOneLoss,
    ScoreEntropyLikelihoodBound,
    UnconditionalGeneration,
)
from dlmkit.methods import (
    flung_8b_method,
    gaussian_ancestral_sampler,
    gaussian_ode_sampler,
    sedd_method,
)
from dlmkit.methods.method import BoundMethod
from dlmkit.models.ddit.configuration_published_ddit import BD3LMConfig
from dlmkit.models.ddit.modeling_published_ddit import BD3LM
from dlmkit.models.flung.configuration_flung import FlungConfig
from dlmkit.models.flung.modeling_flung import FlungModel
from dlmkit.samplers import (
    AnalyticScoreSampler,
    ELFSampler,
    FLUNGSampler,
    InterpolatingAncestralSampler,
    Sampler,
)
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.plain.baseline import inputs, weighted
from tests.support import states

Examples = list[dict[str, list[int]]]

# --- the training examples --------------------------------------------------------


def block_examples() -> list[dict[str, list[int]]]:
    """Training examples of every form the collator takes, each a whole
    number of BD3-LM's blocks long (8 or 12): so is every batch of them,
    whichever rows it holds. The lengths of ``inputs.examples`` are not, and
    the block-diffusion objective refuses such a batch."""
    return [
        {"input_ids": [3, 4, 5, 6, 7, 8, 9, 10]},
        {"input_ids": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]},
        {
            "input_ids": [2, 9, 4, 20, 21, 22, 23, 24],
            "labels": [-100, -100, 4, 20, 21, 22, 23, 24],
        },
        {"prompt_ids": [5, 6, 7], "completion_ids": [8, 9, 10, 11, 12, 13, 14, 15, 16]},
        {"input_ids": [30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19]},
        {"prompt_ids": [1, 2], "completion_ids": [3, 4, 5, 6, 7, 8]},
        {"input_ids": [16, 17, 18, 19, 20, 21, 22, 23]},
        {"input_ids": [7, 7, 8, 8, 9, 9, 10, 10]},
    ]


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


# --- the tasks of evaluation --------------------------------------------------------


def _loss_and_generation() -> dict[str, Any]:
    return {
        "heldout": HeldOutBatchOneLoss(inputs.evaluation_sequences(), num_replicates=1),
        "uncond": UnconditionalGeneration(num_samples=2, seq_len=8),
    }


def _score_tasks() -> dict[str, Any]:
    return {
        "bound": ScoreEntropyLikelihoodBound(
            inputs.evaluation_sequences(), num_time_samples=2, num_replicates=2
        ),
        **_loss_and_generation(),
    }


def _discrete_tasks() -> dict[str, Any]:
    return {
        "discrete_bound": DiscreteTimeLikelihoodBound(
            inputs.evaluation_sequences(),
            sampler=inputs.bound_sampler(),
            num_replicates=2,
        ),
        **_loss_and_generation(),
    }


def _plug_in_tasks() -> dict[str, Any]:
    return _discrete_tasks() | _score_tasks()


# --- the models that weighted.py does not have ----------------------------------------


def _sedd_noeos(seed: int) -> BoundMethod:
    """SEDD's weights in BD3-LM's layout, with the two scalars of the range of
    times that ``sedd-noeos-owt`` stores, from which the method is built."""
    low, high = 0.45, 0.95
    network = BD3LM(
        BD3LMConfig(
            **weighted.DDIT_SIZES,
            time_conditioning=True,
            block_size=1024,
            cross_attn=False,
            var_min=True,
            sampling_eps_min=low,
            sampling_eps_max=high,
        )
    )
    weights = weighted.sedd(seed, "absorbing").network.state_dict()
    missing, unexpected = network.load_state_dict(
        {f"backbone.{name}": value for name, value in weights.items()}, strict=False
    )
    assert set(missing) == {"sampling_eps_min", "sampling_eps_max"}
    assert not unexpected
    method = sedd_method(mask_token_id=inputs.MASK, time_range=network.time_range())
    return method.bind(network)


def _flung(seed: int) -> BoundMethod:
    """With the MLP's width that the published rule gives, so that the model
    reads back what it saved."""
    config = FlungConfig(
        vocab_size=inputs.VOCAB, d_model=states.FLUNG_WIDTH, depth=2, n_heads=2
    )
    model = weighted.initialised("flung", FlungModel(config), seed)
    return flung_8b_method().bind(model)


# --- the families -----------------------------------------------------------------


def _analytic() -> Sampler:
    return AnalyticScoreSampler(LinearTimeGrid(8, t_end=1e-5), final_step="denoise")


def _each(names: tuple[str, ...], state: Callable[[str], DiffusionState]) -> Any:
    return lambda: {name: state(name) for name in names}


_gaussian_states = _each(states.GAUSSIAN_STATES, states.gaussian_state)


@dataclass(frozen=True)
class Family:
    build: Callable[[int], BoundMethod]
    """The model of a seed, in training mode and float32."""
    states: Callable[[], dict[str, DiffusionState]]
    sampler: Callable[[], Sampler]
    """A short sampler that fits the family; every family names its own."""
    tasks: Callable[[], dict[str, Any]] = field(default=inputs.training_tasks)
    """What the callbacks evaluate; the default is masked diffusion's. The
    likelihood bound and the loss among them refuse BD3-LM (unless the
    sequences are whole blocks, for the loss), DiffusionGemma, FLUNG and
    Sigma."""
    examples: Callable[[], Examples] = field(default=inputs.examples)
    takes_a_prompt: bool = False
    """Whether ``sampler`` takes a prompt here: the absorbing processes', which
    keep it, and those that generate after one. FLUNG's and Sigma's take a
    single row."""


FAMILIES: dict[str, Family] = {
    "transformer": Family(
        weighted.transformer_mdlm,
        states.transformer_states,
        inputs.ancestral_sampler,
        takes_a_prompt=True,
    ),
    "mdlm": Family(
        weighted.ddit_mdlm,
        states.llada_states,
        inputs.ancestral_sampler,
        takes_a_prompt=True,
    ),
    "bd3lm": Family(
        lambda seed: weighted.block_model("bd3lm", seed, clipped=True),
        states.llada_states,
        lambda: inputs.block_samplers()["first_hitting"],
        examples=block_examples,
        takes_a_prompt=True,
    ),
    "llada": Family(
        weighted.llada,
        states.llada_states,
        inputs.ancestral_sampler,
        takes_a_prompt=True,
    ),
    "dream": Family(
        weighted.dream,
        states.shifted_states,
        inputs.ancestral_sampler,
        takes_a_prompt=True,
    ),
    "nemotron": Family(
        weighted.nemotron,
        states.nemotron_states,
        inputs.ancestral_sampler,
        takes_a_prompt=True,
    ),
    "diffusion_gemma": Family(
        weighted.diffusion_gemma,
        states.canvas_states,
        lambda: inputs.diffusion_gemma_samplers()["plain"],
        takes_a_prompt=True,
    ),
    "flung": Family(
        _flung,
        states.flung_states,
        lambda: inputs.flung_samplers()["stop"][0],
        takes_a_prompt=True,
    ),
    "sigma": Family(
        weighted.sigma,
        states.sigma_states,
        lambda: inputs.sigma_samplers()["ddpm"],
        takes_a_prompt=True,
    ),
    "sedd": Family(
        lambda seed: weighted.sedd(seed, "absorbing"),
        lambda: states.sedd_states("absorbing"),
        _analytic,
        _score_tasks,
        takes_a_prompt=True,
    ),
    "sedd_uniform": Family(
        lambda seed: weighted.sedd(seed, "uniform"),
        lambda: states.sedd_states("uniform"),
        _analytic,
        _score_tasks,
        whole_examples,
    ),
    "sedd_noeos": Family(
        _sedd_noeos,
        lambda: states.sedd_states("absorbing"),
        _analytic,
        _score_tasks,
        takes_a_prompt=True,
    ),
    "udlm": Family(
        weighted.udlm,
        lambda: states.sedd_states("uniform"),
        lambda: InterpolatingAncestralSampler(
            LinearTimeGrid(8, t_end=1e-5), final_step="stop"
        ),
        _plug_in_tasks,
        whole_examples,
    ),
    "duo": Family(
        weighted.duo,
        lambda: states.sedd_states("uniform"),
        lambda: InterpolatingAncestralSampler(
            LinearTimeGrid(8, t_end=1e-5),
            sampling_dtype="float64",
            final_step="denoise",
        ),
        _plug_in_tasks,
        whole_examples,
    ),
    "gaussian": Family(
        lambda seed: weighted.gaussian(seed, "x0"),
        _gaussian_states,
        lambda: gaussian_ancestral_sampler(8),
        _loss_and_generation,
        whole_examples,
    ),
    "gaussian_velocity": Family(
        lambda seed: weighted.gaussian(seed, "velocity"),
        _gaussian_states,
        lambda: gaussian_ode_sampler(8),
        _loss_and_generation,
        whole_examples,
    ),
    "embedding_flow": Family(
        weighted.embedding_flow,
        _each(states.FLOW_STATES, states.flow_state),
        lambda: FLUNGSampler(LinearTimeGrid(8, t_end=0.01)),
        _loss_and_generation,
        whole_examples,
    ),
    "elf": Family(
        weighted.elf,
        lambda: dict(inputs.elf_states(3, 10, 16, seed=70)),
        lambda: ELFSampler(4, gamma=1.5, guidance_scale=3.0),
        _loss_and_generation,
        whole_examples,
    ),
    "d3pm": Family(
        lambda seed: weighted.d3pm(seed, "absorbing"),
        _each(states.D3PM_STATES, lambda name: states.d3pm_state("absorbing", name)),
        inputs.bound_sampler,
        _discrete_tasks,
        takes_a_prompt=True,
    ),
    "d3pm_uniform": Family(
        lambda seed: weighted.d3pm(seed, "uniform"),
        _each(states.D3PM_STATES, lambda name: states.d3pm_state("uniform", name)),
        inputs.bound_sampler,
        _discrete_tasks,
        whole_examples,
    ),
}


def bound(
    name: str,
    seed: int = 1,
    *,
    dropout: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> BoundMethod:
    """The family's model with the weights of ``seed``, bound to its method, in
    training mode. ``dropout`` applies to the networks that have that setting
    (DLMKit's Transformer and the DDiT, alone or inside a model); the others
    ignore it."""
    made = FAMILIES[name].build(seed)
    if dropout:
        made = with_dropout(made, dropout)
    return made.to(dtype)


def with_dropout(made: BoundMethod, dropout: float) -> BoundMethod:
    """The same method over a network with ``dropout`` and the same weights;
    ``made`` itself where its network has no such setting."""
    config: Any = copy.deepcopy(made.network.config)
    holder: Any = getattr(config, "network", config)
    if not hasattr(holder, "dropout"):
        return made
    holder.dropout = dropout
    network = type(made.network)(config)
    network.load_state_dict(made.network.state_dict())
    return made.method.bind(network)


# --- a test's inputs ----------------------------------------------------------------


def family_of(name: str) -> str | None:
    """The family that a test's parameter names: ``name`` itself, or the
    longest family's name that it starts with (``udlm_trainer``)."""
    found = [f for f in FAMILIES if name == f or name.startswith(f"{f}_")]
    return max(found, key=len, default=None)


def give_its_inputs(family: str, replace: Callable[[Any, str, Any], Any]) -> None:
    """Replace in ``inputs`` what its functions, and the training runs of
    ``weighted.py``, train and evaluate with: the examples (and so the
    batches), the tasks of the callbacks and the sampler."""
    replace(inputs, "examples", FAMILIES[family].examples)
    replace(inputs, "training_tasks", FAMILIES[family].tasks)
    replace(inputs, "ancestral_sampler", FAMILIES[family].sampler)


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
