"""The component registry: every component is rebuilt from its registered name
and JSON arguments, and the rebuilt one behaves like the original."""

import importlib
import inspect
import json
import math
import subprocess
import sys
import typing
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch
from doubles import (
    Backbone,
    ComposedModel,
    EmbeddingDenoiser,
    EmbeddingRepresentation,
    TokenDenoiser,
)
from torch import Tensor, nn

from dlmkit import registry
from dlmkit.objectives import (
    BlockDiffusionObjective,
    D3PMObjective,
    ELFObjective,
    ELFState,
    GaussianCrossEntropyObjective,
    GaussianX0Objective,
    InferenceOnlyObjective,
    MDLMObjective,
    Objective,
    ScoreEntropyObjective,
)
from dlmkit.parameterizations import (
    LogScoreParameterization,
    Parameterization,
    PlugInParameterization,
    SoftmaxParameterization,
    SUBSParameterization,
    VelocityParameterization,
    X0Parameterization,
)
from dlmkit.processes import (
    GaussianDiffusion,
    GenerativeProcess,
    MaskedDiffusion,
    UniformDiffusion,
)
from dlmkit.registry import (
    Component,
    ComponentConfigError,
    from_config,
    register,
    to_config,
)
from dlmkit.samplers import (
    AnalyticScoreSampler,
    BlockDiffusionSampler,
    ConfidenceUnmaskingSampler,
    DiffusionGemmaSampler,
    DreamSampler,
    ELFSampler,
    FLUNGBlockSampler,
    FLUNGSampler,
    GaussianAncestralSampler,
    GaussianODESampler,
    InterpolatingAncestralSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
    NemotronSigmaSampler,
    ReMDMSampler,
    Sampler,
)
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    CosineGaussianSchedule,
    DiscreteTimeSampler,
    GaussianSchedule,
    InterpolatingSchedule,
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogitNormalMixtureTimeSampler,
    LogitNormalTimeSampler,
    LogLinearInterpolatingSchedule,
    TimeGrid,
    TimeSampler,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState

VOCAB = 6
MASK = VOCAB - 1
DIM = 4
CPU = torch.device("cpu")


@pytest.fixture
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Registrations made by a test are undone after it."""
    monkeypatch.setattr(
        registry,
        "_BY_KIND",
        {kind: dict(names) for kind, names in registry._BY_KIND.items()},
    )
    monkeypatch.setattr(registry, "_BY_CLASS", dict(registry._BY_CLASS))
    yield


# --- Every built-in component, with arguments other than the defaults ---------------


def _built_in_examples() -> dict[tuple[type, str], object]:
    """Keyed by kind and name: a name is unique within its kind only."""
    return {
        (InterpolatingSchedule, "log_linear"): LogLinearInterpolatingSchedule(eps=0.01),
        (GaussianSchedule, "cosine_gaussian"): CosineGaussianSchedule(),
        (GaussianSchedule, "linear_gaussian"): LinearGaussianSchedule(noise_scale=2.0),
        (TimeSampler, "uniform"): UniformTimeSampler(eps=0.02, independent_strata=True),
        (TimeSampler, "logit_normal"): LogitNormalTimeSampler(
            mean=0.5, std=0.7, low_discrepancy=False
        ),
        (TimeSampler, "logit_normal_mixture"): LogitNormalMixtureTimeSampler(
            -1.4, 0.5, noisy_tail_weight=0.1, clean_tail_end=0.3
        ),
        (TimeSampler, "discrete"): DiscreteTimeSampler(50, low_discrepancy=False),
        (TimeSampler, "clipped_uniform"): ClippedUniformTimeSampler(
            0.3, 0.8, independent_strata=False
        ),
        (TimeGrid, "linear_time_grid"): LinearTimeGrid(8, t_start=0.9, t_end=0.0),
        (GenerativeProcess, "masked"): MaskedDiffusion(
            LogLinearInterpolatingSchedule(eps=0.0), MASK
        ),
        (GenerativeProcess, "uniform"): UniformDiffusion(
            LogLinearInterpolatingSchedule(), VOCAB
        ),
        (GenerativeProcess, "gaussian"): GaussianDiffusion(
            LinearGaussianSchedule(noise_scale=2.0)
        ),
        (Parameterization, "subs"): SUBSParameterization(),
        (Parameterization, "softmax"): SoftmaxParameterization(),
        (Parameterization, "log_score"): LogScoreParameterization(scale_by_noise=True),
        (Parameterization, "plug_in"): PlugInParameterization(),
        (Parameterization, "x0"): X0Parameterization(),
        (Parameterization, "velocity"): VelocityParameterization(),
        (Objective, "mdlm"): MDLMObjective(
            UniformTimeSampler(eps=0.01, low_discrepancy=False)
        ),
        (Objective, "d3pm"): D3PMObjective(num_steps=20, aux_weight=0.5),
        (Objective, "score_entropy"): ScoreEntropyObjective(
            LogitNormalTimeSampler(), score_from="log_score"
        ),
        (Objective, "gaussian_x0"): GaussianX0Objective(0.5, weighting="velocity"),
        (Objective, "gaussian_cross_entropy"): GaussianCrossEntropyObjective(
            0.75, UniformTimeSampler(eps=0.01, low_discrepancy=False)
        ),
        (Objective, "block_diffusion"): BlockDiffusionObjective(
            8, ClippedUniformTimeSampler(0.45, 0.95), resample=True
        ),
        (Objective, "inference_only"): InferenceOnlyObjective(),
        (Objective, "elf"): ELFObjective(
            decode_probability=0.5, mask_padding_in_denoiser=False
        ),
        (Sampler, "masked_ancestral"): MaskedAncestralSampler(
            LinearTimeGrid(4, t_end=0.01), sampling_dtype="float64", final_step="argmax"
        ),
        (Sampler, "confidence_unmasking"): ConfidenceUnmaskingSampler(3),
        (Sampler, "interpolating_ancestral"): InterpolatingAncestralSampler(
            LinearTimeGrid(4, t_end=0.0)
        ),
        (Sampler, "analytic_score"): AnalyticScoreSampler(
            LinearTimeGrid(4, t_end=1e-5),
            sampling_dtype="float32",
            final_step="denoise",
        ),
        (Sampler, "gaussian_ancestral"): GaussianAncestralSampler(
            LinearTimeGrid(4), float64_posterior=True
        ),
        (Sampler, "gaussian_ode"): GaussianODESampler(
            LinearTimeGrid(4, t_end=0.0), method="heun"
        ),
        (Sampler, "elf"): ELFSampler(4, gamma=1.0, guidance_scale=2.0),
        (Sampler, "flung"): FLUNGSampler(
            LinearTimeGrid(4, t_end=0.01), gamma=3.0, temperature=0.3, top_p=0.9
        ),
        (Sampler, "flung_block"): FLUNGBlockSampler(
            8,
            stable_stop=2,
            temperature=0.5,
            top_p=0.8,
            max_new_tokens=300,
            eos_token_id=11,
            pad_token_id=0,
        ),
        (Sampler, "llada"): LLaDASampler(
            8, block_length=4, temperature=0.5, remasking="random", cfg_scale=1.0
        ),
        (Sampler, "block_diffusion"): BlockDiffusionSampler(
            8,
            reveal="ancestral",
            time_grid=LinearTimeGrid(4),
            top_p=0.9,
            sampling_dtype="float32",
        ),
        (Sampler, "nemotron_diffusion"): NemotronDiffusionSampler(
            8, threshold=0.9, temperature=0.5, eos_token_id=[2, 11], pad_token_id=0
        ),
        (Sampler, "nemotron_sigma"): NemotronSigmaSampler(
            6,
            method="fresh_x0",
            block_length=16,
            score_temp=0.5,
            guidance_scale=2.5,
            sampling_gamma_bounds=[-2.0, 5.0],
            max_new_tokens=40,
        ),
        (Sampler, "diffusion_gemma"): DiffusionGemmaSampler(
            12,
            t_min=0.2,
            t_max=0.9,
            entropy_bound=0.5,
            stability_threshold=2,
            confidence_threshold=0.25,
            canvas_length=32,
            eos_token_id=[2, 11],
            pad_token_id=0,
            use_cache=False,
        ),
        (Sampler, "dream"): DreamSampler(
            8,
            eps=0.01,
            algorithm="entropy",
            temperature=0.2,
            top_p=0.95,
            top_k=None,
            algorithm_temperature=0.5,
        ),
        (Sampler, "remdm"): ReMDMSampler(
            LinearTimeGrid(20),
            eta=0.02,
            sigma_schedule="rescaled",
            t_on=0.55,
            t_off=0.05,
            alpha_on=0.9,
            top_p=0.9,
            sampling_dtype="float64",
            final_step="argmax",
        ),
    }


def _example_id(key: tuple[type, str]) -> str:
    return f"{key[0].__name__}:{key[1]}"


EXAMPLE_KEYS = sorted(_built_in_examples(), key=_example_id)


def _round_trip(component: object, kind: type) -> object:
    config = to_config(component)
    # Through JSON text: the configuration holds JSON values only.
    rebuilt = from_config(json.loads(json.dumps(config, allow_nan=False)), kind=kind)
    assert type(rebuilt) is type(component)
    assert to_config(rebuilt) == config
    return rebuilt


def test_every_built_in_component_has_an_example() -> None:
    built_in = {
        (kind, name)
        for kind, names in registry.registered().items()
        for name, cls in names.items()
        if cls.__module__.startswith("dlmkit.")
    }
    assert built_in == set(_built_in_examples())


@pytest.mark.parametrize("key", EXAMPLE_KEYS, ids=_example_id)
def test_round_trip_keeps_the_registered_name_and_arguments(
    key: tuple[type, str],
) -> None:
    kind, name = key
    component = _built_in_examples()[key]
    assert isinstance(component, kind)
    assert to_config(component)["type"] == name
    _round_trip(component, kind)


# --- The rebuilt component behaves like the original --------------------------------


def _times() -> Tensor:
    return torch.linspace(0, 1, 11, dtype=torch.float64)


def _same(a: object, b: object) -> None:
    if isinstance(a, Tensor):
        assert isinstance(b, Tensor) and torch.equal(a, b)
    elif isinstance(a, tuple | list):
        assert isinstance(b, tuple | list) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
    else:
        assert a == b


def _schedule_values(schedule: object) -> list[Tensor]:
    t = _times()
    if isinstance(schedule, InterpolatingSchedule):
        return [
            schedule.alpha(t),
            schedule.alpha_prime(t),
            schedule.one_minus_alpha(t),
        ]
    assert isinstance(schedule, GaussianSchedule)
    return [schedule.alpha(t), schedule.sigma(t)]


def _process_values(process: GenerativeProcess) -> list[Tensor]:
    generator = torch.Generator().manual_seed(0)
    t = torch.tensor([0.2, 0.9])
    if isinstance(process, GaussianDiffusion):
        x0 = torch.randn(2, 3, DIM, generator=generator)
        shape: tuple[int, ...] = (2, 3, DIM)
    else:
        x0 = torch.randint(0, MASK, (2, 3), generator=generator)
        shape = (2, 3)
    out = process.corrupt(x0, t, generator=torch.Generator().manual_seed(1))
    prior = process.sample_prior(
        shape, device=CPU, generator=torch.Generator().manual_seed(2)
    )
    values = [out.state.x, prior]
    return values if out.noise is None else [*values, out.noise]


def _parameterization_values(parameterization: Parameterization) -> list[Tensor]:
    generator = torch.Generator().manual_seed(0)
    t = torch.tensor([0.2, 0.9])
    if isinstance(parameterization, X0Parameterization | VelocityParameterization):
        process: GenerativeProcess = GaussianDiffusion(CosineGaussianSchedule())
        x = torch.randn(2, 3, DIM, generator=generator)
        raw = torch.randn(2, 3, DIM, generator=generator)
    elif isinstance(parameterization, PlugInParameterization):
        # It reads the marginal of uniform diffusion only.
        process = UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB)
        x = torch.tensor([[0, 3, 2], [5, 4, 1]])
        raw = torch.randn(2, 3, VOCAB, generator=generator)
    else:
        process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
        x = torch.tensor([[0, MASK, 2], [MASK, MASK, 1]])
        raw = torch.randn(2, 3, VOCAB, generator=generator)
    prediction = parameterization(raw, DiffusionState(x=x, t=t), process=process)
    return [
        value
        for value in (prediction.log_probs, prediction.x0, prediction.log_score)
        if value is not None
    ]


class _ELFStandIn(nn.Module):
    """``x`` plus the self-conditioning input, scaled by a parameter."""

    state_type = ELFState

    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, state: DiffusionState) -> Tensor:
        assert isinstance(state, ELFState)
        return self.scale * (state.x + state.self_condition)


class _LogitsFromStates(nn.Module):
    """Logits from ``x`` plus the self-conditioning input, if any."""

    def __init__(self) -> None:
        super().__init__()
        self.out = nn.Linear(DIM, VOCAB)

    def forward(self, state: DiffusionState) -> Tensor:
        x = state.x if state.self_condition is None else state.x + state.self_condition
        return self.out(x)


class _ELFRepresentation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = DIM
        self.table = nn.Embedding(VOCAB, DIM)
        self.unembedding = nn.Linear(DIM, VOCAB)

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        return self.table(input_ids)

    def unembed_logits(self, y: Tensor) -> Tensor:
        return self.unembedding(y)

    def unembed(self, y: Tensor) -> Tensor:
        return self.unembed_logits(y).argmax(-1)


def _block_objective_values(objective: Objective) -> list[Tensor]:
    """The block objective needs a network that takes structured attention:
    a tiny BD3-LM."""
    from dlmkit.methods import bd3lm_method
    from dlmkit.models import BD3LM, BD3LMConfig

    torch.manual_seed(0)
    config = BD3LMConfig(
        vocab_size=VOCAB, hidden_dim=8, n_blocks=1, n_heads=2, cond_dim=4,
        dropout=0.0, block_size=8,
    )  # fmt: skip
    method = bd3lm_method(mask_token_id=MASK, block_size=8, time_range=None)
    model = method.swap(objective=objective).bind(BD3LM(config))
    ids = torch.randint(0, MASK, (3, 8), generator=torch.Generator().manual_seed(2))
    out = model(input_ids=ids, generator=torch.Generator().manual_seed(3))
    assert out.loss is not None and out.metrics is not None
    return [out.loss.detach(), *(out.metrics[key] for key in sorted(out.metrics))]


def _objective_values(objective: Objective) -> list[Tensor]:
    if isinstance(objective, BlockDiffusionObjective):
        return _block_objective_values(objective)
    if isinstance(objective, InferenceOnlyObjective):
        # It computes no loss: its behaviour is the refusal.
        ids = torch.zeros(1, 4, dtype=torch.long)
        with pytest.raises(ValueError, match="inference only"):
            objective(typing.cast(typing.Any, None), ids)
        return []
    torch.manual_seed(0)
    backbone = Backbone(hidden_size=8, num_layers=1, num_heads=2)
    representation: nn.Module | None = None
    if isinstance(objective, MDLMObjective):
        process: GenerativeProcess = MaskedDiffusion(
            LogLinearInterpolatingSchedule(), MASK
        )
        denoiser: nn.Module = TokenDenoiser(backbone, VOCAB)
        parameterization: Parameterization = SUBSParameterization()
    elif isinstance(objective, D3PMObjective | ScoreEntropyObjective):
        process = UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB)
        denoiser = TokenDenoiser(backbone, VOCAB)
        parameterization = (
            LogScoreParameterization()
            if objective.requires_prediction == ("log_score",)
            else SoftmaxParameterization()
        )
    elif isinstance(objective, GaussianCrossEntropyObjective):
        process = GaussianDiffusion(LinearGaussianSchedule())
        denoiser = _LogitsFromStates()
        parameterization = SoftmaxParameterization()
        representation = EmbeddingRepresentation(VOCAB, DIM)
    elif isinstance(objective, GaussianX0Objective):
        process = GaussianDiffusion(LinearGaussianSchedule())
        denoiser = EmbeddingDenoiser(backbone, DIM)
        parameterization = VelocityParameterization()
        representation = EmbeddingRepresentation(VOCAB, DIM)
    else:
        assert isinstance(objective, ELFObjective)
        process = GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))
        denoiser = _ELFStandIn()
        parameterization = X0Parameterization()
        representation = _ELFRepresentation()
    for module in (denoiser, representation):
        if module is not None:
            generator = torch.Generator().manual_seed(1)
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.copy_(
                        0.3 * torch.randn(parameter.shape, generator=generator)
                    )
    model = ComposedModel(
        process, denoiser, parameterization, objective, representation
    )
    ids = torch.randint(0, MASK, (3, 5), generator=torch.Generator().manual_seed(2))
    mask = torch.ones(3, 5, dtype=torch.bool)
    mask[1, 3:] = False
    out = objective(model, ids, mask, generator=torch.Generator().manual_seed(3))
    return [out.loss.detach(), *(out.metrics[key] for key in sorted(out.metrics))]


def _behaviour(component: object) -> list[Tensor]:
    if isinstance(component, InterpolatingSchedule | GaussianSchedule):
        return _schedule_values(component)
    if isinstance(component, TimeSampler):
        return [
            component.sample(7, device=CPU, generator=torch.Generator().manual_seed(s))
            for s in range(3)
        ]
    if isinstance(component, TimeGrid):
        return [component.times(device=CPU)]
    if isinstance(component, GenerativeProcess):
        return _process_values(component)
    if isinstance(component, Parameterization):
        return _parameterization_values(component)
    assert isinstance(component, Objective)
    return _objective_values(component)


@pytest.mark.parametrize(
    "key",
    # A sampler's behaviour needs a model; tests/samplers/test_samplers.py
    # samples with a rebuilt sampler.
    [key for key in EXAMPLE_KEYS if key[0] is not Sampler],
    ids=_example_id,
)
def test_the_rebuilt_component_behaves_like_the_original(
    key: tuple[type, str],
) -> None:
    component = _built_in_examples()[key]
    rebuilt = _round_trip(component, key[0])
    _same(_behaviour(component), _behaviour(rebuilt))


# --- What the configuration holds ----------------------------------------------------


def test_nested_components_are_nested_configurations() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)

    assert to_config(process) == {
        "type": "masked",
        "schedule": {"type": "log_linear", "eps": 0.0},
        "mask_token_id": MASK,
    }
    rebuilt = from_config(to_config(process))
    assert isinstance(rebuilt, MaskedDiffusion)
    assert isinstance(rebuilt.schedule, LogLinearInterpolatingSchedule)


def test_defaults_filled_in_by_the_constructor_are_written() -> None:
    # The default time sampler is written as the component it is, so that a
    # later change of the library's default does not change a saved objective.
    assert to_config(MDLMObjective()) == {
        "type": "mdlm",
        "time_sampler": {
            "type": "uniform",
            "eps": 0.001,
            "low_discrepancy": True,
            "independent_strata": False,
        },
        "normalization": "token",
    }


def test_a_component_without_arguments() -> None:
    assert to_config(SUBSParameterization()) == {"type": "subs"}
    assert isinstance(from_config({"type": "subs"}), SUBSParameterization)


_AFTER_COMPILING = """
import torch
from torch import nn

from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.registry import from_config, register, to_config

original = nn.Module.__init__
torch.compile(nn.Linear(2, 2), backend="eager")(torch.zeros(1, 2))
assert nn.Module.__init__ is not original, "torch replaced nothing"

assert to_config(SoftmaxParameterization()) == {"type": "softmax"}
assert isinstance(from_config({"type": "softmax"}), SoftmaxParameterization)


@register("test.argumentless")
class Argumentless(SoftmaxParameterization):
    pass


assert to_config(Argumentless()) == {"type": "test.argumentless"}


class Variadic(SoftmaxParameterization):
    def __init__(self, *args):
        super().__init__()


try:
    register("test.variadic")(Variadic)
except TypeError as error:
    assert "*args" in str(error)
else:
    raise AssertionError("a constructor with *args was registered")
"""


def test_a_component_without_arguments_after_a_compiled_module_ran() -> None:
    """The first call of a compiled module replaces ``nn.Module.__init__`` for
    the rest of the process, so this runs in a process of its own; a warning
    there fails."""
    run = subprocess.run(
        [sys.executable, "-W", "error", "-c", _AFTER_COMPILING],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert run.stderr == "", run.stderr


def test_the_configuration_follows_a_replaced_attribute() -> None:
    objective = MDLMObjective()
    objective.time_sampler = UniformTimeSampler(eps=0.1)
    config = to_config(objective)
    assert isinstance(config["time_sampler"], dict)
    assert config["time_sampler"]["eps"] == 0.1


def test_component_methods() -> None:
    process = UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB)
    assert process.to_config() == to_config(process)
    rebuilt = GenerativeProcess.from_config(process.to_config())
    assert isinstance(rebuilt, UniformDiffusion)
    # The kind's base class looks the name up among its own kind.
    with pytest.raises(
        ComponentConfigError, match=r"no GenerativeProcess .*'log_linear'"
    ):
        GenerativeProcess.from_config({"type": "log_linear"})
    # A concrete class looks it up in its kind and checks the class built.
    with pytest.raises(ComponentConfigError, match="not a MaskedDiffusion"):
        MaskedDiffusion.from_config(process.to_config())


def test_from_config_does_not_change_its_argument() -> None:
    config = to_config(MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK))
    copy = json.loads(json.dumps(config))
    from_config(config)
    assert config == copy


# --- Errors ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"type": "no_such_component"}, "no component is registered as 'no_such"),
        ({"eps": 0.1}, "needs a str 'type'"),
        ({"type": 3}, "needs a str 'type'"),
        ({"type": "log_linear", "epsilon": 0.1}, "takes no argument 'epsilon'"),
        ({"type": "masked", "schedule": {"type": "log_linear"}}, "'mask_token_id'"),
        ({"type": "log_linear", "eps": 2.0}, "rejected its arguments: eps must be"),
        (
            {
                "type": "masked",
                "schedule": {"type": "log_linear", "eps": -1.0},
                "mask_token_id": MASK,
            },
            r"config\.schedule: 'log_linear' rejected",
        ),
    ],
)
def test_bad_configurations_are_rejected_clearly(
    config: dict[str, object], match: str
) -> None:
    with pytest.raises(ComponentConfigError, match=match):
        from_config(config)


def test_the_constructors_error_is_the_cause() -> None:
    with pytest.raises(ComponentConfigError) as info:
        from_config(
            {
                "type": "masked",
                "schedule": {"type": "log_linear"},
                "mask_token_id": "not an index",
            }
        )
    assert isinstance(info.value.__cause__, TypeError)


def test_a_configuration_must_be_a_mapping() -> None:
    with pytest.raises(ComponentConfigError, match="must be a mapping"):
        from_config(["log_linear"])  # ty: ignore[invalid-argument-type]


def test_an_unregistered_component_cannot_be_written() -> None:
    class Unregistered(LogLinearInterpolatingSchedule):
        """A subclass of a registered class is not covered by its name."""

    with pytest.raises(ComponentConfigError, match="not a registered component"):
        to_config(Unregistered())
    with pytest.raises(ComponentConfigError, match=r"\.schedule: .* nor a registered"):
        to_config(MaskedDiffusion(Unregistered(), MASK))


@pytest.mark.usefixtures("isolated_registry")
def test_an_argument_that_is_not_kept_cannot_be_written() -> None:
    @register("test.forgetful")
    class Forgetful(LogLinearInterpolatingSchedule):
        def __init__(self, scale: float) -> None:
            super().__init__()

    with pytest.raises(ComponentConfigError, match="keeps no attribute 'scale'"):
        to_config(Forgetful(2.0))


@pytest.mark.usefixtures("isolated_registry")
def test_a_value_that_is_not_json_cannot_be_written() -> None:
    @register("test.holds_a_tensor")
    class HoldsATensor(LogLinearInterpolatingSchedule):
        def __init__(self, values: object) -> None:
            super().__init__()
            self.values = values

    with pytest.raises(ComponentConfigError, match=r"\.values: a value of type Tensor"):
        to_config(HoldsATensor(torch.zeros(2)))
    with pytest.raises(ComponentConfigError, match="dict keys must be str"):
        to_config(HoldsATensor({1: 2}))
    # Tuples are written as lists, dicts and lists are kept, nested values too.
    config = to_config(HoldsATensor({"a": (1, 2.5, None), "b": [True, "x"]}))
    assert config["values"] == {"a": [1, 2.5, None], "b": [True, "x"]}


# --- Registering ----------------------------------------------------------------------


@pytest.mark.usefixtures("isolated_registry")
def test_a_users_component_round_trips() -> None:
    @register("test.shifted")
    class Shifted(LogLinearInterpolatingSchedule):
        def __init__(self, eps: float = 1e-3, shift: float = 0.0) -> None:
            super().__init__(eps)
            self.shift = shift

    process = MaskedDiffusion(Shifted(eps=0.0, shift=0.25), MASK)
    config = to_config(process)
    assert config["schedule"] == {"type": "test.shifted", "eps": 0.0, "shift": 0.25}
    rebuilt = from_config(config)
    assert isinstance(rebuilt, MaskedDiffusion)
    assert isinstance(rebuilt.schedule, Shifted) and rebuilt.schedule.shift == 0.25
    assert registry.registered()[InterpolatingSchedule]["test.shifted"] is Shifted


@pytest.mark.usefixtures("isolated_registry")
def test_a_name_registered_for_another_class_is_rejected() -> None:
    with pytest.raises(ValueError, match="'log_linear' is reserved"):

        @register("log_linear")
        class Other(LogLinearInterpolatingSchedule):
            pass


@pytest.mark.usefixtures("isolated_registry")
def test_a_class_under_a_second_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="already registered as 'log_linear'"):
        register("test.second_name")(LogLinearInterpolatingSchedule)


def test_registering_the_same_class_again_does_nothing() -> None:
    cls = register("log_linear")(LogLinearInterpolatingSchedule)
    assert cls is LogLinearInterpolatingSchedule
    assert (
        registry.registered()[InterpolatingSchedule]["log_linear"]
        is LogLinearInterpolatingSchedule
    )


@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize("name", ["", 3, None])
def test_a_name_must_be_a_non_empty_string(name: object) -> None:
    with pytest.raises(TypeError, match="non-empty str"):
        register(name)  # ty: ignore[invalid-argument-type]


def _variadic_args(self: object, *args: int) -> None: ...


def _variadic_kwargs(self: object, **kwargs: int) -> None: ...


def _named_type(self: object, type: str) -> None: ...


def _positional_only(self: object, scale: float, /) -> None: ...


def _kwargs_only(self: object, **options: float) -> None: ...


def _type_mapping_default(self: object, options: object = {"type": "x"}) -> None: ...


def _nested_type_mapping_default(
    self: object, options: object = ({"a": {"type": "x"}},)
) -> None: ...


@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize(
    ("init", "match"),
    [
        (_variadic_args, r"\*args"),
        (_variadic_kwargs, r"\*\*kwargs"),
        (_named_type, "named 'type'"),
        (_positional_only, "positional-only"),
        (_kwargs_only, r"\*\*options"),
        (_type_mapping_default, "default .* 'type' key"),
        (_nested_type_mapping_default, "default .* 'type' key"),
    ],
)
def test_constructors_that_a_configuration_cannot_name_are_rejected(
    init: Callable[..., None], match: str
) -> None:
    cls = type("Odd", (Component,), {"__init__": init})
    with pytest.raises(TypeError, match=match):
        register("test.odd")(cls)


# --- Imports --------------------------------------------------------------------------


def _run(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def test_the_registry_imports_nothing_heavy() -> None:
    code = "import sys, dlmkit.registry\nprint('torch' in sys.modules)"
    assert _run(code) == "False"


def test_built_in_names_are_known_without_importing_their_packages() -> None:
    code = (
        "from dlmkit.registry import from_config\n"
        "print(type(from_config({'type': 'masked', 'mask_token_id': 3,"
        " 'schedule': {'type': 'log_linear'}})).__name__)"
    )
    assert _run(code) == "MaskedDiffusion"


# --- The format is unambiguous and recursive ------------------------------------------


@pytest.fixture
def holder(isolated_registry: None) -> type:
    """A registered component that keeps one free-form argument."""

    @register("test.holder")
    class Holder(LogLinearInterpolatingSchedule):
        def __init__(self, options: object = None) -> None:
            super().__init__()
            self.options = options

    return Holder


def test_components_nested_in_a_mapping_round_trip(holder: type) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.25)
    config = to_config(holder({"inner": {"schedule": schedule, "scale": 2.0}}))
    assert config["options"] == {
        "inner": {"schedule": {"type": "log_linear", "eps": 0.25}, "scale": 2.0}
    }
    rebuilt = from_config(json.loads(json.dumps(config)))
    inner = vars(rebuilt)["options"]["inner"]
    assert isinstance(inner["schedule"], LogLinearInterpolatingSchedule)
    assert inner["schedule"].eps == 0.25 and inner["scale"] == 2.0
    assert to_config(rebuilt) == config


def test_components_nested_in_a_sequence_round_trip(holder: type) -> None:
    grids = (LinearTimeGrid(4), [LinearTimeGrid(2, t_end=0.0), 3])
    config = to_config(holder(grids))
    assert config["options"] == [
        {"type": "linear_time_grid", "num_steps": 4, "t_start": 1.0, "t_end": 0.001},
        [{"type": "linear_time_grid", "num_steps": 2, "t_start": 1.0, "t_end": 0.0}, 3],
    ]
    rebuilt = from_config(config)
    options = vars(rebuilt)["options"]
    # Sequences are written as lists and rebuilt as lists.
    assert isinstance(options, list) and isinstance(options[1], list)
    assert isinstance(options[0], LinearTimeGrid) and options[0].num_steps == 4
    assert isinstance(options[1][0], LinearTimeGrid) and options[1][1] == 3
    assert to_config(rebuilt) == config


def test_a_plain_mapping_with_a_type_key_is_rejected_when_written(holder: type) -> None:
    with pytest.raises(ComponentConfigError, match=r"\.options: a plain mapping"):
        to_config(holder({"type": "not a component", "x": 1}))
    with pytest.raises(ComponentConfigError, match=r"options\[0\]\['a'\]: a plain"):
        to_config(holder([{"a": {"type": 1}}]))


def test_a_mapping_with_a_type_key_is_always_read_as_a_component(holder: type) -> None:
    config = {"type": "test.holder", "options": {"type": "no_such_component"}}
    with pytest.raises(ComponentConfigError, match=r"config\.options: no component"):
        from_config(config)


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_non_finite_floats_are_rejected_both_ways(holder: type, value: float) -> None:
    with pytest.raises(ComponentConfigError, match="finite"):
        to_config(holder({"a": [value]}))
    with pytest.raises(ComponentConfigError, match="finite"):
        from_config({"type": "test.holder", "options": {"a": [value]}})


@pytest.mark.parametrize("value", [torch.zeros(2), object(), {1: "a"}, b"bytes"])
def test_non_json_leaves_are_rejected_when_read(holder: type, value: object) -> None:
    with pytest.raises(ComponentConfigError, match=r"config\.options"):
        from_config({"type": "test.holder", "options": [value]})


# --- Built-in names are reserved, and the registry is thread-safe ---------------------


def test_the_table_of_built_in_names_matches_the_registrations() -> None:
    built_in = {
        (registry._qualified(kind), name): cls.__module__
        for kind, names in registry.registered().items()
        for name, cls in names.items()
        if cls.__module__.startswith("dlmkit.")
    }
    assert set(built_in) == set(registry._BUILTIN_NAMES)
    for key, module in built_in.items():
        assert module.startswith(registry._BUILTIN_NAMES[key] + ".")


@pytest.mark.usefixtures("isolated_registry")
def test_a_built_in_name_is_reserved_before_its_class_is_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The reservation comes from the static table, not from the registered
    # classes: with the built-ins' registrations removed, the name is still
    # refused to another class of the same kind.
    monkeypatch.setattr(registry, "_BY_KIND", {})
    monkeypatch.setattr(registry, "_BY_CLASS", {})

    class Mine(LogLinearInterpolatingSchedule):
        pass

    with pytest.raises(ValueError, match="'log_linear' is reserved"):
        register("log_linear")(Mine)


def test_a_built_in_name_is_reserved_after_the_built_ins_are_imported() -> None:
    class Mine(LogLinearInterpolatingSchedule):
        def __init__(self, eps: float = 0.0) -> None:
            super().__init__(eps)

    with pytest.raises(ValueError, match="'log_linear' is reserved"):
        register("log_linear")(Mine)


@pytest.mark.usefixtures("isolated_registry")
def test_concurrent_registrations_leave_consistent_indexes() -> None:
    import threading

    kind = type("ContestedKind", (Component,), {})
    classes = [type(f"C{i}", (kind,), {}) for i in range(200)]
    outcomes: list[str] = []
    start = threading.Barrier(8)

    def work(offset: int) -> None:
        start.wait()
        for i, cls in enumerate(classes):
            # Every thread tries every class, half of them under a shared
            # contested name and half under its own name.
            name = f"test.c{i}" if i % 2 else f"test.c{i}.t{offset}"
            try:
                register(name)(cls)
                outcomes.append("ok")
            except ValueError:
                outcomes.append("refused")

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    names = registry._BY_KIND[kind]
    for name, cls in names.items():
        assert registry._BY_CLASS[cls] == name
    for cls in classes:
        assert names[registry._BY_CLASS[cls]] is cls


def test_concurrent_lazy_resolution_of_built_in_names() -> None:
    code = (
        "import threading\n"
        "from dlmkit.registry import from_config\n"
        "names = []\n"
        "barrier = threading.Barrier(8)\n"
        "def work():\n"
        "    barrier.wait()\n"
        "    names.append(type(from_config({'type': 'mdlm'})).__name__)\n"
        "threads = [threading.Thread(target=work) for _ in range(8)]\n"
        "[t.start() for t in threads]\n"
        "[t.join() for t in threads]\n"
        "print(sorted(set(names)), len(names))"
    )
    assert _run(code) == "['MDLMObjective'] 8"


# --- Names are per kind of component ------------------------------------------------


def test_registered_is_indexed_by_kind() -> None:
    names = registry.registered()
    assert set(names) == {
        GenerativeProcess,
        InterpolatingSchedule,
        GaussianSchedule,
        TimeSampler,
        TimeGrid,
        Parameterization,
        Objective,
        Sampler,
    }
    assert names[Objective]["elf"] is ELFObjective
    assert names[Sampler]["elf"] is ELFSampler
    assert names[Sampler]["llada"] is LLaDASampler
    assert names[Sampler]["dream"] is DreamSampler


def test_the_same_name_in_two_kinds_is_resolved_by_the_kind() -> None:
    assert isinstance(Objective.from_config({"type": "elf"}), ELFObjective)
    sampler = {"type": "elf", "num_steps": 4, "gamma": 1.5, "guidance_scale": 3.0}
    assert isinstance(Sampler.from_config(sampler), ELFSampler)
    assert isinstance(from_config(sampler, kind=Sampler), ELFSampler)
    # The configuration is the same JSON form; its position gives the kind.
    assert to_config(ELFSampler(4, gamma=1.5, guidance_scale=3.0))["type"] == "elf"
    assert to_config(ELFObjective())["type"] == "elf"


def test_a_name_of_two_kinds_without_a_kind_is_refused() -> None:
    with pytest.raises(ComponentConfigError, match="Objective, Sampler") as caught:
        from_config({"type": "elf"})
    assert "Sampler.from_config" in str(caught.value)


@pytest.mark.parametrize(
    ("old", "new"),
    [("elf_sampler", "elf"), ("llada_sampler", "llada"), ("dream_sampler", "dream")],
)
def test_an_old_sampler_name_is_refused_with_the_new_one(old: str, new: str) -> None:
    for build in (Sampler.from_config, from_config):
        with pytest.raises(ComponentConfigError, match=f"renamed {new!r}"):
            build({"type": old, "num_steps": 4})


def test_a_kind_is_the_direct_subclass_of_component(isolated_registry: None) -> None:
    class Base(MDLMObjective):
        pass

    @register("test.grandchild")
    class Grandchild(Base):
        pass

    assert registry.registered()[Objective]["test.grandchild"] is Grandchild
    assert Objective.from_config({"type": "test.grandchild"}).__class__ is Grandchild


@pytest.mark.usefixtures("isolated_registry")
def test_the_same_name_may_be_registered_once_per_kind() -> None:
    @register("test.twice")
    class AnObjective(MDLMObjective):
        pass

    @register("test.twice")
    class ASampler(ConfidenceUnmaskingSampler):
        pass

    assert isinstance(Objective.from_config({"type": "test.twice"}), AnObjective)
    sampler = Sampler.from_config({"type": "test.twice", "num_steps": 2})
    assert isinstance(sampler, ASampler)
    # Twice in one kind is still refused.
    with pytest.raises(ValueError, match=r"'test\.twice' is already registered"):

        @register("test.twice")
        class Another(MDLMObjective):
            pass


@pytest.mark.usefixtures("isolated_registry")
def test_a_built_in_name_is_reserved_within_its_kind_only() -> None:
    @register("mdlm")
    class MySampler(ConfidenceUnmaskingSampler):
        pass

    assert Sampler.from_config({"type": "mdlm", "num_steps": 2}).__class__ is MySampler
    assert isinstance(Objective.from_config({"type": "mdlm"}), MDLMObjective)
    with pytest.raises(ValueError, match="'mdlm' is reserved"):

        @register("mdlm")
        class MyObjective(MDLMObjective):
            pass


@pytest.mark.usefixtures("isolated_registry")
def test_a_class_of_two_kinds_cannot_be_registered() -> None:
    class KindA(Component):
        pass

    class KindB(Component):
        pass

    class Both(KindA, KindB):
        pass

    with pytest.raises(TypeError, match=r"KindA.*KindB"):
        register("test.both")(Both)


@pytest.mark.usefixtures("isolated_registry")
def test_a_class_that_is_no_component_cannot_be_registered() -> None:
    class Plain:
        pass

    with pytest.raises(TypeError, match="not a component"):
        register("test.plain")(Plain)


@pytest.mark.usefixtures("isolated_registry")
def test_a_nested_name_is_resolved_by_the_kind_its_parameter_names() -> None:
    # An objective under the name of a built-in time sampler: the objective's
    # time_sampler parameter, annotated TimeSampler, still reads a time sampler.
    @register("uniform")
    class Clash(MDLMObjective):
        pass

    config = to_config(MDLMObjective(UniformTimeSampler(eps=0.01)))
    rebuilt = Objective.from_config(config)
    assert isinstance(rebuilt, MDLMObjective)
    assert isinstance(rebuilt.time_sampler, UniformTimeSampler)
    assert isinstance(Objective.from_config({"type": "uniform"}), Clash)


def test_a_nested_name_of_two_kinds_without_an_annotation_is_refused(
    holder: type,
) -> None:
    with pytest.raises(
        ComponentConfigError,
        match=r"config\.options\[0\]: 'elf' names .* several kinds",
    ):
        from_config({"type": "test.holder", "options": [{"type": "elf"}]})


@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize(
    ("old", "new"),
    [("elf_sampler", "elf"), ("llada_sampler", "llada"), ("dream_sampler", "dream")],
)
def test_a_retired_sampler_name_cannot_be_registered_again(old: str, new: str) -> None:
    with pytest.raises(ValueError, match=f"renamed {new!r}"):

        @register(old)
        class Mine(ConfidenceUnmaskingSampler):
            pass

    # So an old saved configuration still stops with the migration error.
    with pytest.raises(ComponentConfigError, match=f"renamed {new!r}"):
        Sampler.from_config({"type": old, "num_steps": 2})


@pytest.mark.usefixtures("isolated_registry")
def test_a_retired_sampler_name_is_free_in_another_kind() -> None:
    @register("elf_sampler")
    class Mine(MDLMObjective):
        pass

    assert isinstance(Objective.from_config({"type": "elf_sampler"}), Mine)


def _holder_of(annotation: object) -> type:
    """A registered component whose argument ``item`` has ``annotation``."""

    def __init__(self: object, item: object = None) -> None:
        LogLinearInterpolatingSchedule.__init__(self)  # ty: ignore[invalid-argument-type]
        vars(self)["item"] = item

    __init__.__annotations__ = {"item": annotation, "return": None}
    cls = type("Annotated", (LogLinearInterpolatingSchedule,), {"__init__": __init__})
    return register("test.annotated")(cls)


@pytest.mark.usefixtures("isolated_registry")
def test_an_unrelated_unresolvable_annotation_keeps_the_arguments_kind() -> None:
    class Holder(LogLinearInterpolatingSchedule):
        def __init__(
            self,
            item: Sampler | None = None,
            other: "NameOnlyForTypeCheckers | None" = None,  # noqa: F821  # ty: ignore[unresolved-reference]
        ) -> None:
            super().__init__()
            self.item = item
            self.other = other

    register("test.unrelated")(Holder)
    sampler = to_config(ELFSampler(4, gamma=1.5, guidance_scale=3.0))
    built = from_config({"type": "test.unrelated", "item": sampler})
    assert isinstance(vars(built)["item"], ELFSampler)


@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize(
    "annotation",
    [TimeSampler, TimeSampler | None, TimeSampler | TimeGrid],
    ids=["kind", "kind-or-none", "union-of-two-kinds"],
)
def test_a_unique_name_of_another_kind_is_refused_where_the_kind_is_known(
    annotation: object,
) -> None:
    _holder_of(annotation)
    # "masked" is only a process; the argument takes a time sampler (or grid).
    process = {"type": "masked", "schedule": {"type": "log_linear"}, "mask_token_id": 3}
    with pytest.raises(
        ComponentConfigError, match=r"config\.item: 'masked' is a GenerativeProcess"
    ) as caught:
        from_config({"type": "test.annotated", "item": process})
    assert "TimeSampler" in str(caught.value)
    # A name of the annotated kind (either member of a union) is built.
    # "uniform" is also a process; the annotation picks the time sampler.
    built = from_config({"type": "test.annotated", "item": {"type": "uniform"}})
    assert isinstance(vars(built)["item"], UniformTimeSampler)


@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize(
    "annotation",
    [inspect.Parameter.empty, "NotResolvable", object, typing.Any, int | None],
    ids=["missing", "unresolvable", "object", "any", "not-a-component"],
)
def test_without_a_component_annotation_a_unique_name_is_built(
    annotation: object,
) -> None:
    _holder_of(annotation)
    process = {"type": "masked", "schedule": {"type": "log_linear"}, "mask_token_id": 3}
    built = from_config({"type": "test.annotated", "item": process})
    assert isinstance(vars(built)["item"], MaskedDiffusion)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("uniform_time", "uniform"),
        ("logit_normal_time", "logit_normal"),
        ("discrete_time", "discrete"),
    ],
)
def test_an_old_time_sampler_name_is_refused_with_the_new_one(
    old: str, new: str
) -> None:
    for build in (TimeSampler.from_config, from_config):
        with pytest.raises(ComponentConfigError, match=f"renamed {new!r}"):
            build({"type": old})
    # Nested in a saved objective, where the argument's annotation gives the kind.
    with pytest.raises(ComponentConfigError, match=f"renamed {new!r}"):
        Objective.from_config({"type": "mdlm", "time_sampler": {"type": old}})


@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("uniform_time", "uniform"),
        ("logit_normal_time", "logit_normal"),
        ("discrete_time", "discrete"),
    ],
)
def test_a_retired_time_sampler_name_cannot_be_registered_again(
    old: str, new: str
) -> None:
    with pytest.raises(ValueError, match=f"renamed {new!r}"):

        @register(old)
        class Mine(UniformTimeSampler):
            pass


def test_uniform_is_a_process_and_a_time_sampler() -> None:
    process = {"type": "uniform", "schedule": {"type": "log_linear"}, "vocab_size": 4}
    assert isinstance(GenerativeProcess.from_config(process), UniformDiffusion)
    assert isinstance(TimeSampler.from_config({"type": "uniform"}), UniformTimeSampler)
    # Without a kind the name is ambiguous, and the error says how to choose.
    with pytest.raises(
        ComponentConfigError,
        match=r"'uniform' names a component of several kinds "
        r"\(GenerativeProcess, TimeSampler\)",
    ):
        from_config({"type": "uniform"})
    # A saved objective reads its time sampler by the argument's annotation.
    objective = Objective.from_config(to_config(MDLMObjective()))
    assert isinstance(objective.time_sampler, UniformTimeSampler)


# --- Redefinition: the same module and qualified name registered again ---------------

_REDEFINABLE = """
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import register


@register("test.redefined")
class Redefined(MDLMObjective):
    version = VERSION
"""


def _define(version: int, module: str = "__main__") -> type[Objective]:
    """Run the source of a registered class in a fresh namespace of ``module``,
    as re-running a notebook cell does, and return the class it defines."""
    namespace: dict[str, object] = {"__name__": module, "VERSION": version}
    exec(_REDEFINABLE, namespace)
    cls = namespace["Redefined"]
    assert isinstance(cls, type) and issubclass(cls, Objective)
    return cls


@pytest.mark.usefixtures("isolated_registry")
def test_a_redefined_class_replaces_its_registration() -> None:
    first = _define(1)
    second = _define(2)

    assert first is not second
    assert registry.registered()[Objective]["test.redefined"] is second
    rebuilt = Objective.from_config({"type": "test.redefined"})
    assert type(rebuilt) is second
    assert to_config(second())["type"] == "test.redefined"


@pytest.mark.usefixtures("isolated_registry")
def test_a_component_of_the_replaced_class_is_not_written() -> None:
    first = _define(1)
    old = first()
    _define(2)

    with pytest.raises(
        ComponentConfigError, match=r"__main__\.Redefined was redefined"
    ):
        to_config(old)
    with pytest.raises(ComponentConfigError, match="was redefined"):
        old.to_config()


@pytest.mark.usefixtures("isolated_registry")
def test_a_nested_component_of_the_replaced_class_is_not_written() -> None:
    source = """
from dlmkit.registry import register
from dlmkit.schedules import UniformTimeSampler


@register("test.redefined_time")
class RedefinedTime(UniformTimeSampler):
    pass
"""
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(source, namespace)
    old = namespace["RedefinedTime"]
    assert isinstance(old, type)
    objective = MDLMObjective(old())
    exec(source, {"__name__": "__main__"})

    with pytest.raises(
        ComponentConfigError, match=r"MDLMObjective\.time_sampler: .* was redefined"
    ):
        to_config(objective)


@pytest.mark.usefixtures("isolated_registry")
def test_the_old_class_builds_the_new_one_and_says_why_it_differs() -> None:
    first = _define(1)
    _define(2)

    with pytest.raises(ComponentConfigError, match="was redefined"):
        first.from_config({"type": "test.redefined"})


@pytest.mark.usefixtures("isolated_registry")
def test_a_class_of_the_same_name_in_another_module_is_still_refused() -> None:
    _define(1, module="__main__")

    with pytest.raises(ValueError, match=r"'test\.redefined' is already registered"):
        _define(2, module="test_another_module")


@pytest.mark.usefixtures("isolated_registry")
def test_a_module_and_qualified_name_that_only_join_alike_are_refused() -> None:
    # "pkg.sub" + "C" and "pkg" + "sub.C" spell the same dotted path but are
    # different definitions.
    source = """
from dlmkit.objectives import MDLMObjective
from dlmkit.registry import register


@register("test.dotted")
class C(MDLMObjective):
    pass
"""
    exec(source, {"__name__": "pkg.sub"})
    namespace: dict[str, object] = {"__name__": "pkg"}
    exec(
        "from dlmkit.objectives import MDLMObjective\nclass C(MDLMObjective): pass\n",
        namespace,
    )
    other = namespace["C"]
    assert isinstance(other, type)
    other.__qualname__ = "sub.C"

    with pytest.raises(ValueError, match=r"'test\.dotted' is already registered"):
        register("test.dotted")(other)


@pytest.mark.usefixtures("isolated_registry")
def test_a_local_class_defined_again_by_the_same_function_is_a_redefinition() -> None:
    # Two calls of one function define two classes with one module and one
    # qualified name (``make.<locals>.Local``): the same source run twice.
    def make() -> type:
        @register("test.local")
        class Local(MDLMObjective):
            pass

        return Local

    first, second = make(), make()

    assert registry.registered()[Objective]["test.local"] is second
    assert first is not second


@pytest.mark.usefixtures("isolated_registry")
def test_a_reloaded_module_replaces_its_registrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "dlmkit_test_reloaded_component"
    (tmp_path / f"{name}.py").write_text(
        _REDEFINABLE.replace("VERSION", "1"), encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        module = importlib.import_module(name)
        first = module.Redefined
        module = importlib.reload(module)
    finally:
        sys.modules.pop(name, None)

    assert module.Redefined is not first
    assert registry.registered()[Objective]["test.redefined"] is module.Redefined


def test_an_unknown_name_points_to_both_ways_of_loading_a_users_component() -> None:
    with pytest.raises(ComponentConfigError) as raised:
        from_config({"type": "no_such_component"})
    message = str(raised.value)
    assert message.endswith(
        "import the module that registers it first, or share the model together "
        "with that module (see 'Share a model that holds your components' in "
        "the guide 'Try a new method from training')"
    )
