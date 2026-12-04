"""The component registry: every component is rebuilt from its registered name
and JSON arguments, and the rebuilt one behaves like the original."""

import json
import math
import subprocess
import sys
from collections.abc import Callable, Iterator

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
    D3PMObjective,
    ELFObjective,
    ELFState,
    GaussianX0Objective,
    MDLMObjective,
    Objective,
    ScoreEntropyObjective,
)
from dlmkit.parameterizations import (
    LogScoreParameterization,
    Parameterization,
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
from dlmkit.registry import ComponentConfigError, from_config, register, to_config
from dlmkit.samplers import (
    AnalyticScoreSampler,
    ConfidenceUnmaskingSampler,
    DreamSampler,
    ELFSampler,
    GaussianAncestralSampler,
    GaussianODESampler,
    InterpolatingAncestralSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    Sampler,
)
from dlmkit.schedules import (
    CosineGaussianSchedule,
    DiscreteTimeSampler,
    GaussianSchedule,
    InterpolatingSchedule,
    LinearGaussianSchedule,
    LinearTimeGrid,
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
    monkeypatch.setattr(registry, "_BY_NAME", dict(registry._BY_NAME))
    monkeypatch.setattr(registry, "_BY_CLASS", dict(registry._BY_CLASS))
    yield


# --- Every built-in component, with arguments other than the defaults ---------------


def _built_in_examples() -> dict[str, object]:
    return {
        "log_linear": LogLinearInterpolatingSchedule(eps=0.01),
        "cosine_gaussian": CosineGaussianSchedule(),
        "linear_gaussian": LinearGaussianSchedule(noise_scale=2.0),
        "uniform_time": UniformTimeSampler(eps=0.02, independent_strata=True),
        "logit_normal_time": LogitNormalTimeSampler(
            mean=0.5, std=0.7, low_discrepancy=False
        ),
        "discrete_time": DiscreteTimeSampler(50, low_discrepancy=False),
        "linear_time_grid": LinearTimeGrid(8, t_start=0.9, t_end=0.0),
        "masked": MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK),
        "uniform": UniformDiffusion(LogLinearInterpolatingSchedule(), VOCAB),
        "gaussian": GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        "subs": SUBSParameterization(),
        "softmax": SoftmaxParameterization(),
        "log_score": LogScoreParameterization(scale_by_noise=True),
        "x0": X0Parameterization(),
        "velocity": VelocityParameterization(),
        "mdlm": MDLMObjective(UniformTimeSampler(eps=0.01, low_discrepancy=False)),
        "d3pm": D3PMObjective(num_steps=20, aux_weight=0.5),
        "score_entropy": ScoreEntropyObjective(
            LogitNormalTimeSampler(), score_from="log_score"
        ),
        "gaussian_x0": GaussianX0Objective(0.5, weighting="velocity"),
        "elf": ELFObjective(decode_probability=0.5, mask_padding_in_denoiser=False),
        "masked_ancestral": MaskedAncestralSampler(
            LinearTimeGrid(4, t_end=0.01), sampling_dtype="float64", final_step="argmax"
        ),
        "confidence_unmasking": ConfidenceUnmaskingSampler(3),
        "interpolating_ancestral": InterpolatingAncestralSampler(
            LinearTimeGrid(4, t_end=0.0)
        ),
        "analytic_score": AnalyticScoreSampler(
            LinearTimeGrid(4, t_end=1e-5),
            sampling_dtype="float32",
            final_step="denoise",
        ),
        "gaussian_ancestral": GaussianAncestralSampler(
            LinearTimeGrid(4), float64_posterior=True
        ),
        "gaussian_ode": GaussianODESampler(LinearTimeGrid(4, t_end=0.0), method="heun"),
        "elf_sampler": ELFSampler(4, gamma=1.0, guidance_scale=2.0),
        "llada_sampler": LLaDASampler(
            8, block_length=4, temperature=0.5, remasking="random", cfg_scale=1.0
        ),
        "dream_sampler": DreamSampler(
            8,
            eps=0.01,
            algorithm="entropy",
            temperature=0.2,
            top_p=0.95,
            top_k=None,
            algorithm_temperature=0.5,
        ),
    }


def _round_trip(component: object) -> object:
    config = to_config(component)
    # Through JSON text: the configuration holds JSON values only.
    rebuilt = from_config(json.loads(json.dumps(config, allow_nan=False)))
    assert type(rebuilt) is type(component)
    assert to_config(rebuilt) == config
    return rebuilt


def test_every_built_in_component_has_an_example() -> None:
    built_in = {
        name
        for name, cls in registry.registered().items()
        if cls.__module__.startswith("dlmkit.")
    }
    assert built_in == set(_built_in_examples())


@pytest.mark.parametrize("name", sorted(_built_in_examples()))
def test_round_trip_keeps_the_registered_name_and_arguments(name: str) -> None:
    component = _built_in_examples()[name]
    assert to_config(component)["type"] == name
    _round_trip(component)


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


def _objective_values(objective: Objective) -> list[Tensor]:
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
    "name",
    # A sampler's behaviour needs a model; tests/samplers/test_samplers.py
    # samples with a rebuilt sampler.
    sorted(
        name
        for name, component in _built_in_examples().items()
        if not isinstance(component, Sampler)
    ),
)
def test_the_rebuilt_component_behaves_like_the_original(name: str) -> None:
    component = _built_in_examples()[name]
    rebuilt = _round_trip(component)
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
            "type": "uniform_time",
            "eps": 0.001,
            "low_discrepancy": True,
            "independent_strata": False,
        },
    }


def test_a_component_without_arguments() -> None:
    assert to_config(SUBSParameterization()) == {"type": "subs"}
    assert isinstance(from_config({"type": "subs"}), SUBSParameterization)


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
    with pytest.raises(ComponentConfigError, match="not a GenerativeProcess"):
        GenerativeProcess.from_config({"type": "log_linear"})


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
                "type": "uniform",
                "schedule": {"type": "cosine_gaussian"},
                "vocab_size": VOCAB,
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
    assert "test.shifted" in registry.registered()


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
    assert registry.registered()["log_linear"] is LogLinearInterpolatingSchedule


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
    cls = type("Odd", (), {"__init__": init})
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
        name: cls.__module__
        for name, cls in registry.registered().items()
        if cls.__module__.startswith("dlmkit.")
    }
    assert set(built_in) == set(registry._BUILTIN_NAMES)
    for name, module in built_in.items():
        assert module.startswith(registry._BUILTIN_NAMES[name] + ".")


def test_a_built_in_name_is_reserved_before_the_built_ins_are_imported() -> None:
    code = (
        "import sys\n"
        "from dlmkit.registry import from_config, register\n"
        "class Mine:\n"
        "    def __init__(self, mask_token_id=0):\n"
        "        self.mask_token_id = mask_token_id\n"
        "try:\n"
        "    register('masked')(Mine)\n"
        "except ValueError as error:\n"
        "    print('refused', 'reserved' in str(error))\n"
        "print('dlmkit.processes' in sys.modules)\n"
        "built = from_config({'type': 'masked', 'mask_token_id': 3,"
        " 'schedule': {'type': 'log_linear'}})\n"
        "print(type(built).__module__)"
    )
    assert _run(code).split() == ["refused", "True", "False", "dlmkit.processes.masked"]


def test_a_built_in_name_is_reserved_after_the_built_ins_are_imported() -> None:
    class Mine:
        def __init__(self, eps: float = 0.0) -> None:
            self.eps = eps

    with pytest.raises(ValueError, match="'log_linear' is reserved"):
        register("log_linear")(Mine)


@pytest.mark.usefixtures("isolated_registry")
def test_concurrent_registrations_leave_consistent_indexes() -> None:
    import threading

    classes = [type(f"C{i}", (), {}) for i in range(200)]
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
    for name, cls in registry._BY_NAME.items():
        assert registry._BY_CLASS[cls] == name
    for cls in classes:
        assert registry._BY_NAME[registry._BY_CLASS[cls]] is cls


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
