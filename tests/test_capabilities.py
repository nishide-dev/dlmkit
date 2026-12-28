"""The capabilities that networks and processes declare, what objectives and
samplers require of them, and the refusals at assembly and when sampling
starts."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import BoundMethod, mdlm_method
from dlmkit.methods.method import DiffusionMethod
from dlmkit.models import MDLM, SEDD, MDLMConfig, TransformerConfig, TransformerModel
from dlmkit.models.ddit.configuration_published_ddit import SEDDConfig
from dlmkit.objectives import MDLMObjective
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion, UniformDiffusion
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import (
    NETWORK_CAPABILITIES,
    PROCESS_CAPABILITIES,
    check_capabilities,
)
from dlmkit.registry import register, to_config
from dlmkit.samplers import MaskedAncestralSampler, StepSampler
from dlmkit.schedules import (
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
)
from tests.baseline import weighted
from tests.support import bound_families


class _Consumer:
    def __init__(self, network: object = (), process: object = ()) -> None:
        self.requires_network = network
        self.requires_process = process


def _Network(capabilities: object = ()) -> object:
    """A stand-in network whose class declares ``capabilities``."""
    return type("_Network", (), {"capabilities": capabilities})()


def _Process(capabilities: object = ()) -> object:
    """A stand-in process whose class declares ``capabilities``."""
    return type("_Process", (), {"capabilities": capabilities})()


def test_the_capability_names() -> None:
    assert NETWORK_CAPABILITIES == (
        "attention_structure",
        "clean_tokens",
        "log_snr",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
        "self_condition",
        "target_time",
    )
    assert PROCESS_CAPABILITIES == ("positionwise_time",)


def test_what_is_declared_satisfies_what_is_required() -> None:
    check_capabilities(
        _Consumer(("attention_structure", "position_ids"), ("positionwise_time",)),
        network=_Network(("position_ids", "attention_structure")),
        process=_Process(("positionwise_time",)),
    )
    # A consumer that requires nothing fits anything, even no network.
    check_capabilities(object(), network=None, process=object())


def test_a_missing_network_capability_is_named() -> None:
    with pytest.raises(IncompatibleComponentsError) as caught:
        check_capabilities(
            _Consumer(("attention_structure", "position_ids")),
            network=_Network(("position_ids",)),
            process=_Process(),
        )
    message = str(caught.value)
    assert "_Consumer" in message and "_Network" in message
    assert "attention_structure" in message and "requires_network" in message


def test_a_model_without_a_network_lacks_every_network_capability() -> None:
    with pytest.raises(IncompatibleComponentsError, match="no network"):
        check_capabilities(
            _Consumer(("position_ids",)), network=None, process=_Process()
        )


def test_a_missing_process_capability_is_named() -> None:
    with pytest.raises(IncompatibleComponentsError) as caught:
        check_capabilities(
            _Consumer(process=("positionwise_time",)),
            network=_Network(),
            process=_Process(),
        )
    message = str(caught.value)
    assert "positionwise_time" in message and "requires_process" in message
    assert "_Process" in message


@pytest.mark.parametrize(
    ("consumer", "network", "process"),
    [
        (_Consumer("position_ids"), _Network(), _Process()),
        (_Consumer(process=["positionwise_time"]), _Network(), _Process()),
        (_Consumer(("position_ids",)), _Network("position_ids"), _Process()),
        (
            _Consumer(process=("positionwise_time",)),
            _Network(),
            _Process(("positionwise_time", 1)),
        ),
    ],
)
def test_a_declaration_that_is_not_a_tuple_of_names_is_a_type_error(
    consumer: object, network: object, process: object
) -> None:
    with pytest.raises(TypeError, match="tuple"):
        check_capabilities(consumer, network=network, process=process)


@pytest.mark.parametrize(
    ("consumer", "network", "process"),
    [
        (_Consumer(("attention_mask",)), _Network(), _Process()),
        (_Consumer(process=("position_ids",)), _Network(), _Process()),
        (_Consumer(("position_ids",)), _Network(("flash",)), _Process()),
        (
            _Consumer(process=("positionwise_time",)),
            _Network(),
            _Process(("attention_structure",)),
        ),
    ],
)
def test_an_unknown_capability_name_is_a_value_error(
    consumer: object, network: object, process: object
) -> None:
    with pytest.raises(ValueError, match="not a known"):
        check_capabilities(consumer, network=network, process=process)


# --- what the built-in components declare --------------------------------------


@pytest.mark.parametrize(
    "process",
    [
        MaskedDiffusion(LogLinearInterpolatingSchedule(), 7),
        UniformDiffusion(LogLinearInterpolatingSchedule(), 8),
        GaussianDiffusion(LinearGaussianSchedule()),
    ],
)
def test_the_built_in_processes_declare_a_time_per_position(process: Any) -> None:
    assert process.capabilities == ("positionwise_time",)


def test_the_built_in_objectives_and_samplers_require_nothing_new() -> None:
    for component in (MDLMObjective(), MaskedAncestralSampler(LinearTimeGrid(4))):
        assert not hasattr(component, "requires_network")
        assert not hasattr(component, "requires_process")


# --- refusal at assembly, on swap and when sampling starts ---------------------


@register("test_capabilities_needs_structure")
class NeedsStructure(MDLMObjective):
    """An objective that would build states with an attention structure."""

    requires_network = ("attention_structure", "position_ids")


@register("test_capabilities_needs_positionwise_time")
class NeedsPositionwiseTime(MDLMObjective):
    """An objective that would build states with a time per position."""

    requires_network = ("positionwise_time",)
    requires_process = ("positionwise_time",)


@register("test_capabilities_process_without_positionwise_time")
class _ProcessWithoutPositionwiseTime(MaskedDiffusion):
    """A process written before a time per position existed."""

    capabilities: tuple[str, ...] = ()


SIZES: dict[str, Any] = {
    "vocab_size": 16,
    "hidden_dim": 16,
    "n_blocks": 1,
    "n_heads": 2,
    "cond_dim": 8,
}


def _method(**components: Any) -> DiffusionMethod:
    return mdlm_method(mask_token_id=15).swap(**components)


def _configurations(method: DiffusionMethod) -> dict[str, Any]:
    """Every field of the method's components, and its time input."""
    parts = ("process", "parameterization", "objective")
    configs: dict[str, Any] = {name: to_config(getattr(method, name)) for name in parts}
    return configs | {"time_input": method.time_input}


def _tiny() -> MDLM:
    return MDLM(MDLMConfig(**SIZES))


def test_a_time_conditioned_ddit_is_refused_for_a_time_per_position() -> None:
    method = _method(objective=NeedsPositionwiseTime())
    method.bind(_tiny())  # the network that reads no time takes one

    with pytest.raises(IncompatibleComponentsError, match="positionwise_time"):
        method.bind(SEDD(SEDDConfig(**SIZES)))


def test_a_process_that_does_not_declare_a_time_per_position_is_refused() -> None:
    process = _ProcessWithoutPositionwiseTime(LogLinearInterpolatingSchedule(), 15)

    with pytest.raises(IncompatibleComponentsError) as caught:
        _method(process=process, objective=NeedsPositionwiseTime()).bind(_tiny())
    assert "requires_process" in str(caught.value)


def test_a_refused_combination_leaves_the_method_unchanged() -> None:
    process = _ProcessWithoutPositionwiseTime(LogLinearInterpolatingSchedule(), 15)
    method = _method(process=process)
    model = method.bind(_tiny())  # fine: MDLM requires nothing of it
    before = _configurations(method)

    with pytest.raises(IncompatibleComponentsError, match="requires_process"):
        method.swap(objective=NeedsPositionwiseTime()).bind(_tiny())
    assert _configurations(method) == before
    assert _configurations(model.method) == before
    assert type(model.objective) is MDLMObjective


@register("test_capabilities_process_with_unknown")
class _ProcessWithUnknownCapability(MaskedDiffusion):
    """A process that declares a name the library does not know."""

    capabilities = ("positionwise_time", "insertion")


@register("test_capabilities_process_with_other_meaning")
class _MaskedWithOtherMeaning(MaskedDiffusion):
    capabilities = 3  # ty: ignore[invalid-assignment] - the malformed declaration under test


@pytest.mark.parametrize("objective", [MDLMObjective, NeedsPositionwiseTime])
def test_an_unknown_process_capability_is_refused_at_assembly_whatever_the_objective(
    objective: type[MDLMObjective],
) -> None:
    method = _method(objective=objective())
    before = _configurations(method)
    process = _ProcessWithUnknownCapability(LogLinearInterpolatingSchedule(), 15)

    with pytest.raises(ValueError) as caught:
        method.swap(process=process).bind(_tiny())
    assert str(caught.value) == (
        "_ProcessWithUnknownCapability.capabilities names 'insertion', which is "
        "not a known process capability (positionwise_time)"
    )
    assert _configurations(method) == before

    with pytest.raises(ValueError, match="_ProcessWithUnknownCapability"):
        DiffusionMethod(process, method.parameterization, method.objective).bind(
            _tiny()
        )


def test_a_malformed_process_declaration_is_refused_at_assembly() -> None:
    process = _MaskedWithOtherMeaning(LogLinearInterpolatingSchedule(), 15)
    with pytest.raises(TypeError, match=r"_MaskedWithOtherMeaning\.capabilities"):
        _method(process=process).bind(_tiny())


def test_the_capability_check_names_the_process_class() -> None:
    with pytest.raises(ValueError) as caught:
        check_capabilities(
            _Consumer(process=("positionwise_time",)),
            network=_Network(),
            process=_Process(("attention_structure",)),
        )
    assert str(caught.value).startswith("_Process.capabilities names")


def test_every_built_in_process_declares_known_capabilities() -> None:
    from dlmkit.registry import registered

    built_in = {
        name: cls
        for name, cls in registered()[GenerativeProcess].items()
        if cls.__module__.startswith("dlmkit.")
    }
    assert "masked" in built_in
    for name, cls in built_in.items():
        declared = cls.__dict__.get("capabilities", ())
        assert isinstance(declared, tuple), name
        assert set(declared) <= set(PROCESS_CAPABILITIES), name


class _NeedsStructureSampler(MaskedAncestralSampler):
    requires_network = ("attention_structure",)


class _Scheduler:
    """A step-form scheduler that declares a network requirement."""

    requires_network = ("attention_structure",)
    timesteps = torch.ones(1)

    def set_timesteps(
        self, num_inference_steps: Any = None, device: Any = None
    ) -> None:
        pass

    def step(
        self, model_output: Tensor, timestep: Tensor, sample: Tensor, **_: Any
    ) -> Any:
        raise AssertionError("never reached")


def test_a_sampler_requirement_is_checked_when_sampling_starts() -> None:
    # Dream with its published shift of the output declares no structure.
    model = bound_families.bound("dream")
    sampler = _NeedsStructureSampler(LinearTimeGrid(2))

    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        sampler.sample_bound(model, batch_size=1, seq_len=4)
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        StepSampler(_Scheduler()).sample_bound(model, batch_size=1, seq_len=4)


# --- which networks declare what ------------------------------------------------


def _rebound(model: BoundMethod, objective: MDLMObjective) -> BoundMethod:
    """The same network bound to its method with another objective."""
    return model.method.swap(objective=objective).bind(model.model)


def test_the_ddit_without_time_conditioning_declares_all_three() -> None:
    model = _method(objective=NeedsPositionwiseTime()).bind(_tiny())
    assert model.network.capabilities == (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
    )
    _rebound(model, NeedsStructure())


def test_the_time_conditioned_networks_declare_structure_and_positions() -> None:
    transformer = TransformerModel(
        TransformerConfig(vocab_size=16, hidden_size=16, num_layers=1, num_heads=2)
    )
    for network in (SEDD(SEDDConfig(**SIZES)), transformer):
        model = _method(objective=NeedsStructure()).bind(network)
        assert model.network.capabilities == ("attention_structure", "position_ids")


# The ports declare the three capabilities of the layout; the Nemotron and
# unshifted Dream ports also the cache of a clean prefix, under the rotary
# embeddings of their small configurations ("yarn" and "default").
LAYOUT = ("attention_structure", "position_ids", "positionwise_time")
WITH_CACHE = (*LAYOUT, "prefix_cache")


def test_the_nemotron_port_declares_all_four() -> None:
    model = _rebound(bound_families.bound("nemotron"), NeedsStructure())
    assert model.network.capabilities == WITH_CACHE
    _rebound(model, NeedsPositionwiseTime())


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (lambda: bound_families.bound("llada"), WITH_CACHE),
        (lambda: weighted.dream(1, shift=False), WITH_CACHE),
    ],
    ids=["llada", "dream_unshifted"],
)
def test_llada_and_unshifted_dream_declare_the_layout(
    build: Callable[[], BoundMethod], expected: tuple[str, ...]
) -> None:
    model = _rebound(build(), NeedsStructure())
    assert model.network.capabilities == expected
    _rebound(model, NeedsPositionwiseTime())


def test_dream_with_the_published_shift_declares_only_a_time_per_position() -> None:
    # It does not read the time, so it accepts one per position (and ignores
    # it); the output at a position is the network's output at the position
    # before it, which a structure or positions given for each position
    # would not describe.
    model = bound_families.bound("dream")
    config: Any = model.config
    assert config.shift_logits
    assert model.network.capabilities == ("positionwise_time",)
    _rebound(model, NeedsPositionwiseTime())
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        _rebound(model, NeedsStructure())
    config.shift_logits = False
    _rebound(model, NeedsStructure())


def test_elf_reads_the_time_per_row_and_declares_only_self_conditioning() -> None:
    from dlmkit.models import ELF

    assert ELF.capabilities == ("self_condition",)


# --- the reserved names, on components written before they existed --------------


class _ProcessWithBuffer(GenerativeProcess):
    """A 0.1.4-style process that registers a buffer named capabilities."""

    def __init__(self, buffer: bool = True) -> None:
        super().__init__()
        if buffer:
            self.register_buffer("capabilities", torch.zeros(1))
        self.inner = MaskedDiffusion(LogLinearInterpolatingSchedule(), 15)
        self.schedule = self.inner.schedule
        self.mask_token_id = 15

    def corrupt(self, x0: Any, t: Any, **options: Any) -> Any:
        return self.inner.corrupt(x0, t, **options)

    def sample_prior(self, shape: Any, **options: Any) -> Any:
        return self.inner.sample_prior(shape, **options)


class _ProcessWithOtherMeaning(_ProcessWithBuffer):
    capabilities = 3  # ty: ignore[invalid-assignment] - another meaning, from before 0.2.0

    def __init__(self) -> None:
        super().__init__(buffer=False)


def test_the_bases_add_no_attribute_names() -> None:
    from dlmkit.models._network import DiffusionPreTrainedModel
    from dlmkit.objectives.base import Objective
    from dlmkit.processes.base import GenerativeProcess
    from dlmkit.samplers.base import Sampler

    for base, names in (
        (GenerativeProcess, ("capabilities",)),
        (DiffusionPreTrainedModel, ("capabilities",)),
        (Objective, ("requires_network", "requires_process")),
        (Sampler, ("requires_network", "requires_process")),
    ):
        for name in names:
            assert not hasattr(base, name), (base.__name__, name)


def test_a_process_with_a_buffer_named_capabilities_works_as_before() -> None:
    process = _ProcessWithBuffer()
    assert isinstance(process.capabilities, torch.Tensor)
    check_capabilities(MDLMObjective(), network=None, process=process)
    with pytest.raises(IncompatibleComponentsError, match="declares no capabilities"):
        check_capabilities(
            _Consumer(process=("positionwise_time",)), network=None, process=process
        )


def test_another_meaning_of_capabilities_matters_only_when_something_is_required() -> (
    None
):
    process = _ProcessWithOtherMeaning()
    check_capabilities(MDLMObjective(), network=None, process=process)
    with pytest.raises(TypeError, match="tuple"):
        check_capabilities(
            _Consumer(process=("positionwise_time",)), network=None, process=process
        )


def test_a_network_with_a_buffer_named_capabilities_works_as_before() -> None:
    from dlmkit.models._network import DiffusionPreTrainedModel
    from dlmkit.models.ddit.configuration_ddit import DDiTConfig

    class OldNetwork(DiffusionPreTrainedModel):
        config_class = DDiTConfig

        def __init__(self, config: DDiTConfig) -> None:
            super().__init__(config)
            self.register_buffer("capabilities", torch.zeros(1))

        def forward(self, input_ids: Any = None, **_: Any) -> Any:
            return input_ids

    network = OldNetwork(
        DDiTConfig(vocab_size=8, hidden_size=8, num_layers=1, num_heads=1)
    )
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), 7)
    check_capabilities(MDLMObjective(), network=network, process=process)
    with pytest.raises(IncompatibleComponentsError, match="declares no capabilities"):
        check_capabilities(
            _Consumer(("attention_structure",)), network=network, process=process
        )
