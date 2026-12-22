"""``DiffusionMethod``: the components of a method outside the model, the
checks when it is bound and when a component is swapped, and the presets.

The presets give the components and the sampler of today's ``mdlm_config``
and ``llada_config`` (compared through their configurations), without a
network: the mask token of MDLM has no default, since it came from the
network's vocabulary."""

import contextlib
import copy
from typing import Any

import pytest
import torch
from torch import nn

from dlmkit._methods import method as method_module
from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import (
    llada_method,
    llada_sampler,
    mdlm_method,
    mdlm_sampler,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DiffusionLanguageModel,
    TransformerConfig,
    TransformerModel,
    llada_config,
    mdlm_config,
)
from dlmkit.objectives import (
    D3PMObjective,
    GaussianCrossEntropyObjective,
    InferenceOnlyObjective,
    MDLMObjective,
)
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import (
    LinearGaussianSchedule,
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState
from tests.support.bound_methods import TableSchedule, table_of

VOCAB = 32
MASK = VOCAB - 1
PARTS = ("process", "parameterization", "objective")


def network(vocab_size: int = VOCAB, **options: Any) -> TransformerModel:
    torch.manual_seed(0)
    config = TransformerConfig(
        vocab_size=vocab_size, hidden_size=16, num_layers=1, num_heads=2, **options
    )
    return TransformerModel(config)


def state() -> DiffusionState:
    x = torch.tensor([[1, MASK, 3, MASK], [MASK, 5, 6, 7]])
    return DiffusionState(x=x, t=torch.tensor([0.5, 0.25]))


def batch() -> dict[str, torch.Tensor]:
    return {"input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])}


# --- the module and its components ---------------------------------------------


def test_the_components_are_its_child_modules() -> None:
    method = mdlm_method(mask_token_id=MASK)
    assert isinstance(method, nn.Module)
    assert [name for name, _ in method.named_children()] == list(PARTS)
    for name in PARTS:
        assert method._modules[name] is getattr(method, name)
    assert method.time_input == "t"
    assert not hasattr(method, "representation")


@pytest.mark.parametrize("name", PARTS)
def test_a_component_is_read_only(name: str) -> None:
    method = mdlm_method(mask_token_id=MASK)
    before = getattr(method, name)
    with pytest.raises(AttributeError, match=r"swap"):
        setattr(method, name, copy.deepcopy(before))
    assert getattr(method, name) is before


def test_a_component_of_the_wrong_kind_is_refused() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), MASK)
    with pytest.raises(TypeError, match="parameterization must be a Parameterization"):
        DiffusionMethod(process, MDLMObjective(), MDLMObjective())  # ty: ignore[invalid-argument-type] - the wrong kind on purpose


def test_an_unknown_time_input_is_refused() -> None:
    with pytest.raises(ValueError, match="time_input must be one of"):
        DiffusionMethod(
            MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), MASK),
            SUBSParameterization(),
            MDLMObjective(),
            time_input="sigma",
        )


def test_nothing_has_generate() -> None:
    method = mdlm_method(mask_token_id=MASK)
    bound = method.bind(network())
    assert not hasattr(method, "generate")
    assert not hasattr(bound, "generate")


# --- bind and loss ----------------------------------------------------------------


def test_bind_gives_the_bound_object() -> None:
    method = mdlm_method(mask_token_id=MASK)
    model = network()
    bound = method.bind(model)
    assert type(bound) is BoundMethod
    assert bound.model is model
    assert bound.method is method


def test_only_bind_builds_a_bound_object() -> None:
    method = mdlm_method(mask_token_id=MASK)
    with pytest.raises(TypeError, match=r"method\.bind\(model\)"):
        BoundMethod(method, network())


def test_bind_refuses_what_is_not_a_module() -> None:
    method = mdlm_method(mask_token_id=MASK)
    with pytest.raises(TypeError, match=r"nn\.Module"):
        method.bind(object())  # ty: ignore[invalid-argument-type] - not a module on purpose


def test_bind_checks_the_model_each_time() -> None:
    # The same method binds a model whose vocabulary holds its mask token
    # and refuses one whose vocabulary does not, whatever came before.
    method = mdlm_method(mask_token_id=MASK)
    small = network(vocab_size=MASK)
    message = f"mask_token_id {MASK}, outside \\[0, {MASK}\\)"
    for _ in range(2):
        method.bind(network())
        with pytest.raises(IncompatibleComponentsError, match=message):
            method.bind(small)
        with pytest.raises(IncompatibleComponentsError, match=message):
            method.loss(small, batch(), generator=torch.Generator().manual_seed(0))


def test_bind_and_loss_check_on_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    original = method_module.check_assembly

    def counting(**arguments: Any) -> None:
        calls.append(arguments)
        original(**arguments)

    monkeypatch.setattr(method_module, "check_assembly", counting)
    method = mdlm_method(mask_token_id=MASK)
    model = network()
    method.bind(model)
    method.loss(model, batch(), generator=torch.Generator().manual_seed(0))
    method.loss(model, batch(), generator=torch.Generator().manual_seed(0))
    assert len(calls) == 3
    for arguments in calls:
        assert arguments["network"] is model
        assert arguments["representation"] is None
        assert arguments["time_input"] == "t"
        for name in PARTS:
            assert arguments[name] is getattr(method, name)


def test_the_check_is_the_composed_models() -> None:
    # bind runs the composed model's check: what the composed model refuses
    # at construction (here a mask token outside the network's vocabulary),
    # bind refuses with the same message.
    config = mdlm_config(
        network=TransformerConfig(
            vocab_size=MASK, hidden_size=16, num_layers=1, num_heads=2
        ),
        mask_token_id=MASK,
    )
    with pytest.raises(IncompatibleComponentsError) as composed:
        DiffusionLanguageModel(config)
    with pytest.raises(IncompatibleComponentsError) as bound:
        mdlm_method(mask_token_id=MASK).bind(network(vocab_size=MASK))
    assert str(bound.value) == str(composed.value)


def test_loss_is_the_bound_objects_output() -> None:
    method = mdlm_method(mask_token_id=MASK)
    model = network()
    out = method.loss(model, batch(), generator=torch.Generator().manual_seed(1))
    again = method.bind(model)(**batch(), generator=torch.Generator().manual_seed(1))
    assert torch.equal(out.loss, again.loss)
    assert out.metrics.keys() == again.metrics.keys()


def test_a_method_that_needs_a_representation_is_refused_with_the_model() -> None:
    # The objective needs a representation, which a DiffusionMethod does
    # not hold; the method can be built, and binding it (or computing its
    # loss) fails, with the same error each way.
    method = DiffusionMethod(
        GaussianDiffusion(LinearGaussianSchedule()),
        SoftmaxParameterization(),
        GaussianCrossEntropyObjective(0.0),
    )
    model = network()
    with pytest.raises(IncompatibleComponentsError, match="representation") as bound:
        method.bind(model)
    with pytest.raises(IncompatibleComponentsError) as loss:
        method.loss(model, batch(), generator=torch.Generator().manual_seed(0))
    assert str(loss.value) == str(bound.value)


def test_an_inference_only_method_predicts_and_refuses_the_loss() -> None:
    method = mdlm_method(mask_token_id=MASK, objective=InferenceOnlyObjective())
    model = network()
    composed = DiffusionLanguageModel(
        mdlm_config(network=model.config, objective=InferenceOnlyObjective())
    )
    composed.network.load_state_dict(model.state_dict())
    bound = method.bind(model)
    with torch.no_grad():
        prediction = bound.predict(state())
        expected = composed.predict(state())
    assert prediction.log_probs is not None and expected.log_probs is not None
    assert torch.equal(prediction.log_probs, expected.log_probs)
    with pytest.raises(ValueError) as composed_error:
        composed(**batch(), generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError) as bound_error:
        method.loss(model, batch(), generator=torch.Generator().manual_seed(0))
    assert str(bound_error.value) == str(composed_error.value)
    assert "inference only" in str(bound_error.value)


# --- swap -------------------------------------------------------------------------


def _configs(method: DiffusionMethod) -> dict[str, Any]:
    return {name: to_config(getattr(method, name)) for name in PARTS}


def test_swap_returns_a_copy_and_leaves_the_original() -> None:
    method = mdlm_method(mask_token_id=MASK)
    parts = {name: getattr(method, name) for name in PARTS}
    configs = _configs(method)
    model = network()
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    method.bind(model)
    objective = MDLMObjective()
    swapped = method.swap(objective=objective)
    assert swapped is not method
    assert type(swapped) is DiffusionMethod
    # The copy owns a copy of the replacement too.
    assert swapped.objective is not objective
    assert to_config(swapped.objective) == to_config(objective)
    for name in ("process", "parameterization"):
        # The unchanged components are copies, so that the two methods are
        # independent.
        assert getattr(swapped, name) is not parts[name]
        assert to_config(getattr(swapped, name)) == configs[name]
    for name in PARTS:
        assert getattr(method, name) is parts[name]
    assert _configs(method) == configs
    assert swapped.time_input == method.time_input
    state_dict = model.state_dict()
    assert all(torch.equal(state_dict[k], v) for k, v in weights.items())


def modes(module: nn.Module) -> list[tuple[str, bool]]:
    return [(name, m.training) for name, m in module.named_modules()]


@pytest.mark.parametrize("training", [True, False])
def test_the_new_component_takes_the_methods_mode(training: bool) -> None:
    method = mdlm_method(mask_token_id=MASK).train(training)
    objective = MDLMObjective().train(not training)
    swapped = method.swap(objective=objective)
    assert swapped.objective.training == training
    assert all(module.training == training for module in method.modules())
    # The supplied component keeps its mode: only the copy's is set.
    assert all(module.training != training for module in objective.modules())


def test_swap_changes_neither_the_original_nor_a_supplied_component() -> None:
    # The original's own component, supplied back in another mode than the
    # method's, and a component of another method.
    method = mdlm_method(mask_token_id=MASK).train()
    method.objective.eval()
    donor = mdlm_method(mask_token_id=MASK).eval()
    before, donor_before = modes(method), modes(donor)
    again = method.swap(objective=method.objective)
    other = method.swap(process=donor.process, parameterization=donor.parameterization)
    assert modes(method) == before
    assert modes(donor) == donor_before
    assert again.objective.training
    assert other.process.training and other.parameterization.training
    # The unchanged component keeps its own mode in the copy.
    assert not other.objective.training
    for result in (again, other):
        shared = {id(m) for m in result.modules()} & {
            id(m) for m in (*method.modules(), *donor.modules())
        }
        assert not shared


def test_swap_refuses_an_unknown_name_or_kind() -> None:
    method = mdlm_method(mask_token_id=MASK)
    with pytest.raises(TypeError, match="swap\\(\\) replaces"):
        method.swap(network=network())
    with pytest.raises(TypeError, match="objective must be a Objective"):
        method.swap(objective=SUBSParameterization())


def test_swap_checks_the_components() -> None:
    # The absorbing D3PM objective needs a schedule with eps = 0.
    method = mdlm_method(mask_token_id=MASK)
    configs = _configs(method)
    with pytest.raises(IncompatibleComponentsError, match="eps = 0"):
        method.swap(objective=D3PMObjective(16))
    assert _configs(method) == configs
    swapped = mdlm_method(
        mask_token_id=MASK, schedule=LogLinearInterpolatingSchedule(eps=0.0)
    ).swap(objective=D3PMObjective(16))
    assert isinstance(swapped.objective, D3PMObjective)


def test_swap_checks_the_total_noise() -> None:
    method = DiffusionMethod(
        MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), MASK),
        SUBSParameterization(),
        MDLMObjective(),
        time_input="total_noise",
    )
    with pytest.raises(IncompatibleComponentsError, match="finite total noise"):
        method.swap(
            process=MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        )


def test_swap_refuses_a_representation_requirement_too() -> None:
    # A DiffusionMethod holds no representation, so swap's component check
    # already refuses an objective that needs one.
    method = DiffusionMethod(
        GaussianDiffusion(LinearGaussianSchedule()),
        SoftmaxParameterization(),
        InferenceOnlyObjective(),
    )
    with pytest.raises(IncompatibleComponentsError, match="representation"):
        method.swap(objective=GaussianCrossEntropyObjective(0.0))


def test_a_swapped_method_binds_with_the_new_components() -> None:
    method = mdlm_method(mask_token_id=MASK)
    model = network()
    swapped = method.swap(objective=MDLMObjective())
    composed = DiffusionLanguageModel(
        mdlm_config(network=model.config, objective=MDLMObjective())
    )
    composed.network.load_state_dict(model.state_dict())
    out = swapped.loss(model, batch(), generator=torch.Generator().manual_seed(2))
    expected = composed(**batch(), generator=torch.Generator().manual_seed(2))
    assert torch.equal(out.loss, expected.loss)


# --- presets ------------------------------------------------------------------------


def test_mdlm_method_needs_the_mask_token() -> None:
    with pytest.raises(TypeError, match="mask_token_id"):
        mdlm_method()  # ty: ignore[missing-argument] - missing on purpose


def test_mdlm_method_has_the_components_of_mdlm_config() -> None:
    config = mdlm_config(vocab_size=VOCAB)
    method = mdlm_method(mask_token_id=MASK)
    assert _configs(method) == {name: getattr(config, name) for name in PARTS}
    assert method.time_input == config.time_input == "t"


def test_mdlm_method_takes_a_schedule_and_an_objective() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-4)
    objective = MDLMObjective(UniformTimeSampler(eps=1e-4))
    config = mdlm_config(vocab_size=VOCAB, schedule=schedule, objective=objective)
    method = mdlm_method(mask_token_id=MASK, schedule=schedule, objective=objective)
    assert _configs(method) == {name: getattr(config, name) for name in PARTS}
    assert method.objective is objective


def test_llada_method_has_the_components_of_llada_config() -> None:
    config = llada_config()
    method = llada_method()
    assert _configs(method) == {name: getattr(config, name) for name in PARTS}
    assert method.time_input == config.time_input == "t"
    other = llada_method(mask_token_id=5, objective=MDLMObjective())
    assert to_config(other.process)["mask_token_id"] == 5
    assert to_config(other.objective) == to_config(MDLMObjective())


def test_the_preset_samplers_are_the_configurations_samplers() -> None:
    assert to_config(mdlm_sampler()) == mdlm_config(vocab_size=VOCAB).sampler
    assert to_config(llada_sampler()) == llada_config().sampler
    assert to_config(mdlm_sampler()) == to_config(
        MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")
    )


def test_each_preset_call_builds_new_objects() -> None:
    first, second = mdlm_method(mask_token_id=MASK), mdlm_method(mask_token_id=MASK)
    for name in PARTS:
        assert getattr(first, name) is not getattr(second, name)
    assert mdlm_sampler() is not mdlm_sampler()


# --- the device of the total-noise check -----------------------------------------


def total_noise_method() -> DiffusionMethod:
    return DiffusionMethod(
        MaskedDiffusion(TableSchedule(), MASK),
        SUBSParameterization(),
        MDLMObjective(),
        time_input="total_noise",
    )


def _no_autocast(*args: object, **kwargs: object) -> contextlib.nullcontext:
    return contextlib.nullcontext()


def test_the_total_noise_check_follows_the_schedules_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A check on a hard-coded device would give the schedule a time on
    # another device than its buffer, which it refuses (as an operation on
    # an accelerator's buffer and a CPU tensor would). The meta device
    # stands in for an accelerator; autocast, which the check disables, has
    # no meta backend, so it is left out here.
    monkeypatch.setattr(torch, "autocast", _no_autocast)
    model = network()
    method = total_noise_method()
    schedule = method.process.schedule
    assert isinstance(schedule, TableSchedule)
    method.bind(model)
    assert schedule.devices == [torch.device("cpu")]
    on_meta = total_noise_method().to("meta")
    on_meta.bind(model)
    swapped = on_meta.swap(objective=MDLMObjective())
    meta = torch.device("meta")
    assert devices(on_meta) == [meta]
    # The copy holds a copy of the record, then its own check.
    assert devices(swapped) == [meta, meta]
    for checked in (on_meta, swapped):
        # Nothing was moved: the method stays on meta, the model on the CPU.
        assert table_of(checked).device.type == "meta"
    assert all(p.device.type == "cpu" for p in model.parameters())


# --- the total-noise check runs once per method ------------------------------------


def devices(method: DiffusionMethod) -> list[torch.device]:
    """The devices of the times the method's ``TableSchedule`` was given."""
    schedule = method.process.schedule
    assert isinstance(schedule, TableSchedule)
    return schedule.devices


def refused_method() -> DiffusionMethod:
    # eps = 0 gives an infinite total noise at t = 1.
    return DiffusionMethod(
        MaskedDiffusion(TableSchedule(eps=0.0), MASK),
        SUBSParameterization(),
        MDLMObjective(),
        time_input="total_noise",
    )


def test_the_schedule_is_evaluated_once_for_every_bind_and_loss() -> None:
    method = total_noise_method()
    model = network()
    for _ in range(3):
        method.bind(model)
        method.loss(model, batch(), generator=torch.Generator().manual_seed(0))
    # The check evaluates the schedule at one time, t = 1; the loss itself
    # evaluates it at the times of its rows.
    schedule = method.process.schedule
    assert isinstance(schedule, TableSchedule)
    assert batch()["input_ids"].shape[0] > 1
    assert schedule.shapes.count((1,)) == 1


def test_the_network_is_checked_at_every_bind_after_the_schedule_check() -> None:
    method = total_noise_method()
    method.bind(network())
    with pytest.raises(IncompatibleComponentsError, match="mask_token_id 31"):
        method.bind(network(vocab_size=MASK))
    assert len(devices(method)) == 1


def test_a_refused_method_keeps_refusing_with_the_same_error() -> None:
    method = refused_method()
    messages = []
    for _ in range(3):
        with pytest.raises(
            IncompatibleComponentsError, match="finite total noise"
        ) as e:
            method.bind(network())
        messages.append(str(e.value))
    with pytest.raises(IncompatibleComponentsError, match="finite total noise"):
        method.loss(network(), batch())
    # The loss is refused at the check, before it evaluates the schedule.
    assert len(set(messages)) == 1
    assert len(devices(method)) == 1


@pytest.mark.parametrize("how", ["deepcopy", "pickle"])
def test_a_copy_keeps_the_outcome_of_the_check(how: str) -> None:
    import pickle

    def duplicate(method: DiffusionMethod) -> DiffusionMethod:
        if how == "deepcopy":
            return copy.deepcopy(method)
        return pickle.loads(pickle.dumps(method))

    checked = total_noise_method()
    checked.bind(network())
    copied = duplicate(checked)
    copied.bind(network())
    assert len(devices(copied)) == 1  # the record copied with it, nothing new
    refused = refused_method()
    with pytest.raises(IncompatibleComponentsError):
        refused.bind(network())
    copied = duplicate(refused)
    with pytest.raises(IncompatibleComponentsError, match="finite total noise"):
        copied.bind(network())
    assert len(devices(copied)) == 1


def test_swap_evaluates_no_live_schedule_and_checks_the_copy() -> None:
    method = total_noise_method()
    donor = total_noise_method()
    supplied = MaskedDiffusion(TableSchedule(), MASK)
    swapped = method.swap(objective=MDLMObjective())
    from_donor = method.swap(process=donor.process)
    from_supplied = method.swap(process=supplied)
    for live in (method, donor):
        assert devices(live) == []
    assert isinstance(supplied.schedule, TableSchedule)
    assert supplied.schedule.devices == []
    for result in (swapped, from_donor, from_supplied):
        # The copy is checked at swap, once, and not again at bind.
        assert len(devices(result)) == 1
        result.bind(network())
        assert len(devices(result)) == 1


def test_a_refused_swap_evaluates_no_live_schedule() -> None:
    method = total_noise_method()
    refused = refused_method()
    with pytest.raises(IncompatibleComponentsError, match="finite total noise"):
        method.swap(process=refused.process)
    assert devices(refused) == []
    assert devices(method) == []
