"""``BoundMethod`` as an ``nn.Module``: it holds the objects given to
``bind`` without copying them or changing their owners, adds no tensor
twice to a ``state_dict``, lets samplers and evaluation switch its modules to
eval mode and restore them (also after an exception), reads the
declarations from the model inside a wrapper and calls the network through
the wrapper's ``__call__``."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.distributed.distributed_c10d import (
    destroy_process_group,
    init_process_group,
)
from torch.nn.parallel import DataParallel, DistributedDataParallel

from dlmkit._methods.method import BoundMethod, DiffusionMethod, unwrapped
from dlmkit._methods.presets import mdlm_method
from dlmkit.evaluation import HeldOutBatchOneLoss, masked_diffusion_nelbo
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, TransformerModel
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from tests.plain.baseline import cases
from tests.support.bound_methods import (
    Counter,
    TableSchedule,
    check_routing,
    network,
    sample,
    table_of,
)


def composed_twin(model: TransformerModel) -> DiffusionLanguageModel:
    """The composed MDLM with the same network weights."""
    composed = cases.transformer_mdlm(dropout=model.config.dropout)
    composed.network.load_state_dict(model.state_dict(), strict=True)
    return composed


def modes(module: nn.Module) -> list[tuple[str, bool]]:
    return [(name, m.training) for name, m in module.named_modules()]


# --- children, owners, state_dict ----------------------------------------------------


def test_the_children_are_the_objects_given() -> None:
    model = network()
    method = mdlm_method(mask_token_id=cases.MASK)
    bound = method.bind(model)
    assert isinstance(bound, nn.Module)
    children = dict(bound.named_children())
    assert list(children) == ["model", "method"]
    assert children["model"] is model
    assert children["method"] is method
    assert bound.network is model
    assert bound.process is method.process
    assert bound.parameterization is method.parameterization
    assert bound.objective is method.objective
    assert bound.representation is None


def test_binding_changes_no_owner() -> None:
    model = network()
    method = mdlm_method(mask_token_id=cases.MASK)
    before_method = dict(method.named_children())
    before_model = dict(model.named_children())
    bound = method.bind(model)
    method.bind(model)
    assert dict(method.named_children()) == before_method
    for name, child in before_method.items():
        assert method._modules[name] is child
    assert dict(model.named_children()) == before_model
    # The components are reached through the method, not held by the bound
    # object itself; the network is a property, not a child.
    assert set(bound._modules) == {"model", "method"}
    assert "network" not in bound._modules
    assert "process" not in bound._modules


def test_the_state_dict_holds_each_tensor_once() -> None:
    model = network()
    bound = mdlm_method(mask_token_id=cases.MASK).bind(model)
    keys = list(bound.state_dict())
    assert len(keys) == len(set(keys))
    assert keys == [f"model.{name}" for name in model.state_dict()]
    assert all(key.startswith(("model.", "method.")) for key in keys)
    assert len(list(bound.parameters())) == len(list(model.parameters()))
    wrapped = mdlm_method(mask_token_id=cases.MASK).bind(DataParallel(model))
    assert list(wrapped.state_dict()) == [
        f"model.module.{name}" for name in model.state_dict()
    ]


# --- modes -------------------------------------------------------------------------


@pytest.mark.parametrize("step", [False, True], ids=["loop", "step"])
def test_sampling_a_training_model_is_the_composed_models_and_restores_modes(
    step: bool,
) -> None:
    model = network().train()
    bound = mdlm_method(mask_token_id=cases.MASK).bind(model)
    # A mixture of modes, to see each one restored.
    model.backbone.blocks[0].eval()
    bound.method.objective.eval()
    before = modes(bound)
    composed = composed_twin(model).train()
    tokens, nfe = sample(bound, step=step)
    expected_tokens, expected_nfe = sample(composed, step=step)
    assert torch.equal(tokens, expected_tokens)
    assert nfe == expected_nfe
    assert modes(bound) == before


def test_evaluating_a_training_model_is_the_composed_models_and_restores_modes() -> (
    None
):
    model = network().train()
    bound = mdlm_method(mask_token_id=cases.MASK).bind(model)
    before = modes(bound)
    composed = composed_twin(model).train()
    ids = cases.tokens(3, 8, seed=6)

    def bound_of(model: Any) -> Tensor:
        return masked_diffusion_nelbo(
            model,
            ids,
            num_time_samples=2,
            num_replicates=2,
            generator=torch.Generator().manual_seed(7),
        ).per_sequence

    assert torch.equal(bound_of(bound), bound_of(composed))
    assert modes(bound) == before
    task = HeldOutBatchOneLoss(ids.tolist(), num_replicates=2)
    examples = task.examples()

    def held_out(model: Any) -> list[dict[str, float]]:
        scores = task.score_with_model(
            model, examples, generator=torch.Generator().manual_seed(8)
        )
        return [dict(row) for row in scores.per_example]

    assert held_out(bound) == held_out(composed)
    assert modes(bound) == before


@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
def test_the_bound_object_takes_the_models_mode(training: bool) -> None:
    # The composed model's own flag is its mode: the bound object's is the
    # model's, set on the bound object alone.
    model = network().train(training)
    model.backbone.blocks[0].train(not training)
    method = mdlm_method(mask_token_id=cases.MASK)
    method.objective.eval()
    before = (modes(model), modes(method))
    bound = method.bind(model)
    assert bound.training is training
    assert (modes(model), modes(method)) == before


def test_sampling_and_evaluating_an_eval_model_restore_every_mode() -> None:
    model = network().eval()
    bound = mdlm_method(mask_token_id=cases.MASK).bind(model)
    # A mixture of modes, to see each one restored.
    model.head.train()
    bound.method.process.train()
    before = modes(bound)
    assert before[0] == ("", False)
    sample(bound)
    assert modes(bound) == before
    masked_diffusion_nelbo(
        bound,
        cases.tokens(3, 8, seed=6),
        num_time_samples=2,
        num_replicates=2,
        generator=torch.Generator().manual_seed(7),
    )
    assert modes(bound) == before


class _Interrupted(Exception):
    pass


def test_an_exception_in_the_sampler_restores_the_modes() -> None:
    model = network().train()
    bound = mdlm_method(mask_token_id=cases.MASK).bind(model)
    model.head.eval()
    before = modes(bound)
    calls: list[bool] = []

    def interrupt(module: nn.Module, args: Any, output: Any) -> None:
        # Sampling runs in eval mode.
        calls.append(all(not m.training for m in bound.modules()))
        if len(calls) == 3:
            raise _Interrupted

    handle = model.register_forward_hook(interrupt)
    with pytest.raises(_Interrupted):
        sample(bound)
    handle.remove()
    assert calls == [True, True, True]
    assert modes(bound) == before


# --- wrappers ---------------------------------------------------------------------


def test_a_data_parallel_model_is_called_through_its_wrapper() -> None:
    inner = network(dropout=0.0)
    wrapper = DataParallel(inner)
    assert wrapper.device_ids == []  # no GPU: DataParallel calls its module
    check_routing(wrapper, inner)


def test_a_wrapper_that_skips_its_hooks_would_be_seen() -> None:
    # The counters tell a call through __call__ from one through forward or
    # module: forward hooks run only for __call__.
    inner = network(dropout=0.0)
    wrapper = DataParallel(inner)
    outer = Counter(wrapper)
    inputs = {"input_ids": cases.tokens(1, 4, seed=0), "timestep": torch.tensor([0.5])}
    wrapper.forward(**inputs)
    wrapper.module(**inputs)
    assert outer.calls == 0
    wrapper(**inputs)
    assert outer.calls == 1


@pytest.fixture
def process_group(tmp_path: Path) -> Iterator[None]:
    """A one-process gloo group, destroyed afterwards."""
    environment = {"MASTER_ADDR": "127.0.0.1"}
    saved = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        yield
    finally:
        destroy_process_group()
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.mark.usefixtures("process_group")
def test_a_distributed_model_is_called_through_its_wrapper() -> None:
    inner = network(dropout=0.0)
    wrapper = DistributedDataParallel(inner)
    check_routing(wrapper, inner)


def test_wrappers_inside_wrappers_are_removed() -> None:
    inner = network(dropout=0.0)
    assert unwrapped(DataParallel(DataParallel(inner))) is inner
    assert unwrapped(inner) is inner


def test_the_device_is_the_inner_models() -> None:
    inner = network()
    bound = mdlm_method(mask_token_id=cases.MASK).bind(DataParallel(inner))
    assert bound.device == inner.device == torch.device("cpu")


def test_a_model_without_weights_has_no_device_to_run_on() -> None:
    """On the meta device, without an Accelerate hook that names another: the
    error says so, and a sampler raises it before it builds a canvas."""
    composed = cases.transformer_mdlm(seed=0).to("meta")
    network = TransformerModel(cases.transformer_network()).to("meta")
    bound = mdlm_method(mask_token_id=cases.MASK).bind(network)
    with pytest.raises(
        IncompatibleComponentsError, match="no device to run TransformerModel on"
    ):
        _ = bound.device
    sampler = MaskedAncestralSampler(LinearTimeGrid(2))
    for model in (bound, composed):
        with pytest.raises(IncompatibleComponentsError, match="no device to run"):
            sampler.sample(model, batch_size=1, seq_len=4)


def test_the_bound_object_is_a_child_like_any_module() -> None:
    # A bound object held by a training module is moved and switched with it.
    holder = nn.Module()
    model = network()
    holder.bound = mdlm_method(mask_token_id=cases.MASK).bind(model)
    holder.eval()
    assert not model.training
    assert isinstance(holder.bound, BoundMethod)
    holder.to(torch.float64)
    assert all(p.dtype == torch.float64 for p in model.parameters())


# --- tensors held by the method ------------------------------------------------------


def buffered_method() -> DiffusionMethod:
    """MDLM whose schedule holds a buffer (``TableSchedule``)."""
    return mdlm_method(mask_token_id=cases.MASK, schedule=TableSchedule())


def test_the_state_dict_of_a_method_with_tensors() -> None:
    model = network()
    method = buffered_method()
    own = list(method.state_dict())
    assert own == ["process.schedule.table"]
    first, second = method.bind(model), method.bind(model)
    expected = [f"model.{k}" for k in model.state_dict()] + [f"method.{k}" for k in own]
    # Repeated bindings add nothing to the model or the method.
    assert list(first.state_dict()) == list(second.state_dict()) == expected
    assert list(method.state_dict()) == own
    assert list(model.state_dict()) == [k.removeprefix("model.") for k in expected[:-1]]
    holder = nn.Module()
    holder.first, holder.second = first, second
    # parameters() counts each tensor once, however many bindings hold it.
    assert len(list(holder.parameters())) == len(list(model.parameters()))


def test_a_tensor_shared_by_the_model_and_the_method_is_under_both_names() -> None:
    # As in any nn.Module, state_dict names a tensor once per path to it.
    model = network()
    method = buffered_method()
    table = table_of(method)
    model.register_buffer("table", table)
    state_dict = method.bind(model).state_dict()
    shared = (state_dict["model.table"], state_dict["method.process.schedule.table"])
    assert shared[0].data_ptr() == shared[1].data_ptr() == table.data_ptr()


# --- devices and dtypes ------------------------------------------------------------


def test_binding_moves_nothing() -> None:
    model = network().to(torch.float64)
    method = buffered_method()
    method.bind(model)
    assert all(p.dtype == torch.float64 for p in model.parameters())
    assert table_of(method).dtype == torch.float32


def test_moving_the_model_leaves_the_method_moving_the_bound_object_moves_both() -> (
    None
):
    model = network()
    method = buffered_method()
    bound = method.bind(model)
    model.to("meta")
    assert next(bound.parameters()).device.type == "meta"
    assert table_of(method).device.type == "cpu"
    bound.to("meta")
    assert table_of(method).device.type == "meta"
    assert all(p.device.type == "meta" for p in model.parameters())


def test_a_compiled_model_is_not_unwrapped() -> None:
    # torch.compile's wrapper is not among the wrappers bind removes: its
    # declarations are read from the wrapper's class.
    model = network()
    compiled = torch.compile(model)
    assert isinstance(compiled, nn.Module)
    assert unwrapped(compiled) is compiled
    assert unwrapped(compiled) is not model
