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

from dlmkit._methods.method import BoundMethod, unwrapped
from dlmkit._methods.presets import mdlm_method
from dlmkit.evaluation import HeldOutBatchOneLoss, masked_diffusion_nelbo
from dlmkit.models import DiffusionLanguageModel, TransformerModel
from dlmkit.samplers import MaskedAncestralSampler, StepSampler
from dlmkit.schedules import LinearTimeGrid
from tests.plain.baseline import cases

DROPOUT = 0.3


def network(dropout: float = DROPOUT) -> TransformerModel:
    model = TransformerModel(cases.transformer_network(dropout))
    cases.randomize(model, seed=4)
    return model


def composed_twin(model: TransformerModel) -> DiffusionLanguageModel:
    """The composed MDLM with the same network weights."""
    composed = cases.transformer_mdlm(dropout=model.config.dropout)
    composed.network.load_state_dict(model.state_dict(), strict=True)
    return composed


def modes(module: nn.Module) -> list[tuple[str, bool]]:
    return [(name, m.training) for name, m in module.named_modules()]


def sampler() -> MaskedAncestralSampler:
    return MaskedAncestralSampler(LinearTimeGrid(num_steps=6))


def sample(model: Any, *, step: bool = False) -> tuple[Tensor, int | None]:
    chosen = sampler()
    call = StepSampler(chosen.scheduler(model)).sample if step else chosen.sample
    out = call(
        model, batch_size=3, seq_len=10, generator=torch.Generator().manual_seed(2)
    )
    return out.tokens, out.nfe


def batch() -> dict[str, Tensor]:
    return cases.batches()[0]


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


class _Counter:
    """Counts the calls of a module through ``__call__`` (forward hooks)."""

    def __init__(self, module: nn.Module) -> None:
        self.calls = 0
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module: nn.Module, args: Any, output: Any) -> None:
        self.calls += 1


def _check_routing(wrapper: nn.Module, inner: TransformerModel) -> None:
    """The declarations come from ``inner``, every network call goes
    through ``wrapper.__call__``, the results are those of the bare model,
    and the gradients reach the inner parameters."""
    bound = mdlm_method(mask_token_id=cases.MASK).bind(wrapper)
    assert bound.model is wrapper
    assert bound.network is inner
    assert bound.config is inner.config
    assert bound.device == inner.device
    assert bound.get_input_embeddings() is inner.get_input_embeddings()
    bare = mdlm_method(mask_token_id=cases.MASK).bind(inner)
    expected_tokens, _ = sample(bare)
    state = cases.masked_state(cases.tokens(2, 6, seed=1), seed=2)
    with torch.no_grad():
        expected = bare.predict(state)
    outer, within = _Counter(wrapper), _Counter(inner)
    tokens, nfe = sample(bound)
    assert nfe is not None and outer.calls == within.calls == nfe
    assert torch.equal(tokens, expected_tokens)
    with torch.no_grad():
        prediction = bound.predict(state)
    assert prediction.log_probs is not None and expected.log_probs is not None
    assert torch.equal(prediction.log_probs, expected.log_probs)
    assert outer.calls == within.calls == nfe + 1
    inner.zero_grad(set_to_none=True)
    bound.train()
    loss = bound(**batch(), generator=torch.Generator().manual_seed(3)).loss
    assert outer.calls == within.calls == nfe + 2
    loss.backward()
    assert all(p.grad is not None for p in inner.parameters() if p.requires_grad), (
        "a gradient did not reach the model inside the wrapper"
    )
    outer.handle.remove()
    within.handle.remove()


def test_a_data_parallel_model_is_called_through_its_wrapper() -> None:
    inner = network(dropout=0.0)
    wrapper = DataParallel(inner)
    assert wrapper.device_ids == []  # no GPU: DataParallel calls its module
    _check_routing(wrapper, inner)


def test_a_wrapper_that_skips_its_hooks_would_be_seen() -> None:
    # The counters tell a call through __call__ from one through forward or
    # module: forward hooks run only for __call__.
    inner = network(dropout=0.0)
    wrapper = DataParallel(inner)
    outer = _Counter(wrapper)
    inputs = {"input_ids": cases.tokens(1, 4, seed=0), "timestep": torch.tensor([0.5])}
    wrapper.forward(**inputs)
    wrapper.module(**inputs)
    assert outer.calls == 0
    wrapper(**inputs)
    assert outer.calls == 1


def test_a_peft_model_is_called_through_its_wrapper() -> None:
    peft = pytest.importorskip("peft")
    inner = network(dropout=0.0)
    adapted = peft.get_peft_model(
        inner, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["qkv", "attn_out"])
    )
    # get_peft_model keeps the model and injects the adapters into it.
    assert adapted.get_base_model() is inner
    assert unwrapped(adapted) is inner
    _check_routing(adapted, inner)
    # The adapters (still zero in B) are trained: their gradients flow.
    assert all(
        p.grad is not None for n, p in adapted.named_parameters() if "lora_" in n
    )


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
    _check_routing(wrapper, inner)


def test_wrappers_inside_wrappers_are_removed() -> None:
    inner = network(dropout=0.0)
    assert unwrapped(DataParallel(DataParallel(inner))) is inner
    assert unwrapped(inner) is inner


def test_the_device_is_the_inner_models() -> None:
    inner = network()
    bound = mdlm_method(mask_token_id=cases.MASK).bind(DataParallel(inner))
    assert bound.device == inner.device == torch.device("cpu")
    meta = TransformerModel(cases.transformer_network()).to("meta")
    assert mdlm_method(mask_token_id=cases.MASK).bind(meta).device.type == "meta"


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
