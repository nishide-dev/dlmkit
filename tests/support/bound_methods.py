"""The small Transformer, the sampling call and the routing check that the
tests of a bound method share (``tests/methods`` and the PEFT extra)."""

from typing import Any

import torch
from torch import Tensor, nn

from dlmkit.methods.method import DiffusionMethod
from dlmkit.methods.presets import mdlm_method
from dlmkit.models import TransformerModel
from dlmkit.samplers import MaskedAncestralSampler, StepSampler
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from tests.baseline import inputs, weighted

DROPOUT = 0.3


def network(dropout: float = DROPOUT) -> TransformerModel:
    """The baseline's small Transformer with seeded random weights."""
    model = weighted.transformer_mdlm(seed=4, dropout=dropout).network
    assert isinstance(model, TransformerModel)
    return model


def sample(model: Any, *, step: bool = False) -> tuple[Tensor, int | None]:
    """Masked ancestral sampling (6 steps, 3 rows of 10), fixed generator:
    the tokens and the number of model calls."""
    chosen = MaskedAncestralSampler(LinearTimeGrid(num_steps=6))
    call = (
        StepSampler(chosen.scheduler_bound(model)).sample_bound
        if step
        else chosen.sample_bound
    )
    out = call(
        model, batch_size=3, seq_len=10, generator=torch.Generator().manual_seed(2)
    )
    return out.tokens, out.nfe


def batch() -> dict[str, Tensor]:
    return inputs.batches()[0]


class Counter:
    """Counts the calls of a module through ``__call__`` (forward hooks)."""

    def __init__(self, module: nn.Module) -> None:
        self.calls = 0
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module: nn.Module, args: Any, output: Any) -> None:
        self.calls += 1


def check_routing(wrapper: nn.Module, inner: TransformerModel) -> None:
    """Bind ``wrapper`` to MDLM and check that the declarations come from
    ``inner``, every network call goes through ``wrapper.__call__``, the
    results are those of the bare model, and the gradients reach the inner
    parameters."""
    bound = mdlm_method(mask_token_id=inputs.MASK).bind(wrapper)
    assert bound.model is wrapper
    assert bound.network is inner
    assert bound.config is inner.config
    assert bound.device == inner.device
    assert bound.get_input_embeddings() is inner.get_input_embeddings()
    bare = mdlm_method(mask_token_id=inputs.MASK).bind(inner)
    expected_tokens, _ = sample(bare)
    state = inputs.masked_state(inputs.tokens(2, 6, seed=1), seed=2)
    with torch.no_grad():
        expected = bare.predict(state)
    outer, within = Counter(wrapper), Counter(inner)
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


class TableSchedule(LogLinearInterpolatingSchedule):
    """The log-linear schedule scaled by a buffer, ``table``; it records the
    device and the shape of every time it is given (``devices``,
    ``shapes``) and refuses a time on
    another device than its buffer, as an operation between the two would.

    On the meta device, a stand-in for an accelerator that needs no GPU, it
    computes the value on the CPU, so that a check can read it."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__(eps=eps)
        self.register_buffer("table", torch.ones(3))
        self.devices: list[torch.device] = []
        self.shapes: list[tuple[int, ...]] = []

    def one_minus_alpha(self, t: Tensor) -> Tensor:
        self.devices.append(t.device)
        self.shapes.append(tuple(t.shape))
        table = self.get_buffer("table")
        if t.device != table.device:
            raise RuntimeError(
                f"the time is on {t.device}, the table on {table.device}"
            )
        if t.device.type == "meta":
            return super().one_minus_alpha(
                torch.ones(t.shape, dtype=t.dtype, device="cpu")
            )
        return super().one_minus_alpha(t) * table[0]


def table_of(method: DiffusionMethod) -> Tensor:
    """The buffer of the method's ``TableSchedule``."""
    schedule = method.process.schedule
    assert isinstance(schedule, TableSchedule)
    return schedule.get_buffer("table")
