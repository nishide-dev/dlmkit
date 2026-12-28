"""Block diffusion's two-stream input against the construction it had before
it was built from the general two-stream structure.

The previous construction is written out below as its specification: the
structure from the block ids (``M_BD``, ``M_OBC``, ``M_BC``, nothing from
clean to noisy) and the state built from it. The tests compare it with the
current one exactly, in the same process: the structure over a grid of
lengths and block sizes, every field of the state over layouts and dtypes,
and, end to end, the objective and the block likelihood bound run once with
the current builder and once with the previous one, from the same weights
and generator state. The objective with its default options (and with
those options given explicitly) is also compared with the previous loss
written out below, draw by draw.
"""

import math
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit._time_shapes import read_times
from dlmkit.evaluation import masked_diffusion_nelbo
from dlmkit.functional.block import block_diffusion_structure, block_masked_nll
from dlmkit.functional.masked import mdlm_weight
from dlmkit.methods import BoundMethod, bd3lm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import (
    BlockDiffusionObjective,
    keep_context,
    scored_positions,
    two_stream_state,
)
from dlmkit.objectives import block_diffusion as block_diffusion_module
from dlmkit.schedules import ClippedUniformTimeSampler, UniformTimeSampler
from dlmkit.types import DiffusionState

V, MASK = 32, 31


def previous_structure(length: int, block_size: int) -> Tensor:
    block = torch.arange(length) // block_size
    query, key = block[:, None], block[None, :]
    noisy_noisy = query == key
    noisy_clean = key < query
    clean_clean = key <= query
    top = torch.cat([noisy_noisy, noisy_clean], dim=1)
    bottom = torch.cat([torch.zeros_like(clean_clean), clean_clean], dim=1)
    return torch.cat([top, bottom], dim=0)[None, None]


def previous_state(
    xt: Tensor, x0: Tensor, t: Tensor, attention_mask: Tensor | None, block_size: int
) -> DiffusionState:
    length = x0.shape[1]
    return DiffusionState(
        x=torch.cat([xt, x0], dim=1),
        t=torch.cat([t, torch.zeros_like(t)], dim=1),
        attention_mask=(
            None
            if attention_mask is None
            else torch.cat([attention_mask, attention_mask], dim=1)
        ),
        attention_structure=previous_structure(length, block_size),
        position_ids=torch.cat([torch.arange(length), torch.arange(length)])[None],
    )


def _assert_identical(actual: object, expected: object) -> None:
    if expected is None:
        assert actual is None
        return
    assert isinstance(actual, Tensor) and isinstance(expected, Tensor)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("length", "block_size"),
    [(1, 1), (4, 1), (4, 2), (4, 4), (6, 3), (8, 2), (12, 4), (16, 16), (24, 8)],
)
def test_the_structure_is_the_previous_one(length: int, block_size: int) -> None:
    _assert_identical(
        block_diffusion_structure(length, block_size),
        previous_structure(length, block_size),
    )


def _inputs(
    length: int, layout: str, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    g = torch.Generator().manual_seed(0)
    x0 = torch.randint(0, MASK, (3, length), generator=g)
    t = torch.rand(3, length, generator=g, dtype=dtype)
    xt = x0.masked_fill(torch.rand(3, length, generator=g) < 0.5, MASK)
    mask = None
    if "padded" in layout:
        mask = torch.ones(3, length, dtype=torch.bool)
        mask[1, -3:] = False
        mask[2, -length // 2 :] = False
        xt = torch.where(mask, xt, x0)
    if "context" in layout:
        xt[:, :2] = x0[:, :2]
    return xt, x0, t, mask


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(("length", "block_size"), [(16, 1), (16, 4), (12, 6)])
@pytest.mark.parametrize("layout", ["plain", "padded", "context", "padded_context"])
def test_the_state_is_the_previous_one(
    dtype: torch.dtype, length: int, block_size: int, layout: str
) -> None:
    xt, x0, t, mask = _inputs(length, layout, dtype)
    current = two_stream_state(
        xt, x0, t, mask, block_diffusion_structure(length, block_size)
    )
    previous = previous_state(xt, x0, t, mask, block_size)
    for name in (
        "x",
        "t",
        "attention_mask",
        "total_noise",
        "attention_structure",
        "position_ids",
        "self_condition",
    ):
        _assert_identical(getattr(current, name), getattr(previous, name))


def _model(
    block_size: int, objective: BlockDiffusionObjective | None = None
) -> BoundMethod:
    config = DDiTConfig(
        vocab_size=V,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
    )
    model = DDiTModel(config).eval()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.3)
    method = bd3lm_method(mask_token_id=MASK, block_size=block_size, time_range=None)
    if objective is not None:
        method = method.swap(objective=objective)
    return method.bind(model)


def _batch(length: int) -> dict[str, Tensor]:
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, MASK, (3, length), generator=g)
    mask = torch.ones(3, length, dtype=torch.bool)
    mask[1, -3:] = False
    labels = ids.clone()
    labels[:, :2] = -100
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def _use_previous_builder(
    monkeypatch: pytest.MonkeyPatch, block_size: int, calls: list[int]
) -> None:
    """Replace the builder that the objective and the bound look up with the
    previous construction, counting its calls."""

    def builder(
        xt: Tensor,
        x0: Tensor,
        t: Tensor,
        attention_mask: Tensor | None,
        structure: Tensor,
    ) -> DiffusionState:
        calls.append(1)
        return previous_state(xt, x0, t, attention_mask, block_size)

    monkeypatch.setattr(block_diffusion_module, "two_stream_state", builder)


@pytest.mark.parametrize(
    ("length", "block_size", "time_sampler"),
    [(16, 4, None), (12, 6, ClippedUniformTimeSampler(0.3, 0.8))],
)
def test_the_objective_equals_the_previous_one(
    monkeypatch: pytest.MonkeyPatch,
    length: int,
    block_size: int,
    time_sampler: ClippedUniformTimeSampler | None,
) -> None:
    def run() -> tuple[float, dict[str, float], Tensor]:
        model = _model(block_size, BlockDiffusionObjective(block_size, time_sampler))
        generator = torch.Generator().manual_seed(2)
        output = model(**_batch(length), generator=generator)
        metrics = {k: float(v) for k, v in output.metrics.items()}
        return float(output.loss.detach()), metrics, generator.get_state()

    current = run()
    calls: list[int] = []
    with monkeypatch.context() as patch:
        _use_previous_builder(patch, block_size, calls)
        previous = run()
    assert calls, "the objective did not use the replaced builder"
    assert current[0] == previous[0]
    assert current[1] == previous[1]
    assert torch.equal(current[2], previous[2])


@pytest.mark.parametrize(("length", "block_size"), [(16, 4), (12, 6)])
def test_the_block_bound_equals_the_previous_one(
    monkeypatch: pytest.MonkeyPatch, length: int, block_size: int
) -> None:
    def run() -> tuple[float, float, Tensor, Tensor]:
        model = _model(block_size)
        batch = _batch(length)
        generator = torch.Generator().manual_seed(3)
        bound = masked_diffusion_nelbo(
            model.model,
            batch["input_ids"],
            batch["attention_mask"],
            method=model.method,
            num_time_samples=4,
            num_replicates=2,
            generator=generator,
            block_size=block_size,
        )
        return (
            bound.value,
            bound.standard_error,
            bound.per_sequence,
            generator.get_state(),
        )

    current = run()
    calls: list[int] = []
    with monkeypatch.context() as patch:
        _use_previous_builder(patch, block_size, calls)
        previous = run()
    assert calls, "the bound did not use the replaced builder"
    assert current[0] == previous[0]
    assert current[1] == previous[1]
    assert torch.equal(current[2], previous[2])
    assert torch.equal(current[3], previous[3])


def previous_loss(
    model: BoundMethod,
    x0: Tensor,
    attention_mask: Tensor | None,
    target_mask: Tensor | None,
    block_size: int,
    sampler: Any,
    generator: torch.Generator,
    resample: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """The previous objective: one time per block from the sampler, a
    permutation of the cells (with more than one block per row), the
    corruption at each block's time with the context restored, with
    ``resample`` the redraws of every block whose masked fraction of its
    eligible positions is outside the sampler's range (until none is), one
    prediction on the two-stream input, each block's masked NLL weighted by
    the schedule, divided by the number of scored tokens."""
    process: Any = model.process
    batch, length = x0.shape
    num_blocks = length // block_size
    scored = scored_positions(attention_mask, target_mask)
    num_tokens = x0.numel() if scored is None else int(scored.sum())
    drawn = sampler.sample(batch * num_blocks, device=x0.device, generator=generator)
    if num_blocks > 1:
        order = torch.randperm(batch * num_blocks, generator=generator)
        drawn = drawn[order]
    _, read = read_times({"t": drawn.view(batch, num_blocks)}, batch, num_blocks)
    t_blocks = read["t"].reshape(batch, num_blocks)
    t = t_blocks.repeat_interleave(block_size, dim=1)
    xt = process.corrupt(x0, t, attention_mask=attention_mask, generator=generator)
    xt = keep_context(DiffusionState(x=xt.state.x, t=t), x0, target_mask).x
    if resample:
        eligible = torch.ones_like(x0, dtype=torch.bool) if scored is None else scored
        counts = eligible.view(batch, -1, block_size).sum(-1).double()
        while True:
            masked = (xt == process.mask_token_id) & eligible
            fraction = masked.view(batch, -1, block_size).sum(-1).double()
            fraction = fraction / counts.clamp(min=1)
            outside = (counts > 0) & (
                (fraction < sampler.low) | (fraction > sampler.high)
            )
            if not bool(outside.any()):
                break
            fresh = process.corrupt(
                x0, t, attention_mask=attention_mask, generator=generator
            ).state.x
            fresh = keep_context(DiffusionState(x=fresh, t=t), x0, target_mask).x
            xt = torch.where(outside.repeat_interleave(block_size, dim=1), fresh, xt)
    log_probs = model.predict(
        previous_state(xt, x0, t, attention_mask, block_size)
    ).log_probs
    assert log_probs is not None
    block_nll = block_masked_nll(
        log_probs[:, :length], x0, xt, process.mask_token_id, block_size, scored
    )
    schedule = process.schedule
    weight = mdlm_weight(schedule.alpha(t_blocks), schedule.alpha_prime(t_blocks))
    loss = (weight.reshape(batch, num_blocks) * block_nll).sum() / num_tokens
    diffusion_loss = loss.detach()
    return loss, {
        "diffusion_loss": diffusion_loss,
        "diffusion_loss_bits": diffusion_loss / math.log(2),
    }


DEFAULTS = {
    "clean_stream": "block_causal",
    "time_per": "block",
    "ar_weight": 0,
    "diffusion_weight": 1,
}


@pytest.mark.parametrize(
    "explicit", [{}, DEFAULTS, {"ar_weight": 0.0, "diffusion_weight": 1.0}]
)
@pytest.mark.parametrize(
    ("length", "block_size", "sampler", "resample"),
    [
        (16, 4, UniformTimeSampler(eps=1e-3, independent_strata=True), False),
        (12, 6, ClippedUniformTimeSampler(0.3, 0.8), False),
        (16, 16, UniformTimeSampler(eps=1e-3, independent_strata=True), False),
        (16, 4, ClippedUniformTimeSampler(0.2, 1.0), True),
        (12, 6, ClippedUniformTimeSampler(0.3, 0.8), True),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_default_options_are_the_previous_objective(
    explicit: dict[str, Any],
    length: int,
    block_size: int,
    sampler: Any,
    resample: bool,
    dtype: torch.dtype,
) -> None:
    objective = BlockDiffusionObjective(block_size, sampler, resample, **explicit)
    model = _model(block_size, objective).to(dtype)
    batch = _batch(length)
    target_mask = batch["labels"] != -100
    current_generator = torch.Generator().manual_seed(2)
    current = model(**batch, generator=current_generator)
    current.loss.backward()
    current_gradient = [
        p.grad.clone() for p in model.parameters() if p.grad is not None
    ]
    model.zero_grad()
    previous_generator = torch.Generator().manual_seed(2)
    loss, metrics = previous_loss(
        model,
        batch["input_ids"],
        batch["attention_mask"],
        target_mask,
        block_size,
        sampler,
        previous_generator,
        resample,
    )
    loss.backward()
    previous_gradient = [p.grad for p in model.parameters() if p.grad is not None]
    assert torch.equal(current.loss, loss)
    assert current.metrics.keys() == metrics.keys()
    for name, value in metrics.items():
        assert torch.equal(current.metrics[name], value), name
    assert torch.equal(current_generator.get_state(), previous_generator.get_state())
    assert len(current_gradient) == len(previous_gradient)
    for first, second in zip(current_gradient, previous_gradient, strict=True):
        assert torch.equal(first, second)
