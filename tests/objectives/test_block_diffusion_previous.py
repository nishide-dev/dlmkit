"""Block diffusion's two-stream input against the construction it had before
it was built from the general two-stream structure.

The previous construction is written out below as its specification: the
structure from the block ids (``M_BD``, ``M_OBC``, ``M_BC``, nothing from
clean to noisy) and the state built from it. The tests compare it with the
current one exactly, in the same process: the structure over a grid of
lengths and block sizes, every field of the state over layouts and dtypes,
and, end to end, the objective and the block likelihood bound run once with
the current builder and once with the previous one, from the same weights
and generator state.
"""

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import masked_diffusion_nelbo
from dlmkit.functional.block import block_diffusion_structure
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.objectives import BlockDiffusionObjective, two_stream_state
from dlmkit.objectives import block_diffusion as block_diffusion_module
from dlmkit.schedules import ClippedUniformTimeSampler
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


def _model(block_size: int) -> DiffusionLanguageModel:
    config = bd3lm_config(
        block_size=block_size,
        vocab_size=V,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
    )
    model = DiffusionLanguageModel(config).eval()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.3)
    return model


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
        model = _model(block_size)
        model.swap(objective=BlockDiffusionObjective(block_size, time_sampler))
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
            model,
            batch["input_ids"],
            batch["attention_mask"],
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
