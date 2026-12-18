"""Block diffusion against values recorded before its two-stream input was
built from the general two-stream structure: the structure, the objective's
loss, metrics, gradient and generator state, and the block likelihood bound,
over a grid of lengths, block sizes, padding, context, time distributions and
dtypes on the CPU, are bit for bit those recorded.

The recorded values (``block_diffusion_recorded.json``) were written by
running this module as a script (``python -m
tests.objectives.test_block_diffusion_recorded``) on the code before that
change; the tests compute the same records with the current code and compare
them exactly (floats as hexadecimal strings, tensors as SHA-256 digests of
their bytes, with their shape and dtype).
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import masked_diffusion_nelbo
from dlmkit.functional.block import block_diffusion_structure
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.schedules import ClippedUniformTimeSampler, UniformTimeSampler

RECORDED = Path(__file__).with_name("block_diffusion_recorded.json")
V, MASK = 32, 31

STRUCTURES = [(1, 1), (4, 1), (4, 2), (4, 4), (6, 3), (8, 2), (12, 4), (16, 16)]
DTYPES = {"float32": torch.float32, "float64": torch.float64}
LAYOUTS = ("plain", "padded", "context", "padded_context")
SAMPLERS = ("default", "clipped", "resampled", "uniform_permuted")
OBJECTIVE_CASES = [
    (dtype, length, block_size, layout, sampler)
    for dtype in DTYPES
    for length, block_size in ((16, 1), (16, 4), (16, 16), (12, 6))
    for layout in LAYOUTS
    for sampler in SAMPLERS
]
BOUND_CASES = [
    (dtype, length, block_size, layout)
    for dtype in DTYPES
    for length, block_size in ((16, 4), (12, 6))
    for layout in ("plain", "padded")
]


def _digest(tensor: Tensor) -> list[Any]:
    data = tensor.detach().cpu().contiguous()
    return [
        list(data.shape),
        str(data.dtype),
        hashlib.sha256(data.numpy().tobytes()).hexdigest(),
    ]


def _model(dtype: torch.dtype, block_size: int) -> DiffusionLanguageModel:
    config = bd3lm_config(
        block_size=block_size,
        vocab_size=V,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
    )
    model = DiffusionLanguageModel(config).to(dtype).eval()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=g, dtype=parameter.dtype) * 0.3
            )
    return model


def _batch(length: int, layout: str) -> dict[str, Tensor]:
    ids = torch.randint(
        0, MASK, (3, length), generator=torch.Generator().manual_seed(1)
    )
    batch: dict[str, Tensor] = {"input_ids": ids}
    if "padded" in layout:
        mask = torch.ones(3, length, dtype=torch.bool)
        mask[1, -3:] = False
        mask[2, -length // 2 :] = False
        batch["attention_mask"] = mask
    if "context" in layout:
        labels = ids.clone()
        labels[:, :2] = -100
        labels[0, :5] = -100
        batch["labels"] = labels
    return batch


def _sampler(name: str) -> tuple[Any, bool]:
    if name == "default":
        return None, False
    if name == "clipped":
        return ClippedUniformTimeSampler(0.3, 0.8), False
    if name == "resampled":
        return ClippedUniformTimeSampler(0.25, 0.75), True
    return UniformTimeSampler(
        eps=1e-3, independent_strata=True, permute_strata=True
    ), False


def objective_record(
    dtype: str, length: int, block_size: int, layout: str, sampler: str
) -> dict[str, Any]:
    model = _model(DTYPES[dtype], block_size)
    time_sampler, resample = _sampler(sampler)
    model.swap(objective=BlockDiffusionObjective(block_size, time_sampler, resample))
    generator = torch.Generator().manual_seed(2)
    try:
        output = model(**_batch(length, layout), generator=generator)
    except ValueError as error:
        # Resampling refuses a block whose eligible positions admit no masked
        # fraction in the range; the refusal is part of the record.
        return {"raises": str(error), "generator": _digest(generator.get_state())}
    output.loss.backward()
    gradients = []
    for parameter in model.parameters():
        assert parameter.grad is not None
        gradients.append(parameter.grad.reshape(-1))
    gradient = torch.cat(gradients)
    return {
        "loss": float(output.loss.detach()).hex(),
        "metrics": {k: float(v).hex() for k, v in sorted(output.metrics.items())},
        "gradient": _digest(gradient),
        "generator": _digest(generator.get_state()),
    }


def bound_record(
    dtype: str, length: int, block_size: int, layout: str
) -> dict[str, Any]:
    model = _model(DTYPES[dtype], block_size)
    batch = _batch(length, layout)
    generator = torch.Generator().manual_seed(3)
    bound = masked_diffusion_nelbo(
        model,
        batch["input_ids"],
        batch.get("attention_mask"),
        num_time_samples=4,
        num_replicates=2,
        generator=generator,
        block_size=block_size,
    )
    return {
        "value": float(bound.value).hex(),
        "standard_error": float(bound.standard_error).hex(),
        "per_sequence": _digest(bound.per_sequence),
        "generator": _digest(generator.get_state()),
    }


def structure_record(length: int, block_size: int) -> list[Any]:
    return _digest(block_diffusion_structure(length, block_size))


def _key(*parts: object) -> str:
    return "/".join(str(part) for part in parts)


def records() -> dict[str, Any]:
    return {
        "structures": {_key(*case): structure_record(*case) for case in STRUCTURES},
        "objective": {_key(*case): objective_record(*case) for case in OBJECTIVE_CASES},
        "bound": {_key(*case): bound_record(*case) for case in BOUND_CASES},
    }


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    return json.loads(RECORDED.read_text())


@pytest.mark.parametrize(("length", "block_size"), STRUCTURES)
def test_the_structure_is_the_recorded_one(
    recorded: dict[str, Any], length: int, block_size: int
) -> None:
    expected = recorded["structures"][_key(length, block_size)]
    assert structure_record(length, block_size) == expected


@pytest.mark.parametrize(
    ("dtype", "length", "block_size", "layout", "sampler"), OBJECTIVE_CASES
)
def test_the_objective_is_the_recorded_one(
    recorded: dict[str, Any],
    dtype: str,
    length: int,
    block_size: int,
    layout: str,
    sampler: str,
) -> None:
    key = _key(dtype, length, block_size, layout, sampler)
    assert (
        objective_record(dtype, length, block_size, layout, sampler)
        == (recorded["objective"][key])
    )


@pytest.mark.parametrize(("dtype", "length", "block_size", "layout"), BOUND_CASES)
def test_the_block_bound_is_the_recorded_one(
    recorded: dict[str, Any], dtype: str, length: int, block_size: int, layout: str
) -> None:
    key = _key(dtype, length, block_size, layout)
    assert bound_record(dtype, length, block_size, layout) == recorded["bound"][key]


def test_the_record_covers_every_case(recorded: dict[str, Any]) -> None:
    assert set(recorded) == {"structures", "objective", "bound"}
    assert len(recorded["structures"]) == len(STRUCTURES)
    assert len(recorded["objective"]) == len(OBJECTIVE_CASES)
    assert len(recorded["bound"]) == len(BOUND_CASES)


if __name__ == "__main__":
    RECORDED.write_text(json.dumps(records(), indent=1, sort_keys=True) + "\n")
