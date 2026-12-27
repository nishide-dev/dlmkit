"""States to predict on, for the small models of the baseline's sizes
(``tests/plain/baseline/inputs.py``), by family."""

from typing import Any

import torch
from torch import Tensor

from dlmkit.functional.block import block_causal_structure
from dlmkit.types import DiffusionState
from tests.plain.baseline import inputs


def transformer_states() -> dict[str, DiffusionState]:
    clean = inputs.tokens(3, 10, seed=10)
    plain = inputs.masked_state(clean, seed=11)
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[1, 7:] = False
    length = 8
    return {
        "plain": plain,
        "padded": DiffusionState(x=plain.x, t=plain.t, attention_mask=mask),
        "column_time": DiffusionState(x=plain.x, t=plain.t[:, None]),
        "structure": DiffusionState(
            x=plain.x[:, :length],
            t=plain.t,
            attention_structure=torch.ones(length, length, dtype=torch.bool).tril()[
                None, None
            ],
            position_ids=torch.arange(length)[None] + 2,
        ),
    }


def llada_states(length: int = 12) -> dict[str, DiffusionState]:
    plain = inputs.masked_state(inputs.tokens(3, length, seed=20), seed=21)
    padding = torch.ones(3, length, dtype=torch.bool)
    padding[0, :3] = False  # left padding
    padding[1, -4:] = False  # right padding
    structure = block_causal_structure(length, 4)
    return {
        "plain": plain,
        "padded": DiffusionState(x=plain.x, t=plain.t, attention_mask=padding),
        "padded_positions": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_mask=padding,
            position_ids=(padding.long().cumsum(-1) - 1).clamp(min=0),
        ),
        "positionwise_time": DiffusionState(
            x=plain.x, t=plain.t[:, None].expand(3, length).contiguous()
        ),
        "structure": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_structure=structure,
            position_ids=torch.arange(length)[None],
        ),
        "structure_and_padding": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_mask=padding,
            attention_structure=structure,
        ),
        "positions_past_the_table": DiffusionState(
            x=plain.x,
            t=plain.t,
            position_ids=torch.stack(
                [
                    torch.arange(length) - 5,
                    torch.arange(length) + 155,
                    torch.arange(length) * 20,
                ]
            ),
        ),
    }


def valid_positions(length: int) -> Tensor:
    """Three rows: padded on the left, padded on the right, full."""
    valid = torch.ones(3, length, dtype=torch.bool)
    valid[0, :3] = False
    valid[1, -4:] = False
    return valid


def shifted_states(length: int = 12) -> dict[str, DiffusionState]:
    plain = inputs.masked_state(inputs.tokens(3, length, seed=20), seed=21)
    return {
        "plain": plain,
        "left_padded": inputs.padded_state(
            inputs.tokens(3, length, seed=20), [3, 0, 5], seed=21
        ),
        "padded": DiffusionState(
            x=plain.x, t=plain.t, attention_mask=valid_positions(length)
        ),
        "positionwise_time": DiffusionState(
            x=plain.x, t=plain.t[:, None].expand(3, length).contiguous()
        ),
    }


def nemotron_states(length: int = 12) -> dict[str, DiffusionState]:
    plain = inputs.masked_state(inputs.tokens(3, length, seed=20), seed=21)
    positions = torch.arange(length)[None]
    given: dict[str, dict[str, Any]] = {
        "bidirectional": {},
        "padded": {"attention_mask": valid_positions(length)},
        "causal": {
            "attention_structure": inputs.causal(length),
            "position_ids": positions,
        },
        "causal_prefix_and_block": {
            "attention_structure": inputs.prefix_block(8, length),
            "position_ids": positions,
        },
        "causal_and_padded": {
            "attention_mask": valid_positions(length),
            "attention_structure": inputs.causal(length),
        },
        "far_positions": {"position_ids": positions * 9},
    }
    return {
        name: DiffusionState(x=plain.x, t=plain.t, **fields)
        for name, fields in given.items()
    }


def sedd_states(graph: str) -> dict[str, DiffusionState]:
    clean, noisy = inputs.tokens(2, 12, seed=40), inputs.tokens(2, 12, seed=42)
    if graph == "absorbing":
        plain = inputs.masked_state(clean, seed=41)
        padded = inputs.padded_state(noisy, [3, 0], seed=43)
    else:
        plain = inputs.uniform_state(clean, seed=41)
        padded = inputs.with_right_padding(inputs.uniform_state(noisy, seed=43), [3, 0])
    return {
        "plain": plain,
        "padded": padded,
        "column_time": DiffusionState(x=plain.x, t=plain.t[:, None]),
        "structure": DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_structure=torch.ones(12, 12, dtype=torch.bool).tril()[None, None],
            position_ids=torch.arange(12)[None] + 2,
        ),
    }


D3PM_STATES = ("plain", "padded", "column_time", "structure")


def d3pm_noisy(graph: str, batch: int, length: int, seed: int) -> DiffusionState:
    clean = inputs.tokens(batch, length, seed=seed)
    draw = inputs.masked_state if graph == "absorbing" else inputs.uniform_state
    return draw(clean, seed + 1)


def d3pm_state(graph: str, name: str) -> DiffusionState:
    length = 10
    plain = d3pm_noisy(graph, 3, length, seed=40)
    if name == "padded":
        mask = torch.ones(3, length, dtype=torch.bool)
        mask[0, :2] = False
        mask[1, 7:] = False
        return DiffusionState(x=plain.x, t=plain.t, attention_mask=mask)
    if name == "column_time":
        return DiffusionState(x=plain.x, t=plain.t[:, None])
    if name == "structure":
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        return DiffusionState(
            x=plain.x,
            t=plain.t,
            attention_structure=causal[None, None],
            position_ids=torch.arange(length)[None] + 2,
        )
    return plain


GAUSSIAN_STATES = ("whole", "padded", "structure")


def gaussian_state(name: str, seed: int = 40) -> DiffusionState:
    states = inputs.continuous_states(3, 10, inputs.EMBEDDING_WIDTH, seed=seed)
    if name == "structure":
        whole = states["whole"]
        causal = torch.ones(10, 10, dtype=torch.bool).tril()
        return DiffusionState(
            x=whole.x,
            t=whole.t,
            attention_structure=causal[None, None],
            position_ids=torch.arange(10)[None] + 2,
        )
    return states[name]


FLOW_STATES = ("whole", "padded", "estimate", "padded_estimate", "structure")


def flow_state(name: str) -> DiffusionState:
    states = inputs.continuous_states(3, 10, inputs.FLOW_WIDTH, seed=70)
    if name != "structure":
        return states[name]
    given = states["estimate"]
    causal = torch.ones(10, 10, dtype=torch.bool).tril()
    return DiffusionState(
        x=given.x,
        t=given.t,
        self_condition=given.self_condition,
        attention_structure=causal[None, None],
        position_ids=torch.arange(10)[None] + 2,
    )


FLUNG_WIDTH = 16


def flung_states() -> dict[str, DiffusionState]:
    """The calls of a block generation (without a cache) and calls with one
    time per row."""
    generator = torch.Generator().manual_seed(30)
    clean = torch.randn(2, 12, FLUNG_WIDTH, generator=generator)
    calls = inputs.flung_states(clean, inputs.BLOCK, seed=31)
    return {
        **{name: state for name, state, _ in calls},
        **inputs.flung_row_states(2, 6, FLUNG_WIDTH, seed=32),
    }


def sigma_states() -> dict[str, DiffusionState]:
    """The calls of a block generation (without a cache) and the
    unconditional call of the guidance."""
    clean = inputs.tokens(2, 11, seed=250)
    calls = inputs.sigma_states(clean, prompt=3, block=inputs.BLOCK, seed=251)
    return {
        **{name: state for name, state, _ in calls},
        "alone": inputs.sigma_block_state(2, 3, inputs.BLOCK, seed=252),
    }


def canvas_states() -> dict[str, DiffusionState]:
    """DiffusionGemma's canvas after clean prefixes shorter than its window and
    longer, and with each kind of self-conditioning input."""
    size = inputs.CANVAS
    tokens = inputs.tokens(2, 13 + size, seed=140)
    conditions = inputs.self_conditions(2, 5 + size, 5, seed=141)
    return {
        "short": inputs.canvas_state(tokens[:, : 5 + size], 5),
        "long": inputs.canvas_state(tokens, 13),
        **{
            f"estimate_{name}": inputs.canvas_state(tokens[:, : 5 + size], 5, condition)
            for name, condition in conditions.items()
        },
    }
