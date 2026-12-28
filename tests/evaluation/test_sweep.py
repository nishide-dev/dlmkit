"""Sweeping a generation task over sampler settings with the same examples
and seed, and the generation budget in the record."""

import json

import pytest
import torch

from dlmkit.evaluation import (
    SudokuInfilling,
    evaluate_bound,
    generate_sudoku,
    sweep_samplers,
)
from dlmkit.methods import BoundMethod, mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.samplers import ConfidenceUnmaskingSampler, MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid


def _model() -> BoundMethod:
    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(vocab_size=11, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8)
    )
    return mdlm_method(mask_token_id=10).bind(network)


def _task() -> SudokuInfilling:
    puzzles, solutions = generate_sudoku(
        5, blanks=20, generator=torch.Generator().manual_seed(1)
    )
    return SudokuInfilling(puzzles, solutions)


def test_the_record_gives_the_batch_sizes_and_the_nfe_per_example() -> None:
    result = evaluate_bound(
        _model(),
        _task(),
        sampler=MaskedAncestralSampler(LinearTimeGrid(4), final_step="argmax"),
        generator=torch.Generator().manual_seed(0),
        batch_size=2,
    )
    conditions = result.conditions
    assert conditions["examples_per_batch"] == [2, 2, 1]
    assert conditions["nfe_per_batch"] == [5, 5, 5]
    assert conditions["nfe"] == 15
    # Every example sees every model call of its batch.
    assert conditions["nfe_per_example"] == 5.0


def test_a_sweep_runs_each_setting_with_the_same_examples_and_seed() -> None:
    model, task = _model(), _task()
    samplers = {
        "ancestral-4": MaskedAncestralSampler(LinearTimeGrid(4), final_step="argmax"),
        "ancestral-8": MaskedAncestralSampler(LinearTimeGrid(8), final_step="argmax"),
        "confidence-10": ConfidenceUnmaskingSampler(num_steps=10),
    }
    sweep = sweep_samplers(
        model.model, task, samplers, method=model.method, seed=7, batch_size=3
    )
    assert list(sweep.results) == list(samplers)
    for label, sampler in samplers.items():
        alone = evaluate_bound(
            model,
            task,
            sampler=sampler,
            generator=torch.Generator().manual_seed(7),
            batch_size=3,
        )
        assert sweep.results[label].per_example == alone.per_example
        assert sweep.results[label].conditions["generator"]["initial_seed"] == 7
    rows = sweep.table()
    assert [row["setting"] for row in rows] == list(samplers)
    assert [row["nfe_per_example"] for row in rows] == [5.0, 9.0, 10.0]
    assert rows[0]["sampler"]["config"]["type"] == "masked_ancestral"
    assert set(rows[0]["metrics"]) == {"solved", "exact_match", "cell_accuracy"}
    record = json.loads(sweep.to_json())
    assert record["seed"] == 7
    assert record["task"] == "sudoku_infilling"
    assert (
        len(
            {
                r["conditions"]["task"]["data"]["examples_sha256"]
                for r in record["results"].values()
            }
        )
        == 1
    )


def test_a_sweep_needs_settings_and_a_generation_task() -> None:
    model = _model()
    with pytest.raises(ValueError, match="at least one"):
        sweep_samplers(model.model, _task(), {}, method=model.method, seed=0)
    with pytest.raises(ValueError, match="generator"):
        sweep_samplers(
            model.model,
            _task(),
            {"a": MaskedAncestralSampler(LinearTimeGrid(4))},
            method=model.method,
            seed=0,
            generator=torch.Generator(),
        )
