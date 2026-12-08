"""The task ``HeldOutBatchOneLoss``: each sequence alone through the model's
objective; its two weighted means and their replicate standard errors; the
contract on order and on the runner's batch size; time samplers at a batch of
one; refusals and non-finite losses; module modes; and objectives written
outside the library."""

import json
import math
import statistics
from collections.abc import Sequence
from typing import Any, Literal

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import (
    HeldOutBatchOneLoss,
    evaluate,
    make_task,
    registered_tasks,
)
from dlmkit.evaluation._records import generator_state_sha256
from dlmkit.evaluation.tasks.held_out_loss import _mean_and_error
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DiffusionLanguageModel,
    bd3lm_config,
    mdlm_config,
    sedd_config,
)
from dlmkit.objectives import (
    BlockDiffusionObjective,
    DenoisingModel,
    MDLMObjective,
    Objective,
    check_target_mask,
)
from dlmkit.registry import register, to_config
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    DiscreteTimeSampler,
    LogitNormalTimeSampler,
    LogLinearInterpolatingSchedule,
    TimeSampler,
    UniformTimeSampler,
)
from dlmkit.training import derive_seed
from dlmkit.types import DiffusionState, LossOutput

VOCAB = 11  # token ids 0..9; the mask is 10
METRICS = {
    "batch_one_loss_token_weighted_mean",
    "batch_one_loss_token_weighted_mean_standard_error",
    "batch_one_loss_sequence_mean",
    "batch_one_loss_sequence_mean_standard_error",
    "scored_tokens",
    "context_tokens",
    "non_finite_losses",
}

# What the stand-in objectives saw, for the checks of modes and shapes.
CALLS: list[dict[str, Any]] = []


@register("held_out_test_table")
class TableObjective(Objective):
    """A loss read from a table by the sequence's first token, times
    ``1 + noise * u`` with ``u`` drawn from the generator: values chosen by
    the test, with the randomness of a real objective."""

    def __init__(
        self,
        values: list[float],
        noise: float = 0.0,
        inf_token: int = -1,
        nan_token: int = -1,
        failing_token: int = -1,
    ) -> None:
        super().__init__()
        self.values = [float(v) for v in values]
        self.noise = float(noise)
        # A configuration holds finite floats only: the tokens whose loss is
        # inf or NaN, or whose call raises, are named instead.
        self.inf_token = inf_token
        self.nan_token = nan_token
        self.failing_token = failing_token

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        check_target_mask(target_mask, input_ids)
        modules = list(model.modules()) if isinstance(model, torch.nn.Module) else []
        CALLS.append(
            {
                "shape": tuple(input_ids.shape),
                "attention_mask": attention_mask,
                "target_mask": target_mask,
                "training": [m.training for m in modules],
                "grad": torch.is_grad_enabled(),
            }
        )
        first = int(input_ids[0, 0])
        if first == self.failing_token:
            raise RuntimeError("the table refuses this sequence")
        value = self.values[first]
        if first == self.inf_token:
            value = math.inf
        if first == self.nan_token:
            value = math.nan
        u = torch.rand((), generator=generator, dtype=torch.float64)
        loss = torch.tensor(value, dtype=torch.float64) * (1 + self.noise * u)
        return LossOutput(loss=loss, metrics={"table_metric": loss.detach()})


@register("held_out_test_coupled")
class CoupledObjective(Objective):
    """A deliberately batch-coupled loss: the mean of the rows' table values
    plus their variance across the batch. Alone, a row's variance is 0."""

    def __init__(self, values: list[float]) -> None:
        super().__init__()
        self.values = [float(v) for v in values]

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        rows = torch.tensor(
            [self.values[int(row[0])] for row in input_ids], dtype=torch.float64
        )
        loss = rows.mean() + (rows - rows.mean()).pow(2).mean()
        return LossOutput(loss=loss, metrics={})


SIZES_SEEN: list[int] = []


@register("held_out_test_spy_sampler")
class SpyTimeSampler(TimeSampler):
    """Uniform times on ``[0.05, 1]`` that record the number asked for."""

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        SIZES_SEEN.append(batch_size)
        return UniformTimeSampler(eps=0.05).sample(
            batch_size, device=device, generator=generator
        )


def _model(
    objective: Objective | None = None,
    *,
    schedule: LogLinearInterpolatingSchedule | None = None,
    dropout: float = 0.0,
    seed: int = 0,
) -> DiffusionLanguageModel:
    torch.manual_seed(seed)
    return DiffusionLanguageModel(
        mdlm_config(
            vocab_size=VOCAB,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            dropout=dropout,
            objective=objective,
            schedule=schedule,
        )
    )


def _table(values: Sequence[float], noise: float = 0.0) -> DiffusionLanguageModel:
    return _model(TableObjective(list(values), noise))


def _seeds(seed: int, counts: Sequence[int]) -> list[list[int]]:
    """The replicate seeds the task uses, written from its definition: for
    each example in order, one seed from the runner's generator, and
    ``derive_seed("held_out_batch_one_loss", that seed, r)`` for replicate
    ``r``."""
    generator = torch.Generator().manual_seed(seed)
    out = []
    for count in counts:
        own = int(torch.randint(0, 2**62, (1,), generator=generator))
        out.append(
            [derive_seed("held_out_batch_one_loss", own, r) for r in range(count)]
        )
    return out


def _run(model: Any, task: HeldOutBatchOneLoss, seed: int = 0, **kw: Any) -> Any:
    return evaluate(model, task, generator=torch.Generator().manual_seed(seed), **kw)


# --- the two means, by hand -----------------------------------------------------------


def test_the_two_means_weight_tokens_and_sequences() -> None:
    """With ``n = (1, 9)`` scored tokens and batch-one losses ``v = (10, 0)``,
    the token-weighted mean is ``(1 * 10 + 9 * 0) / 10 = 1`` and the
    sequence mean ``(10 + 0) / 2 = 5``; neither is a total per sequence."""
    values = [0.0] * VOCAB
    values[1] = 10.0
    model = _table(values)
    result = _run(model, HeldOutBatchOneLoss([[1], [2] * 9], num_replicates=3))
    metrics = result.metrics
    assert set(metrics) == METRICS
    assert metrics["batch_one_loss_token_weighted_mean"] == 1.0
    assert metrics["batch_one_loss_sequence_mean"] == 5.0
    # Three replicates of a deterministic loss: no spread.
    assert metrics["batch_one_loss_token_weighted_mean_standard_error"] == 0.0
    assert metrics["batch_one_loss_sequence_mean_standard_error"] == 0.0
    assert metrics["scored_tokens"] == 10.0
    assert metrics["context_tokens"] == 0.0
    assert metrics["non_finite_losses"] == 0.0
    first, second = result.per_example
    assert first["batch_one_loss"] == 10.0 and first["scored_tokens"] == 1.0
    assert second["batch_one_loss"] == 0.0 and second["scored_tokens"] == 9.0
    assert [first[f"batch_one_loss/{r}"] for r in range(3)] == [10.0] * 3
    # With four context positions in the second sequence, n = (1, 5).
    masks = [[True], [False] * 4 + [True] * 5]
    masked = _run(
        model, HeldOutBatchOneLoss([[1], [2] * 9], target_masks=masks)
    ).metrics
    assert masked["batch_one_loss_token_weighted_mean"] == 10.0 / 6.0
    assert masked["batch_one_loss_sequence_mean"] == 5.0
    assert masked["scored_tokens"] == 6.0 and masked["context_tokens"] == 4.0


@pytest.mark.parametrize("normalization", ["token", "sequence"])
def test_mdlm_by_hand_with_unequal_lengths(
    normalization: Literal["token", "sequence"],
) -> None:
    """MDLM under a time fixed at 1 (``ClippedUniformTimeSampler(1, 1)``) and
    the linear schedule ``alpha = 1 - t``: every target is masked and the
    weight is 1, so a sequence's batch-one loss is ``S_i / n_i``, ``S_i`` the
    sum of ``-log p`` over its targets, whichever normalisation the objective
    has (one row). The two metrics are ``sum S_i / sum n_i`` (nats per scored
    token) and the mean of ``S_i / n_i``; the objective computes in float32."""
    objective = MDLMObjective(
        ClippedUniformTimeSampler(1.0, 1.0), normalization=normalization
    )
    model = _model(objective, schedule=LogLinearInterpolatingSchedule(eps=0.0))
    # A fresh network's head is zero (uniform predictions): spread its weights.
    weights = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.5 * torch.randn(parameter.shape, generator=weights))
    tokens = torch.Generator().manual_seed(5)
    sequences = [
        torch.randint(0, 10, (n,), generator=tokens).tolist() for n in (3, 9, 5, 12)
    ]
    masks = [[True] * 3, [False] * 2 + [True] * 7, [True] * 5, [True] * 12]
    result = _run(model, HeldOutBatchOneLoss(sequences, target_masks=masks))
    sums, counts = [], []
    model.eval()
    with torch.no_grad():
        for ids, mask in zip(sequences, masks, strict=True):
            x0 = torch.tensor([ids])
            target = torch.tensor([mask])
            x = torch.where(target, torch.full_like(x0, VOCAB - 1), x0)
            state = DiffusionState(x=x, t=torch.ones(1))
            log_probs = model.predict(state).log_probs
            assert log_probs is not None
            nll = -log_probs[0].gather(-1, x0[0, :, None])[:, 0].double()
            sums.append(float(nll[target[0]].sum()))
            counts.append(int(target.sum()))
    token = sum(sums) / sum(counts)
    sequence = sum(s / n for s, n in zip(sums, counts, strict=True)) / len(sums)
    metrics = result.metrics
    assert token != pytest.approx(sequence, rel=1e-3)  # the lengths matter
    assert metrics["batch_one_loss_token_weighted_mean"] == pytest.approx(
        token, rel=1e-6
    )
    assert metrics["batch_one_loss_sequence_mean"] == pytest.approx(sequence, rel=1e-6)
    assert metrics["scored_tokens"] == 27.0 and metrics["context_tokens"] == 2.0
    for row, s, n in zip(result.per_example, sums, counts, strict=True):
        assert row["batch_one_loss"] == pytest.approx(s / n, rel=1e-6)
        assert row["scored_tokens"] == n
    # Every name says batch-one and its weighting; none is a likelihood name,
    # and the objective's own metrics are not aggregated.
    for name in [*metrics, *result.per_example[0]]:
        assert not any(
            word in name for word in ("nelbo", "bits", "perplexity", "likelihood")
        )
        assert "diffusion_loss" not in name


# --- the definition: one sequence alone, its own generator ----------------------------


def test_each_value_is_the_model_called_on_the_sequence_alone() -> None:
    """Replicate ``r`` of example ``i`` is ``model(input_ids=[sequence],
    labels=..., generator=...)`` in evaluation mode, with a generator seeded
    by the ``r``-th of the example's seeds drawn in example order from the
    runner's generator; context positions are labels of -100."""
    model = _model(dropout=0.1)  # the MDLM preset's objective, random times
    model.train()
    sequences = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 1]]
    masks = [[True] * 3, [False, False, True, True, True], [True, True]]
    task = HeldOutBatchOneLoss(sequences, target_masks=masks, num_replicates=2)
    result = _run(model, task, seed=7, batch_size=2)
    assert model.training
    seeds = _seeds(7, [2, 2, 2])
    model.eval()
    with torch.no_grad():
        for row, ids, mask, own in zip(
            result.per_example, sequences, masks, seeds, strict=True
        ):
            labels = torch.tensor([ids])
            labels[0, ~torch.tensor(mask)] = -100
            for r, seed in enumerate(own):
                loss = model(
                    input_ids=torch.tensor([ids]),
                    labels=labels,
                    generator=torch.Generator().manual_seed(seed),
                ).loss
                assert row[f"batch_one_loss/{r}"] == float(loss.double())


def test_no_padding_and_no_attention_mask_reach_the_objective() -> None:
    CALLS.clear()
    _run(_table([1.0] * VOCAB), HeldOutBatchOneLoss([[1, 2], [3, 4, 5, 6]]))
    assert [call["shape"] for call in CALLS] == [(1, 2)] * 4 + [(1, 4)] * 4
    assert all(call["attention_mask"] is None for call in CALLS)
    # Without context, no target mask is passed.
    assert all(call["target_mask"] is None for call in CALLS)


# --- time samplers at a batch of one --------------------------------------------------

DRAWS = 4000


def _draw(sampler: TimeSampler, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    cpu = torch.device("cpu")
    return torch.cat(
        [sampler.sample(1, device=cpu, generator=generator) for _ in range(DRAWS)]
    ).double()


@pytest.mark.parametrize(
    "sampler",
    [
        UniformTimeSampler(eps=0.05),
        UniformTimeSampler(eps=0.05, independent_strata=True),
        UniformTimeSampler(eps=0.05, low_discrepancy=False),
    ],
)
def test_a_uniform_sampler_spans_its_range_at_a_batch_of_one(
    sampler: UniformTimeSampler,
) -> None:
    t = _draw(sampler)
    # Mean (1 + eps) / 2 within 5 standard errors of DRAWS uniform draws.
    error = (1 - 0.05) / math.sqrt(12 * DRAWS)
    assert abs(float(t.mean()) - 1.05 / 2) < 5 * error
    assert float(t.min()) < 0.06 and float(t.max()) > 0.99


def test_the_two_stratified_uniform_samplers_draw_alike_at_a_batch_of_one() -> None:
    shared = _draw(UniformTimeSampler(eps=0.05))
    ordered = _draw(UniformTimeSampler(eps=0.05, independent_strata=True))
    assert torch.equal(shared, ordered)


def test_a_logit_normal_sampler_stays_logit_normal_at_a_batch_of_one() -> None:
    eps, mean, std = 1e-3, 0.5, 0.7
    t = _draw(LogitNormalTimeSampler(mean=mean, std=std, eps=eps))
    z = torch.logit((t - eps) / (1 - eps))
    assert abs(float(z.mean()) - mean) < 5 * std / math.sqrt(DRAWS)
    assert abs(float(z.std()) - std) < 5 * std / math.sqrt(2 * DRAWS)
    # Not uniform: a uniform time falls below 0.1 one time in ten; this one
    # with probability about 6e-5.
    assert float((t < 0.1).double().mean()) < 0.01


def test_a_clipped_sampler_stays_in_its_range_at_a_batch_of_one() -> None:
    t = _draw(ClippedUniformTimeSampler(0.3, 0.6))
    assert float(t.min()) >= 0.3 and float(t.max()) <= 0.6
    assert float(t.min()) < 0.31 and float(t.max()) > 0.59
    generator = torch.Generator().manual_seed(0)
    before = generator_state_sha256(generator)
    fixed = ClippedUniformTimeSampler(1.0, 1.0)
    times = [
        float(fixed.sample(1, device=torch.device("cpu"), generator=generator))
        for _ in range(10)
    ]
    assert times == [1.0] * 10  # deterministic, though it still draws
    assert generator_state_sha256(generator) != before


def test_a_discrete_sampler_stays_on_its_grid_at_a_batch_of_one() -> None:
    t = _draw(DiscreteTimeSampler(4))
    grid = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    assert bool(torch.isin(t, grid).all())
    for point in grid:
        share = float((t == point).double().mean())
        assert abs(share - 0.25) < 5 * math.sqrt(0.25 * 0.75 / DRAWS)


def test_the_task_draws_one_time_per_call_or_one_per_block() -> None:
    """Through the task, MDLM asks its sampler for one time per call (a batch
    of one) and block diffusion for one time per block."""
    SIZES_SEEN.clear()
    model = _model(MDLMObjective(SpyTimeSampler()))
    _run(model, HeldOutBatchOneLoss([[1, 2], [3, 4, 5]], num_replicates=2))
    assert SIZES_SEEN == [1, 1, 1, 1]
    SIZES_SEEN.clear()
    torch.manual_seed(0)
    blocks = DiffusionLanguageModel(
        bd3lm_config(
            block_size=4,
            vocab_size=VOCAB,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            dropout=0.0,
            objective=BlockDiffusionObjective(4, SpyTimeSampler()),
        )
    )
    result = _run(
        blocks, HeldOutBatchOneLoss([[1] * 8, [2] * 12, [3] * 4], num_replicates=2)
    )
    assert SIZES_SEEN == [2, 2, 3, 3, 1, 1]
    assert math.isfinite(result.metrics["batch_one_loss_token_weighted_mean"])


# --- order and batch size -------------------------------------------------------------

# Losses of very different magnitudes, so that summing per-batch partial sums
# in another grouping gives another float64.
ADVERSARIAL = [1e16, 1.0, -1e16, 1e-3, 3.0, 7e15, -3e15, 0.1, 0.3, 1e-9]
SEQUENCES = [[0], [1, 1], [2, 2, 2], [3], [4] * 5, [5, 5], [6] * 3, [7], [8], [9] * 4]


def test_the_result_is_bit_identical_for_any_batch_size() -> None:
    model = _table(ADVERSARIAL, noise=1e-6)
    task = HeldOutBatchOneLoss(SEQUENCES, num_replicates=3)
    results = [_run(model, task, batch_size=b) for b in (1, 2, 3, len(SEQUENCES))]
    first = results[0]
    for other in results[1:]:
        assert other.metrics == first.metrics
        assert other.per_example == first.per_example

    # The values do expose the grouping: for some replicate, per-batch
    # partial sums of n_i v_i, added up, differ between groupings.
    def grouped(terms: list[float], size: int) -> float:
        total = 0.0
        for start in range(0, len(terms), size):
            part = 0.0
            for term in terms[start : start + size]:
                part += term
            total += part
        return total

    distinct = []
    for r in range(3):
        terms = [
            row["scored_tokens"] * row[f"batch_one_loss/{r}"]
            for row in first.per_example
        ]
        sums = {grouped(terms, size) for size in (1, 2, 3)} | {math.fsum(terms)}
        distinct.append(len(sums))
    assert max(distinct) > 1


def test_the_order_is_part_of_the_result() -> None:
    """Seeds are drawn in example order, so reversing the sequences gives
    each sequence other draws, other per-example values and another data
    hash; the values are those of the reversed order's seeds."""
    model = _table(ADVERSARIAL, noise=0.5)
    forward = _run(model, HeldOutBatchOneLoss(SEQUENCES))
    backward = _run(model, HeldOutBatchOneLoss(SEQUENCES[::-1]))
    assert (
        forward.conditions["task"]["data"]["examples_sha256"]
        != backward.conditions["task"]["data"]["examples_sha256"]
    )
    assert forward.per_example[0] != backward.per_example[-1]
    assert forward.metrics != backward.metrics
    seeds = _seeds(0, [4] * len(SEQUENCES))
    for row, ids, own in zip(backward.per_example, SEQUENCES[::-1], seeds, strict=True):
        for r, seed in enumerate(own):
            u = torch.rand(
                (), generator=torch.Generator().manual_seed(seed), dtype=torch.float64
            )
            expected = torch.tensor(ADVERSARIAL[ids[0]], dtype=torch.float64) * (
                1 + 0.5 * u
            )
            assert row[f"batch_one_loss/{r}"] == float(expected)


def test_a_replicate_does_not_depend_on_the_number_of_replicates() -> None:
    """Replicate r of every example is the same in runs with other numbers
    of replicates from the same generator state."""
    model = _table(ADVERSARIAL, noise=0.5)
    one = _run(model, HeldOutBatchOneLoss(SEQUENCES, num_replicates=1))
    two = _run(model, HeldOutBatchOneLoss(SEQUENCES, num_replicates=2))
    four = _run(model, HeldOutBatchOneLoss(SEQUENCES, num_replicates=4))
    rows = zip(one.per_example, two.per_example, four.per_example, strict=True)
    for a, b, c in rows:
        assert a["batch_one_loss/0"] == b["batch_one_loss/0"] == c["batch_one_loss/0"]
        assert b["batch_one_loss/1"] == c["batch_one_loss/1"]
    assert len({row["batch_one_loss/0"] for row in four.per_example}) > 1


def test_large_finite_losses_do_not_overflow_the_aggregates() -> None:
    """Losses near the largest float: the sums and the squared deviations
    are computed on scaled values, so the aggregates are finite where their
    exact values are, and the standard error matches an exact reference."""
    values = [0.0] * VOCAB
    values[1] = 1.5e308
    # Two sequences of 1.5e308: their sum overflows, their means do not.
    big = _run(_table(values), HeldOutBatchOneLoss([[1], [1, 1]], num_replicates=2))
    assert big.metrics["batch_one_loss_token_weighted_mean"] == 1.5e308
    assert big.metrics["batch_one_loss_sequence_mean"] == 1.5e308
    assert big.metrics["batch_one_loss_token_weighted_mean_standard_error"] == 0.0
    assert big.metrics["non_finite_losses"] == 0.0
    # Replicates of both signs around 1e200: the squared deviations exceed
    # the largest float, the standard error does not.
    values[1] = 1e200
    signs = _run(
        _model(TableObjective(values, noise=-2.0)),
        HeldOutBatchOneLoss([[1]], num_replicates=8),
    )
    replicates = [signs.per_example[0][f"batch_one_loss/{r}"] for r in range(8)]
    assert min(replicates) < 0 < max(replicates)
    assert (max(replicates) - min(replicates)) / 2 > 1e155  # its square overflows
    exact = statistics.stdev([v / 1e200 for v in replicates]) * 1e200 / math.sqrt(8)
    error = signs.metrics["batch_one_loss_sequence_mean_standard_error"]
    assert error == pytest.approx(exact, rel=1e-12)
    assert math.isfinite(signs.metrics["batch_one_loss_token_weighted_mean"])


def _straightforward(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = math.fsum(values) / n
    variance = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(variance / n)


def test_normal_values_use_the_straightforward_formulas_bit_for_bit() -> None:
    """Where nothing overflows, the mean and the standard error are those of
    the straightforward formulas (exact sum over n; sample standard deviation
    over sqrt(n)), bit for bit; the scaling is only a fallback. (Computing
    the standard error on scaled values always differed in the last bit for
    4 of these 10,000 samples.)"""
    generator = torch.Generator().manual_seed(0)
    for _ in range(10_000):
        n = int(torch.randint(2, 9, (1,), generator=generator))
        scale = 10.0 ** float(torch.randint(-30, 30, (1,), generator=generator))
        values = torch.randn(n, generator=generator, dtype=torch.float64) * scale
        values = values.tolist()
        assert _mean_and_error(values) == _straightforward(values)


def test_a_cancelling_overflow_keeps_its_residual() -> None:
    """``math.fsum`` raises on this input (an intermediate overflow); the
    fallback halves the terms until it does not, which is exact here, so the
    residual 1e-20 is kept: the mean is 1e-20 / 5, not 0."""
    values = [1e308, 1e308, -1e308, -1e308, 1e-20]
    with pytest.raises(OverflowError):
        math.fsum(values)
    mean, error = _mean_and_error(values)
    assert mean == 1e-20 / 5
    # Deviations of about 1e308: the sum of squares is 4e616, so the standard
    # error is sqrt(4e616 / 4 / 5) = 1e308 / sqrt(5).
    assert error == pytest.approx(1e308 / math.sqrt(5), rel=1e-12)


def test_duplicates_are_separate_examples() -> None:
    model = _table(ADVERSARIAL, noise=0.5)
    result = _run(model, HeldOutBatchOneLoss([[4, 4], [4, 4]]))
    first, second = result.per_example
    assert first["batch_one_loss"] != second["batch_one_loss"]  # other seeds
    assert result.metrics["scored_tokens"] == 4.0
    assert result.conditions["task"]["data"]["num_examples"] == 2


def test_repeating_with_the_same_generator_state_repeats_the_record() -> None:
    model = _table(ADVERSARIAL, noise=0.5)
    task = HeldOutBatchOneLoss(SEQUENCES[:4])
    assert _run(model, task).to_dict() == _run(model, task).to_dict()
    generator = torch.Generator().manual_seed(0)
    once = evaluate(model, task, generator=generator)
    again = evaluate(model, task, generator=generator)  # it has drawn since
    assert once.metrics != again.metrics
    assert (
        once.conditions["generator"]["state_sha256"]
        != again.conditions["generator"]["state_sha256"]
    )


# --- refusals and failures ------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"sequences": [[1], []]}, "at least one token"),
        (
            {"sequences": [[1, 2]], "target_masks": [[False, False]]},
            "no scored token",
        ),
        ({"sequences": [[1, 2]], "target_masks": [[True]]}, "another length"),
        ({"sequences": [[1, 2]], "target_masks": []}, "1 sequences but 0"),
        ({"sequences": [[1, 2]], "num_replicates": 0}, "num_replicates"),
        ({"sequences": [[1, 2]], "num_replicates": True}, "num_replicates"),
    ],
)
def test_invalid_arguments_are_refused(arguments: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        HeldOutBatchOneLoss(**arguments)


def test_ids_must_be_integers() -> None:
    with pytest.raises(TypeError):
        # A float id on purpose: the task must refuse it.
        HeldOutBatchOneLoss([[1, 2.0]])  # ty: ignore[invalid-argument-type]


def _modes(model: torch.nn.Module) -> list[bool]:
    return [module.training for module in model.modules()]


def test_a_model_without_an_objective_is_refused_before_drawing() -> None:
    generator = torch.Generator().manual_seed(0)
    before = generator_state_sha256(generator)
    with pytest.raises(IncompatibleComponentsError, match="objective"):
        # A module without components on purpose: the task must refuse it.
        evaluate(
            torch.nn.Linear(2, 2),  # ty: ignore[invalid-argument-type]
            HeldOutBatchOneLoss([[1]]),
            generator=generator,
        )
    assert generator_state_sha256(generator) == before


def _uniform_sedd() -> DiffusionLanguageModel:
    torch.manual_seed(0)
    return DiffusionLanguageModel(
        sedd_config(
            graph="uniform",
            vocab_size=10,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            dropout=0.0,
        )
    )


def test_actual_context_for_an_objective_without_context_propagates() -> None:
    """Score entropy on uniform diffusion cannot keep a context clean: a mask
    that marks context fails with the objective's error, and the modes are
    restored; a mask with every position a target is no context and runs."""
    model = _uniform_sedd()
    model.train()
    before = _modes(model)
    task = HeldOutBatchOneLoss([[1, 2, 3]], target_masks=[[False, True, True]])
    with pytest.raises(ValueError, match="does not support a target mask"):
        _run(model, task)
    assert _modes(model) == before
    full = HeldOutBatchOneLoss([[1, 2, 3]], target_masks=[[True, True, True]])
    assert math.isfinite(_run(model, full).metrics["batch_one_loss_sequence_mean"])


def test_a_length_that_is_not_whole_blocks_propagates() -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        bd3lm_config(
            block_size=4,
            vocab_size=VOCAB,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
        )
    )
    model.train()
    before = _modes(model)
    with pytest.raises(ValueError, match="block"):
        _run(model, HeldOutBatchOneLoss([[1] * 8, [2] * 6]))
    assert _modes(model) == before


def test_a_network_of_one_fixed_length_propagates() -> None:
    """A network that takes only its training length (here a hook that
    refuses others) fails on a shorter sequence, which the task does not
    pad; the error is the network's."""
    model = _model()

    def only_eight(module: torch.nn.Module, args: Any, kwargs: Any) -> None:
        for value in [*args, *kwargs.values()]:
            x = getattr(value, "x", value)
            if isinstance(x, Tensor) and x.dim() >= 2 and x.shape[1] != 8:
                raise ValueError(f"this network takes 8 positions, got {x.shape[1]}")

    model.network.register_forward_pre_hook(only_eight, with_kwargs=True)
    model.train()
    before = _modes(model)
    with pytest.raises(ValueError, match="takes 8 positions"):
        _run(model, HeldOutBatchOneLoss([[1] * 8, [2] * 5]))
    assert _modes(model) == before


def test_the_mask_token_in_a_sequence_propagates() -> None:
    with pytest.raises(ValueError, match="mask token"):
        _run(_model(), HeldOutBatchOneLoss([[1, VOCAB - 1]]))


def test_a_non_finite_loss_is_reported() -> None:
    """A non-finite loss is kept, not dropped: the means are inf or NaN, the
    standard errors NaN, and ``non_finite_losses`` counts the losses; the JSON
    record writes them as strings."""
    model = _model(TableObjective([1.0] * VOCAB, inf_token=5, nan_token=6))
    infinite = _run(model, HeldOutBatchOneLoss([[5], [1, 1]], num_replicates=2))
    metrics = infinite.metrics
    assert metrics["batch_one_loss_token_weighted_mean"] == math.inf
    assert metrics["batch_one_loss_sequence_mean"] == math.inf
    assert math.isnan(metrics["batch_one_loss_token_weighted_mean_standard_error"])
    assert math.isnan(metrics["batch_one_loss_sequence_mean_standard_error"])
    assert metrics["non_finite_losses"] == 2.0
    assert infinite.per_example[0]["batch_one_loss"] == math.inf
    assert infinite.per_example[1]["batch_one_loss"] == 1.0
    record = json.loads(infinite.to_json())
    assert record["metrics"]["batch_one_loss_token_weighted_mean"] == "inf"
    not_a_number = _run(model, HeldOutBatchOneLoss([[6], [1]])).metrics
    assert math.isnan(not_a_number["batch_one_loss_token_weighted_mean"])
    assert not_a_number["non_finite_losses"] == 4.0


def test_one_replicate_has_no_standard_error() -> None:
    model = _table(ADVERSARIAL, noise=0.5)
    result = _run(model, HeldOutBatchOneLoss(SEQUENCES[:3], num_replicates=1))
    metrics = result.metrics
    assert math.isfinite(metrics["batch_one_loss_token_weighted_mean"])
    assert math.isnan(metrics["batch_one_loss_token_weighted_mean_standard_error"])
    assert math.isnan(metrics["batch_one_loss_sequence_mean_standard_error"])
    assert (
        json.loads(result.to_json())["metrics"][
            "batch_one_loss_sequence_mean_standard_error"
        ]
        == "nan"
    )


# --- modes ----------------------------------------------------------------------------


def test_modes_are_restored_and_no_gradient_is_kept() -> None:
    model = _table([1.0] * VOCAB)
    model.train()
    model.network.eval()  # a part that keeps itself in evaluation mode
    before = _modes(model)
    CALLS.clear()
    _run(model, HeldOutBatchOneLoss([[1, 2], [3]]))
    assert _modes(model) == before
    assert CALLS and all(not any(call["training"]) for call in CALLS)
    assert all(not call["grad"] for call in CALLS)


def test_modes_are_restored_on_an_exception() -> None:
    model = _model(TableObjective([1.0] * VOCAB, failing_token=7))
    model.train()
    before = _modes(model)
    with pytest.raises(RuntimeError, match="refuses"):
        _run(model, HeldOutBatchOneLoss([[1], [7], [2]]))
    assert _modes(model) == before


# --- objectives written outside the library, and a batch-coupled one ------------------


def test_the_set_diffusion_example_objective_works_unchanged() -> None:
    from examples.set_diffusion import (
        SetDiffusionObjective,
        SetDiffusionSampler,
        cyclic_letters,
        offset_schedule,
    )

    window, shape = offset_schedule(16, budget=2.0, lookahead=8.0)
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        bd3lm_config(
            vocab_size=9,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            dropout=0.0,
            objective=SetDiffusionObjective(window, shape),
            sampler=SetDiffusionSampler(window, shape),
        )
    )
    sequences = cyclic_letters(4, torch.Generator().manual_seed(0)).tolist()
    result = _run(model, HeldOutBatchOneLoss(sequences, num_replicates=2))
    assert math.isfinite(result.metrics["batch_one_loss_token_weighted_mean"])
    components = result.conditions["model"]["components"]
    assert components["objective"]["config"] == to_config(model.objective)
    seeds = _seeds(0, [2] * 4)
    with torch.no_grad():
        model.eval()
        loss = model(
            input_ids=torch.tensor([sequences[2]]),
            generator=torch.Generator().manual_seed(seeds[2][1]),
        ).loss
    assert result.per_example[2]["batch_one_loss/1"] == float(loss.double())


def test_a_batch_coupled_objective_gives_its_batch_one_value() -> None:
    """Outside the guarantee: the task still calls a batch-coupled objective
    on one sequence at a time, so its number is the mean of the rows'
    batch-one values (here their table values, the variance term being 0),
    not the loss the objective gives a multi-row batch."""
    values = [0.0] * VOCAB
    values[1], values[2] = 1.0, 3.0
    model = _model(CoupledObjective(values))
    sequences = [[1, 1], [2, 2]]
    result = _run(model, HeldOutBatchOneLoss(sequences))
    assert result.metrics["batch_one_loss_sequence_mean"] == 2.0
    with torch.no_grad():
        together = model(input_ids=torch.tensor(sequences)).loss
    assert float(together) == 3.0  # mean 2 plus variance 1


# --- record and registration ----------------------------------------------------------


def test_the_record_states_the_summation_and_seeds_without_overstating() -> None:
    # The overflow fallback halves the terms, which can lose a subnormal
    # residual, so the record does not call the summation exact; and only the
    # seed of a replicate is independent of R, the value being the same only
    # with deterministic execution and all randomness from the generators.
    definitions = HeldOutBatchOneLoss([[1, 2]]).config()["definitions"]
    assert definitions["summation"] == (
        "math.fsum over the examples in their order (the sum rounded once); "
        "when a partial sum overflows, the terms are first halved until none "
        "does, which keeps a small residual left by cancelling large terms "
        "except a subnormal one, which the halving can lose; IEEE addition in "
        "that order when a term is not finite"
    )
    assert definitions["seeds"].endswith(
        "so that the seed of replicate r of every example does not depend on R; "
        "its value is then the same with deterministic model execution and all "
        "randomness drawn from these generators"
    )


def test_the_record_states_what_was_computed() -> None:
    model = _table(ADVERSARIAL, noise=0.5)
    masks = [[True, True], [False, True]]
    result = _run(
        model,
        HeldOutBatchOneLoss([[1, 2], [3, 4]], target_masks=masks, num_replicates=2),
    )
    arguments = result.conditions["task"]["arguments"]
    assert arguments["num_replicates"] == 2
    assert arguments["with_target_masks"] is True
    assert set(arguments["estimand"]) == {
        "quantity",
        "mode",
        "randomness",
        "is_not",
        "comparable",
    }
    assert "not a likelihood" in arguments["estimand"]["is_not"]
    definitions = arguments["definitions"]
    assert (
        "sum_i n[i] v[i, r] / sum_i n[i]"
        in (definitions["batch_one_loss_token_weighted_mean"])
    )
    assert "standard_error" in definitions and "seeds" in definitions
    data = result.conditions["task"]["data"]
    assert data["scored_tokens"] == 3 and data["context_tokens"] == 1
    assert "order" in data
    other = HeldOutBatchOneLoss([[1, 2], [3, 4]], target_masks=[[True] * 2] * 2)
    assert other.provenance()["examples_sha256"] != data["examples_sha256"]
    unmasked = HeldOutBatchOneLoss([[1, 2], [3, 4]])
    assert unmasked.provenance()["examples_sha256"] != data["examples_sha256"]
    model_record = result.conditions["model"]
    assert model_record["components"]["objective"]["config"]["type"] == (
        "held_out_test_table"
    )
    assert "parameter_dtypes" in model_record
    assert result.conditions["device"] == "cpu"
    json.loads(result.to_json())


def test_the_task_is_registered() -> None:
    assert "held_out_batch_one_loss" in registered_tasks()
    task = make_task("held_out_batch_one_loss", sequences=[[1, 2]], num_replicates=2)
    assert isinstance(task, HeldOutBatchOneLoss)
    assert task.name == "held_out_batch_one_loss"
