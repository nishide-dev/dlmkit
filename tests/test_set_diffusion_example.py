"""The set-diffusion example (examples/set_diffusion.py) against exact
computations on tiny cases.

- The order distribution: the frequencies of the orders follow the
  position-offset schedule's exact order probabilities (computed by
  integration, independently of the sampling code); a window of at most
  ``1 / L`` gives the left-to-right order, a window of 1 uniformly random
  orders; a grid groups equal rounded times.
- The objective with the exact conditionals of a small joint distribution
  ``q`` read through the state's structure and positions: with sets of one
  position the loss is ``-log q(x)`` (or ``-log q(targets | context)``) for
  every order; with larger sets it is the closed form of the factorized
  sets; in expectation over the orders, the loss of a small network is its
  exact expectation.
- Reductions: contiguous, fixed-size, left-to-right sets are block diffusion
  at ``t = 1``; and earlier sets do not see later ones.
- The sampler: with exact conditionals the output follows ``q`` (also given
  fixed positions); each call holds the committed tokens in commit order and
  the next set; its predictions are those of training.
"""

import itertools
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import (
    block_diffusion_structure,
    two_stream_position_ids,
    two_stream_structure,
)
from dlmkit.methods import DiffusionMethod, dream_method, llada_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import BlockDiffusionObjective, MDLMObjective, Objective
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import Sampler
from dlmkit.schedules import ClippedUniformTimeSampler, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from examples.set_diffusion import (
    SetDiffusionObjective,
    SetDiffusionSampler,
    draw_ranks,
    offset_schedule,
    position_offsets,
    query_state,
    reveal_times,
    set_causal_structure,
    set_ranks,
    training_state,
)
from tests.support import published_layouts

# --- A small exact distribution, and a model that predicts its conditionals -----------

VOCAB, LENGTH = 3, 4
MASK = VOCAB
OUTCOMES = torch.tensor(list(itertools.product(range(VOCAB), repeat=LENGTH)))
# A correlated joint over {0, 1, 2}^4 that factorizes over no split of the
# positions.
_weights = torch.rand(
    len(OUTCOMES), generator=torch.Generator().manual_seed(0), dtype=torch.float64
)
WEIGHTS = (_weights + 0.05) / (_weights + 0.05).sum()


def joint_probability(x: Tensor, known: Tensor) -> Tensor:
    """``q(x at the known positions)``, the others marginalised; ``[B]`` from
    ``[B, L]`` tokens and a ``[B, L]`` bool mask."""
    agree = (OUTCOMES[None] == x[:, None]) | ~known[:, None]
    return (WEIGHTS[None] * agree.all(-1)).sum(-1)


def conditional_nll(x: Tensor, position: int, context: Tensor) -> Tensor:
    """``-log q(x^position | x at the context positions)``, ``[B]``."""
    with_it = context.clone()
    with_it[:, position] = True
    return -(joint_probability(x, with_it) / joint_probability(x, context)).log()


class _OracleNetwork(nn.Module):
    """Declares the capabilities the sampler requires; never called."""

    capabilities = ("attention_structure", "position_ids")

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        raise AssertionError("the oracle predicts without its network")


class Oracle:
    """At each masked position of a state, the exact conditional of ``q`` at
    that position's original position given the unmasked, valid tokens the
    structure lets it attend to, at their positions (the prediction of a
    perfectly trained model, which sees only what the state allows); a
    certain prediction at the other positions. Computed in float64; records
    every state."""

    def __init__(self) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.representation = None
        self.parameterization = SUBSParameterization()
        self.network = _OracleNetwork()
        # The objective that trains predictions under a set-causal structure,
        # which the sampler requires of the model.
        self.objective = SetDiffusionObjective(1.0)
        self.states: list[DiffusionState] = []

    def predict(self, state: DiffusionState) -> Prediction:
        self.states.append(state)
        x = state.x
        batch, n = x.shape
        assert state.attention_structure is not None
        assert state.position_ids is not None
        allowed = state.attention_structure.expand(batch, 1, n, n)[:, 0]
        positions = state.position_ids.expand(batch, n)
        valid = (
            torch.ones_like(x, dtype=torch.bool)
            if state.attention_mask is None
            else state.attention_mask
        )
        seen = allowed & ((x != MASK) & valid)[:, None, :]  # [B, query, key]
        at = OUTCOMES[:, positions].permute(1, 2, 0)  # [B, n, K]
        agree = at == x[..., None]  # [B, key, K]
        consistent = (~seen[..., None] | agree[:, None]).all(2)  # [B, query, K]
        weight = WEIGHTS * consistent
        probs = torch.zeros(batch, n, VOCAB + 1, dtype=torch.float64)
        probs.scatter_add_(2, at, weight)
        probs = probs / probs.sum(-1, keepdim=True)
        certain = torch.zeros_like(probs).scatter_(2, x[..., None].clamp(max=MASK), 1.0)
        masked = (x == MASK)[..., None]
        return Prediction(log_probs=torch.where(masked, probs, certain).log())


def draw_from_q(count: int, seed: int) -> Tensor:
    index = torch.multinomial(
        WEIGHTS, count, replacement=True, generator=torch.Generator().manual_seed(seed)
    )
    return OUTCOMES[index]


# --- The order distribution -----------------------------------------------------------


def order_probabilities(length: int, window: float, shape: float) -> dict[tuple, float]:
    """The exact probability of each order of three positions under the
    shaped position-offset schedule (Suppl. H, eq. 46), by integration:
    ``P(R_a < R_b < R_c) = E[F_a(R_b) (1 - F_c(R_b))]`` with ``R_b = a_b + w
    u^(1/k)`` and ``F_l(r) = clip((r - a_l) / w, 0, 1)^k``, the expectation
    over ``u`` uniform on ``[0, 1]`` by the midpoint rule with 2 million
    points (an integrand bounded by 1 and piecewise smooth; error far below
    the Monte Carlo tolerances that use it)."""
    assert length == 3
    a = [i / (length - 1) * (1 - window) for i in range(length)]
    points = 2_000_000
    u = (torch.arange(points, dtype=torch.float64) + 0.5) / points

    def cdf(position: int, r: Tensor) -> Tensor:
        return ((r - a[position]) / window).clamp(0.0, 1.0).pow(shape)

    result = {}
    for order in itertools.permutations(range(length)):
        first, middle, last = order
        r = a[middle] + window * u.pow(1.0 / shape)
        result[order] = float((cdf(first, r) * (1 - cdf(last, r))).mean())
    return result


def order_of(ranks: Tensor) -> list[tuple[int, ...]]:
    """The order (positions by increasing rank) of each row of singleton
    ranks."""
    return [tuple(row) for row in torch.argsort(ranks, dim=1).tolist()]


def test_offsets_and_reveal_times_follow_the_equations() -> None:
    # eq. 40: evenly spaced from 0 to 1 - w.
    torch.testing.assert_close(
        position_offsets(5, 0.2),
        torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8], dtype=torch.float64),
        rtol=0,
        atol=1e-15,
    )
    assert torch.equal(position_offsets(1, 0.5), torch.zeros(1, dtype=torch.float64))
    # eq. 76, with the uniforms of the same generator.
    times = reveal_times(
        2, 5, window=0.2, shape=0.5, generator=torch.Generator().manual_seed(0)
    )
    u = torch.rand(
        2, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    assert torch.equal(times, position_offsets(5, 0.2) + 0.2 * u.pow(2.0))


@pytest.mark.parametrize(("window", "shape"), [(0.5, 1.0), (0.6, 0.5), (0.4, 2.0)])
def test_the_orders_follow_the_schedules_exact_probabilities(
    window: float, shape: float
) -> None:
    exact = order_probabilities(3, window, shape)
    assert abs(sum(exact.values()) - 1.0) < 1e-6
    n = 20_000
    given = torch.zeros(n, 3, dtype=torch.bool)
    ranks = draw_ranks(
        given,
        window=window,
        shape=shape,
        grid=None,
        generator=torch.Generator().manual_seed(1),
    )
    orders = order_of(ranks)
    for order, p in exact.items():
        frequency = orders.count(order) / n
        # Five standard deviations of a frequency over n independent orders.
        assert abs(frequency - p) <= 5 * math.sqrt(p * (1 - p) / n), (order, frequency)


@pytest.mark.parametrize("length", [1, 2, 5, 16])
@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_a_window_of_at_most_one_over_l_is_left_to_right(
    length: int, fraction: float
) -> None:
    # Suppl. F: the windows [a^l, a^l + w] are disjoint, so the order is the
    # identity with probability 1 (the sets are single positions).
    ranks = draw_ranks(
        torch.zeros(4000, length, dtype=torch.bool),
        window=fraction / length,
        shape=0.7,
        grid=None,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.equal(ranks, torch.arange(1, length + 1).expand_as(ranks))


@pytest.mark.parametrize("shape", [1.0, 0.5])
def test_a_window_of_one_gives_uniformly_random_orders(shape: float) -> None:
    # Every offset is 0, so the reveal times are independent and identically
    # distributed and every order has probability 1 / 3! (the any-order
    # autoregressive case, Suppl. D).
    n = 12_000
    ranks = draw_ranks(
        torch.zeros(n, 3, dtype=torch.bool),
        window=1.0,
        shape=shape,
        grid=None,
        generator=torch.Generator().manual_seed(2),
    )
    orders = order_of(ranks)
    p = 1 / 6
    for order in itertools.permutations(range(3)):
        frequency = orders.count(order) / n
        assert abs(frequency - p) <= 5 * math.sqrt(p * (1 - p) / n), (order, frequency)


def test_given_positions_come_first_and_a_grid_groups_equal_rounded_times() -> None:
    times = torch.tensor(
        [[0.40, 0.05, 0.30, 0.125, 0.90, 0.33], [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]],
        dtype=torch.float64,
    )
    given = torch.tensor(
        [[False, False, True, False, False, False], [True] + [False] * 5]
    )
    assert set_ranks(times, given).tolist() == [[4, 1, 0, 2, 5, 3], [0, 1, 2, 3, 4, 5]]
    # Rounded to quarters: 0.40 -> 0.5, 0.05 -> 0, 0.125 -> 0 (a tie: the
    # lower point), 0.90 -> 1, 0.33 -> 0.25, and 0.30 is given; in the second
    # row 0.20 and 0.30 -> 0.25, and 0.40, 0.50 (a tie) and 0.60 -> 0.5.
    assert set_ranks(times, given, grid=4).tolist() == [
        [3, 1, 0, 1, 4, 2],
        [0, 1, 1, 2, 2, 2],
    ]


def test_the_draws_do_not_depend_on_which_positions_are_given() -> None:
    given = torch.tensor([[False, True, False, False, True, False]])
    free = draw_ranks(
        torch.zeros_like(given),
        window=0.5,
        shape=1.0,
        grid=None,
        generator=torch.Generator().manual_seed(3),
    )
    partly = draw_ranks(
        given,
        window=0.5,
        shape=1.0,
        grid=None,
        generator=torch.Generator().manual_seed(3),
    )
    assert bool((partly[given] == 0).all())
    # The free positions keep their relative order.
    assert torch.equal(torch.argsort(free[~given]), torch.argsort(partly[~given]))


def test_offset_schedule_follows_the_budget_and_the_lookahead() -> None:
    window, shape = offset_schedule(16, budget=2.0, lookahead=8.0)
    assert window == pytest.approx(8 / 24)
    assert shape == pytest.approx(2.0 / (16 * 8 / 24 - 2.0))
    # eq. 52: the expected budget of the shaped schedule is L w k / (k + 1).
    assert 16 * window * shape / (shape + 1) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="L w > budget"):
        offset_schedule(16, budget=8.0, lookahead=1.0)


@pytest.mark.parametrize(
    ("window", "shape", "grid"),
    [
        (0.0, 1.0, None),
        (1.5, 1.0, None),
        (0.5, 0.0, None),
        (0.5, 1.0, 0),
        (0.5, 1.0, True),
    ],
)
def test_options_that_define_no_order_are_refused(
    window: float, shape: float, grid: Any
) -> None:
    with pytest.raises(ValueError):
        SetDiffusionObjective(window, shape, grid)
    with pytest.raises(ValueError):
        SetDiffusionSampler(window, shape, grid)


# --- The objective with exact conditionals -------------------------------------------


def _total(
    objective: SetDiffusionObjective, model: Any, x: Tensor, ranks: Tensor, **kw: Any
) -> Tensor:
    """The objective's summed negative log-likelihood (loss times scored
    tokens)."""
    out = objective.loss_given_ranks(model, x, ranks, **kw)
    scored = int((ranks > 0).sum())
    return out.loss * scored


@pytest.mark.parametrize("window", [0.4, 0.7, 1.0])
def test_with_exact_conditionals_the_loss_is_minus_log_q_for_every_order(
    window: float,
) -> None:
    # Sets of one position: the chain rule makes the sum of the conditionals
    # -log q(x) whatever the order (eq. 9 is then tight).
    x = draw_from_q(64, seed=1)
    ranks = draw_ranks(
        torch.zeros_like(x, dtype=torch.bool),
        window=window,
        shape=0.6,
        grid=None,
        generator=torch.Generator().manual_seed(4),
    )
    assert len(set(order_of(ranks))) > 1
    objective = SetDiffusionObjective(window, 0.6)
    exact = -joint_probability(x, torch.ones_like(x, dtype=torch.bool)).log().sum()
    total = _total(objective, Oracle(), x, ranks)
    torch.testing.assert_close(total, exact, rtol=1e-12, atol=0)


def test_with_context_and_padding_the_loss_is_minus_log_q_of_the_targets() -> None:
    x = draw_from_q(64, seed=2)
    generator = torch.Generator().manual_seed(5)
    target_mask = torch.rand(64, LENGTH, generator=generator) < 0.6
    attention_mask = torch.ones_like(target_mask)
    attention_mask[::3, -1] = False  # right padding in every third row
    target_mask[:, 0] |= True  # every row scores something
    scored = target_mask & attention_mask
    ranks = draw_ranks(~scored, window=0.5, shape=1.0, grid=None, generator=generator)
    objective = SetDiffusionObjective(0.5)
    total = _total(
        objective,
        Oracle(),
        x,
        ranks,
        attention_mask=attention_mask,
        target_mask=target_mask,
    )
    context = attention_mask & ~target_mask
    exact = (
        -(joint_probability(x, attention_mask) / joint_probability(x, context))
        .log()
        .sum()
    )
    torch.testing.assert_close(total, exact, rtol=1e-12, atol=0)


@pytest.mark.parametrize("grid", [1, 2, 3])
def test_with_sets_the_loss_is_the_closed_form_of_the_factorized_sets(
    grid: int,
) -> None:
    # Each position of a set is predicted from the earlier sets only (Sec.
    # 5.1); the closed form sums -log q(x^l | x^{<sigma_n(l)}) by
    # marginalisation.
    x = draw_from_q(32, seed=3)
    ranks = draw_ranks(
        torch.zeros_like(x, dtype=torch.bool),
        window=0.6,
        shape=1.0,
        grid=grid,
        generator=torch.Generator().manual_seed(6),
    )
    assert bool((ranks.max(dim=1).values < LENGTH).any())  # a set of two or more
    closed = torch.zeros((), dtype=torch.float64)
    for position in range(LENGTH):
        earlier = ranks < ranks[:, position : position + 1]
        closed = closed + conditional_nll(x, position, earlier).sum()
    total = _total(SetDiffusionObjective(0.6, grid=grid), Oracle(), x, ranks)
    torch.testing.assert_close(total, closed, rtol=1e-12, atol=0)


def test_forward_is_the_loss_of_the_order_it_draws() -> None:
    x = draw_from_q(16, seed=4)
    objective = SetDiffusionObjective(0.4, 0.6)
    model = Oracle()
    drawn = objective(model, x, generator=torch.Generator().manual_seed(7)).loss
    ranks = draw_ranks(
        torch.zeros_like(x, dtype=torch.bool),
        window=0.4,
        shape=0.6,
        grid=None,
        generator=torch.Generator().manual_seed(7),
    )
    assert torch.equal(drawn, objective.loss_given_ranks(model, x, ranks).loss)


def test_ranks_that_do_not_fit_the_scored_positions_are_refused() -> None:
    x = draw_from_q(2, seed=5)
    objective = SetDiffusionObjective(0.5)
    model = Oracle()
    ranks = torch.arange(1, LENGTH + 1).expand_as(x)
    target_mask = torch.ones_like(x, dtype=torch.bool)
    target_mask[:, 0] = False
    with pytest.raises(ValueError, match="0 exactly at the positions"):
        objective.loss_given_ranks(model, x, ranks, target_mask=target_mask)
    with pytest.raises(ValueError, match="integers"):
        objective.loss_given_ranks(model, x, ranks.double())
    with pytest.raises(ValueError, match="mask token"):
        objective.loss_given_ranks(model, torch.full_like(x, MASK), ranks)


# --- A small network ------------------------------------------------------------------

LETTERS, SEQ = 8, 8


def method_with(objective: Objective) -> DiffusionMethod:
    return DiffusionMethod(
        MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), LETTERS),
        SUBSParameterization(),
        objective,
    )


def tiny_model(objective: Any = None) -> Any:
    """A small DDiT model in eval mode whose parameters are all drawn from
    N(0, 0.3^2): DDiT initialises its output layer at zero (adaLN-Zero), which
    would make every prediction uniform and every comparison trivial."""
    network = DDiTModel(
        DDiTConfig(
            vocab_size=LETTERS + 1,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            cond_dim=16,
            dropout=0.0,
        )
    )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
    method = method_with(objective or SetDiffusionObjective(0.5))
    return method.bind(network).eval()


def letters(batch: int, seed: int, length: int = SEQ) -> Tensor:
    return torch.randint(
        0, LETTERS, (batch, length), generator=torch.Generator().manual_seed(seed)
    )


@pytest.mark.parametrize("block_size", [1, 2, 4, 8])
@pytest.mark.parametrize("padded", [False, True])
def test_contiguous_left_to_right_sets_are_block_diffusion_at_t_1(
    block_size: int, padded: bool
) -> None:
    # Suppl. C with every set fully masked: sets of block_size contiguous
    # positions, left to right, are the blocks of BlockDiffusionObjective at
    # t = 1 under the process's linear schedule (alpha(1) = 0: every scored
    # position masked, weight 1). The two states are the same up to their
    # time, which DDiT without time conditioning does not read, and up to the
    # rows of padded queries, which no valid query attends to: the
    # predictions at the scored positions are equal bit for bit, and the
    # losses within the rounding of their different summation orders.
    # (Context positions are not part of the claim: here they are given to
    # every set, while block diffusion keeps them in their block.)
    model = tiny_model()
    x = letters(4, seed=0)
    attention_mask = None
    scored = torch.ones_like(x, dtype=torch.bool)
    if padded:
        attention_mask = torch.ones_like(scored)
        attention_mask[1, -block_size:] = False  # a whole block of padding
        attention_mask[2, -1] = False  # part of a block
        scored = attention_mask
    ranks = torch.where(scored, torch.arange(SEQ) // block_size + 1, 0)
    mine = training_state(x, ranks, LETTERS, attention_mask)
    assert mine.position_ids is not None
    assert torch.equal(mine.position_ids, two_stream_position_ids(SEQ))
    if not padded:
        assert mine.attention_structure is not None
        assert torch.equal(
            mine.attention_structure,
            block_diffusion_structure(SEQ, block_size).expand(4, -1, -1, -1),
        )
    t = torch.ones(4, SEQ)
    theirs = DiffusionState(
        x=torch.cat([torch.where(scored, LETTERS, x), x], 1),
        t=torch.cat([t, torch.zeros_like(t)], 1),
        attention_mask=mine.attention_mask,
        attention_structure=block_diffusion_structure(SEQ, block_size),
        position_ids=two_stream_position_ids(SEQ),
    )
    assert torch.equal(mine.x, theirs.x)
    noisy = torch.cat([scored, torch.zeros_like(scored)], 1)
    with torch.no_grad():
        mine_log_probs = model.predict(mine).log_probs
        their_log_probs = model.predict(theirs).log_probs
        assert mine_log_probs is not None and their_log_probs is not None
        assert torch.equal(mine_log_probs[noisy], their_log_probs[noisy])

        sets = SetDiffusionObjective(0.5).loss_given_ranks(
            model, x, ranks, attention_mask
        )
        block = BlockDiffusionObjective(
            block_size, ClippedUniformTimeSampler(1.0, 1.0)
        )(model, x, attention_mask, generator=torch.Generator().manual_seed(0))
    # Positive terms summed in different orders: within n float32 roundings.
    n = int(scored.sum())
    torch.testing.assert_close(
        sets.loss, block.loss, rtol=n * torch.finfo(torch.float32).eps, atol=0
    )


def test_earlier_sets_do_not_see_later_ones() -> None:
    model = tiny_model()
    x = letters(3, seed=1)
    ranks = draw_ranks(
        torch.zeros_like(x, dtype=torch.bool),
        window=0.5,
        shape=1.0,
        grid=2 * SEQ,
        generator=torch.Generator().manual_seed(8),
    )
    cut = ranks.max(dim=1, keepdim=True).values // 2
    changed = torch.where(ranks > cut, (x + 1) % LETTERS, x)
    with torch.no_grad():
        before = model.predict(training_state(x, ranks, LETTERS, None)).log_probs
        after = model.predict(training_state(changed, ranks, LETTERS, None)).log_probs
    early = torch.cat([ranks <= cut, torch.zeros_like(ranks, dtype=torch.bool)], 1)
    assert torch.equal(before[early], after[early])


def _expected_per_token_loss(model: Any, x: Tensor, window: float, shape: float):
    """The exact mean and standard deviation over the orders of the
    per-token loss of one sequence of three positions."""
    objective = SetDiffusionObjective(window, shape)
    values, probabilities = [], []
    for order, p in order_probabilities(3, window, shape).items():
        ranks = torch.empty(1, 3, dtype=torch.long)
        ranks[0, list(order)] = torch.arange(1, 4)
        with torch.no_grad():
            values.append(float(objective.loss_given_ranks(model, x, ranks).loss))
        probabilities.append(p)
    mean = sum(p * v for p, v in zip(probabilities, values, strict=True))
    variance = sum(
        p * (v - mean) ** 2 for p, v in zip(probabilities, values, strict=True)
    )
    return mean, math.sqrt(variance)


@pytest.mark.parametrize(("window", "shape"), [(0.6, 0.5), (1.0, 1.0)])
def test_the_loss_estimates_its_exact_expectation_over_orders(
    window: float, shape: float
) -> None:
    model = tiny_model(SetDiffusionObjective(window, shape))
    x = letters(1, seed=2, length=3)
    mean, deviation = _expected_per_token_loss(model, x, window, shape)
    assert deviation > 0
    n = 4000
    with torch.no_grad():
        estimate = model.objective(
            model, x.expand(n, 3), generator=torch.Generator().manual_seed(9)
        ).loss
    # Every row has three scored tokens, so the loss is the mean of the rows'
    # per-token losses, each over its own order: five standard errors.
    assert abs(float(estimate) - mean) < 5 * deviation / math.sqrt(n)


def test_a_network_without_a_structure_is_refused_at_assembly() -> None:
    # Dream with its published shift of the output declares no structure;
    # LLaDA and Dream without the shift do.
    objective = SetDiffusionObjective(0.5)
    mask = published_layouts.MASK
    dream = published_layouts.tiny_model("dream")
    method = dream_method(mask_token_id=mask).swap(objective=objective)
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        method.bind(dream)
    dream.config.shift_logits = False
    method.bind(dream)
    llada_method(mask_token_id=mask).swap(objective=objective).bind(
        published_layouts.tiny_model("llada")
    )


def test_the_objective_and_the_network_are_saved_and_read_back(
    tmp_path: Path,
) -> None:
    objective = SetDiffusionObjective(0.25, 0.6, grid=4)
    assert to_config(objective) == {
        "type": "set_diffusion",
        "window": 0.25,
        "shape": 0.6,
        "grid": 4,
    }
    model = tiny_model(objective)
    # The model holds the network alone; the objective is its configuration.
    model.network.save_pretrained(tmp_path)
    written = json.dumps(to_config(objective))
    read = from_config(json.loads(written), kind=Objective)
    assert isinstance(read, SetDiffusionObjective)
    assert to_config(read) == to_config(objective)
    again = method_with(read).bind(DDiTModel.from_pretrained(tmp_path)).eval()
    x = letters(2, seed=3)
    with torch.no_grad():
        first = model(input_ids=x, generator=torch.Generator().manual_seed(1)).loss
        second = again(input_ids=x, generator=torch.Generator().manual_seed(1)).loss
    assert torch.equal(first, second)
    sampler = Sampler.from_config(to_config(SetDiffusionSampler(0.3, grid=2)))
    assert isinstance(sampler, SetDiffusionSampler) and sampler.grid == 2


# --- The sampler ----------------------------------------------------------------------


@pytest.mark.parametrize(("window", "shape"), [(0.4, 0.6), (1.0, 1.0)])
@pytest.mark.parametrize("fixed", [None, 2])
def test_with_exact_conditionals_the_output_follows_q(
    window: float, shape: float, fixed: int | None
) -> None:
    n = 4000
    options: dict[str, Any] = {"batch_size": n, "seq_len": LENGTH}
    known = torch.zeros(1, LENGTH, dtype=torch.bool)
    target = torch.zeros(1, LENGTH, dtype=torch.long)
    if fixed is not None:
        # A fixed position in the middle: the output follows q given it.
        known[0, fixed] = True
        target[0, fixed] = 1
        prompt_mask = known.expand(n, -1)
        options = {
            "prompt_ids": torch.where(prompt_mask, 1, 0),
            "prompt_mask": prompt_mask,
        }
    out = SetDiffusionSampler(window, shape).sample_bound(
        Oracle(), generator=torch.Generator().manual_seed(0), **options
    )
    assert out.nfe == LENGTH - (fixed is not None)
    normaliser = float(joint_probability(target, known))
    for outcome in OUTCOMES[(OUTCOMES[:, known[0]] == 1).all(-1) | (fixed is None)]:
        p = float(WEIGHTS[(outcome == OUTCOMES).all(-1)]) / normaliser
        frequency = float((out.tokens == outcome).all(-1).double().mean())
        # Five standard deviations of a frequency over n draws.
        assert abs(frequency - p) < 5 * math.sqrt(p * (1 - p) / n), (outcome, p)


@pytest.mark.parametrize("grid", [None, 3])
def test_each_call_holds_the_committed_tokens_in_commit_order_and_the_next_set(
    grid: int | None,
) -> None:
    oracle = Oracle()
    rows = 5
    prompt_mask = torch.tensor([[False, True, False, False]] * rows)
    out = SetDiffusionSampler(0.6, grid=grid).sample_bound(
        oracle,
        prompt_ids=torch.where(prompt_mask, 2, 0),
        prompt_mask=prompt_mask,
        generator=torch.Generator().manual_seed(1),
    )
    assert bool((out.tokens[:, 1] == 2).all())
    # The order is the first draw from the generator (the prior draws nothing).
    ranks = draw_ranks(
        prompt_mask,
        window=0.6,
        shape=1.0,
        grid=grid,
        generator=torch.Generator().manual_seed(1),
    )
    assert out.nfe == len(oracle.states) == int(ranks.max())
    for step, state in enumerate(oracle.states, start=1):
        assert state.position_ids is not None and state.attention_structure is not None
        positions = state.position_ids
        entry_ranks = ranks.gather(1, positions)
        # Commit order: by rank, then position, the prompt first; the
        # positions of rank at most `step`, cut after the longest row.
        assert bool((entry_ranks[:, 1:] >= entry_ranks[:, :-1]).all())
        assert bool((positions[:, 0] == 1).all())
        assert positions.shape[1] == int((ranks <= step).sum(1).max())
        # Committed entries hold the final tokens; the set of rank `step`, and
        # any later entries, hold the mask.
        committed = entry_ranks < step
        assert torch.equal(
            state.x[committed], out.tokens.gather(1, positions)[committed]
        )
        assert bool((state.x[~committed] == MASK).all())
        assert torch.equal(
            state.attention_structure[:, 0],
            entry_ranks[:, None, :] <= entry_ranks[:, :, None],
        )
    if grid is None:
        assert all(int((s.x == MASK).sum(1).max()) == 1 for s in oracle.states)
    else:
        assert any(int((s.x == MASK).sum(1).max()) > 1 for s in oracle.states)


def test_the_sampler_predicts_as_training_does() -> None:
    # A set's prediction in the sampler's call (committed tokens in commit
    # order, original positions) equals its prediction in the training state
    # (the tokens in place, both copies at 0 .. L - 1): the same attention
    # pattern and relative positions, in matrices of other shapes, so equal
    # within float32 rounding (equal bit for bit in the cases measured: eight
    # seeds, with and without a grid).
    model = tiny_model()
    x = letters(4, seed=4)
    for grid in (None, 4):
        ranks = draw_ranks(
            torch.zeros_like(x, dtype=torch.bool),
            window=0.5,
            shape=0.7,
            grid=grid,
            generator=torch.Generator().manual_seed(10),
        )
        with torch.no_grad():
            trained = model.predict(training_state(x, ranks, LETTERS, None)).log_probs
            for step in range(1, int(ranks.max()) + 1):
                canvas = torch.where(ranks < step, x, LETTERS)
                state, positions = query_state(canvas, ranks, step)
                sampled = model.predict(state).log_probs
                query = ranks.gather(1, positions) == step
                rows = torch.arange(4)[:, None].expand_as(query)
                torch.testing.assert_close(
                    sampled[query],
                    trained[rows[query], positions[query]],
                    rtol=5e-6,
                    atol=5e-6,
                )


def test_structures_follow_the_ranks() -> None:
    ranks = torch.tensor([[0, 2, 1, 2]])
    single = set_causal_structure(ranks)[0, 0]
    assert single.tolist() == [
        [True, False, False, False],
        [True, True, True, True],
        [True, False, True, False],
        [True, True, True, True],
    ]
    state = training_state(torch.zeros(1, 4, dtype=torch.long), ranks, LETTERS, None)
    assert state.attention_structure is not None
    assert torch.equal(state.attention_structure, two_stream_structure(ranks))
    two = state.attention_structure[0, 0]
    noisy_noisy, noisy_clean = two[:4, :4], two[:4, 4:]
    clean_noisy, clean_clean = two[4:, :4], two[4:, 4:]
    assert torch.equal(noisy_noisy, ranks[0][None, :] == ranks[0][:, None])
    assert torch.equal(noisy_clean, ranks[0][None, :] < ranks[0][:, None])
    assert not bool(clean_noisy.any())
    assert torch.equal(clean_clean, single)


def test_every_draw_comes_from_the_generator() -> None:
    model = tiny_model()
    sampler = SetDiffusionSampler(0.5, grid=4)
    state = torch.get_rng_state()
    first = sampler.sample_bound(
        model, batch_size=3, seq_len=SEQ, generator=torch.Generator().manual_seed(2)
    )
    assert torch.equal(torch.get_rng_state(), state)
    second = sampler.sample_bound(
        model, batch_size=3, seq_len=SEQ, generator=torch.Generator().manual_seed(2)
    )
    assert torch.equal(first.tokens, second.tokens) and first.nfe == second.nfe
    assert bool((first.tokens != LETTERS).all())


def test_what_the_sampler_cannot_sample_is_refused() -> None:
    oracle = Oracle()
    oracle.parameterization = SoftmaxParameterization()  # ty: ignore[invalid-assignment] - another parameterization on purpose
    with pytest.raises(IncompatibleComponentsError, match="zero_mask_probability"):
        SetDiffusionSampler(0.5).sample_bound(oracle, batch_size=1, seq_len=LENGTH)

    class _Plain(nn.Module):
        def forward(self, *args: Any, **kwargs: Any) -> Tensor:
            raise AssertionError

    blind = Oracle()
    blind.network = _Plain()  # ty: ignore[invalid-assignment] - a network without capabilities on purpose
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        SetDiffusionSampler(0.5).sample_bound(blind, batch_size=1, seq_len=LENGTH)
    with pytest.raises(IncompatibleComponentsError, match="padding"):
        SetDiffusionSampler(0.5).sample_bound(
            Oracle(),
            prompt_ids=torch.tensor([[0, 1]]),
            attention_mask=torch.tensor([[False, True]]),
            seq_len=LENGTH,
        )


def test_a_model_whose_objective_needs_no_structure_is_refused() -> None:
    # An MDLM model on a capable DDiT with SUBS: its predictions were not
    # trained under set-causal, partly committed states, so the sampler
    # refuses it before anything is drawn.
    model = tiny_model(MDLMObjective())
    generator = torch.Generator().manual_seed(0)
    before = generator.get_state()
    with pytest.raises(IncompatibleComponentsError, match="attention structure"):
        SetDiffusionSampler(0.5).sample_bound(
            model, batch_size=2, seq_len=SEQ, generator=generator
        )
    assert torch.equal(generator.get_state(), before)
    # A model whose objective requires the structure passes (block diffusion
    # here: an experiment with set orders, not its trained factorization).
    method = model.method.swap(objective=BlockDiffusionObjective(4))
    model = method.bind(model.network).eval()
    out = SetDiffusionSampler(0.5).sample_bound(
        model, batch_size=2, seq_len=SEQ, generator=generator
    )
    assert out.nfe == SEQ
