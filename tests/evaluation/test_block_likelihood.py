"""The block-diffusion likelihood bound (``masked_diffusion_nelbo`` with a
``block_size``): exact values by enumeration and the chain rule, the
estimator's draws against them, its convergence with a tolerance derived
from the sample count, its relations to the masked-diffusion estimator (one
block) and to the autoregressive likelihood (blocks of one), padding and
context, the refusals (before any random number is drawn), and the task."""

import itertools
import math
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import MaskedLikelihoodBound, evaluate_bound
from dlmkit.evaluation.metrics.likelihood import (
    _check_masked_bound,
    _masked_diffusion_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import (
    block_causal_structure,
    block_diffusion_structure,
    two_stream_position_ids,
)
from dlmkit.methods import BoundMethod, bd3lm_method, mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import BlockDiffusionObjective, MDLMObjective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.schedules import InterpolatingSchedule, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

V = 3  # clean tokens 0, 1, 2; the mask is 3
MASK = V


class _Provides(Parameterization):
    """Declares the log-probabilities that the stand-in models predict
    themselves (they never call it)."""

    provides = ("log_probs",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        raise AssertionError("the stand-in model predicts without it")


class _Capable:
    """A stand-in network that declares what the block estimator requires."""

    capabilities = ("attention_structure", "position_ids", "positionwise_time")


class ExactBlockPosterior:
    """A model whose prediction at a noisy position of block ``b`` is the
    exact conditional ``q(x_0^i | visible tokens of block b, clean blocks
    < b)`` of a distribution ``p0`` over short sequences, by enumeration.

    It reads only what the two-stream structure allows a noisy position to
    see (the noisy tokens of its own block and the clean tokens of the
    earlier blocks), and checks that the state carries that structure and
    the positions of both halves. It does not read the time. Its objective
    requires the structure, as a block-diffusion model's does."""

    def __init__(
        self, p0: dict[tuple[int, ...], float], block_size: int, length: int
    ) -> None:
        self.p0 = p0
        self.block_size = block_size
        self.length = length
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.parameterization = _Provides()
        self.representation = None
        self.network = _Capable()
        self.objective = BlockDiffusionObjective(block_size)

    def predict(self, state: DiffusionState) -> Prediction:
        n, size = self.length, self.block_size
        assert state.x.shape[1] == 2 * n
        assert state.attention_structure is not None
        assert torch.equal(
            state.attention_structure, block_diffusion_structure(n, size)
        )
        assert state.position_ids is not None
        assert torch.equal(state.position_ids, two_stream_position_ids(n))
        assert torch.equal(state.t[:, n:], torch.zeros_like(state.t[:, n:]))
        # The clean half's predictions are not read by the estimator.
        uniform = torch.full((V + 1,), -math.log(V + 1), dtype=torch.float64)
        rows = []
        for full in state.x.tolist():
            noisy, clean = full[:n], full[n:]
            row = []
            for i in range(n):
                block = i // size
                weights = torch.zeros(V + 1, dtype=torch.float64)
                for x0, p in self.p0.items():
                    fits = all(
                        x0[j] == clean[j]
                        if j // size < block
                        else noisy[j] in (x0[j], MASK)
                        for j in range(n)
                        if j // size <= block
                    )
                    if fits:
                        weights[x0[i]] += p
                row.append((weights / weights.sum()).log())
            rows.append(torch.stack(row + [uniform] * n))
        return Prediction(log_probs=torch.stack(rows))


P0: dict[tuple[int, ...], float] = {
    (0, 0, 1, 2): 0.3,
    (0, 1, 1, 1): 0.1,
    (1, 1, 2, 0): 0.25,
    (2, 0, 0, 0): 0.15,
    (2, 0, 0, 1): 0.2,
}


def block_costs(
    model: ExactBlockPosterior, x0: list[int], targets: list[int]
) -> list[dict[frozenset, float]]:
    """For each block ``b``, ``c_{b, M} = sum_{i in M} -log p(x0_i | M masked
    in block b, the clean earlier blocks)`` for every non-empty set ``M`` of
    the block's targets, from the model's prediction (one state at a time;
    the other blocks of the noisy half are left clean, which the structure
    hides from block ``b``)."""
    n, size = model.length, model.block_size
    tables = []
    for block in range(n // size):
        mine = [i for i in targets if i // size == block]
        table = {}
        for count in range(1, len(mine) + 1):
            for masked in itertools.combinations(mine, count):
                xt = [MASK if i in masked else v for i, v in enumerate(x0)]
                state = DiffusionState(
                    x=torch.tensor([xt + x0]),
                    t=torch.cat([torch.full((1, n), 0.5), torch.zeros(1, n)], dim=1),
                    attention_structure=block_diffusion_structure(n, size),
                    position_ids=two_stream_position_ids(n),
                )
                log_probs = model.predict(state).log_probs
                assert log_probs is not None
                table[frozenset(masked)] = sum(
                    -float(log_probs[0, i, x0[i]]) for i in masked
                )
        tables.append(table)
    return tables


def exact_block_bound(
    model: ExactBlockPosterior, x0: list[int], targets: list[int]
) -> float:
    """The block bound of one sequence (eq. 6 and 8 of the block-diffusion
    paper), in nats, for a model that does not read the time, by
    enumeration: the sum over the blocks of each block's masked-diffusion
    bound. With ``alpha(t) = 1 - t`` each of the block's ``n_b`` targets is
    masked with probability ``t`` and weighted by ``1 / t``, so the block's
    bound is ``sum_M c_{b, M} (|M| - 1)! (n_b - |M|)! / n_b!``, a Beta
    integral, exact."""
    total = 0.0
    for table in block_costs(model, x0, targets):
        n = max((len(m) for m in table), default=0)
        total += sum(
            c
            * math.factorial(len(m) - 1)
            * math.factorial(n - len(m))
            / math.factorial(n)
            for m, c in table.items()
        )
    return total


@pytest.mark.parametrize("block_size", [1, 2, 4])
def test_the_exact_block_bound_of_the_exact_posterior_is_the_entropy(
    block_size: int,
) -> None:
    # Under the exact conditionals each block's expected bound is the
    # conditional entropy H(X^b | X^{<b}) (alpha(1) = 0, docs/discrete-diffusion.md
    # 6.7 (F), applied per block), so by the chain rule the expected block
    # bound is the entropy of the data, for every block size. Both sides are
    # exact (enumeration and Beta integrals).
    model = ExactBlockPosterior(P0, block_size, 4)
    expected = sum(
        p * exact_block_bound(model, list(x0), [0, 1, 2, 3]) for x0, p in P0.items()
    )
    entropy = -sum(p * math.log(p) for p in P0.values())
    assert expected == pytest.approx(entropy, rel=1e-12)


def _replay(
    model: ExactBlockPosterior,
    x0: Tensor,
    target: Tensor,
    *,
    num_time_samples: int,
    num_replicates: int,
    seed: int,
    t_min: float = 0.0,
) -> Tensor:
    """The estimator's draws replayed by hand: the same generator calls in the
    documented order (per replicate the ``[K, B, L / L']`` offsets, then the
    masking of each stratum at one time per block), context restored, and
    each block's integrand read from the enumerated costs instead of the
    estimator's own computation."""
    schedule = model.process.schedule
    size, k_total = model.block_size, num_time_samples
    batch, length = x0.shape
    blocks = length // size
    tables = [
        block_costs(model, row.tolist(), torch.nonzero(t).flatten().tolist())
        for row, t in zip(x0, target, strict=True)
    ]
    generator = torch.Generator().manual_seed(seed)
    values = torch.zeros(num_replicates, batch, dtype=torch.float64)
    for r in range(num_replicates):
        offsets = torch.rand(
            k_total, batch, blocks, dtype=torch.float64, generator=generator
        )
        for k in range(k_total):
            lower = 1.0 - (k + 1) / k_total
            unit = lower + (1.0 - offsets[k]) / k_total
            t_blocks = (t_min + (1.0 - t_min) * unit).to(torch.float32)
            t = t_blocks.repeat_interleave(size, dim=1)
            xt = model.process.corrupt(x0, t, generator=generator).state.x
            xt = torch.where(target, xt, x0)
            weight = -schedule.alpha_prime(t_blocks) / schedule.one_minus_alpha(
                t_blocks
            )
            for b in range(batch):
                for block in range(blocks):
                    masked = frozenset(
                        i
                        for i in range(block * size, (block + 1) * size)
                        if bool(target[b, i]) and int(xt[b, i]) == MASK
                    )
                    c = tables[b][block][masked] if masked else 0.0
                    values[r, b] += (
                        float(weight[b, block]) * c * ((1 - t_min) / k_total)
                    )
    return values


@pytest.mark.parametrize("block_size", [1, 2])
def test_the_estimators_draws_are_the_enumerated_block_integrand(
    block_size: int,
) -> None:
    model = ExactBlockPosterior(P0, block_size, 4)
    x0 = torch.tensor([[0, 0, 1, 2], [1, 1, 2, 0], [2, 0, 0, 1]])
    # Row 1 has context positions before its scored ones; they are never
    # masked and never scored.
    target = torch.tensor(
        [[True, True, True, True], [False, False, True, True], [True, True, True, True]]
    )
    bound = _masked_diffusion_nelbo(
        model,
        x0,
        target_mask=target,
        num_time_samples=5,
        num_replicates=3,
        generator=torch.Generator().manual_seed(11),
        block_size=block_size,
    )
    expected = _replay(model, x0, target, num_time_samples=5, num_replicates=3, seed=11)
    torch.testing.assert_close(bound.sequence_nll, expected, rtol=1e-12, atol=0.0)
    assert bound.num_tokens == 10
    assert bound.tokens_per_sequence.tolist() == [4, 2, 4]
    assert bound.block_size == block_size and bound.is_bound


def test_the_draws_with_a_cut_off_are_the_enumerated_block_integrand() -> None:
    model = ExactBlockPosterior(P0, 2, 4)
    x0 = torch.tensor([[0, 1, 1, 1], [2, 0, 0, 0]])
    target = torch.ones_like(x0, dtype=torch.bool)
    bound = _masked_diffusion_nelbo(
        model,
        x0,
        num_time_samples=3,
        num_replicates=2,
        generator=torch.Generator().manual_seed(5),
        block_size=2,
        t_min=0.25,
    )
    expected = _replay(
        model, x0, target, num_time_samples=3, num_replicates=2, seed=5, t_min=0.25
    )
    torch.testing.assert_close(bound.sequence_nll, expected, rtol=1e-12, atol=0.0)
    assert not bound.is_bound
    assert bound.to_dict()["block_size"] == 2


class BlockPairs:
    """The exact block conditionals of a distribution over four tokens in two
    blocks of two, vectorised: ``a`` is 0 or 1 with probability 1/2 and the
    first block is ``(a, a)``; ``b`` equals ``a`` with probability ``0.8``
    and the second block is ``(b, b)``. A token is known once the other token
    of its block is visible; with both masked, a first-block token is 0 or 1
    with probability 1/2, and a second-block token equals the clean ``a``
    with probability 0.8. The mask is 2."""

    def __init__(self) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 2)
        self.parameterization = _Provides()
        self.representation = None
        self.network = _Capable()
        self.objective = BlockDiffusionObjective(2)

    def predict(self, state: DiffusionState) -> Prediction:
        assert state.attention_structure is not None
        assert torch.equal(state.attention_structure, block_diffusion_structure(4, 2))
        x = state.x
        noisy, a = x[:, :4], x[:, 4]
        out = torch.full((*x.shape, 3), math.log(0.5), dtype=torch.float64)
        out[..., 2] = -math.inf
        for i, other in ((0, 1), (1, 0), (2, 3), (3, 2)):
            seen = noisy[:, other] != 2
            row = out[:, i]
            row[seen] = -math.inf
            row[seen, noisy[seen, other]] = 0.0
            if i >= 2:
                hidden = torch.nonzero(~seen).flatten()
                row[hidden, a[hidden]] = math.log(0.8)
                row[hidden, 1 - a[hidden]] = math.log(0.2)
        return Prediction(log_probs=out)


def _stratified_variance(c: float, k: int) -> float:
    """The variance of the stratified estimate of one (sequence, block) cell
    whose draw is ``v = (c / t) 1{both masked}`` (a single masked token costs
    0): with ``t`` uniform on a stratum ``[a, b]`` of width ``1 / K``,
    ``E[v^2] = c^2`` and ``E[v] = K c (b^2 - a^2) / 2``, and the cell's
    estimate is the mean of ``K`` independent draws."""
    edges = [(i / k, (i + 1) / k) for i in range(k)]
    return sum(c**2 - (k * c * (b * b - a * a) / 2) ** 2 for a, b in edges) / k**2


def test_the_block_estimator_converges_to_the_exact_bound() -> None:
    # BlockPairs: the first block's bound is c1 / 2 = log 2 (c1 = 2 log 2),
    # the second block's c2 / 2 = -log p(b | a) (c2 = -2 log p(b | a)); each
    # cell's draw is (c / t) 1{both masked}, so the variance is finite. The
    # cells are independent (one time per cell, drawn independently), so the
    # per-token estimate over N sequences of four tokens and R replicates has
    # Var = sum_cells s2(c) / (4 N)^2 / R. By Chebyshev's inequality the
    # error exceeds sqrt(Var / delta) with probability at most delta; with
    # delta = 1e-3 that is the tolerance.
    k, replicates = 32, 4
    rows = [[0, 0, 0, 0]] * 4 + [[0, 0, 1, 1]] + [[1, 1, 1, 1]] * 4 + [[1, 1, 0, 0]]
    batch = 16384
    x0 = torch.tensor(rows).repeat(batch // len(rows) + 1, 1)[:batch]
    same = x0[:, 0] == x0[:, 2]
    c2 = torch.where(same, -2 * math.log(0.8), -2 * math.log(0.2)).tolist()
    c1 = 2 * math.log(2)
    exact = sum(c1 / 2 + c / 2 for c in c2) / (4 * batch)
    variance = sum(
        _stratified_variance(c1, k) + _stratified_variance(c, k) for c in c2
    ) / ((4 * batch) ** 2 * replicates)
    tolerance = math.sqrt(variance / 1e-3)
    bound = _masked_diffusion_nelbo(
        BlockPairs(),
        x0,
        num_time_samples=k,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(0),
        block_size=2,
    )
    assert abs(bound.nelbo - exact) < tolerance
    assert tolerance < 0.01


# --- with a tiny DDiT: one block, blocks of one, padding -----------------------------

W, WMASK, B, L = 32, 31, 4, 16


def _model(
    dtype: torch.dtype = torch.float32, block_size: int = 4, *, seed: int = 0
) -> BoundMethod:
    config = DDiTConfig(
        vocab_size=W,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
    )
    torch.set_default_dtype(dtype)
    try:
        model = DDiTModel(config).eval()
    finally:
        torch.set_default_dtype(torch.float32)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=g, dtype=parameter.dtype) * 0.3
            )
    method = bd3lm_method(mask_token_id=WMASK, block_size=block_size, time_range=None)
    return method.bind(model)


def _swapped(model: BoundMethod, **components: Any) -> BoundMethod:
    """The same model bound to its method with components replaced."""
    return model.method.swap(**components).bind(model.model)


def _tokens(batch: int = B, length: int = L, seed: int = 1) -> Tensor:
    return torch.randint(
        0, WMASK, (batch, length), generator=torch.Generator().manual_seed(seed)
    )


def _same(first: Any, second: Any) -> None:
    assert torch.equal(first.sequence_nll, second.sequence_nll)
    assert torch.equal(first.replicates, second.replicates)
    assert first.value == second.value
    assert first.standard_error == second.standard_error or (
        math.isnan(first.standard_error) and math.isnan(second.standard_error)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("seed", range(4))
def test_one_block_is_the_masked_diffusion_estimate_bit_for_bit(
    dtype: torch.dtype, seed: int
) -> None:
    # One block per row: the same offsets (a [K, B, 1] draw is the [K, B]
    # draw), the same times and masks (a time constant over the row corrupts
    # as the per-row time), the noisy half's predictions are those of the
    # plain call (it attends only to itself), and the same arithmetic.
    model = _model(dtype, block_size=L, seed=seed)
    ids = _tokens(seed=seed + 10)
    options: dict[str, Any] = {"num_time_samples": 3, "num_replicates": 2}
    block = _masked_diffusion_nelbo(
        model,
        ids,
        generator=torch.Generator().manual_seed(seed),
        block_size=L,
        **options,
    )
    model = _swapped(model, objective=MDLMObjective())
    plain = _masked_diffusion_nelbo(
        model, ids, generator=torch.Generator().manual_seed(seed), **options
    )
    _same(block, plain)


@pytest.mark.parametrize("t_min", [0.0, 1e-3])
def test_one_block_is_the_masked_diffusion_estimate_with_padding_and_context(
    t_min: float,
) -> None:
    model = _model(block_size=L)
    ids = _tokens()
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[0, -3:] = False
    valid[2, -7:] = False
    target = torch.ones(B, L, dtype=torch.bool)
    target[:, 0] = False
    options: dict[str, Any] = {
        "target_mask": target,
        "num_time_samples": 4,
        "num_replicates": 3,
        "t_min": t_min,
    }
    block = _masked_diffusion_nelbo(
        model,
        ids,
        valid,
        generator=torch.Generator().manual_seed(3),
        block_size=L,
        **options,
    )
    model = _swapped(model, objective=MDLMObjective())
    plain = _masked_diffusion_nelbo(
        model, ids, valid, generator=torch.Generator().manual_seed(3), **options
    )
    _same(block, plain)
    assert block.tokens_per_sequence.tolist() == [12, 15, 8, 15]


def _autoregressive_nll(model: BoundMethod, ids: Tensor) -> Tensor:
    """``-log p(x^i | m, x^{<i})`` for each position i (eq. 21 of the
    block-diffusion paper), by one call per position on the clean prefix
    followed by a mask, attending block-causally (blocks of one)."""
    nll = torch.zeros(ids.shape, dtype=torch.float64)
    with torch.no_grad():
        for i in range(ids.shape[1]):
            x = torch.cat([ids[:, :i], torch.full((ids.shape[0], 1), WMASK)], dim=1)
            state = DiffusionState(
                x=x,
                t=torch.ones(ids.shape[0]),
                attention_structure=block_causal_structure(i + 1, 1),
                position_ids=torch.arange(i + 1)[None],
            )
            log_probs = model.predict(state).log_probs
            assert log_probs is not None
            nll[:, i] = -log_probs[:, -1].gather(-1, ids[:, i : i + 1])[:, 0].double()
    return nll


def test_blocks_of_one_draw_the_autoregressive_terms() -> None:
    # Blocks of one: a draw at time t adds c_i / t for each masked target i,
    # with c_i = -log p(x^i | m, x^{<i}) (the network does not read the time
    # and SUBS gives an unmasked position nothing). Replayed with the same
    # generator calls; c_i from the position-by-position reference, so equal
    # to float32 rounding (other matrix shapes).
    model = _model(block_size=1)
    ids = _tokens()
    reference = _autoregressive_nll(model, ids)
    k, replicates = 3, 2
    bound = _masked_diffusion_nelbo(
        model,
        ids,
        num_time_samples=k,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(9),
        block_size=1,
    )
    generator = torch.Generator().manual_seed(9)
    expected = torch.zeros(replicates, B, dtype=torch.float64)
    for r in range(replicates):
        offsets = torch.rand(k, B, L, dtype=torch.float64, generator=generator)
        for s in range(k):
            unit = 1.0 - (s + 1) / k + (1.0 - offsets[s]) / k
            t = unit.to(torch.float32)
            xt = model.process.corrupt(ids, t, generator=generator).state.x
            masked = xt == WMASK
            expected[r] += (
                torch.where(masked, reference / t.double(), 0.0).sum(dim=1) / k
            )
    torch.testing.assert_close(bound.sequence_nll, expected, rtol=1e-5, atol=0.0)


def test_blocks_of_one_estimate_the_autoregressive_likelihood() -> None:
    # In expectation over the times and masks, blocks of one give the
    # autoregressive negative log-likelihood (Suppl. B.4 of the block-diffusion
    # paper), under the conditions the documents state: alpha(t) = 1 - t (a
    # position is masked with probability t and weighted by 1 / t), SUBS, and
    # a network that does not read the time. With a cut-off t_min the
    # integrand is constant, so the estimate is (1 - t_min) times it. A cell's
    # draw in stratum [a, b] (width h = (1 - t_min) / K) is h (c / t) 1{masked}:
    # E = h c, E[draw^2] = h^2 c^2 E[1 / t] = h c^2 log(b / a). The cells are
    # independent, so the per-token estimate over N L cells and R replicates
    # has Var = sum_cells sum_k (h c^2 log(b / a) - (h c)^2) / (N L)^2 / R,
    # and Chebyshev's inequality at delta = 1e-3 gives the tolerance. (With
    # t_min = 0 the first stratum gives E[1 / t] = infinity: the variance is
    # infinite, so no such tolerance exists.)
    model = _model(block_size=1)
    base = _tokens(batch=8, seed=4)
    reference = _autoregressive_nll(model, base)
    copies, k, replicates, t_min = 512, 16, 2, 0.2
    ids = base.repeat(copies, 1)
    h = (1 - t_min) / k
    edges = [(t_min + i * h, t_min + (i + 1) * h) for i in range(k)]
    per_cell = [
        sum(h * c * c * math.log(b / a) - (h * c) ** 2 for a, b in edges)
        for c in reference.flatten().tolist()
    ]
    cells = ids.numel()
    variance = copies * sum(per_cell) / cells**2 / replicates
    tolerance = math.sqrt(variance / 1e-3)
    bound = _masked_diffusion_nelbo(
        model,
        ids,
        num_time_samples=k,
        num_replicates=replicates,
        generator=torch.Generator().manual_seed(0),
        block_size=1,
        t_min=t_min,
    )
    exact = (1 - t_min) * float(reference.mean())
    assert abs(bound.value - exact) < tolerance
    assert tolerance < 0.03 * exact


def test_padding_tokens_are_not_read_and_not_scored() -> None:
    model = _model(block_size=4)
    ids = _tokens()
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[1, -4:] = False
    valid[3, -9:] = False
    options: dict[str, Any] = {"num_time_samples": 3, "block_size": 4}
    first = _masked_diffusion_nelbo(
        model, ids, valid, generator=torch.Generator().manual_seed(2), **options
    )
    other = ids.masked_fill(~valid, 5)
    second = _masked_diffusion_nelbo(
        model, other, valid, generator=torch.Generator().manual_seed(2), **options
    )
    _same(first, second)
    assert first.tokens_per_sequence.tolist() == [16, 12, 16, 7]


def test_a_block_model_is_seen_through_the_two_stream_input() -> None:
    model = _model(block_size=4)
    seen: list[dict[str, Any]] = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(dict(kwargs)), with_kwargs=True
    )
    _masked_diffusion_nelbo(
        model,
        _tokens(),
        num_time_samples=2,
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
        block_size=4,
    )
    assert len(seen) == 2
    for call in seen:
        assert call["input_ids"].shape == (B, 2 * L)
        positions = two_stream_position_ids(L)
        assert torch.equal(call["position_ids"], positions.expand(B, -1))
    assert not model.training


# --- refusals, all before any random number is drawn --------------------------------


def _refused(
    model: object, ids: Tensor, error: type[Exception], match: str, **kwargs: Any
) -> None:
    generator = torch.Generator().manual_seed(0)
    before = generator.get_state()
    with pytest.raises(error, match=match):
        _masked_diffusion_nelbo(
            model, ids, num_time_samples=2, generator=generator, **kwargs
        )
    assert torch.equal(generator.get_state(), before)


def test_a_length_that_is_not_a_whole_number_of_blocks_is_refused() -> None:
    _refused(
        _model(block_size=4), _tokens(length=14), ValueError, "block", block_size=4
    )


@pytest.mark.parametrize(
    ("block_size", "error"),
    [(0, ValueError), (-2, ValueError), (True, TypeError), (2.0, TypeError)],
)
def test_invalid_block_sizes_are_refused(
    block_size: object, error: type[Exception]
) -> None:
    _refused(_model(), _tokens(), error, "block_size", block_size=block_size)


def test_a_block_objective_without_a_block_size_is_refused() -> None:
    _refused(_model(block_size=4), _tokens(), IncompatibleComponentsError, "block_size")


def test_a_network_without_the_capabilities_is_refused() -> None:
    network = DDiTModel(
        DDiTConfig(
            vocab_size=W,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            cond_dim=8,
            time_conditioning=True,
        )
    )
    model = mdlm_method(
        mask_token_id=WMASK, schedule=LogLinearInterpolatingSchedule(eps=0.0)
    ).bind(network)
    # A time-conditioned DDiT reads one time per row, not one per position.
    _refused(
        model, _tokens(), IncompatibleComponentsError, "positionwise_time", block_size=L
    )
    with pytest.raises(IncompatibleComponentsError, match="positionwise_time"):
        _check_masked_bound(model, block_size=L)
    _check_masked_bound(model)


@register("test_block_bound_old_process")
class _OldProcess(MaskedDiffusion):
    """A subclass that overrides corrupt without declaring a time per position."""

    def corrupt(self, x0: Tensor, t: Tensor, **options: Any) -> Any:
        return super().corrupt(x0, t, **options)


def test_a_process_without_a_time_per_position_is_refused() -> None:
    model = _model(block_size=L)
    model = _swapped(model, objective=MDLMObjective())
    model = _swapped(
        model, process=_OldProcess(LogLinearInterpolatingSchedule(eps=0.0), WMASK)
    )
    _refused(
        model, _tokens(), IncompatibleComponentsError, "positionwise_time", block_size=L
    )


def test_blocks_smaller_than_the_sequence_need_a_block_objective() -> None:
    # A model whose objective requires no structure is not declared to have
    # been trained under block-causal attention (the rule of the block sampler).
    model = _model(block_size=L)
    model = _swapped(model, objective=MDLMObjective())
    _refused(
        model, _tokens(), IncompatibleComponentsError, "block-causal", block_size=4
    )
    _masked_diffusion_nelbo(
        model, _tokens(), num_time_samples=1, generator=torch.Generator(), block_size=L
    )


@register("test_block_bound_half_start")
class _HalfStart(InterpolatingSchedule):
    """``alpha(t) = (1 - t) / 2``: ``alpha(0) = 1/2``, outside the bound."""

    def alpha(self, t: Tensor) -> Tensor:
        return (1 - t) / 2

    def alpha_prime(self, t: Tensor) -> Tensor:
        return torch.full_like(t, -0.5)


def test_the_earlier_checks_still_come_first() -> None:
    model = _model(block_size=4)
    model = _swapped(model, process=MaskedDiffusion(_HalfStart(), WMASK))
    _refused(model, _tokens(), IncompatibleComponentsError, "alpha", block_size=4)


# --- the task -----------------------------------------------------------------------


def test_the_task_pads_to_whole_blocks_and_passes_the_block_size() -> None:
    model = ExactBlockPosterior(P0, 2, 4)
    sequences = [[0, 0, 1, 2], [1, 1, 2]]
    masks = [[False, True, True, True], [True, True, True]]
    task = MaskedLikelihoodBound(
        sequences,
        target_masks=masks,
        num_time_samples=3,
        num_replicates=2,
        pad_token_id=0,
        block_size=2,
    )
    result = evaluate_bound(model, task, generator=torch.Generator().manual_seed(4))
    direct = _masked_diffusion_nelbo(
        model,
        torch.tensor([[0, 0, 1, 2], [1, 1, 2, 0]]),
        torch.tensor([[True] * 4, [True, True, True, False]]),
        target_mask=torch.tensor(
            [[False, True, True, True], [True, True, True, False]]
        ),
        num_time_samples=3,
        num_replicates=2,
        generator=torch.Generator().manual_seed(4),
        block_size=2,
    )
    assert result.metrics["nelbo"] == pytest.approx(direct.nelbo, rel=1e-12)
    assert result.metrics["target_tokens"] == 6.0
    assert result.conditions["task"]["arguments"]["block_size"] == 2


def test_the_task_rounds_the_padded_length_up_to_a_whole_block() -> None:
    model = ExactBlockPosterior(P0, 4, 4)
    task = MaskedLikelihoodBound(
        [[0, 0, 1]], num_time_samples=1, num_replicates=1, block_size=4
    )
    result = evaluate_bound(model, task, generator=torch.Generator().manual_seed(0))
    assert result.metrics["target_tokens"] == 3.0


def test_the_task_refuses_an_invalid_block_size() -> None:
    with pytest.raises(ValueError, match="block_size"):
        MaskedLikelihoodBound([[0, 0, 1]], num_time_samples=1, block_size=0)


# --- context in a later block than a scored position --------------------------------

PAIR: dict[tuple[int, ...], float] = {(0, 0): 0.5, (1, 1): 0.5}


def test_context_after_a_scored_block_is_refused() -> None:
    # Two blocks of one, the first scored and the second context. The first
    # block attends only to itself and earlier blocks, so the estimate would
    # target -log p(x1) = log 2 per row, not -log p(x1 | x2) = 0: no bound of
    # the conditional likelihood that the target mask asks for. Refused
    # before any random number is drawn.
    model = ExactBlockPosterior(PAIR, 1, 2)
    assert exact_block_bound(model, [0, 0], [0]) == pytest.approx(math.log(2))
    ids = torch.tensor([[0, 0], [1, 1]])
    target = torch.tensor([[True, True], [True, False]])
    _refused(
        model,
        ids,
        ValueError,
        r"row 1 has context position 1 in a later block than its scored "
        r"position\(s\) in block 0",
        target_mask=target,
        block_size=1,
    )


def test_context_in_the_same_or_an_earlier_block_is_accepted() -> None:
    model = ExactBlockPosterior(P0, 2, 4)
    ids = torch.tensor([[0, 0, 1, 2], [1, 1, 2, 0], [2, 0, 0, 1]])
    target = torch.tensor(
        [
            [False, True, True, True],  # context inside the first scored block
            [False, False, True, False],  # an earlier block, and inside the block
            [True, True, True, True],
        ]
    )
    bound = _masked_diffusion_nelbo(
        model,
        ids,
        target_mask=target,
        num_time_samples=1,
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
        block_size=2,
    )
    assert bound.tokens_per_sequence.tolist() == [3, 1, 4]
    # Padding after the scored positions is not context.
    valid = torch.tensor([[True] * 4, [True, True, False, False], [True] * 4])
    _masked_diffusion_nelbo(
        model,
        ids,
        valid,
        num_time_samples=1,
        num_replicates=1,
        generator=torch.Generator().manual_seed(0),
        block_size=2,
    )


def test_without_a_block_size_any_context_is_accepted() -> None:
    # Whole-sequence predictions see every position, so the rule is for blocks.
    from tests.evaluation.test_likelihood import ExactPosterior

    model = ExactPosterior({(0, 0, 1): 0.5, (1, 1, 2): 0.5})
    _masked_diffusion_nelbo(
        model,
        torch.tensor([[0, 0, 1]]),
        target_mask=torch.tensor([[True, False, False]]),
        num_time_samples=1,
        generator=torch.Generator(),
    )


# --- records of calls without a block size are unchanged -----------------------------


def test_the_default_task_records_what_it_recorded_before_block_sizes() -> None:
    # A task without block_size records what the release before block sizes
    # recorded (these values were produced by that code on this call), with
    # two additions since: the estimand among the arguments and alpha_one
    # among the metrics.
    from tests.evaluation.test_likelihood import P0 as PLAIN
    from tests.evaluation.test_likelihood import ExactPosterior

    task = MaskedLikelihoodBound([[0, 0, 1], [1, 1, 2]], num_time_samples=2)
    result = evaluate_bound(
        ExactPosterior(PLAIN), task, generator=torch.Generator().manual_seed(0)
    )
    record = result.to_dict()
    assert record["conditions"]["task"] == {
        "arguments": {
            "estimand": {
                "generative_model": "all-mask start at t = 1, continuous-time "
                "ancestral reverse process of the model's schedule",
                "variational_process": "the forward process conditioned on every "
                "position masked at t = 1",
                "time": "continuous",
                "network_time": "the model's own time t",
            },
            "num_replicates": 4,
            "num_time_samples": 2,
            "pad_token_id": 0,
            "t_min": 0.0,
            "with_target_masks": False,
        },
        "data": {
            "examples_sha256": (
                "2a610bf5dc2b13b57a84bb63bd1995d42d085dc9303bd7036a51608466b34d03"
            ),
            "num_examples": 2,
        },
        "kind": "model_scoring",
        "name": "masked_likelihood_bound",
    }
    assert sorted(record["conditions"]) == [
        "batch_size",
        "device",
        "environment",
        "generator",
        "model",
        "num_examples",
        "task",
    ]
    assert record["metrics"] == {
        "alpha_one": 0.0,
        "bits_per_token": 0.699800481761533,
        "nelbo": 0.485064730887498,
        "nelbo_standard_error": 0.185580996326503,
        "perplexity_bound": 1.6242801465367953,
        "target_tokens": 6.0,
    }
    assert record["per_example"] == [
        {"nelbo": 0.4065504598225451, "target_tokens": 3.0},
        {"nelbo": 0.563579001952451, "target_tokens": 3.0},
    ]
    bound = _masked_diffusion_nelbo(
        ExactPosterior(PLAIN),
        torch.tensor([[0, 0, 1]]),
        num_time_samples=1,
        generator=torch.Generator(),
    )
    assert "block_size" not in bound.to_dict()
