"""The math of a learned embedding of fixed row norm under the straight path.

The expected embedding under a categorical prediction and the decodability
boundary of Abdessaied et al. (2026), "Towards Training Your Language Flow
Model from Scratch" (FLUNG), Proposition 1 (eq. 10, Appendix B), on the path
``x_t = (1 - t) x_0 + t noise`` over embeddings of norm ``c``.

The nearest-vertex check compares a seeded simulation on random unit rows
with the recovery probability of that model, derived exactly here and
evaluated numerically:

- Write ``noise = g u* + noise_perp`` with ``g = <noise, u*>`` standard normal
  and ``K = |noise_perp|^2`` chi-squared with ``d - 1`` degrees of freedom,
  independent. Then ``<x_t, u*> = t (r + g)`` and ``|x_t|^2 = t^2 ((r + g)^2 +
  K)`` with ``r = (1 - t) c / t``.
- Each competitor row ``u_v`` is uniform on the sphere and independent of
  ``x_t``, so ``<x_t, u_v> / |x_t|`` has the law ``F`` of one coordinate of a
  uniform unit vector (density proportional to ``(1 - a^2)^((d - 3) / 2)``),
  independently over the ``V - 1`` competitors.
- Nearest-vertex decoding (the largest inner product, since every row has
  the same norm) recovers the token exactly when every competitor scores
  less, with probability ``E[F(a)^(V - 1)]``, ``a = (r + g) / sqrt((r + g)^2 +
  K)``. It depends on ``c`` and ``t`` only through ``r``, that is through the
  log-SNR ``2 ln r``, as the proposition states for its boundary.

The log-SNR ``2 ln((1 - t) c / t)`` falls as ``t`` rises: a higher log-SNR is
a cleaner state (smaller ``t``), a lower one a noisier state.

The probability is evaluated by Monte Carlo over ``(g, K)`` with ``F`` from
the trapezoidal rule on a grid of the density. The tolerance of a recovery
rate over ``N`` independent positions is five binomial standard errors ``5
sqrt(p (1 - p) / N)`` plus five Monte Carlo standard errors of the estimate of
``p``; the quadrature's error is bounded separately (a test compares two grid
resolutions).
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.gaussian import decodability_boundary, expected_embedding

f64 = torch.float64


def _critical_ratio(vocab_size: int, embedding_dim: int) -> float:
    """``r* = sqrt(2 ln V) (1 - 2 ln V / d)^(-1/2)`` (FLUNG eq. 10, 19)."""
    two_log_v = 2 * math.log(vocab_size)
    return math.sqrt(two_log_v) / math.sqrt(1 - two_log_v / embedding_dim)


def _time_at_log_snr(log_snr: float, scale: float) -> float:
    """The time whose log-SNR ``2 ln((1 - t) c / t)`` is ``log_snr``."""
    return 1 / (1 + math.exp(log_snr / 2) / scale)


# The decodability boundary.


def test_the_boundary_recomputes_the_papers_two_values() -> None:
    # FLUNG section 4.3 and Figure 3a: t* is about 0.19 for c = 1.2 and about
    # 0.85 for c = sqrt(768), with |V| = 151,936 (the Qwen3 tokenizer) and
    # d = 768.
    small = decodability_boundary(1.2, vocab_size=151936, embedding_dim=768)
    standard = decodability_boundary(
        math.sqrt(768), vocab_size=151936, embedding_dim=768
    )
    assert round(small, 2) == 0.19
    assert round(standard, 2) == 0.85
    assert small == pytest.approx(0.194722, abs=1e-6)
    assert standard == pytest.approx(0.848124, abs=1e-6)


@pytest.mark.parametrize("scale", [0.5, 1.2, 5.0, math.sqrt(768)])
@pytest.mark.parametrize(("vocab_size", "embedding_dim"), [(151936, 768), (50, 16)])
def test_the_boundary_is_one_log_snr_for_every_scale(
    scale: float, vocab_size: int, embedding_dim: int
) -> None:
    # eq. 15: logit(t*) = ln(c / r*), so the log-SNR at t* is 2 ln r*, which
    # does not depend on c.
    boundary = decodability_boundary(
        scale, vocab_size=vocab_size, embedding_dim=embedding_dim
    )
    ratio = _critical_ratio(vocab_size, embedding_dim)
    assert boundary == pytest.approx(1 / (1 + ratio / scale), rel=1e-12)
    assert math.log(boundary / (1 - boundary)) == pytest.approx(
        math.log(scale / ratio), rel=1e-12, abs=1e-12
    )
    log_snr = 2 * math.log((1 - boundary) * scale / boundary)
    assert log_snr == pytest.approx(2 * math.log(ratio), rel=1e-12)


def test_the_boundary_rises_with_the_scale_and_falls_with_the_vocabulary() -> None:
    times = [decodability_boundary(c, 151936, 768) for c in (0.5, 1.0, 1.2, 2.0, 10.0)]
    assert times == sorted(times)
    assert decodability_boundary(1.2, 1000, 768) > decodability_boundary(
        1.2, 151936, 768
    )


@pytest.mark.parametrize(
    ("scale", "vocab_size", "embedding_dim", "error"),
    [
        (0.0, 100, 64, ValueError),
        (-1.0, 100, 64, ValueError),
        (math.inf, 100, 64, ValueError),
        (math.nan, 100, 64, ValueError),
        (True, 100, 64, TypeError),
        ("1.2", 100, 64, TypeError),
        (1.2, 1, 64, ValueError),
        (1.2, 100.0, 64, TypeError),
        (1.2, 100, 0, ValueError),
        # 2 ln V must stay below d (the proposition's assumption 2).
        (1.2, 100, 9, ValueError),
    ],
)
def test_the_boundary_refuses_invalid_arguments(
    scale: object, vocab_size: object, embedding_dim: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        decodability_boundary(scale, vocab_size, embedding_dim)  # ty: ignore[invalid-argument-type] - the test passes invalid types on purpose


# The recovery probability of nearest-vertex decoding on random unit rows.


def _coordinate_tail(
    embedding_dim: int, points: int = 400_001
) -> tuple[Tensor, Tensor]:
    """Grid ``a`` on ``[-1, 1]`` and ``P(u_1 > a)`` for a uniform unit vector
    in ``R^d`` (trapezoidal rule on the density ``(1 - a^2)^((d - 3) / 2)``)."""
    grid = torch.linspace(-1, 1, points, dtype=f64)
    density = torch.exp(0.5 * (embedding_dim - 3) * torch.log1p(-grid * grid))
    density[0] = density[-1] = 0.0
    pieces = (density[1:] + density[:-1]) / 2 * (grid[1] - grid[0])
    tail = torch.flip(torch.cumsum(torch.flip(pieces, [0]), 0), [0])
    tail = torch.cat([tail, torch.zeros(1, dtype=f64)])
    return grid, tail / tail[0]


def _exact_recovery(
    log_snr: float,
    vocab_size: int,
    embedding_dim: int,
    draws: int,
    seed: int,
    points: int = 400_001,
) -> tuple[float, float]:
    """An estimate of ``E[F(a)^(V - 1)]`` of the module docstring by Monte
    Carlo over ``(g, K)``, and its standard error."""
    generator = torch.Generator().manual_seed(seed)
    ratio = math.exp(log_snr / 2)
    g = torch.randn(draws, generator=generator, dtype=f64)
    perp = torch.zeros(draws, dtype=f64)
    for start in range(0, embedding_dim - 1, 64):
        width = min(64, embedding_dim - 1 - start)
        part = torch.randn(draws, width, generator=generator, dtype=f64)
        perp += (part * part).sum(dim=1)
    signal = ratio + g
    a = signal / torch.sqrt(signal * signal + perp)
    grid, tail = _coordinate_tail(embedding_dim, points)
    index = torch.searchsorted(grid, a).clamp(1, grid.numel() - 1)
    weight = (a - grid[index - 1]) / (grid[index] - grid[index - 1])
    above = tail[index - 1] * (1 - weight) + tail[index] * weight
    recovered = torch.exp((vocab_size - 1) * torch.log1p(-above.clamp(max=1.0 - 1e-16)))
    return recovered.mean().item(), recovered.std().item() / math.sqrt(draws)


def _simulated_recovery(
    times: list[float],
    scale: float,
    vocab_size: int,
    embedding_dim: int,
    positions: int,
    seed: int,
) -> list[float]:
    """Nearest-vertex recovery rates at ``times``: each position draws its own
    table of random unit rows (row 0 is the clean token) and its own noise,
    and every time reuses them."""
    generator = torch.Generator().manual_seed(seed)
    hits = [0] * len(times)
    chunk = 100
    for start in range(0, positions, chunk):
        size = min(chunk, positions - start)
        rows = torch.randn(
            size, vocab_size, embedding_dim, generator=generator, dtype=f64
        )
        rows = rows / rows.norm(dim=-1, keepdim=True)
        noise = torch.randn(size, embedding_dim, generator=generator, dtype=f64)
        for i, t in enumerate(times):
            xt = (1 - t) * scale * rows[:, 0] + t * noise
            scores = torch.einsum("bvd,bd->bv", rows, xt)
            hits[i] += int((scores.argmax(dim=-1) == 0).sum())
    return [hit / positions for hit in hits]


def test_nearest_vertex_recovery_switches_at_the_boundary_on_random_unit_rows() -> None:
    vocab_size, embedding_dim, positions = 1024, 64, 2000
    critical = 2 * math.log(_critical_ratio(vocab_size, embedding_dim))
    offsets = [2.0, 0.0, -2.0]
    rates = {}
    for scale in (1.2, math.sqrt(embedding_dim)):
        boundary = decodability_boundary(scale, vocab_size, embedding_dim)
        assert _time_at_log_snr(critical, scale) == pytest.approx(boundary, rel=1e-12)
        times = [_time_at_log_snr(critical + offset, scale) for offset in offsets]
        rates[scale] = _simulated_recovery(
            times, scale, vocab_size, embedding_dim, positions, seed=0
        )
    # The same draws at the same log-SNR give the same direction of x_t, so
    # the decoded tokens, and the rates, agree for both scales.
    assert rates[1.2] == rates[math.sqrt(embedding_dim)]
    for offset, rate in zip(offsets, rates[1.2], strict=True):
        exact, error = _exact_recovery(
            critical + offset, vocab_size, embedding_dim, draws=200_000, seed=1
        )
        tolerance = 5 * math.sqrt(exact * (1 - exact) / positions) + 5 * error
        assert abs(rate - exact) <= tolerance, (offset, rate, exact, tolerance)
    # The proposition's statement at this size: at a log-SNR two units above
    # the boundary's (a cleaner state, t below t*) the token is recovered; two
    # units below it (a noisier state, t above t*) it is not.
    above, _ = _exact_recovery(critical + 2, vocab_size, embedding_dim, 200_000, 2)
    below, _ = _exact_recovery(critical - 2, vocab_size, embedding_dim, 200_000, 3)
    assert above > 0.99
    assert below < 0.1


def test_the_switch_sharpens_at_the_papers_size() -> None:
    # |V| = 151,936 and d = 768: the recovery probability at a log-SNR one
    # unit above the boundary's (cleaner) and one unit below it (noisier),
    # without simulating the table.
    vocab_size, embedding_dim = 151936, 768
    critical = 2 * math.log(_critical_ratio(vocab_size, embedding_dim))
    cleaner, _ = _exact_recovery(critical + 1, vocab_size, embedding_dim, 20_000, 4)
    noisier, _ = _exact_recovery(critical - 1, vocab_size, embedding_dim, 20_000, 5)
    assert cleaner > 0.99
    assert noisier < 0.1


@pytest.mark.parametrize(("vocab_size", "embedding_dim"), [(1024, 64), (151936, 768)])
def test_the_quadrature_of_the_recovery_probability_is_resolved(
    vocab_size: int, embedding_dim: int
) -> None:
    # The same Monte Carlo draws with F on grids of 100,001 and 400,001
    # points: the change bounds the quadrature's share of the error, far
    # below the tolerances above.
    critical = 2 * math.log(_critical_ratio(vocab_size, embedding_dim))
    for offset in (-1.0, 0.0):
        coarse, _ = _exact_recovery(
            critical + offset, vocab_size, embedding_dim, 20_000, 4, points=100_001
        )
        fine, _ = _exact_recovery(
            critical + offset, vocab_size, embedding_dim, 20_000, 4
        )
        assert abs(coarse - fine) < 1e-4


# The expected embedding.


def test_the_expected_embedding_of_a_one_hot_prediction_is_its_row() -> None:
    table = torch.randn(7, 3, generator=torch.Generator().manual_seed(0), dtype=f64)
    tokens = torch.tensor([[0, 6, 3], [2, 2, 5]])
    probs = torch.nn.functional.one_hot(tokens, 7).to(f64)
    assert torch.equal(expected_embedding(probs, table), table[tokens])


def test_the_expected_embedding_is_the_probability_weighted_sum() -> None:
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(11, 4, generator=generator, dtype=f64)
    probs = torch.randn(2, 5, 11, generator=generator, dtype=f64).softmax(dim=-1)
    by_hand = (probs[..., None] * table).sum(dim=-2)
    assert torch.allclose(expected_embedding(probs, table), by_hand, rtol=1e-12)
    uniform = torch.full((1, 1, 11), 1 / 11, dtype=f64)
    assert torch.allclose(
        expected_embedding(uniform, table)[0, 0], table.mean(dim=0), rtol=1e-12
    )


def test_the_expected_embedding_of_rows_of_norm_c_lies_in_the_ball() -> None:
    # A convex combination of points of norm c has norm at most c.
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(50, 8, generator=generator)
    table = 1.2 * table / table.norm(dim=-1, keepdim=True)
    probs = (3 * torch.randn(4, 6, 50, generator=generator)).softmax(dim=-1)
    norms = expected_embedding(probs, table).norm(dim=-1)
    assert bool((norms <= 1.2 * (1 + 1e-6)).all())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_expected_embedding_keeps_the_dtype_of_the_probabilities(
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(5, 3, generator=generator, dtype=torch.bfloat16)
    probs = torch.full((2, 4, 5), 0.2, dtype=dtype)
    out = expected_embedding(probs, table)
    assert out.dtype == dtype
    assert out.shape == (2, 4, 3)
    # The bfloat16 table converts to `dtype` exactly, so the two sides differ
    # only by rounding in `dtype`: the stored 0.2 (relative error eps / 2) and
    # two sums of 5 terms of size at most 0.2 max|table|, each off by at most
    # about 5 eps times the sum of the terms' sizes (at most max|table|). A
    # bound that scales with the table, not a relative one: a component of
    # the mean can be close to zero.
    eps = torch.finfo(dtype).eps
    bound = 2 * 5 * eps * float(table.to(dtype).abs().max())
    expected = table.to(dtype).mean(dim=0).expand(2, 4, 3)
    torch.testing.assert_close(out, expected, rtol=0.0, atol=bound)


def test_the_expected_embedding_carries_the_gradient_to_both_inputs() -> None:
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(5, 3, generator=generator, requires_grad=True)
    logits = torch.randn(2, 5, generator=generator, requires_grad=True)
    expected_embedding(logits.softmax(dim=-1), table).sum().backward()
    assert table.grad is not None and logits.grad is not None


@pytest.mark.parametrize(
    ("probs", "table", "error"),
    [
        (torch.ones(2, 5), torch.ones(4, 3), ValueError),
        (torch.ones(2, 5), torch.ones(5), ValueError),
        (torch.ones(2, 5, dtype=torch.long), torch.ones(5, 3), TypeError),
        (torch.ones(2, 5), torch.ones(5, 3, dtype=torch.long), TypeError),
        (torch.ones(2, 5, dtype=torch.bfloat16), torch.ones(5, 3), ValueError),
        ([[1.0]], torch.ones(1, 3), TypeError),
        (torch.ones(2, 5), [[1.0]], TypeError),
    ],
)
def test_the_expected_embedding_refuses_mismatched_inputs(
    probs: object, table: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        expected_embedding(probs, table)  # ty: ignore[invalid-argument-type] - the test passes invalid types on purpose
