"""Tests for the math of the discrete diffusion family.

The functions take ``alpha`` and ``1 - alpha`` from the schedule and the prior
``log pi``; the tests build them from ``LogLinearInterpolatingSchedule`` in float64,
as the components of the family will.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.interpolating import (
    marginal_log_probs,
    posterior_log_probs,
    reverse_log_probs,
)
from dlmkit.functional.masked import subs_log_probs, unmask_probability
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

F64 = torch.float64
VOCAB_SIZE = 6
MASK_ID = VOCAB_SIZE - 1
GRID = 1000  # the T of D3PM's grid t_i = i / T


def _absorbing(dtype: torch.dtype = F64, size: int = VOCAB_SIZE) -> Tensor:
    log_pi = torch.full((size,), -torch.inf, dtype=dtype)
    log_pi[size - 1] = 0.0
    return log_pi


def _uniform(dtype: torch.dtype = F64, size: int = VOCAB_SIZE) -> Tensor:
    return torch.full((size,), -math.log(size), dtype=dtype)


PRIORS = {"absorbing": _absorbing, "uniform": _uniform}


def _alpha(
    schedule: LogLinearInterpolatingSchedule, t: Tensor
) -> tuple[Tensor, Tensor]:
    t = t.to(F64)
    return schedule.alpha(t), schedule.one_minus_alpha(t)


def _sched(
    schedule: LogLinearInterpolatingSchedule,
    s: list[float] | Tensor,
    t: list[float] | Tensor,
    dtype: torch.dtype = F64,
) -> tuple[Tensor, ...]:
    """The five quantities of two times, from float64 times, as the components
    form them."""
    s64 = torch.as_tensor(s, dtype=F64)
    t64 = torch.as_tensor(t, dtype=F64)
    one_minus_s = schedule.one_minus_alpha(s64)
    one_minus_t = schedule.one_minus_alpha(t64)
    values = (
        schedule.alpha(s64),
        one_minus_s,
        schedule.alpha(t64),
        one_minus_t,
        one_minus_t - one_minus_s,
    )
    return tuple(value.to(dtype) for value in values)


def _data(shape: tuple[int, int], seed: int = 0, size: int = MASK_ID) -> Tensor:
    return torch.randint(0, size, shape, generator=torch.Generator().manual_seed(seed))


def _states(
    prior: str, shape: tuple[int, int], seed: int = 1, masked: float = 0.5
) -> Tensor:
    """States x_t: all tokens for uniform; a mix of masks and tokens otherwise."""
    generator = torch.Generator().manual_seed(seed)
    if prior == "uniform":
        return torch.randint(0, VOCAB_SIZE, shape, generator=generator)
    tokens = torch.randint(0, MASK_ID, shape, generator=generator)
    mask = torch.rand(shape, generator=generator) < masked
    return torch.where(mask, MASK_ID, tokens)


def _prediction(
    prior: str, xt: Tensor, seed: int = 2, dtype: torch.dtype = F64
) -> Tensor:
    """A normalized prediction obeying the support rules of the prior."""
    logits = 3 * torch.randn(
        *xt.shape, VOCAB_SIZE, generator=torch.Generator().manual_seed(seed), dtype=F64
    )
    if prior == "absorbing":
        log_probs = subs_log_probs(logits, xt, MASK_ID).to(F64)
    else:
        log_probs = logits.log_softmax(-1)
    # Renormalized in the dtype of the test, as the support rule requires.
    log_probs = log_probs.to(dtype)
    return log_probs - log_probs.logsumexp(-1, keepdim=True)


def _probs(log_probs: Tensor) -> Tensor:
    return log_probs.exp()


# --- The marginal (M) and the transition (T) ------------------------------------------


@pytest.mark.parametrize("prior", PRIORS)
def test_marginal_is_the_closed_form(prior: str) -> None:
    log_pi = PRIORS[prior]()
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = torch.tensor([0.0, 1e-6, 0.3, 0.9, 1.0], dtype=F64)
    alpha, one_minus_alpha = _alpha(schedule, t)
    x0 = _data((5, 7))

    marginal = _probs(marginal_log_probs(x0, alpha, one_minus_alpha, log_pi))

    onehot = torch.nn.functional.one_hot(x0, VOCAB_SIZE).to(F64)
    expected = (
        alpha[:, None, None] * onehot + one_minus_alpha[:, None, None] * log_pi.exp()
    )
    torch.testing.assert_close(marginal, expected, rtol=1e-14, atol=0)
    torch.testing.assert_close(marginal.sum(-1), torch.ones(5, 7, dtype=F64))


@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_corrupt_draws_from_the_marginal(eps: float) -> None:
    # The empirical distribution of MaskedDiffusion.corrupt matches q(x_t | x0).
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    process = MaskedDiffusion(schedule, MASK_ID)
    t = torch.tensor([0.05, 0.4, 0.8, 1.0])
    draws = 50_000
    x0 = _data((4, draws), seed=3)

    xt = process.corrupt(x0, t, generator=torch.Generator().manual_seed(4)).state.x

    alpha, one_minus_alpha = _alpha(schedule, t)
    for v in range(MASK_ID):
        clean = torch.full((4, 1), v)
        marginal = _probs(
            marginal_log_probs(clean, alpha, one_minus_alpha, _absorbing())
        )[:, 0, :]
        rows = x0 == v  # [4, draws]
        counts = rows.sum(-1).to(F64)  # about draws / 5 per row
        for j in range(VOCAB_SIZE):
            frequency = ((xt == j) & rows).sum(-1).to(F64) / counts
            p = marginal[:, j]
            # Each frequency has standard error sqrt(p (1 - p) / n); 6 of them
            # bound the 4 * 5 * 6 comparisons at this fixed seed with a wide
            # margin, plus 1e-12 where p is 0 or 1 and the draw is exact.
            bound = 6 * (p * (1 - p) / counts).sqrt() + 1e-12
            assert bool(((frequency - p).abs() <= bound).all()), (v, j)


@pytest.mark.parametrize("prior", PRIORS)
def test_transition_chains_to_the_marginal(prior: str) -> None:
    # sum_k q(x_s = k | x0) q(x_t = j | x_s = k) = q(x_t = j | x0), with (T) the
    # same function at alpha_t / alpha_s (the note, 3.2).
    log_pi = PRIORS[prior]()
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    s = torch.tensor([0.0, 0.2, 0.5, 0.999], dtype=F64)
    t = torch.tensor([0.3, 0.7, 0.5 + 1e-3, 1.0], dtype=F64)
    alpha_s, one_minus_s, alpha_t, one_minus_t, drop = _sched(schedule, s, t)
    x0 = _data((4, 3))

    q_s = marginal_log_probs(x0, alpha_s, one_minus_s, log_pi)  # [B, L, k]
    states = torch.arange(VOCAB_SIZE).expand(4, VOCAB_SIZE)
    step = marginal_log_probs(
        states, alpha_t / alpha_s, drop / alpha_s, log_pi
    )  # [B, k, j]
    chained = (q_s[..., :, None] + step[:, None, :, :]).logsumexp(-2)

    expected = marginal_log_probs(x0, alpha_t, one_minus_t, log_pi)
    torch.testing.assert_close(chained.exp(), expected.exp(), rtol=0, atol=1e-15)


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_marginal_limits(prior: str, eps: float) -> None:
    # t -> 0: x0 (alpha(0) = 1); t -> 1: pi, off by alpha(1) = eps.
    log_pi = PRIORS[prior]()
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    x0 = _data((1, 8))
    pi = log_pi.exp().expand(1, 8, VOCAB_SIZE)
    onehot = torch.nn.functional.one_hot(x0, VOCAB_SIZE).to(F64)

    def marginal(t: float) -> Tensor:
        alpha, one_minus_alpha = _alpha(schedule, torch.tensor([t]))
        return _probs(marginal_log_probs(x0, alpha, one_minus_alpha, log_pi))

    assert torch.equal(marginal(0.0), onehot)
    torch.testing.assert_close(marginal(1.0), eps * onehot + (1 - eps) * pi)
    if eps == 0.0:
        assert torch.equal(marginal(1.0), pi)
    else:
        assert (marginal(1.0) - pi).abs().max().item() == pytest.approx(
            eps * (1 - pi.min().item()), rel=1e-12
        )
    # Continuous at both ends: within O(t) and O(1 - t).
    assert (marginal(1e-6) - onehot).abs().max() <= 2e-6
    assert (marginal(1 - 1e-6) - marginal(1.0)).abs().max() <= 2e-6


# --- The posterior (P) ----------------------------------------------------------------


def _possible(prior: str, x0: Tensor, xt: Tensor, alpha_t: Tensor) -> Tensor:
    if prior == "uniform":
        return torch.ones_like(xt, dtype=torch.bool)
    return (xt == MASK_ID) | ((xt == x0) & (alpha_t[:, None] > 0))


def _times() -> tuple[Tensor, Tensor]:
    """Pairs s < t including s = 0 (alpha_s = 1) and t = 1, and close pairs."""
    s = torch.tensor([0.0, 0.0, 0.3, 0.5, 0.999, (GRID - 1) / GRID, 0.001], dtype=F64)
    t = torch.tensor([0.001, 1.0, 0.6, 0.5 + 1 / GRID, 1.0, 1.0, 0.002], dtype=F64)
    return s, t


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_posterior_is_normalized_and_is_bayes_rule(prior: str, eps: float) -> None:
    log_pi = PRIORS[prior]()
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    s, t = _times()
    sched = _sched(schedule, s, t)
    alpha_s, one_minus_s, alpha_t, one_minus_t, drop = sched
    batch = s.shape[0]
    x0 = _data((batch, 40), seed=5)
    xt = _states(prior, (batch, 40), seed=6)
    # Keep the pairs that the forward process can produce.
    xt = torch.where(_possible(prior, x0, xt, alpha_t), xt, x0)
    if prior == "absorbing" and eps == 0.0:
        xt[1] = MASK_ID  # alpha_t = 0 at t = 1: only the mask is possible
        xt[4:6] = MASK_ID

    posterior = posterior_log_probs(x0, xt, *sched, log_pi)

    torch.testing.assert_close(
        posterior.exp().sum(-1), torch.ones(batch, 40, dtype=F64), rtol=0, atol=1e-14
    )
    # Bayes' rule from the marginal function: q(x_t | k) q(k | x0) / q(x_t | x0).
    states = torch.arange(VOCAB_SIZE).expand(batch, VOCAB_SIZE)
    step = marginal_log_probs(states, alpha_t / alpha_s, drop / alpha_s, log_pi)
    q_t_given_k = step.gather(2, xt[:, None, :].expand(-1, VOCAB_SIZE, -1))  # [B, k, L]
    q_k = marginal_log_probs(x0, alpha_s, one_minus_s, log_pi)  # [B, L, k]
    q_t = marginal_log_probs(x0, alpha_t, one_minus_t, log_pi).gather(-1, xt[..., None])
    expected = q_t_given_k.transpose(1, 2) + q_k - q_t
    torch.testing.assert_close(posterior.exp(), expected.exp(), rtol=0, atol=1e-14)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_absorbing_posterior_is_unmask_probability(dtype: torch.dtype) -> None:
    # At a masked position: x_s = x0 with (alpha_s - alpha_t) / (1 - alpha_t)
    # (MDLM eq. 8, unmask_probability), x_s = mask with the rest. Equal within
    # rounding, not bit for bit: 1 - alpha comes from the schedule here.
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    s, t = _times()
    sched = _sched(schedule, s, t, dtype)
    batch = s.shape[0]
    x0 = _data((batch, 5))
    xt = torch.full_like(x0, MASK_ID)

    posterior = posterior_log_probs(x0, xt, *sched, _absorbing(dtype)).exp()

    alpha_s, _, alpha_t, one_minus_t, drop = _sched(schedule, s, t)
    revealed = posterior.gather(-1, x0[..., None])[..., 0].double()
    # Against the closed form from the schedule's 1 - alpha: a few units of
    # the dtype.
    exact = (drop / one_minus_t)[:, None].expand(-1, 5)
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(revealed, exact, rtol=0, atol=8 * eps)
    torch.testing.assert_close(
        posterior[..., MASK_ID].double(), 1 - exact, rtol=0, atol=8 * eps
    )
    # Against unmask_probability, which forms 1 - alpha by subtraction and so
    # carries an error of about eps_64 / (1 - alpha_t) itself.
    reveal = unmask_probability(alpha_s, alpha_t)[:, None].expand(-1, 5)
    bound = (8 * eps + 4 * torch.finfo(F64).eps / one_minus_t)[:, None]
    assert bool(((revealed - reveal).abs() <= bound).all())
    # The unmasked rows of the closed form: x_s = x_t.
    unmasked = posterior_log_probs(x0, x0, *sched, _absorbing(dtype))
    assert torch.equal(
        unmasked,
        torch.where(
            torch.nn.functional.one_hot(x0, VOCAB_SIZE).bool(), 0.0, -torch.inf
        ).to(dtype),
    )


@pytest.mark.parametrize(
    ("x0", "xt", "t", "eps"),
    [
        (2, 3, 0.5, 1e-3),  # x_t neither the mask nor x0
        (2, 3, 1.0, 0.0),
        (2, 2, 1.0, 0.0),  # alpha_t = 0: only the mask is possible
    ],
)
def test_posterior_rejects_impossible_pairs(
    x0: int, xt: int, t: float, eps: float
) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    tokens = torch.tensor([[0, x0]])
    states = torch.tensor([[MASK_ID, xt]])

    with pytest.raises(ValueError, match=r"q\(x_t \| x_0\) = 0 at position \[0, 1\]"):
        posterior_log_probs(tokens, states, *_sched(schedule, [0.2], [t]), _absorbing())

    # At an ignored position the pair is not checked, and x0 may be anything.
    mask = torch.tensor([[True, False]])
    for clean in (tokens, torch.tensor([[0, 99]])):
        posterior = posterior_log_probs(
            clean, states, *_sched(schedule, [0.2], [t]), _absorbing(), mask
        )
        assert posterior[0, 1, xt].item() == 0.0
        assert bool(torch.isneginf(posterior[0, 1]).sum() == VOCAB_SIZE - 1)


# --- The reverse step (A) -------------------------------------------------------------


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_reverse_is_the_posterior_mixture(prior: str, eps: float) -> None:
    # sum_v p(v) q(x_s | x_t, x0 = v), from posterior_log_probs, and normalized.
    log_pi = PRIORS[prior]()
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    s, t = _times()
    sched = _sched(schedule, s, t)
    batch = s.shape[0]
    xt = _states(prior, (batch, 30))
    log_probs = _prediction(prior, xt)

    reverse = reverse_log_probs(log_probs, xt, *sched, log_pi)

    used = (
        torch.ones_like(xt, dtype=torch.bool) if prior == "uniform" else xt == MASK_ID
    )
    mixture = torch.zeros(batch, 30, VOCAB_SIZE, dtype=F64)
    for v in range(VOCAB_SIZE if prior == "uniform" else MASK_ID):
        # Every clean token is compatible where the prediction is used; the
        # other (unmasked) positions are left out with the attention mask.
        x0 = torch.full_like(xt, v)
        posterior = posterior_log_probs(x0, xt, *sched, log_pi, used).exp()
        mixture += log_probs[..., v : v + 1].exp() * posterior
    torch.testing.assert_close(reverse.exp()[used], mixture[used], rtol=0, atol=1e-14)
    torch.testing.assert_close(
        reverse.exp().sum(-1), torch.ones(batch, 30, dtype=F64), rtol=0, atol=1e-13
    )


def test_absorbing_reverse_is_the_masked_ancestral_step() -> None:
    # Masked positions: unmask with (alpha_s - alpha_t) / (1 - alpha_t) to a
    # token drawn from p, otherwise stay masked (the note, 3.5).
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    s, t = _times()
    sched = _sched(schedule, s, t)
    batch = s.shape[0]
    xt = torch.full((batch, 4), MASK_ID)
    log_probs = _prediction("absorbing", xt)

    reverse = reverse_log_probs(log_probs, xt, *sched, _absorbing()).exp()

    reveal = (sched[4] / sched[3])[:, None, None]  # unmask_probability, from 1 - alpha
    torch.testing.assert_close(
        reveal[:, 0, 0],
        unmask_probability(sched[0], sched[2]),
        rtol=4 * torch.finfo(F64).eps / sched[3].min().item(),
        atol=0,
    )
    expected = reveal * log_probs.exp()
    expected[..., MASK_ID] = (1 - reveal)[..., 0]
    torch.testing.assert_close(reverse, expected, rtol=0, atol=1e-14)


def test_reverse_is_exact_with_the_exact_posterior() -> None:
    # One position, uniform: with p the exact x0 posterior q(x0 | x_t), (A)
    # is the true reverse step q(x_s | x_t) (the note, 3.4, check 4).
    size = 4
    log_pi = _uniform(size=size)
    data = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=F64)
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    sched = _sched(schedule, [0.3] * size, [0.7] * size)
    alpha_s, one_minus_s, alpha_t, one_minus_t, drop = (q[0] for q in sched)
    eye = torch.eye(size, dtype=F64)
    q_s = alpha_s * eye + one_minus_s / size  # [v, k]
    q_t = alpha_t * eye + one_minus_t / size  # [v, j]
    step = (alpha_t / alpha_s) * eye + (drop / alpha_s) / size  # [k, j]
    p_t = data @ q_t
    true_reverse = (data @ q_s)[:, None] * step / p_t[None, :]  # [k, j]
    x0_posterior = data[:, None] * q_t / p_t[None, :]  # [v, j]
    xt = torch.arange(size)[:, None]  # one row per x_t = j

    reverse = reverse_log_probs(
        x0_posterior.T.log()[:, None, :], xt, *sched, log_pi
    ).exp()[:, 0, :]  # [j, k]

    torch.testing.assert_close(reverse, true_reverse.T, rtol=0, atol=1e-15)


@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_reverse_carries_unmasked_positions_over(eps: float) -> None:
    # Absorbing, x_t not the mask: x_s = x_t without reading the prediction,
    # also at alpha_t = 0 (t = 1, eps = 0), where it is an extension (3.6).
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    xt = torch.tensor([[MASK_ID, 1, 2, MASK_ID]])
    log_probs = _prediction("absorbing", xt)
    log_probs[0, 1] = torch.nan  # unused: not checked
    log_probs[0, 2] = 0.0  # unnormalized, mask probability one: not checked

    for t in (0.5, 1.0):
        reverse = reverse_log_probs(
            log_probs, xt, *_sched(schedule, [0.4], [t]), _absorbing()
        )
        for i in (1, 2):
            assert reverse[0, i, xt[0, i]].item() == 0.0
            assert int(torch.isneginf(reverse[0, i]).sum()) == VOCAB_SIZE - 1
        assert not bool(torch.isnan(reverse).any())


def test_reverse_ignores_positions_outside_the_attention_mask() -> None:
    # Any prediction at an ignored position, masked or not: NaN, unnormalized.
    xt = torch.tensor([[MASK_ID, MASK_ID, 3]])
    mask = torch.tensor([[True, False, False]])
    for prior in PRIORS:
        log_probs = _prediction(prior, xt)
        log_probs[0, 1] = torch.nan
        log_probs[0, 2] = 5.0
        reverse = reverse_log_probs(
            log_probs,
            xt,
            *_sched(LogLinearInterpolatingSchedule(), [0.4], [0.5]),
            PRIORS[prior](),
            mask,
        )
        for i in (1, 2):
            assert reverse[0, i, xt[0, i]].item() == 0.0
            assert int(torch.isneginf(reverse[0, i]).sum()) == VOCAB_SIZE - 1


# --- The support rules of the prediction (run-time guard) -----------------------------


def _one_masked() -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
    xt = torch.tensor([[MASK_ID, 2]])
    log_probs = _prediction("absorbing", xt)
    return xt, log_probs, _sched(LogLinearInterpolatingSchedule(), [0.4], [0.5])


def test_reverse_rejects_probability_on_the_mask() -> None:
    xt, _, sched = _one_masked()
    # Normalized, but the mask has probability 0.1: rule 2(a).
    probs = torch.full((VOCAB_SIZE,), 0.9 / MASK_ID, dtype=F64)
    probs[MASK_ID] = 0.1
    log_probs = probs.log().expand(1, 2, VOCAB_SIZE).clone()

    with pytest.raises(ValueError, match=r"exactly -inf at the mask token 5"):
        reverse_log_probs(log_probs, xt, *sched, _absorbing())


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("nan", "contains NaN at position \\[0, 0\\]"),
        ("scaled", "must be normalized"),  # the sum 0.4 of the note, 3.4
        ("all-inf", "must be normalized"),  # no finite entry
        ("plus-inf", "must be normalized"),
    ],
)
def test_reverse_rejects_predictions_breaking_rule_b(change: str, match: str) -> None:
    xt, log_probs, sched = _one_masked()
    if change == "nan":
        log_probs[0, 0, 1] = torch.nan
    elif change == "scaled":
        log_probs[0, 0, :MASK_ID] += math.log(0.4)
    elif change == "all-inf":
        log_probs[0, 0] = -torch.inf
    else:
        log_probs[0, 0, 1] = torch.inf

    with pytest.raises(ValueError, match=match):
        reverse_log_probs(log_probs, xt, *sched, _absorbing())


def test_uniform_reverse_checks_every_valid_position() -> None:
    xt = torch.tensor([[1, 2]])
    log_probs = _prediction("uniform", xt)
    log_probs[0, 1] += 0.1
    with pytest.raises(ValueError, match=r"position \[0, 1\]"):
        reverse_log_probs(
            log_probs,
            xt,
            *_sched(LogLinearInterpolatingSchedule(), [0.4], [0.5]),
            _uniform(),
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reverse_rejects_half_precision(dtype: torch.dtype) -> None:
    xt, log_probs, sched = _one_masked()

    with pytest.raises(ValueError, match=r"float32 or torch\.float64"):
        reverse_log_probs(log_probs.to(dtype), xt, *sched, _absorbing(dtype=F64))


def test_reverse_rejects_different_dtypes() -> None:
    xt, log_probs, sched = _one_masked()

    with pytest.raises(ValueError, match="same dtype"):
        reverse_log_probs(log_probs.float(), xt, *sched, _absorbing(F64))


def test_library_predictions_pass_the_guard() -> None:
    # subs_log_probs (float32) with a float32 prior, and the same prediction
    # renormalized in float64 with a float64 prior.
    xt = _states("absorbing", (8, 64))
    logits = 3 * torch.randn(
        8, 64, VOCAB_SIZE, generator=torch.Generator().manual_seed(7)
    )
    log_probs = subs_log_probs(logits, xt, MASK_ID)
    schedule = LogLinearInterpolatingSchedule()
    times = ([0.4] * 8, [0.5] * 8)

    reverse_log_probs(
        log_probs,
        xt,
        *_sched(schedule, *times, torch.float32),
        _absorbing(torch.float32),
    )
    renormalized = log_probs.double() - log_probs.double().logsumexp(-1, keepdim=True)
    reverse_log_probs(renormalized, xt, *_sched(schedule, *times), _absorbing())
    # Converted without renormalizing, it is checked at the float64 tolerance.
    with pytest.raises(ValueError, match="must be normalized"):
        reverse_log_probs(
            log_probs.double(), xt, *_sched(schedule, *times), _absorbing()
        )


# --- The prior's check ----------------------------------------------------------------


@pytest.mark.parametrize(
    "log_pi",
    [
        torch.tensor([0.0, 0.0, -torch.inf], dtype=F64),  # two zeros
        torch.tensor([-0.1, -torch.inf, -torch.inf], dtype=F64),  # unnormalized mass
        torch.tensor([-1.0, -1.1, -1.2], dtype=F64),  # finite, not uniform
        torch.full((3,), -math.log(3) + 1e-6, dtype=F64),  # equal, not -log V
        torch.tensor([0.0, torch.nan, -torch.inf], dtype=F64),
        torch.tensor([0.0, torch.inf, -torch.inf], dtype=F64),
        torch.tensor([0.0], dtype=F64),  # V = 1
    ],
    ids=["two-zeros", "unnormalized", "not-uniform", "not-log-v", "nan", "inf", "v1"],
)
def test_prior_check_rejects(log_pi: Tensor) -> None:
    x0 = torch.zeros(1, 2, dtype=torch.long)
    alpha = torch.tensor([0.5], dtype=F64)

    with pytest.raises(ValueError, match="log_pi"):
        marginal_log_probs(x0, alpha, 1 - alpha, log_pi)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("size", [2, 27, 28, 50_000])
def test_prior_check_accepts_the_two_forms(dtype: torch.dtype, size: int) -> None:
    x0 = torch.zeros(1, 2, dtype=torch.long)
    alpha = torch.tensor([0.5], dtype=F64)
    for log_pi in (_absorbing(dtype, size), _uniform(dtype, size)):
        marginal_log_probs(x0, alpha, 1 - alpha, log_pi)
    # The mask need not be the last id.
    log_pi = torch.full((size,), -torch.inf, dtype=dtype)
    log_pi[0] = 0.0
    marginal_log_probs(x0, alpha, 1 - alpha, log_pi)


# --- The other checks at the entrance -------------------------------------------------


def _reverse_args() -> dict[str, object]:
    xt, log_probs, sched = _one_masked()
    names = (
        "alpha_s",
        "one_minus_alpha_s",
        "alpha_t",
        "one_minus_alpha_t",
        "alpha_drop",
    )
    return {
        "log_probs": log_probs,
        "xt": xt,
        **dict(zip(names, sched, strict=True)),
        "log_pi": _absorbing(),
    }


@pytest.mark.parametrize(
    ("name", "value", "error", "match"),
    [
        ("xt", torch.tensor([[5, 2]], dtype=torch.int32), TypeError, "torch.long"),
        ("xt", torch.tensor([5, 2]), ValueError, r"\[B, L\]"),
        ("xt", torch.tensor([[6, 2]]), ValueError, r"xt must be in \[0, 6\)"),
        ("xt", torch.tensor([[-1, 2]]), ValueError, r"xt must be in \[0, 6\)"),
        ("log_probs", torch.zeros(1, 2, 5, dtype=F64), ValueError, r"\[B, L, V\]"),
        ("alpha_t", torch.tensor([0.7], dtype=F64), ValueError, "at least alpha_t"),
        ("alpha_t", torch.tensor([1.5], dtype=F64), ValueError, r"in \[0, 1\]"),
        ("alpha_t", torch.tensor([math.nan], dtype=F64), ValueError, r"in \[0, 1\]"),
        ("alpha_t", torch.tensor([0, 0]), TypeError, "floating point"),
        ("alpha_drop", torch.tensor([0.1, 0.1], dtype=F64), ValueError, r"\[B\]"),
        ("alpha_s", torch.tensor([0.0], dtype=F64), ValueError, "at least alpha_t"),
        ("one_minus_alpha_t", torch.tensor([0.0], dtype=F64), ValueError, "t > 0"),
        ("attention_mask", torch.ones(1, 2), TypeError, "torch.bool"),
        ("attention_mask", torch.ones(2, 2, dtype=torch.bool), ValueError, "shape"),
        ("log_pi", torch.tensor([0.0, -torch.inf]), ValueError, "same dtype"),
        ("log_probs", [[0.0]], TypeError, "must be a tensor"),
    ],
)
def test_reverse_checks_its_arguments(
    name: str, value: object, error: type[Exception], match: str
) -> None:
    arguments = _reverse_args()
    arguments[name] = value

    with pytest.raises(error, match=match):
        reverse_log_probs(**arguments)  # ty: ignore[invalid-argument-type]  # wrong types on purpose


def test_alpha_s_must_be_positive() -> None:
    arguments = _reverse_args()
    zero = torch.tensor([0.0], dtype=F64)
    arguments.update(alpha_s=zero, alpha_t=zero, alpha_drop=zero)

    with pytest.raises(ValueError, match="alpha_s must be positive"):
        reverse_log_probs(**arguments)  # ty: ignore[invalid-argument-type]  # dict of objects


def test_arguments_must_share_the_device() -> None:
    # The meta device stands in for an accelerator; nothing is computed.
    x0 = torch.zeros(1, 2, dtype=torch.long)
    alpha = torch.tensor([0.5], dtype=F64)
    with pytest.raises(ValueError, match="is on meta, but xt is on cpu"):
        marginal_log_probs(x0, alpha.to("meta"), 1 - alpha, _absorbing())
    with pytest.raises(ValueError, match="log_pi is on meta"):
        marginal_log_probs(x0, alpha, 1 - alpha, _absorbing().to("meta"))


def test_x0_is_checked_at_valid_positions_only() -> None:
    schedule = LogLinearInterpolatingSchedule()
    x0 = torch.tensor([[0, 99]])
    xt = torch.tensor([[MASK_ID, MASK_ID]])
    sched = _sched(schedule, [0.4], [0.5])

    with pytest.raises(
        ValueError, match=r"x0 must be in \[0, 6\), got x0\[0, 1\] = 99"
    ):
        posterior_log_probs(x0, xt, *sched, _absorbing())
    posterior_log_probs(x0, xt, *sched, _absorbing(), torch.tensor([[True, False]]))
    with pytest.raises(ValueError, match="x0 must be in"):
        marginal_log_probs(x0, sched[2], sched[3], _absorbing())


# --- Numerics and gradients -----------------------------------------------------------


@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("eps", [0.0, 1e-3])
def test_reverse_gradient_is_finite_on_the_grid(prior: str, eps: float) -> None:
    # Times of the T = 1000 grid, including the last step to s = 0 (alpha_s = 1)
    # and the first from t = 1 (alpha_t = 0 when eps = 0), predictions with
    # entries that are truly zero, and ignored positions with any prediction.
    log_pi = PRIORS[prior]()
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    i = torch.tensor([1, 2, 500, GRID - 1, GRID], dtype=F64)
    sched = _sched(schedule, (i - 1) / GRID, i / GRID)
    batch = i.shape[0]
    xt = _states(prior, (batch, 16))
    log_probs = _prediction(prior, xt).detach()
    zeros = torch.zeros_like(log_probs, dtype=torch.bool)
    zeros[:, ::2, 0] = True  # true zeros of the prediction
    log_probs = torch.where(zeros, -torch.inf, log_probs)
    log_probs = log_probs - log_probs.logsumexp(-1, keepdim=True)
    mask = torch.ones_like(xt, dtype=torch.bool)
    mask[:, -1] = False
    log_probs[:, -1] = torch.nan  # ignored
    log_probs.requires_grad_()

    reverse = reverse_log_probs(log_probs, xt, *sched, log_pi, mask)
    finite = torch.isfinite(reverse)
    weights = torch.randn(
        reverse.shape, generator=torch.Generator().manual_seed(8), dtype=F64
    )
    (torch.where(finite, reverse, 0.0) * weights).sum().backward()

    assert not bool(torch.isnan(reverse).any())
    assert not bool(torch.isposinf(reverse).any())
    assert log_probs.grad is not None
    assert bool(torch.isfinite(log_probs.grad).all())
    # A token the prediction excludes is never reached by the reverse step,
    # except as the carried-over x_t (absorbing) or a redraw from pi (uniform).
    if prior == "absorbing":
        masked = (xt == MASK_ID) & zeros[..., 0]
        assert bool(torch.isneginf(reverse[..., 0][masked]).all())


@pytest.mark.parametrize("prior", PRIORS)
def test_last_step_returns_the_prediction(prior: str) -> None:
    # To s = 0 (alpha_s = 1, one_minus_alpha_s = 0, alpha_drop = 1 - alpha_t),
    # (A) draws from the prediction where it is used (the note, 3.4).
    log_pi = PRIORS[prior]()
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    sched = _sched(schedule, [0.0, 0.0], [1 / GRID, 1.0])
    xt = _states(prior, (2, 10))
    log_probs = _prediction(prior, xt)

    reverse = reverse_log_probs(log_probs, xt, *sched, log_pi)

    used = (
        torch.ones_like(xt, dtype=torch.bool) if prior == "uniform" else xt == MASK_ID
    )
    torch.testing.assert_close(
        reverse.exp()[used], log_probs.exp()[used], rtol=0, atol=1e-15
    )


def test_underflowing_probabilities_stay_finite() -> None:
    # A finite log-probability whose exp underflows is not a zero (3.6, 8).
    xt = torch.tensor([[1]])
    log_probs = torch.tensor([[[0.0, -800.0, -900.0, -1e3, -1e3, -1e3]]], dtype=F64)
    log_probs = log_probs - log_probs.logsumexp(-1, keepdim=True)
    sched = _sched(LogLinearInterpolatingSchedule(), [0.0], [1 / GRID])

    reverse = reverse_log_probs(log_probs, xt, *sched, _uniform())

    assert bool(torch.isfinite(reverse).all())
    assert reverse[0, 0, 2].item() == pytest.approx(-900.0, abs=1.0)


@pytest.mark.parametrize("prior", PRIORS)
def test_float32_on_adjacent_grid_times_matches_float64(prior: str) -> None:
    # alpha_drop = (1 - eps) / T is small; built from float64 times, the
    # float32 results agree with float64 within a few float32 units.
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    i = torch.tensor([1, 2, 10, 500, GRID - 1, GRID], dtype=F64)
    s, t = (i - 1) / GRID, i / GRID
    xt = _states(prior, (6, 20))
    x0 = (
        torch.where(xt == MASK_ID, _data((6, 20), seed=9), xt)
        if prior == "absorbing"
        else _data((6, 20), seed=9, size=VOCAB_SIZE)
    )
    log_probs = _prediction(prior, xt)
    log_pi = PRIORS[prior]

    for function, first in ((reverse_log_probs, None), (posterior_log_probs, x0)):
        results = []
        for dtype in (torch.float32, F64):
            lead = log_probs.to(dtype) if first is None else first
            if first is None:
                lead = lead - lead.logsumexp(-1, keepdim=True)
            results.append(
                function(lead, xt, *_sched(schedule, s, t, dtype), log_pi(dtype)).exp()
            )
        single, double = results
        torch.testing.assert_close(
            single.double(), double, rtol=0, atol=64 * torch.finfo(torch.float32).eps
        )


def test_autocast_does_not_lower_the_precision() -> None:
    xt = _states("uniform", (4, 8))
    log_probs = _prediction("uniform", xt, dtype=torch.float32)
    sched = _sched(
        LogLinearInterpolatingSchedule(), [0.2] * 4, [0.3] * 4, torch.float32
    )
    plain = reverse_log_probs(log_probs, xt, *sched, _uniform(torch.float32))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = reverse_log_probs(log_probs, xt, *sched, _uniform(torch.float32))

    assert cast.dtype == torch.float32
    assert torch.equal(cast, plain)
