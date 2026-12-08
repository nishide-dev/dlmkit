"""Tests for the masked (absorbing-state) diffusion functions."""

import contextlib
import math

import pytest
import torch

from dlmkit.functional import sample_categorical
from dlmkit.functional.masked import (
    all_mask_conditioned_mask_probability,
    ancestral_step,
    confidence_unmask_step,
    mask_tokens,
    masked_nll,
    mdlm_weight,
    reveal_counts,
    subs_log_probs,
    unmask_probability,
)
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

VOCAB_SIZE = 8
MASK_ID = VOCAB_SIZE - 1


def _random_tokens(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    """Tokens drawn from the non-mask vocabulary ``[0, MASK_ID)``."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, MASK_ID, shape, generator=generator)


def _random_logits(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, VOCAB_SIZE, generator=generator)


def test_mask_rate_matches_schedule() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = torch.tensor([0.1, 0.5, 0.9])
    seq_len = 100_000
    x0 = _random_tokens((t.shape[0], seq_len))
    generator = torch.Generator().manual_seed(1234)

    xt = mask_tokens(x0, schedule.alpha(t), MASK_ID, generator=generator)

    mask_rate = (xt == MASK_ID).float().mean(dim=-1)
    # The binomial standard error is at most 0.5 / sqrt(L) ~= 0.0016.
    torch.testing.assert_close(mask_rate, 1 - schedule.alpha(t), rtol=0, atol=0.01)
    # Positions that are not masked keep their original token.
    unmasked = xt != MASK_ID
    assert torch.equal(xt[unmasked], x0[unmasked])


def test_limits() -> None:
    x0 = _random_tokens((4, 32))

    kept = mask_tokens(x0, torch.ones(4), MASK_ID)
    masked = mask_tokens(x0, torch.zeros(4), MASK_ID)

    assert torch.equal(kept, x0)
    assert bool((masked == MASK_ID).all())


def test_seed_reproducibility() -> None:
    x0 = _random_tokens((4, 64))
    keep_prob = torch.full((4,), 0.5)

    def run(seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return mask_tokens(x0, keep_prob, MASK_ID, generator=generator)

    assert torch.equal(run(0), run(0))
    assert not torch.equal(run(0), run(1))


def _masked_input(batch: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    x0 = _random_tokens((batch, seq_len))
    generator = torch.Generator().manual_seed(7)
    xt = mask_tokens(x0, torch.full((batch,), 0.5), MASK_ID, generator=generator)
    return x0, xt


def test_subs_constraints() -> None:
    _, xt = _masked_input(4, 16)
    is_masked = xt == MASK_ID
    assert bool(is_masked.any()) and bool((~is_masked).any())

    log_probs = subs_log_probs(_random_logits((4, 16)), xt, MASK_ID)
    probs = log_probs.exp()

    assert log_probs.shape == (4, 16, VOCAB_SIZE)
    # The mask token is never predicted.
    assert bool((probs[..., MASK_ID] == 0).all())
    # Unmasked positions copy the input with probability one.
    carried = probs[~is_masked].gather(-1, xt[~is_masked].unsqueeze(-1))
    assert bool((carried == 1).all())
    # Every position is a distribution.
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(4, 16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_subs_with_half_precision(dtype: torch.dtype) -> None:
    _, xt = _masked_input(4, 16)
    # Large logits overflow a naive softmax in half precision.
    logits = (_random_logits((4, 16)) * 1e4).to(dtype)

    log_probs = subs_log_probs(logits, xt, MASK_ID)

    assert not bool(log_probs.isnan().any())
    torch.testing.assert_close(log_probs.exp().sum(dim=-1), torch.ones(4, 16))


def _subs_reference(logits: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    """SUBS log-probabilities position by position, from the definition."""
    out = torch.full(logits.shape, -torch.inf, dtype=torch.float64)
    for b in range(xt.shape[0]):
        for i in range(xt.shape[1]):
            if xt[b, i] == MASK_ID:
                row = logits[b, i].double().clone()
                row[MASK_ID] = -torch.inf
                out[b, i] = row - row.logsumexp(-1)
            else:
                out[b, i, xt[b, i]] = 0.0
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_subs_values_and_gradients_match_definition(dtype: torch.dtype) -> None:
    # Gradients flow only through masked positions, for any upstream gradient
    # (including at -inf entries), as when the definition is differentiated.
    # The logits are rounded to `dtype` first, so the reference sees the same
    # inputs; the remaining difference is float32 rounding of a log-softmax
    # over 8 entries (a few eps of 1.2e-7 on values of order 1). A bfloat16
    # gradient is also rounded once to 8 significant bits, a relative error of
    # at most 2^-8.
    _, xt = _masked_input(2, 8)
    logits = (_random_logits((2, 8)) * 3).to(dtype).requires_grad_()
    reference_logits = logits.detach().double().requires_grad_()
    upstream = torch.randn(2, 8, VOCAB_SIZE, generator=torch.Generator().manual_seed(3))

    log_probs = subs_log_probs(logits, xt, MASK_ID)
    expected = _subs_reference(reference_logits, xt)
    # The products are -inf or nan where log_probs is -inf; only the
    # gradients, which the upstream gradient fixes everywhere, are compared.
    (log_probs * upstream).sum().backward()
    (expected * upstream.double()).sum().backward()

    assert log_probs.dtype == torch.float32
    assert torch.equal(log_probs.isinf(), expected.isinf())
    torch.testing.assert_close(log_probs.double(), expected, rtol=0, atol=1e-6)
    assert logits.grad is not None and reference_logits.grad is not None
    torch.testing.assert_close(
        logits.grad.double(),
        reference_logits.grad,
        rtol=0 if dtype == torch.float32 else 2**-8,
        atol=1e-6,
    )


def _subs_log_probs_0_1_0(
    logits: torch.Tensor, xt: torch.Tensor, mask_token_id: int
) -> torch.Tensor:
    """``subs_log_probs`` as dlmkit 0.1.0 computed it, frozen for comparison."""
    logits = logits.float()
    logits = logits.index_fill(-1, torch.tensor([mask_token_id]), -torch.inf)
    log_probs = logits.log_softmax(dim=-1)
    carry_over = torch.full_like(log_probs, -torch.inf).scatter(
        -1, xt.unsqueeze(-1), 0.0
    )
    is_masked = (xt == mask_token_id).unsqueeze(-1)
    return torch.where(is_masked, log_probs, carry_over)


def _xt_with(fraction: float) -> torch.Tensor:
    x0 = _random_tokens((3, 10))
    if fraction == 0.0:
        return x0
    if fraction == 1.0:
        return torch.full_like(x0, MASK_ID)
    keep = torch.full((3,), 1 - fraction)
    return mask_tokens(x0, keep, MASK_ID, generator=torch.Generator().manual_seed(5))


@pytest.mark.parametrize("masked", [0.0, 0.5, 1.0], ids=["none", "mixed", "all"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16", "bf16-autocast"])
def test_subs_is_bit_identical_to_0_1_0(precision: str, masked: float) -> None:
    # The memory-saving rewrite must not change a bit of the values or of the
    # gradients, whatever the upstream gradient, including at -inf entries.
    xt = _xt_with(masked)
    base = _random_logits((3, 10)) * 3
    base[0, 0, 2] = -torch.inf  # a logit at -inf
    dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
    upstream = torch.randn(
        3, 10, VOCAB_SIZE, generator=torch.Generator().manual_seed(9)
    )
    autocast = (
        torch.autocast("cpu", dtype=torch.bfloat16)
        if precision == "bf16-autocast"
        else contextlib.nullcontext()
    )
    results = []
    for function in (subs_log_probs, _subs_log_probs_0_1_0):
        logits = base.to(dtype).requires_grad_()
        with autocast:
            log_probs = function(logits, xt, MASK_ID)
        (log_probs * upstream).sum().backward()
        results.append((log_probs.detach(), logits.grad))

    (new, new_grad), (old, old_grad) = results
    assert new.dtype == old.dtype == torch.float32
    assert torch.equal(new, old)
    assert new_grad is not None and old_grad is not None
    assert torch.equal(new_grad, old_grad)  # no nan here, so equal is exact


def test_masked_nll_matches_manual_sum() -> None:
    x0, xt = _masked_input(2, 8)
    log_probs = subs_log_probs(_random_logits((2, 8)), xt, MASK_ID)

    nll = masked_nll(log_probs, x0, xt, MASK_ID)

    expected = torch.zeros(2)
    for b in range(2):
        for i in range(8):
            if xt[b, i] == MASK_ID:
                expected[b] -= log_probs[b, i, x0[b, i]]
    assert nll.shape == (2,)
    torch.testing.assert_close(nll, expected)


def test_masked_nll_ignores_padding() -> None:
    x0 = _random_tokens((2, 8))
    xt = torch.full_like(x0, MASK_ID)
    attention_mask = torch.ones(2, 8, dtype=torch.bool)
    attention_mask[:, 5:] = False
    log_probs = subs_log_probs(_random_logits((2, 8)), xt, MASK_ID)
    # Garbage at padded positions, including values that would poison a sum.
    poisoned = log_probs.clone()
    poisoned[:, 5:] = float("-inf")

    nll = masked_nll(poisoned, x0, xt, MASK_ID, attention_mask)

    expected = masked_nll(log_probs[:, :5], x0[:, :5], xt[:, :5], MASK_ID)
    torch.testing.assert_close(nll, expected)


def test_masked_nll_all_unmasked_is_zero() -> None:
    x0 = _random_tokens((2, 8))
    logits = _random_logits((2, 8)).requires_grad_()
    log_probs = subs_log_probs(logits, x0, MASK_ID)

    nll = masked_nll(log_probs, x0, x0, MASK_ID)
    nll.sum().backward()

    assert torch.equal(nll, torch.zeros(2))
    assert logits.grad is not None
    assert not bool(logits.grad.isnan().any())


def test_mdlm_weight_for_log_linear_schedule() -> None:
    # For alpha(t) = 1 - (1 - eps) t the weight -alpha' / (1 - alpha) is 1 / t.
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = torch.tensor([0.1, 0.5, 1.0])

    weight = mdlm_weight(schedule.alpha(t), schedule.alpha_prime(t))

    torch.testing.assert_close(weight, 1 / t)


def test_unmask_probability() -> None:
    alpha_s = torch.tensor([1.0, 0.6, 0.3])
    alpha_t = torch.tensor([0.3, 0.2, 0.3])

    prob = unmask_probability(alpha_s, alpha_t)

    # s = 0 restores everything; s = t restores nothing.
    torch.testing.assert_close(prob, torch.tensor([1.0, 0.5, 0.0]))


def _shifted_sine(
    alpha_one: float, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``alpha(t) = alpha_1 + (1 - alpha_1)(1 - sin(pi t / 2))`` and its
    ``1 - alpha(t) = (1 - alpha_1) sin(pi t / 2)``, in closed form."""
    rest = (1 - alpha_one) * torch.sin(math.pi / 2 * t)
    return alpha_one + (1 - alpha_one) * (1 - torch.sin(math.pi / 2 * t)), rest


@pytest.mark.parametrize("alpha_one", [0.0, 1e-3, 0.3, 0.9])
def test_the_conditioned_mask_probability_is_the_posterior_of_the_all_mask_end(
    alpha_one: float,
) -> None:
    # Bayes with the absorbing chain (a mask is never undone): a masked
    # position at t is masked at 1 with probability 1; an unmasked one is
    # masked at 1 with probability 1 - alpha(1) / alpha(t). So
    #   P(masked at t | masked at 1)
    #     = (1 - alpha_t) / ((1 - alpha_t) + alpha_t (1 - alpha_1 / alpha_t)),
    # computed here in float64 from that definition (with the last product
    # written alpha_t - alpha_1, defined also where alpha_t = 0).
    t = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    alpha, rest = _shifted_sine(alpha_one, t)
    one = torch.ones((), dtype=torch.float64)
    rest_one = _shifted_sine(alpha_one, one)[1]
    posterior = rest / (rest + (alpha - alpha_one))
    got = all_mask_conditioned_mask_probability(rest, rest_one)
    torch.testing.assert_close(got, posterior, rtol=1e-12, atol=1e-15)
    assert float(got[0]) == 0.0 and float(got[-1]) == 1.0


def test_the_log_linear_conditioned_probability_is_t_whatever_eps() -> None:
    # alpha(t) = 1 - (1 - eps) t gives (1 - alpha(t)) / (1 - alpha(1)) = t:
    # the conditioned process is the one of eps = 0.
    t = torch.rand(
        1000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    one = torch.ones((), dtype=torch.float64)
    for eps in (0.0, 1e-3, 0.3):
        schedule = LogLinearInterpolatingSchedule(eps=eps)
        got = all_mask_conditioned_mask_probability(
            schedule.one_minus_alpha(t), schedule.one_minus_alpha(one)
        )
        torch.testing.assert_close(got, t, rtol=4e-16, atol=0.0)


def test_without_a_clean_end_the_probability_is_one_minus_alpha_bit_for_bit() -> None:
    t = torch.rand(100, generator=torch.Generator().manual_seed(1))
    rest = LogLinearInterpolatingSchedule(eps=0.0).one_minus_alpha(t)
    got = all_mask_conditioned_mask_probability(rest, torch.ones(()))
    assert torch.equal(got, rest)


def test_the_conditioned_probability_keeps_its_relative_precision_near_0() -> None:
    # From 1 - alpha(t) directly: no subtraction from 1, so a probability of
    # 1e-30 keeps all its digits, where 1 - alpha_tilde(t) computed from
    # alpha_tilde = (alpha - alpha_1) / (1 - alpha_1) is 0.
    schedule = LogLinearInterpolatingSchedule(eps=0.3)
    t = torch.tensor([1e-30, 1e-12], dtype=torch.float64)
    one = torch.ones((), dtype=torch.float64)
    got = all_mask_conditioned_mask_probability(
        schedule.one_minus_alpha(t), schedule.one_minus_alpha(one)
    )
    torch.testing.assert_close(got, t, rtol=4e-16, atol=0.0)
    subtracted = 1 - (schedule.alpha(t) - 0.3) / (1 - 0.3)
    assert float(subtracted[0]) == 0.0


def test_the_conditioned_probability_is_clamped_to_the_unit_interval() -> None:
    # A schedule may round 1 - alpha(t) a little above 1 - alpha(1) or below 0.
    got = all_mask_conditioned_mask_probability(
        torch.tensor([-1e-17, 0.5, 0.7000001]), torch.tensor(0.7)
    )
    assert got.tolist()[0] == 0.0 and got.tolist()[2] == 1.0
    assert got.dtype == torch.float32


def test_a_number_as_the_denominator_takes_the_numerators_dtype() -> None:
    # A Python float is not rounded to the default dtype (float32): the
    # float64 quotient keeps float64 precision, and a denominator below the
    # float32 range does not underflow to 0.
    got = all_mask_conditioned_mask_probability(
        torch.tensor([0.15], dtype=torch.float64), 0.3
    )
    assert got.dtype == torch.float64
    assert float(got[0]) == 0.15 / 0.3
    tiny = all_mask_conditioned_mask_probability(
        torch.tensor([5e-50], dtype=torch.float64), 1e-49
    )
    assert float(tiny[0]) == 5e-50 / 1e-49
    # A float32 numerator with a number stays float32; tensors promote.
    assert all_mask_conditioned_mask_probability(torch.tensor([0.5]), 1.0).dtype == (
        torch.float32
    )
    mixed = all_mask_conditioned_mask_probability(
        torch.tensor([0.15]), torch.tensor([0.3], dtype=torch.float64)
    )
    assert mixed.dtype == torch.float64


@pytest.mark.parametrize("rest_one", [0.0, -0.1, math.inf, math.nan])
def test_a_clean_probability_of_one_at_the_end_is_refused(rest_one: float) -> None:
    with pytest.raises(ValueError, match="one_minus_alpha_one"):
        all_mask_conditioned_mask_probability(
            torch.tensor([0.5]), torch.tensor(rest_one)
        )


def _token_frequencies(tokens: torch.Tensor) -> torch.Tensor:
    return torch.bincount(tokens.flatten(), minlength=VOCAB_SIZE) / tokens.numel()


def test_sample_categorical_matches_probabilities() -> None:
    probs = torch.tensor([0.5, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    log_probs = probs.log().expand(200, 100, VOCAB_SIZE)
    generator = torch.Generator().manual_seed(0)

    tokens = sample_categorical(log_probs, generator=generator)

    assert tokens.shape == (200, 100)
    assert tokens.dtype == torch.long
    # 20000 draws: the standard error of each frequency is below 0.0036.
    torch.testing.assert_close(_token_frequencies(tokens), probs, rtol=0, atol=0.02)


def test_sample_categorical_seed_reproducibility() -> None:
    log_probs = _random_logits((4, 16)).log_softmax(-1)

    def run(seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return sample_categorical(log_probs, generator=generator)

    assert torch.equal(run(0), run(0))
    assert not torch.equal(run(0), run(1))


def _all_masked(batch: int, seq_len: int) -> torch.Tensor:
    return torch.full((batch, seq_len), MASK_ID)


def test_ancestral_step_limits() -> None:
    _, xt = _masked_input(4, 16)
    log_probs = subs_log_probs(_random_logits((4, 16)), xt, MASK_ID)

    unchanged = ancestral_step(log_probs, xt, torch.zeros(4), MASK_ID)
    filled = ancestral_step(log_probs, xt, torch.ones(4), MASK_ID)

    assert torch.equal(unchanged, xt)
    assert not bool((filled == MASK_ID).any())
    # Positions already revealed are never changed.
    revealed = xt != MASK_ID
    assert torch.equal(filled[revealed], xt[revealed])


def test_ancestral_step_reveal_rate_and_tokens() -> None:
    xt = _all_masked(4, 20_000)
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0])
    log_probs = subs_log_probs(probs.log().expand(4, 20_000, VOCAB_SIZE), xt, MASK_ID)
    unmask_prob = torch.tensor([0.0, 0.25, 0.5, 1.0])
    generator = torch.Generator().manual_seed(0)

    xs = ancestral_step(log_probs, xt, unmask_prob, MASK_ID, generator=generator)

    revealed = xs != MASK_ID
    # Binomial standard error of the rate is below 0.0036 per row.
    torch.testing.assert_close(
        revealed.float().mean(-1), unmask_prob, rtol=0, atol=0.02
    )
    # Revealed tokens follow the predicted distribution (over 35000 draws).
    torch.testing.assert_close(
        _token_frequencies(xs[revealed]), probs, rtol=0, atol=0.02
    )


@pytest.mark.parametrize(
    ("num_positions", "num_steps", "expected"),
    [(10, 4, [2, 3, 2, 3]), (6, 6, [1] * 6), (3, 5, [1, 1, 1]), (5, 1, [5])],
)
def test_reveal_counts(num_positions: int, num_steps: int, expected: list[int]) -> None:
    assert reveal_counts(num_positions, num_steps) == expected


def test_confidence_unmask_step_reveals_most_confident_positions() -> None:
    # Position confidence (max probability) increases with the position index.
    xt = torch.tensor([[MASK_ID, MASK_ID, 3, MASK_ID, MASK_ID]])
    max_probs = torch.tensor([0.4, 0.5, 0.6, 0.7, 0.8])
    probs = torch.zeros(1, 5, VOCAB_SIZE)
    probs[..., 0] = max_probs
    probs[..., 1] = 1 - max_probs
    log_probs = subs_log_probs(probs.log(), xt, MASK_ID)

    xs = confidence_unmask_step(log_probs, xt, 2, MASK_ID)

    # The two most confident masked positions (3, 4) are revealed; position 2
    # is already revealed and is left as it is.
    assert xs[0, 2].item() == 3
    assert (xs[0, :2] == MASK_ID).all()
    assert (xs[0, 3:] != MASK_ID).all()


def test_confidence_unmask_step_samples_tokens() -> None:
    probs = torch.tensor([0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    xt = _all_masked(20_000, 2)
    log_probs = subs_log_probs(probs.log().expand(20_000, 2, VOCAB_SIZE), xt, MASK_ID)
    generator = torch.Generator().manual_seed(0)

    xs = confidence_unmask_step(log_probs, xt, 1, MASK_ID, generator=generator)

    revealed = xs != MASK_ID
    assert (revealed.sum(-1) == 1).all()
    # The token is drawn from the distribution, not its argmax; standard error
    # of the frequency is below 0.0035.
    torch.testing.assert_close(
        _token_frequencies(xs[revealed]), probs, rtol=0, atol=0.02
    )


def test_the_margin_rule_reveals_the_largest_gaps_between_the_two_best_tokens() -> None:
    # Position 0: 0.45 against 0.25 at most: margin 0.20.
    # Position 1: two tokens tie at 0.5: largest probability 0.5, margin 0.
    # Position 3: 0.4 against 0.3: margin 0.1.
    # The largest probability ranks 1 above 0 (0.5 > 0.45); the margin ranks
    # 0 first, then 3, then 1.
    xt = torch.tensor([[MASK_ID, MASK_ID, 3, MASK_ID]])
    probs = torch.zeros(1, 4, VOCAB_SIZE)
    probs[0, 0, :5] = torch.tensor([0.45, 0.10, 0.10, 0.10, 0.25])
    probs[0, 1, :2] = 0.5
    probs[0, 2, 3] = 1.0
    probs[0, 3, :3] = torch.tensor([0.4, 0.3, 0.3])
    log_probs = subs_log_probs(probs.log(), xt, MASK_ID)

    by_probability = confidence_unmask_step(log_probs, xt, 1, MASK_ID)
    by_margin = confidence_unmask_step(log_probs, xt, 1, MASK_ID, confidence="margin")
    two_by_margin = confidence_unmask_step(
        log_probs, xt, 2, MASK_ID, confidence="margin"
    )

    assert (by_probability != MASK_ID).tolist() == [[False, True, True, False]]
    assert (by_margin != MASK_ID).tolist() == [[True, False, True, False]]
    assert (two_by_margin != MASK_ID).tolist() == [[True, False, True, True]]


def test_the_margin_rule_draws_the_same_tokens_as_the_probability_rule() -> None:
    # The rule chooses positions only: with every position revealed the two
    # rules give the same tokens from the same generator.
    xt = _all_masked(4, 6)
    log_probs = subs_log_probs(_random_logits((4, 6)), xt, MASK_ID)
    first = confidence_unmask_step(
        log_probs, xt, 6, MASK_ID, generator=torch.Generator().manual_seed(3)
    )
    second = confidence_unmask_step(
        log_probs,
        xt,
        6,
        MASK_ID,
        generator=torch.Generator().manual_seed(3),
        confidence="margin",
    )
    assert torch.equal(first, second)


def test_an_unknown_confidence_rule_is_refused() -> None:
    xt = _all_masked(1, 3)
    log_probs = subs_log_probs(_random_logits((1, 3)), xt, MASK_ID)
    with pytest.raises(ValueError, match="confidence"):
        confidence_unmask_step(log_probs, xt, 1, MASK_ID, confidence="entropy")  # ty: ignore[invalid-argument-type]  # a wrong value on purpose
