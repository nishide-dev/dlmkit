"""Tests for the masked (absorbing-state) diffusion process."""

import pytest
import torch

from dlmkit.functional.masked import mask_tokens
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

VOCAB_SIZE = 8
MASK_ID = VOCAB_SIZE - 1
# MaskedDiffusion.corrupt with seed 0, recorded before the discrete diffusion
# family was added (see the test).
PINNED_CORRUPT = [[0, 7, 2, 3, 4, 5], [7, 7, 7, 7, 7, 7]]


def _tokens(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, MASK_ID, shape, generator=generator)


def test_corrupt_marginal_matches_schedule() -> None:
    schedule = LogLinearInterpolatingSchedule()
    process = MaskedDiffusion(schedule=schedule, mask_token_id=MASK_ID)
    t = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9])
    x0 = _tokens((5, 20_000))

    out = process.corrupt(x0, t, generator=torch.Generator().manual_seed(0))

    masked_fraction = (out.state.x == MASK_ID).float().mean(dim=-1)
    # Standard error is at most 0.0035; the tolerance is about 6 of them.
    torch.testing.assert_close(
        masked_fraction, 1 - schedule.alpha(t), atol=0.02, rtol=0
    )
    unmasked = out.state.x != MASK_ID
    assert torch.equal(out.state.x[unmasked], x0[unmasked])
    assert torch.equal(out.state.t, t)


def test_corrupt_limits() -> None:
    process = MaskedDiffusion(
        schedule=LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id=MASK_ID
    )
    x0 = _tokens((4, 1000))
    generator = torch.Generator().manual_seed(0)

    at_data = process.corrupt(x0, torch.zeros(4), generator=generator).state.x
    at_noise = process.corrupt(x0, torch.ones(4), generator=generator).state.x

    assert torch.equal(at_data, x0)
    # alpha(1) = eps: all but about eps of the tokens are masked.
    assert (at_noise == MASK_ID).float().mean() > 0.99


def test_corrupt_at_t1_matches_prior_without_eps() -> None:
    process = MaskedDiffusion(
        schedule=LogLinearInterpolatingSchedule(eps=0.0), mask_token_id=MASK_ID
    )
    x0 = _tokens((3, 50))

    at_noise = process.corrupt(x0, torch.ones(3)).state.x

    prior = process.sample_prior((3, 50), device=torch.device("cpu"))
    assert torch.equal(at_noise, prior)


def test_corrupt_respects_attention_mask() -> None:
    process = MaskedDiffusion(
        schedule=LogLinearInterpolatingSchedule(eps=0.0), mask_token_id=MASK_ID
    )
    x0 = _tokens((2, 6))
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()

    out = process.corrupt(x0, torch.ones(2), attention_mask=attention_mask)

    # At t = 1 with eps = 0 every valid position is masked...
    assert (out.state.x[attention_mask] == MASK_ID).all()
    # ...and invalid positions are never changed.
    assert torch.equal(out.state.x[~attention_mask], x0[~attention_mask])
    assert out.state.attention_mask is attention_mask


def test_corrupt_is_reproducible_with_generator() -> None:
    process = MaskedDiffusion(
        schedule=LogLinearInterpolatingSchedule(), mask_token_id=MASK_ID
    )
    x0 = _tokens((2, 64))
    t = torch.full((2,), 0.5)

    first = process.corrupt(x0, t, generator=torch.Generator().manual_seed(1))
    second = process.corrupt(x0, t, generator=torch.Generator().manual_seed(1))

    assert torch.equal(first.state.x, second.state.x)


def test_sample_prior_is_all_mask() -> None:
    process = MaskedDiffusion(
        schedule=LogLinearInterpolatingSchedule(), mask_token_id=MASK_ID
    )

    prior = process.sample_prior((2, 5), device=torch.device("cpu"))

    assert prior.shape == (2, 5)
    assert prior.dtype == torch.long
    assert (prior == MASK_ID).all()
    assert process.mask_token_id == MASK_ID
    assert isinstance(process.schedule, LogLinearInterpolatingSchedule)


@pytest.mark.parametrize("dtype", [torch.long, torch.int32, torch.uint8, torch.float32])
def test_corrupt_rejects_attention_mask_that_is_not_bool(dtype: torch.dtype) -> None:
    process = MaskedDiffusion(
        schedule=LogLinearInterpolatingSchedule(), mask_token_id=MASK_ID
    )
    attention_mask = torch.ones(2, 6, dtype=dtype)

    with pytest.raises(
        TypeError, match=rf"attention_mask must be torch.bool, got {dtype}"
    ):
        process.corrupt(
            _tokens((2, 6)), torch.full((2,), 0.5), attention_mask=attention_mask
        )


def test_corrupt_with_bool_attention_mask_draws_as_without_it() -> None:
    # The check consumes no random numbers: valid positions get the same draws
    # as without a mask, and padding keeps x0.
    process = MaskedDiffusion(
        schedule=LogLinearInterpolatingSchedule(), mask_token_id=MASK_ID
    )
    x0, t = _tokens((2, 6)), torch.tensor([0.4, 0.8])
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]).bool()

    masked = process.corrupt(
        x0, t, attention_mask=attention_mask, generator=torch.Generator().manual_seed(3)
    ).state.x
    unmasked = process.corrupt(
        x0, t, generator=torch.Generator().manual_seed(3)
    ).state.x

    assert torch.equal(masked, torch.where(attention_mask, unmasked, x0))


def test_rejected_attention_mask_draws_no_random_number() -> None:
    # The mask is checked before any draw: the generator's state is untouched.
    process = MaskedDiffusion(
        schedule=LogLinearInterpolatingSchedule(), mask_token_id=MASK_ID
    )
    attention_mask = torch.ones(2, 6).long()
    generator = torch.Generator().manual_seed(5)

    with pytest.raises(TypeError, match="attention_mask"):
        process.corrupt(
            _tokens((2, 6)),
            torch.full((2,), 0.5),
            attention_mask=attention_mask,
            generator=generator,
        )

    expected = torch.rand(8, generator=torch.Generator().manual_seed(5))
    assert torch.equal(torch.rand(8, generator=generator), expected)


# --- prior_log_probs --------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mask_token_id", [0, 3, MASK_ID])
def test_prior_log_probs_is_the_point_mass_on_the_mask(
    dtype: torch.dtype, mask_token_id: int
) -> None:
    # The mask need not be the last id; the vocabulary includes it.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), mask_token_id)

    log_pi = process.prior_log_probs(
        VOCAB_SIZE, dtype=dtype, device=torch.device("cpu")
    )

    assert log_pi.shape == (VOCAB_SIZE,)
    assert log_pi.dtype == dtype
    assert log_pi[mask_token_id].item() == 0.0
    others = torch.ones(VOCAB_SIZE, dtype=torch.bool)
    others[mask_token_id] = False
    assert bool(torch.isneginf(log_pi[others]).all())


def test_prior_log_probs_follows_the_device() -> None:
    # The meta device stands in for an accelerator.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)

    log_pi = process.prior_log_probs(
        VOCAB_SIZE, dtype=torch.float32, device=torch.device("meta")
    )

    assert log_pi.device.type == "meta"


class _Index:
    """An integer-like value, as a NumPy integer is (NumPy is not a dependency)."""

    def __index__(self) -> int:
        return VOCAB_SIZE


@pytest.mark.parametrize(
    "vocab_size", [_Index(), torch.tensor(VOCAB_SIZE)], ids=["index", "tensor"]
)
def test_prior_log_probs_reads_vocab_size_with_index(vocab_size: object) -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)

    log_pi = process.prior_log_probs(
        vocab_size,  # ty: ignore[invalid-argument-type]  # integer-like on purpose
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    assert log_pi.shape == (VOCAB_SIZE,)


@pytest.mark.parametrize(
    "vocab_size", [True, 8.0, "8", None, torch.tensor(True)], ids=repr
)
def test_prior_log_probs_rejects_vocab_size_that_is_not_an_integer(
    vocab_size: object,
) -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)

    with pytest.raises(TypeError, match="vocab_size must be an integer"):
        process.prior_log_probs(
            vocab_size,  # ty: ignore[invalid-argument-type]  # wrong type on purpose
            dtype=torch.float32,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize(
    ("vocab_size", "dtype", "message"),
    [
        (1, torch.float32, "vocab_size must be at least 2, got 1"),
        (0, torch.float32, "vocab_size must be at least 2, got 0"),
        (
            MASK_ID,
            torch.float32,
            f"mask_token_id {MASK_ID} is outside \\[0, {MASK_ID}\\)",
        ),
        (VOCAB_SIZE, torch.bfloat16, "dtype must be torch.float32 or torch.float64"),
        (VOCAB_SIZE, torch.float16, "dtype must be torch.float32 or torch.float64"),
        (VOCAB_SIZE, torch.long, "dtype must be torch.float32 or torch.float64"),
    ],
)
def test_prior_log_probs_rejects_values(
    vocab_size: int, dtype: torch.dtype, message: str
) -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)

    with pytest.raises(ValueError, match=message):
        process.prior_log_probs(vocab_size, dtype=dtype, device=torch.device("cpu"))


def test_prior_log_probs_is_not_state() -> None:
    # Neither a buffer nor a parameter: the state dict stays empty, so
    # checkpoints of earlier versions load strictly.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)
    process.prior_log_probs(VOCAB_SIZE, dtype=torch.float32, device=torch.device("cpu"))

    assert list(process.state_dict()) == []
    assert list(process.buffers()) == []
    assert list(process.parameters()) == []


def test_prior_log_probs_consumes_no_random_number() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)
    state = torch.random.get_rng_state()

    process.prior_log_probs(VOCAB_SIZE, dtype=torch.float32, device=torch.device("cpu"))

    assert torch.equal(torch.random.get_rng_state(), state)


# --- corrupt and sample_prior are unchanged by the discrete diffusion family -------


def _corrupt_0_1(
    process: MaskedDiffusion,
    x0: torch.Tensor,
    t: torch.Tensor,
    attention_mask: torch.Tensor | None,
    generator: torch.Generator,
) -> torch.Tensor:
    """The body of ``MaskedDiffusion.corrupt`` in dlmkit 0.1.x."""
    xt = mask_tokens(
        x0, process.schedule.alpha(t), process.mask_token_id, generator=generator
    )
    if attention_mask is not None:
        xt = torch.where(attention_mask, xt, x0)
    return xt


@pytest.mark.parametrize("eps", [1e-3, 0.0])
@pytest.mark.parametrize("with_mask", [False, True], ids=["no-mask", "attention-mask"])
def test_corrupt_is_bit_identical_to_0_1(eps: float, with_mask: bool) -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=eps), MASK_ID)
    x0 = _tokens((16, 64))
    t = torch.rand(16, generator=torch.Generator().manual_seed(2))
    t[:3] = torch.tensor([0.0, 1.0, 1e-3])
    attention_mask = (
        torch.rand(16, 64, generator=torch.Generator().manual_seed(3)) < 0.8
        if with_mask
        else None
    )
    new_generator = torch.Generator().manual_seed(4)
    old_generator = torch.Generator().manual_seed(4)

    new = process.corrupt(
        x0, t, attention_mask=attention_mask, generator=new_generator
    ).state.x
    old = _corrupt_0_1(process, x0, t, attention_mask, old_generator)

    assert torch.equal(new, old)
    # The same random numbers were consumed.
    assert torch.equal(
        torch.rand(4, generator=new_generator), torch.rand(4, generator=old_generator)
    )


def test_corrupt_output_is_pinned() -> None:
    # Values recorded with dlmkit 0.1.2, so that a change of the drawing order
    # (not only of the code above) is caught.
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)
    x0 = torch.arange(12).reshape(2, 6) % MASK_ID
    t = torch.tensor([0.3, 0.8])

    xt = process.corrupt(x0, t, generator=torch.Generator().manual_seed(0)).state.x

    assert xt.tolist() == PINNED_CORRUPT


def test_sample_prior_is_unchanged_and_draws_nothing() -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK_ID)
    generator = torch.Generator().manual_seed(5)

    prior = process.sample_prior(
        (4, 8), device=torch.device("cpu"), generator=generator
    )

    assert torch.equal(prior, torch.full((4, 8), MASK_ID))
    assert torch.equal(
        torch.rand(3, generator=generator),
        torch.rand(3, generator=torch.Generator().manual_seed(5)),
    )
