"""The entropy-bounded acceptance and the steps of DiffusionGemma's
generation that come with it: the temperature schedule, the entropy of
the processed logits and the stability and confidence stopping rule.

Each acceptance case is worked out by hand from the rule: order the
positions by increasing entropy and accept the first ``k`` of them for the
largest ``k`` with ``sum(first k) - max(first k) <= bound``. The entropies
are given as exact binary fractions, so that the sums are exact in both
float32 and float64 and the comparison with the bound is decided by the
rule, not by rounding.
"""

import math
from typing import cast

import pytest
import torch
from torch import Tensor
from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
    EntropyBoundSampler,
    EntropyBoundSamplerConfig,
    LinearTemperatureScheduleLogitsProcessor,
    StableAndConfidentStoppingCriteria,
)

from dlmkit.functional import entropy_bound_accept
from dlmkit.functional._entropy_bound import (
    linear_temperature,
    stable_and_confident,
    token_entropy,
)

FLOATS = [torch.float32, torch.float64]


def _accept(values: list[list[float]], bound: float, dtype: torch.dtype) -> Tensor:
    return entropy_bound_accept(torch.tensor(values, dtype=dtype), bound)


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_the_lowest_entropies_are_accepted_up_to_the_bound(dtype: torch.dtype) -> None:
    # Ordered: 0.125 (pos 3), 0.25 (pos 0), 0.5 (pos 2), 1.0 (pos 1). The
    # sums without the largest: 0, 0.125, 0.375, 0.875. With bound 0.375 the
    # first three are accepted (equality accepts).
    accepted = _accept([[0.25, 1.0, 0.5, 0.125]], 0.375, dtype)
    assert accepted.dtype == torch.bool
    assert accepted.tolist() == [[True, False, True, True]]


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_the_comparison_with_the_bound_is_inclusive(dtype: torch.dtype) -> None:
    at = _accept([[0.25, 0.25, 0.25]], 0.5, dtype)
    below = _accept([[0.25, 0.25, 0.25]], 0.4375, dtype)
    # Sums without the largest: 0, 0.25, 0.5.
    assert at.tolist() == [[True, True, True]]
    assert below.tolist() == [[True, True, False]]


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_the_lowest_entropy_is_always_accepted(dtype: torch.dtype) -> None:
    # The first ordered position has nothing before it (0 <= bound), however
    # large its entropy and however small the bound.
    accepted = _accept([[9.0, 8.0, 10.0]], 1e-6, dtype)
    assert accepted.tolist() == [[False, True, False]]


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_zero_entropies_are_all_accepted(dtype: torch.dtype) -> None:
    accepted = _accept([[0.0, 0.0, 0.0, 2.0]], 1e-6, dtype)
    # The largest one is accepted too: the sum before it is 0.
    assert accepted.tolist() == [[True, True, True, True]]


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_each_row_is_accepted_on_its_own(dtype: torch.dtype) -> None:
    # Row 0 ordered 0.25, 0.5, 0.75: sums 0, 0.25, 0.75. Row 1 ordered
    # 0.0625, 0.0625, 4.0: sums 0, 0.0625, 0.125.
    accepted = _accept([[0.5, 0.25, 0.75], [0.0625, 0.0625, 4.0]], 0.25, dtype)
    assert accepted.tolist() == [[True, True, False], [True, True, True]]


def test_the_rule_is_the_publishers_on_random_entropies() -> None:
    # transformers' acceptance takes logits and computes their entropy;
    # give both the same entropies through the same logits.
    generator = torch.Generator().manual_seed(0)
    logits = 3.0 * torch.randn(4, 37, 11, generator=generator)
    current = cast(torch.LongTensor, torch.zeros(4, 37, dtype=torch.long))
    denoised = cast(torch.LongTensor, torch.ones(4, 37, dtype=torch.long))
    for bound in (0.05, 0.1, 1.0, 5.0):
        sampler = EntropyBoundSampler(
            EntropyBoundSamplerConfig(entropy_bound=bound),
            canvas_length=37,
            vocab_size=11,
            max_denoising_steps=1,
        )
        accepted = sampler.accept_canvas(current, denoised, logits, cur_step=1)
        ours = entropy_bound_accept(token_entropy(logits), bound)
        assert torch.equal(ours, accepted.bool()), bound


def test_ties_are_ordered_as_the_publishers_unstable_sort() -> None:
    """Exactly tied entropies (identical logits at every position), of which
    the bound accepts two: which two is decided by ``torch.sort`` without a
    stable order, as transformers' routine sorts, not by the position (the
    paper's rule). Which positions that sort puts first is not specified, so
    the test asserts only agreement with the routine and with the same
    sort."""
    length, vocab = 40, 5
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]).expand(1, length, vocab)
    entropy = token_entropy(logits)
    assert bool((entropy == entropy[0, 0]).all())
    bound = float(entropy[0, 0]) * 1.5  # two of them: 0 and one entropy
    accepted = entropy_bound_accept(entropy, bound)
    assert int(accepted.sum()) == 2
    sampler = EntropyBoundSampler(
        EntropyBoundSamplerConfig(entropy_bound=bound),
        canvas_length=length,
        vocab_size=vocab,
        max_denoising_steps=1,
    )
    current = torch.zeros(1, length, dtype=torch.long)
    sampler.accept_canvas(
        cast(torch.LongTensor, current),
        cast(torch.LongTensor, current + 1),
        logits,
        cur_step=1,
    )
    assert torch.equal(accepted, cast(Tensor, sampler.accepted_token_mask))
    order = torch.sort(entropy, dim=-1, stable=False).indices[0, :2]
    assert sorted(accepted[0].nonzero()[:, 0].tolist()) == sorted(order.tolist())
    # Observed on the CPU with the pinned torch: the sort puts positions
    # other than the first two first, so here the routine's rule and the
    # paper's give different outputs. Not asserted: another version or
    # device may order the ties otherwise.


def test_the_acceptance_refuses_bad_arguments() -> None:
    entropy = torch.zeros(2, 3)
    with pytest.raises(ValueError, match=r"\[B, L\]"):
        entropy_bound_accept(torch.zeros(3), 0.1)
    with pytest.raises(TypeError, match="floating"):
        entropy_bound_accept(torch.zeros(2, 3, dtype=torch.long), 0.1)
    for bound in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="bound"):
            entropy_bound_accept(entropy, bound)
    with pytest.raises(TypeError, match="bound"):
        entropy_bound_accept(entropy, True)


# -- the temperature schedule ---------------------------------------------


@pytest.mark.parametrize("steps", [1, 7, 48])
def test_the_temperature_is_the_publishers_bit_for_bit(steps: int) -> None:
    processor = LinearTemperatureScheduleLogitsProcessor(0.4, 0.8, steps)
    logits = torch.randn(2, 3, 11, generator=torch.Generator().manual_seed(1))
    for step in range(steps, 0, -1):
        temperature = linear_temperature(step, steps, 0.4, 0.8, logits.device)
        expected = processor(
            cast(torch.LongTensor, torch.zeros(2, 1, dtype=torch.long)),
            logits,
            # transformers' routine passes the step as an int32 tensor.
            cur_step=torch.tensor(step, dtype=torch.int32),  # ty: ignore[invalid-argument-type] - annotated int there
        )
        assert torch.equal(logits / temperature, expected), step


def test_the_temperature_runs_from_t_max_down_to_above_t_min() -> None:
    first = linear_temperature(48, 48, 0.4, 0.8, torch.device("cpu"))
    last = linear_temperature(1, 48, 0.4, 0.8, torch.device("cpu"))
    assert first.dtype == torch.float32
    # float32 rounding of 0.4 + 0.4 * (n / 48).
    tolerance = 4 * torch.finfo(torch.float32).eps
    assert abs(float(first) - 0.8) <= tolerance
    assert abs(float(last) - (0.4 + 0.4 / 48)) <= tolerance


# -- the entropy and the stopping rule ------------------------------------


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_the_entropy_of_uniform_and_point_masses(dtype: torch.dtype) -> None:
    vocab = 8
    uniform = torch.zeros(1, 1, vocab, dtype=dtype)
    point = torch.full((1, 1, vocab), -math.inf, dtype=dtype)
    point[..., 3] = 0.0
    entropy = token_entropy(torch.cat([uniform, point], dim=1))
    eps = torch.finfo(dtype).eps
    assert abs(float(entropy[0, 0]) - math.log(vocab)) <= 8 * eps * math.log(vocab)
    assert float(entropy[0, 1]) == 0.0


def test_the_entropy_is_torchs_categorical() -> None:
    logits = torch.randn(3, 5, 13, generator=torch.Generator().manual_seed(2))
    expected = torch.distributions.Categorical(logits=logits).entropy()
    assert torch.equal(token_entropy(logits), expected)


def test_a_row_stops_once_stable_and_confident() -> None:
    argmax = torch.tensor([[1, 2], [3, 4]])
    entropy = torch.tensor([[0.001, 0.003], [0.5, 0.5]])
    # The first step has no history: nothing is stable.
    stop, history = stable_and_confident(argmax, entropy, None, 1, 0.005)
    assert stop.tolist() == [False, False]
    stop, history = stable_and_confident(argmax, entropy, history, 1, 0.005)
    # Row 0: stable, mean 0.002 < 0.005; row 1: stable, not confident.
    assert stop.tolist() == [True, False]


def test_the_confidence_comparison_is_strict() -> None:
    argmax = torch.tensor([[1, 2]])
    entropy = torch.tensor([[0.25, 0.25]])
    _, history = stable_and_confident(argmax, entropy, None, 1, 0.25)
    stop, _ = stable_and_confident(argmax, entropy, history, 1, 0.25)
    assert stop.tolist() == [False]
    stop, _ = stable_and_confident(argmax, entropy, history, 1, 0.25 + 2**-20)
    assert stop.tolist() == [True]


def test_stability_needs_every_remembered_step_equal() -> None:
    a = torch.tensor([[1, 2]])
    b = torch.tensor([[1, 5]])
    low = torch.zeros(1, 2)
    history = None
    stops = []
    for argmax in (a, a, b, b, b):
        stop, history = stable_and_confident(argmax, low, history, 2, 0.5)
        stops.append(bool(stop[0]))
    # Two remembered steps: stable from the third equal step on.
    assert stops == [False, False, False, False, True]


def test_a_stability_threshold_of_0_reads_only_the_confidence() -> None:
    argmax = torch.tensor([[1, 2]])
    stop, history = stable_and_confident(argmax, torch.zeros(1, 2), None, 0, 0.5)
    assert stop.tolist() == [True]
    assert history is None


def test_the_stopping_rule_is_the_publishers_over_steps() -> None:
    generator = torch.Generator().manual_seed(3)
    for threshold in (0, 1, 3):
        criteria = StableAndConfidentStoppingCriteria(threshold, 2.0)
        history = None
        for step in range(8):
            argmax = torch.randint(0, 2, (4, 3), generator=generator)
            logits = 4.0 * torch.randn(4, 3, 6, generator=generator)
            expected = criteria(cast(torch.LongTensor, argmax), logits)
            stop, history = stable_and_confident(
                argmax, token_entropy(logits), history, threshold, 2.0
            )
            assert torch.equal(stop, expected), (threshold, step)
