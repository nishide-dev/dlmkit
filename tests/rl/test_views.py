"""The views of a response and the log-probability estimate over them."""

import math
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import dream_method, llada_method, mdlm_method, sedd_method
from dlmkit.models._network import DiffusionModelOutput
from dlmkit.processes import MaskedDiffusion
from dlmkit.rl import (
    MaskedView,
    coupled_views,
    full_mask_views,
    response_log_probs,
)
from tests.support.published_layouts import tiny_model

VOCAB, MASK = 64, 63


def _batch(rows: int = 2, prompt: int = 4, response: int = 6) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(3, 60, (rows, prompt + response), generator=generator)
    target = torch.zeros_like(ids, dtype=torch.bool)
    target[:, prompt:] = True
    return ids, target


def _process() -> MaskedDiffusion:
    return cast(MaskedDiffusion, llada_method(mask_token_id=MASK).process)


class _Table(nn.Module):
    """Logits per position that depend on neither the tokens nor the time."""

    def __init__(self, length: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(1)
        self.logits = nn.Parameter(torch.randn(length, VOCAB, generator=generator))
        self.calls = 0

    def forward(self, input_ids: Tensor, **_: Any) -> DiffusionModelOutput:
        self.calls += 1
        return DiffusionModelOutput(logits=self.logits.expand(len(input_ids), -1, -1))


def _token_log_probs(logits: Tensor, ids: Tensor) -> Tensor:
    return logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)


# --- the view of d1 and wd1 --------------------------------------------------


def test_the_whole_response_is_masked_and_the_prompt_is_kept() -> None:
    ids, target = _batch()

    (view,) = full_mask_views(ids, target, _process())

    assert torch.equal(view.state.x, ids.masked_fill(target, MASK))
    assert torch.equal(view.weight, target.float())
    assert view.state.t.tolist() == [1.0, 1.0]
    assert view.state.attention_mask is None


def test_prompt_tokens_are_masked_at_the_given_rate() -> None:
    ids, target = _batch(rows=2000)
    p = 0.15

    (view,) = full_mask_views(
        ids,
        target,
        _process(),
        prompt_mask_prob=p,
        generator=torch.Generator().manual_seed(3),
    )

    hidden = view.state.x == MASK
    assert hidden[target].all()
    prompt = hidden[~target].double()
    # Five standard deviations of the mean of independent draws.
    assert abs(prompt.mean() - p) < 5 * math.sqrt(p * (1 - p) / prompt.numel())
    # A masked prompt token is not scored.
    assert torch.equal(view.weight, target.float())


def test_padding_is_neither_masked_nor_scored() -> None:
    ids, target = _batch()
    valid = torch.ones_like(target)
    valid[0, :2] = False
    valid[1, -1] = False
    for views in (
        full_mask_views(
            ids, target, _process(), prompt_mask_prob=1.0, attention_mask=valid
        ),
        coupled_views(ids, target, _process(), attention_mask=valid),
    ):
        for view in views:
            assert torch.equal(view.state.x[~valid], ids[~valid])
            assert (view.weight[~valid] == 0).all()
            assert view.state.attention_mask is valid


@pytest.mark.parametrize("draw", [full_mask_views, coupled_views])
def test_the_generator_fixes_the_views(draw: Any) -> None:
    ids, target = _batch(rows=8)
    options = {"prompt_mask_prob": 0.5} if draw is full_mask_views else {}

    def views(seed: int) -> tuple[MaskedView, ...]:
        generator = torch.Generator().manual_seed(seed)
        return draw(ids, target, _process(), generator=generator, **options)

    state = torch.get_rng_state()
    first, again, other = views(1), views(1), views(2)

    assert torch.equal(torch.get_rng_state(), state)
    for a, b in zip(first, again, strict=True):
        assert torch.equal(a.state.x, b.state.x)
        assert torch.equal(a.weight, b.weight)
    assert not torch.equal(first[-1].state.x, other[-1].state.x)


# --- the views of coupled-GRPO -----------------------------------------------


def test_the_pair_masks_each_response_token_once() -> None:
    ids, target = _batch(rows=8)

    full, first, second = coupled_views(
        ids, target, _process(), generator=torch.Generator().manual_seed(0)
    )

    hidden = [view.state.x == MASK for view in (full, first, second)]
    assert torch.equal(hidden[0], target)
    assert torch.equal(hidden[1] ^ hidden[2], target)
    assert not (hidden[1] & hidden[2]).any()
    # The time is the masked fraction for this schedule, the ratio of the
    # batch; the weights are 1/2, 1/(2r) and 1/(2(1 - r)).
    ratio = first.state.t[0]
    assert 0.2 <= ratio <= 0.8
    for view, mask, share in zip(
        (full, first, second),
        hidden,
        (torch.tensor(1.0), ratio, 1 - ratio),
        strict=True,
    ):
        torch.testing.assert_close(view.state.t, share.expand(8))
        torch.testing.assert_close(view.weight, mask / (2 * share))


def test_the_ratio_of_the_pair_is_uniform_and_is_the_masking_rate() -> None:
    ids, target = _batch(rows=4)
    generator = torch.Generator().manual_seed(5)
    draws = 1000
    ratios, excess = [], []
    for _ in range(draws):
        _, first, _ = coupled_views(
            ids, target, _process(), mask_ratio_range=(0.1, 0.5), generator=generator
        )
        ratio = first.state.t[0].item()
        ratios.append(ratio)
        excess.append((first.state.x == MASK)[target].double().mean().item() - ratio)
    ratio = torch.tensor(ratios, dtype=torch.float64)

    assert ratio.min() >= 0.1
    assert ratio.max() <= 0.5
    # Uniform on [0.1, 0.5]: mean 0.3, standard deviation 0.4 / sqrt(12).
    assert abs(ratio.mean() - 0.3) < 5 * 0.4 / math.sqrt(12 * draws)
    # Given its ratio, each token is masked independently with that
    # probability: a variance of at most 1/4 per token.
    bound = 5 * math.sqrt(0.25 / (draws * int(target.sum())))
    assert abs(sum(excess) / draws) < bound


def test_the_pair_is_unbiased_for_a_network_that_ignores_the_context() -> None:
    # Each token is masked in the first view with probability r and counts
    # there 1/r; else it counts 1/(1 - r) in the second: in expectation twice
    # its log-probability, which with the first view's gives 3/2 of it.
    ids, target = _batch(rows=4000)
    model = _Table(ids.shape[1])
    ids = ids[:1].expand(4000, -1)
    bound = llada_method(mask_token_id=MASK).bind(model)

    with torch.no_grad():
        values = response_log_probs(
            bound,
            ids,
            coupled_views(
                ids,
                target,
                _process(),
                mask_ratio_range=(0.3, 0.3),
                generator=torch.Generator().manual_seed(9),
            ),
        ).double()

    exact = 1.5 * _token_log_probs(model.logits.detach(), ids[0]) * target[0]
    # The factor of a token is 1/(2r) or 1/(2(1 - r)), so its standard
    # deviation is sqrt(r(1 - r)) (1/(2r) - 1/(2(1 - r))).
    spread = math.sqrt(0.21) * (1 / 0.6 - 1 / 1.4)
    error = (values.mean(0) - exact).abs()
    assert (error <= 5 * spread * exact.abs() / 1.5 / math.sqrt(4000)).all()


# --- the estimate ------------------------------------------------------------


@pytest.mark.parametrize("family", ["llada", "dream"])
def test_the_estimate_is_the_weighted_sum_over_the_views(family: str) -> None:
    model = tiny_model(family)
    method = (llada_method if family == "llada" else dream_method)(mask_token_id=MASK)
    ids, target = _batch()
    views = coupled_views(
        ids, target, _process(), generator=torch.Generator().manual_seed(0)
    )

    values = response_log_probs(method.bind(model), ids, views)

    expected = torch.zeros(ids.shape)
    with torch.no_grad():
        for view in views:
            logits = model(input_ids=view.state.x).logits
            expected += view.weight * _token_log_probs(logits.float(), ids)
    assert values.dtype == torch.float32
    torch.testing.assert_close(values.detach(), expected)
    assert (values[~target] == 0).all()
    assert (values[target] < 0).all()


def test_the_gradient_is_that_of_the_written_out_loss() -> None:
    model = tiny_model("llada")
    ids, target = _batch()
    (view,) = full_mask_views(ids, target, _process())
    parameters = list(model.parameters())

    values = response_log_probs(
        llada_method(mask_token_id=MASK).bind(model), ids, (view,)
    )
    gradients = torch.autograd.grad(values.sum(), parameters)

    logits = model(input_ids=view.state.x).logits
    direct = -torch.nn.functional.cross_entropy(
        logits[target], ids[target], reduction="sum"
    )
    for gradient, expected in zip(
        gradients, torch.autograd.grad(direct, parameters), strict=True
    ):
        torch.testing.assert_close(gradient, expected)
    assert any(gradient.abs().max() > 0 for gradient in gradients)


def test_no_gradient_and_no_change_of_mode() -> None:
    model = _Table(10).train()
    ids, target = _batch()
    bound = llada_method(mask_token_id=MASK).bind(model)
    views = coupled_views(ids, target, _process())

    with torch.no_grad():
        values = response_log_probs(bound, ids, views)

    assert not values.requires_grad
    assert model.training
    assert model.calls == 3


def test_a_mask_token_that_the_sampler_left_is_scored_once_in_the_pair() -> None:
    ids, target = _batch()
    ids[0, 5] = MASK
    model = _Table(ids.shape[1])
    bound = llada_method(mask_token_id=MASK).bind(model)
    views = coupled_views(
        ids,
        target,
        _process(),
        mask_ratio_range=(0.5, 0.5),
        generator=torch.Generator().manual_seed(0),
    )

    values = response_log_probs(bound, ids, views)

    # Weights 1/2 and, at r = 1/2, 1 from exactly one view of the pair.
    exact = _token_log_probs(model.logits, ids[0])[5]
    torch.testing.assert_close(values[0, 5], 1.5 * exact)


def test_an_infinite_value_that_is_not_scored_gives_no_nan() -> None:
    # MDLM's parameterization puts all probability on the token shown, so
    # that a prompt token that is masked has a finite value and the mask
    # token none; a prompt that holds the mask token is at -inf.
    ids, target = _batch()
    ids[0, 0] = MASK
    model = _Table(ids.shape[1])
    bound = mdlm_method(mask_token_id=MASK).bind(model)
    (view,) = full_mask_views(ids, target, _process())
    log_probs = bound.predict(view.state).log_probs
    assert log_probs is not None
    assert log_probs[0, 0, MASK] == -torch.inf

    values = response_log_probs(bound, ids, (view,))
    values.sum().backward()

    assert values.isfinite().all()
    assert model.logits.grad is not None
    assert model.logits.grad.isfinite().all()


# --- what is refused ---------------------------------------------------------


def test_malformed_arguments_are_refused() -> None:
    ids, target = _batch()
    process = _process()
    for draw in (full_mask_views, coupled_views):
        with pytest.raises(TypeError, match="target_mask"):
            draw(ids, target.long(), process)
        with pytest.raises(ValueError, match="target_mask"):
            draw(ids, target[:, 1:], process)
        with pytest.raises(TypeError, match="attention_mask"):
            draw(ids, target, process, attention_mask=target.long())
        for malformed in (target[:1], target[0], target[:, :1], target[:, 1:]):
            with pytest.raises(ValueError, match="attention_mask must have the shape"):
                draw(ids, target, process, attention_mask=malformed)
    with pytest.raises(ValueError, match="prompt_mask_prob"):
        full_mask_views(ids, target, process, prompt_mask_prob=1.5)
    for bounds in ((0.0, 0.5), (0.5, 1.0), (0.6, 0.4)):
        with pytest.raises(ValueError, match="mask_ratio_range"):
            coupled_views(ids, target, process, mask_ratio_range=bounds)


def test_an_estimate_needs_views_and_log_probs() -> None:
    ids, target = _batch()
    model = _Table(ids.shape[1])
    with pytest.raises(ValueError, match="views is empty"):
        response_log_probs(llada_method(mask_token_id=MASK).bind(model), ids, ())

    views = full_mask_views(ids, target, _process())
    scores = sedd_method(mask_token_id=MASK, time_range=None).bind(model)
    with pytest.raises(IncompatibleComponentsError, match="does not provide log_probs"):
        response_log_probs(scores, ids, views)
