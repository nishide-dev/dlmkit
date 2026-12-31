"""The estimates, advantages and losses against those that the published
implementations of d1, wd1 and coupled-GRPO gave on the same inputs.

``recorded/inputs.json`` holds the weights of a small random network for three
policies, prompts, responses and rewards; the other files hold what the
publishers' functions returned for them on the CPU in float32, with the masked
tokens they drew (experiments/publisher_agreement/rl, whose README says how
they were made). No publisher's code runs here. The masks are given to DLMKit
as recorded; ``full_mask_views`` also draws those of d1 and wd1 itself.
"""

import importlib
from typing import Any, Literal, cast

import pytest
import torch
from experiment_records import ROOT
from torch import Tensor, nn

from dlmkit.functional.policy import group_advantages, grpo_loss, wd1_loss
from dlmkit.methods import BoundMethod, llada_method
from dlmkit.processes import MaskedDiffusion
from dlmkit.rl import MaskedView, full_mask_views, response_log_probs
from dlmkit.types import DiffusionState

RECORDED = ROOT / "tests" / "rl" / "recorded"
METHODS = ("d1", "wd1", "coupled_grpo")
BASELINE: dict[str, Literal["mean", "leave_one_out"]] = {
    "d1": "mean",
    "wd1": "mean",
    "coupled_grpo": "leave_one_out",
}

# The two sides sum and scale the float32 terms in another order, under other
# releases of torch: a few units in the last place of the largest terms.
ABSOLUTE, RELATIVE = 5e-6, 5e-6
# The losses exponentiate differences of log-probabilities and their gradients
# cancel, so they carry the rounding further, by an amount that depends on the
# CPU's instruction set: with the kernels restricted to SSE4.2, AVX2 or
# AVX-512, unchanged code gave gradients up to 8.2e-6 of the largest entry away
# from the records. A change of 1% in the KL coefficient or the clipping range
# moves the loss or a gradient by more than twice this bound.
LOSS_TOLERANCE = 2e-5


class _Network(nn.Module):
    """The recorded network behind the call that a bound method makes.
    coupled-GRPO reads the logits of position ``i - 1`` for the token at
    ``i``, as Dream's network returns them to its publisher's code; DLMKit's
    networks return them at ``i``."""

    def __init__(self, network: nn.Module, *, shifted: bool) -> None:
        super().__init__()
        self.network = network
        self.shifted = shifted

    def forward(
        self,
        input_ids: Tensor,
        timestep: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Any:
        assert attention_mask is None
        output = self.network(input_ids)
        if self.shifted:
            output.logits = output.logits.roll(1, dims=1)
        return output


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "experiments" / "publisher_agreement" / "rl"))
        tiny_network = importlib.import_module("tiny_network")
    names = ("inputs", *METHODS)
    records = {name: tiny_network.read(RECORDED / f"{name}.json") for name in names}
    inputs = records["inputs"]
    prompts = torch.tensor(inputs["prompt_ids"])
    completions = torch.tensor(inputs["completion_ids"])
    ids = torch.cat([prompts, completions], dim=1)
    target = torch.zeros_like(ids, dtype=torch.bool)
    target[:, prompts.shape[1] :] = True
    counted = torch.zeros_like(target)
    counted[:, prompts.shape[1] :] = torch.tensor(inputs["completion_mask"]).bool()

    def bound(method: str, policy: str) -> BoundMethod:
        network = tiny_network.network_from(inputs, policy)
        model = _Network(network, shifted=method == "coupled_grpo")
        return llada_method(mask_token_id=inputs["mask_token_id"]).bind(model)

    return {
        **records,
        "ids": ids,
        "target": target,
        "counted": counted,
        "bound": bound,
    }


def _views(
    recorded: dict[str, Any], method: str, iteration: int, masked_ids: Any = None
) -> list[MaskedView]:
    """The views of an update, with the publisher's masked tokens: those of
    the whole batch, or ``masked_ids``."""
    record = recorded[method]
    if masked_ids is None:
        masked_ids = record["masked_ids"][iteration]
    weights = record["view_weights"]
    # The publisher multiplies by [1, 1/r, 1/(1 - r)] and halves the sum.
    factors = [w / 2 for w in weights[iteration]] if weights else [1.0]
    views = []
    for tokens, factor in zip(masked_ids, factors, strict=True):
        x = torch.tensor(tokens)
        masked = x == recorded["inputs"]["mask_token_id"]
        # Every row has the same prompt length.
        weight = (masked & recorded["target"][: len(x)]).float() * factor
        views.append(MaskedView(DiffusionState(x=x, t=torch.ones(len(x))), weight))
    return views


def _close(value: Tensor, expected: Any) -> None:
    torch.testing.assert_close(
        value.detach(), torch.tensor(expected), atol=ABSOLUTE, rtol=RELATIVE
    )


@pytest.mark.parametrize("policy", ["current", "old", "reference"])
@pytest.mark.parametrize("method", METHODS)
def test_the_token_log_probs_are_the_publishers(
    recorded: dict[str, Any], method: str, policy: str
) -> None:
    prompt = len(recorded["inputs"]["prompt_ids"][0])
    for iteration, expected in enumerate(recorded[method]["log_probs"][policy]):
        values = response_log_probs(
            recorded["bound"](method, policy),
            recorded["ids"],
            _views(recorded, method, iteration),
        )

        _close(values[:, prompt:], expected)
        assert torch.equal(values[:, :prompt], torch.zeros_like(values[:, :prompt]))


@pytest.mark.parametrize("method", ["d1", "wd1"])
def test_the_same_draws_mask_the_same_tokens(
    recorded: dict[str, Any], method: str
) -> None:
    record, inputs = recorded[method], recorded["inputs"]
    method_of_llada = llada_method(mask_token_id=inputs["mask_token_id"])
    process = cast(MaskedDiffusion, method_of_llada.process)
    for iteration, seed in enumerate(inputs["mask_seeds"]):
        (view,) = full_mask_views(
            recorded["ids"],
            recorded["target"],
            process,
            prompt_mask_prob=record["settings"]["p_mask_prompt"],
            generator=torch.Generator().manual_seed(seed),
        )

        (expected,) = record["masked_ids"][iteration]
        assert view.state.x.tolist() == expected
        # Some prompt token is masked, so the comparison sees that rule.
        assert ((view.state.x != recorded["ids"]) & ~recorded["target"]).any()


@pytest.mark.parametrize("method", METHODS)
def test_the_advantages_are_the_publishers(
    recorded: dict[str, Any], method: str
) -> None:
    inputs = recorded["inputs"]

    values = group_advantages(
        torch.tensor(inputs["rewards"]),
        inputs["num_generations"],
        baseline=BASELINE[method],
    )

    _close(values, recorded[method]["advantages"])


def _loss(recorded: dict[str, Any], method: str, case: dict[str, Any]) -> Any:
    """The current policy and its loss on a recorded batch."""
    start, end = case["rows"]
    rows = slice(start, end)
    ids, counted = recorded["ids"][rows], recorded["counted"][rows]
    settings = recorded[method]["settings"]
    advantages = torch.tensor(recorded[method]["advantages"])[rows]
    views = _views(recorded, method, case["iteration"], case["masked_ids"])
    current = recorded["bound"](method, "current")
    log_probs = response_log_probs(current, ids, views)
    if method == "wd1":
        # The publisher's weights are normalised over the rows of the batch,
        # whatever groups it holds.
        sequence = (log_probs * counted).sum(-1)
        return current, wd1_loss(sequence, advantages, end - start)
    # The old and the reference log-probabilities that the publisher's loss was
    # given belong to the masks that it draws again.
    whole = recorded[method]["masked_ids"][case["iteration"]]
    assert case["masked_ids"] == [tokens[rows] for tokens in whole]
    with torch.no_grad():
        old, reference = (
            response_log_probs(recorded["bound"](method, policy), ids, views)
            for policy in ("old", "reference")
        )
    loss = grpo_loss(
        log_probs,
        old,
        advantages,
        counted,
        clip_epsilon=settings["epsilon"],
        ref_log_probs=reference,
        kl_coef=settings["beta"],
    )
    ratio = (log_probs - old).exp()[counted]
    return current, loss, ratio


@pytest.mark.parametrize("method", METHODS)
def test_the_losses_and_their_gradients_are_the_publishers(
    recorded: dict[str, Any], method: str
) -> None:
    ratios = []
    for case in recorded[method]["losses"]:
        current, loss, *ratio = _loss(recorded, method, case)
        ratios += ratio
        loss.backward()

        expected_loss = torch.tensor(case["loss"])
        torch.testing.assert_close(
            loss.detach(), expected_loss, atol=LOSS_TOLERANCE, rtol=LOSS_TOLERANCE
        )
        gradients = dict(current.model.network.named_parameters())
        assert gradients.keys() == case["gradients"].keys()
        recorded_gradients = {n: torch.tensor(g) for n, g in case["gradients"].items()}
        largest = max(g.abs().max().item() for g in recorded_gradients.values())
        for name, expected in recorded_gradients.items():
            torch.testing.assert_close(
                gradients[name].grad, expected, atol=LOSS_TOLERANCE * largest, rtol=0
            )
    if ratios:
        # The records reach both ends of the clipping range and its inside.
        epsilon = recorded[method]["settings"]["epsilon"]
        ratio = torch.cat(ratios)
        assert (ratio < 1 - epsilon).any()
        assert (ratio > 1 + epsilon).any()
        assert ((ratio - 1).abs() < epsilon).any()


def test_wd1_normalises_each_group_where_the_publisher_takes_the_batch(
    recorded: dict[str, Any],
) -> None:
    size = recorded["inputs"]["num_generations"]
    first, second, both = (
        case for case in recorded["wd1"]["losses"] if case["iteration"] == 0
    )
    assert both["rows"] == [0, 2 * size]
    advantages = torch.tensor(recorded["wd1"]["advantages"])
    # The publisher draws the masks of each batch from the same seed.
    masked_ids = [first["masked_ids"][0] + second["masked_ids"][0]]
    views = _views(recorded, "wd1", 0, masked_ids)
    bound = recorded["bound"]("wd1", "current")
    log_probs = response_log_probs(bound, recorded["ids"], views)

    loss = wd1_loss((log_probs * recorded["counted"]).sum(-1), advantages, size)

    # The mean of the publisher's losses of the two groups, each in a batch of
    # its own.
    expected = torch.tensor((first["loss"] + second["loss"]) / 2)
    torch.testing.assert_close(
        loss.detach(), expected, atol=LOSS_TOLERANCE, rtol=LOSS_TOLERANCE
    )
    # Not its loss of a batch that holds both, on the masks of that batch.
    log_probs = response_log_probs(
        bound, recorded["ids"], _views(recorded, "wd1", 0, both["masked_ids"])
    )
    loss = wd1_loss((log_probs * recorded["counted"]).sum(-1), advantages, size)
    assert abs(loss.item() - both["loss"]) > 0.01


def test_the_recorded_pair_of_coupled_grpo_is_complementary(
    recorded: dict[str, Any],
) -> None:
    mask = recorded["inputs"]["mask_token_id"]
    target = recorded["target"]
    for tokens in recorded["coupled_grpo"]["masked_ids"]:
        full, first, second = (torch.tensor(x) == mask for x in tokens)
        assert torch.equal(full, target)
        assert torch.equal(first ^ second, target)
