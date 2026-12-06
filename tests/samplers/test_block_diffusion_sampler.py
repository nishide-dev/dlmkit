"""The block-diffusion sampler: block by block, each call on the clean prefix
and the noisy block under the block-causal structure. With exact predictions
the output follows the target distribution (first hitting exactly, ancestral
to within the error of simultaneous reveals); earlier blocks and fixed
positions never change; the loop and the step form agree bit for bit; the
model calls are counted; every draw comes from the generator; with one block
the ancestral mode is ``MaskedAncestralSampler`` bit for bit; and what cannot
be sampled meaningfully is refused before anything is drawn."""

import itertools
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import block_causal_structure
from dlmkit.models import DiffusionLanguageModel, bd3lm_config, mdlm_config
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import (
    BlockDiffusionSampler,
    MaskedAncestralSampler,
    Sampler,
    StepSampler,
    default_sampler,
)
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

MASK, LENGTH, BLOCK = 2, 4, 2
OUTCOMES = list(itertools.product((0, 1), repeat=LENGTH))
# A correlated distribution over {0, 1}^4 that factorizes neither over
# positions nor over blocks.
WEIGHTS = torch.tensor(
    [
        *(0.11, 0.02, 0.05, 0.09, 0.04, 0.12, 0.03, 0.06),
        *(0.08, 0.01, 0.07, 0.05, 0.10, 0.02, 0.06, 0.09),
    ],
    dtype=torch.float64,
)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


class _OracleNetwork(nn.Module):
    """Declares what the sampler requires; never called."""

    capabilities = ("attention_structure", "position_ids", "positionwise_time")

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        raise AssertionError("the oracle predicts without its network")


class BlockOracle:
    """Predicts, at each masked position of a state over the first ``n``
    positions, the exact conditional distribution of its clean token given
    the positions of the state that are not masked, the later positions
    marginalised: the prediction of a perfectly trained block model. Records
    every state."""

    def __init__(self, block_size: int = BLOCK) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.representation = None
        self.parameterization = SUBSParameterization()
        self.network = _OracleNetwork()
        self.objective = BlockDiffusionObjective(block_size)
        self.states: list[DiffusionState] = []

    def predict(self, state: DiffusionState) -> Prediction:
        self.states.append(state)
        x = state.x
        n = x.shape[1]
        outcomes = torch.tensor(OUTCOMES)[:, :n]  # [16, n]
        visible = x != MASK
        agree = (outcomes[None] == x[:, None]) | ~visible[:, None]
        weights = WEIGHTS[None] * agree.all(-1)
        weights = weights / weights.sum(-1, keepdim=True)
        probs = torch.zeros(x.shape[0], n, 3, dtype=torch.float64)
        for token in (0, 1):
            probs[..., token] = (weights[:, :, None] * (outcomes[None] == token)).sum(1)
        return Prediction(log_probs=probs.log().float())


def _conditional(first: int | None) -> dict[tuple[int, ...], float]:
    kept = [
        (o, float(w))
        for o, w in zip(OUTCOMES, WEIGHTS, strict=True)
        if first is None or o[0] == first
    ]
    total = sum(w for _, w in kept)
    return {o: w / total for o, w in kept}


def _sample(sampler: BlockDiffusionSampler, model: Any, form: str, **kwargs: Any):
    if form == "loop":
        return sampler.sample(model, **kwargs)
    return StepSampler(sampler.scheduler(model)).sample(model, **kwargs)


# --- E8: the output distribution ------------------------------------------------------


@pytest.mark.parametrize("prompt", [None, 1])
@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("reveal", ["first_hitting", "ancestral"])
def test_the_output_follows_the_target_distribution(
    reveal: str, form: str, prompt: int | None
) -> None:
    grid = LinearTimeGrid(256) if reveal == "ancestral" else None
    sampler = BlockDiffusionSampler(BLOCK, reveal=reveal, time_grid=grid)  # ty: ignore[invalid-argument-type] - one of the two modes
    n = 4000
    options: dict[str, Any] = (
        {"batch_size": n, "seq_len": LENGTH}
        if prompt is None
        else {"prompt_ids": torch.full((n, 1), prompt), "seq_len": LENGTH}
    )
    out = _sample(
        sampler,
        BlockOracle(),
        form,
        generator=torch.Generator().manual_seed(0),
        **options,
    )
    tokens = out.tokens
    if prompt is not None:
        assert bool((tokens[:, 0] == prompt).all())
    for outcome, p in _conditional(prompt).items():
        frequency = float((tokens == torch.tensor(outcome)).all(-1).double().mean())
        # Five standard deviations of a frequency over n draws; the ancestral
        # mode adds the error of two reveals in one step (below 1e-2 with 256
        # steps over a block of two positions).
        bound = 5 * (p * (1 - p) / n) ** 0.5
        bound += 0.0 if reveal == "first_hitting" else 1e-2
        assert abs(frequency - p) < bound, (outcome, frequency, p)


def test_each_call_sees_the_clean_prefix_and_the_block() -> None:
    model = BlockOracle()
    out = BlockDiffusionSampler(BLOCK).sample(
        model, batch_size=3, seq_len=LENGTH, generator=torch.Generator().manual_seed(1)
    )
    assert out.nfe == LENGTH == len(model.states)
    for state in model.states:
        n = state.x.shape[1]
        lo = n - BLOCK
        assert n in (2, 4)
        assert state.attention_structure is not None and state.position_ids is not None
        assert torch.equal(state.attention_structure, block_causal_structure(n, BLOCK))
        assert state.position_ids.tolist() == [list(range(n))]
        assert isinstance(state.t, Tensor) and state.t.shape == (3, n)
        assert bool((state.t[:, :lo] == 0).all())
        # The prefix is clean and is the final prefix: earlier blocks never
        # change once the sampler has moved on.
        assert not bool((state.x[:, :lo] == MASK).any())
        assert torch.equal(state.x[:, :lo], out.tokens[:, :lo])


def test_revealed_tokens_never_change() -> None:
    model = BlockOracle()
    out = BlockDiffusionSampler(BLOCK).sample(
        model, batch_size=5, seq_len=LENGTH, generator=torch.Generator().manual_seed(2)
    )
    for state in model.states:
        n = state.x.shape[1]
        revealed = state.x != MASK
        assert torch.equal(state.x[revealed], out.tokens[:, :n][revealed])
    masked_counts = [int((s.x[:, -BLOCK:] == MASK).sum(-1).max()) for s in model.states]
    # One reveal per call and row: 2, 1 in the first block, 2, 1 in the second.
    assert masked_counts == [2, 1, 2, 1]


def test_fixed_positions_are_kept_and_a_fixed_block_costs_no_call() -> None:
    model = BlockOracle()
    prompt_ids = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]])
    prompt_mask = torch.tensor([[True, True, False, True], [True, True, True, False]])
    out = BlockDiffusionSampler(BLOCK).sample(
        model,
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        generator=torch.Generator().manual_seed(3),
    )
    assert torch.equal(out.tokens[prompt_mask], prompt_ids[prompt_mask])
    # The first block is fixed in both rows: no call. The second has one free
    # position in each row: one call.
    assert out.nfe == 1 and len(model.states) == 1
    assert model.states[0].x.shape == (2, 4)


def test_the_calls_per_block_are_the_most_free_positions_of_a_row() -> None:
    model = BlockOracle()
    prompt_ids = torch.ones(2, LENGTH, dtype=torch.long)
    prompt_mask = torch.tensor(
        [[True, False, False, False], [False, False, True, False]]
    )
    out = BlockDiffusionSampler(BLOCK).sample(
        model,
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        generator=torch.Generator().manual_seed(4),
    )
    # Block 0: rows have 1 and 2 free positions -> 2 calls; block 1: 2 and 1
    # -> 2 calls.
    assert out.nfe == 4


# --- The step form, the generic loop, the randomness rules ---------------------------


def _tiny_block_model(block_size: int = 4, **options: Any) -> DiffusionLanguageModel:
    config = bd3lm_config(
        block_size=block_size,
        vocab_size=16,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
        **options,
    )
    model = DiffusionLanguageModel(config).eval()
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.1)
    return model


SAMPLERS = {
    "first_hitting": lambda: BlockDiffusionSampler(4),
    "first_hitting_float32": lambda: BlockDiffusionSampler(4, sampling_dtype="float32"),
    "top_p": lambda: BlockDiffusionSampler(4, top_p=0.9),
    "ancestral": lambda: BlockDiffusionSampler(
        4, reveal="ancestral", time_grid=LinearTimeGrid(5)
    ),
}


@pytest.mark.parametrize("label", list(SAMPLERS))
def test_the_loop_and_the_step_form_agree_bit_for_bit(label: str) -> None:
    model = _tiny_block_model()
    sampler = SAMPLERS[label]()
    options: dict[str, Any] = {
        "prompt_ids": torch.tensor([[3, 4, 5], [6, 7, 8]]),
        "seq_len": 12,
    }
    loop = sampler.sample(model, generator=torch.Generator().manual_seed(5), **options)
    steps = StepSampler(sampler.scheduler(model)).sample(
        model, generator=torch.Generator().manual_seed(5), **options
    )
    assert torch.equal(loop.tokens, steps.tokens)
    assert loop.nfe == steps.nfe
    mask_token_id = cast(MaskedDiffusion, model.process).mask_token_id
    assert not bool((loop.tokens == mask_token_id).any())
    assert torch.equal(loop.tokens[:, :3], options["prompt_ids"])


def test_the_number_of_calls() -> None:
    model = _tiny_block_model()
    generator = torch.Generator().manual_seed(0)
    # First hitting: one call per masked position of the block (row maximum).
    out = BlockDiffusionSampler(4).sample(
        model, batch_size=2, seq_len=12, generator=generator
    )
    assert out.nfe == 12
    out = BlockDiffusionSampler(4).sample(
        model, prompt_ids=torch.ones(2, 6, dtype=torch.long), seq_len=12,
        generator=generator,
    )  # fmt: skip
    assert out.nfe == 2 + 4  # the second block has two free positions
    # Ancestral: the grid's steps for every block with a free position.
    ancestral = BlockDiffusionSampler(
        4, reveal="ancestral", time_grid=LinearTimeGrid(3)
    )
    out = ancestral.sample(
        model,
        prompt_ids=torch.ones(2, 4, dtype=torch.long),
        seq_len=12,
        generator=generator,
    )
    assert out.nfe == 3 * 2


def test_every_draw_comes_from_the_generator() -> None:
    model = _tiny_block_model()
    sampler = BlockDiffusionSampler(4, top_p=0.9)
    torch.manual_seed(123)
    state = torch.get_rng_state()
    first = sampler.sample(
        model, batch_size=3, seq_len=8, generator=torch.Generator().manual_seed(9)
    )
    assert torch.equal(torch.get_rng_state(), state)
    again = sampler.sample(
        model, batch_size=3, seq_len=8, generator=torch.Generator().manual_seed(9)
    )
    other = sampler.sample(
        model, batch_size=3, seq_len=8, generator=torch.Generator().manual_seed(10)
    )
    assert torch.equal(first.tokens, again.tokens)
    assert not torch.equal(first.tokens, other.tokens)


def test_a_generator_on_another_device_is_refused() -> None:
    with pytest.raises(ValueError, match="generator"):
        BlockDiffusionSampler(4).sample(
            _tiny_block_model(),
            batch_size=1,
            seq_len=8,
            generator=torch.Generator(),
            device="meta",
        )


def test_the_nucleus_keeps_only_the_most_probable_tokens() -> None:
    class Constant(BlockOracle):
        def predict(self, state: DiffusionState) -> Prediction:
            probs = torch.tensor([0.6, 0.4, 0.0]).log()
            return Prediction(log_probs=probs.expand(*state.x.shape, 3).clone())

    out = BlockDiffusionSampler(BLOCK, top_p=0.5).sample(
        Constant(), batch_size=50, seq_len=LENGTH, generator=torch.Generator()
    )
    assert bool((out.tokens == 0).all())
    full = BlockDiffusionSampler(BLOCK, top_p=1.0).sample(
        Constant(), batch_size=50, seq_len=LENGTH, generator=torch.Generator()
    )
    assert bool((full.tokens == 1).any())


# --- One block is the whole-canvas ancestral sampler ----------------------------------


@pytest.mark.parametrize("prompt", [False, True])
def test_one_block_ancestral_is_the_masked_ancestral_sampler_bit_for_bit(
    prompt: bool,
) -> None:
    # An MDLM model: with one block covering the canvas the structure allows
    # every position, so the block sampler may run on it.
    config = mdlm_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8,
        dropout=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(config).eval()
    grid = LinearTimeGrid(6)
    options: dict[str, Any] = (
        {"prompt_ids": torch.tensor([[3, 4], [5, 6], [7, 8]]), "seq_len": 8}
        if prompt
        else {"batch_size": 3, "seq_len": 8}
    )
    block = BlockDiffusionSampler(8, reveal="ancestral", time_grid=grid).sample(
        model, generator=torch.Generator().manual_seed(11), **options
    )
    whole = MaskedAncestralSampler(grid, sampling_dtype="float64").sample(
        model, generator=torch.Generator().manual_seed(11), **options
    )
    assert torch.equal(block.tokens, whole.tokens)
    assert block.nfe == whole.nfe


# --- Refusals ------------------------------------------------------------------------


def test_a_canvas_that_is_not_a_whole_number_of_blocks_is_refused() -> None:
    g = torch.Generator().manual_seed(0)
    state = g.get_state()
    with pytest.raises(ValueError, match="whole number of blocks"):
        BlockDiffusionSampler(4).sample(
            _tiny_block_model(), batch_size=1, seq_len=10, generator=g
        )
    assert torch.equal(g.get_state(), state)


def test_padding_is_refused() -> None:
    with pytest.raises(IncompatibleComponentsError, match="padding"):
        BlockDiffusionSampler(4).sample(
            _tiny_block_model(),
            prompt_ids=torch.ones(1, 8, dtype=torch.long),
            prompt_mask=torch.tensor([[True] * 2 + [False] * 6]),
            attention_mask=torch.tensor([[True] * 6 + [False] * 2]),
            generator=torch.Generator(),
        )


def test_a_network_without_the_capabilities_is_refused() -> None:
    config = mdlm_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8,
        time_conditioning=True,
    )  # fmt: skip
    model = DiffusionLanguageModel(config)
    with pytest.raises(IncompatibleComponentsError, match="positionwise_time"):
        BlockDiffusionSampler(16).check(model)


def test_a_model_not_trained_under_blocks_needs_one_block() -> None:
    # An MDLM network was not trained under block-causal attention: blocks
    # smaller than the canvas would sample from predictions it was not
    # trained to make, so only one block covering the canvas is accepted.
    config = mdlm_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8,
        dropout=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(config).eval()
    with pytest.raises(IncompatibleComponentsError, match="block-causal"):
        BlockDiffusionSampler(4).sample(
            model, batch_size=1, seq_len=8, generator=torch.Generator()
        )
    out = BlockDiffusionSampler(8).sample(
        model, batch_size=1, seq_len=8, generator=torch.Generator()
    )
    assert out.nfe == 8


def test_another_block_size_than_the_objectives_is_refused() -> None:
    model = _tiny_block_model(block_size=4)
    with pytest.raises(IncompatibleComponentsError, match="block_size 4"):
        BlockDiffusionSampler(2).sample(
            model, batch_size=1, seq_len=8, generator=torch.Generator()
        )


def test_invalid_options_are_refused() -> None:
    with pytest.raises(ValueError, match="block_size"):
        BlockDiffusionSampler(0)
    with pytest.raises(ValueError, match="reveal"):
        BlockDiffusionSampler(4, reveal="argmax")  # ty: ignore[invalid-argument-type] - not a mode
    with pytest.raises(ValueError, match="time_grid"):
        BlockDiffusionSampler(4, reveal="ancestral")
    with pytest.raises(ValueError, match="time_grid"):
        BlockDiffusionSampler(4, time_grid=LinearTimeGrid(4))
    with pytest.raises(ValueError, match="top_p"):
        BlockDiffusionSampler(4, top_p=0.0)
    with pytest.raises(ValueError, match="sampling_dtype"):
        BlockDiffusionSampler(4, sampling_dtype=None)  # ty: ignore[invalid-argument-type] - not a dtype


# --- Registration and the preset ------------------------------------------------------


def test_it_is_registered_and_the_presets_default() -> None:
    sampler = BlockDiffusionSampler(
        8, reveal="ancestral", time_grid=LinearTimeGrid(4), top_p=0.9
    )
    config = to_config(sampler)
    assert config["type"] == "block_diffusion"
    rebuilt = from_config(config, kind=Sampler)
    assert isinstance(rebuilt, BlockDiffusionSampler) and to_config(rebuilt) == config
    model = _tiny_block_model(block_size=4)
    default = default_sampler(model)
    assert isinstance(default, BlockDiffusionSampler)
    assert to_config(default) == to_config(BlockDiffusionSampler(4))


def test_the_evaluation_runner_samples_with_it() -> None:
    from dlmkit.evaluation import UnconditionalGeneration, evaluate

    model = _tiny_block_model()
    result = evaluate(
        model,
        UnconditionalGeneration(3, 8),
        sampler=BlockDiffusionSampler(4),
        generator=torch.Generator().manual_seed(0),
        batch_size=2,
        keep_tokens=True,
    )
    assert result.tokens is not None
    assert [len(row) for row in result.tokens] == [8, 8, 8]
    assert result.conditions["sampler"]["config"]["type"] == "block_diffusion"
    # One call per position for each of the two batches.
    assert result.conditions["nfe_per_batch"] == [8, 8]
    # The runner checks every batch's canvas before sampling.
    with pytest.raises(ValueError, match="whole number of blocks"):
        evaluate(
            model,
            UnconditionalGeneration(3, 6),
            sampler=BlockDiffusionSampler(4),
            generator=torch.Generator(),
        )
