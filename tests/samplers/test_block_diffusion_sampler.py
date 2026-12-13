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
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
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
        [[True, False, False, False], [False, False, False, False]]
    )
    out = BlockDiffusionSampler(BLOCK).sample(
        model,
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        generator=torch.Generator().manual_seed(4),
    )
    # Block 0: rows have 1 and 2 free positions -> 2 calls; block 1: 2 and 2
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


@pytest.mark.parametrize("top_p", [None, 0.7])
@pytest.mark.parametrize("prompt", [False, True])
def test_one_block_ancestral_is_the_masked_ancestral_sampler_bit_for_bit(
    prompt: bool, top_p: float | None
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
    block = BlockDiffusionSampler(
        8, reveal="ancestral", time_grid=grid, top_p=top_p
    ).sample(model, generator=torch.Generator().manual_seed(11), **options)
    whole = MaskedAncestralSampler(grid, top_p=top_p, sampling_dtype="float64").sample(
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


def test_another_block_size_than_the_objectives_is_accepted() -> None:
    # Sampling at another block size than the objective's is an experiment
    # the sampler allows (not validated as equivalent).
    model = _tiny_block_model(block_size=4)
    for size in (2, 8):
        out = BlockDiffusionSampler(size).sample(
            model, batch_size=1, seq_len=8, generator=torch.Generator()
        )
        assert out.nfe == 8


def test_a_model_without_a_structured_objective_can_be_opted_in() -> None:
    config = mdlm_config(
        vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8,
        dropout=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(config).eval()
    with pytest.raises(IncompatibleComponentsError, match="swap"):
        BlockDiffusionSampler(4).sample(
            model, batch_size=1, seq_len=8, generator=torch.Generator()
        )
    # A user who knows the network was trained under blocks declares it by
    # swapping in an objective that requires the structure.
    model.swap(objective=BlockDiffusionObjective(4))
    out = BlockDiffusionSampler(4).sample(
        model, batch_size=1, seq_len=8, generator=torch.Generator()
    )
    assert out.nfe == 8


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


# --- The first-hitting times ------------------------------------------------------


class TimeReader(BlockOracle):
    """A stand-in whose prediction reads the time: at every position the
    probability of token 1 is the position's time ``t`` (token 0 has
    ``1 - t``). Under the linear schedule ``t`` is the mask probability, so
    a position revealed at hitting time ``tau`` is 1 with probability
    ``tau``."""

    def predict(self, state: DiffusionState) -> Prediction:
        self.states.append(state)
        assert isinstance(state.t, Tensor)
        t = state.t.double().clamp(0, 1)
        probs = torch.stack([1 - t, t, torch.zeros_like(t)], dim=-1)
        return Prediction(log_probs=probs.log().float())


@pytest.mark.parametrize("form", ["loop", "steps"])
def test_one_free_position_is_revealed_at_a_uniform_time(form: str) -> None:
    # One free position in the block: its hitting time is uniform on [0, 1]
    # (in mask probability, which is t here), so token 1 has probability 1/2.
    # A time fixed at the block's masked fraction would give t = 1, so 1.
    n = 4000
    out = _sample(
        BlockDiffusionSampler(BLOCK),
        TimeReader(),
        form,
        prompt_ids=torch.zeros(n, 1, dtype=torch.long),
        seq_len=BLOCK,
        generator=torch.Generator().manual_seed(0),
    )
    frequency = float((out.tokens[:, 1] == 1).double().mean())
    assert abs(frequency - 0.5) < 5 * (0.25 / n) ** 0.5


@pytest.mark.parametrize("form", ["loop", "steps"])
def test_two_free_positions_follow_the_hitting_times(form: str) -> None:
    # Two free positions: their hitting times are two independent uniform
    # times, so each position is 1 with probability 1/2, and both with
    # E[U1 U2] = 1/4. Times fixed at the masked fractions (1, then 1/2)
    # would give 1/2 for both.
    n = 4000
    model = TimeReader()
    out = _sample(
        BlockDiffusionSampler(BLOCK),
        model,
        form,
        batch_size=n,
        seq_len=BLOCK,
        generator=torch.Generator().manual_seed(1),
    )
    tokens = out.tokens
    for p, frequency in (
        (0.5, float((tokens[:, 0] == 1).double().mean())),
        (0.5, float((tokens[:, 1] == 1).double().mean())),
        (0.25, float((tokens == 1).all(-1).double().mean())),
    ):
        assert abs(frequency - p) < 5 * (p * (1 - p) / n) ** 0.5, (p, frequency)
    # Within the block, each row's time does not increase from call to call.
    first, second = (state.t[:, 0] for state in model.states)
    assert bool((second <= first).all())


def test_the_times_restart_at_each_block_and_do_not_increase_within_one() -> None:
    model = TimeReader()
    BlockDiffusionSampler(BLOCK).sample(
        model, batch_size=50, seq_len=LENGTH, generator=torch.Generator().manual_seed(2)
    )
    times = [state.t[:, -BLOCK] for state in model.states]
    assert bool((times[1] <= times[0]).all()) and bool((times[3] <= times[2]).all())
    assert bool((times[2] > times[1]).any())  # a new block starts from 1


# --- Fixed positions, the mask token ----------------------------------------------


def test_a_fixed_position_after_a_free_block_is_refused() -> None:
    # A fixed token in a later block cannot reach an earlier block's calls,
    # so the sampler could not condition on it.
    g = torch.Generator().manual_seed(0)
    state = g.get_state()
    with pytest.raises(ValueError, match="later block"):
        BlockDiffusionSampler(BLOCK).sample(
            BlockOracle(),
            prompt_ids=torch.ones(1, LENGTH, dtype=torch.long),
            prompt_mask=torch.tensor([[False, False, False, True]]),
            generator=g,
        )
    assert torch.equal(g.get_state(), state)


@pytest.mark.parametrize("form", ["loop", "steps"])
def test_a_fixed_position_in_the_current_block_conditions_the_earlier_ones(
    form: str,
) -> None:
    # Position 1 is fixed after the free position 0 in the same block: the
    # calls see it, so the output follows the joint conditioned on it.
    n = 4000
    out = _sample(
        BlockDiffusionSampler(BLOCK),
        BlockOracle(),
        form,
        prompt_ids=torch.ones(n, LENGTH, dtype=torch.long),
        prompt_mask=torch.tensor([[False, True, False, False]]).expand(n, LENGTH),
        generator=torch.Generator().manual_seed(3),
    )
    tokens = out.tokens
    assert bool((tokens[:, 1] == 1).all())
    kept = [(o, float(w)) for o, w in zip(OUTCOMES, WEIGHTS, strict=True) if o[1] == 1]
    total = sum(w for _, w in kept)
    for outcome, weight in kept:
        p = weight / total
        frequency = float((tokens == torch.tensor(outcome)).all(-1).double().mean())
        assert abs(frequency - p) < 5 * (p * (1 - p) / n) ** 0.5, (outcome, frequency)


@pytest.mark.parametrize("reveal", ["first_hitting", "ancestral"])
@pytest.mark.parametrize("form", ["loop", "steps"])
def test_a_prediction_that_may_hold_the_mask_is_refused(reveal: str, form: str) -> None:
    model = BlockOracle()
    model.parameterization = SoftmaxParameterization()  # ty: ignore[invalid-assignment] - another parameterization on purpose
    grid = LinearTimeGrid(4) if reveal == "ancestral" else None
    sampler = BlockDiffusionSampler(BLOCK, reveal=reveal, time_grid=grid)  # ty: ignore[invalid-argument-type] - one of the two modes
    g = torch.Generator().manual_seed(0)
    state = g.get_state()
    with pytest.raises(IncompatibleComponentsError, match="zero_mask_probability"):
        _sample(sampler, model, form, batch_size=2, seq_len=LENGTH, generator=g)
    assert torch.equal(g.get_state(), state) and not model.states


class _HalfMaskedAtNoise(TimeReader):
    """The time-reading stand-in under ``alpha(t) = 1 - t / 2``: at most half
    of the positions are masked at ``t = 1``."""

    def __init__(self) -> None:
        super().__init__()
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.5), MASK)


@pytest.mark.parametrize("form", ["loop", "steps"])
def test_hitting_times_start_at_the_attainable_mask_probability(form: str) -> None:
    # Conditional on the free position being masked at t = 1, its hitting
    # time is uniform on [0, 1]: no atom at t = 1 and mean 1/2. Starting at
    # mask probability 1 would put about half of the calls at t = 1.
    n = 4000
    model = _HalfMaskedAtNoise()
    _sample(
        BlockDiffusionSampler(BLOCK),
        model,
        form,
        prompt_ids=torch.zeros(n, 1, dtype=torch.long),
        seq_len=BLOCK,
        generator=torch.Generator().manual_seed(4),
    )
    (state,) = model.states
    assert isinstance(state.t, Tensor)
    t = state.t[:, 1].double()
    assert float((t >= 1 - 1e-6).double().mean()) < 0.01
    # A uniform time has standard deviation 1 / sqrt(12); five standard errors.
    assert abs(float(t.mean()) - 0.5) < 5 / (12 * n) ** 0.5


class _NotDataAtZero(LogLinearInterpolatingSchedule):
    """``alpha(0) = 0.9``: a tenth of the positions masked at ``t = 0``."""

    def alpha(self, t: Tensor) -> Tensor:
        return 0.9 * (1 - t)


def test_first_hitting_refuses_a_schedule_that_masks_at_the_data_end() -> None:
    model = BlockOracle()
    model.process = MaskedDiffusion(_NotDataAtZero(eps=0.0), MASK)
    with pytest.raises(IncompatibleComponentsError, match=r"alpha\(0\)"):
        BlockDiffusionSampler(BLOCK).check(model)


def test_the_step_form_refuses_a_second_model_state_for_one_call() -> None:
    model = BlockOracle()
    scheduler = BlockDiffusionSampler(BLOCK).scheduler(model)
    scheduler.set_timesteps(fixed_positions=torch.zeros(1, LENGTH, dtype=torch.bool))
    x = torch.full((1, LENGTH), MASK)
    scheduler.model_state(x, scheduler.timesteps[0], generator=torch.Generator())
    with pytest.raises(RuntimeError, match="once"):
        scheduler.model_state(x, scheduler.timesteps[0], generator=torch.Generator())


class _NearlyUnmaskedAtNoise(TimeReader):
    """The time-reading stand-in under ``alpha(t) = 1 - 1e-9 t``."""

    def __init__(self, schedule: LogLinearInterpolatingSchedule) -> None:
        super().__init__()
        self.process = MaskedDiffusion(schedule, MASK)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_tiny_mask_probability_at_the_noise_end_gives_uniform_times(
    dtype: str,
) -> None:
    # 1 - alpha(1) = 1e-9 is computed without cancellation (one_minus_alpha),
    # so float32 draws give the correct times too: uniform on [0, 1] for one
    # free position.
    n = 4000
    model = _NearlyUnmaskedAtNoise(LogLinearInterpolatingSchedule(eps=1 - 1e-9))
    BlockDiffusionSampler(BLOCK, sampling_dtype=dtype).sample(
        model,
        prompt_ids=torch.zeros(n, 1, dtype=torch.long),
        seq_len=BLOCK,
        generator=torch.Generator().manual_seed(5),
    )
    (state,) = model.states
    assert isinstance(state.t, Tensor)
    t = state.t[:, 1].double()
    assert float((t == 0).double().mean()) < 0.01
    assert abs(float(t.mean()) - 0.5) < 5 / (12 * n) ** 0.5


class _SubtractedNearOne(LogLinearInterpolatingSchedule):
    """``alpha(t) = 1 - 1e-9 t`` whose ``1 - alpha`` is the subtraction (an
    overridden ``alpha``), which rounds to 0 at ``t = 1`` in float32."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - 1e-9 * t


def test_a_mask_probability_that_rounds_to_zero_in_the_dtype_is_refused() -> None:
    model = BlockOracle()
    model.process = MaskedDiffusion(_SubtractedNearOne(eps=0.0), MASK)
    with pytest.raises(IncompatibleComponentsError, match="float64"):
        BlockDiffusionSampler(BLOCK, sampling_dtype="float32").check(model)
    BlockDiffusionSampler(BLOCK, sampling_dtype="float64").check(model)


def test_nothing_masked_at_the_noise_end_is_refused_with_guidance() -> None:
    model = BlockOracle()

    class _Unmasked(LogLinearInterpolatingSchedule):
        def alpha(self, t: Tensor) -> Tensor:
            return torch.ones_like(t)

    model.process = MaskedDiffusion(_Unmasked(eps=0.0), MASK)
    with pytest.raises(IncompatibleComponentsError, match="positive mask probability"):
        BlockDiffusionSampler(BLOCK).check(model)


@pytest.mark.parametrize(
    ("eps", "expected"), [(0.5, [0.8, 0.6, 0.4, 0.2]), (0.0, [0.8, 0.6, 0.4, 0.2])]
)
def test_the_nominal_times_are_those_of_the_expected_mask_probabilities(
    eps: float, expected: list[float]
) -> None:
    # The k-th reveal of n free positions is expected at mask probability
    # m_0 (n - k) / (n + 1); the entry is the time of that mask probability.
    model = BlockOracle(block_size=4)
    model.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=eps), MASK)
    scheduler = BlockDiffusionSampler(4).scheduler(model)
    scheduler.set_timesteps(fixed_positions=torch.zeros(1, 4, dtype=torch.bool))
    torch.testing.assert_close(
        scheduler.timesteps, torch.tensor(expected), rtol=0, atol=1e-6
    )
    if eps == 0.0:  # the preset's schedule: the entries are as before
        assert torch.equal(
            scheduler.timesteps, torch.tensor([4 / 5, 3 / 5, 2 / 5, 1 / 5])
        )
