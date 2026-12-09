"""``NemotronDiffusionSampler`` inside DLMKit, on a small random
Nemotron-Labs-Diffusion port: the end-of-sequence rule's promise (a run
with the rule is the run without it cut afterwards), rows of a batch, what
is refused and when, randomness, and the configuration.

The comparisons with a reference of the publisher's routine are in
``test_nemotron_diffusion_routine.py``.
"""

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from doubles import Backbone, ComposedModel, TokenDenoiser
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional import eos_end
from dlmkit.models import DiffusionLanguageModel
from dlmkit.objectives import MDLMObjective
from dlmkit.parameterizations import SoftmaxParameterization, SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import (
    NemotronDiffusionSampler,
    Sampler,
    SamplerOutput,
    default_sampler,
)
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from tests.support.nemotron_routine import (
    EOS,
    MASK,
    PAD,
    VOCAB,
    Bias,
    Rule,
    install,
    model,
    network_of,
    reference,
)

PROMPTS = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])


def _sample(
    sampler: Sampler,
    composed: Any,
    *,
    prompt: Tensor = PROMPTS,
    new: int = 12,
    seed: int | None = 0,
    bias: Bias | None = None,
    **options: Any,
) -> SamplerOutput:
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    handle = None if bias is None else install(network_of(composed), bias)
    try:
        return sampler.sample(
            composed,
            prompt_ids=prompt,
            seq_len=prompt.shape[1] + new,
            generator=generator,
            **options,
        )
    finally:
        if handle is not None:
            handle.remove()


def _eos_rows(block_length: int) -> Bias:
    """EOS in each row at another place: inside the first block, at the end
    of the second, and as a seed (a causal output)."""
    start = PROMPTS.shape[1]
    return Bias(
        [
            Rule(causal=block_length == 1, position=start + 1, token=EOS, row=5),
            Rule(
                causal=block_length == 1,
                position=start + 2 * block_length - 1,
                token=EOS,
                row=9,
            ),
            Rule(causal=True, position=start + block_length - 1, token=EOS, row=13),
        ]
    )


# --- the end-of-sequence rule ------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("temperature", [0.0, 0.9])
@pytest.mark.parametrize("threshold", [None, 0.6])
@pytest.mark.parametrize("block_length", [1, 3])
@pytest.mark.parametrize("placed", [True, False], ids=["placed_eos", "drawn_eos"])
def test_the_rule_gives_the_run_without_it_cut_afterwards(
    placed: bool,
    block_length: int,
    threshold: float | None,
    temperature: float,
    seed: int,
) -> None:
    """Bit for bit: the tokens up to each row's end and the lengths are those
    of the run without the rule from the same generator state, cut with the
    same rule; the rule makes no more calls. With ``drawn_eos`` the EOS and
    mask tokens are not kept away, so they come where the network puts
    them."""
    composed = model()
    bias = _eos_rows(block_length) if placed else Bias(suppressed=())
    eos = EOS if placed else [EOS, 3, 4]
    ruled = _sample(
        NemotronDiffusionSampler(
            block_length,
            threshold=threshold,
            temperature=temperature,
            eos_token_id=eos,
            pad_token_id=PAD,
        ),
        composed,
        seed=seed,
        bias=bias,
    )
    free_run = _sample(
        NemotronDiffusionSampler(
            block_length, threshold=threshold, temperature=temperature
        ),
        composed,
        seed=seed,
        bias=bias,
    )
    tokens = free_run.tokens
    free = torch.zeros_like(tokens, dtype=torch.bool)
    free[:, PROMPTS.shape[1] :] = True
    committed = free & (tokens != MASK)
    _, lengths = eos_end(tokens, committed, free, eos)
    assert ruled.lengths is not None and torch.equal(ruled.lengths, lengths)
    for row, end in enumerate(lengths.tolist()):
        assert torch.equal(ruled.tokens[row, :end], tokens[row, :end])
        assert bool((ruled.tokens[row, end:] == PAD).all())
    assert ruled.nfe is not None and free_run.nfe is not None
    assert ruled.nfe <= free_run.nfe
    if placed:
        assert bool((lengths < tokens.shape[1]).all())
        assert ruled.nfe < free_run.nfe
    # The masks counted are those before each row's end.
    positions = torch.arange(tokens.shape[1])[None]
    before = (tokens == MASK) & free & (positions < lengths[:, None])
    assert ruled.num_masked is not None
    assert torch.equal(ruled.num_masked, before.sum(-1))


def test_the_loop_ends_once_every_row_has_ended() -> None:
    """The rows end in the first block, the second and the seed of the
    second: the run stops after the call that ends the last of them."""
    composed = model()
    block_length = 3
    out = _sample(
        NemotronDiffusionSampler(block_length, eos_token_id=EOS, pad_token_id=PAD),
        composed,
        bias=_eos_rows(block_length),
    )
    start = PROMPTS.shape[1]
    assert out.lengths is not None
    assert out.lengths.tolist() == [start + 2, start + 2 * block_length, start + 4]
    # The prompt call, the first block's two calls (two masks), the causal
    # call, the second block's two calls.
    assert out.nfe == 1 + 2 + 1 + 2


# --- rows of a batch ---------------------------------------------------------------


@pytest.mark.parametrize("threshold", [None, 0.6])
@pytest.mark.parametrize("block_length", [1, 3])
def test_each_row_is_the_row_run_alone_at_temperature_zero(
    block_length: int, threshold: float | None
) -> None:
    """In float64 at temperature 0 (no draw), a row's tokens do not depend on
    the other rows, with or without EOS, though the rows fill their blocks
    in other numbers of calls."""
    composed = model()
    bias = _eos_rows(block_length)
    for eos in (None, EOS):
        sampler = NemotronDiffusionSampler(
            block_length,
            threshold=threshold,
            eos_token_id=eos,
            pad_token_id=None if eos is None else PAD,
        )
        batch = _sample(sampler, composed, bias=bias)
        for row in range(PROMPTS.shape[0]):
            alone = _sample(sampler, composed, prompt=PROMPTS[row : row + 1], bias=bias)
            if eos is None:
                assert torch.equal(batch.tokens[row], alone.tokens[0])
            else:
                assert batch.lengths is not None and alone.lengths is not None
                end = int(alone.lengths[0])
                assert int(batch.lengths[row]) == end
                assert torch.equal(batch.tokens[row, :end], alone.tokens[0, :end])


def test_a_row_that_ends_does_not_end_the_other_rows_block() -> None:
    """One row's EOS early in a block leaves the other rows' calls in that
    block as they are: the other row fills its block, as it does alone. (The
    publisher's routine ends the block of every row there; its reference
    leaves masks in the other row.)"""
    composed = model()
    prompt = PROMPTS[:2]
    start, block_length = prompt.shape[1], 4
    bias = Bias([Rule(causal=False, position=start + 1, token=EOS, row=5)])
    sampler = NemotronDiffusionSampler(block_length, eos_token_id=EOS, pad_token_id=PAD)
    batch = _sample(sampler, composed, prompt=prompt, bias=bias)
    alone = _sample(sampler, composed, prompt=prompt[1:], bias=bias)
    assert batch.lengths is not None and int(batch.lengths[0]) == start + 2
    assert torch.equal(batch.tokens[1], alone.tokens[0])
    assert batch.num_masked is not None and batch.num_masked.tolist() == [0, 0]
    block = slice(start, start + block_length)
    assert not bool((batch.tokens[1, block] == MASK).any())
    expected = reference(
        network_of(composed), prompt, 12, block_length, eos_token_id=EOS, bias=bias
    )
    assert bool((expected.tokens[1, block] == MASK).any())


# --- refusals --------------------------------------------------------------------


class _Counted:
    """Counts the model's predictions."""

    def __init__(self, composed: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls = 0
        predict = composed.predict

        def counted(state: DiffusionState, **options: Any) -> Prediction:
            self.calls += 1
            return predict(state, **options)

        monkeypatch.setattr(composed, "predict", counted)


def _refused(
    composed: Any,
    monkeypatch: pytest.MonkeyPatch,
    run: Callable[[torch.Generator], object],
    error: type[Exception],
    match: str,
) -> None:
    """``run`` raises before any draw from its generator or the global one,
    and before any prediction."""
    counted = _Counted(composed, monkeypatch)
    generator = torch.Generator().manual_seed(3)
    before, global_before = generator.get_state(), torch.get_rng_state()
    with pytest.raises(error, match=match):
        run(generator)
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.get_rng_state(), global_before)
    assert counted.calls == 0


def _canvas_case(name: str) -> dict[str, Any]:
    """Arguments of ``sample`` that the sampler refuses."""
    length = 4 + 6
    if name == "padding":
        mask = torch.ones_like(PROMPTS)
        mask[1, 0] = 0
        return {"prompt_ids": PROMPTS, "attention_mask": mask, "seq_len": length}
    if name == "unequal_prompts":
        ids = torch.full((2, length), 5)
        fixed = torch.zeros(2, length, dtype=torch.bool)
        fixed[0, :4] = True
        fixed[1, :2] = True
        return {"prompt_ids": ids, "prompt_mask": fixed}
    if name == "not_a_prefix":
        ids = torch.full((2, length), 5)
        fixed = torch.zeros(2, length, dtype=torch.bool)
        fixed[:, :3] = True
        fixed[:, 5] = True
        return {"prompt_ids": ids, "prompt_mask": fixed}
    if name == "no_prompt":
        return {"batch_size": 2, "seq_len": length}
    if name == "empty_prefix":
        # Six positions to generate: a whole number of blocks of 3.
        return {"prompt_ids": torch.zeros(2, 0, dtype=torch.long), "seq_len": 6}
    if name == "empty_prompt_mask":
        ids = torch.full((2, 6), 5)
        return {"prompt_ids": ids, "prompt_mask": torch.zeros(2, 6, dtype=torch.bool)}
    assert name == "blocks_do_not_divide"
    return {"prompt_ids": PROMPTS, "seq_len": 4 + 7}


CANVASES = {
    "padding": (IncompatibleComponentsError, "padding"),
    "unequal_prompts": (ValueError, "same length"),
    "not_a_prefix": (ValueError, "prefix"),
    "no_prompt": (ValueError, "prompt"),
    "empty_prefix": (ValueError, "empty"),
    "empty_prompt_mask": (ValueError, "empty"),
    "blocks_do_not_divide": (ValueError, "block_length"),
}


@pytest.mark.parametrize("name", list(CANVASES))
def test_a_canvas_it_cannot_fill_is_refused_before_any_draw_or_call(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    composed = model()
    error, match = CANVASES[name]
    sampler = NemotronDiffusionSampler(3, temperature=1.0)
    _refused(
        composed,
        monkeypatch,
        lambda generator: sampler.sample(
            composed, generator=generator, **_canvas_case(name)
        ),
        error,
        match,
    )


def test_a_fixed_position_after_a_generated_one_is_refused_with_the_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    composed = model()
    sampler = NemotronDiffusionSampler(3, eos_token_id=EOS, pad_token_id=PAD)
    _refused(
        composed,
        monkeypatch,
        lambda generator: sampler.sample(
            composed, generator=generator, **_canvas_case("not_a_prefix")
        ),
        ValueError,
        "after a generated one",
    )


def _without_logits() -> Any:
    composed = model()
    composed.swap(parameterization=SUBSParameterization())
    return composed


def _without_structure() -> Any:
    backbone = Backbone(hidden_size=8)
    return ComposedModel(
        MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK),
        TokenDenoiser(backbone, VOCAB),
        SoftmaxParameterization(),
        MDLMObjective(),
    )


class _StructureOnly(TokenDenoiser):
    """A network that declares structured attention but not position ids."""

    capabilities = ("attention_structure",)

    def forward(self, state: DiffusionState) -> Tensor:
        return super().forward(state)


class _WithNetwork(ComposedModel):
    """The stand-in model, with its network under the composed model's
    name."""

    @property
    def network(self) -> nn.Module:
        return self.denoiser


def _without_position_ids() -> Any:
    return _WithNetwork(
        MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK),
        _StructureOnly(Backbone(hidden_size=8), VOCAB),
        SoftmaxParameterization(),
        MDLMObjective(),
    )


MODELS = {
    "a_parameterization_without_logits": (
        _without_logits,
        IncompatibleComponentsError,
        "logits",
    ),
    "a_model_without_a_network_that_declares_structures": (
        _without_structure,
        IncompatibleComponentsError,
        "attention_structure",
    ),
    "a_network_with_structures_without_position_ids": (
        _without_position_ids,
        IncompatibleComponentsError,
        "a network with position_ids",
    ),
}


@pytest.mark.parametrize("name", list(MODELS))
def test_a_model_it_cannot_sample_is_refused_before_any_draw_or_call(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, error, match = MODELS[name]
    composed = build()
    sampler = NemotronDiffusionSampler(3, temperature=1.0)
    _refused(
        composed,
        monkeypatch,
        lambda generator: sampler.sample(
            composed, prompt_ids=PROMPTS, seq_len=10, generator=generator
        ),
        error,
        match,
    )


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"eos_token_id": MASK, "pad_token_id": PAD}, "mask token"),
        ({"eos_token_id": [EOS, MASK], "pad_token_id": PAD}, "mask token"),
        ({"eos_token_id": EOS, "pad_token_id": MASK}, "mask token"),
    ],
)
def test_an_end_of_sequence_id_that_is_the_mask_is_refused_before_any_draw_or_call(
    options: dict[str, Any], match: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    composed = model()
    sampler = NemotronDiffusionSampler(3, temperature=1.0, **options)
    _refused(
        composed,
        monkeypatch,
        lambda generator: sampler.sample(
            composed, prompt_ids=PROMPTS, seq_len=10, generator=generator
        ),
        ValueError,
        match,
    )


def test_logits_declared_but_not_returned_fail_at_the_first_call_before_a_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The declaration cannot be checked before a call: the first prediction
    (the call on the prompt) refuses, before the seed is drawn."""
    composed = model()

    def without_logits(
        raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        return Prediction(log_probs=raw.float().log_softmax(-1))

    # The parameterization still declares logits in provides.
    monkeypatch.setattr(composed.parameterization, "forward", without_logits)
    counted = _Counted(composed, monkeypatch)
    generator = torch.Generator().manual_seed(3)
    before = generator.get_state()
    with pytest.raises(IncompatibleComponentsError, match="logits"):
        NemotronDiffusionSampler(3, temperature=1.0).sample(
            composed, prompt_ids=PROMPTS, seq_len=10, generator=generator
        )
    assert counted.calls == 1
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        (lambda: NemotronDiffusionSampler(0), ValueError, "block_length"),
        (
            lambda: NemotronDiffusionSampler(2, temperature=-1.0),
            ValueError,
            "temperature",
        ),
        (
            lambda: NemotronDiffusionSampler(2, temperature=math.inf),
            ValueError,
            "temperature",
        ),
        (
            lambda: NemotronDiffusionSampler(2, threshold=math.nan),
            ValueError,
            "threshold",
        ),
        (
            lambda: NemotronDiffusionSampler(2, threshold=math.inf),
            ValueError,
            "threshold",
        ),
        (
            lambda: NemotronDiffusionSampler(
                2,
                threshold=True,
            ),
            TypeError,
            "threshold",
        ),
        (
            lambda: NemotronDiffusionSampler(2, eos_token_id=EOS),
            ValueError,
            "pad_token_id",
        ),
        (
            lambda: NemotronDiffusionSampler(2, eos_token_id=[]),
            ValueError,
            "eos_token_id",
        ),
        (
            lambda: NemotronDiffusionSampler(
                2,
                use_cache=1,  # ty: ignore[invalid-argument-type] - on purpose
            ),
            TypeError,
            "use_cache",
        ),
        (
            lambda: NemotronDiffusionSampler(2, use_cache=True),
            NotImplementedError,
            "use_cache",
        ),
    ],
)
def test_the_constructor_checks_its_arguments(
    build: Callable[[], object], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        build()


def test_there_is_no_step_form(monkeypatch: pytest.MonkeyPatch) -> None:
    composed = model()
    counted = _Counted(composed, monkeypatch)
    with pytest.raises(ValueError, match="step form"):
        NemotronDiffusionSampler(3).scheduler(composed)
    assert counted.calls == 0


# --- randomness ------------------------------------------------------------------


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_every_draw_comes_from_the_generator(threshold: float | None) -> None:
    """The global generator is not used and disturbing it changes nothing;
    another seed changes the sample."""
    composed = model(torch.float32)
    sampler = NemotronDiffusionSampler(3, threshold=threshold, temperature=1.0)
    torch.manual_seed(1)
    before = torch.get_rng_state()
    first = _sample(sampler, composed, seed=7)
    assert torch.equal(torch.get_rng_state(), before)
    torch.manual_seed(12345)
    torch.rand(1000)
    assert torch.equal(_sample(sampler, composed, seed=7).tokens, first.tokens)
    others = [_sample(sampler, composed, seed=seed).tokens for seed in (8, 9)]
    assert any(not torch.equal(first.tokens, other) for other in others)


def test_without_a_generator_the_default_generator_is_used() -> None:
    composed = model(torch.float32)
    sampler = NemotronDiffusionSampler(3, temperature=1.0)
    torch.manual_seed(3)
    first = _sample(sampler, composed, seed=None)
    torch.manual_seed(3)
    assert torch.equal(_sample(sampler, composed, seed=None).tokens, first.tokens)


def test_at_temperature_zero_nothing_is_drawn() -> None:
    composed = model()
    generator = torch.Generator().manual_seed(4)
    before = generator.get_state()
    NemotronDiffusionSampler(2, threshold=0.5).sample(
        composed, prompt_ids=PROMPTS, seq_len=10, generator=generator
    )
    assert torch.equal(generator.get_state(), before)


# --- the output ------------------------------------------------------------------


def test_the_output_without_the_rule() -> None:
    composed = model()
    sampler = NemotronDiffusionSampler(3)
    assert not sampler.variable_length
    out = _sample(sampler, composed)
    assert out.lengths is None
    assert torch.equal(out.tokens[:, :4], PROMPTS)
    assert out.num_masked is not None and out.num_masked.tolist() == [0, 0, 0]
    assert out.final_state is None


def test_the_rule_sets_variable_length() -> None:
    assert NemotronDiffusionSampler(
        3, eos_token_id=EOS, pad_token_id=PAD
    ).variable_length


# --- the configuration -----------------------------------------------------------


def test_the_configuration_writes_every_argument() -> None:
    assert to_config(NemotronDiffusionSampler(32)) == {
        "type": "nemotron_diffusion",
        "block_length": 32,
        "threshold": None,
        "temperature": 0.0,
        "eos_token_id": None,
        "pad_token_id": None,
        "use_cache": False,
    }
    sampler = NemotronDiffusionSampler(
        8, threshold=0.9, temperature=0.5, eos_token_id=[2, 11], pad_token_id=0
    )
    config = to_config(sampler)
    assert config["threshold"] == 0.9 and config["eos_token_id"] == [2, 11]
    rebuilt = from_config(config, kind=Sampler)
    assert isinstance(rebuilt, NemotronDiffusionSampler)
    assert to_config(rebuilt) == config
    short = Sampler.from_config({"type": "nemotron_diffusion", "block_length": 4})
    assert to_config(short) == to_config(NemotronDiffusionSampler(4))


def test_the_sampler_is_saved_with_the_model(tmp_path: Any) -> None:
    composed = model()
    sampler = NemotronDiffusionSampler(
        4, threshold=0.9, eos_token_id=EOS, pad_token_id=PAD
    )
    composed.config.sampler = to_config(sampler)
    composed.save_pretrained(tmp_path)
    loaded = DiffusionLanguageModel.from_pretrained(tmp_path)
    rebuilt = default_sampler(loaded)
    assert isinstance(rebuilt, NemotronDiffusionSampler)
    assert to_config(rebuilt) == to_config(sampler)
    first = _sample(rebuilt, loaded.to(torch.float64))
    second = _sample(sampler, composed)
    assert torch.equal(first.tokens, second.tokens)
