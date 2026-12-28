"""``NemotronLabsDiffusionModel.generate``: the publishers' arguments and
return value, computed by DLMKit's sampler.

The expected ids (prompt included, cut one past the first end-of-sequence
token) and number of calls are those of the reference of the publishers'
routine (``tests/support/nemotron_reference.py``), which has its own loop and
calls transformers' backbone itself. The reference was written from a
description in words: agreement with it says nothing about the publishers'
own code, its outputs or the published weights, none of which is used here.
The models are small and random, on the CPU; most comparisons are in float64,
and a bias on the output layer (the same on both sides) places the tokens
that a case needs.

The sampler's own output is compared too: it holds the same tokens up to the
row's end, padding after it, and another count of calls. The rest checks what
is refused, what ``generate`` leaves unchanged, and what inheriting
transformers' ``GenerationMixin`` brings: a generation configuration that is
read, saved and never used by ``generate``.
"""

import inspect
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import GenerationConfig, GenerationMixin

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import nemotron_diffusion_method
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)
from dlmkit.samplers import NemotronDiffusionSampler
from dlmkit.types import DiffusionState
from tests.models.test_nemotron_loading import _load, _published
from tests.models.test_tied_embeddings import _transformers_warnings
from tests.support import nemotron_reference as routine
from tests.support import published_layouts
from tests.support.comparisons import assert_same, assert_same_prediction
from tests.support.nemotron_reference import MASK, Bias, Rule

pytestmark = pytest.mark.filterwarnings("error")

BASE_EOS, INSTRUCT_EOS = 2, 11
PROMPT = 3
BLOCK = 4


@pytest.fixture(autouse=True)
def _default_generator() -> Iterator[None]:
    """``generate`` draws from torch's default generator: give it back as it
    was."""
    with torch.random.fork_rng(devices=[]):
        yield


def networks(
    eos: int | list[int] | None = BASE_EOS, dtype: torch.dtype = torch.float64
) -> tuple[NemotronLabsDiffusionModel, NemotronLabsDiffusionModel]:
    """The network the reference drives and the one that generates: two objects
    with the same weights, both with ``eos`` in their configuration."""

    def network() -> NemotronLabsDiffusionModel:
        given = routine.network_of(routine.bound(dtype))
        config = routine.network_config()
        config.eos_token_id = eos
        built = NemotronLabsDiffusionModel(config).to(dtype).eval()
        built.load_state_dict(given.state_dict(), strict=True)
        assert built.config.eos_token_id == eos
        assert built.config.mask_token_id == MASK
        return built

    return network(), network()


def prompt_of(length: int = PROMPT, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(12, MASK, (1, length), generator=generator)


def bias_of(*rules: Rule, eos: int = BASE_EOS) -> Bias:
    """The rules, with ``eos`` and the mask token nowhere else."""
    return Bias(rules, suppressed=(eos, MASK))


def compare(
    pair: tuple[NemotronLabsDiffusionModel, NemotronLabsDiffusionModel],
    prompt: Tensor,
    new: int,
    block: int,
    *,
    bias: Bias | None = None,
    eos: int | None,
    seed: int = 0,
    given: dict[str, Any] | None = None,
    **options: Any,
) -> routine.Reference:
    """``generate`` and the reference, each from torch's default generator
    seeded alike, give the same ids and number of calls. ``eos`` is the
    reference's; ``generate`` gets only ``options`` and ``given``."""
    driven, network = pair
    torch.manual_seed(seed)
    expected = routine.reference(
        driven, prompt, new, block, eos_token_id=eos, bias=bias, **options
    )
    handle = None if bias is None else routine.install(network, bias)
    try:
        torch.manual_seed(seed)
        out = network.generate(prompt, new, block, **options, **(given or {}))
    finally:
        if handle is not None:
            handle.remove()
    assert type(out) is tuple and len(out) == 2
    ids, nfe = out
    assert_same(ids, expected.tokens, "ids")
    assert type(nfe) is int
    assert nfe == expected.nfe
    return expected


# --- the routine's ids and number of calls ------------


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("threshold", [None, 0.2, 0.9])
@pytest.mark.parametrize(("length", "block"), [(1, 4), (3, 1), (6, 2)])
def test_without_an_eos_the_whole_length_is_the_routines(
    length: int, block: int, threshold: float | None, temperature: float
) -> None:
    expected = compare(
        networks(),
        prompt_of(length),
        3 * block,
        block,
        bias=bias_of(),
        eos=BASE_EOS,
        seed=3,
        threshold=threshold,
        temperature=temperature,
    )
    assert expected.tokens.shape == (1, length + 3 * block)


# Where the EOS is placed, in tokens after the prompt: the first or the second
# block, as its seed, inside it, and as its last token.
@pytest.mark.parametrize("offset", [0, 1, 3, 4, 6, 7])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("threshold", [None, 0.2])
@pytest.mark.parametrize("eos", [BASE_EOS, INSTRUCT_EOS], ids=["base", "instruct"])
def test_the_configurations_eos_ends_the_output_as_in_the_routine(
    eos: int, threshold: float | None, temperature: float, offset: int
) -> None:
    """No ``eos_token_id`` is given: the one of the configuration is used, 2
    as in the Base models or 11 as in the Instruct ones. An EOS as a seed is
    where the sampler counts one call fewer than the routine."""
    position = PROMPT + offset
    seed = offset % BLOCK == 0
    rule = Rule(causal=seed, position=position - 1 if seed else position, token=eos)
    expected = compare(
        networks(eos),
        prompt_of(),
        3 * BLOCK,
        BLOCK,
        bias=bias_of(rule, eos=eos),
        eos=eos,
        seed=5,
        threshold=threshold,
        temperature=temperature,
    )
    assert expected.tokens.shape == (1, position + 1)
    assert int(expected.tokens[0, -1]) == eos


def test_with_blocks_of_one_position_an_eos_seed_takes_no_block_call() -> None:
    rule = Rule(causal=True, position=PROMPT, token=BASE_EOS)
    expected = compare(networks(), prompt_of(), 5, 1, bias=bias_of(rule), eos=BASE_EOS)
    assert expected.calls == ["prompt", "commit", "commit"]


def test_an_eos_revealed_over_a_masked_seed_is_not_counted_as_a_seed() -> None:
    """The seed is the mask token and the first block call reveals an EOS at
    its position: the output ends at the block's first position, as with an
    EOS seed, but both sides made the same calls."""
    rules = (
        Rule(causal=True, position=PROMPT - 1, token=MASK),
        Rule(causal=False, position=PROMPT, token=BASE_EOS),
    )
    expected = compare(
        networks(),
        prompt_of(),
        2 * BLOCK,
        BLOCK,
        bias=bias_of(*rules),
        eos=BASE_EOS,
        threshold=0.0,
    )
    assert expected.tokens.shape == (1, PROMPT + 1)
    assert expected.calls == ["prompt", "block", "commit"]


@pytest.mark.parametrize("eos_offset", [2, 6], ids=["same-block", "later-block"])
@pytest.mark.parametrize("threshold", [None, 0.2])
def test_a_mask_left_before_the_eos_gives_the_routines_output(
    threshold: float | None, eos_offset: int
) -> None:
    """The mask token is revealed at one position again and again, so it stays
    masked, and an EOS follows. The routine stops after the EOS's block and
    returns the mask token within its ids; the sampler does not end such a
    row and goes on to the full length. ``generate`` returns the routine's
    ids and count."""
    network = networks()
    # The mask token is chosen with less confidence than the EOS, so that it
    # does not take every reveal of the block.
    rules = (
        Rule(causal=False, position=PROMPT + 1, token=MASK, strength=10.0),
        Rule(causal=False, position=PROMPT + eos_offset, token=BASE_EOS),
    )
    bias = bias_of(*rules)
    prompt = prompt_of()
    expected = compare(
        network,
        prompt,
        4 * BLOCK,
        BLOCK,
        bias=bias,
        eos=BASE_EOS,
        threshold=threshold,
    )
    assert int(expected.tokens[0, PROMPT + 1]) == MASK
    assert expected.tokens.shape == (1, PROMPT + eos_offset + 1)
    handle = routine.install(network[1], bias)
    try:
        out = _sampler(threshold=threshold).sample(
            network[1],
            method=nemotron_diffusion_method(mask_token_id=MASK),
            prompt_ids=prompt,
            seq_len=PROMPT + 4 * BLOCK,
        )
    finally:
        handle.remove()
    assert out.lengths is not None and out.lengths.tolist() == [PROMPT + 4 * BLOCK]
    assert out.nfe is not None and out.nfe > expected.nfe


@dataclass(frozen=True)
class _Often(Bias):
    """The EOS and the mask token are likely everywhere."""

    eos_strength: float = 0.0
    mask_strength: float = 0.0

    def __call__(
        self, logits: Tensor, first_tokens: Tensor, offset: int, causal: bool
    ) -> Tensor:
        out = logits.clone()
        out[..., BASE_EOS] += self.eos_strength
        out[..., MASK] += self.mask_strength
        return out


def _endings(reference: routine.Reference, block: int) -> set[str]:
    """What happened in a run of the reference that ``generate`` must tell
    apart."""
    generated = reference.tokens[0, PROMPT:]
    if BASE_EOS not in generated.tolist():
        return {"no eos"}
    found = set()
    if MASK in generated.tolist():
        found.add("mask before the eos")
    if (len(generated) - 1) % block == 0:
        lo = reference.tokens.shape[1] - 1
        # The block as its first call got it (or, without a block call, as
        # the causal call after it did).
        first = next(x for x in reference.inputs if x.shape[1] == lo + block)
        kind = "seed" if int(first[0, lo]) == BASE_EOS else "over a masked seed"
        found.add(f"eos {kind}")
    else:
        found.add("eos inside")
    return found


@pytest.mark.parametrize("threshold", [None, 0.2])
@pytest.mark.parametrize("block", [1, 3, 4])
def test_many_seeded_runs_give_the_routines_ids_and_calls(
    block: int, threshold: float | None
) -> None:
    """Every ending of the routine occurs among the runs, those with a mask
    left before the EOS included."""
    pair = networks()
    seen: Counter[str] = Counter()
    for seed in range(120):
        strength = float(seed % 3)
        expected = compare(
            pair,
            prompt_of(seed=seed),
            4 * block,
            block,
            bias=_Often(eos_strength=2.0, mask_strength=2.0 + strength),
            eos=BASE_EOS,
            seed=seed,
            threshold=threshold,
            temperature=1.0,
        )
        seen.update(_endings(expected, block))
    endings = {"no eos", "mask before the eos", "eos seed", "eos over a masked seed"}
    if block > 1:
        endings.add("eos inside")
    assert set(seen) == endings


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_narrower_dtypes_give_the_routines_output(dtype: torch.dtype) -> None:
    rule = Rule(causal=False, position=PROMPT + 6, token=BASE_EOS)
    compare(
        networks(dtype=dtype),
        prompt_of(),
        3 * BLOCK,
        BLOCK,
        bias=bias_of(rule),
        eos=BASE_EOS,
        seed=7,
        threshold=0.2,
        temperature=0.8,
    )


# --- the end-of-sequence id ------------


def test_a_given_eos_replaces_the_configurations() -> None:
    rules = (
        Rule(causal=False, position=PROMPT + 1, token=BASE_EOS),
        Rule(causal=False, position=PROMPT + 6, token=INSTRUCT_EOS),
    )
    bias = Bias(rules, suppressed=(BASE_EOS, INSTRUCT_EOS, MASK))
    expected = compare(
        networks(BASE_EOS),
        prompt_of(),
        3 * BLOCK,
        BLOCK,
        bias=bias,
        eos=INSTRUCT_EOS,
        given={"eos_token_id": INSTRUCT_EOS},
    )
    assert expected.tokens.shape == (1, PROMPT + 7)
    assert int(expected.tokens[0, PROMPT + 1]) == BASE_EOS


def test_a_configuration_without_an_eos_ends_no_row() -> None:
    rule = Rule(causal=False, position=PROMPT + 1, token=BASE_EOS)
    expected = compare(
        networks(None), prompt_of(), 2 * BLOCK, BLOCK, bias=bias_of(rule), eos=None
    )
    assert expected.tokens.shape == (1, PROMPT + 2 * BLOCK)


def test_any_id_of_a_list_in_the_configuration_ends_the_output() -> None:
    """transformers' configurations may hold several ids; the reference takes
    one, the id that occurs."""
    rule = Rule(causal=False, position=PROMPT + 6, token=INSTRUCT_EOS)
    expected = compare(
        networks([BASE_EOS, INSTRUCT_EOS]),
        prompt_of(),
        3 * BLOCK,
        BLOCK,
        bias=Bias((rule,), suppressed=(BASE_EOS, INSTRUCT_EOS, MASK)),
        eos=INSTRUCT_EOS,
    )
    assert expected.tokens.shape == (1, PROMPT + 7)


def test_an_eos_in_the_prompt_does_not_end_the_output() -> None:
    prompt = torch.tensor([[BASE_EOS, 20, BASE_EOS]])
    expected = compare(
        networks(), prompt, 2 * BLOCK, BLOCK, bias=bias_of(), eos=BASE_EOS
    )
    assert expected.tokens.shape == (1, PROMPT + 2 * BLOCK)


# --- the sampler and the default generator ------------


def _sampler(**options: Any) -> NemotronDiffusionSampler:
    return NemotronDiffusionSampler(
        BLOCK, eos_token_id=BASE_EOS, pad_token_id=0, use_cache=True, **options
    )


def _bound(network: NemotronLabsDiffusionModel) -> BoundMethod:
    return nemotron_diffusion_method(mask_token_id=MASK).bind(network)


def test_the_draws_are_those_of_the_sampler_from_the_default_generator() -> None:
    """The sampler without a generator draws from torch's default one: its
    output changes with ``torch.manual_seed``, is that of an explicit
    generator of the same seed, and leaves the default generator in that
    generator's state. ``generate`` seeded alike gives the same tokens and
    the same state."""
    _, network = networks()
    prompt = prompt_of()
    length = PROMPT + 3 * BLOCK
    sampler = _sampler(temperature=0.8)
    outputs = []
    for seed in range(6):
        explicit = torch.Generator().manual_seed(seed)
        expected = sampler.sample_bound(
            _bound(network), prompt_ids=prompt, seq_len=length, generator=explicit
        )
        torch.manual_seed(seed)
        out = sampler.sample_bound(_bound(network), prompt_ids=prompt, seq_len=length)
        assert_same(out.tokens, expected.tokens, "tokens")
        assert torch.equal(torch.get_rng_state(), explicit.get_state())
        torch.manual_seed(seed)
        ids, _ = network.generate(prompt, 3 * BLOCK, BLOCK, temperature=0.8)
        assert expected.lengths is not None
        assert_same(ids, expected.tokens[:, : int(expected.lengths[0])], "ids")
        assert torch.equal(torch.get_rng_state(), explicit.get_state())
        outputs.append(tuple(ids[0].tolist()))
    assert len(set(outputs)) > 1


@dataclass(frozen=True)
class _Kinds(Bias):
    """A bias that keeps, for each call, whether it is causal."""

    causal: list[bool] = field(default_factory=list)

    def __call__(
        self, logits: Tensor, first_tokens: Tensor, offset: int, causal: bool
    ) -> Tensor:
        self.causal.append(causal)
        return super().__call__(logits, first_tokens, offset, causal)


def _state_after(causal_calls: list[bool], seed: int) -> Tensor:
    """The default generator's state after the draws of these calls: a token
    after a causal call, a uniform per block position and token after a block
    call."""
    torch.manual_seed(seed)
    for causal in causal_calls:
        if causal:
            torch.multinomial(torch.ones(1, routine.VOCAB, dtype=torch.float64), 1)
        else:
            torch.rand((1, BLOCK, routine.VOCAB), dtype=torch.float64)
    return torch.get_rng_state()


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("ending", ["no-eos", "mask-before-the-eos"])
def test_the_draws_that_differ_from_the_routines(
    ending: str, temperature: float
) -> None:
    """The ids and the count are the routine's, but above temperature 0 the
    default generator ends in another state. Without an EOS the reference
    drew one more token, after its last block. With a mask left before the
    EOS, ``generate`` drew more than the reference: it went on to the full
    length. At temperature 0 neither draws."""
    seed = 1
    (driven, network), prompt = networks(), prompt_of()
    rules = (
        Rule(causal=False, position=PROMPT + 1, token=MASK, strength=20.0),
        Rule(causal=False, position=PROMPT + 2, token=BASE_EOS),
    )
    given = rules if ending == "mask-before-the-eos" else ()
    theirs, mine = (_Kinds(given, suppressed=(BASE_EOS, MASK)) for _ in range(2))
    arguments = (prompt, 3 * BLOCK, BLOCK)
    torch.manual_seed(seed)
    expected = routine.reference(
        driven, *arguments, temperature=temperature, eos_token_id=BASE_EOS, bias=theirs
    )
    routine_state = torch.get_rng_state()
    handle = routine.install(network, mine)
    torch.manual_seed(seed)
    ids, nfe = network.generate(*arguments, temperature=temperature)
    state = torch.get_rng_state()
    handle.remove()
    assert_same(ids, expected.tokens, "ids")
    assert nfe == expected.nfe
    if ending == "no-eos":
        assert theirs.causal == [*mine.causal, True]
    else:
        assert MASK in ids[0].tolist() and int(ids[0, -1]) == BASE_EOS
        # The same calls up to the routine's last one, then more.
        shared = len(theirs.causal)
        assert mine.causal[:shared] == theirs.causal
        assert len(mine.causal) > shared
    if temperature == 0:
        assert torch.equal(state, routine_state)
        return
    assert not torch.equal(state, routine_state)
    assert torch.equal(state, _state_after(mine.causal, seed))
    assert torch.equal(routine_state, _state_after(theirs.causal, seed))


def test_temperature_0_is_the_default_and_draws_nothing() -> None:
    _, network = networks()
    before = torch.get_rng_state()
    first = network.generate(prompt_of(), 2 * BLOCK, BLOCK)
    assert torch.equal(torch.get_rng_state(), before)
    again = network.generate(
        prompt_of(), 2 * BLOCK, BLOCK, threshold=None, temperature=0.0
    )
    assert_same(first[0], again[0], "ids")
    assert first[1] == again[1]


def test_every_call_after_the_prompt_reads_the_cache() -> None:
    """The network computes the prompt once, then one block per call,
    although ``use_cache`` is False in the model's and the generation
    configuration."""
    _, network = networks()
    assert network.config.use_cache is False
    network.generation_config.use_cache = False
    lengths: list[int] = []

    def hook(module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        lengths.append(kwargs["input_ids"].shape[1])

    handle = network.register_forward_pre_hook(hook, with_kwargs=True)
    bias = routine.install(network, bias_of())
    try:
        network.generate(prompt_of(6), 3 * BLOCK, BLOCK)
    finally:
        handle.remove()
        bias.remove()
    assert lengths[0] == 6
    assert set(lengths[1:]) == {BLOCK}


def test_the_signature_is_the_publishers() -> None:
    parameters = inspect.signature(NemotronLabsDiffusionModel.generate).parameters
    assert {name: each.default for name, each in parameters.items()} == {
        "self": inspect.Parameter.empty,
        "prompt_ids": inspect.Parameter.empty,
        "max_new_tokens": inspect.Parameter.empty,
        "block_length": inspect.Parameter.empty,
        "threshold": None,
        "causal_context": True,
        "temperature": 0.0,
        "eos_token_id": None,
        "max_thinking_tokens": None,
        "end_think_token_id": None,
    }
    assert list(parameters)[1:] == [
        "prompt_ids",
        "max_new_tokens",
        "block_length",
        "threshold",
        "causal_context",
        "temperature",
        "eos_token_id",
        "max_thinking_tokens",
        "end_think_token_id",
    ]
    kinds = {each.kind for each in parameters.values()}
    assert kinds == {inspect.Parameter.POSITIONAL_OR_KEYWORD}


# --- what is refused ------------


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("causal_context", False),
        ("max_thinking_tokens", 8),
        ("max_thinking_tokens", 0),
        ("end_think_token_id", 13),
    ],
)
def test_an_argument_not_reproduced_is_refused_before_any_call(
    name: str, value: Any
) -> None:
    _, network = networks()
    network.register_forward_pre_hook(_never)
    with pytest.raises(NotImplementedError, match=rf"{name}[\s\S]*sampler\.sample"):
        network.generate(prompt_of(), BLOCK, BLOCK, **{name: value})


def _never(*_: Any) -> None:
    raise AssertionError("the network was called")


def test_the_defaults_of_the_refused_arguments_can_be_passed() -> None:
    _, network = networks()
    given = network.generate(
        prompt_of(),
        BLOCK,
        BLOCK,
        causal_context=True,
        max_thinking_tokens=None,
        end_think_token_id=None,
    )
    plain = network.generate(prompt_of(), BLOCK, BLOCK)
    assert_same(given[0], plain[0], "ids")
    assert given[1] == plain[1]


def test_more_than_one_row_is_refused() -> None:
    _, network = networks()
    network.register_forward_pre_hook(_never)
    with pytest.raises(NotImplementedError, match=r"one row[\s\S]*sampler\.sample"):
        network.generate(prompt_of().expand(2, -1), BLOCK, BLOCK)


@pytest.mark.parametrize(
    ("new", "block", "message"),
    [
        (BLOCK + 1, BLOCK, "multiple of block_length"),
        (BLOCK - 1, BLOCK, "multiple of block_length"),
        (0, BLOCK, "max_new_tokens"),
        (-BLOCK, BLOCK, "max_new_tokens"),
        (BLOCK, 0, "block_length"),
    ],
)
def test_a_length_that_is_not_a_number_of_blocks_is_refused(
    new: int, block: int, message: str
) -> None:
    _, network = networks()
    network.register_forward_pre_hook(_never)
    with pytest.raises(ValueError, match=message):
        network.generate(prompt_of(), new, block)


@pytest.mark.parametrize(
    ("prompt", "error"),
    [
        (torch.tensor([20, 21, 22]), ValueError),
        (torch.zeros(1, 0, dtype=torch.long), ValueError),
        (torch.zeros(0, 3, dtype=torch.long), ValueError),
        (torch.tensor([[20, MASK, 22]]), ValueError),
        ([[20, 21, 22]], TypeError),
    ],
    ids=["one-dimension", "empty", "no-row", "mask", "list"],
)
def test_a_prompt_the_sampler_refuses_is_refused(
    prompt: Any, error: type[Exception]
) -> None:
    _, network = networks()
    network.register_forward_pre_hook(_never)
    with pytest.raises(error):
        network.generate(prompt, BLOCK, BLOCK)


def test_a_rotary_embedding_without_the_cache_is_refused() -> None:
    _, network = networks()
    config = NemotronLabsDiffusionConfig(
        **{
            **network.config.to_dict(),
            "rope_parameters": {
                "rope_type": "dynamic",
                "rope_theta": 10000.0,
                "factor": 2.0,
                "llama_4_scaling_beta": 0.1,
                "original_max_position_embeddings": routine.MAX_POSITIONS,
            },
        }
    )
    with pytest.raises(IncompatibleComponentsError, match="prefix_cache"):
        NemotronLabsDiffusionModel(config).generate(prompt_of(), BLOCK, BLOCK)


def test_the_publishers_other_generation_methods_are_absent() -> None:
    for name in ("ar_generate", "linear_spec_generate"):
        assert not hasattr(NemotronLabsDiffusionModel, name)


# --- the model card's call ------------


def test_the_call_of_the_model_card_runs_on_a_small_published_checkpoint(
    tmp_path: Path,
) -> None:
    """The arguments of the card's example, with an EOS id in the place of
    its tokenizer's, on a small random checkpoint in the published layout.
    The card's own run (the published weights in bfloat16 on a GPU) is not
    this one."""
    _, driven = _published(tmp_path)
    network = _load(tmp_path)
    assert (published_layouts.NEMOTRON_MASK, network.config.mask_token_id) == (
        MASK,
        MASK,
    )
    prompt = prompt_of(5)
    expected = routine.reference(
        driven, prompt, 512, 32, threshold=0.9, eos_token_id=BASE_EOS
    )
    ids, nfe = network.generate(
        prompt,
        max_new_tokens=512,
        block_length=32,
        threshold=0.9,
        eos_token_id=BASE_EOS,
    )
    assert_same(ids, expected.tokens, "ids")
    assert nfe == expected.nfe


# --- what generate leaves unchanged ------------


def _raise(*_: Any) -> None:
    raise RuntimeError("stopped")


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_generate_leaves_the_model_as_it_was(fails: bool) -> None:
    _, network = networks()
    network.train()
    network.encoder.layers[0].eval()
    modes = [module.training for module in network.modules()]
    weights = {name: value.clone() for name, value in network.state_dict().items()}
    config = network.config.to_dict()
    generation = network.generation_config.to_dict()
    attributes = set(vars(network))
    children = [name for name, _ in network.named_modules()]
    prompt = prompt_of()
    given = prompt.clone()
    if fails:
        handle = network.encoder.layers[1].register_forward_hook(_raise)
        with pytest.raises(RuntimeError, match="stopped"):
            network.generate(prompt, 2 * BLOCK, BLOCK)
        handle.remove()
    else:
        ids, _ = network.generate(prompt, 2 * BLOCK, BLOCK)
        assert not ids.requires_grad
    assert_same(prompt, given, "prompt")
    assert [module.training for module in network.modules()] == modes
    assert network.config.is_causal is False
    assert network.config.to_dict() == config
    assert network.generation_config.to_dict() == generation
    assert set(vars(network)) == attributes
    assert [name for name, _ in network.named_modules()] == children
    assert not network._forward_hooks and not network._forward_pre_hooks
    assert network.state_dict().keys() == weights.keys()
    for name, value in network.state_dict().items():
        assert_same(value, weights[name], name)
    assert all(parameter.grad is None for parameter in network.parameters())


def test_a_bound_method_predicts_the_same_before_and_after() -> None:
    _, network = networks()
    bound = _bound(network)
    state = DiffusionState(
        x=torch.tensor([[20, MASK, 22, MASK]]), t=torch.tensor([0.5])
    )
    with torch.no_grad():
        before = bound.predict(state)
        first = network.generate(prompt_of(), 2 * BLOCK, BLOCK)
        assert_same_prediction(bound.predict(state), before)
        assert_same_prediction(_bound(network).predict(state), before)
    again = network.generate(prompt_of(), 2 * BLOCK, BLOCK)
    assert_same(first[0], again[0], "ids")


# --- transformers' generation configuration ------------

PUBLISHED_GENERATION = {
    "_from_model_config": True,
    "bos_token_id": 1,
    "eos_token_id": INSTRUCT_EOS,
    "transformers_version": "5.0.0",
    "use_cache": False,
}
"""The content of the published 8B Instruct model's generation_config.json."""


def _set(config: GenerationConfig) -> dict[str, Any]:
    """The fields of a generation configuration that are set, without its
    version."""
    return {
        key: value
        for key, value in config.to_diff_dict().items()
        if key not in ("transformers_version", "_from_model_config")
    }


def test_the_model_can_generate_for_transformers() -> None:
    assert GenerationMixin in NemotronLabsDiffusionModel.__bases__
    assert NemotronLabsDiffusionModel.can_generate() is True
    # generate is the class's own, not transformers' autoregressive one.
    assert "generate" in vars(NemotronLabsDiffusionModel)


def test_a_model_built_in_code_takes_the_configurations_ids() -> None:
    _, network = networks(INSTRUCT_EOS)
    assert type(network.generation_config) is GenerationConfig
    assert _set(network.generation_config) == {
        "bos_token_id": 1,
        "eos_token_id": INSTRUCT_EOS,
        "use_cache": False,
        # Fields of the model configuration that transformers copies.
        "output_attentions": False,
        "output_hidden_states": False,
    }


@pytest.mark.parametrize("file", [False, True], ids=["without-file", "with-file"])
def test_loading_and_saving_the_generation_configuration(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    file: bool,
) -> None:
    """A published directory loads without a warning, with and without its
    ``generation_config.json``; the ids come from that file when it is there
    and from ``config.json`` otherwise. A save writes the file, and reading
    it back finds nothing missing, unexpected or mismatched."""
    published, source = tmp_path / "published", tmp_path / "saved"
    state, _ = _published(published)  # its config.json names the EOS 2
    if file:
        (published / "generation_config.json").write_text(
            json.dumps(PUBLISHED_GENERATION)
        )
    with _transformers_warnings(caplog, monkeypatch) as logged:
        network = _load(published)
        network.save_pretrained(source)
        again = _load(source)
    assert not logged
    expected = {
        "bos_token_id": 1,
        "eos_token_id": INSTRUCT_EOS if file else BASE_EOS,
        "use_cache": False,
    }
    for model in (network, again):
        assert _set(model.generation_config) == expected
    assert sorted(path.name for path in source.iterdir()) == [
        "config.json",
        "generation_config.json",
        "model.safetensors",
    ]
    saved = load_file(source / "model.safetensors")
    assert sorted(saved) == sorted(state)
    for name, value in state.items():
        assert_same(saved[name], value, name)
        assert_same(again.state_dict()[name], value, name)


def test_generate_reads_nothing_of_the_generation_configuration(
    tmp_path: Path,
) -> None:
    """Neither its EOS nor its sampling fields: the EOS is the model
    configuration's and the rest are the arguments of ``generate``, as in the
    publishers' routine."""
    published = tmp_path / "published"
    _, driven = _published(published)
    (published / "generation_config.json").write_text(json.dumps(PUBLISHED_GENERATION))
    network = _load(published)
    assert network.config.eos_token_id == BASE_EOS
    assert network.generation_config.eos_token_id == INSTRUCT_EOS
    network.generation_config.do_sample = True
    network.generation_config.temperature = 0.5
    rule = Rule(causal=False, position=PROMPT + 5, token=BASE_EOS)
    expected = compare(
        (driven, network),
        prompt_of(),
        3 * BLOCK,
        BLOCK,
        bias=Bias((rule,), suppressed=(BASE_EOS, INSTRUCT_EOS, MASK)),
        eos=BASE_EOS,
    )
    assert expected.tokens.shape == (1, PROMPT + 6)


# --- the imports ------------

MODULES = (
    "dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion",
    "dlmkit.methods.presets",
    "dlmkit.samplers",
    "dlmkit.models",
)


@pytest.mark.parametrize("first", MODULES)
def test_the_model_the_presets_and_the_samplers_import_in_any_order(
    first: str,
) -> None:
    """``generate`` uses a method preset, the presets import the package of the
    models, and that package imports the model's module: in a fresh
    interpreter, each can be the first import, and ``generate`` then runs."""
    rest = [name for name in MODULES if name != first]
    code = "\n".join(
        [
            *(f"import {name}" for name in (first, *rest)),
            "import torch",
            "from dlmkit.models.nemotron_diffusion import (",
            "    modeling_nemotron_diffusion as m,",
            ")",
            "config = m.NemotronLabsDiffusionConfig(vocab_size=32, hidden_size=16,",
            "    intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,",
            "    num_key_value_heads=1, head_dim=8, mask_token_id=30)",
            "model = m.NemotronLabsDiffusionModel(config)",
            "ids, nfe = model.generate(torch.tensor([[1, 2]]), 4, 4)",
            "print(2 < ids.shape[1] <= 6, nfe >= 2)",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "True"]
