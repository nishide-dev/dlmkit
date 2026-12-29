"""``NemotronLabsDiffusionModel.generate``, and the method and the sampler that
the class declares (``default_method()``, ``default_sampler()``).

``generate`` gives, bit for bit, what the sampler gives, but for the width: the
tokens end where the longest row ends. It is also compared with the reference of
the publishers' routine (``tests/support/nemotron_reference.py``), for one row:
where both make the same choices the ids are the routine's and the counts differ
as documented, and a mask token left before the end-of-sequence token is where
they part. That reference was written from a description in words: agreement
with it says nothing about the publishers' own code. What every class with a
``generate`` shares (a declaration of something else, a sampler of a user's own)
is in ``test_llada_generate.py``. The models are small and random, on the CPU,
and a bias on the output layer places the tokens that a case needs."""

import inspect
import json
import os
import subprocess
import sys
from collections import Counter as Tally
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from torch.distributed.distributed_c10d import (
    destroy_process_group,
    init_process_group,
)
from torch.nn.parallel import DataParallel, DistributedDataParallel
from transformers import AutoModel, PreTrainedModel
from transformers.utils import ModelOutput

from dlmkit.evaluation import (
    GenerationRequest,
    GenerationTask,
    HeldOutBatchOneLoss,
    MaskedLikelihoodBound,
    ScoreEntropyLikelihoodBound,
    TaskScores,
    check_masked_bound,
    evaluate,
    masked_diffusion_nelbo,
    sweep_samplers,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    DiffusionMethod,
    nemotron_diffusion_method,
    nemotron_diffusion_sampler,
)
from dlmkit.models import (
    DiffusionGenerateOutput,
    NemotronLabsDiffusionConfig,
    NemotronLabsDiffusionModel,
)
from dlmkit.registry import to_config
from dlmkit.samplers import LLaDASampler, NemotronDiffusionSampler, StepSampler
from dlmkit.types import DiffusionState
from tests.models.test_nemotron_loading import _published
from tests.models.test_tied_embeddings import _transformers_warnings
from tests.support import nemotron_reference as routine
from tests.support.bits import assert_same_bits, same_values
from tests.support.bound_methods import Counter
from tests.support.comparisons import assert_same_prediction
from tests.support.nemotron_reference import MASK, Bias, Rule
from tests.support.published_checkpoints import (
    CHECKPOINTS,
    generate_arguments,
    made,
)

pytestmark = pytest.mark.filterwarnings("error")

EOS, OTHER_EOS = 2, 11  # the published Base models' id and the Instruct ones'
BLOCK, NEW = 4, 12
# Two rows that the biases below tell apart by their first tokens.
PROMPT = torch.tensor([[20, 21, 22], [30, 31, 32]])
P = PROMPT.shape[1]
CACHED: dict[str, Any] = {"eos_token_id": EOS, "pad_token_id": EOS, "use_cache": True}
NAMES = [
    "block_length",
    "threshold",
    "temperature",
    "eos_token_id",
    "pad_token_id",
    "use_cache",
]

# The settings of generate, and the sampler that they stand for, written out.
SETTINGS: dict[str, tuple[dict[str, Any], NemotronDiffusionSampler]] = {
    "defaults": ({}, NemotronDiffusionSampler(32, threshold=0.9, **CACHED)),
    "blocks": (
        {"block_length": 4},
        NemotronDiffusionSampler(4, threshold=0.9, **CACHED),
    ),
    "a low threshold": (
        {"block_length": 4, "threshold": 0.05},
        NemotronDiffusionSampler(4, threshold=0.05, **CACHED),
    ),
    "a threshold of zero": (
        {"block_length": 4, "threshold": 0.0},
        NemotronDiffusionSampler(4, threshold=0.0, **CACHED),
    ),
    "by count": (
        {"block_length": 4, "threshold": False},
        NemotronDiffusionSampler(4, threshold=None, **CACHED),
    ),
    "temperature": (
        {"block_length": 4, "temperature": 0.8},
        NemotronDiffusionSampler(4, threshold=0.9, temperature=0.8, **CACHED),
    ),
    "one position a block": (
        {"block_length": 1, "temperature": 0.8},
        NemotronDiffusionSampler(1, threshold=0.9, temperature=0.8, **CACHED),
    ),
    "two ids": (
        {"block_length": 4, "eos_token_id": [OTHER_EOS, 13]},
        NemotronDiffusionSampler(
            4,
            threshold=0.9,
            eos_token_id=[OTHER_EOS, 13],
            pad_token_id=OTHER_EOS,
            use_cache=True,
        ),
    ),
    "padding": (
        {"block_length": 4, "pad_token_id": 0},
        NemotronDiffusionSampler(
            4, threshold=0.9, eos_token_id=EOS, pad_token_id=0, use_cache=True
        ),
    ),
    "no cache": (
        {"block_length": 4, "use_cache": False},
        NemotronDiffusionSampler(
            4, threshold=0.9, eos_token_id=EOS, pad_token_id=EOS, use_cache=False
        ),
    ),
}


def _model(
    cls: type[NemotronLabsDiffusionModel] = NemotronLabsDiffusionModel,
    eos: int | list[int] | None = EOS,
    dtype: torch.dtype = torch.float32,
) -> NemotronLabsDiffusionModel:
    """The reference's small network as an instance of ``cls``, with ``eos`` in
    its configuration."""
    config = routine.network_config()
    config.eos_token_id = eos
    model = cls(config).to(dtype)
    weights = routine.network_of(routine.bound(dtype)).state_dict()
    model.load_state_dict(weights, strict=True)
    return model.eval()


def _method() -> DiffusionMethod:
    return nemotron_diffusion_method(mask_token_id=MASK)


def _generator(seed: int = 5) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _seed_at(offset: int, token: int = EOS, row: int | None = None) -> Rule:
    """``token`` as the seed at the generated position ``offset``, the first
    of its block."""
    return Rule(causal=True, position=P + offset - 1, token=token, row=row)


def _revealed_at(
    offset: int, token: int = EOS, row: int | None = None, strength: float = 100.0
) -> Rule:
    return Rule(
        causal=False, position=P + offset, token=token, row=row, strength=strength
    )


# Where the rows end: the rules that place the tokens (an EOS and the mask token
# appear nowhere else), and the end of each row.
ENDINGS: dict[str, tuple[tuple[Rule, ...], list[int]]] = {
    "no end": ((), [P + NEW, P + NEW]),
    "at a seed": ((_seed_at(4),), [P + 5, P + 5]),
    "at the first token": ((_seed_at(0),), [P + 1, P + 1]),
    "inside a block": ((_revealed_at(6),), [P + 7, P + 7]),
    "each its own": (
        (_revealed_at(1, row=20), _seed_at(4, row=30)),
        [P + 2, P + 5],
    ),
    "one row only": ((_revealed_at(1, row=20),), [P + 2, P + NEW]),
    "a mask before it": (
        (_revealed_at(1, token=MASK, row=20, strength=10.0), _revealed_at(2)),
        [P + NEW, P + 3],
    ),
}


def _assert_the_samplers(actual: Any, expected: Any) -> None:
    """A result of ``generate`` against the sampler's: everything is equal, the
    tokens up to the end of the longest row, after which the sampler's hold only
    padding."""
    assert expected.lengths is not None
    end = int(expected.lengths.max())
    assert_same_bits(actual.sequences, expected.tokens[:, :end], "tokens")
    assert actual.nfe == expected.nfe
    assert_same_bits(actual.num_masked, expected.num_masked, "num_masked")
    assert_same_bits(actual.lengths, expected.lengths, "lengths")


def _output(model: NemotronLabsDiffusionModel, *args: Any, **options: Any) -> Any:
    output = model.generate(*args, return_dict_in_generate=True, **options)
    assert not isinstance(output, Tensor)
    return output


# --- generate is the sampler's sample ---------------------------------------------


@pytest.mark.parametrize("name", list(SETTINGS))
def test_generate_gives_what_the_sampler_gives(name: str) -> None:
    """The tokens, the counts and the state of the generator, with the method
    left out and written."""
    model, (settings, sampler) = _model(), SETTINGS[name]
    new = 32 if name == "defaults" else NEW
    counted = Counter(model)
    mine = _generator()
    actual = _output(model, PROMPT, max_new_tokens=new, generator=mine, **settings)
    assert counted.calls == actual.nfe > 1
    cases: list[dict[str, Any]] = [{}, {"method": _method()}]
    for given in cases:
        theirs = _generator()
        expected = sampler.sample(
            model, prompt_ids=PROMPT, seq_len=P + new, generator=theirs, **given
        )
        _assert_the_samplers(actual, expected)
        assert torch.equal(mine.get_state(), theirs.get_state())
    drawn = not torch.equal(mine.get_state(), _generator().get_state())
    assert drawn is bool(settings.get("temperature"))


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("name", list(ENDINGS))
def test_the_rows_end_where_the_sampler_ends_them(
    name: str, temperature: float
) -> None:
    """The output is as wide as its longest row; a row that ended before is
    filled with ``pad_token_id``. A mask token left before the EOS keeps its row
    from ending, and is counted."""
    rules, ends = ENDINGS[name]
    model = _model()
    routine.install(model, Bias(rules))
    options: dict[str, Any] = {"temperature": temperature, "threshold": 0.2}
    mine, theirs = _generator(), _generator()
    actual = _output(
        model,
        PROMPT,
        max_new_tokens=NEW,
        block_length=BLOCK,
        pad_token_id=0,
        generator=mine,
        **options,
    )
    sampler = NemotronDiffusionSampler(
        BLOCK, eos_token_id=EOS, pad_token_id=0, use_cache=True, **options
    )
    expected = sampler.sample(
        model, prompt_ids=PROMPT, seq_len=P + NEW, generator=theirs
    )
    _assert_the_samplers(actual, expected)
    assert torch.equal(mine.get_state(), theirs.get_state())
    assert actual.lengths.tolist() == ends
    assert actual.sequences.shape == (2, max(ends))
    masked = [name == "a mask before it", False]
    assert [count > 0 for count in actual.num_masked.tolist()] == masked
    for row, end in zip(actual.sequences, ends, strict=True):
        assert (row[end - 1] == EOS) == (end < P + NEW)
        assert row[end:].tolist() == [0] * (max(ends) - end)


def test_the_settings_reach_the_tokens_or_the_calls() -> None:
    """The comparisons above are of different samplings: each setting alone
    changes the tokens or, for the cache, what the model is given."""
    model = _model()
    routine.install(model, Bias((_revealed_at(6, row=20),)))
    widths: list[int] = []
    model.register_forward_pre_hook(
        lambda module, args, kwargs: widths.append(kwargs["input_ids"].shape[1]),
        with_kwargs=True,
    )

    def tokens(**settings: Any) -> list[list[int]]:
        settings = {"block_length": BLOCK, **settings}
        ids = model.generate(
            PROMPT, max_new_tokens=NEW, generator=_generator(), **settings
        )
        assert isinstance(ids, Tensor)
        return ids.tolist()

    plain = tokens()
    assert set(widths) == {P, BLOCK}
    widths.clear()
    tokens(use_cache=False)
    assert set(widths) == {P, P + 4, P + 8, P + 12}
    others: dict[str, dict[str, Any]] = {
        "block_length": {"block_length": 6},
        "threshold": {"threshold": 0.0},
        "temperature": {"temperature": 2.0},
        "eos_token_id": {"eos_token_id": 5},
        "pad_token_id": {"pad_token_id": 7},
    }
    for name, settings in others.items():
        assert tokens(**settings) != plain, name


def test_a_threshold_of_false_reveals_by_count_and_none_is_the_default() -> None:
    """``None`` is the preset's 0.9, as for every setting, and not the ``None``
    of the sampler. By count, a block takes one call for each of its masks; a
    threshold of 0 reveals them in one."""
    model = _model()
    routine.install(model, Bias())

    def calls(**settings: Any) -> int:
        output = _output(
            model, PROMPT, max_new_tokens=BLOCK, block_length=BLOCK, **settings
        )
        return output.nfe

    assert calls(threshold=False) == 1 + (BLOCK - 1)
    assert calls(threshold=0.0) == 1 + 1
    declared = model.default_sampler
    assert declared().threshold == declared(threshold=None).threshold == 0.9
    assert declared(threshold=False).threshold is None
    assert declared(threshold=0.0).threshold == 0.0


def test_without_a_generator_torchs_default_one_is_drawn_from() -> None:
    model = _model()
    state = torch.get_rng_state()
    options: dict[str, Any] = {"block_length": BLOCK, "temperature": 0.8}
    try:
        torch.manual_seed(3)
        actual = model.generate(PROMPT, max_new_tokens=NEW, **options)
        after = torch.get_rng_state()
        expected = model.generate(
            PROMPT, max_new_tokens=NEW, generator=_generator(3), **options
        )
        assert isinstance(actual, Tensor) and isinstance(expected, Tensor)
        assert_same_bits(actual, expected, "tokens")
        torch.manual_seed(3)
        assert not torch.equal(torch.get_rng_state(), after)
    finally:
        torch.set_rng_state(state)


def test_the_ids_alone_are_returned_unless_asked() -> None:
    model = _model()
    routine.install(model, Bias((_revealed_at(6),)))
    options: dict[str, Any] = {"max_new_tokens": NEW, "block_length": BLOCK}
    ids = model.generate(PROMPT, **options)
    assert type(ids) is Tensor
    assert ids.shape == (2, P + 7)
    assert torch.equal(ids[:, :P], PROMPT)
    output = _output(model, PROMPT, **options)
    assert type(output) is DiffusionGenerateOutput and isinstance(output, ModelOutput)
    assert_same_bits(output["sequences"], ids, "sequences")
    assert list(output.keys()) == ["sequences", "nfe", "lengths", "num_masked"]


def test_a_mask_without_padding_is_taken_and_changes_nothing() -> None:
    """What a tokenizer returns for prompts of one length."""
    model = _model()
    options: dict[str, Any] = {"max_new_tokens": NEW, "block_length": BLOCK}
    ids = model.generate(PROMPT, **options)
    masked = model.generate(PROMPT, torch.ones_like(PROMPT), **options)
    assert isinstance(ids, Tensor) and isinstance(masked, Tensor)
    assert_same_bits(masked, ids, "tokens")


def test_the_model_is_bound_once(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model()
    bindings: list[Any] = []
    bind = DiffusionMethod.bind

    def recorded_bind(self: DiffusionMethod, given: nn.Module) -> Any:
        bindings.append(given)
        return bind(self, given)

    monkeypatch.setattr(DiffusionMethod, "bind", recorded_bind)
    model.generate(PROMPT, max_new_tokens=4, block_length=BLOCK)
    assert len(bindings) == 1 and bindings[0] is model


def _raise(*_: Any) -> None:
    raise RuntimeError("stopped")


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_generate_leaves_the_model_as_it_was(fails: bool) -> None:
    model = _model()
    model.train()
    model.encoder.layers[0].eval()
    modes = [module.training for module in model.modules()]
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    config, attributes = model.config.to_dict(), set(vars(model))
    options: dict[str, Any] = {"max_new_tokens": NEW, "block_length": BLOCK}
    if fails:
        handle = model.encoder.layers[1].register_forward_hook(_raise)
        with pytest.raises(RuntimeError, match="stopped"):
            model.generate(PROMPT, **options)
        handle.remove()
    else:
        ids = model.generate(PROMPT, **options)
        assert isinstance(ids, Tensor) and not ids.requires_grad
    assert [module.training for module in model.modules()] == modes
    assert model.config.to_dict() == config and model.config.is_causal is False
    assert set(vars(model)) == attributes
    assert not model._forward_hooks and not model._forward_pre_hooks
    for name, value in model.state_dict().items():
        assert_same_bits(value, weights[name], name)
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_the_predictions_are_the_same_before_and_after(fails: bool) -> None:
    """Of a method bound before the generation and of one bound after it, also
    when the generation raised; and a second generation gives the first's
    tokens."""
    model = _model()
    bound = _method().bind(model)
    state = DiffusionState(
        x=torch.tensor([[20, MASK, 22, MASK]]), t=torch.tensor([0.5])
    )
    options: dict[str, Any] = {"max_new_tokens": NEW, "block_length": BLOCK}
    with torch.no_grad():
        before = bound.predict(state)
        first = _output(model, PROMPT, **options)
        if fails:
            handle = model.encoder.layers[1].register_forward_hook(_raise)
            with pytest.raises(RuntimeError, match="stopped"):
                model.generate(PROMPT, **options)
            handle.remove()
        assert_same_prediction(bound.predict(state), before)
        assert_same_prediction(_method().bind(model).predict(state), before)
    again = _output(model, PROMPT, **options)
    assert_same_bits(again.sequences, first.sequences, "tokens")
    assert again.nfe == first.nfe


# --- against the reference of the publishers' routine -------------------------------


@dataclass(frozen=True)
class _Often(Bias):
    """The EOS and the mask token are likely everywhere."""

    eos_strength: float = 0.0
    mask_strength: float = 0.0

    def __call__(
        self, logits: Tensor, first_tokens: Tensor, offset: int, causal: bool
    ) -> Tensor:
        out = logits.clone()
        out[..., EOS] += self.eos_strength
        out[..., MASK] += self.mask_strength
        return out


def _ending(reference: routine.Reference, block: int) -> str:
    """How a run of the reference ended."""
    generated = reference.tokens[0, P:].tolist()
    if EOS not in generated:
        return "no eos"
    if MASK in generated:
        return "mask before the eos"
    if (len(generated) - 1) % block:
        return "eos inside"
    # The block as its first call got it (or, without a block call, as the
    # causal call after it did).
    lo = reference.tokens.shape[1] - 1
    first = next(x for x in reference.inputs if x.shape[1] == lo + block)
    return "eos seed" if int(first[0, lo]) == EOS else "eos over a masked seed"


@pytest.mark.parametrize("threshold", [None, 0.2])
@pytest.mark.parametrize("block", [1, 3, 4])
def test_the_ids_are_the_routines_unless_a_mask_is_left_before_the_eos(
    block: int, threshold: float | None
) -> None:
    """One row, in float64, over every ending of the routine. Without a mask
    left before the EOS, the ids are the routine's and ``nfe`` is its count, or
    one fewer when a seed is the EOS and a block has more positions. With one,
    the routine stops and ``generate`` goes on: its ids start with the
    routine's, and it makes more calls unless the EOS is in the last block."""
    driven, model = _model(dtype=torch.float64), _model(dtype=torch.float64)
    seen: Tally[str] = Tally()
    longer = 0
    for seed in range(120):
        prompt = torch.randint(12, MASK, (1, P), generator=_generator(seed))
        bias = _Often(eos_strength=2.0, mask_strength=2.0 + seed % 3)
        expected = routine.reference(
            driven,
            prompt,
            4 * block,
            block,
            threshold=threshold,
            temperature=1.0,
            eos_token_id=EOS,
            generator=_generator(seed),
            bias=bias,
        )
        handle = routine.install(model, bias)
        output = _output(
            model,
            prompt,
            max_new_tokens=4 * block,
            block_length=block,
            threshold=False if threshold is None else threshold,
            temperature=1.0,
            generator=_generator(seed),
        )
        handle.remove()
        ending = _ending(expected, block)
        seen[ending] += 1
        width = expected.tokens.shape[1]
        assert_same_bits(output.sequences[:, :width], expected.tokens, "ids")
        if ending == "mask before the eos":
            assert output.lengths.tolist() == [P + 4 * block]
            assert output.sequences.shape[1] == P + 4 * block
            assert output.num_masked.item() > 0
            longer += output.nfe > expected.nfe
            continue
        assert output.sequences.shape[1] == width
        fewer = ending == "eos seed" and block > 1
        assert output.nfe == expected.nfe - fewer
    endings = {"no eos", "mask before the eos", "eos seed", "eos over a masked seed"}
    assert set(seen) == (endings | {"eos inside"} if block > 1 else endings)
    assert longer > 0


@dataclass(frozen=True)
class _Kinds(Bias):
    """A bias that keeps, for each call, whether it is causal."""

    causal: list[bool] = field(default_factory=list)

    def __call__(
        self, logits: Tensor, first_tokens: Tensor, offset: int, causal: bool
    ) -> Tensor:
        self.causal.append(causal)
        return super().__call__(logits, first_tokens, offset, causal)


def _state_after(causal_calls: list[bool]) -> Tensor:
    """The state of ``_generator()`` after the draws of these calls: a token
    after a causal call, a uniform per block position and token after a block
    call."""
    generator = _generator()
    for causal in causal_calls:
        if causal:
            weights = torch.ones(1, routine.VOCAB, dtype=torch.float64)
            torch.multinomial(weights, 1, generator=generator)
        else:
            shape = (1, BLOCK, routine.VOCAB)
            torch.rand(shape, dtype=torch.float64, generator=generator)
    return generator.get_state()


# The rules of each ending, and the calls (True: causal) that only the routine
# makes at its end; None where generate makes more.
DRAWS: dict[str, tuple[tuple[Rule, ...], list[bool] | None]] = {
    "no eos": ((), [True]),
    "eos inside": ((_revealed_at(6),), [True]),
    "eos over a masked seed": ((_seed_at(4, MASK), _revealed_at(4)), [True]),
    "eos seed": ((_seed_at(4),), [False, True]),
    "mask before the eos": (
        (_revealed_at(1, token=MASK, strength=20.0), _revealed_at(2)),
        None,
    ),
}


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("name", list(DRAWS))
def test_the_draws_against_those_of_the_routine(name: str, temperature: float) -> None:
    """Above temperature 0 the generator never ends in the routine's state,
    although the draws they share are the same. The routine draws a token after
    a causal call that follows its last block, where ``generate`` makes no call;
    after an EOS seed it draws for one call on that block too. With a mask left
    before the EOS, ``generate`` goes on and draws more. Each state is that of
    the draws of the calls observed. At temperature 0 neither draws."""
    rules, routines_own = DRAWS[name]
    driven, model = _model(dtype=torch.float64), _model(dtype=torch.float64)
    theirs, mine = _Kinds(rules), _Kinds(rules)
    generators = _generator(), _generator()
    prompt = PROMPT[:1]
    expected = routine.reference(
        driven,
        prompt,
        NEW,
        BLOCK,
        temperature=temperature,
        eos_token_id=EOS,
        generator=generators[0],
        bias=theirs,
    )
    routine.install(model, mine)
    output = _output(
        model,
        prompt,
        max_new_tokens=NEW,
        block_length=BLOCK,
        threshold=False,
        temperature=temperature,
        generator=generators[1],
    )
    assert _ending(expected, BLOCK) == name
    if routines_own is None:
        # The same calls up to the routine's last one, then more.
        shared = len(theirs.causal)
        assert mine.causal[:shared] == theirs.causal
        assert len(mine.causal) > shared
    else:
        assert theirs.causal == [*mine.causal, *routines_own]
    states = [generator.get_state() for generator in generators]
    if temperature == 0:
        assert all(torch.equal(state, _generator().get_state()) for state in states)
        return
    assert torch.equal(states[0], _state_after(theirs.causal))
    assert torch.equal(states[1], _state_after(mine.causal))
    assert not torch.equal(states[0], states[1])
    width = expected.tokens.shape[1]
    assert_same_bits(output.sequences[:, :width], expected.tokens, "ids")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_the_defaults_are_the_settings_of_the_model_cards_call(
    dtype: torch.dtype,
) -> None:
    """Blocks of 32, a threshold of 0.9 and temperature 0, over one block, which
    ends inside."""
    driven, model = _model(dtype=dtype), _model(dtype=dtype)
    bias = Bias((_revealed_at(20),))
    expected = routine.reference(
        driven, PROMPT[:1], 32, 32, threshold=0.9, eos_token_id=EOS, bias=bias
    )
    routine.install(model, bias)
    output = _output(model, PROMPT[:1], max_new_tokens=32)
    assert_same_bits(output.sequences, expected.tokens, "ids")
    assert output.nfe == expected.nfe
    assert output.lengths.tolist() == [P + 21]


# --- the settings are those of the published checkpoints ----------------------------


ROWS = [row for row in CHECKPOINTS if row["model"] == "NemotronLabsDiffusionModel"]
each_row = pytest.mark.parametrize("row", ROWS, ids=lambda row: row["name"])


def _published_settings(row: dict[str, Any]) -> NemotronLabsDiffusionModel:
    """A small random model whose token ids are the published ones, with the
    end-of-sequence id that the checkpoint's name tells (Base or Instruct)."""
    torch.manual_seed(0)
    config = NemotronLabsDiffusionConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        eos_token_id=EOS if row["name"].endswith("-base") else OTHER_EOS,
    )
    return cast(NemotronLabsDiffusionModel, AutoModel.from_config(config))


@each_row
def test_generate_runs_the_checkpoints_row(
    row: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The method and the sampler that ``generate`` runs, against the table of
    the known checkpoints. That the table agrees with the publisher is not
    shown here."""
    model = _published_settings(row)
    ran: list[tuple[Any, Any]] = []

    class Stopped(Exception):
        pass

    def generate(self: Any, bound: Any, *args: Any, **options: Any) -> Any:
        ran.append((bound.method, self))
        raise Stopped

    monkeypatch.setattr(NemotronDiffusionSampler, "generate", generate)
    with pytest.raises(Stopped):
        model.generate(torch.tensor([[5, 6]]), **generate_arguments(row, 32))
    ((method, sampler),) = ran
    expected = made(row["method"], model)
    for part in ("process", "parameterization", "objective"):
        assert to_config(getattr(method, part)) == to_config(getattr(expected, part))
    assert method.time_input == expected.time_input
    assert to_config(sampler) == to_config(made(row["sampler"], model))


@each_row
def test_the_recorded_published_files_hold_the_ids_of_the_row(
    row: dict[str, Any],
) -> None:
    """Against the values recorded in the table, which were read once, by hand,
    from local copies of the pinned files; neither the files nor their digests
    are checked here. The configuration has the ids that ``generate`` reads, and
    the generation configuration holds no setting of the routine."""
    files = row["files"]
    assert all(len(files[name]["sha256"]) == 64 for name in files)
    config = files["config.json"]["values"]
    assert config == {
        "mask_token_id": made(row["method"], None).process.mask_token_id,
        "eos_token_id": made(row["sampler"], None).eos_token_id,
        "bos_token_id": 1,
    }
    assert files["generation_config.json"]["values"] == {
        "_from_model_config": True,
        "bos_token_id": 1,
        "eos_token_id": config["eos_token_id"],
        "transformers_version": "5.0.0",
        "use_cache": False,
    }


def test_the_declared_sampler_takes_generates_settings() -> None:
    model = _model(eos=OTHER_EOS)
    declared = model.default_sampler
    assert to_config(declared()) == to_config(nemotron_diffusion_sampler())
    model = _model()
    for settings, sampler in SETTINGS.values():
        assert to_config(model.default_sampler(**settings)) == to_config(sampler)
    parameters = inspect.signature(declared).parameters
    assert list(parameters) == NAMES
    assert all(parameter.default is None for parameter in parameters.values())
    signature = inspect.signature(NemotronLabsDiffusionModel.generate).parameters
    assert list(signature) == [
        "self",
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "generator",
        "return_dict_in_generate",
        *NAMES,
    ]


def test_the_ids_are_read_from_the_configuration() -> None:
    """The mask token by the method, the EOS by the sampler: one id, several, or
    none, which is no rule."""
    model = _model()
    assert to_config(model.default_method().process) == to_config(_method().process)
    model.config.mask_token_id = 7
    assert cast(Any, model.default_method().process).mask_token_id == 7
    cases: list[tuple[Any, Any, Any]] = [
        (OTHER_EOS, OTHER_EOS, OTHER_EOS),
        ([OTHER_EOS, EOS], [OTHER_EOS, EOS], OTHER_EOS),
        (None, None, None),
    ]
    for eos, rule, pad in cases:
        sampler = _model(eos=eos).default_sampler()
        assert (sampler.eos_token_id, sampler.pad_token_id) == (rule, pad)
        given = _model(eos=eos).default_sampler(eos_token_id=13)
        assert (given.eos_token_id, given.pad_token_id) == (13, 13)


def test_a_configuration_without_an_eos_ends_no_row() -> None:
    model = _model(eos=None)
    routine.install(model, Bias((_revealed_at(1),)))
    output = _output(model, PROMPT, max_new_tokens=NEW, block_length=BLOCK)
    assert output.sequences.shape == (2, P + NEW)
    assert output.sequences[:, P + 1].tolist() == [EOS, EOS]
    assert output.lengths is None
    assert output.num_masked.tolist() == [0, 0]


def test_an_eos_in_the_prompt_ends_nothing() -> None:
    model = _model()
    routine.install(model, Bias())
    prompt = torch.tensor([[EOS, 20, EOS]])
    ids = model.generate(prompt, max_new_tokens=NEW, block_length=BLOCK)
    assert isinstance(ids, Tensor) and ids.shape == (1, P + NEW)


# --- the entries with the method and the sampler left out ----------------------------


IDS = torch.randint(12, MASK, (2, 8), generator=torch.Generator().manual_seed(2))


class Prompted(GenerationTask):
    """Three prompts, 32 tokens after each: the sampler needs a prompt, a whole
    number of blocks and, as its rows end at their EOS, a task that takes the
    lengths."""

    def examples(self) -> list[dict[str, Any]]:
        return [{"prompt": [first, first + 1]} for first in (20, 30, 40)]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        ids = torch.tensor(example["prompt"] + [1] * 32)
        return GenerationRequest(
            seq_len=34, prompt_ids=ids, prompt_mask=torch.arange(34) < 2
        )

    def score(
        self,
        examples: Sequence[Mapping[str, Any]],
        tokens: Tensor,
        *,
        lengths: Tensor | None = None,
    ) -> TaskScores:
        assert lengths is not None and len(lengths) == len(examples)
        return TaskScores([{"length": float(length)} for length in lengths])


EVALUATIONS: dict[str, Callable[..., Any]] = {
    "generation": lambda model, **given: evaluate(
        model,
        Prompted(),
        generator=_generator(),
        batch_size=2,
        keep_tokens=True,
        weights_sha256=True,
        **given,
    ),
    "held-out loss": lambda model, **given: evaluate(
        model,
        HeldOutBatchOneLoss(IDS.tolist(), num_replicates=2),
        generator=_generator(),
        **given,
    ),
    "likelihood": lambda model, **given: evaluate(
        model,
        MaskedLikelihoodBound(IDS.tolist(), num_time_samples=2),
        generator=_generator(),
        **given,
    ),
}


def _declared_sampler() -> NemotronDiffusionSampler:
    return SETTINGS["defaults"][1]


@pytest.mark.parametrize("name", list(EVALUATIONS))
def test_the_record_is_that_of_the_defaults_written(name: str) -> None:
    run, model = EVALUATIONS[name], _model()
    written: dict[str, Any] = {"method": _method()}
    if name == "generation":
        routine.install(model, Bias((_revealed_at(6, row=20),)))
        written["sampler"] = _declared_sampler()
    expected = run(model, **written).to_json()
    assert run(model).to_json() == expected
    assert run(model, method=_method()).to_json() == expected
    conditions = json.loads(expected)["conditions"]
    components = conditions["model"]["components"]
    assert components["process"]["config"]["mask_token_id"] == MASK
    if name == "generation":
        assert "nemotron_diffusion" in json.dumps(conditions["sampler"])
        assert min(json.loads(expected)["lengths"]) < 34


def test_the_other_entries_give_what_they_give_with_the_method() -> None:
    model = _model()

    def swept(**given: Any) -> Any:
        samplers = {"a": _declared_sampler()}
        result = sweep_samplers(model, Prompted(), samplers, seed=3, **given)
        return result.results["a"].to_json()

    def bound(**given: Any) -> Any:
        return vars(
            masked_diffusion_nelbo(
                model, IDS, num_time_samples=2, generator=_generator(), **given
            )
        )

    assert swept() == swept(method=_method())
    assert same_values(bound(), bound(method=_method()))
    check_masked_bound(model)


def test_an_entry_that_the_family_cannot_use_refuses_alike() -> None:
    """The method predicts no score, whichever way it comes, and the declared
    sampler has no step form."""
    model = _model()
    task = ScoreEntropyLikelihoodBound(IDS.tolist(), num_time_samples=2)
    counted = Counter(model)
    entries: list[tuple[type[Exception], Callable[..., Any]]] = [
        (
            IncompatibleComponentsError,
            lambda **given: evaluate(model, task, generator=_generator(), **given),
        ),
        (ValueError, lambda **given: _declared_sampler().scheduler(model, **given)),
    ]
    for error, entry in entries:
        messages = []
        for given in ({}, {"method": _method()}):
            with pytest.raises(error) as raised:
                entry(**given)
            messages.append(str(raised.value))
        assert messages[0] == messages[1]
    assert counted.calls == 0


def test_the_step_form_of_another_sampler_keeps_its_method_when_it_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``StepSampler.sample`` without a method builds no default: it binds the
    very object that ``scheduler`` holds, the default or one with another mask
    token, which gives other tokens."""
    built: list[Any] = []
    bound: list[Any] = []
    declared, bind = NemotronLabsDiffusionModel.default_method, DiffusionMethod.bind

    def default_method(self: NemotronLabsDiffusionModel) -> DiffusionMethod:
        built.append(declared(self))
        return built[-1]

    def recorded_bind(self: DiffusionMethod, model: nn.Module) -> Any:
        bound.append(self)
        return bind(self, model)

    model, sampler = _model(), LLaDASampler(4)
    options: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": P + 8}
    other = nemotron_diffusion_method(mask_token_id=15)
    expected = [
        sampler.sample(model, method=m, generator=_generator(), **options)
        for m in (_method(), other)
    ]
    assert not torch.equal(expected[0].tokens, expected[1].tokens)
    monkeypatch.setattr(NemotronLabsDiffusionModel, "default_method", default_method)
    monkeypatch.setattr(DiffusionMethod, "bind", recorded_bind)
    cases: list[dict[str, Any]] = [{}, {"method": other}]
    for given, wanted in zip(cases, expected, strict=True):
        built.clear()
        scheduler = sampler.scheduler(model, **given)
        assert len(built) == (0 if given else 1)
        held = other if given else built[0]
        bound.clear()
        output = StepSampler(scheduler).sample(model, generator=_generator(), **options)
        assert len(built) == (0 if given else 1)
        assert bound and all(method is held for method in bound)
        assert_same_bits(output.tokens, wanted.tokens, "tokens")


# --- wrapped models ------------------------------------------------------------------


@pytest.fixture
def process_group(tmp_path: Path) -> Iterator[None]:
    """A one-process gloo group, destroyed afterwards."""
    init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        yield
    finally:
        destroy_process_group()


@pytest.mark.usefixtures("process_group")
@pytest.mark.parametrize("wrap", [DataParallel, DistributedDataParallel])
def test_the_defaults_are_read_inside_a_wrapper_and_the_calls_go_through_it(
    wrap: Callable[[nn.Module], nn.Module],
) -> None:
    inner = _model()
    wrapper = wrap(inner)
    counted = Counter(wrapper)
    options: dict[str, Any] = {"prompt_ids": PROMPT, "seq_len": P + 32}
    expected = _declared_sampler().sample(inner, generator=_generator(), **options)
    assert counted.calls == 0
    actual = _declared_sampler().sample(wrapper, generator=_generator(), **options)
    assert_same_bits(actual.tokens, expected.tokens, "tokens")
    assert counted.calls == expected.nfe

    record = EVALUATIONS["generation"](wrapper).to_json()
    assert counted.calls > cast(int, expected.nfe)
    written = {"method": _method(), "sampler": _declared_sampler()}
    assert record == EVALUATIONS["generation"](wrapper, **written).to_json()
    # These wrappers pass no method on, as for any transformers model.
    assert not hasattr(wrapper, "generate")


# --- subclasses ----------------------------------------------------------------------


class Inheriting(NemotronLabsDiffusionModel):
    """The same computation: the defaults hold."""


class Overriding(NemotronLabsDiffusionModel):
    """Another ``forward`` than the one the defaults were declared for."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


class DeclaringTheMethod(Overriding):
    def default_method(self) -> Any:
        return super().default_method()


class DeclaringBoth(DeclaringTheMethod):
    # The cache is a capability, which goes with ``forward`` too.
    def default_sampler(self) -> Any:  # ty: ignore[incompatible-method-override]
        return LLaDASampler(4)


def test_a_subclass_with_the_same_computation_has_the_defaults() -> None:
    ids = [
        _model(cls).generate(PROMPT, max_new_tokens=NEW, block_length=BLOCK)
        for cls in (NemotronLabsDiffusionModel, Inheriting)
    ]
    assert isinstance(ids[0], Tensor) and isinstance(ids[1], Tensor)
    assert_same_bits(ids[1], ids[0], "tokens")


@pytest.mark.parametrize(
    ("cls", "reason"),
    [
        (Overriding, r"Overriding has no default_method.*Overriding overrides forward"),
        (
            DeclaringTheMethod,
            r"DeclaringTheMethod has no default_sampler.*Overriding overrides forward",
        ),
    ],
)
def test_a_subclass_that_computes_something_else_does_not_generate(
    cls: type[NemotronLabsDiffusionModel], reason: str
) -> None:
    """Its parent's defaults are not used without a word; a sampler takes the
    model with a method."""
    model = _model(cls)
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"^generate uses .*{reason}") as raised:
        model.generate(PROMPT, max_new_tokens=32)
    assert "sampler.sample(model, method=method, ...)" in str(raised.value)
    with pytest.raises(TypeError, match=r"^evaluate needs sampler="):
        evaluate(model, Prompted(), method=_method(), generator=_generator())
    if cls is Overriding:
        with pytest.raises(TypeError, match=r"^sample needs method="):
            LLaDASampler(4).sample(model, prompt_ids=PROMPT, seq_len=9)
    assert counted.calls == 0
    options: dict[str, Any] = {"method": _method(), "prompt_ids": PROMPT}
    LLaDASampler(4).sample(model, seq_len=9, **options)
    assert counted.calls == 4


def test_a_subclass_that_declares_its_own_generates_with_them() -> None:
    model = _model(DeclaringBoth)
    output = _output(model, PROMPT, max_new_tokens=8)
    assert output.nfe == 4
    assert output.sequences.shape == (2, P + 8) and output.lengths is None


# --- what is refused -----------------------------------------------------------------


REFUSED: dict[str, tuple[dict[str, Any], type[Exception], str]] = {
    "a length of None": ({"max_new_tokens": None}, TypeError, "max_new_tokens"),
    "zero": ({"max_new_tokens": 0}, ValueError, "max_new_tokens"),
    "not an integer": ({"max_new_tokens": 4.0}, TypeError, "max_new_tokens"),
    "too long": (
        {"max_new_tokens": 4096},
        ValueError,
        "longer than|max_position_embeddings",
    ),
    "a part of a block": ({"max_new_tokens": 6}, ValueError, "whole number of blocks"),
    "a part of the default block": (
        {"block_length": None},
        ValueError,
        "whole number of blocks of block_length 32",
    ),
    "block_length": ({"block_length": 0}, ValueError, "block_length"),
    "threshold": ({"threshold": float("nan")}, ValueError, "threshold"),
    "a true threshold": ({"threshold": True}, TypeError, "threshold"),
    "temperature": ({"temperature": -1.0}, ValueError, "temperature"),
    "no eos in a list": ({"eos_token_id": []}, ValueError, "eos_token_id"),
    "an eos in words": ({"eos_token_id": "eos"}, TypeError, "eos_token_id"),
    "the mask as the eos": ({"eos_token_id": MASK}, ValueError, "mask token"),
    "the mask as padding": ({"pad_token_id": MASK}, ValueError, "mask token"),
    "use_cache": ({"use_cache": 1}, TypeError, "use_cache"),
    "one row's ids": ({"input_ids": PROMPT[0]}, ValueError, "^input_ids must be"),
    "a list": ({"input_ids": PROMPT.tolist()}, TypeError, "^input_ids must be"),
    "an empty prompt": ({"input_ids": PROMPT[:, :0]}, ValueError, "at least one token"),
    "no row": ({"input_ids": PROMPT[:0]}, ValueError, "no sequence"),
    "a mask token": ({"input_ids": torch.full((1, 3), MASK)}, ValueError, "mask token"),
    "a mask's shape": (
        {"attention_mask": torch.ones(2, 2, dtype=torch.long)},
        ValueError,
        "attention_mask",
    ),
    "padding": (
        {"attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]])},
        IncompatibleComponentsError,
        "does not take padding",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_a_wrong_value_is_refused_before_the_model_runs(name: str) -> None:
    given, error, message = REFUSED[name]
    model = _model()
    counted = Counter(model)
    generator = _generator()
    before = generator.get_state()
    options: dict[str, Any] = {
        "input_ids": PROMPT,
        "max_new_tokens": 4,
        "block_length": BLOCK,
        "temperature": 0.8,
        "generator": generator,
        **given,
    }
    with pytest.raises(error, match=message):
        model.generate(**options)
    assert counted.calls == 0
    assert torch.equal(generator.get_state(), before)


def test_the_length_is_asked_for() -> None:
    """The publishers' routine asks for it too."""
    model = cast(Any, _model())
    counted = Counter(model)
    with pytest.raises(TypeError, match=r"missing 1 .* argument: 'max_new_tokens'"):
        model.generate(PROMPT)
    assert counted.calls == 0


@pytest.mark.parametrize(
    "name",
    [
        # Arguments of the publishers' routine, and of the earlier generate.
        "prompt_ids",
        "causal_context",
        "max_thinking_tokens",
        "end_think_token_id",
        # Arguments of transformers' generate.
        "generation_config",
        "max_length",
        "logits_processor",
        "stopping_criteria",
        "streamer",
        "num_beams",
        "num_return_sequences",
        "do_sample",
        "method",
        "sampler",
    ],
)
def test_an_argument_that_is_not_taken_is_a_type_error(name: str) -> None:
    """Also with the value that would change nothing."""
    model = _model()
    counted = Counter(model)
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        model.generate(PROMPT, max_new_tokens=32, **cast(Any, {name: None}))
    assert counted.calls == 0


def test_the_calls_of_the_publishers_form_are_refused() -> None:
    """By position, the length and the block length are an error and not taken
    for a mask and something else; by name, the prompt is."""
    model = cast(Any, _model())
    counted = Counter(model)
    with pytest.raises(TypeError, match="positional"):
        model.generate(PROMPT[:1], 32, 32)
    with pytest.raises(TypeError, match="positional"):
        model.default_sampler(32)
    with pytest.raises(TypeError, match="max_new_tokens"):
        model.generate(PROMPT[:1], 32)
    assert counted.calls == 0


def test_a_rotary_embedding_without_the_cache_generates_without_it() -> None:
    """The default sampler uses the cache, which the network declares under the
    published rotary embedding only: another is refused before a call, with
    ``use_cache=False`` as the way out."""
    config = NemotronLabsDiffusionConfig(
        **{
            **routine.network_config().to_dict(),
            "rope_parameters": {
                "rope_type": "dynamic",
                "rope_theta": 10000.0,
                "factor": 2.0,
                "llama_4_scaling_beta": 0.1,
                "original_max_position_embeddings": routine.MAX_POSITIONS,
            },
        }
    )
    model = NemotronLabsDiffusionModel(config).eval()
    counted = Counter(model)
    options: dict[str, Any] = {"max_new_tokens": NEW, "block_length": BLOCK}
    with pytest.raises(IncompatibleComponentsError, match="prefix_cache"):
        model.generate(PROMPT, **options)
    assert counted.calls == 0
    assert _output(model, PROMPT, use_cache=False, **options).nfe == counted.calls > 0


# --- transformers' side ---------------------------------------------------------------

EARLIER_GENERATION = {
    "_from_model_config": True,
    "bos_token_id": 1,
    "eos_token_id": OTHER_EOS,
    "output_attentions": False,
    "output_hidden_states": False,
    "transformers_version": "5.26.0",
    "use_cache": False,
}
"""The kind of ``generation_config.json`` that is beside the published weights and
that DLMKit 0.4.0 wrote, here with another EOS than the model's configuration."""


def test_the_model_is_not_one_of_transformers_generation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ``GenerationMixin``: no generation configuration is attached, saved or
    read. A directory that holds one, published or saved by an earlier version,
    is read without a warning, and the model generates the same."""
    names = [base.__name__ for base in NemotronLabsDiffusionModel.__mro__]
    assert not [name for name in names if "GenerationMixin" in name]
    published = tmp_path / "published"
    state, built = _published(published)  # its config.json names the EOS 2
    (published / "generation_config.json").write_text(json.dumps(EARLIER_GENERATION))
    options: dict[str, Any] = {"max_new_tokens": NEW, "block_length": BLOCK}
    expected = built.eval().generate(PROMPT, **options)
    source = tmp_path / "saved"
    with _transformers_warnings(caplog, monkeypatch) as logged:
        read = AutoModel.from_pretrained(published)
        read.save_pretrained(source)
        again = AutoModel.from_pretrained(source)
    assert not logged
    assert sorted(path.name for path in source.iterdir()) == [
        "config.json",
        "model.safetensors",
    ]
    for model in (built, read, again):
        assert type(model) is NemotronLabsDiffusionModel
        assert isinstance(model, PreTrainedModel)
        assert not model.can_generate()
        assert not hasattr(model, "generation_config")
        for name in (
            "prepare_inputs_for_generation",
            "generate_batch",
            # The publisher's other routines.
            "ar_generate",
            "linear_spec_generate",
        ):
            assert not hasattr(model, name)
        assert model.default_sampler().eos_token_id == EOS
        ids = model.generate(PROMPT, **options)
        assert isinstance(ids, Tensor) and isinstance(expected, Tensor)
        assert_same_bits(ids, expected, "tokens")
        for name, value in state.items():
            assert_same_bits(model.state_dict()[name], value, name)


IMPORTS = """
{first}
import torch
from dlmkit.models import NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel

config = NemotronLabsDiffusionConfig(
    vocab_size=128, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
    num_attention_heads=2, num_key_value_heads=1, head_dim=8,
)
ids = NemotronLabsDiffusionModel(config).generate(
    torch.tensor([[1, 2]]), max_new_tokens=2, block_length=2, eos_token_id=5
)
assert ids.shape[0] == 1 and 3 <= ids.shape[1] <= 4
"""


@pytest.mark.parametrize(
    "first",
    [
        "import dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion",
        "import dlmkit.methods.presets",
        "import dlmkit.samplers",
        "import dlmkit.models",
    ],
)
def test_no_order_of_the_imports_makes_a_circle(first: str) -> None:
    """The model's module and that of the presets need each other."""
    run = subprocess.run(
        [sys.executable, "-c", IMPORTS.format(first=first)],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
