"""The samplers that reproduce the published generation routines (LLaDA,
Dream), on tiny ports with random weights: both forms give the same tokens,
the prompt and its padding stay fixed, the padding mask reaches the model,
every random number comes from the generator, and the steps reveal what the
routines reveal."""

from typing import Any

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    BoundMethod,
    dream_method,
    dream_sampler,
    llada_method,
    llada_sampler,
)
from dlmkit.models import LLaDAModelLM
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.registry import to_config
from dlmkit.samplers import (
    DreamSampler,
    LLaDASampler,
    Sampler,
    StepSampler,
)
from dlmkit.types import DiffusionState
from tests.samplers.networks import mdlm

VOCAB = 64
MASK = 63
TOKENS = {"mask_token_id": MASK, "pad_token_id": 0, "eos_token_id": 0}


def _llada() -> BoundMethod:
    config = LLaDAConfig(
        vocab_size=VOCAB,
        embedding_size=VOCAB,
        d_model=32,
        mlp_hidden_size=48,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        max_sequence_length=64,
        **TOKENS,
    )
    torch.manual_seed(0)
    return llada_method(mask_token_id=MASK).bind(LLaDAModelLM(config))


def _dream() -> BoundMethod:
    config = DreamConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=0,
        **TOKENS,
    )
    torch.manual_seed(0)
    return dream_method(mask_token_id=MASK).bind(DreamModel(config))


MODELS = {"llada": _llada, "dream": _dream}
SAMPLERS: dict[str, tuple[str, Any]] = {
    "llada_default": ("llada", lambda: LLaDASampler(8)),
    "llada_blocks_t07": (
        "llada",
        lambda: LLaDASampler(8, block_length=2, temperature=0.7),
    ),
    "llada_random": ("llada", lambda: LLaDASampler(8, remasking="random")),
    "llada_cfg": ("llada", lambda: LLaDASampler(4, cfg_scale=1.0, temperature=0.5)),
    "dream_origin": ("dream", lambda: DreamSampler(8)),
    "dream_entropy": (
        "dream",
        lambda: DreamSampler(8, algorithm="entropy", temperature=0.5, top_p=0.9),
    ),
    "dream_margin": ("dream", lambda: DreamSampler(8, algorithm="topk_margin")),
    "dream_alg_temp": (
        "dream",
        lambda: DreamSampler(8, algorithm="maskgit_plus", algorithm_temperature=0.5),
    ),
}

PROMPT = torch.tensor([[5, 6, 7, 8, 9], [0, 0, 11, 12, 13], [0, 14, 15, 16, 17]])
VALID = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
SEQ_LEN = 13


def _sample(runner: Any, model: Any, seed: int, **options: Any) -> Any:
    arguments: dict[str, Any] = {
        "prompt_ids": PROMPT,
        "attention_mask": VALID,
        "seq_len": SEQ_LEN,
        **options,
    }
    return runner.sample_bound(
        model, generator=torch.Generator().manual_seed(seed), **arguments
    )


@pytest.mark.parametrize("label", list(SAMPLERS))
def test_both_forms_give_the_same_tokens(label: str) -> None:
    family, build = SAMPLERS[label]
    model, sampler = MODELS[family](), build()
    loop = _sample(sampler, model, 1)
    steps = _sample(StepSampler(sampler.scheduler_bound(model)), model, 1)
    assert torch.equal(loop.tokens, steps.tokens)
    assert loop.nfe == steps.nfe == sampler.num_steps
    # The prompt and its padding are kept.
    assert torch.equal(loop.tokens[:, :5], PROMPT)


@pytest.mark.parametrize("label", list(SAMPLERS))
@pytest.mark.parametrize("form", ["loop", "steps"])
def test_every_draw_comes_from_the_generator(label: str, form: str) -> None:
    family, build = SAMPLERS[label]
    model, sampler = MODELS[family](), build()

    def run(seed: int) -> torch.Tensor:
        runner = (
            sampler if form == "loop" else StepSampler(sampler.scheduler_bound(model))
        )
        return _sample(runner, model, seed).tokens

    state = torch.get_rng_state()
    first = run(3)
    assert torch.equal(torch.get_rng_state(), state)
    torch.manual_seed(1234)
    assert torch.equal(run(3), first)


def test_random_options_depend_on_the_seed() -> None:
    model = _llada()
    sampler = LLaDASampler(8, remasking="random", temperature=1.0)
    outputs = [_sample(sampler, model, seed).tokens for seed in range(4)]
    assert any(not torch.equal(outputs[0], other) for other in outputs[1:])


def _recording(model: BoundMethod) -> list[DiffusionState]:
    states: list[DiffusionState] = []
    predict = model.predict

    def recording(state: DiffusionState, **options: Any) -> Any:
        states.append(state)
        return predict(state, **options)

    model.predict = recording
    return states


@pytest.mark.parametrize("label", list(SAMPLERS))
def test_the_padding_mask_reaches_the_model_and_padding_is_not_attended(
    label: str,
) -> None:
    family, build = SAMPLERS[label]
    model, sampler = MODELS[family](), build()
    states = _recording(model)
    out = _sample(sampler, model, 2)
    valid = torch.cat([VALID.bool(), torch.ones(3, SEQ_LEN - 5, dtype=torch.bool)], 1)
    for state in states:
        mask = state.attention_mask
        assert mask is not None
        assert torch.equal(mask, torch.cat([valid] * (len(mask) // 3)))
    # Other padding tokens give the same output.
    other = PROMPT.masked_fill(VALID == 0, 1)
    again = _sample(sampler, model, 2, prompt_ids=other)
    assert torch.equal(again.tokens[:, 5:], out.tokens[:, 5:])


def test_llada_fills_its_blocks_in_order() -> None:
    model = _llada()
    sampler = LLaDASampler(8, block_length=4)
    states = _recording(model)
    out = _sample(sampler, model, 0)
    # 8 positions to generate: two blocks of 4, 4 steps each. While the first
    # block is generated, the second stays masked; one position per step.
    for i, state in enumerate(states):
        generated = state.x[:, 5:]
        if i < 4:
            assert bool((generated[:, 4:] == MASK).all())
        assert int((generated == MASK).sum(-1)[0]) == 8 - i
    assert len(states) == 8 and out.nfe == 8


def test_llada_guidance_calls_the_model_once_per_step_on_a_doubled_batch() -> None:
    model = _llada()
    states = _recording(model)
    _sample(LLaDASampler(4, cfg_scale=1.0), model, 0)
    assert len(states) == 4
    for state in states:
        assert state.x.shape[0] == 6
        conditional, unconditional = state.x[:3], state.x[3:]
        # The unconditional input masks the prompt and its padding.
        assert bool((unconditional[:, :5] == MASK).all())
        assert torch.equal(unconditional[:, 5:], conditional[:, 5:])


def test_dream_reveals_the_routines_counts() -> None:
    model = _dream()
    states = _recording(model)
    sampler = DreamSampler(4, algorithm="entropy", temperature=0.0)
    out = _sample(sampler, model, 0)
    times = torch.linspace(1, 1e-3, 5)
    masked = [int((state.x[0] == MASK).sum()) for state in states]
    assert masked[0] == 8
    for i in range(3):
        expected = int(
            torch.tensor(masked[i], dtype=torch.float32) * (1 - times[i + 1] / times[i])
        )
        assert masked[i] - masked[i + 1] == expected
    assert not bool((out.tokens == MASK).any())
    for i, state in enumerate(states):
        assert torch.equal(state.t, times[i].expand(3))


class _MaskEverywhere:
    """A model whose logits put all mass on the mask token."""

    def __init__(self, model: BoundMethod) -> None:
        self.inner = model
        self.process = model.process
        self.representation = None
        self.parameterization = model.parameterization
        self.network = model.network

    def predict(self, state: DiffusionState) -> Any:
        prediction = self.inner.predict(state)
        assert prediction.logits is not None
        logits = torch.full_like(prediction.logits, -10.0)
        logits[..., MASK] = 10.0
        prediction.logits = logits
        return prediction


@pytest.mark.parametrize(
    "sampler",
    [LLaDASampler(4), DreamSampler(4, algorithm="maskgit_plus", temperature=0.0)],
    ids=["llada", "dream"],
)
def test_a_predicted_mask_leaves_the_position_masked(sampler: Sampler) -> None:
    family = "llada" if isinstance(sampler, LLaDASampler) else "dream"
    model = _MaskEverywhere(MODELS[family]())
    out = _sample(sampler, model, 0)
    assert bool((out.tokens[:, 5:] == MASK).all())


def test_the_samplers_need_the_logits() -> None:
    model = mdlm(VOCAB, hidden_size=32, num_layers=1, num_heads=2)
    for sampler in (LLaDASampler(4), DreamSampler(4)):
        with pytest.raises(IncompatibleComponentsError, match="logits"):
            sampler.sample_bound(model, batch_size=1, seq_len=4)


def test_llada_blocks_and_steps_must_divide() -> None:
    model = _llada()
    with pytest.raises(ValueError, match="block_length"):
        _sample(LLaDASampler(8, block_length=3), model, 0)
    with pytest.raises(ValueError, match="num_steps"):
        _sample(LLaDASampler(3, block_length=4), model, 0)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: LLaDASampler(0), "num_steps"),
        (
            lambda: LLaDASampler(
                4,
                remasking="other",  # ty: ignore[invalid-argument-type] - on purpose
            ),
            "remasking",
        ),
        (lambda: LLaDASampler(4, temperature=-1.0), "temperature"),
        (lambda: DreamSampler(4, eps=1.0), "eps"),
        (
            lambda: DreamSampler(
                4,
                algorithm="other",  # ty: ignore[invalid-argument-type] - on purpose
            ),
            "algorithm",
        ),
        (lambda: DreamSampler(4, top_p=0.0), "top_p"),
        (lambda: DreamSampler(4, top_k=0), "top_k"),
    ],
)
def test_constructors_check_their_options(build: Any, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        build()


def test_the_presets_default_to_the_routines_defaults() -> None:
    assert to_config(llada_sampler()) == to_config(LLaDASampler())
    assert to_config(dream_sampler()) == to_config(DreamSampler())
    assert to_config(DreamSampler()) == {
        "type": "dream",
        "num_steps": 512,
        "eps": 1e-3,
        "algorithm": "origin",
        "temperature": 1.0,
        "top_p": None,
        "top_k": 50,
        "algorithm_temperature": None,
    }


@pytest.mark.parametrize(
    "build",
    [
        lambda: DreamSampler(6, algorithm="entropy", temperature=0.0),
        lambda: DreamSampler(6, algorithm="maskgit_plus", algorithm_temperature=0.5),
        lambda: DreamSampler(6, algorithm="topk_margin", temperature=0.5),
    ],
    ids=["deterministic", "algorithm_temperature", "temperature"],
)
def test_dream_with_uneven_rows_keeps_fixed_positions_in_both_forms(build: Any) -> None:
    # A full canvas whose rows leave 6, 3 and 1 positions to generate: the
    # routine's batch-mean count exceeds what some rows have.
    model, sampler = _dream(), build()
    ids = torch.tensor(
        [[5, 0, 0, 0, 0, 0, 0], [5, 6, 7, 8, 0, 0, 0], [5, 6, 7, 8, 9, 10, 0]]
    )
    prompt_mask = torch.tensor(
        [[True] + [False] * 6, [True] * 4 + [False] * 3, [True] * 6 + [False]]
    )
    outputs = []
    for runner in (sampler, StepSampler(sampler.scheduler_bound(model))):
        out = runner.sample_bound(
            model,
            prompt_ids=ids,
            prompt_mask=prompt_mask,
            generator=torch.Generator().manual_seed(4),
        )
        assert torch.equal(out.tokens[prompt_mask], ids[prompt_mask])
        outputs.append(out)
    assert torch.equal(outputs[0].tokens, outputs[1].tokens)
    first, second = outputs[0].num_masked, outputs[1].num_masked
    assert first is not None and second is not None
    assert torch.equal(first, second)


@pytest.mark.parametrize("family", ["llada", "dream"])
def test_padding_may_hold_the_mask_token(family: str) -> None:
    model = MODELS[family]()
    sampler = LLaDASampler(8, block_length=4) if family == "llada" else DreamSampler(8)
    padded = PROMPT.masked_fill(VALID == 0, MASK)
    reference = _sample(sampler, model, 6)
    for runner in (sampler, StepSampler(sampler.scheduler_bound(model))):
        out = _sample(runner, model, 6, prompt_ids=padded)
        # The padding keeps its tokens and is neither generated nor counted;
        # since it is not attended to, the generated tokens are the same.
        assert torch.equal(out.tokens[:, :5], padded)
        assert torch.equal(out.tokens[:, 5:], reference.tokens[:, 5:])
        assert out.num_masked is not None
        assert torch.equal(out.num_masked, (out.tokens[:, 5:] == MASK).sum(-1))


@pytest.mark.parametrize("family", ["llada", "dream"])
def test_the_output_counts_the_masks_left(family: str) -> None:
    # A model that chooses the mask token everywhere leaves every generated
    # position masked, which both forms report.
    model = _MaskEverywhere(MODELS[family]())
    sampler = (
        LLaDASampler(4)
        if family == "llada"
        else DreamSampler(4, algorithm="maskgit_plus", temperature=0.0)
    )
    for runner in (sampler, StepSampler(sampler.scheduler_bound(model))):
        out = _sample(runner, model, 0)
        assert out.num_masked is not None
        assert out.num_masked.tolist() == [SEQ_LEN - 5] * 3
        assert torch.equal(out.num_masked, (out.tokens[:, 5:] == MASK).sum(-1))
    plain = _sample(sampler, MODELS[family](), 0)
    assert plain.num_masked is not None
    assert torch.equal(plain.num_masked, (plain.tokens[:, 5:] == MASK).sum(-1))
