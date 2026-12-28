"""``FLUNGBlockSampler``: the arithmetic of its private helpers, its
arguments, its refusals and its place in the preset.

The agreement with the publisher's generation routine is tested in
``tests/models/ports/test_flung_generation.py``.
"""

import contextlib
import math
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    BoundMethod,
    flung_method,
    flung_objective,
    flung_sampler,
)
from dlmkit.models import (
    DDiTConfig,
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentationConfig,
    FlungConfig,
    FlungModel,
)
from dlmkit.models.flung.configuration_flung import _GENERATION_DEFAULTS
from dlmkit.models.flung.modeling_flung import FlungTokenRepresentation
from dlmkit.registry import from_config, to_config
from dlmkit.samplers import FLUNGBlockSampler, Sampler, flung_block
from dlmkit.types import DiffusionState
from tests.models.ports import flung_cases as cases

pytestmark = pytest.mark.filterwarnings("error")

VOCAB = cases.READOUT.vocab


def _model(dtype: torch.dtype = torch.float32) -> BoundMethod:
    setting = cases.READOUT
    config = FlungConfig(
        vocab_size=setting.vocab,
        d_model=setting.hidden,
        depth=setting.layers,
        n_heads=setting.heads,
    )
    assert config.intermediate_size == setting.intermediate
    torch.manual_seed(0)
    return flung_method().bind(FlungModel(config)).to(dtype).eval()


def _sampler(**options: Any) -> FLUNGBlockSampler:
    arguments: dict[str, Any] = {"eos_token_id": 5, "pad_token_id": 0}
    arguments.update(options)
    return FLUNGBlockSampler(**arguments)


# -- the arithmetic -----------------------------------------------------------


def test_the_budget_is_the_reply_limit_within_the_context() -> None:
    assert flung_block._budget(150, 300) == 300
    assert flung_block._budget(0, 2048) == 2048
    assert flung_block._budget(16000, 2048) == 384
    assert flung_block._budget(16383, 2048) == 1
    assert flung_block._budget(16384, 2048) == 0


@pytest.mark.parametrize(
    ("prompt_length", "chunks"),
    [
        (0, []),
        (1, [(0, 1)]),
        (37, [(0, 37)]),
        (128, [(0, 128)]),
        (129, [(0, 1), (1, 129)]),
        (150, [(0, 22), (22, 150)]),
        (300, [(0, 44), (44, 172), (172, 300)]),
        (384, [(0, 128), (128, 256), (256, 384)]),
    ],
)
def test_the_prompt_is_cut_on_the_shifted_block_grid(
    prompt_length: int, chunks: list[tuple[int, int]]
) -> None:
    """Each chunk ends where the shifted position ``(-P) mod 128 + index``
    reaches a multiple of 128; the last ends with the prompt, on the grid."""
    assert flung_block._prompt_chunks(prompt_length) == chunks
    shift = (-prompt_length) % 128
    for start, end in chunks:
        assert (shift + end) % 128 == 0
        assert (shift + start) // 128 == (shift + end - 1) // 128


def test_the_structure_is_causal_by_shifted_block() -> None:
    length, shift = 10, 3
    structure = flung_block._structure(length, shift, torch.device("cpu"), block=4)
    assert structure.shape == (1, 1, length, length)
    blocks = [(index + shift) // 4 for index in range(length)]
    for query in range(length):
        for key in range(length):
            assert bool(structure[0, 0, query, key]) == (blocks[key] <= blocks[query])


def test_the_grid_is_the_linear_one_from_1_to_001() -> None:
    grid = flung_block._grid(4, torch.device("cpu"))
    assert grid.dtype == torch.get_default_dtype()
    assert torch.equal(grid, torch.linspace(1.0, 0.01, 5))
    assert grid[0].item() == 1.0
    assert grid[-1].item() == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("t", "t_next"),
    [(1.0, 0.9), (0.6, 0.55), (0.3, 0.29), (0.05, 0.01), (0.9, 0.85)],
)
def test_the_backtrack_keeps_the_straight_path(t: float, t_next: float) -> None:
    """``a = clip(1 - 5 (t - t'), 0, 1)``, ``s = 1 - a (1 - t)`` and the noise
    scale with ``s^2 = (a t)^2 + scale^2``: ``a x_t + scale z`` with ``x_t =
    (1 - t) x0 + t eps`` is ``(1 - s) x0`` plus noise of variance ``s^2``."""
    share, time, scale = flung_block._backtrack(t, t_next)
    assert share == pytest.approx(min(1.0, max(0.0, 1.0 - 5.0 * (t - t_next))))
    assert 1.0 - time == pytest.approx(share * (1.0 - t))
    assert time**2 == pytest.approx((share * t) ** 2 + scale**2)
    assert t <= time <= 1.0
    assert scale >= 0.0


def test_the_backtrack_at_its_limits() -> None:
    # A gap of 0.2 or more: no share of the state, pure noise at time 1.
    assert flung_block._backtrack(0.5, 0.3) == (0.0, 1.0, 1.0)
    assert flung_block._backtrack(0.9, 0.1) == (0.0, 1.0, 1.0)
    # No gap: the state is kept at its time, without noise.
    assert flung_block._backtrack(0.4, 0.4) == (1.0, 0.4, 0.0)


def _permuted(values: list[float], order: list[int]) -> torch.Tensor:
    return torch.tensor([values[i] for i in order]).log()[None, None]


@pytest.mark.parametrize(
    ("top_p", "kept"),
    [(0.4, {0}), (0.6, {0, 1}), (0.85, {0, 1, 2}), (0.99, {0, 1, 2, 3})],
)
def test_the_nucleus_keeps_the_tokens_whose_preceding_mass_is_at_most_top_p(
    top_p: float, kept: set[int]
) -> None:
    """Probabilities 0.5, 0.3, 0.15, 0.05 (masses before each: 0, 0.5, 0.8,
    0.95), placed out of order; a dropped token's logit is ``-inf``."""
    probabilities = [0.5, 0.3, 0.15, 0.05]
    order = [2, 0, 3, 1]
    logits = _permuted(probabilities, order)
    filtered = flung_block._nucleus(logits, top_p)
    for position, rank in enumerate(order):
        if rank in kept:
            assert filtered[0, 0, position] == logits[0, 0, position]
        else:
            assert filtered[0, 0, position] == float("-inf")


def test_the_nucleus_keeps_the_first_token_and_leaves_top_p_1_alone() -> None:
    logits = torch.tensor([[[5.0, 0.0, -1.0]]])
    filtered = flung_block._nucleus(logits, 1e-6)
    assert filtered[0, 0, 0] == 5.0
    assert bool(torch.isinf(filtered[0, 0, 1:]).all())
    assert flung_block._nucleus(logits, 1.0) is logits


def _representation(dtype: torch.dtype = torch.float32) -> Any:
    model = _model(dtype)
    representation = model.representation
    assert isinstance(representation, FlungTokenRepresentation)
    return representation


def test_the_table_is_normalised_in_the_weights_dtype_then_cast() -> None:
    representation = _representation(torch.bfloat16)
    weight = representation.embedding.weight
    table = flung_block._normalized_table(
        representation, torch.float32, torch.device("cpu")
    )
    assert table.dtype == torch.float32
    assert torch.equal(table, F.normalize(weight, dim=-1).float())
    rows = table.double().norm(dim=-1)
    assert bool((rows - 1).abs().max() <= torch.finfo(torch.bfloat16).eps)


def test_the_table_is_made_once_per_dtype_in_a_run() -> None:
    representation = _representation()
    calls: list[torch.dtype] = []
    normalized = flung_block._normalized_table

    def counted(representation: Any, dtype: torch.dtype, device: Any) -> Any:
        calls.append(dtype)
        return normalized(representation, dtype, device)

    table = flung_block._Table(representation, torch.device("cpu"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(flung_block, "_normalized_table", counted)
        first = table(torch.float32)
        assert table(torch.float32) is first
        table(torch.float64)
    assert calls == [torch.float32, torch.float64]


def test_the_estimate_is_the_expected_scaled_unit_embedding() -> None:
    """``(softmax(logits) @ N) * scale`` with ``N`` the unit rows: a one-hot
    distribution gives that token's row times the scale; a uniform one the
    mean of the rows times the scale."""
    representation = _representation()
    table = flung_block._Table(representation, torch.device("cpu"))
    units = F.normalize(representation.embedding.weight, dim=-1)
    one_hot = torch.full((1, 1, VOCAB), float("-inf"))
    one_hot[0, 0, 7] = 0.0
    with torch.no_grad():
        estimate = flung_block._expected_state(one_hot, table, 1.2)
        assert torch.equal(estimate[0, 0], units[7] * 1.2)
        uniform = flung_block._expected_state(torch.zeros(1, 1, VOCAB), table, 1.2)
    assert torch.allclose(uniform[0, 0], units.mean(dim=0) * 1.2)


def test_the_arrival_is_the_straight_path_at_the_next_time() -> None:
    """``(1 - t') x0 + t' z``, with ``t'`` a 0-dimensional tensor of the
    grid: an estimate of a lower precision keeps its dtype in the first term,
    and the sum takes the noise's float32."""
    t_next = torch.tensor(0.25)
    estimate = torch.tensor([[[2.0, -4.0]]], dtype=torch.bfloat16)
    noise = torch.tensor([[[4.0, 8.0]]])
    arrival = flung_block._arrival(estimate, t_next, noise)
    assert arrival.dtype == torch.float32
    assert arrival.tolist() == [[[0.75 * 2.0 + 0.25 * 4.0, 0.75 * -4.0 + 0.25 * 8.0]]]
    assert torch.equal(
        flung_block._arrival(estimate, t_next, torch.zeros_like(noise)),
        (0.75 * estimate).float(),
    )


def test_the_autocast_follows_the_embedding_tables_dtype_on_the_cpu() -> None:
    """On the CPU, the autocast of the table's dtype for bf16 or fp16
    weights, and none for float32 (the CUDA branch, a bf16 autocast always,
    is not exercised here)."""
    cpu = torch.device("cpu")
    for dtype in (torch.bfloat16, torch.float16):
        context = flung_block._autocast(_representation(dtype), cpu)
        assert isinstance(context, torch.autocast)
        assert (context.device, context.fast_dtype) == ("cpu", dtype)
    assert isinstance(
        flung_block._autocast(_representation(), cpu), contextlib.nullcontext
    )


# -- the arguments ------------------------------------------------------------


def test_the_defaults_are_the_published_generation_settings() -> None:
    sampler = FLUNGBlockSampler(eos_token_id=151645, pad_token_id=151643)
    defaults = _GENERATION_DEFAULTS
    for name in ("steps", "stable_stop", "temperature", "top_p", "max_new_tokens"):
        assert getattr(sampler, name) == defaults[name], name
    assert sampler.variable_length


def test_the_sampler_round_trips_through_its_configuration() -> None:
    sampler = _sampler(steps=7, stable_stop=2, temperature=0.5, top_p=0.8)
    config = to_config(sampler)
    assert config["type"] == "flung_block"
    rebuilt = from_config(config, kind=Sampler)
    assert isinstance(rebuilt, FLUNGBlockSampler)
    assert to_config(rebuilt) == config


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"steps": 1}, ValueError),
        ({"steps": True}, TypeError),
        ({"steps": 2.0}, TypeError),
        ({"stable_stop": -1}, ValueError),
        ({"steps": 4, "stable_stop": 5}, ValueError),
        ({"stable_stop": 1.0}, TypeError),
        ({"temperature": 0.0}, ValueError),
        ({"temperature": math.inf}, ValueError),
        ({"temperature": math.nan}, ValueError),
        ({"temperature": "0.3"}, TypeError),
        ({"top_p": 0.0}, ValueError),
        ({"top_p": 1.5}, ValueError),
        ({"top_p": math.nan}, ValueError),
        ({"max_new_tokens": 0}, ValueError),
        ({"max_new_tokens": False}, TypeError),
        ({"eos_token_id": -1}, ValueError),
        ({"eos_token_id": [1, 2]}, TypeError),
        ({"eos_token_id": None}, TypeError),
        ({"pad_token_id": -1}, ValueError),
        ({"pad_token_id": None}, TypeError),
    ],
)
def test_arguments_out_of_range_are_refused(
    options: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        _sampler(**options)


def test_the_end_and_padding_tokens_are_required() -> None:
    with pytest.raises(TypeError):
        FLUNGBlockSampler(pad_token_id=0)  # ty: ignore[missing-argument]  # the missing argument is the test
    with pytest.raises(TypeError):
        FLUNGBlockSampler(eos_token_id=0)  # ty: ignore[missing-argument]  # the missing argument is the test


def test_there_is_no_step_form() -> None:
    with pytest.raises(ValueError, match="no step form"):
        _sampler().scheduler_bound(_model())


# -- the refusals at the start of sampling --------------------------------------


def _calls(model: BoundMethod) -> list[DiffusionState]:
    calls: list[DiffusionState] = []
    predict = model.predict

    def recorded(state: DiffusionState, **options: Any) -> Any:
        calls.append(state)
        return predict(state, **options)

    model.predict = recorded  # a recording wrapper
    return calls


def test_more_than_one_row_is_refused_before_any_call() -> None:
    model = _model()
    calls = _calls(model)
    prompt = torch.zeros(2, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="one row"):
        _sampler(max_new_tokens=4).sample_bound(model, prompt_ids=prompt, seq_len=7)
    with pytest.raises(ValueError, match="one row"):
        _sampler(max_new_tokens=4).sample_bound(model, batch_size=2, seq_len=4)
    assert calls == []


def test_a_device_other_than_the_cpu_and_cuda_is_refused() -> None:
    model = _model()
    with pytest.raises(ValueError, match="CPU and CUDA"):
        _sampler(max_new_tokens=4).sample_bound(
            model, batch_size=1, seq_len=4, device="meta"
        )


def test_the_length_must_be_the_prompt_and_the_budget() -> None:
    model = _model()
    prompt = torch.zeros(1, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="seq_len 8"):
        _sampler(max_new_tokens=5).sample_bound(model, prompt_ids=prompt, seq_len=7)
    with pytest.raises(ValueError, match="seq_len 5"):
        _sampler(max_new_tokens=5).sample_bound(model, batch_size=1, seq_len=6)


def test_a_prompt_that_fills_the_context_is_refused() -> None:
    model = _model()
    prompt = torch.zeros(1, 16384, dtype=torch.long)
    with pytest.raises(ValueError, match="16384"):
        _sampler().sample_bound(model, prompt_ids=prompt, seq_len=16385)


def test_padding_and_tokens_outside_the_vocabulary_are_refused() -> None:
    model = _model()
    prompt = torch.zeros(1, 3, dtype=torch.long)
    with pytest.raises(IncompatibleComponentsError, match="padding"):
        _sampler(max_new_tokens=2).sample_bound(
            model,
            prompt_ids=prompt,
            attention_mask=torch.tensor([[0, 1, 1]]),
            seq_len=5,
        )
    with pytest.raises(ValueError, match="vocabulary"):
        _sampler(max_new_tokens=2).sample_bound(
            model, prompt_ids=torch.full((1, 3), VOCAB), seq_len=5
        )


def test_a_model_without_the_target_time_or_the_cache_is_refused() -> None:
    network = DDiTConfig(
        vocab_size=VOCAB,
        embedding_dim=16,
        output="logits",
        self_condition=True,
        time_conditioning=True,
        num_layers=1,
        num_heads=2,
    )
    table = EmbeddingRepresentationConfig(VOCAB, 16, row_norm=1.2)
    objective = flung_objective(vocab_size=VOCAB, embedding_dim=16, row_norm=1.2)
    method = flung_method(objective=objective)
    model = method.bind(
        EmbeddingDiffusionModel(EmbeddingDiffusionConfig(network, table))
    )
    with pytest.raises(IncompatibleComponentsError):
        _sampler(max_new_tokens=2).sample_bound(model, batch_size=1, seq_len=2)


def test_the_preset_names_this_sampler_with_the_published_tokens() -> None:
    assert to_config(flung_sampler()) == to_config(
        FLUNGBlockSampler(eos_token_id=151645, pad_token_id=151643)
    )


# -- randomness -------------------------------------------------------------------


def _seeded_model() -> BoundMethod:
    """The small model with the seeded weights of the recorded runs (a fresh
    network's output head is zero, so its argmax would not depend on the
    noise)."""
    model = _model()
    weights = cases.weights(torch.float32, cases.READOUT)
    left = model.network.load_state_dict(
        {cases.published_name(name): value for name, value in weights.items()},
        strict=False,
    )
    # The published model holds the table too, which keeps its initial rows.
    assert (left.missing_keys, left.unexpected_keys) == (["embed_table.weight"], [])
    return model


def _generated(model: BoundMethod, seed: int) -> torch.Tensor:
    """The tokens of a run of 20 positions after a prompt of 5 tokens, from a
    CPU generator seeded with ``seed`` (the end token is outside the
    vocabulary, so the budget ends it)."""
    prompt = torch.arange(1, 6)[None]
    sampler = _sampler(steps=4, stable_stop=0, max_new_tokens=20, eos_token_id=VOCAB)
    return sampler.sample_bound(
        model,
        prompt_ids=prompt,
        seq_len=25,
        generator=torch.Generator().manual_seed(seed),
    ).tokens


def test_the_global_generator_is_neither_used_nor_read() -> None:
    """The run draws only from the generator given: the global generator's
    state is unchanged by it, and disturbing that state changes nothing."""
    model = _seeded_model()
    torch.manual_seed(1)
    before = torch.get_rng_state()
    first = _generated(model, seed=7)
    assert torch.equal(torch.get_rng_state(), before)
    torch.manual_seed(12345)
    torch.rand(1000)
    assert torch.equal(_generated(model, seed=7), first)


def test_another_seed_gives_another_result() -> None:
    model = _seeded_model()
    assert not torch.equal(_generated(model, seed=7), _generated(model, seed=8))
