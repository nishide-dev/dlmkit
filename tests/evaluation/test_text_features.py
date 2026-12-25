"""Tests for the scorer's text features: the final hidden state at each
text's last token, as the features of MAUVE.

The tiny scorer is built as in ``test_scorer.py``: a GPT-2-shaped model with
seeded weights and a byte-level tokenizer, written as the three pinned files
and loaded back; nothing is fetched.
"""

from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from dlmkit.evaluation import (
    Scorer,
    TextFeatures,
    load_scorer,
    score_texts,
    text_features,
)
from tests.evaluation.test_scorer import (
    EOS,
    N_POSITIONS,
    build_model,
    build_tokenizer,
    ids,
    pin_of,
)


def _load(tmp_path: Path, *, return_dict: bool = True) -> Scorer:
    model = build_model()
    model.config.return_dict = return_dict
    model.config.to_json_file(tmp_path / "config.json")
    tensors = model.transformer.state_dict()
    save_file(
        {key: value.contiguous() for key, value in tensors.items()},
        tmp_path / "model.safetensors",
    )
    (tmp_path / "tokenizer.json").write_text(build_tokenizer().to_str(), "utf-8")
    return load_scorer(pin_of(tmp_path), tmp_path)


@pytest.fixture
def scorer(tmp_path: Path) -> Scorer:
    """The tiny scorer, written as its three pinned files and loaded."""
    return _load(tmp_path)


TEXTS = ["hello", "a", "abcdefg" + EOS + "xy", "zz" + EOS, "the" + EOS + "end"]


def _final_state(scorer: Scorer, row: list[int]) -> torch.Tensor:
    """The base model's final hidden state at the last of ``row``, computed
    alone, without padding or attention mask."""
    with torch.no_grad():
        states = scorer.model.transformer(
            input_ids=torch.tensor([row])
        ).last_hidden_state
    return states[0, -1]


def test_the_feature_is_the_final_state_at_the_last_token(scorer: Scorer) -> None:
    rows = [
        ids("hello"),
        ids("a"),
        ids("abcdefg", EOS, "xy"),
        ids("zz", EOS),
        ids("the", EOS, "end"),
    ]

    result = text_features(scorer, TEXTS, max_length=N_POSITIONS)

    assert result.features.shape == (len(TEXTS), scorer.model.config.n_embd)
    for i, row in enumerate(rows):
        assert torch.equal(result.features[i], _final_state(scorer, row))
    assert result.lengths.tolist() == [len(row) for row in rows]
    assert result.encoded_lengths.tolist() == [len(row) for row in rows]
    assert not bool(result.truncated.any())


def test_the_final_state_is_after_the_last_layer_norm(scorer: Scorer) -> None:
    model = scorer.model
    row = ids("hello")
    with torch.no_grad():
        hidden = model.transformer(
            input_ids=torch.tensor([row]), output_hidden_states=True
        ).hidden_states
        logits = model(input_ids=torch.tensor([row])).logits[0, -1]

    feature = text_features(scorer, ["hello"], max_length=N_POSITIONS).features[0]

    # The scoring head reads the same state: the feature is what the
    # scorer's last prediction is made from.
    torch.testing.assert_close(model.lm_head(feature), logits, rtol=0, atol=1e-5)
    assert torch.equal(feature, hidden[-1][0, -1])


@pytest.mark.parametrize("batch_size", [2, 3, len(TEXTS), 8])
def test_batches_give_each_row_its_own_last_token(
    scorer: Scorer, batch_size: int
) -> None:
    alone = text_features(scorer, TEXTS, max_length=N_POSITIONS)

    batched = text_features(
        scorer, TEXTS, max_length=N_POSITIONS, batch_size=batch_size
    )

    # Padding changes the shapes of the matrix products, so the values may
    # differ in the last bits; a feature read at the wrong position differs
    # by far more (checked below).
    torch.testing.assert_close(batched.features, alone.features, rtol=0, atol=1e-5)
    assert torch.equal(batched.lengths, alone.lengths)
    gap = (alone.features[0] - alone.features[1]).abs().max()
    assert gap > 1e-2


@pytest.mark.parametrize("batch_size", [1, 3])
def test_a_config_with_return_dict_false_gives_the_same_features(
    scorer: Scorer, tmp_path: Path, batch_size: int
) -> None:
    # One text alone and a padded batch call the base model separately.
    directory = tmp_path / "tuples"
    directory.mkdir()
    tuples = _load(directory, return_dict=False)

    result, expected = (
        text_features(each, TEXTS, max_length=6, batch_size=batch_size)
        for each in (tuples, scorer)
    )

    assert expected.truncated.tolist() == [False, False, True, False, True]
    for field in fields(expected):
        assert torch.equal(getattr(result, field.name), getattr(expected, field.name))


def test_truncation_keeps_the_first_max_length_ids(scorer: Scorer) -> None:
    text = "abcdefghij"

    result = text_features(scorer, [text, "ab"], max_length=4, batch_size=2)

    expected = _final_state(scorer, ids("abcd"))
    torch.testing.assert_close(result.features[0], expected, rtol=0, atol=1e-5)
    assert result.lengths.tolist() == [4, 2]
    assert result.encoded_lengths.tolist() == [10, 2]
    assert result.truncated.tolist() == [True, False]


def test_the_default_max_length_is_the_scorers() -> None:
    import inspect

    assert inspect.signature(text_features).parameters["max_length"].default == 1024
    assert inspect.signature(score_texts).parameters["max_length"].default == 1024


def test_an_empty_text_has_no_feature(scorer: Scorer) -> None:

    with pytest.raises(ValueError, match=r"text\(s\) \[1\]"):
        text_features(scorer, ["abc", "", "d"], max_length=N_POSITIONS)


def test_no_texts(scorer: Scorer) -> None:

    result = text_features(scorer, [], max_length=N_POSITIONS)

    assert result.features.shape == (0, scorer.model.config.n_embd)
    assert result.lengths.shape == (0,)


def test_output_types(scorer: Scorer) -> None:

    result = text_features(scorer, TEXTS, max_length=N_POSITIONS, batch_size=2)

    assert isinstance(result, TextFeatures)
    assert result.features.dtype == torch.float32
    assert result.features.device.type == "cpu"
    assert not result.features.requires_grad
    assert result.lengths.dtype == torch.int64
    assert result.encoded_lengths.dtype == torch.int64
    assert result.truncated.dtype == torch.bool


def test_features_use_the_pinned_numerics(scorer: Scorer) -> None:
    model = scorer.model
    seen: list[tuple[bool, ...]] = []

    def record(module: torch.nn.Module, args: object) -> None:
        seen.append(
            (
                torch.are_deterministic_algorithms_enabled(),
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
                torch.is_grad_enabled(),
                module.training,
            )
        )

    handle = model.transformer.register_forward_pre_hook(record)
    model.train()
    model.transformer.h[1].eval()  # a mixed state, kept as it was
    before = {name: module.training for name, module in model.named_modules()}
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = text_features(scorer, TEXTS, max_length=N_POSITIONS)
    finally:
        handle.remove()

    assert seen == [(True, False, False, False, False)] * len(TEXTS)
    assert result.features.dtype == torch.float32
    assert {name: module.training for name, module in model.named_modules()} == before
    assert torch.are_deterministic_algorithms_enabled() == deterministic


def test_a_model_not_in_float32_is_refused(scorer: Scorer) -> None:
    scorer.model.double()

    with pytest.raises(ValueError, match="float32"):
        text_features(scorer, ["abc"], max_length=N_POSITIONS)


@pytest.mark.parametrize("max_length", [0, -1, N_POSITIONS + 1, True])
def test_max_length_must_fit_the_model(scorer: Scorer, max_length: int) -> None:

    with pytest.raises(ValueError, match="max_length"):
        text_features(scorer, ["abc"], max_length=max_length)


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.0])
def test_batch_size_must_be_a_positive_integer(
    scorer: Scorer, batch_size: object
) -> None:

    with pytest.raises(ValueError, match="batch_size"):
        text_features(scorer, ["abc"], max_length=N_POSITIONS, batch_size=batch_size)  # ty: ignore[invalid-argument-type]  # wrong types on purpose


@pytest.mark.parametrize("texts", ["abc", [b"abc"], ["abc", 3]])
def test_texts_must_be_strings(scorer: Scorer, texts: object) -> None:

    with pytest.raises(TypeError):
        text_features(scorer, texts, max_length=N_POSITIONS)  # ty: ignore[invalid-argument-type]  # wrong types on purpose


def _numerics() -> tuple[bool, ...]:
    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.is_grad_enabled(),
    )


def _check_a_failing_forward_pass(scorer: Scorer, call: Callable[[], object]) -> None:
    """Make the first block fail when ``call`` runs the model, and check
    that module modes and numeric settings come back as they were."""
    model = scorer.model
    model.train()
    model.transformer.h[1].eval()  # a mixed state, kept as it was
    modes = {name: module.training for name, module in model.named_modules()}
    numerics = _numerics()

    def fail(module: torch.nn.Module, args: object) -> None:
        raise RuntimeError("the forward pass failed")

    handle = model.transformer.h[0].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="the forward pass failed"):
            call()
    finally:
        handle.remove()

    assert {name: module.training for name, module in model.named_modules()} == modes
    assert _numerics() == numerics


def test_a_failing_forward_pass_in_scoring_restores_modes_and_numerics(
    scorer: Scorer,
) -> None:
    _check_a_failing_forward_pass(
        scorer,
        lambda: score_texts(
            scorer, ["abc", "de"], max_length=N_POSITIONS, eos_targets="first"
        ),
    )


@pytest.mark.parametrize("batch_size", [1, 2])
def test_a_failing_forward_pass_in_features_restores_modes_and_numerics(
    scorer: Scorer, batch_size: int
) -> None:
    _check_a_failing_forward_pass(
        scorer,
        lambda: text_features(
            scorer, ["abc", "de"], max_length=N_POSITIONS, batch_size=batch_size
        ),
    )
