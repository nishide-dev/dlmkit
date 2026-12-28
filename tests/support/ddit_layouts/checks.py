"""Registration, loading and comparisons shared by the tests of the published
DDiT layouts: the classes of MDLM and BD3-LM, and the trial classes of the
other layouts."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, PreTrainedModel

from dlmkit.models.ddit.configuration_published_ddit import BD3LMConfig, MDLMConfig
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, MDLM
from tests.support.bits import assert_same_bits
from tests.support.copies import on_copies
from tests.support.ddit_layouts.trial_modeling import (
    TrialDDiT,
    TrialDDiTConfig,
    TrialPrefixedDDiT,
    TrialPrefixedDDiTConfig,
)

PAIRS = {
    "mdlm": (MDLMConfig, MDLM),
    "bd3lm": (BD3LMConfig, BD3LM),
    "ddit": (TrialDDiTConfig, TrialDDiT),
    "prefixed_ddit": (TrialPrefixedDDiTConfig, TrialPrefixedDDiT),
}
KINDS = {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"}


def register(*names: str) -> None:
    """Register the named pairs in that order (all of them by default)."""
    for name in names or tuple(PAIRS):
        config, model = PAIRS[name]
        AutoConfig.register(config.model_type, config)
        AutoModel.register(config, model)


def load(directory: Path, **options: Any) -> PreTrainedModel:
    """``AutoModel.from_pretrained`` with 0 missing, 0 unexpected and 0
    mismatched keys."""
    model, info = AutoModel.from_pretrained(
        directory, output_loading_info=True, **options
    )
    assert set(info) == KINDS
    assert {kind: len(found) for kind, found in info.items()} == dict.fromkeys(KINDS, 0)
    return model


def assert_same_tensors(actual: dict[str, Tensor], expected: dict[str, Tensor]) -> None:
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert_same_bits(actual[name], value, name)


def inputs(vocab_size: int, *, time_conditioning: bool) -> Iterator[dict[str, Any]]:
    """Calls: plain, padded, structured and with position ids."""
    generator = torch.Generator().manual_seed(2)
    batch, length = 2, 12
    call: dict[str, Any] = {
        "input_ids": torch.randint(0, vocab_size, (batch, length), generator=generator)
    }
    if time_conditioning:
        call["timestep"] = torch.tensor([0.3, 1.7])
    yield call
    padding = torch.ones(batch, length, dtype=torch.bool)
    padding[1, 9:] = False
    yield call | {"attention_mask": padding}
    blocks = torch.arange(length) // 4
    structure = (blocks[:, None] >= blocks[None, :])[None, None].expand(
        batch, 1, length, length
    )
    yield call | {"attention_mask": structure}
    yield call | {"position_ids": torch.arange(length).flip(0)[None] * 3}


def assert_same_predictions(
    model: nn.Module, reference: nn.Module, vocab_size: int, *, time_conditioning: bool
) -> None:
    """The logits of every call of :func:`inputs`, bit for bit, in eval mode.
    Each model gets its own copy of the inputs, which it must leave as they
    are."""
    assert not model.training and not reference.training
    for index, call in enumerate(
        inputs(vocab_size, time_conditioning=time_conditioning)
    ):
        with torch.no_grad():
            actual, expected = on_copies(
                call,
                lambda given: model(**given).logits,
                lambda given: reference(**given).logits,
            )
        assert expected.isfinite().all() and expected.std() > 0
        assert_same_bits(actual, expected, f"call {index}")


def assert_saves_as_published(
    model: PreTrainedModel, directory: Path, published: dict[str, Tensor]
) -> PreTrainedModel:
    """The save holds the file's names and bits, and reads back with nothing
    missing, unexpected or mismatched and the same tensors; the model read
    back."""
    model.save_pretrained(directory)
    assert_same_tensors(load_file(directory / "model.safetensors"), published)
    again = load(directory)
    assert type(again) is type(model)
    assert_same_tensors(again.state_dict(), model.state_dict())
    return again
