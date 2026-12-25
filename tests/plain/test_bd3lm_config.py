"""The configuration of BD3-LM's network under the publisher's names: which
fields of a ``config.json`` are read, which are refused, and what a save
keeps. What it shares with MDLM's is tested in ``test_mdlm_config.py``."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig, AutoModel

from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.ddit._plain_configuration import BD3LMConfig
from dlmkit.models.ddit._plain_modeling import BD3LM
from dlmkit.models.ddit.published import bd3lm_network_from_published
from tests.plain.ddit_layouts import files

Register = Callable[[Callable[[], object]], None]

# The fields of the published files; the sizes are small.
PUBLISHED = files.LAYOUTS["bd3lm"].config
OWN = {
    "block_size": 4,
    "cross_attn": True,
    "var_min": True,
    "sampling_eps_min": 0.001,
    "sampling_eps_max": 0.999,
    "attn_backend": "flex",
    "adaln": True,
    "causal": False,
    "time_conditioning": False,
}
"""The fields beside the sizes, with the values of the block-size-4 file."""


def _from_file(directory: Path, config: dict[str, Any]) -> Any:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    return AutoConfig.from_pretrained(directory)


def test_the_published_fields_are_read_and_saved(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    config = _from_file(tmp_path / "published", PUBLISHED)
    assert type(config) is BD3LMConfig
    assert config.dtype == torch.float32
    config.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    for field in (*files.SIZES, *OWN, "model_type"):
        assert saved[field] == PUBLISHED[field], field
        assert getattr(config, field) == PUBLISHED[field], field
    # The expression of the rotary frequencies is the class's, not a field.
    assert config.rotary_frequencies == "reciprocal"
    assert set(saved) <= set(PUBLISHED) | {"dtype", "tie_word_embeddings"}
    again = AutoConfig.from_pretrained(tmp_path / "saved")
    assert type(again) is BD3LMConfig
    unnamed = {"_name_or_path": None}
    assert again.to_dict() | unnamed == config.to_dict() | unnamed


def test_the_defaults_are_the_values_of_the_block_size_4_file() -> None:
    config = BD3LMConfig()
    for field, value in OWN.items():
        assert getattr(config, field) == value, field
    assert (config.vocab_size, config.hidden_dim, config.n_blocks) == (50258, 768, 12)
    assert (config.n_heads, config.cond_dim, config.dropout) == (12, 128, 0.1)
    assert config.model_length == config.max_position_embeddings == 1024


def test_one_block_over_the_context_is_the_pretrained_layout() -> None:
    config = BD3LMConfig(block_size=1024, cross_attn=False, attn_backend="sdpa")
    assert config.block_size == config.model_length
    # The backend is a kernel of the publisher's code: kept, not read.
    assert config.attn_backend == "sdpa"
    assert config._attn_implementation != "flex"


REFUSED: list[tuple[dict[str, object], type[Exception], str]] = [
    ({"adaln": False}, ValueError, "adaln"),
    ({"causal": True}, ValueError, "causal"),
    ({"time_conditioning": True}, ValueError, "time_conditioning"),
    ({"tie_word_embeddings": True}, ValueError, "tie_word_embeddings"),
    ({"new_option": 1}, ValueError, "new_option"),
    ({"rotary_frequencies": "negative_power"}, ValueError, "rotary_frequencies"),
    ({"gradient_checkpointing": True}, ValueError, "gradient_checkpointing"),
    ({"block_size": 5}, ValueError, "whole number of blocks"),
    ({"block_size": 0}, ValueError, "block_size"),
    ({"block_size": 4.0}, TypeError, "block_size"),
    ({"cross_attn": False}, ValueError, "cross_attn"),
    ({"block_size": files.LENGTH}, ValueError, "cross_attn"),
    ({"sampling_eps_min": 0.0}, ValueError, "sampling_eps_min"),
    ({"sampling_eps_max": 1.5}, ValueError, "sampling_eps_max"),
    ({"sampling_eps_min": 0.9, "sampling_eps_max": 0.1}, ValueError, "sampling_eps"),
    ({"hidden_dim": 100, "n_heads": 3}, ValueError, "divisible"),
]


@pytest.mark.parametrize(("fields", "error", "match"), REFUSED)
def test_a_field_the_network_does_not_implement_is_refused(
    tmp_path: Path,
    plain_auto: Register,
    fields: dict[str, object],
    error: type[Exception],
    match: str,
) -> None:
    plain_auto(register_plain_models)
    with pytest.raises(error, match=match):
        _from_file(tmp_path, PUBLISHED | fields)
    # Changed after it was built, the configuration builds no model.
    config = BD3LMConfig(**files.SIZES)
    for name, value in fields.items():
        setattr(config, name, value)
    with pytest.raises(error, match=match):
        BD3LM(config)


@pytest.mark.parametrize("field", ["adaln", "causal", "time_conditioning"])
def test_the_composed_reading_refuses_the_same_flags(field: str) -> None:
    changed = PUBLISHED | {field: not PUBLISHED[field]}
    with pytest.raises(ValueError, match=field):
        bd3lm_network_from_published(changed)


def test_an_override_at_loading_is_checked(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    files.write(tmp_path, "bd3lm")
    for load in (BD3LM, AutoModel):
        with pytest.raises(ValueError, match="whole number of blocks"):
            load.from_pretrained(tmp_path, block_size=5)
        assert load.from_pretrained(tmp_path, block_size=8).config.block_size == 8
