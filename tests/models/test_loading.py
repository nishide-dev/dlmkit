"""Loading: the frozen ELF encoder must hold loaded weights before it encodes;
the overridden ``from_pretrained`` keep transformers' loading info and pass
the Hub options on to a referenced encoder."""

from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.models.t5.configuration_t5 import T5Config
from transformers.models.t5.modeling_t5 import T5EncoderModel

import dlmkit.models.elf.modeling_elf as modeling_elf
from dlmkit.models import (
    DiffusionLanguageModel,
    ELFRepresentation,
    ELFRepresentationConfig,
    elf_config,
    mdlm_config,
)

SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
TINY_T5 = T5Config(
    vocab_size=64,
    d_model=16,
    d_kv=4,
    d_ff=32,
    num_layers=2,
    num_heads=4,
    dropout_rate=0.0,
)
IDS = torch.randint(0, 60, (2, 8), generator=torch.Generator().manual_seed(0))


def _elf(source: str | None = None, **options: Any) -> DiffusionLanguageModel:
    config = elf_config(
        encoder=TINY_T5,
        encoder_source=source,
        vocab_size=60,
        max_position_embeddings=16,
        bottleneck_dim=4,
        **SIZES,
        **options,
    )
    return DiffusionLanguageModel(config)


def _train(model: DiffusionLanguageModel) -> torch.Tensor:
    out = model(input_ids=IDS, generator=torch.Generator().manual_seed(1))
    assert out.loss is not None
    return out.loss


@pytest.fixture
def t5_source(tmp_path: Path) -> str:
    torch.manual_seed(0)
    directory = tmp_path / "t5"
    T5EncoderModel(TINY_T5).save_pretrained(directory)
    return str(directory)


def test_the_preset_encoder_refuses_to_encode_until_loaded() -> None:
    representation = elf_config().representation
    assert isinstance(representation, ELFRepresentationConfig)
    with pytest.raises(RuntimeError, match=r"google-t5/t5-small.*load_referenced"):
        ELFRepresentation(representation).encode(torch.zeros(1, 3, dtype=torch.long))


def test_a_referenced_encoder_works_once_read(t5_source: str) -> None:
    model = _elf(t5_source)
    with pytest.raises(RuntimeError, match="load_referenced_weights"):
        _train(model)
    model.load_referenced_weights()
    assert bool(_train(model).isfinite())


def test_an_unavailable_source_gives_a_clear_error(tmp_path: Path) -> None:
    model = _elf(str(tmp_path / "missing"))
    with pytest.raises(OSError, match="cannot read the frozen T5 encoder"):
        model.load_referenced_weights(local_files_only=True)


def test_an_encoder_in_the_weights_counts_once_loaded(tmp_path: Path) -> None:
    model = _elf()
    with pytest.raises(RuntimeError, match="part of the model"):
        _train(model)
    source = _elf(allow_random_encoder=True)
    model.load_state_dict(source.state_dict())
    assert torch.equal(_train(model), _train(source))
    model.save_pretrained(tmp_path / "full")
    assert bool(
        _train(DiffusionLanguageModel.from_pretrained(tmp_path / "full")).isfinite()
    )
    # A checkpoint without the encoder leaves it random, and refused.
    path = tmp_path / "full" / "model.safetensors"
    state = {k: v for k, v in load_file(path).items() if ".encoder." not in k}
    save_file(state, path, metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="part of the model"):
        _train(DiffusionLanguageModel.from_pretrained(tmp_path / "full"))


def test_loading_info_is_returned_as_transformers_returns_it(
    tmp_path: Path, t5_source: str
) -> None:
    model = DiffusionLanguageModel(mdlm_config(vocab_size=64, cond_dim=16, **SIZES))
    model.save_pretrained(tmp_path / "mdlm")
    path = tmp_path / "mdlm" / "model.safetensors"
    state = load_file(path)
    del state["network.head.bias"]
    state["network.extra"] = torch.zeros(1)
    save_file(state, path, metadata={"format": "pt"})
    loaded, info = DiffusionLanguageModel.from_pretrained(
        tmp_path / "mdlm", output_loading_info=True
    )
    assert isinstance(loaded, DiffusionLanguageModel)
    assert "network.head.bias" in info["missing_keys"]
    assert "network.extra" in info["unexpected_keys"]

    representation = _elf(t5_source).representation
    assert isinstance(representation, ELFRepresentation)
    representation.save_pretrained(tmp_path / "representation")
    reloaded, info = ELFRepresentation.from_pretrained(
        tmp_path / "representation", output_loading_info=True
    )
    assert isinstance(reloaded, ELFRepresentation) and reloaded.encoder_loaded
    assert info["missing_keys"] == set() or not info["missing_keys"]


@pytest.mark.parametrize("composed", [True, False])
def test_hub_options_reach_the_referenced_encoder(
    tmp_path: Path, t5_source: str, monkeypatch: pytest.MonkeyPatch, composed: bool
) -> None:
    model = _elf(t5_source)
    model.load_referenced_weights()
    target: Any = model if composed else model.representation
    target.save_pretrained(tmp_path / "saved")
    calls: list[dict[str, Any]] = []
    original = T5EncoderModel.from_pretrained

    def recording(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(modeling_elf.T5EncoderModel, "from_pretrained", recording)
    loader: Any = DiffusionLanguageModel if composed else ELFRepresentation
    loader.from_pretrained(tmp_path / "saved", local_files_only=True, revision="main")
    (kwargs,) = calls
    assert kwargs["local_files_only"] is True
    # The outer revision is the checkpoint's; the encoder keeps its own.
    assert "revision" not in kwargs


def test_a_source_missing_encoder_weights_is_refused(t5_source: str) -> None:
    path = Path(t5_source) / "model.safetensors"
    state = load_file(path)
    name = next(key for key in state if "SelfAttention.q" in key)
    del state[name]
    save_file(state, path, metadata={"format": "pt"})
    model = _elf(t5_source)
    with pytest.raises(ValueError, match="lacks the weights"):
        model.load_referenced_weights()
    with pytest.raises(RuntimeError, match="random weights"):
        _train(model)
