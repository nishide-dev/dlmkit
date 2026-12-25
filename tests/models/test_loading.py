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
    DiffusionLanguageModelConfig,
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


def test_encoding_does_not_depend_on_the_encoders_return_dict(t5_source: str) -> None:
    # transformers' T5 encoder returns a tuple under return_dict=False.
    model = _elf(t5_source)
    model.load_referenced_weights()
    representation = model.representation
    assert isinstance(representation, ELFRepresentation)
    expected = representation.encode(IDS)
    representation.encoder.config.return_dict = False
    assert torch.equal(representation.encode(IDS), expected)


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


class _SubclassConfig(DiffusionLanguageModelConfig):
    model_type = "loading_test_subclass"

    def __init__(self, **kwargs: Any) -> None:
        # transformers turns a configuration subclass without an __init__ of
        # its own into a dataclass whose generated __init__ skips the parent's.
        super().__init__(**kwargs)


class _Subclass(DiffusionLanguageModel):
    config_class = _SubclassConfig


def _tiny_config() -> DiffusionLanguageModelConfig:
    return mdlm_config(vocab_size=9, hidden_size=16, num_layers=1, num_heads=2)


def test_a_subclass_reads_a_checkpoint_of_its_own_model_type(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _Subclass(_SubclassConfig(**_tiny_config().to_dict()))
    model.save_pretrained(tmp_path)
    loaded = _Subclass.from_pretrained(tmp_path)
    assert type(loaded) is _Subclass
    assert type(loaded.config) is _SubclassConfig
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key
    # It holds its method, as any DLMKit checkpoint does.
    with pytest.raises(TypeError, match="is a DLMKit checkpoint"):
        _Subclass.from_pretrained(tmp_path, preset="mdlm")
    # The composed model's own class still reads only its own model_type.
    with pytest.raises(ValueError, match=r"'loading_test_subclass'.*does not read"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_subclass_still_reads_a_checkpoint_of_the_composed_model(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    DiffusionLanguageModel(_tiny_config()).save_pretrained(tmp_path)
    assert type(_Subclass.from_pretrained(tmp_path)) is _Subclass


def test_a_configuration_subclass_without_its_own_init_skips_the_parents() -> None:
    # transformers turns such a subclass into a dataclass: the nested network
    # configuration stays a dict and the model cannot be built.
    class NoInitConfig(DiffusionLanguageModelConfig):
        model_type = "loading_test_no_init"

    config = NoInitConfig(**_tiny_config().to_dict())
    assert isinstance(config.network, dict)
    with pytest.raises(
        ValueError, match="Unrecognized configuration class <class 'dict'>"
    ):
        DiffusionLanguageModel(config)
    # With an __init__ that calls the parent's, the configuration is complete.
    assert not isinstance(_SubclassConfig(**_tiny_config().to_dict()).network, dict)
