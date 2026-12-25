"""Tests for loading a pinned scorer and scoring texts with it.

Every test builds a tiny GPT-2-shaped model and a byte-level tokenizer, writes
them as the three pinned files and loads them back; nothing is fetched.
"""

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from dlmkit.evaluation import (
    GPT2_LARGE,
    Scorer,
    ScorerPin,
    load_scorer,
    perplexity_from_nll,
    score_texts,
    text_features,
)

EOS = "<|endoftext|>"
# Byte-level symbols, one id each, so that printable ASCII characters other
# than the space are their own symbols and ids follow from VOCAB alone.
VOCAB = {
    symbol: i for i, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))
}
EOS_ID = len(VOCAB)
VOCAB_SIZE = EOS_ID + 1
N_POSITIONS = 16
FILES = ("config.json", "model.safetensors", "tokenizer.json")
REVISION = "0123456789abcdef0123456789abcdef01234567"


def ids(*parts: str) -> list[int]:
    """Expected scorer ids: ``EOS`` stands for itself, any other part for
    its characters, one id each."""
    result: list[int] = []
    for part in parts:
        if part == EOS:
            result.append(EOS_ID)
        else:
            assert all(ch.isascii() and ch.isprintable() and ch != " " for ch in part)
            result.extend(VOCAB[ch] for ch in part)
    return result


def build_tokenizer() -> Tokenizer:
    """Byte-level BPE without merges, plus ``<|endoftext|>`` as an added
    special token: the form of GPT-2's ``tokenizer.json``."""
    tokenizer = Tokenizer(models.BPE(vocab=VOCAB, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([AddedToken(EOS, special=True)])
    return tokenizer


def build_config(*, tie_word_embeddings: bool = True) -> GPT2Config:
    return GPT2Config(
        vocab_size=VOCAB_SIZE,
        n_positions=N_POSITIONS,
        n_embd=8,
        n_layer=2,
        n_head=2,
        bos_token_id=EOS_ID,
        eos_token_id=EOS_ID,
        tie_word_embeddings=tie_word_embeddings,
    )


def build_model(
    seed: int = 0, scale: float = 0.5, *, tie_word_embeddings: bool = True
) -> GPT2LMHeadModel:
    """A tiny GPT-2 with seeded weights, large enough that its predictions
    are far from uniform (``scale=0`` makes every weight zero)."""
    model = GPT2LMHeadModel(build_config(tie_word_embeddings=tie_word_embeddings))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(scale * torch.randn(parameter.shape, generator=generator))
    return model.eval()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin_of(
    directory: Path,
    ignored_tensors: Mapping[str, tuple[torch.dtype, tuple[int, ...]]] | None = None,
) -> ScorerPin:
    """A pin of the three files as they are now in ``directory``."""
    return ScorerPin(
        repository="test/tiny-gpt2",
        revision=REVISION,
        files={
            name: ((directory / name).stat().st_size, _sha256(directory / name))
            for name in FILES
        },
        ignored_tensors=ignored_tensors or {},
    )


@dataclass(frozen=True)
class Files:
    directory: Path
    pin: ScorerPin


@pytest.fixture
def write(tmp_path: Path) -> Callable[..., Files]:
    """Write a model's three files into a new directory and pin them."""

    def write_files(
        name: str = "tiny",
        model: GPT2LMHeadModel | None = None,
        state: dict[str, torch.Tensor] | None = None,
    ) -> Files:
        model = model if model is not None else build_model()
        directory = tmp_path / name
        directory.mkdir()
        model.config.to_json_file(directory / "config.json")
        tensors = model.transformer.state_dict() if state is None else state
        save_file(
            {key: value.contiguous() for key, value in tensors.items()},
            directory / "model.safetensors",
        )
        (directory / "tokenizer.json").write_text(build_tokenizer().to_str(), "utf-8")
        return Files(directory, pin_of(directory))

    return write_files


@pytest.fixture
def files(write: Callable[..., Files]) -> Files:
    return write()


def _flip_one_byte(path: Path, offset: int) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))


# --- the pin -----------------------------------------------------------------


def test_gpt2_large_pin_is_the_recorded_one() -> None:
    assert GPT2_LARGE.repository == "openai-community/gpt2-large"
    assert GPT2_LARGE.revision == "32b71b12589c2f8d625668d2335a01cac3249519"
    assert dict(GPT2_LARGE.files) == {
        "model.safetensors": (
            3_247_159_078,
            "5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce",
        ),
        "config.json": (
            666,
            "7fccdcfd6622055342a734c663ee0b61ff4fd697f42467595df0bf4448c8c170",
        ),
        "tokenizer.json": (
            1_355_256,
            "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
        ),
    }
    # The stored causal masks of the 36 blocks, which the current GPT-2 class
    # computes instead of storing; read from the pinned file's header.
    assert dict(GPT2_LARGE.ignored_tensors) == {
        f"h.{block}.attn.bias": (torch.float32, (1, 1, 1024, 1024))
        for block in range(36)
    }


GOOD_FILES = {name: (1, "0" * 64) for name in FILES}


@pytest.mark.parametrize(
    ("repository", "revision", "files"),
    [
        ("", REVISION, GOOD_FILES),  # no repository
        ("test/tiny", "main", GOOD_FILES),  # a branch, not a commit
        ("test/tiny", REVISION.upper(), GOOD_FILES),  # not lower-case hex
        ("test/tiny", REVISION[:-1], GOOD_FILES),  # too short
        ("test/tiny", REVISION, {"config.json": (1, "0" * 64)}),  # files missing
        ("test/tiny", REVISION, {**GOOD_FILES, "README.md": (1, "0" * 64)}),
        ("test/tiny", REVISION, {**GOOD_FILES, "config.json": (0, "0" * 64)}),
        ("test/tiny", REVISION, {**GOOD_FILES, "config.json": (True, "0" * 64)}),
        ("test/tiny", REVISION, {**GOOD_FILES, "config.json": (1, "0" * 63)}),
        ("test/tiny", REVISION, {**GOOD_FILES, "config.json": (1, "G" * 64)}),
    ],
)
def test_pin_rejects_what_does_not_pin(
    repository: str, revision: str, files: dict[str, tuple[int, str]]
) -> None:
    with pytest.raises(ValueError):
        ScorerPin(repository=repository, revision=revision, files=files)


@pytest.mark.parametrize(
    "ignored",
    [
        {"": (torch.float32, (1,))},  # no name
        {"h.0.attn.bias": (torch.float32, (0, 2))},  # an empty dimension
        {"h.0.attn.bias": (torch.float32, (-1,))},
        {"h.0.attn.bias": ("float32", (1,))},  # not a torch dtype
    ],
)
def test_pin_rejects_invalid_ignored_tensors(ignored: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ScorerPin(
            repository="test/tiny",
            revision=REVISION,
            files=GOOD_FILES,
            ignored_tensors=ignored,  # ty: ignore[invalid-argument-type]  # wrong values on purpose
        )


def test_pin_cannot_change_after_it_is_made() -> None:
    files = dict(GOOD_FILES)
    pin = ScorerPin(repository="test/tiny", revision=REVISION, files=files)
    files["config.json"] = (2, "1" * 64)

    assert pin.files["config.json"] == (1, "0" * 64)
    with pytest.raises(TypeError):
        pin.files["config.json"] = (2, "1" * 64)  # ty: ignore[invalid-assignment]  # the mapping is read-only on purpose


# --- loading -----------------------------------------------------------------


def test_loads_the_pinned_files(files: Files) -> None:
    reference = build_model()

    scorer = load_scorer(files.pin, files.directory)

    model = scorer.model
    assert scorer.pin == files.pin
    assert scorer.eos_id == EOS_ID
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    assert all(p.dtype == torch.float32 for p in model.parameters())
    # The output projection is the input embedding, as in GPT-2.
    assert model.lm_head.weight is model.transformer.wte.weight
    for key, value in reference.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key


def test_the_loaded_config_returns_named_outputs_whatever_the_file_says(
    write: Callable[..., Files],
) -> None:
    model = build_model()
    model.config.return_dict = False
    files = write(model=model)
    stored = (files.directory / "config.json").read_bytes()
    assert json.loads(stored)["return_dict"] is False

    scorer = load_scorer(files.pin, files.directory)

    # Only the loaded configuration differs: the pinned file is as it was.
    assert scorer.model.config.return_dict is True
    assert scorer.model.transformer.config.return_dict is True
    assert (files.directory / "config.json").read_bytes() == stored


def test_the_scoring_head_is_the_loaded_input_embedding(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)
    model = scorer.model
    inputs = torch.tensor([ids("hello")])

    with torch.no_grad():
        output = model(input_ids=inputs, output_hidden_states=True)
    hidden = output.hidden_states[-1][0]

    expected = hidden @ build_model().transformer.wte.weight.T
    assert torch.allclose(output.logits[0], expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", FILES)
def test_a_missing_file_fails(files: Files, name: str) -> None:
    (files.directory / name).unlink()

    with pytest.raises(FileNotFoundError, match=name):
        load_scorer(files.pin, files.directory)


@pytest.mark.parametrize("name", FILES)
def test_a_corrupt_file_fails_before_anything_is_parsed(
    files: Files, name: str
) -> None:
    # The first byte: a parser would fail on it too, so the message tells
    # which check caught it.
    _flip_one_byte(files.directory / name, 0)

    with pytest.raises(ValueError, match="SHA-256"):
        load_scorer(files.pin, files.directory)


@pytest.mark.parametrize("name", FILES)
def test_a_changed_byte_anywhere_fails(files: Files, name: str) -> None:
    path = files.directory / name
    _flip_one_byte(path, path.stat().st_size - 2)

    with pytest.raises(ValueError, match="SHA-256"):
        load_scorer(files.pin, files.directory)


@pytest.mark.parametrize("name", FILES)
def test_a_file_of_another_size_fails(files: Files, name: str) -> None:
    path = files.directory / name
    path.write_bytes(path.read_bytes() + b" ")

    with pytest.raises(ValueError, match="bytes"):
        load_scorer(files.pin, files.directory)


@pytest.mark.parametrize("name", FILES)
def test_a_pin_with_another_hash_fails(files: Files, name: str) -> None:
    size, digest = files.pin.files[name]
    other = "0" * 64 if digest != "0" * 64 else "1" * 64
    pin = ScorerPin(
        repository=files.pin.repository,
        revision=files.pin.revision,
        files={**files.pin.files, name: (size, other)},
    )

    with pytest.raises(ValueError, match="SHA-256"):
        load_scorer(pin, files.directory)


def test_a_directory_in_place_of_a_file_fails(files: Files) -> None:
    path = files.directory / "config.json"
    path.unlink()
    path.mkdir()

    with pytest.raises(ValueError, match="not a file"):
        load_scorer(files.pin, files.directory)


def test_a_missing_tensor_fails(write: Callable[..., Files]) -> None:
    model = build_model()
    state = dict(model.transformer.state_dict())
    del state["ln_f.bias"]
    written = write("missing", model, state)

    with pytest.raises(ValueError, match=r"missing.*ln_f\.bias"):
        load_scorer(written.pin, written.directory)


@pytest.mark.parametrize(
    "extra",
    [
        "lm_head.weight",  # the tied projection, stored a second time
        "h.0.attn.bias",  # a buffer that older GPT-2 code stored
    ],
)
def test_an_unexpected_tensor_fails(write: Callable[..., Files], extra: str) -> None:
    model = build_model()
    state = dict(model.transformer.state_dict())
    state[extra] = torch.zeros(2, 2)
    written = write("extra", model, state)

    with pytest.raises(ValueError, match=rf"unexpected.*{extra}"):
        load_scorer(written.pin, written.directory)


def test_a_tensor_of_another_dtype_fails(write: Callable[..., Files]) -> None:
    model = build_model()
    state = dict(model.transformer.state_dict())
    state["wpe.weight"] = state["wpe.weight"].half()
    written = write("half", model, state)

    with pytest.raises(ValueError, match="float32"):
        load_scorer(written.pin, written.directory)


def test_a_tensor_of_another_shape_fails(write: Callable[..., Files]) -> None:
    model = build_model()
    state = dict(model.transformer.state_dict())
    state["ln_f.bias"] = torch.zeros(9)
    written = write("shape", model, state)

    with pytest.raises(ValueError, match=r"ln_f\.bias"):
        load_scorer(written.pin, written.directory)


MASK_SHAPE: tuple[int, ...] = (1, 1, N_POSITIONS, N_POSITIONS)


def _with_stored_masks(
    model: GPT2LMHeadModel,
    shape: tuple[int, ...] = MASK_SHAPE,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    state = dict(model.transformer.state_dict())
    for block in range(2):
        state[f"h.{block}.attn.bias"] = torch.ones(shape, dtype=dtype).tril()
    return state


DECLARED = {f"h.{block}.attn.bias": (torch.float32, MASK_SHAPE) for block in range(2)}


def test_declared_ignored_tensors_are_checked_and_skipped(
    write: Callable[..., Files],
) -> None:
    model = build_model()
    written = write("masks", model, _with_stored_masks(model))
    pin = pin_of(written.directory, DECLARED)

    scorer = load_scorer(pin, written.directory)

    assert "h.0.attn.bias" not in scorer.model.state_dict()
    for key, value in model.state_dict().items():
        assert torch.equal(scorer.model.state_dict()[key], value), key


def test_an_undeclared_stored_mask_is_unexpected(write: Callable[..., Files]) -> None:
    model = build_model()
    written = write("masks", model, _with_stored_masks(model))
    pin = pin_of(written.directory, {"h.0.attn.bias": DECLARED["h.0.attn.bias"]})

    with pytest.raises(ValueError, match=r"unexpected.*h\.1\.attn\.bias"):
        load_scorer(pin, written.directory)


def test_a_declared_ignored_tensor_must_be_stored(write: Callable[..., Files]) -> None:
    written = write("no-masks")  # the file stores no masks
    pin = pin_of(written.directory, DECLARED)

    with pytest.raises(ValueError, match=r"h\.0\.attn\.bias"):
        load_scorer(pin, written.directory)


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((1, 1, N_POSITIONS, N_POSITIONS + 1), torch.float32),
        (MASK_SHAPE, torch.float16),
    ],
)
def test_a_declared_ignored_tensor_must_have_its_shape_and_dtype(
    write: Callable[..., Files], shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    model = build_model()
    written = write("bad-masks", model, _with_stored_masks(model, shape, dtype))
    pin = pin_of(written.directory, DECLARED)

    with pytest.raises(ValueError, match=r"h\.0\.attn\.bias"):
        load_scorer(pin, written.directory)


def test_a_parameter_cannot_be_declared_ignored(files: Files) -> None:
    size_pin = pin_of(files.directory, {"ln_f.bias": (torch.float32, (8,))})

    with pytest.raises(ValueError, match=r"ln_f\.bias"):
        load_scorer(size_pin, files.directory)


def test_the_head_cannot_be_declared_ignored(write: Callable[..., Files]) -> None:
    # lm_head.weight is a parameter of the scoring model, though not of the
    # base model the file stores.
    model = build_model()
    state = dict(model.transformer.state_dict())
    state["lm_head.weight"] = model.lm_head.weight.detach().clone()
    written = write("head", model, state)
    pin = pin_of(
        written.directory, {"lm_head.weight": (torch.float32, (VOCAB_SIZE, 8))}
    )

    with pytest.raises(ValueError, match=r"lm_head\.weight"):
        load_scorer(pin, written.directory)


class _WithScratchBuffer(GPT2LMHeadModel):
    """GPT-2 with a non-persistent buffer, which no state dict lists."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        attention = self.transformer.h[0].attn
        assert isinstance(attention, torch.nn.Module)
        attention.register_buffer("scratch", torch.zeros(2), persistent=False)


def test_a_non_persistent_buffer_cannot_be_declared_ignored(
    write: Callable[..., Files], monkeypatch: pytest.MonkeyPatch
) -> None:
    import dlmkit.evaluation.metrics.scorer as loading

    monkeypatch.setattr(loading, "GPT2LMHeadModel", _WithScratchBuffer)
    model = build_model()
    state = dict(model.transformer.state_dict())
    state["h.0.attn.scratch"] = torch.zeros(2)
    written = write("scratch", model, state)
    pin = pin_of(written.directory, {"h.0.attn.scratch": (torch.float32, (2,))})

    with pytest.raises(ValueError, match=r"h\.0\.attn\.scratch"):
        load_scorer(pin, written.directory)


def test_an_untied_model_is_refused(write: Callable[..., Files]) -> None:
    # The three files hold no output projection of their own.
    written = write("untied", build_model(tie_word_embeddings=False))

    with pytest.raises(ValueError, match="tie_word_embeddings"):
        load_scorer(written.pin, written.directory)


def test_loading_without_download_never_fetches(
    files: Files, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> str:
        raise AssertionError("fetched a file")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)

    load_scorer(files.pin, files.directory)
    (files.directory / "config.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_scorer(files.pin, files.directory)


def test_download_fetches_only_missing_files_at_the_pinned_revision(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cache"
    target.mkdir()
    (target / "tokenizer.json").write_bytes(
        (files.directory / "tokenizer.json").read_bytes()
    )
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        calls.append(kwargs)
        name = str(kwargs["filename"])
        destination = Path(str(kwargs["local_dir"])) / name
        destination.write_bytes((files.directory / name).read_bytes())
        return str(destination)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    scorer = load_scorer(files.pin, target, download=True)

    assert scorer.eos_id == EOS_ID
    assert sorted(str(call["filename"]) for call in calls) == [
        "config.json",
        "model.safetensors",
    ]
    for call in calls:
        assert call["repo_id"] == files.pin.repository
        assert call["revision"] == files.pin.revision
        assert call["token"] is False  # anonymous: no stored credentials
        assert Path(str(call["local_dir"])) == target


def test_downloaded_files_are_verified(
    files: Files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def corrupt_download(**kwargs: object) -> str:
        destination = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        destination.write_bytes(
            (files.directory / str(kwargs["filename"])).read_bytes()[:-1] + b"?"
        )
        return str(destination)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", corrupt_download)

    with pytest.raises(ValueError, match="SHA-256"):
        load_scorer(files.pin, tmp_path / "cache", download=True)


def test_download_does_not_replace_a_corrupt_local_file(
    files: Files, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> str:
        raise AssertionError("fetched a file that was present")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    _flip_one_byte(files.directory / "config.json", 0)

    with pytest.raises(ValueError, match="SHA-256"):
        load_scorer(files.pin, files.directory, download=True)


def test_without_a_directory_the_files_come_from_the_hub_cache(
    files: Files, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    def cached(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(files.directory / str(kwargs["filename"]))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cached)

    scorer = load_scorer(files.pin, cache_dir="somewhere", local_files_only=True)

    assert scorer.eos_id == EOS_ID
    assert sorted(str(call["filename"]) for call in calls) == list(FILES)
    for call in calls:
        assert call["repo_id"] == files.pin.repository
        assert call["revision"] == files.pin.revision
        assert call["cache_dir"] == Path("somewhere")
        assert call["local_files_only"] is True


def test_files_from_the_hub_cache_are_verified(
    files: Files, monkeypatch: pytest.MonkeyPatch
) -> None:
    _flip_one_byte(files.directory / "model.safetensors", 100)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda **kwargs: str(files.directory / str(kwargs["filename"])),
    )

    with pytest.raises(ValueError, match="SHA-256"):
        load_scorer(files.pin)


def test_the_default_pin_is_gpt2_large(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def stop(**kwargs: object) -> str:
        seen.append(kwargs["repo_id"])
        raise OSError("not fetched in a test")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", stop)

    with pytest.raises(OSError, match="not fetched"):
        load_scorer()
    assert seen == [GPT2_LARGE.repository]


def test_download_needs_a_directory() -> None:
    with pytest.raises(ValueError, match="names a directory"):
        load_scorer(GPT2_LARGE, download=True)


# --- re-tokenising -----------------------------------------------------------

STRINGS = [
    "ab" + EOS + "c",
    EOS,
    EOS + EOS,
    "x" + EOS + "y z",
    " " + EOS + " ",
    "<|endo",
    "line\n\nnext",
    "",
]


def test_the_literal_eos_is_the_eos_id(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)

    scored = score_texts(
        scorer,
        ["ab" + EOS + "c", EOS],
        max_length=N_POSITIONS,
        eos_targets="exclude",
    )

    assert scored.ids[0, :4].tolist() == ids("ab", EOS, "c")
    assert scored.ids[1, :1].tolist() == [EOS_ID]


@pytest.mark.parametrize("text", STRINGS)
def test_ids_agree_with_the_transformers_tokenizer(files: Files, text: str) -> None:
    # The reference implementation re-tokenises with transformers' fast
    # tokenizer; on the same tokenizer.json it gives the same ids.
    scorer = load_scorer(files.pin, files.directory)
    reference = PreTrainedTokenizerFast(tokenizer_object=build_tokenizer())

    scored = score_texts(scorer, [text], max_length=N_POSITIONS, eos_targets="exclude")

    length = int(scored.lengths[0])
    assert scored.ids[0, :length].tolist() == reference(text)["input_ids"]


def test_truncation_keeps_the_first_max_length_ids(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)
    long, short = "abcdefghij", "abcde"

    scored = score_texts(scorer, [long, short], max_length=5, eos_targets="exclude")

    assert scored.lengths.tolist() == [5, 5]
    assert scored.truncated.tolist() == [True, False]
    assert scored.ids.tolist() == [ids("abcde"), ids("abcde")]
    assert scored.count.tolist() == [4, 4]


# --- the scoring masks -------------------------------------------------------

MASKS = [
    # (parts, exclude, first): position 0 is never a target.
    (("ab", EOS, "cd"), [0, 1, 0, 1, 1], [0, 1, 1, 1, 1]),  # EOS in the middle
    ((EOS, "ab", EOS, "c"), [0, 1, 1, 0, 1], [0, 1, 1, 0, 1]),  # EOS at 0
    (("abc",), [0, 1, 1], [0, 1, 1]),  # no EOS
    (("a", EOS, "b", EOS), [0, 0, 1, 0], [0, 1, 1, 0]),  # only the first EOS
    (("a", EOS), [0, 0], [0, 1]),
    ((EOS, EOS), [0, 0], [0, 0]),
    (("a",), [0], [0]),  # one token: no target
]


@pytest.mark.parametrize(("parts", "exclude", "first"), MASKS)
def test_scoring_masks(
    files: Files, parts: tuple[str, ...], exclude: list[int], first: list[int]
) -> None:
    scorer = load_scorer(files.pin, files.directory)
    text = "".join(parts)

    for eos_targets, expected in (("exclude", exclude), ("first", first)):
        scored = score_texts(
            scorer, [text], max_length=N_POSITIONS, eos_targets=eos_targets
        )
        assert scored.ids[0].tolist() == ids(*parts)
        assert scored.mask[0].tolist() == [bool(m) for m in expected], eos_targets
        assert scored.count.tolist() == [sum(expected)]


def test_the_empty_text_has_no_target(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)

    scored = score_texts(
        scorer, ["", "abc"], max_length=N_POSITIONS, eos_targets="first"
    )

    assert scored.lengths.tolist() == [0, 3]
    assert scored.count.tolist() == [0, 2]
    assert scored.nll_sum[0].item() == 0.0
    assert scored.truncated.tolist() == [False, False]
    assert not scored.mask[0].any()
    # The sample mean needs every sample scored: the caller sees the gap.
    with pytest.raises(ValueError, match="row"):
        perplexity_from_nll(scored.nll, scored.mask, "samples")


def test_no_texts(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)

    scored = score_texts(scorer, [], max_length=N_POSITIONS, eos_targets="exclude")

    assert scored.ids.shape == scored.nll.shape == scored.mask.shape == (0, 0)
    assert scored.count.shape == scored.lengths.shape == (0,)


# --- the negative log-likelihoods ---------------------------------------------


def test_nll_of_a_zero_model_is_log_vocab_size(write: Callable[..., Files]) -> None:
    # All weights zero: every logit is zero, every prediction uniform.
    written = write("zero", build_model(scale=0.0))
    scorer = load_scorer(written.pin, written.directory)

    scored = score_texts(
        scorer, ["abcd" + EOS + "e"], max_length=N_POSITIONS, eos_targets="exclude"
    )

    expected = math.log(VOCAB_SIZE)
    targets = scored.nll[0, 1:6]  # including the unscored EOS target
    assert targets.tolist() == pytest.approx([expected] * 5, rel=1e-6)
    assert scored.count.tolist() == [4]
    assert scored.nll_sum[0].item() == pytest.approx(4 * expected, rel=1e-6)


def test_nll_is_minus_log_softmax_of_the_previous_position(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)
    text_ids = ids("hello", EOS, "world")
    with torch.no_grad():
        logits = build_model()(input_ids=torch.tensor([text_ids])).logits[0].double()
    expected = [math.nan] + [
        (torch.logsumexp(logits[j - 1], 0) - logits[j - 1, text_ids[j]]).item()
        for j in range(1, len(text_ids))
    ]

    scored = score_texts(
        scorer,
        ["hello" + EOS + "world"],
        max_length=N_POSITIONS,
        eos_targets="first",
    )

    assert scored.nll.dtype == torch.float64
    assert math.isnan(scored.nll[0, 0].item())
    assert scored.nll[0, 1:].tolist() == pytest.approx(expected[1:], rel=1e-5)
    assert len(set(expected[1:])) > 1  # the predictions are not uniform
    masked = scored.nll[0][scored.mask[0]]
    assert scored.nll_sum[0].item() == pytest.approx(masked.sum().item(), rel=1e-12)


def test_a_config_with_return_dict_false_scores_the_same(
    write: Callable[..., Files],
) -> None:
    texts = ["hello", "a", "", "ab" + EOS + "cd"]
    named = write("named")
    model = build_model()
    model.config.return_dict = False
    tuples = write("tuples", model)
    settings = json.loads((tuples.directory / "config.json").read_text("utf-8"))
    assert settings["return_dict"] is False

    result, expected = (
        score_texts(
            load_scorer(files.pin, files.directory),
            texts,
            max_length=N_POSITIONS,
            eos_targets="first",
        )
        for files in (tuples, named)
    )

    assert expected.count.tolist() == [4, 0, 0, 4]
    for field in fields(expected):
        # nan marks the unscored positions of nll.
        torch.testing.assert_close(
            getattr(result, field.name),
            getattr(expected, field.name),
            rtol=0,
            atol=0,
            equal_nan=True,
        )


def test_a_model_of_the_caller_with_return_dict_false_is_refused() -> None:
    # A scorer can be put together by hand; its model's configuration belongs
    # to the caller and is not changed.
    model = build_model()
    model.config.return_dict = False
    scorer = Scorer(GPT2_LARGE, model, build_tokenizer(), EOS_ID)

    with pytest.raises(ValueError, match="return_dict=False"):
        score_texts(scorer, ["ab"], max_length=N_POSITIONS, eos_targets="first")
    with pytest.raises(ValueError, match="return_dict=False"):
        text_features(scorer, ["ab"], max_length=N_POSITIONS)

    assert model.config.return_dict is False


def test_each_text_is_scored_alone(files: Files) -> None:
    # Batch 1 without padding: a text's scores do not depend on the others.
    scorer = load_scorer(files.pin, files.directory)
    texts = ["ab" + EOS + "cdefg", "xyz", ""]

    together = score_texts(scorer, texts, max_length=N_POSITIONS, eos_targets="first")

    for i, text in enumerate(texts):
        alone = score_texts(scorer, [text], max_length=N_POSITIONS, eos_targets="first")
        length = int(together.lengths[i])
        assert torch.equal(together.ids[i, :length], alone.ids[0, :length])
        assert torch.equal(together.mask[i, :length], alone.mask[0, :length])
        assert torch.allclose(
            together.nll[i, 1:length], alone.nll[0, 1:length], rtol=0, atol=0
        )
        assert together.nll_sum[i].item() == alone.nll_sum[0].item()


def test_padding_after_each_text(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)

    scored = score_texts(
        scorer, ["abcde", "ab"], max_length=N_POSITIONS, eos_targets="exclude"
    )

    assert scored.ids.shape == (2, 5)
    assert scored.ids[1, 2:].tolist() == [-1, -1, -1]
    assert scored.mask[1, 2:].tolist() == [False, False, False]
    assert all(math.isnan(v) for v in scored.nll[1, 2:].tolist())


def test_output_types(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)

    scored = score_texts(
        scorer, ["abc", "de"], max_length=N_POSITIONS, eos_targets="exclude"
    )

    assert scored.ids.dtype == torch.int64
    assert scored.nll.dtype == torch.float64
    assert scored.mask.dtype == torch.bool
    assert scored.nll_sum.dtype == torch.float64
    assert scored.count.dtype == torch.int64
    assert scored.lengths.dtype == torch.int64
    assert scored.truncated.dtype == torch.bool
    assert torch.equal(scored.count, scored.mask.sum(dim=1))


def test_scoring_runs_with_the_pinned_numerics(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)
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

    handle = scorer.model.register_forward_pre_hook(record)
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    scorer.model.train()  # the scorer scores in eval mode regardless
    try:
        score_texts(scorer, ["abc"], max_length=N_POSITIONS, eos_targets="exclude")
    finally:
        handle.remove()

    assert seen == [(True, False, False, False, False)]
    after = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    assert after == before


def test_an_outer_autocast_does_not_lower_the_precision(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)
    texts = ["hello" + EOS + "world", "abcdefg"]
    plain = score_texts(scorer, texts, max_length=N_POSITIONS, eos_targets="exclude")
    dtypes: list[torch.dtype] = []

    def record(module: torch.nn.Module, args: object, output: torch.Tensor) -> None:
        dtypes.append(output.dtype)

    handle = scorer.model.lm_head.register_forward_hook(record)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            scored = score_texts(
                scorer, texts, max_length=N_POSITIONS, eos_targets="exclude"
            )
            # The enclosing context is intact afterwards.
            assert torch.is_autocast_enabled("cpu")
            assert torch.get_autocast_dtype("cpu") == torch.bfloat16
            inside = torch.ones(2, 2) @ torch.ones(2, 2)
    finally:
        handle.remove()

    assert dtypes == [torch.float32, torch.float32]
    assert inside.dtype == torch.bfloat16
    assert not torch.is_autocast_enabled("cpu")
    assert torch.equal(scored.nll.nan_to_num(), plain.nll.nan_to_num())


def test_training_modes_are_restored(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)
    model = scorer.model
    model.train()
    model.transformer.h[1].eval()  # a mixed state, kept as it was
    before = {name: module.training for name, module in model.named_modules()}

    score_texts(scorer, ["abc"], max_length=N_POSITIONS, eos_targets="exclude")

    after = {name: module.training for name, module in model.named_modules()}
    assert after == before


def test_modes_are_restored_when_switching_to_eval_fails(
    files: Files, monkeypatch: pytest.MonkeyPatch
) -> None:
    scorer = load_scorer(files.pin, files.directory)
    model = scorer.model
    model.train()
    block = model.transformer.h[1]
    assert isinstance(block, torch.nn.Module)
    switch = block.train

    def fail_on_eval(mode: bool = True) -> torch.nn.Module:
        if not mode:
            raise RuntimeError("cannot switch")
        return switch(mode)

    monkeypatch.setattr(block, "train", fail_on_eval)

    with pytest.raises(RuntimeError, match="cannot switch"):
        score_texts(scorer, ["abc"], max_length=N_POSITIONS, eos_targets="exclude")

    assert all(module.training for module in model.modules())


def test_a_model_not_in_float32_is_refused(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)
    scorer.model.double()

    with pytest.raises(ValueError, match="float32"):
        score_texts(scorer, ["abc"], max_length=N_POSITIONS, eos_targets="exclude")


# --- arguments ---------------------------------------------------------------


@pytest.mark.parametrize("max_length", [0, -1, N_POSITIONS + 1, True])
def test_max_length_must_fit_the_model(files: Files, max_length: int) -> None:
    scorer = load_scorer(files.pin, files.directory)

    with pytest.raises(ValueError, match="max_length"):
        score_texts(scorer, ["abc"], max_length=max_length, eos_targets="exclude")


def test_unknown_eos_targets_raises(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)

    with pytest.raises(ValueError, match="eos_targets"):
        score_texts(scorer, ["abc"], max_length=N_POSITIONS, eos_targets="all")  # ty: ignore[invalid-argument-type]  # an invalid value on purpose


def test_eos_targets_has_no_default(files: Files) -> None:
    scorer = load_scorer(files.pin, files.directory)

    with pytest.raises(TypeError):
        score_texts(scorer, ["abc"])  # ty: ignore[missing-argument]  # left out on purpose


@pytest.mark.parametrize("texts", ["abc", [b"abc"], ["abc", 3]])
def test_texts_must_be_strings(files: Files, texts: object) -> None:
    scorer = load_scorer(files.pin, files.directory)

    with pytest.raises(TypeError):
        score_texts(scorer, texts, max_length=N_POSITIONS, eos_targets="exclude")  # ty: ignore[invalid-argument-type]  # wrong types on purpose
