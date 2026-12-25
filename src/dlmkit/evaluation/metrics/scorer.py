"""Loading a pinned GPT-2-shaped scorer, from the Hub cache or a directory."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import huggingface_hub
import torch
from safetensors.torch import load as load_safetensors
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel

from dlmkit.evaluation.metrics.pins import GPT2_LARGE, SCORER_FILES, ScorerPin


@dataclass(frozen=True, eq=False)
class Scorer:
    """A loaded scorer: what :func:`load_scorer` returns and
    :func:`score_texts` takes.

    ``model`` is a float32 ``GPT2LMHeadModel`` in eval mode with gradients
    off, on the CPU; move it with ``scorer.model.to(device)``.
    ``tokenizer`` is the pinned ``tokenizer.json`` and ``eos_id`` the
    model's end-of-text id.
    """

    pin: ScorerPin
    model: GPT2LMHeadModel
    tokenizer: Tokenizer
    eos_id: int


def _read_verified(path: Path, pin: ScorerPin, name: str) -> bytes:
    """The bytes of ``path`` (the pinned file ``name``) once their size and
    SHA-256 equal the pin's; the caller parses these bytes, never the file
    again."""
    size, digest = pin.files[name]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: the pinned {name} of {pin.repository} at "
            f"{pin.revision} (load_scorer(pin, directory, download=True) fetches it)"
        )
    if not path.is_file():
        raise ValueError(f"{path} is not a file")
    actual = path.stat().st_size
    if actual != size:
        raise ValueError(
            f"{path} has {actual} bytes; the pinned {name} of {pin.repository} "
            f"has {size}"
        )
    with path.open("rb") as file:
        data = file.read(size + 1)
    if len(data) != size:
        raise ValueError(
            f"{path} changed while it was read: {len(data)} bytes, not {size}"
        )
    found = hashlib.sha256(data).hexdigest()
    if found != digest:
        raise ValueError(
            f"{path} has SHA-256 {found}; the pinned {name} of {pin.repository} "
            f"has {digest}"
        )
    return data


def _from_hub(
    pin: ScorerPin, cache_dir: str | os.PathLike[str] | None, local_files_only: bool
) -> dict[str, Path]:
    # huggingface_hub's own cache: fetched at the pinned commit on first use,
    # read from the cache afterwards.
    return {
        name: Path(
            huggingface_hub.hf_hub_download(
                repo_id=pin.repository,
                filename=name,
                revision=pin.revision,
                cache_dir=None if cache_dir is None else Path(cache_dir),
                local_files_only=local_files_only,
            )
        )
        for name in SCORER_FILES
    }


def _download_missing(pin: ScorerPin, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in SCORER_FILES:
        if (directory / name).exists():
            continue  # present now: not fetched; checked below like the others
        huggingface_hub.hf_hub_download(
            repo_id=pin.repository,
            filename=name,
            revision=pin.revision,
            local_dir=directory,
            token=False,
        )


def _config(data: bytes) -> GPT2Config:
    settings = json.loads(data.decode("utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("config.json does not hold a JSON object")
    if settings.get("model_type") != "gpt2":
        raise ValueError(
            f"config.json is not a GPT-2 config: {settings.get('model_type')!r}"
        )
    config = GPT2Config(**settings)
    if not config.tie_word_embeddings:
        raise ValueError(
            "config.json sets tie_word_embeddings to false, but the pinned files "
            "hold no output projection of their own"
        )
    # Scoring, and the language model's own forward, read outputs by name;
    # with return_dict=False the base model would return a tuple.
    config.return_dict = True
    return config


def _model(config: GPT2Config, data: bytes, pin: ScorerPin) -> GPT2LMHeadModel:
    model = GPT2LMHeadModel(config).to(torch.float32)
    expected = model.transformer.state_dict()
    stored = load_safetensors(data)
    declared = dict(pin.ignored_tensors)
    # The names of every parameter and buffer of the whole scoring model
    # (the head and non-persistent buffers included), as stored (relative
    # to the base model) and in full.
    whole = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    whole |= {name for name, _ in model.named_buffers(remove_duplicate=False)}
    prefix = "transformer."
    taken = set(expected) | whole | {n.removeprefix(prefix) for n in whole}
    shadowing = sorted(set(declared) & taken)
    if shadowing:
        raise ValueError(f"tensors of the model cannot be ignored: {shadowing}")
    for name, (dtype, shape) in declared.items():
        if name not in stored:
            raise ValueError(f"the declared ignored tensor {name} is not stored")
        tensor = stored.pop(name)
        if tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(
                f"{name} is stored as {tensor.dtype} {tuple(tensor.shape)}; the pin "
                f"declares {dtype} {shape}"
            )
    missing = sorted(set(expected) - set(stored))
    unexpected = sorted(set(stored) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"model.safetensors does not match the model: missing {missing}, "
            f"unexpected {unexpected}"
        )
    for name, tensor in stored.items():
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} is stored as {tensor.dtype}, not torch.float32")
        if tensor.shape != expected[name].shape:
            raise ValueError(
                f"{name} has shape {tuple(tensor.shape)}; the model expects "
                f"{tuple(expected[name].shape)}"
            )
    model.transformer.load_state_dict(stored, strict=True)
    # The files hold the base model only: the scoring head is the input
    # embedding, tied here and checked to be the same parameter.
    model.lm_head.weight = model.transformer.wte.weight
    if model.lm_head.weight is not model.transformer.wte.weight:
        raise ValueError("the output projection is not tied to the input embedding")
    model.eval()
    model.requires_grad_(False)
    return model


def load_scorer(
    pin: ScorerPin | None = None,
    directory: str | os.PathLike[str] | None = None,
    *,
    download: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
) -> Scorer:
    """Load the pinned scorer (by default GPT-2 Large, :data:`GPT2_LARGE`).

    Where the files come from:

    - Without ``directory``: from huggingface_hub's cache, through
      ``huggingface_hub.hf_hub_download`` at the pinned repository and
      commit. The first use fetches the files (about 3.2 GB for GPT-2
      Large); later uses read the cache. ``cache_dir`` and
      ``local_files_only`` are passed on.
    - With ``directory``: from the three files of ``pin`` under their own
      names in it. With ``download=True``, files missing from it are first
      fetched anonymously from the pinned repository and commit into it; a
      file present when it is looked for is not fetched (the check and the
      fetch are not one atomic step, so nothing is promised for a file
      created or replaced concurrently). With the default ``download=False``
      nothing is fetched.

    Each file's size and SHA-256 are checked against the pin before anything
    is parsed, and only the bytes that were checked are used: the config
    builds a ``GPT2Config`` (as ``GPT2Config.from_json_file`` would, except
    that ``return_dict`` is always ``True``, whatever the file says: scoring
    reads the model's outputs by name, and the values are the same), the
    weights are read with safetensors into a new float32 ``GPT2LMHeadModel``
    whose output projection is tied to the input embedding, and the
    tokenizer is ``tokenizers.Tokenizer`` of the pinned ``tokenizer.json``.
    Loading is strict: every tensor of the model must be stored, with dtype
    float32 and its shape, and every stored tensor must be one of the
    model's or one of ``pin.ignored_tensors`` with the declared dtype and
    shape (these are checked and then discarded). No pickle, no remote code,
    no ``from_pretrained``.

    Raises:
        FileNotFoundError: If a pinned file is missing from ``directory``.
        ValueError: If a file's size, SHA-256 or content does not match the
            pin or the model, or if ``download`` is given without
            ``directory``.
    """
    pin = GPT2_LARGE if pin is None else pin
    if directory is None:
        if download:
            raise ValueError(
                "download=True names a directory to fill; without a directory "
                "the files come from huggingface_hub's cache"
            )
        paths = _from_hub(pin, cache_dir, local_files_only)
    else:
        folder = Path(directory)
        if download:
            _download_missing(pin, folder)
        paths = {name: folder / name for name in SCORER_FILES}
    contents = {name: _read_verified(paths[name], pin, name) for name in SCORER_FILES}
    config = _config(contents["config.json"])
    tokenizer = Tokenizer.from_str(contents["tokenizer.json"].decode("utf-8"))
    model = _model(config, contents.pop("model.safetensors"), pin)
    eos_id = config.eos_token_id
    if not isinstance(eos_id, int) or not 0 <= eos_id < config.vocab_size:
        raise ValueError(f"config.json has no usable eos_token_id: {eos_id!r}")
    if tokenizer.id_to_token(eos_id) is None:
        raise ValueError(f"the tokenizer has no token with the end-of-text id {eos_id}")
    if tokenizer.get_vocab_size(with_added_tokens=True) > config.vocab_size:
        raise ValueError("the tokenizer has more ids than the model's vocabulary")
    return Scorer(pin=pin, model=model, tokenizer=tokenizer, eos_id=eos_id)
