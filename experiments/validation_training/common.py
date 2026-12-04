"""What the validation-training scripts share: the configuration, the data,
the model, the evaluation and the run record. Not part of the package."""

import dataclasses
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

import dlmkit
from dlmkit.data import (
    TEXT8_MASK_TOKEN_ID,
    TEXT8_SHA256,
    TEXT8_VOCAB_SIZE,
    decode_text8,
    text8_sequences,
)
from dlmkit.models import DiffusionLanguageModel, TransformerConfig, mdlm_config
from dlmkit.training import derive_seed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_CONFIG = HERE / "config.json"


@dataclasses.dataclass(frozen=True)
class Config:
    """The run's settings; ``config.json`` holds every field."""

    seed: int
    data: dict[str, Any]
    network: dict[str, Any]
    batch_size: int
    max_steps: int
    learning_rate: float
    weight_decay: float
    betas: tuple[float, float]
    eps: float
    warmup_steps: int
    gradient_clip_val: float
    precision: str
    ema_decay: float
    val_every_n_steps: int
    val_seed: int
    final_val_seeds: tuple[int, ...]
    log_every_n_steps: int
    sampling: dict[str, Any]

    @classmethod
    def load(cls, path: Path, **overrides: Any) -> "Config":
        values = json.loads(path.read_text())
        names = {field.name for field in dataclasses.fields(cls)}
        if set(values) != names:
            raise ValueError(f"config keys differ: {sorted(set(values) ^ names)}")
        values.update({k: v for k, v in overrides.items() if v is not None})
        values["betas"] = tuple(values["betas"])
        values["final_val_seeds"] = tuple(values["final_val_seeds"])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def text8_file(config: Config) -> Path:
    """The text8 file from the Hub at the configured revision, checked
    against its SHA-256 (downloaded once into the git-ignored data/)."""
    from huggingface_hub import hf_hub_download

    data = config.data
    path = Path(
        hf_hub_download(
            data["repo_id"],
            data["filename"],
            repo_type="dataset",
            revision=data["revision"],
            cache_dir=ROOT / "data" / "hub",
        )
    )
    digest = sha256_file(path)
    if digest != data["sha256"] or digest != TEXT8_SHA256:
        raise ValueError(f"{path.name} has SHA-256 {digest}, expected {TEXT8_SHA256}")
    return path


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def split_tensor(corpus: bytes, split: str, seq_len: int) -> tuple[Tensor, dict]:
    """A split's sequences (``dlmkit.data.text8_sequences``) as a uint8
    ``[N, seq_len]`` tensor, with the counts of the cut."""
    packed = text8_sequences(corpus, split, seq_len=seq_len)
    rows = torch.tensor(packed.sequences, dtype=torch.uint8)
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    return rows, {
        "split": split,
        "sequences": len(packed.sequences),
        "tokens": packed.tokens,
        "dropped": packed.dropped,
        "sha256_of_sequences": digest,
    }


class ShuffledBatches:
    """Training batches ``{"input_ids": [B, L] long}`` in a seeded random
    order, the last partial batch of an epoch dropped, endless over epochs.

    The order of epoch ``e`` is a permutation drawn from
    ``derive_seed("data", seed, e)``, and the position is the loader's state
    (``state_dict``), which Lightning saves in its checkpoints: a resumed run
    reads the batches the uninterrupted one read.
    """

    def __init__(
        self, rows: Tensor, batch_size: int, seed: int, device: torch.device
    ) -> None:
        self.rows = rows
        self.batch_size = batch_size
        self.seed = seed
        self.device = device
        self.epoch = 0
        self.position = 0

    def __len__(self) -> int:
        return len(self.rows) // self.batch_size

    def _order(self) -> Tensor:
        generator = torch.Generator().manual_seed(
            derive_seed("data", self.seed, self.epoch)
        )
        return torch.randperm(len(self.rows), generator=generator)

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        order = self._order()
        while self.position < len(self):
            start = self.position * self.batch_size
            index = order[start : start + self.batch_size]
            self.position += 1
            batch = self.rows[index].to(self.device, non_blocking=True).long()
            yield {"input_ids": batch}
        self.epoch += 1
        self.position = 0

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch = state["epoch"]
        self.position = state["position"]


class OrderedBatches:
    """Validation batches in corpus order; the last one may be smaller."""

    def __init__(self, rows: Tensor, batch_size: int, device: torch.device) -> None:
        self.rows = rows
        self.batch_size = batch_size
        self.device = device

    def __len__(self) -> int:
        return math.ceil(len(self.rows) / self.batch_size)

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        for start in range(0, len(self.rows), self.batch_size):
            batch = self.rows[start : start + self.batch_size]
            yield {"input_ids": batch.to(self.device).long()}


def build_model(config: Config) -> DiffusionLanguageModel:
    """The earlier text8 recipe's MDLM: the MDLM preset with the Transformer
    network of width 512, 8 layers and 8 heads, and the text8 vocabulary;
    initialised after seeding torch with the run's seed."""
    network = TransformerConfig(vocab_size=TEXT8_VOCAB_SIZE, **config.network)
    model_config = mdlm_config(
        vocab_size=TEXT8_VOCAB_SIZE,
        mask_token_id=TEXT8_MASK_TOKEN_ID,
        network=network,
    )
    torch.manual_seed(config.seed)
    return DiffusionLanguageModel(model_config)


def validate(
    model: DiffusionLanguageModel,
    rows: Tensor,
    config: Config,
    val_seeds: tuple[int, ...],
    precision: str,
) -> dict[str, dict[str, float]]:
    """The validation metrics of ``model``'s current weights on all ``rows``,
    once per validation seed, through ``DiffusionLanguageModule`` and
    ``lightning.Trainer.validate`` (the in-training validation's code)."""
    import lightning as L

    from dlmkit.training import DiffusionLanguageModule

    results: dict[str, dict[str, float]] = {}
    for val_seed in val_seeds:
        trainer = L.Trainer(
            accelerator="gpu",
            devices=1,
            precision=precision,  # ty: ignore[invalid-argument-type]
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
        )
        module = DiffusionLanguageModule(model, seed=config.seed, val_seed=val_seed)
        loader = OrderedBatches(rows, config.batch_size, torch.device("cuda"))
        (metrics,) = trainer.validate(module, loader, verbose=False)
        results[str(val_seed)] = {k: float(v) for k, v in metrics.items()}
    return results


def mean_and_standard_error(values: list[float]) -> dict[str, float | None]:
    """The mean and its standard error; the error is ``None`` (JSON ``null``)
    for a single value."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return {"mean": mean, "standard_error": None, "n": n}
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return {"mean": mean, "standard_error": math.sqrt(variance / n), "n": n}


def generation_metrics(
    model: DiffusionLanguageModel, corpus: bytes, config: Config
) -> dict[str, Any]:
    """Unconditional samples (``dlmkit.evaluation.evaluate``) and their
    pooled unigram entropy in bits and the share of frequent words (against
    the words of the validation split), as the earlier recipe logged them."""
    from dlmkit.data import TEXT8_SPLITS
    from dlmkit.evaluation import (
        UnconditionalGeneration,
        evaluate,
        frequent_word_share,
        reference_word_counts,
        text_words,
        unigram_entropy,
    )
    from dlmkit.samplers import MaskedAncestralSampler
    from dlmkit.schedules import LinearTimeGrid

    sampling = config.sampling
    task = UnconditionalGeneration(
        sampling["num_samples"],
        config.data["seq_len"],
        decode=decode_text8,
        decoding="dlmkit.data.decode_text8",
    )
    sampler = MaskedAncestralSampler(LinearTimeGrid(sampling["num_steps"]))
    generator = torch.Generator("cuda").manual_seed(sampling["seed"])
    # Lightning moves the model to the CPU when fit or validate ends.
    model.to("cuda").eval()
    result = evaluate(
        model,
        task,
        generator=generator,
        sampler=sampler,
        batch_size=sampling["num_samples"],
        keep_tokens=True,
    )
    assert result.tokens is not None
    tokens = torch.tensor(result.tokens)
    texts = [decode_text8(row.tolist()) for row in tokens]
    start, stop = TEXT8_SPLITS["validation"]
    reference = reference_word_counts(corpus[start:stop].decode("ascii"))
    entropy = float(unigram_entropy(tokens.cpu(), TEXT8_VOCAB_SIZE)) / math.log(2)
    return {
        "sampler": f"MaskedAncestralSampler(LinearTimeGrid({sampling['num_steps']}))",
        "num_samples": len(texts),
        "masks_left": int((tokens == TEXT8_MASK_TOKEN_ID).sum()),
        "unigram_entropy_bits": entropy,
        "frequent_word_share": frequent_word_share(
            [text_words(text) for text in texts], reference, min_count=5
        ),
        "nfe": result.conditions["nfe"],
        "first_samples": texts[:4],
    }


def environment() -> dict[str, Any]:
    import lightning
    import transformers

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    device = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {
        "commit": commit,
        "tracked_files_modified": bool(dirty),
        "python": platform.python_version(),
        "dlmkit": dlmkit.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "lightning": lightning.__version__,
        "gpu": None if device is None else device.name,
        "gpu_memory_gib": None if device is None else device.total_memory / 2**30,
        "argv": [Path(sys.argv[0]).name, *sys.argv[1:]],
    }


def weights_sha256(model: torch.nn.Module) -> str:
    """SHA-256 over the ``state_dict`` entries in name order: name, dtype,
    shape and the raw bytes of each."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(f"{name}/{value.dtype}/{tuple(value.shape)}".encode())
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def write_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


class Clock:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def seconds(self) -> float:
        return time.perf_counter() - self.start
