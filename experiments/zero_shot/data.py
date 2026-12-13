"""The texts of each dataset of the zero-shot suite, read from the one file
of its split at the commit pinned in config.json.

The file is downloaded with ``huggingface_hub`` (into its cache, outside the
repository), its SHA-256 and its number of rows are checked against
config.json, and the column is read (Parquet with ``pyarrow``, from the
extra ``datasets``; JSON lines with the standard library).

PTB is read only when ``enable_ptb`` is given: the dataset card describes it
as LDC material offered for research purposes only, and whoever enables it is
responsible for being entitled to use it (``docs/licensing.md``).
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _hub_fetch(repository: str, filename: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(repository, filename, repo_type="dataset", revision=revision)
    )


def read_texts(path: Path, file_format: str, column: str) -> list[str]:
    """The column of a Parquet or JSON-lines file, in its order."""
    if file_format == "parquet":
        import pyarrow.parquet as parquet

        return parquet.read_table(path, columns=[column]).column(column).to_pylist()
    if file_format == "jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line)[column] for line in handle if line.strip()]
    raise ValueError(f"unknown format {file_format!r}")


def load_texts(
    name: str,
    *,
    enable_ptb: bool = False,
    fetch: Callable[[str, str, str], Path] | None = None,
) -> list[str]:
    """The texts of the dataset's split, in its order.

    ``fetch(repository, filename, revision)`` returns the local path of the
    file; the default downloads it from the Hub.

    Raises:
        ValueError: If the dataset is not one of config.json's, or the file's
            SHA-256 or number of rows is not the pinned one.
        PermissionError: For PTB without ``enable_ptb``, before anything is
            read.
    """
    datasets = CONFIG["datasets"]
    if name not in datasets:
        raise ValueError(f"unknown dataset {name!r}; expected one of {list(datasets)}")
    spec = datasets[name]
    if spec["opt_in"] and not enable_ptb:
        raise PermissionError(
            f"{name} is read only when enabled explicitly (enable_ptb=True): "
            f"{spec['opt_in_note']}"
        )
    path = (fetch or _hub_fetch)(spec["repository"], spec["file"], spec["revision"])
    digest = _sha256_file(path)
    if digest != spec["file_sha256"]:
        raise ValueError(
            f"{name}: the file's SHA-256 is {digest}, not {spec['file_sha256']}"
        )
    texts = read_texts(path, spec["format"], spec["column"])
    if len(texts) != spec["rows"]:
        raise ValueError(f"{name}: {len(texts)} rows, not {spec['rows']}")
    return texts
