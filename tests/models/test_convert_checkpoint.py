"""Which checkpoints the public ``convert_checkpoint`` takes, and how it refuses
the others.

What it converts, saves and gives back is tested with the families
(``tests/models/test_sedd_loading.py``, ``tests/models/test_elf_loading.py``).
"""

import re
from pathlib import Path
from typing import Any

import pytest

from dlmkit.models import convert_checkpoint
from tests.support.published_checkpoints import CHECKPOINTS

# ``convert_checkpoint`` has no list of its own: the table that the documentation
# is checked against says which checkpoints it reads.
CONVERTED = [r["name"] for r in CHECKPOINTS if r["loaded_with"] == "convert_checkpoint"]
READ_AS_THEY_ARE = [r["name"] for r in CHECKPOINTS if r["name"] not in CONVERTED]


@pytest.mark.parametrize("name", [*READ_AS_THEY_ARE, "", "SEDD"])
def test_another_checkpoint_is_refused_with_how_it_is_read(
    name: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError) as raised:
        convert_checkpoint(name, tmp_path)
    message = str(raised.value)
    assert f"only 'sedd-small' and 'elf-b', got {name!r};" in message
    assert "AutoModel.from_pretrained(" in message
    assert "after import dlmkit.models" in message


def test_the_names_of_the_refusal_are_the_ones_the_table_converts(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError) as raised:
        convert_checkpoint("another", tmp_path)
    named = re.findall(r"'([^']+)'", str(raised.value).split(", got ")[0])
    assert named == CONVERTED == ["sedd-small", "elf-b"]


@pytest.mark.parametrize(
    ("options", "named"),
    [
        ({"encoder": "copy"}, "encoder"),
        ({"local_files_only": True}, "local_files_only"),
        ({"encoder": "copy", "token": None}, "encoder, token"),
    ],
)
def test_sedd_takes_no_options(
    options: dict[str, Any], named: str, tmp_path: Path
) -> None:
    with pytest.raises(TypeError, match=rf"'sedd-small' takes no options; got {named}"):
        convert_checkpoint("sedd-small", tmp_path, **options)


@pytest.mark.parametrize(
    ("name", "weights"),
    [("sedd-small", "pytorch_model.bin"), ("elf-b", "checkpoint_95085")],
)
def test_the_path_is_the_directory_of_the_two_files(
    name: str, weights: str, tmp_path: Path
) -> None:
    """The settings are read from the file beside the weights, so the weights
    alone are not enough."""
    (tmp_path / weights).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="config"):
        convert_checkpoint(name, tmp_path)
    with pytest.raises(NotADirectoryError, match=weights):
        convert_checkpoint(name, tmp_path / weights)
