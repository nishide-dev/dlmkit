"""The published formats: their registration and recognition from
``config.json``."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from torch import Tensor

from dlmkit.models import KnownCheckpoint, PublishedFormat
from dlmkit.models import _published as published
from dlmkit.models.dream import published as dream_published
from tests.models.ports import test_nemotron_diffusion as nemotron_case
from tests.models.ports import test_ports as port_case


def _write(directory: Path, family: str) -> tuple[dict[str, Tensor], Any]:
    if family == "nemotron_diffusion":
        return nemotron_case._write_published(directory)
    return port_case._write_published(directory, family)


def test_importing_the_models_does_not_import_the_published_formats() -> None:
    code = (
        "import sys, dlmkit.models\n"
        "print([m for m in sys.modules if m.endswith('.published')])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"


def test_the_listed_formats_are_the_ported_families() -> None:
    formats = published.published_formats()
    assert [fmt.name for fmt in formats] == ["llada", "dream", "nemotron_diffusion"]
    assert all(isinstance(fmt, PublishedFormat) for fmt in formats)
    names = [c.name for fmt in formats for c in fmt.checkpoints]
    assert len(names) == len(set(names)) == 14
    assert dream_published.FORMAT.default_preset == "dream"
    assert {c.name: c.preset for c in dream_published.FORMAT.checkpoints} == {
        "dream-v0-base-7b": "dream",
        "dream-v0-instruct-7b": "dream",
        "diffucoder-7b-base": "diffucoder",
        "diffucoder-7b-instruct": "diffucoder",
        "diffucoder-7b-cpgrpo": "diffucoder",
    }


def test_a_known_checkpoint_must_name_a_preset_of_its_format() -> None:
    with pytest.raises(ValueError, match="does not have"):
        replace(
            dream_published.FORMAT,
            checkpoints=(KnownCheckpoint("x", "org/x", "0" * 40, "other"),),
        )


def test_two_formats_may_not_share_a_name_or_a_preset() -> None:
    llada, dream_format, _ = published.published_formats()
    with pytest.raises(ValueError, match="preset 'dream'"):
        published._check_unique((dream_format, replace(dream_format, name="copy")))
    with pytest.raises(ValueError, match="format 'llada'"):
        published._check_unique((llada, replace(dream_format, name="llada")))


@pytest.mark.parametrize("family", ["llada", "dream", "nemotron_diffusion"])
def test_each_family_is_recognised_from_its_config(tmp_path: Path, family: str) -> None:
    _write(tmp_path, family)
    raw = json.loads((tmp_path / "config.json").read_text())
    matched = [fmt.name for fmt in published.published_formats() if fmt.matches(raw)]
    assert matched == [family]
    assert not any(
        fmt.matches({**raw, "architectures": ["Other"]})
        for fmt in published.published_formats()
    )
