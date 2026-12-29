"""A comparison of the published BD3-LM checkpoints, read with
``AutoModel.from_pretrained``, with the publishers' own network
(the references in ``tests/models/ports/references``, recorded with
``generate_bd3lm_references.py`` from the publishers' code). The
pre-registered criterion of that comparison is met on every case of the four
checkpoints, which are output-validated (``docs/validation/bd3lm.md``).

Marked ``published_ports`` and configured as ``test_published_ports.py``:
``DLMKIT_PORT_WEIGHTS`` names a directory with one subdirectory per known
BD3-LM checkpoint (``bd3lm-owt-block-size4``, ...) holding the published
repository's files at the revision of the references. Float32 on the CPU
with one intra-op thread.

- ``train``: the two-stream input of ``BlockDiffusionObjective`` (the noised
  sequence followed by the clean one, the block-diffusion structure, the
  positions ``0 .. L - 1`` for both halves), the noised half's logits; for
  the pretrained model of one block, the publishers' call is on the noised
  sequence alone, which the noised half of the two-stream input matches.
- ``sample_*``: the call of ``BlockDiffusionSampler`` on a clean prefix and a
  block (the block-causal structure, positions ``0 .. hi - 1``), every
  position's logits.

What is asserted:

1. Unconditionally: loading, the shapes, and the argmax at every position
   (the first half of the pre-registered criterion).
2. At the coordinates the committed summaries hold (the largest logit of
   every position and 32 sampled coordinates; a subset of the logits, not
   the pre-registered criterion), regression bounds: twice the largest
   difference measured there (``RECORDED_SUBSET``).
3. The pre-registered criterion over the full logits tensors (the argmax at
   every position and a largest absolute difference of at most ``1e-4``),
   only when the publishers' full logits are available locally:
   ``DLMKIT_BD3LM_PUBLISHER_LOGITS`` names a directory with
   ``<checkpoint>.cpu.pt`` as ``generate_bd3lm_references.py --full``
   writes it. The tensors are not distributed; without the variable the test
   is skipped. The largest difference must also stay within twice the
   measured one (``RECORDED_FULL``), and the logits must have the
   publishers' bit patterns (``-0.0`` and ``0.0`` differ), as measured.

The measured differences are 0 in every case (the logits are equal bit for
bit), so both regression bounds are 0. They are 0 because ``BD3LM``
computes its rotary frequencies with the publishers' float32
expression, ``1 / 10000^(2j / d)``; with the library's ``10000^(-2j / d)``
the largest difference over the full tensors was 6.95e-4.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from dlmkit.functional.block import (
    block_causal_structure,
    block_diffusion_structure,
    two_stream_position_ids,
)
from dlmkit.methods import BoundMethod
from dlmkit.objectives import BlockDiffusionObjective
from tests.models.ports.complete_loading import read_complete
from tests.models.ports.test_published_ports import (
    REFERENCES,
    _sha256,
    _weights,
    one_thread,  # noqa: F401 (a fixture)
)
from tests.support.published_checkpoints import method_of

pytestmark = pytest.mark.published_ports

MODELS = (
    "bd3lm-owt-block-size4",
    "bd3lm-owt-block-size8",
    "bd3lm-owt-block-size16",
    "bd3lm-owt-block-size1024-pretrain",
)
CASES = ("train", "sample_short", "sample_long")
CRITERION = 1e-4
FULL_LOGITS_VARIABLE = "DLMKIT_BD3LM_PUBLISHER_LOGITS"
# The largest absolute difference measured with the publishers' rotary
# frequencies, at the committed summaries' coordinates (a subset) and over the
# full tensors, by checkpoint and case: 0 everywhere. The regression bounds
# are twice these.
RECORDED_SUBSET = {name: dict.fromkeys(CASES, 0.0) for name in MODELS}
RECORDED_FULL = {name: dict.fromkeys(CASES, 0.0) for name in MODELS}


def _logits(model: BoundMethod, case: dict[str, Any]) -> torch.Tensor:
    objective = model.objective
    assert isinstance(objective, BlockDiffusionObjective)
    block_size = objective.block_size
    ids = torch.tensor(case["input_ids"])
    zero = torch.zeros(ids.shape[0])
    if case["kind"] == "train":
        clean = torch.tensor(case["clean_ids"])
        length = clean.shape[1]
        noised = ids[:, :length]
        two_stream = torch.cat([noised, clean], dim=1)
        out = model.network(
            input_ids=two_stream,
            attention_mask=block_diffusion_structure(length, block_size),
            position_ids=two_stream_position_ids(length),
            timestep=zero,
        )
        return out.logits[:, :length]
    length = ids.shape[1]
    out = model.network(
        input_ids=ids,
        attention_mask=block_causal_structure(length, min(block_size, length)),
        position_ids=torch.arange(length)[None],
        timestep=zero,
    )
    return out.logits


def _compare(name: str) -> dict[str, tuple[torch.Tensor, dict[str, Any]]]:
    """Each case's logits and summary, after the unconditional checks."""
    weights = _weights(name)
    reference = json.loads((REFERENCES / f"{name}.cpu.json").read_text())
    assert list(reference["inputs"]) == list(CASES)
    network = read_complete(name, weights, dtype=torch.float32)
    model = method_of(name, network).bind(network)
    out = {}
    with torch.no_grad():
        for case, inputs in reference["inputs"].items():
            expected = reference["logits"][case]
            logits = _logits(model, inputs)
            assert list(logits.shape) == expected["shape"], case
            assert logits.argmax(-1).tolist() == expected["argmax"], case
            out[case] = (logits, expected)
    return out


def publisher_logits(directory: Path, name: str) -> dict[str, torch.Tensor]:
    """The publishers' full logits, each the one the committed reference
    describes: the cases, the shape, the dtype and the SHA-256."""
    recorded = json.loads((REFERENCES / f"{name}.cpu.json").read_text())["logits"]
    full = torch.load(directory / f"{name}.cpu.pt", weights_only=True)
    assert set(full) == set(recorded), name
    for case, expected in recorded.items():
        theirs = full[case]
        assert list(theirs.shape) == expected["shape"], case
        assert str(theirs.dtype) == f"torch.{expected['dtype']}", case
        found = _sha256(theirs)
        assert found == expected["sha256"], f"{name} {case}: SHA-256 {found}"
    return full


@pytest.mark.parametrize("name", MODELS)
def test_the_argmax_and_the_recorded_subset_stay_as_recorded(
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    for case, (logits, expected) in _compare(name).items():
        largest = logits.max(-1).values[0]
        differences = [
            abs(float(largest[position]) - value)
            for position, value in enumerate(expected["max_logit"][0])
        ] + [
            abs(float(logits[b, position, token]) - value)
            for b, position, token, value in expected["samples"]
        ]
        bound = 2 * RECORDED_SUBSET[name][case]
        assert max(differences) <= bound, (case, max(differences), bound)


@pytest.mark.parametrize("name", MODELS)
def test_the_preregistered_criterion_over_the_full_tensors(
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    directory = os.environ.get(FULL_LOGITS_VARIABLE, "")
    if not directory:
        pytest.skip(f"{FULL_LOGITS_VARIABLE} is not set (the publishers' logits)")
    full = publisher_logits(Path(directory).expanduser(), name)
    largest = {}
    for case, (logits, _) in _compare(name).items():
        theirs = full[case]
        assert torch.equal(logits.argmax(-1), theirs.argmax(-1)), case
        # Bit for bit, as docs/validation/bd3lm.md states: the bit patterns, so that
        # -0.0 and 0.0 differ.
        assert torch.equal(logits.view(torch.int32), theirs.view(torch.int32)), case
        largest[case] = float((logits - theirs).abs().max())
        bound = 2 * RECORDED_FULL[name][case]
        assert largest[case] <= bound, (case, largest[case], bound)
    missed = {case: value for case, value in largest.items() if value > CRITERION}
    assert not missed, missed
