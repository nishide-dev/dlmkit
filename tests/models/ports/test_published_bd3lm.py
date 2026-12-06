"""The published BD3-LM checkpoints, read with
``DiffusionLanguageModel.from_pretrained``, agree with the publishers' own
network (the references in ``tests/models/ports/references``, recorded with
``generate_bd3lm_references.py`` from the publishers' code).

Marked ``published_ports`` and configured as ``test_published_ports.py``:
``DLMKIT_PORT_WEIGHTS`` names a directory with one subdirectory per known
BD3-LM checkpoint (``bd3lm-owt-block-size4``, ...) holding the published
repository's files at the revision of the references. The tests run in
float32 on the CPU with one intra-op thread.

- ``train``: the two-stream input of ``BlockDiffusionObjective`` (the noised
  sequence followed by the clean one, the block-diffusion structure, the
  positions ``0 .. L - 1`` for both halves), the noised half's logits; for
  the pretrained model of one block, the publishers' call is on the noised
  sequence alone, which the noised half of the two-stream input matches.
- ``sample_*``: the call of ``BlockDiffusionSampler`` on a clean prefix and a
  block (the block-causal structure, positions ``0 .. hi - 1``), every
  position's logits.

The criterion, fixed before the comparison: the argmax is the same at every
position, and the largest absolute difference of the logits at the recorded
coordinates (the largest logit of every position and the sampled
coordinates of ``generate_references.py``) is at most ``1e-4``. The
computations are not expected to agree bit for bit: the publishers'
network computes the two halves' projections in separate calls and attends
through a dense mask built otherwise, and the sampling call takes a slice of
a larger mask, so the matrix products are arranged differently.
"""

import json
from typing import Any

import pytest
import torch

from dlmkit.functional.block import (
    block_causal_structure,
    block_diffusion_structure,
    two_stream_position_ids,
)
from dlmkit.models import DiffusionLanguageModel
from dlmkit.objectives import BlockDiffusionObjective
from tests.models.ports.test_published_ports import (
    REFERENCES,
    _weights,
    one_thread,  # noqa: F401 (a fixture)
)
from tests.support.published import from_directory

pytestmark = pytest.mark.published_ports

MODELS = (
    "bd3lm-owt-block-size4",
    "bd3lm-owt-block-size8",
    "bd3lm-owt-block-size16",
    "bd3lm-owt-block-size1024-pretrain",
)
# The recorded comparison did not meet the criterion for these: the argmax
# agreed at every position, but the largest difference at the recorded
# coordinates exceeded 1e-4 (docs/validation.md gives the values). Strict, so
# that a run that meets the criterion must remove the mark.
FAILED = {
    "bd3lm-owt-block-size4": "train: 1.6e-4 at the recorded coordinates",
    "bd3lm-owt-block-size8": "train: 1.7e-4 at the recorded coordinates",
    "bd3lm-owt-block-size16": "sample_long: 1.2e-4 at the recorded coordinates",
}
# Compared, but not validated: the criterion was not met over the full
# logits tensors (the comparison of every element, made when the references
# were recorded; docs/validation.md), although for the pretrained model it is
# met at the recorded coordinates that this test reads.
COMPARED_NOT_VALIDATED = frozenset(MODELS)
PARAMS = [
    pytest.param(
        name,
        marks=pytest.mark.xfail(
            strict=True, reason=f"criterion not met when recorded: {FAILED[name]}"
        ),
    )
    if name in FAILED
    else name
    for name in MODELS
]
CASES = ("train", "sample_short", "sample_long")
TOLERANCE = 1e-4


def _logits(model: DiffusionLanguageModel, case: dict[str, Any]) -> torch.Tensor:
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


@pytest.mark.parametrize("name", PARAMS)
def test_float32_logits_on_the_cpu_agree_with_the_publishers(
    name: str,
    one_thread: None,  # noqa: F811
) -> None:
    weights = _weights(name)
    reference = json.loads((REFERENCES / f"{name}.cpu.json").read_text())
    assert list(reference["inputs"]) == list(CASES)
    model = from_directory(name, weights, dtype=torch.float32)
    failures = []
    with torch.no_grad():
        for case, inputs in reference["inputs"].items():
            expected = reference["logits"][case]
            logits = _logits(model, inputs)
            assert list(logits.shape) == expected["shape"]
            argmax = logits.argmax(-1).tolist() == expected["argmax"]
            largest = logits.max(-1).values[0]
            differences = [
                abs(float(largest[position]) - value)
                for position, value in enumerate(expected["max_logit"][0])
            ] + [
                abs(float(logits[b, position, token]) - value)
                for b, position, token, value in expected["samples"]
            ]
            if not argmax or max(differences) > TOLERANCE:
                failures.append(
                    f"{case}: argmax equal {argmax}, largest difference at the "
                    f"recorded coordinates {max(differences)}"
                )
    assert not failures, "\n".join(failures)
