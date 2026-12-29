"""The ports, loaded from the published weights, reproduce the publishers'
networks (the references in ``tests/models/ports/references``, recorded with
``generate_references.py`` from the publishers' own code).

Marked ``published_ports``: these tests need the published weights, which
are not distributed; ``DLMKIT_PORT_WEIGHTS`` names a directory with one
subdirectory per model of ``MODELS``, named as the known checkpoint
(``llada-8b-instruct``, ...), each holding the published repository's files
at the revision of the references, which are read with
the entry that its row of the table of checkpoints names. Without it the tests
are skipped; with it set, a missing model directory fails. The GPU tests run
in bfloat16 on the first visible CUDA device (select one with
``CUDA_VISIBLE_DEVICES``) and are skipped without one; the CPU tests run in
float32 with one intra-op thread.

The comparison is bitwise (the SHA-256 of the whole logits tensor). It holds
in the environment the references were recorded in (the torch release of
the lock file, the GPU named in the reference file, transformers' and torch's
default numerical settings); ``docs/validation/published-ports.md``
summarises the runs.
"""

import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import transformers
from torch import Tensor
from transformers import AutoConfig

from tests.models.ports.complete_loading import read_complete

pytestmark = pytest.mark.published_ports

WEIGHTS_VARIABLE = "DLMKIT_PORT_WEIGHTS"
REFERENCES = Path(__file__).parent / "references"
GPU_CASES = ("s16", "m16", "m128", "m512b2", "pad", "chat", "chatpad")
CPU_CASES = ("s16", "m16", "pad")
MODELS = (
    "llada-8b-base",
    "llada-8b-instruct",
    "llada-1.5",
    "dream-v0-base-7b",
    "dream-v0-instruct-7b",
    "diffucoder-7b-cpgrpo",
)
# The class that each family's published tokenizer loads with, by the first
# part of the checkpoint's name.
TOKENIZER_CLASSES = {
    "llada": "PreTrainedTokenizerFast",
    "dream": "Qwen2Tokenizer",
    "diffucoder": "Qwen2Tokenizer",
}


def _weights(name: str) -> Path:
    directory = os.environ.get(WEIGHTS_VARIABLE, "")
    if not directory:
        pytest.skip(f"{WEIGHTS_VARIABLE} is not set (the published weights)")
    path = Path(directory).expanduser() / name
    if not (path / "config.json").is_file():
        # Configured but incomplete: a failure, not a run without comparisons.
        pytest.fail(f"{name}/config.json is not in {WEIGHTS_VARIABLE} ({directory})")
    return path


def _reference(name: str, mode: str) -> dict[str, Any]:
    return json.loads((REFERENCES / f"{name}.{mode}.json").read_text())


def _sha256(tensor: Tensor) -> str:
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _compare(network: Any, reference: dict[str, Any], device: str) -> None:
    # The references are the publishers' raw outputs; Dream's class shifts its
    # own to their positions, which is checked against the raw ones.
    shift = getattr(network.config, "shift_logits", None)
    # The recorded cases, so that a reference without them fails rather than
    # passing without a comparison.
    expected_cases = GPU_CASES if device == "cuda" else CPU_CASES
    assert list(reference["inputs"]) == list(expected_cases)
    assert list(reference["logits"]) == list(expected_cases)
    failures = []
    with torch.no_grad():
        for case, inputs in reference["inputs"].items():
            ids = torch.tensor(inputs["input_ids"], device=device)
            valid = inputs["attention_mask"]
            valid = None if valid is None else torch.tensor(valid, device=device)
            if shift is not None:
                network.config.shift_logits = False
            try:
                logits = network(input_ids=ids, attention_mask=valid).logits
            finally:
                if shift is not None:
                    network.config.shift_logits = shift
            if shift:
                # Shifted by one, but for each row's first valid position,
                # which keeps its own output.
                shifted = network(input_ids=ids, attention_mask=valid).logits
                rows = (
                    torch.ones_like(ids, dtype=torch.bool) if valid is None else valid
                )
                for row in range(ids.shape[0]):
                    first = int(rows[row].int().argmax())
                    assert torch.equal(shifted[row, first], logits[row, first])
                    assert torch.equal(shifted[row, first + 1 :], logits[row, first:-1])
            expected = reference["logits"][case]
            assert list(logits.shape) == expected["shape"]
            assert str(logits.dtype).removeprefix("torch.") == expected["dtype"]
            if _sha256(logits) == expected["sha256"]:
                continue
            argmax = logits.argmax(-1).cpu().tolist() == expected["argmax"]
            differences = [
                abs(float(logits[b, position, token]) - value)
                for b, position, token, value in expected["samples"]
            ]
            failures.append(
                f"{case}: logits differ (argmax equal: {argmax}, largest "
                f"difference at the sampled coordinates: {max(differences)})"
            )
            # At once, for the log of a run that is interrupted later.
            print("mismatch:", failures[-1], flush=True)
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("name", MODELS)
def test_bf16_logits_on_the_gpu_match_the_publishers(name: str) -> None:
    weights = _weights(name)
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    reference = _reference(name, "gpu")
    model = read_complete(name, weights, dtype=torch.bfloat16).to("cuda")
    try:
        _compare(model, reference, "cuda")
    finally:
        del model
        torch.cuda.empty_cache()


@pytest.mark.parametrize("name", MODELS)
def test_float32_logits_on_the_cpu_match_the_publishers(
    name: str, one_thread: None
) -> None:
    weights = _weights(name)
    reference = _reference(name, "cpu")
    model = read_complete(name, weights, dtype=torch.float32)
    _compare(model, reference, "cpu")


@pytest.mark.parametrize("name", MODELS)
def test_the_tokenizer_class_and_chat_template_give_the_publishers_ids(
    name: str,
) -> None:
    weights = _weights(name)
    reference = _reference(name, "gpu")
    tokenizer_class = getattr(transformers, TOKENIZER_CLASSES[name.split("-")[0]])
    tokenizer = tokenizer_class.from_pretrained(weights)
    for messages, expected in zip(
        reference["chat"]["messages"], reference["chat"]["input_ids"], strict=True
    ):
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        assert tokenizer(text, add_special_tokens=False)["input_ids"] == expected
    if not name.startswith("llada"):
        assert tokenizer.mask_token == "<|mask|>"
        assert (
            tokenizer.mask_token_id == AutoConfig.from_pretrained(weights).mask_token_id
        )
