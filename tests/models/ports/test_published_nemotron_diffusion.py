"""The Nemotron-Labs-Diffusion port, loaded from the published weights,
reproduces the publishers' network in both attention modes (the references
in ``tests/models/ports/references``, recorded with
``generate_nemotron_diffusion_references.py`` from the publishers' own code).

Marked ``published_ports`` and configured as ``test_published_ports.py``:
``DLMKIT_PORT_WEIGHTS`` names a directory with a subdirectory
``nemotron-labs-diffusion-8b-instruct`` holding the published repository's
files at the revision of the references. The GPU tests run in bfloat16 on
the first visible CUDA device; the CPU tests in float32 with one intra-op
thread.

- ``bidirectional`` cases: the port's network call, compared bitwise (the
  SHA-256 of the whole logits tensor).
- ``causal`` cases: transformers' ``Ministral3ForCausalLM`` read with
  ``load_published_causal_lm``, compared bitwise.
- ``block`` cases: the publishers' block call (a causal pass over the prefix
  fills a cache; the block attends to it and to itself, bidirectionally).
  Computed with transformers' own cache on the port's backbone (the same
  calls with ``is_causal`` set per pass), the block's logits are compared
  bitwise. Computed by the port's network call in one pass with a structured
  mask (causal prefix, block attending to every position), the arithmetic is
  arranged differently, so the comparison is the argmax at every position
  and a bound on the difference at the sampled coordinates
  (``docs/validation.md`` records the observed differences).
"""

import json
from typing import Any

import pytest
import torch
import transformers
from torch import Tensor
from transformers import DynamicCache

from dlmkit.models import load_published
from dlmkit.models.conversion import PORTS, load_published_causal_lm
from tests.models.ports.test_published_ports import (
    REFERENCES,
    _sha256,
    _weights,
    one_thread,  # noqa: F401 (a fixture)
)

pytestmark = pytest.mark.published_ports

NAME = "nemotron-labs-diffusion-8b-instruct"
# The largest difference at the sampled coordinates of the block cases that
# the tests accept, per mode (docs/validation.md records the observed ones).
BLOCK_TOLERANCE = {"gpu": 0.25, "cpu": 1e-3}


def _reference(mode: str) -> dict[str, Any]:
    path = REFERENCES / f"{NAME}.{mode}.json"
    if not path.is_file():
        # Recorded only where the publisher's network could be run
        # (docs/validation.md says which).
        pytest.skip(f"no reference recorded for {NAME} in mode {mode}")
    return json.loads(path.read_text())


def _structured_mask(length: int, prefix: int, device: str) -> Tensor:
    """A causal prefix and a block that attends to every position."""
    allowed = torch.ones(length, length, dtype=torch.bool, device=device).tril()
    allowed[prefix:] = True
    return allowed[None, None]


def _differences(logits: Tensor, expected: dict[str, Any]) -> float:
    return max(
        abs(float(logits[b, position, token]) - value)
        for b, position, token, value in expected["samples"]
    )


def _cached_block(network: Any, ids: Tensor, prefix: int) -> Tensor:
    """The publishers' block call with transformers' cache: the prefix runs
    causally and fills the cache, the block attends to it bidirectionally."""
    cache = DynamicCache(config=network.config)
    network.model(input_ids=ids[:, :prefix], cache=cache, is_causal=True)
    hidden = network.model(
        input_ids=ids[:, prefix:], cache=cache, is_causal=False
    ).last_hidden_state
    return network.lm_head(hidden)


def _compare_block(
    network: Any,
    case: str,
    inputs: dict[str, Any],
    expected: dict[str, Any],
    mode: str,
) -> list[str]:
    failures = []
    device = next(network.parameters()).device
    ids = torch.tensor(inputs["input_ids"], device=device)
    prefix = inputs["prefix"]
    cached = _cached_block(network, ids, prefix)
    if _sha256(cached) != expected["sha256"]:
        failures.append(
            f"{case} (cache): logits differ (largest difference at the sampled "
            f"coordinates: {_differences(cached, expected)})"
        )
    mask = _structured_mask(ids.shape[1], prefix, str(device))
    logits = network(input_ids=ids, attention_mask=mask).logits[:, prefix:]
    assert list(logits.shape) == expected["shape"]
    difference = _differences(logits, expected)
    argmax = logits.argmax(-1).cpu().tolist() == expected["argmax"]
    if not argmax or difference > BLOCK_TOLERANCE[mode]:
        failures.append(
            f"{case} (structured mask): argmax equal: {argmax}, largest "
            f"difference at the sampled coordinates: {difference}"
        )
    return failures


def _compare_port(
    reference: dict[str, Any], mode: str, device: str, dtype: Any
) -> None:
    model = load_published(NAME, _weights(NAME), dtype=dtype).to(device)
    network = model.network
    failures = []
    try:
        with torch.no_grad():
            for case, inputs in reference["inputs"].items():
                expected = reference["logits"][case]
                ids = torch.tensor(inputs["input_ids"], device=device)
                if inputs["attention"] == "bidirectional":
                    logits = network(input_ids=ids).logits
                    if _sha256(logits) != expected["sha256"]:
                        failures.append(
                            f"{case}: logits differ (largest difference at the "
                            f"sampled coordinates: {_differences(logits, expected)})"
                        )
                elif inputs["attention"] == "block":
                    failures += _compare_block(network, case, inputs, expected, mode)
                    continue
                else:
                    continue
                assert list(logits.shape) == expected["shape"]
    finally:
        del model, network
        if device == "cuda":
            torch.cuda.empty_cache()
    assert not failures, "\n".join(failures)


def _compare_causal(reference: dict[str, Any], device: str, dtype: Any) -> None:
    model = load_published_causal_lm(NAME, _weights(NAME), dtype=dtype).to(device)
    failures = []
    try:
        with torch.no_grad():
            for case, inputs in reference["inputs"].items():
                if inputs["attention"] != "causal":
                    continue
                expected = reference["logits"][case]
                ids = torch.tensor(inputs["input_ids"], device=device)
                logits = model(input_ids=ids).logits
                assert list(logits.shape) == expected["shape"]
                if _sha256(logits) != expected["sha256"]:
                    failures.append(
                        f"{case}: logits differ (largest difference at the "
                        f"sampled coordinates: {_differences(logits, expected)})"
                    )
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    assert not failures, "\n".join(failures)


def _needs_gpu() -> None:
    _weights(NAME)
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


def test_bf16_diffusion_mode_on_the_gpu_matches_the_publishers() -> None:
    _needs_gpu()
    _compare_port(_reference("gpu"), "gpu", "cuda", torch.bfloat16)


def test_bf16_autoregressive_mode_on_the_gpu_matches_the_publishers() -> None:
    _needs_gpu()
    _compare_causal(_reference("gpu"), "cuda", torch.bfloat16)


def test_float32_diffusion_mode_on_the_cpu_matches_the_publishers(
    one_thread: None,  # noqa: F811
) -> None:
    _weights(NAME)
    _compare_port(_reference("cpu"), "cpu", "cpu", torch.float32)


def test_float32_autoregressive_mode_on_the_cpu_matches_the_publishers(
    one_thread: None,  # noqa: F811
) -> None:
    _weights(NAME)
    _compare_causal(_reference("cpu"), "cpu", torch.float32)


def test_the_tokenizer_class_and_chat_template_give_the_publishers_ids() -> None:
    weights = _weights(NAME)
    reference = _reference("cpu")
    tokenizer_class = getattr(transformers, PORTS[NAME].tokenizer_class)
    tokenizer = tokenizer_class.from_pretrained(weights)
    for messages, expected in zip(
        reference["chat"]["messages"], reference["chat"]["input_ids"], strict=True
    ):
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        assert tokenizer(text, add_special_tokens=False)["input_ids"] == expected
    mask = (
        PORTS[NAME]
        .network_config(json.loads((weights / "config.json").read_text()))
        .mask_token_id
    )
    assert tokenizer.convert_ids_to_tokens(mask) == "<SPECIAL_100>"
