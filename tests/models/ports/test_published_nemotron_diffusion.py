"""``NemotronLabsDiffusionModel``, loaded from the published weights,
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
- ``causal`` cases: the port's network call with a causal attention
  structure (the publisher's autoregressive mode), compared bitwise.
- ``block`` cases: the publishers' block call (a causal pass over the prefix
  fills a cache; the block attends to it and to itself, bidirectionally).
  Computed with transformers' own cache on the port's backbone (the same
  calls with ``is_causal`` set per pass), the block's logits are compared
  bitwise. Computed by the port's network call in one pass with a structured
  mask (causal prefix, block attending to every position), the arithmetic is
  arranged differently: in float32 on the CPU the comparison is the argmax
  at every position and a bound on the difference at the sampled
  coordinates; in bfloat16 on a GPU no bound has been measured, and that
  comparison is skipped as unverified.

The CPU reference is part of the repository and must exist; the GPU one is
not recorded yet, and the GPU tests skip without it.
"""

import json
from typing import Any

import pytest
import torch
from torch import Tensor
from transformers import AutoConfig, DynamicCache, PreTrainedTokenizerFast

from tests.models.ports.complete_loading import read_complete
from tests.models.ports.test_published_ports import (
    REFERENCES,
    _sha256,
    _weights,
    one_thread,  # noqa: F401 (a fixture)
)

pytestmark = pytest.mark.published_ports

NAME = "nemotron-labs-diffusion-8b-instruct"
# The largest difference at the sampled coordinates that the block cases
# computed in one pass with a structured mask may show in float32 on the CPU,
# about 200 times the observed one (docs/validation/published-ports.md). No
# bound is set for bfloat16 on a GPU, where none has been measured.
CPU_STRUCTURED_TOLERANCE = 1e-3


def _reference(mode: str) -> dict[str, Any]:
    path = REFERENCES / f"{NAME}.{mode}.json"
    if mode == "gpu" and not path.is_file():
        # Not recorded yet (docs/validation/published-ports.md); the CPU
        # reference must exist.
        pytest.skip(f"no GPU reference recorded for {NAME}")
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
    network.encoder(input_ids=ids[:, :prefix], cache=cache, is_causal=True)
    hidden = network.encoder(
        input_ids=ids[:, prefix:], cache=cache, is_causal=False
    ).last_hidden_state
    return network.diffusion_head(hidden)


def _compare_cached_block(
    network: Any, case: str, inputs: dict[str, Any], expected: dict[str, Any]
) -> list[str]:
    device = next(network.parameters()).device
    ids = torch.tensor(inputs["input_ids"], device=device)
    cached = _cached_block(network, ids, inputs["prefix"])
    if _sha256(cached) == expected["sha256"]:
        return []
    return [
        f"{case} (cache): logits differ (largest difference at the sampled "
        f"coordinates: {_differences(cached, expected)})"
    ]


def _compare_port(
    reference: dict[str, Any], mode: str, device: str, dtype: Any
) -> None:
    network = read_complete(NAME, _weights(NAME), dtype=dtype).to(device)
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
                        # At once, for the log of a run that is interrupted later.
                        print("mismatch:", failures[-1], flush=True)
                elif inputs["attention"] == "block":
                    found = _compare_cached_block(network, case, inputs, expected)
                    if found:
                        print("mismatch:", *found, flush=True)
                    failures += found
                    continue
                else:
                    continue
                assert list(logits.shape) == expected["shape"]
    finally:
        del network
        if device == "cuda":
            torch.cuda.empty_cache()
    assert not failures, "\n".join(failures)


def _compare_causal(reference: dict[str, Any], device: str, dtype: Any) -> None:
    """The autoregressive mode: the port's network under a causal attention
    structure, as the publisher switches the attention of its one model."""
    network = read_complete(NAME, _weights(NAME), dtype=dtype).to(device)
    failures = []
    try:
        with torch.no_grad():
            for case, inputs in reference["inputs"].items():
                if inputs["attention"] != "causal":
                    continue
                expected = reference["logits"][case]
                ids = torch.tensor(inputs["input_ids"], device=device)
                length = ids.shape[1]
                causal = torch.ones(
                    length, length, dtype=torch.bool, device=device
                ).tril()
                logits = network(
                    input_ids=ids, attention_mask=causal[None, None]
                ).logits
                assert list(logits.shape) == expected["shape"]
                if _sha256(logits) != expected["sha256"]:
                    failures.append(
                        f"{case}: logits differ (largest difference at the "
                        f"sampled coordinates: {_differences(logits, expected)})"
                    )
                    # At once, for the log of a run that is interrupted later.
                    print("mismatch:", failures[-1], flush=True)
    finally:
        del network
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


def test_float32_structured_mask_blocks_on_the_cpu_are_close_to_the_publishers(
    one_thread: None,  # noqa: F811
) -> None:
    weights = _weights(NAME)
    reference = _reference("cpu")
    network = read_complete(NAME, weights, dtype=torch.float32)
    failures = []
    with torch.no_grad():
        for case, inputs in reference["inputs"].items():
            if inputs["attention"] != "block":
                continue
            expected = reference["logits"][case]
            ids = torch.tensor(inputs["input_ids"])
            prefix = inputs["prefix"]
            mask = _structured_mask(ids.shape[1], prefix, "cpu")
            logits = network(input_ids=ids, attention_mask=mask).logits
            logits = logits[:, prefix:]
            assert list(logits.shape) == expected["shape"]
            difference = _differences(logits, expected)
            argmax = logits.argmax(-1).tolist() == expected["argmax"]
            if not argmax or difference > CPU_STRUCTURED_TOLERANCE:
                failures.append(
                    f"{case}: argmax equal: {argmax}, largest difference at "
                    f"the sampled coordinates: {difference}"
                )
                # At once, for the log of a run that is interrupted later.
                print("mismatch:", failures[-1], flush=True)
    assert not failures, "\n".join(failures)


def test_bf16_structured_mask_blocks_on_the_gpu() -> None:
    pytest.skip(
        "unverified: no bound on the bfloat16 difference between the one-pass "
        "structured mask and the publisher's cached block call has been measured"
    )


def test_float32_autoregressive_mode_on_the_cpu_matches_the_publishers(
    one_thread: None,  # noqa: F811
) -> None:
    _weights(NAME)
    _compare_causal(_reference("cpu"), "cpu", torch.float32)


def test_the_tokenizer_class_and_chat_template_give_the_publishers_ids() -> None:
    weights = _weights(NAME)
    reference = _reference("cpu")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(weights)
    for messages, expected in zip(
        reference["chat"]["messages"], reference["chat"]["input_ids"], strict=True
    ):
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        assert tokenizer(text, add_special_tokens=False)["input_ids"] == expected
    mask = AutoConfig.from_pretrained(weights).mask_token_id
    assert tokenizer.convert_ids_to_tokens(mask) == "<SPECIAL_100>"
