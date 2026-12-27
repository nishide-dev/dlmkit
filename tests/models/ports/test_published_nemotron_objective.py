"""Block diffusion with a causal clean stream and the autoregressive term on
the published Nemotron-Labs-Diffusion 8B Instruct weights.

Marked ``published_ports`` and configured as ``test_published_ports.py``:
``DLMKIT_PORT_WEIGHTS`` names a directory with a subdirectory
``nemotron-labs-diffusion-8b-instruct`` holding the published files. The
device is the first visible CUDA device, or the CPU when none is visible
(``CUDA_VISIBLE_DEVICES=""``).

- float32 (CPU or GPU, TF32 off; forward only): the objective's one pass over
  the noisy and the clean sequence is compared with a separate causal call on
  the clean sequence. The two reach the attention by different paths (the
  two-stream structure as an additive bias; the causal structure as
  transformers' causal call without a mask), so the logits are compared
  within a bound, not bitwise.
- bfloat16 (GPU only; one forward and backward): the loss and every gradient
  are finite and no warning is raised. The difference from the float32 loss
  of the same draws is printed, not asserted: no bound for bfloat16 has been
  measured.
"""

import gc
import math
import warnings
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.methods import BoundMethod, nemotron_diffusion_method
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.types import DiffusionState, Prediction
from tests.models.ports.complete_loading import read_complete
from tests.models.ports.test_published_nemotron_diffusion import (
    CPU_STRUCTURED_TOLERANCE,
    NAME,
    _reference,
)
from tests.models.ports.test_published_ports import _weights

pytestmark = pytest.mark.published_ports

BLOCK = 4
SEED = 2
# The largest absolute difference allowed between the clean half's logits and
# the separate causal call's. It is the bound of the one-pass structured mask
# against the publisher's two-call block form on the same weights in float32
# (about 200 times the difference measured there,
# test_published_nemotron_diffusion.py): a similar pair of attention paths
# (an additive bias against transformers' own masking), not this pair.
LOGIT_TOLERANCE = CPU_STRUCTURED_TOLERANCE
# The bound on the autoregressive term, derived from the logit bound: the
# cross-entropy at a position is logsumexp(z) - z[target], and each of the two
# parts moves by at most max|z - z'| when the logits move, so the per-position
# difference, and its mean, is at most twice the largest logit difference.
AR_TOLERANCE = 2 * LOGIT_TOLERANCE


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def no_tf32() -> Iterator[None]:
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved[0]
        torch.backends.cudnn.allow_tf32 = saved[1]


def _ids(device: torch.device) -> Tensor:
    """The two recorded chat prompts (the publisher's template applied to two
    questions), cut to a common length that is a multiple of the block."""
    rows = _reference("cpu")["chat"]["input_ids"]
    length = min(len(row) for row in rows) // BLOCK * BLOCK
    return torch.tensor([row[:length] for row in rows], device=device)


def _model(dtype: torch.dtype, device: torch.device) -> BoundMethod:
    network = read_complete(NAME, _weights(NAME), dtype=dtype)
    method = nemotron_diffusion_method(
        objective=BlockDiffusionObjective(
            BLOCK, clean_stream="causal", ar_weight=1.0, diffusion_weight=1.0
        )
    )
    return method.bind(network).to(device).eval()


def _recording(monkeypatch: pytest.MonkeyPatch, model: BoundMethod) -> list[Prediction]:
    seen: list[Prediction] = []
    predict = model.predict

    def recording(state: DiffusionState, **kwargs: Any) -> Prediction:
        prediction = predict(state, **kwargs)
        seen.append(prediction)
        return prediction

    monkeypatch.setattr(model, "predict", recording)
    return seen


def _causal_logits(model: BoundMethod, ids: Tensor) -> Tensor:
    length = ids.shape[1]
    structure = torch.ones(length, length, dtype=torch.bool, device=ids.device)
    state = DiffusionState(
        x=ids,
        t=torch.zeros(ids.shape[0], device=ids.device),
        attention_structure=structure.tril()[None, None],
        position_ids=torch.arange(length, device=ids.device)[None],
    )
    logits = model.predict(state).logits
    assert logits is not None
    return logits


def _free(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def test_float32_the_clean_half_and_the_ar_term_are_the_causal_calls(
    no_tf32: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _device()
    model = _model(torch.float32, device)
    ids = _ids(device)
    length = ids.shape[1]
    seen = _recording(monkeypatch, model)
    with torch.no_grad():
        out = model(input_ids=ids, generator=torch.Generator(device).manual_seed(SEED))
        assert len(seen) == 1
        clean = seen[0].logits
        assert clean is not None
        clean = clean[:, length:]
        alone = _causal_logits(model, ids)
    difference = (clean - alone).abs().max().item()
    ar = torch.nn.functional.cross_entropy(
        alone[:, :-1].float().transpose(1, 2), ids[:, 1:]
    ).item()
    ar_difference = abs(out.metrics["ar_loss"].item() - ar)
    print(
        f"\n{device.type} float32: largest logit difference {difference:.3e} "
        f"(bound {LOGIT_TOLERANCE}), ar_loss {out.metrics['ar_loss'].item():.9g} "
        f"against {ar:.9g}, difference {ar_difference:.3e} (bound {AR_TOLERANCE}), "
        f"loss {out.loss.item():.9g}"
    )
    assert torch.equal(clean.argmax(-1), alone.argmax(-1))
    assert difference <= LOGIT_TOLERANCE
    assert ar_difference <= AR_TOLERANCE
    assert math.isfinite(out.loss.item())


def test_bfloat16_one_step_on_the_gpu_is_finite(no_tf32: None) -> None:
    _weights(NAME)
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    device = _device()
    ids = _ids(device)
    model = _model(torch.bfloat16, device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = model(input_ids=ids, generator=torch.Generator(device).manual_seed(SEED))
        out.loss.backward()
    assert [str(warning.message) for warning in caught] == []
    assert math.isfinite(out.loss.item())
    gradients = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
    assert gradients
    for name, gradient in gradients:
        assert gradient is not None, name
        assert bool(torch.isfinite(gradient).all()), name
    bf16 = (out.loss.item(), out.metrics["ar_loss"].item())
    del model, out, gradients
    _free(device)
    # The same draws in float32 (forward only), for the size of the difference.
    model = _model(torch.float32, device)
    with torch.no_grad():
        out = model(input_ids=ids, generator=torch.Generator(device).manual_seed(SEED))
    f32 = (out.loss.item(), out.metrics["ar_loss"].item())
    print(
        f"\ncuda bfloat16 against float32: loss {bf16[0]:.6g} / {f32[0]:.6g} "
        f"(difference {abs(bf16[0] - f32[0]):.3e}), ar_loss {bf16[1]:.6g} / "
        f"{f32[1]:.6g} (difference {abs(bf16[1] - f32[1]):.3e})"
    )
    del model, out
    _free(device)
