"""The outputs of MDLM's network under the publisher's names, at small sizes
with seeded random weights, on the CPU.

The logits, the cached keys and values and the gradients must equal, bit for
bit, those of ``DDiTModel`` with the same weights in the same process. The
outputs that the earlier implementation recorded for the small DDiT cases of
``tests/golden`` are compared by their own rule (bit for bit under the
recorded torch release, within a tolerance under another).
"""

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.models import DDiTModel
from dlmkit.models.ddit.configuration_published_ddit import MDLMConfig
from dlmkit.models.ddit.modeling_published_ddit import MDLM
from tests.golden import golden
from tests.support.bits import assert_same_bits, same_bits
from tests.support.ddit_layouts import checks, files
from tests.support.ddit_layouts.trial_modeling import (
    TrialPrefixedDDiT,
    TrialPrefixedDDiTConfig,
)
from tests.support.golden_methods import golden_method


def _pair(directory: Path, dtype: torch.dtype) -> tuple[MDLM, DDiTModel]:
    """The publisher-named model and today's network, each read from a file."""
    _, network = files.write(directory / "published", "mdlm")
    network.save_pretrained(directory / "today")
    return (
        MDLM.from_pretrained(directory / "published", dtype=dtype),
        DDiTModel.from_pretrained(directory / "today", dtype=dtype),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_the_calls_give_todays_logits(tmp_path: Path, dtype: torch.dtype) -> None:
    """Plain, padded, structured, and with position ids."""
    model, today = _pair(tmp_path, dtype)
    assert {p.dtype for p in model.parameters()} == {dtype}
    checks.assert_same_predictions(model, today, files.VOCAB, time_conditioning=False)


def test_autocast_gives_todays_logits(tmp_path: Path) -> None:
    model, today = _pair(tmp_path, torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        checks.assert_same_predictions(
            model, today, files.VOCAB, time_conditioning=False
        )


def test_the_time_is_accepted_and_not_read(tmp_path: Path) -> None:
    model, today = _pair(tmp_path, torch.float32)
    tokens = next(iter(checks.inputs(files.VOCAB, time_conditioning=False)))[
        "input_ids"
    ]
    batch, length = tokens.shape
    with torch.no_grad():
        expected = today(tokens).logits
        for time in (None, torch.rand(batch), torch.rand(batch, length)):
            assert_same_bits(model(tokens, time).logits, expected, "logits")


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_calls_after_a_cached_prefix_give_todays_logits_and_cache(
    tmp_path: Path, dtype: torch.dtype, masked: bool
) -> None:
    models = _pair(tmp_path, dtype)
    tokens = next(iter(checks.inputs(files.VOCAB, time_conditioning=False)))[
        "input_ids"
    ]
    mask = torch.ones(tokens.shape, dtype=torch.bool)
    mask[1, :2] = False
    outputs: list[list[Tensor]] = []
    for model in models:
        cache, found = DynamicCache(), []
        with torch.no_grad():
            for start, end in ((0, 5), (5, 8), (8, 12)):
                options: dict[str, Any] = (
                    {"attention_mask": mask[:, :end]} if masked else {}
                )
                part = tokens[:, start:end]
                found.append(model(part, cache=cache, **options).logits)
        assert cache.get_seq_length() == tokens.shape[1]
        for layer in cache.layers:
            assert isinstance(layer, DynamicLayer)
            assert layer.keys is not None and layer.values is not None
            found += [layer.keys, layer.values]
        outputs.append(found)
    for index, (actual, expected) in enumerate(zip(*outputs, strict=True)):
        assert_same_bits(actual, expected, f"output {index}")


def test_the_gradients_are_todays(tmp_path: Path) -> None:
    model, today = _pair(tmp_path, torch.float32)
    call = next(iter(checks.inputs(files.VOCAB, time_conditioning=False)))
    gradients = []
    for network in (model, today):
        network(**call).logits.square().mean().backward()
        gradients.append(
            {n: p.grad for n, p in network.named_parameters() if p.grad is not None}
        )
    assert set(gradients[0]) == {name for name, _ in model.named_parameters()}
    checks.assert_same_tensors(
        gradients[0],
        {files.published_name(name): value for name, value in gradients[1].items()},
    )


def test_dropout_in_training_draws_as_today(tmp_path: Path) -> None:
    model, today = _pair(tmp_path, torch.float32)
    call = next(iter(checks.inputs(files.VOCAB, time_conditioning=False)))
    logits = []
    for network in (model.train(), today.train()):
        torch.manual_seed(5)
        logits.append(network(**call).logits.detach())
    assert_same_bits(logits[0], logits[1], "logits")
    with torch.no_grad():
        assert not same_bits(model.eval()(**call).logits, logits[0])


# --- the recorded outputs of the earlier implementation -----------------------------

GOLDEN: dict[str, type[nn.Module]] = {
    "mdlm_ddit": MDLM,
    # The same body with time conditioning, which MDLM's class refuses.
    "mdlm_ddit_time": TrialPrefixedDDiT,
}


@pytest.mark.parametrize("key", ["a", "b", "c"])
@pytest.mark.parametrize("name", list(GOLDEN))
def test_the_golden_network_outputs(golden_case, name: str, key: str) -> None:
    case = golden_case(name)
    today = golden_method(case).network
    assert isinstance(today, DDiTModel)
    config = today.config
    sizes: dict[str, Any] = {
        "vocab_size": config.vocab_size,
        "hidden_dim": config.hidden_size,
        "n_blocks": config.num_layers,
        "n_heads": config.num_heads,
        "cond_dim": config.cond_dim,
        "dropout": config.dropout,
        "time_conditioning": config.time_conditioning,
    }
    model = (
        MDLM(MDLMConfig(**sizes))
        if GOLDEN[name] is MDLM
        else TrialPrefixedDDiT(TrialPrefixedDDiTConfig(**sizes))
    ).eval()
    missing, unexpected = model.load_state_dict(
        {files.published_name(n): value for n, value in today.state_dict().items()},
        strict=False,
    )
    assert missing == ["backbone.rotary_emb.inv_freq"] and not unexpected
    prefix = f"predict/{key}"
    state = case.with_prefix(f"{prefix}/state")
    with torch.no_grad():
        logits = model(
            state["x"],
            case.tensor(f"{prefix}/denoiser/input/t"),
            state.get("attention_mask"),
        ).logits
    golden.assert_matches(
        logits, case.tensor(f"{prefix}/denoiser/output"), what="network output"
    )


# --- the calls that are refused ----------------------------------------------------


def test_the_inputs_of_the_call_are_checked() -> None:
    model = MDLM(MDLMConfig(**files.SIZES))
    tokens = torch.zeros(2, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="needs input_ids"):
        model()
    with pytest.raises(ValueError, match="reads tokens"):
        model(tokens, latents=torch.zeros(2, 4, files.WIDTH))
    with pytest.raises(ValueError, match="attention_mask has the shape"):
        model(tokens, attention_mask=torch.ones(2, 1, 4, 5))
    with pytest.raises(ValueError, match="position_ids has the shape"):
        model(tokens, position_ids=torch.arange(5)[None])
    with pytest.raises(TypeError, match="self_condition"):
        model(tokens, self_condition=torch.zeros(2, 4, files.WIDTH))
