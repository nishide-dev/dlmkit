"""PEFT on transformers' ``DiffusionGemmaForBlockDiffusion``, for inference
through DLMKit's private ``DiffusionGemmaWrapper``, at a tiny size with random
weights on the CPU (float32, SDPA attention, eager experts, one thread).

- A ``PeftModel`` around the upstream object is refused by the wrapper's
  constructor; bound without the wrapper, it is refused by ``predict`` and by
  the sampler before the model runs.
- Target modules named ``q_proj`` alone also match the vision tower's
  attention, whose layers PEFT does not adapt: it raises. ``TEXT_TARGETS``
  names the text encoder's and the decoder's layers only.
- PEFT injects the adapters into the model it is given, so the wrapper is
  built on ``get_base_model()``, the upstream object itself. Its predictions
  are then those of transformers' own generation calls on the adapted object,
  bit for bit, and differ from the predictions without the adapters; with the
  adapters disabled they are the latter's bits.

The adapters here hold seeded random values: nothing is trained, and the
method's objective refuses the loss.
"""

from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import Linear as LoraLinear
from torch import Tensor
from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.presets import diffusion_gemma_method
from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaWrapper
from dlmkit.samplers import DiffusionGemmaSampler
from tests.models.ports import test_diffusion_gemma as port
from tests.samplers import test_diffusion_gemma_sampler as port_sampler
from tests.support import small_diffusion_gemma as small
from tests.support.bits import assert_same_bits

# The suite's configuration does not turn warnings into errors; this does.
pytestmark = pytest.mark.filterwarnings("error")

V, C = small.V, small.C
LAYERS = len(small.LAYER_TYPES)

TEXT_TARGETS = (
    r"model\.(encoder\.language_model|decoder)\.layers\.\d+"
    r"\.self_attn\.(q_proj|v_proj|o_proj)"
)
"""The attention projections of the text encoder and of the decoder, as a
regular expression that PEFT matches against the whole module name."""


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


def lora(targets: str | list[str]) -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets)


def upstream() -> DiffusionGemmaForBlockDiffusion:
    """The same weights at every call."""
    return small.upstream(torch.float32)


def assert_same_prediction(actual: Any, expected: Any, what: str) -> None:
    for field in ("logits", "log_probs"):
        mine, theirs = getattr(actual, field), getattr(expected, field)
        assert mine is not None and theirs is not None, field
        assert_same_bits(mine, theirs, f"{what}: {field}")
        # Equal bits let a NaN match a NaN; none is expected here.
        assert not bool(theirs.isnan().any()), f"{what}: {field}"


def adapted() -> tuple[DiffusionGemmaForBlockDiffusion, PeftModel]:
    """The upstream object with adapters of seeded random values on the text
    layers, in eval mode, and the ``PeftModel`` around it."""
    model = upstream()
    peft_model = get_peft_model(model, lora(TEXT_TARGETS))
    assert isinstance(peft_model, PeftModel)
    generator = torch.Generator().manual_seed(8)
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_" in name:
                parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    return model, peft_model.eval()


def test_a_peft_model_is_refused_by_the_wrapper() -> None:
    _, peft_model = adapted()
    with pytest.raises(TypeError, match=r"DiffusionGemmaForBlockDiffusion.*PeftModel"):
        DiffusionGemmaWrapper(cast(Any, peft_model))


def test_a_peft_model_bound_without_the_wrapper_is_refused_before_it_runs() -> None:
    model, peft_model = adapted()
    calls: list[str] = []
    for part in (model, model.model.encoder, model.model.decoder):
        part.register_forward_pre_hook(lambda *_: calls.append("forward"))
    bound = diffusion_gemma_method(vocab_size=V).bind(peft_model)
    assert bound.network is model
    with pytest.raises(
        IncompatibleComponentsError, match=r"DiffusionGemmaForBlockDiffusion"
    ):
        bound.predict(small.state(small.tokens(2, 5 + C, seed=62), 5))
    generator = torch.Generator().manual_seed(0)
    before = generator.get_state()
    with pytest.raises(
        IncompatibleComponentsError, match=r"DiffusionGemmaForBlockDiffusion"
    ):
        DiffusionGemmaSampler(**port_sampler._options(3)).sample_bound(
            bound,
            prompt_ids=small.tokens(2, 5, seed=62),
            seq_len=5 + C,
            generator=generator,
        )
    assert torch.equal(generator.get_state(), before)
    assert calls == []


def test_a_target_that_matches_the_vision_tower_is_refused_by_peft() -> None:
    model = upstream()
    matched = [name for name, _ in model.named_modules() if name.endswith(".q_proj")]
    assert any(name.startswith("model.encoder.vision_tower.") for name in matched)
    with pytest.raises(ValueError, match=r"not supported"):
        get_peft_model(model, lora(["q_proj"]))


def test_the_text_targets_adapt_the_text_layers_only() -> None:
    model, peft_model = adapted()
    # PEFT puts the adapters into the object it is given.
    assert peft_model.get_base_model() is model
    layers = [n for n, m in model.named_modules() if isinstance(m, LoraLinear)]
    assert sorted(layers) == sorted(
        f"{part}.layers.{index}.self_attn.{name}"
        for part in ("model.encoder.language_model", "model.decoder")
        for index in range(LAYERS)
        for name in ("q_proj", "v_proj", "o_proj")
        # A full-attention layer has no v_proj: its values are the keys'.
        if name != "v_proj" or small.LAYER_TYPES[index] == "sliding_attention"
    )


@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_the_wrapper_on_the_adapted_model_predicts_with_the_adapters(
    prompt: int,
) -> None:
    method = diffusion_gemma_method(vocab_size=V)
    tokens = small.tokens(2, prompt + C, seed=63)
    state = small.state(tokens, prompt)
    with torch.no_grad():
        base = method.bind(DiffusionGemmaWrapper(upstream())).predict(state)
    model, peft_model = adapted()
    bound = method.bind(DiffusionGemmaWrapper(cast(Any, peft_model.get_base_model())))
    with torch.no_grad():
        mine = bound.predict(state)
        with peft_model.disable_adapter():
            assert_same_prediction(bound.predict(state), base, "disabled")
        assert_same_prediction(bound.predict(state), mine, "enabled again")
    # transformers' generation calls on the adapted object.
    encoder, canvas = port._publisher_call(
        model, port._publisher_cache(model), tokens[:, :prompt], tokens[:, prompt:]
    )
    logits, without = cast(Tensor, mine.logits), cast(Tensor, base.logits)
    assert_same_bits(logits[:, :prompt], encoder, "clean positions")
    assert_same_bits(logits[:, prompt:], canvas, "canvas")
    # The adapters of the encoder and of the decoder both have an effect.
    assert not torch.equal(logits[:, :prompt], without[:, :prompt])
    assert not torch.equal(logits[:, prompt:], without[:, prompt:])


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
def test_the_sampler_runs_the_adapted_model(use_cache: bool) -> None:
    """The tokens and the number of calls of transformers' ``generate`` on the
    adapted object, which are not those without the adapters."""
    model, _ = adapted()
    bound = diffusion_gemma_method(vocab_size=V).bind(DiffusionGemmaWrapper(model))
    prompt = small.tokens(2, 5, seed=75)
    options = port_sampler._options(6, use_cache=use_cache)
    sampled = DiffusionGemmaSampler(**options).sample_bound(
        bound,
        prompt_ids=prompt,
        seq_len=5 + 2 * C,
        generator=torch.Generator().manual_seed(76),
    )
    expected, calls, _ = port_sampler._routine(model, prompt, 2, 76, options)
    assert torch.equal(sampled.tokens, expected)
    assert sampled.nfe == calls
    without, _, _ = port_sampler._routine(upstream(), prompt, 2, 76, options)
    assert not torch.equal(expected, without)


def test_the_loss_of_the_adapted_model_is_refused() -> None:
    model, _ = adapted()
    bound = diffusion_gemma_method(vocab_size=V).bind(DiffusionGemmaWrapper(model))
    with pytest.raises(ValueError, match=r"for inference only: its objective"):
        bound(input_ids=small.tokens(2, 5 + C, seed=61))
