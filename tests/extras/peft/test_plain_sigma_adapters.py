"""PEFT's LoRA on the publisher-named ``NemotronLabsSigmaModel``, for
inference, at a small size with random weights on the CPU with one thread.

The adapters hold seeded random values (nothing is trained: the method refuses
the loss) and target the backbone's attention and the output layer. The
reference is the composed model with the same weights and adapters, bit for
bit: the predictions of the calls of a generation, with and without a cache,
and the sampler's runs; and the same after the adapter is saved and read back
onto the published file. Adapters on the input projections, whose weights the
network reads directly, are a limitation that has its own test.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import nemotron_sigma_method
from dlmkit.models import DiffusionLanguageModel
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from dlmkit.samplers import NemotronSigmaSampler
from tests.models.ports import sigma_cases
from tests.models.ports.test_nemotron_sigma_published import write_published
from tests.plain.baseline import cases, inputs, record
from tests.support.bits import assert_same_bits

# The suite's configuration does not turn warnings into errors; this does.
pytestmark = pytest.mark.filterwarnings("error")

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
INPUT_PROJECTIONS = [
    "replaid_input_linear",
    "replaid_selfcond_linear",
    "replaid_gamma_linear",
]
EVERY_DTYPE = pytest.mark.parametrize("dtype", sorted(DTYPES))


@pytest.fixture(autouse=True)
def _published_width(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for module in (cases, inputs):
        monkeypatch.setattr(module, "SIGMA_WIDTH", sigma_cases.EMBED_DIM)
    with record.one_thread():
        yield


def _lora(output_layer: str) -> LoraConfig:
    return LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=[*ATTENTION, output_layer],
    )


def _plain(directory: Path) -> NemotronLabsSigmaModel:
    return NemotronLabsSigmaModel.from_pretrained(directory).eval()


def _adapted(
    directory: Path, dtype: str
) -> tuple[DiffusionLanguageModel, PeftModel, PeftModel]:
    """From one published file: the composed model and the adapters around its
    network, and the plain model with the same adapters."""
    write_published(directory, DTYPES[dtype])
    composed = DiffusionLanguageModel.from_pretrained(directory).eval()
    theirs = get_peft_model(composed.network, _lora("lm_head"))
    mine = get_peft_model(_plain(directory), _lora("diffusion_head"))
    assert isinstance(theirs, PeftModel) and isinstance(mine, PeftModel)
    parameters = dict(mine.named_parameters())
    prefix = "base_model.model."
    generator = torch.Generator().manual_seed(8)
    pairs = 0
    with torch.no_grad():
        for name, value in theirs.named_parameters():
            if "lora_" in name:
                value.copy_(0.2 * torch.randn(value.shape, generator=generator))
                renamed = sigma_cases.published_name(name.removeprefix(prefix))
                parameters[prefix + renamed].copy_(value)
                pairs += 1
    assert pairs == sum("lora_" in name for name in parameters) == 2 * (2 * 4 + 1)
    return composed, theirs.eval(), mine.eval()


def _bound(model: nn.Module) -> BoundMethod:
    return nemotron_sigma_method().bind(model)


def _outputs(model: Any) -> record.Outputs:
    """The predictions of the calls of a generation and the cache, then a
    guided run and an unguided one of the sampler."""
    outputs = record.Outputs()
    with torch.no_grad():
        clean = cases.tokens(2, 11, seed=250)
        calls = cases.sigma_states(clean, prompt=3, block=cases.BLOCK, seed=251)
        record.add_call_predictions(outputs, model, calls)
    for name, method, guidance in (("ddpm", "ddpm", 1.0), ("guided", "ddim", 1.5)):
        generator = record.seeded(9)
        sample = NemotronSigmaSampler(
            3,
            method=method,
            block_length=4,
            guidance_scale=guidance,
            max_new_tokens=6,
        ).sample(
            model,
            prompt_ids=cases.tokens(1, 3, seed=260),
            seq_len=9,
            generator=generator,
        )
        record.add_sample(outputs, name, sample, generator)
    return outputs


def _assert_same(mine: record.Outputs, theirs: record.Outputs) -> None:
    assert mine.tensors and sorted(mine.tensors) == sorted(theirs.tensors)
    for key, value in theirs.tensors.items():
        assert_same_bits(mine.tensors[key], value, key)
        assert not bool(value.isnan().any()), key
    assert mine.values == theirs.values


@EVERY_DTYPE
def test_the_adapted_model_predicts_and_generates_as_the_composed_one(
    tmp_path: Path, dtype: str
) -> None:
    composed, _, mine = _adapted(tmp_path, dtype)
    bound = _bound(mine)
    assert isinstance(bound.network, NemotronLabsSigmaModel)
    adapted, base = _outputs(bound), _outputs(_bound(_plain(tmp_path)))
    _assert_same(adapted, _outputs(composed))
    # The adapters have an effect, and none when disabled.
    for name in ("uncached/prompt/logits", "uncached/step/3/0/logits"):
        assert not torch.equal(adapted.tensors[name], base.tensors[name]), name
    with mine.disable_adapter():
        _assert_same(_outputs(bound), base)


@EVERY_DTYPE
def test_a_saved_adapter_reloads_to_the_same_outputs(
    tmp_path: Path, dtype: str
) -> None:
    _, _, mine = _adapted(tmp_path / "published", dtype)
    expected = _outputs(_bound(mine))
    mine.save_pretrained(str(tmp_path / "adapter"))
    again = PeftModel.from_pretrained(
        _plain(tmp_path / "published"), str(tmp_path / "adapter")
    ).eval()
    _assert_same(_outputs(_bound(again)), expected)


def test_the_loss_of_the_adapted_model_is_refused_before_it_runs(
    tmp_path: Path,
) -> None:
    _, _, mine = _adapted(tmp_path, "float32")
    ran: list[int] = []
    for module in mine.modules():
        module.register_forward_pre_hook(lambda *_: ran.append(1))
    with pytest.raises(ValueError, match="for inference only: its objective"):
        _bound(mine)(input_ids=cases.tokens(2, 11, seed=1))
    assert ran == []


@EVERY_DTYPE
@pytest.mark.parametrize("form", ["plain", "composed"])
@pytest.mark.parametrize("layer", INPUT_PROJECTIONS)
def test_an_adapter_on_an_input_projection_acts_only_once_merged(
    tmp_path: Path, layer: str, form: str, dtype: str
) -> None:
    """Pins today's behaviour, which is a known limitation and not intended:
    the network reads the weight of these layers and does not call them, so an
    adapter on one is attached without an error or a warning and changes no
    bit of the outputs. Merged into the weight, it changes them. If this fails
    because the adapter acts, or is refused, review the documented limit."""
    write_published(tmp_path, DTYPES[dtype])
    composed = DiffusionLanguageModel.from_pretrained(tmp_path).eval()
    network = _plain(tmp_path) if form == "plain" else composed.network
    model = _bound(network) if form == "plain" else composed
    base = _outputs(model)
    weight = network.get_submodule(layer).get_parameter("weight").clone()

    adapted = get_peft_model(
        network, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=[layer])
    )
    assert isinstance(adapted, PeftModel)
    generator = torch.Generator().manual_seed(8)
    adapters = [value for name, value in adapted.named_parameters() if "lora_" in name]
    assert len(adapters) == 2
    with torch.no_grad():
        for value in adapters:
            value.copy_(0.2 * torch.randn(value.shape, generator=generator))
    adapted.eval()
    # PEFT replaced the layer inside the network that the model holds.
    assert hasattr(network.get_submodule(layer), "lora_A")
    _assert_same(_outputs(_bound(adapted) if form == "plain" else composed), base)

    merged = adapted.merge_and_unload()
    assert merged is network
    assert not torch.equal(network.get_submodule(layer).get_parameter("weight"), weight)
    # A call with an estimate and a noise level, which all three layers enter.
    name = "uncached/step/3/1/logits"
    assert not torch.equal(_outputs(model).tensors[name], base.tensors[name])
