"""PEFT's LoRA on the publisher-named ``NemotronLabsSigmaModel``, for
inference, at a small size with random weights on the CPU with one thread.

The adapters hold seeded random values (nothing is trained: the method refuses
the loss) and target the backbone's attention and the output layer. They
change the predictions of the calls of a generation and the sampler's runs;
disabled, the outputs are the base model's bit for bit; and they are the same
after the adapter is saved and read back onto the published file. The network
reads the weights of the input projections and the embedding table directly, so
it refuses one whose adapter is not in the weight; the last tests are about
that.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from peft import LoHaConfig, LoraConfig, PeftModel, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import nn
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import nemotron_sigma_method
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import NemotronLabsSigmaModel
from dlmkit.samplers import NemotronSigmaSampler
from tests.baseline import inputs, procedures
from tests.models.ports import sigma_cases
from tests.models.ports.test_nemotron_sigma_published import write_published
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
TOKENS = ("ddpm/tokens", "guided/tokens")
EVERY_DTYPE = pytest.mark.parametrize("dtype", sorted(DTYPES))


@pytest.fixture(autouse=True)
def _published_width(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(inputs, "SIGMA_WIDTH", sigma_cases.EMBED_DIM)
    with procedures.one_thread():
        yield


def _lora() -> LoraConfig:
    return LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=[*ATTENTION, "diffusion_head"],
    )


def _model(directory: Path) -> NemotronLabsSigmaModel:
    return NemotronLabsSigmaModel.from_pretrained(directory).eval()


def _adapted(directory: Path, dtype: str) -> PeftModel:
    """The model of a file in the published layout with seeded random
    adapters."""
    write_published(directory, DTYPES[dtype])
    model = get_peft_model(_model(directory), _lora())
    assert isinstance(model, PeftModel)
    generator = torch.Generator().manual_seed(8)
    adapters = [value for name, value in model.named_parameters() if "lora_" in name]
    assert len(adapters) == 2 * (2 * 4 + 1)
    with torch.no_grad():
        for value in adapters:
            value.copy_(0.2 * torch.randn(value.shape, generator=generator))
    return model.eval()


def _bound(model: nn.Module) -> BoundMethod:
    return nemotron_sigma_method().bind(model)


def _outputs(model: Any) -> procedures.Outputs:
    """The predictions of the calls of a generation and the cache, then a
    guided run and an unguided one of the sampler."""
    outputs = procedures.Outputs()
    with torch.no_grad():
        clean = inputs.tokens(2, 11, seed=250)
        calls = inputs.sigma_states(clean, prompt=3, block=inputs.BLOCK, seed=251)
        procedures.add_call_predictions(outputs, model, calls)
    for name, method, guidance in (("ddpm", "ddpm", 1.0), ("guided", "ddim", 1.5)):
        generator = procedures.seeded(9)
        sample = NemotronSigmaSampler(
            3,
            method=method,
            block_length=4,
            guidance_scale=guidance,
            max_new_tokens=6,
        ).sample_bound(
            model,
            prompt_ids=inputs.tokens(1, 3, seed=260),
            seq_len=9,
            generator=generator,
        )
        procedures.add_sample(outputs, name, sample, generator)
    return outputs


def _assert_same(mine: procedures.Outputs, theirs: procedures.Outputs) -> None:
    assert mine.tensors and sorted(mine.tensors) == sorted(theirs.tensors)
    for key, value in theirs.tensors.items():
        assert_same_bits(mine.tensors[key], value, key)
        assert not bool(value.isnan().any()), key
    assert mine.values == theirs.values


@EVERY_DTYPE
def test_the_adapters_change_the_predictions_and_the_samples(
    tmp_path: Path, dtype: str
) -> None:
    mine = _adapted(tmp_path, dtype)
    bound = _bound(mine)
    assert isinstance(bound.network, NemotronLabsSigmaModel)
    adapted, base = _outputs(bound), _outputs(_bound(_model(tmp_path)))
    # The adapters have an effect, and none when disabled.
    for name in ("uncached/prompt/logits", "uncached/step/3/0/logits", *TOKENS):
        assert not torch.equal(adapted.tensors[name], base.tensors[name]), name
    with mine.disable_adapter():
        _assert_same(_outputs(bound), base)


@EVERY_DTYPE
def test_a_saved_adapter_reloads_to_the_same_outputs(
    tmp_path: Path, dtype: str
) -> None:
    mine = _adapted(tmp_path / "published", dtype)
    expected = _outputs(_bound(mine))
    mine.save_pretrained(str(tmp_path / "adapter"))
    again = PeftModel.from_pretrained(
        _model(tmp_path / "published"), str(tmp_path / "adapter")
    ).eval()
    _assert_same(_outputs(_bound(again)), expected)


def test_the_loss_of_the_adapted_model_is_refused_before_it_runs(
    tmp_path: Path,
) -> None:
    mine = _adapted(tmp_path, "float32")
    ran: list[int] = []
    for module in mine.modules():
        module.register_forward_pre_hook(lambda *_: ran.append(1))
    with pytest.raises(ValueError, match="for inference only: its objective"):
        _bound(mine)(input_ids=inputs.tokens(2, 11, seed=1))
    assert ran == []


# --- adapters on the weights that the network reads directly --------------------------


def _adapt(network: NemotronLabsSigmaModel, **targets: Any) -> PeftModel:
    """The network with seeded random adapters on ``targets``, which PEFT puts
    inside it."""
    adapted = get_peft_model(
        network, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, **targets)
    )
    assert isinstance(adapted, PeftModel)
    generator = torch.Generator().manual_seed(8)
    adapters = [value for name, value in adapted.named_parameters() if "lora_" in name]
    assert adapters
    with torch.no_grad():
        for value in adapters:
            value.copy_(0.2 * torch.randn(value.shape, generator=generator))
    adapted.eval()
    return adapted


def _logits(model: nn.Module, cache: DynamicCache | None = None) -> torch.Tensor:
    """Noisy positions with an estimate, which every input projection and the
    table enter."""
    generator = torch.Generator().manual_seed(3)
    states, estimate = torch.randn(2, 1, 5, sigma_cases.EMBED_DIM, generator=generator)
    with torch.no_grad():
        return model(
            latents=states,
            timestep=torch.full((1, 5), 0.5),
            log_snr=torch.zeros(1, 5),
            self_condition=estimate,
            cache=cache,
        ).logits


def _not_merged(weight: str) -> str:
    return (
        rf"NemotronLabsSigmaModel cannot read {weight}: .* not merged"
        r".*merge_and_unload\(\)"
    )


@pytest.mark.parametrize("layer", INPUT_PROJECTIONS)
def test_an_unmerged_adapter_on_an_input_projection_is_refused(
    tmp_path: Path, layer: str
) -> None:
    """In the network's call, before the cache is written, and in a run of the
    sampler."""
    write_published(tmp_path, torch.float32)
    adapted = _adapt(_model(tmp_path), target_modules=[layer])
    cache = DynamicCache()
    match = _not_merged(rf"{layer}\.weight")
    with pytest.raises(IncompatibleComponentsError, match=match):
        _logits(adapted, cache)
    assert cache.get_seq_length() == 0
    sampler = NemotronSigmaSampler(3, block_length=4, max_new_tokens=6)
    with pytest.raises(IncompatibleComponentsError, match=match):
        sampler.sample_bound(
            _bound(adapted),
            prompt_ids=inputs.tokens(1, 3, seed=260),
            seq_len=9,
            generator=procedures.seeded(9),
        )


def test_adapters_on_all_linear_layers_are_refused(tmp_path: Path) -> None:
    """PEFT's ``"all-linear"`` includes the input projections."""
    write_published(tmp_path, torch.float32)
    network = _model(tmp_path)
    adapted = _adapt(network, target_modules="all-linear")
    for layer in INPUT_PROJECTIONS:
        assert hasattr(network.get_submodule(layer), "lora_A"), layer
    match = _not_merged(r"replaid_input_linear\.weight")
    with pytest.raises(IncompatibleComponentsError, match=match):
        _logits(adapted)


def test_an_unmerged_adapter_on_the_embedding_table_is_refused(tmp_path: Path) -> None:
    """PEFT adapts the table, a bare parameter, with ``target_parameters``."""
    write_published(tmp_path, torch.float32)
    network = _model(tmp_path)
    base = _logits(network)
    adapted = _adapt(
        network,
        target_modules=[],
        target_parameters=["replaid_embedding_matrix.matrix"],
    )
    match = _not_merged(r"replaid_embedding_matrix\.matrix")
    with pytest.raises(IncompatibleComponentsError, match=match):
        _logits(adapted)
    with pytest.raises(IncompatibleComponentsError, match=match):
        network.normalized_embedding_matrix()
    assert adapted.merge_and_unload() is network
    assert not torch.equal(_logits(network), base)


@EVERY_DTYPE
@pytest.mark.parametrize("layer", INPUT_PROJECTIONS)
def test_a_merged_adapter_on_an_input_projection_acts(
    tmp_path: Path, layer: str, dtype: str
) -> None:
    """It changes the weight and the logits. That these are the outputs LoRA
    intends is not checked."""
    write_published(tmp_path, DTYPES[dtype])
    network = _model(tmp_path)
    weight = network.get_submodule(layer).get_parameter("weight").clone()
    base = _logits(network)
    adapted = _adapt(network, target_modules=[layer])
    assert adapted.merge_and_unload() is network
    assert not torch.equal(network.get_submodule(layer).get_parameter("weight"), weight)
    assert not torch.equal(_logits(network), base)


@pytest.mark.parametrize("layer", INPUT_PROJECTIONS)
def test_a_disabled_adapter_is_refused_only_while_merged(
    tmp_path: Path, layer: str
) -> None:
    """Disabled, an adapter that is not merged leaves the base weight, which is
    the one to read. PEFT takes a merged one out of the weight in the layer's
    call, which does not run here."""
    write_published(tmp_path, torch.float32)
    network = _model(tmp_path)
    base = _logits(network)
    adapted = _adapt(network, target_modules=[layer])
    with adapted.disable_adapter():
        assert_same_bits(_logits(adapted), base, layer)
    tuner = cast(Any, adapted.base_model)
    tuner.merge_adapter()
    assert not torch.equal(_logits(adapted), base)
    match = rf"cannot read {layer}\.weight: .*disabled.*unmerge_adapter\(\)"
    with (
        adapted.disable_adapter(),
        pytest.raises(IncompatibleComponentsError, match=match),
    ):
        _logits(adapted)
    # What the message asks for. Subtracting the adapter again rounds.
    tuner.unmerge_adapter()
    with adapted.disable_adapter():
        torch.testing.assert_close(_logits(adapted), base)


def test_an_adapter_that_is_not_active_is_not_refused(tmp_path: Path) -> None:
    """Of two adapters, only the one on the input projection is refused, and
    only while it is the active one."""
    write_published(tmp_path, torch.float32)
    network = _model(tmp_path)
    adapted = _adapt(network, target_modules=ATTENTION)
    expected = _logits(adapted)
    adapted.add_adapter("input", LoraConfig(r=4, target_modules=INPUT_PROJECTIONS))
    assert_same_bits(_logits(adapted), expected, "logits")
    adapted.set_adapter("input")
    with pytest.raises(IncompatibleComponentsError, match="replaid_input_linear"):
        _logits(adapted)


def test_an_active_adapter_inside_an_inactive_one_is_refused(tmp_path: Path) -> None:
    """PEFT's mixed model puts the layer of one adapter type around that of
    another; each has its own state."""
    write_published(tmp_path, torch.float32)
    network = _model(tmp_path)
    base = _logits(network)
    layer = "replaid_input_linear"
    mixed: Any = get_peft_model(
        network, LoraConfig(r=4, target_modules=[layer]), "inner", mixed=True
    )
    mixed.add_adapter("outer", LoHaConfig(r=4, target_modules=[layer]))
    outer: Any = network.get_submodule(layer)
    assert hasattr(outer, "hada_w1_a") and hasattr(outer.base_layer, "lora_A")
    with torch.no_grad():
        outer.base_layer.lora_B["inner"].weight.fill_(0.2)
    mixed.set_adapter("inner")
    assert not outer._get_available_adapters() & set(outer.active_adapters)
    with pytest.raises(
        IncompatibleComponentsError, match=_not_merged(rf"{layer}\.weight")
    ):
        _logits(network)
    with mixed.disable_adapter():
        assert_same_bits(_logits(network), base, layer)
    assert mixed.merge_and_unload() is network
    assert not torch.equal(_logits(network), base)


def test_every_active_adapter_must_be_merged(tmp_path: Path) -> None:
    """Of two active adapters on one layer, merging one by its name is not
    enough."""
    write_published(tmp_path, torch.float32)
    adapted = _adapt(_model(tmp_path), target_modules=["replaid_input_linear"])
    adapted.add_adapter(
        "second", LoraConfig(r=4, target_modules=["replaid_input_linear"])
    )
    tuner = cast(Any, adapted.base_model)
    tuner.set_adapter(["default", "second"])
    tuner.merge_adapter(adapter_names=["default"])
    match = _not_merged(r"replaid_input_linear\.weight")
    with pytest.raises(IncompatibleComponentsError, match=match):
        _logits(adapted)
    tuner.unmerge_adapter()
    tuner.merge_adapter()
    _logits(adapted)


def test_the_table_is_read_inside_an_adapter_layer_in_the_allowed_states(
    tmp_path: Path,
) -> None:
    """PEFT's layer around the table does not pass ``matrix`` on. Disabled or
    not active, the table is the stored one; merged without unloading, it has
    the adapter; disabled then, it is refused."""
    write_published(tmp_path, torch.float32)
    network = _model(tmp_path)
    base, table = _logits(network), network.normalized_embedding_matrix()
    adapted = _adapt(
        network,
        target_modules=[],
        target_parameters=["replaid_embedding_matrix.matrix"],
    )
    with adapted.disable_adapter():
        assert_same_bits(_logits(adapted), base, "logits")
        assert_same_bits(network.normalized_embedding_matrix(), table, "table")
    # A new adapter does not act: PEFT starts it at zero.
    adapted.add_adapter("other", LoraConfig(r=4, target_modules=ATTENTION))
    adapted.set_adapter("other")
    assert_same_bits(_logits(adapted), base, "logits")
    adapted.set_adapter("default")
    tuner = cast(Any, adapted.base_model)
    tuner.merge_adapter()
    assert not torch.equal(_logits(adapted), base)
    with (
        adapted.disable_adapter(),
        pytest.raises(IncompatibleComponentsError, match="disabled"),
    ):
        _logits(adapted)


def test_an_adapter_layer_that_does_not_list_its_adapters_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check never passes because it could not ask."""
    write_published(tmp_path, torch.float32)
    network = _model(tmp_path)
    adapted = _adapt(network, target_modules=["replaid_input_linear"])
    monkeypatch.delattr(BaseTunerLayer, "_get_available_adapters")
    with pytest.raises(AttributeError, match="_get_available_adapters"):
        _logits(adapted)
