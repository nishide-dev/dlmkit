"""The networks as standalone ``PreTrainedModel``s: their common call, the
registration with the Auto classes, saving and loading, the initialisation
rule (also for weights a checkpoint lacks), and bf16 parameters."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionNetwork,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.models._network import NetworkOutput
from dlmkit.models.ddit.modeling_ddit import DDiTBackbone
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_modeling import ELF
from tests.golden import golden
from tests.models import small_models
from tests.support.golden_methods import load_recorded

SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}


def _ddit(**options: Any) -> DDiTConfig:
    return DDiTConfig(cond_dim=16, **SIZES, **options)


def _elf() -> ELFConfig:
    return small_models.config("elf")


NETWORKS: dict[str, Callable[[], PreTrainedConfig]] = {
    "ddit": lambda: _ddit(vocab_size=64),
    "ddit_time": lambda: _ddit(vocab_size=64, time_conditioning=True),
    "ddit_continuous": lambda: _ddit(embedding_dim=8, time_conditioning=True),
    "transformer": lambda: TransformerConfig(vocab_size=64, **SIZES),
    "transformer_continuous": lambda: TransformerConfig(embedding_dim=8, **SIZES),
    "elf": _elf,
}


def _blocks(network: DiffusionNetwork) -> list[nn.Module]:
    """The blocks of a network's backbone."""
    backbone = network.get_submodule("backbone")
    blocks = backbone.get_submodule("blocks")
    assert isinstance(blocks, nn.ModuleList)
    return list(blocks)


def _linear(module: nn.Module, name: str) -> nn.Linear:
    layer = module.get_submodule(name)
    assert isinstance(layer, nn.Linear)
    return layer


def _width(network: DiffusionNetwork) -> int:
    """The width of the continuous states that ``network`` reads."""
    return network.embedding_dim if isinstance(network, ELF) else 8


def _inputs(network: DiffusionNetwork, dtype: torch.dtype = torch.float32) -> dict:
    generator = torch.Generator().manual_seed(0)
    batch, length = 3, 10
    inputs: dict[str, Tensor] = {
        "timestep": torch.tensor([0.1, 0.5, 0.9]),
        "attention_mask": torch.tensor([[1] * length, [1] * 7 + [0] * 3, [1] * length]),
    }
    if network.reads_tokens:
        inputs["input_ids"] = torch.randint(0, 64, (batch, length), generator=generator)
    else:
        shape = (batch, length, _width(network))
        inputs["latents"] = torch.randn(shape, generator=generator).to(dtype)
    if isinstance(network, ELF):
        inputs["self_condition"] = torch.randn(shape, generator=generator)
        inputs["guidance_scale"] = torch.tensor([1.0, 2.0, 3.0])
        inputs["decode"] = torch.tensor([False, True, False])
    return inputs


def _randomized(network: DiffusionNetwork) -> DiffusionNetwork:
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    return network.eval()


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_network_call_and_output(name: str) -> None:
    network = _randomized(AutoModel.from_config(NETWORKS[name]()))
    assert isinstance(network, DiffusionNetwork)
    inputs = _inputs(network)
    with torch.no_grad():
        out = network(**inputs)
    assert isinstance(out, NetworkOutput)
    width = 64 if network.reads_tokens else _width(network)
    assert out.logits.shape == (3, 10, width)
    assert out.logits.dtype == torch.float32
    assert bool(out.logits.isfinite().all())
    # A 0/1 mask is read like the bool one.
    boolean = dict(inputs, attention_mask=inputs["attention_mask"].bool())
    with torch.no_grad():
        assert torch.equal(network(**boolean).logits, out.logits)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_network_refuses_the_state_it_does_not_read(name: str) -> None:
    network = AutoModel.from_config(NETWORKS[name]())
    inputs = _inputs(network)
    if network.reads_tokens:
        inputs["latents"] = torch.zeros(3, 10, _width(network))
    else:
        inputs["input_ids"] = torch.zeros(3, 10, dtype=torch.long)
    with pytest.raises(ValueError, match="was given"):
        network(**inputs)
    del inputs["input_ids" if network.reads_tokens else "latents"]
    del inputs["latents" if network.reads_tokens else "input_ids"]
    with pytest.raises(ValueError, match="needs"):
        network(**inputs)


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_network_is_registered_and_round_trips(name: str, tmp_path: Path) -> None:
    config = NETWORKS[name]()
    assert type(AutoConfig.for_model(config.model_type)) is type(config)
    network = _randomized(AutoModel.from_config(config))
    network.save_pretrained(tmp_path)
    reloaded = AutoModel.from_pretrained(tmp_path)
    assert type(reloaded) is type(network)
    read, given = reloaded.config.to_diff_dict(), network.config.to_diff_dict()
    if name == "elf":
        # Saving records the dtype in the encoder's nested configuration too.
        assert read["encoder"].pop("dtype") == "float32"
        del given["encoder"]["dtype"]
    assert read == given
    for key, value in network.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    inputs = _inputs(network)
    with torch.no_grad():
        assert torch.equal(reloaded(**inputs).logits, network(**inputs).logits)


def test_elf_bound_has_a_name_transformers_saves(tmp_path: Path) -> None:
    # transformers 5.26 refuses to save a model configuration that holds
    # `max_length` (a generation parameter); the bound of the rotation table
    # is `max_position_embeddings`.
    config = NETWORKS["elf"]()
    assert config.max_position_embeddings == 16
    assert not hasattr(config, "max_length")
    ELF(config).save_pretrained(tmp_path)
    assert AutoConfig.from_pretrained(tmp_path).max_position_embeddings == 16


def test_ddit_without_time_conditioning_needs_no_time() -> None:
    network = _randomized(DDiTModel(_ddit(vocab_size=64)))
    ids = torch.randint(0, 64, (2, 5))
    with torch.no_grad():
        assert torch.equal(
            network(input_ids=ids).logits,
            network(input_ids=ids, timestep=torch.tensor([0.3, 0.7])).logits,
        )
    with pytest.raises(ValueError, match=r"needs timestep$"):
        DDiTModel(_ddit(vocab_size=64, time_conditioning=True))(input_ids=ids)


def test_input_embeddings_and_no_split_modules() -> None:
    ddit = DDiTModel(_ddit(vocab_size=64))
    assert ddit.get_input_embeddings() is ddit.embedding
    assert ddit._no_split_modules == {"DDiTBlock"}
    continuous = TransformerModel(TransformerConfig(embedding_dim=8, **SIZES))
    assert continuous.get_input_embeddings() is continuous.in_proj
    assert continuous._no_split_modules == {"TransformerBlock"}
    elf = ELF(_elf())
    assert elf.get_input_embeddings() is elf.self_cond_proj
    assert elf._no_split_modules == {"ELFBlock", "T5Block"}


def test_fresh_networks_follow_the_initialisation_rule() -> None:
    # transformers' default `_init_weights` would draw every linear layer and
    # embedding from N(0, 0.02^2); the networks keep their own rule.
    ddit = DDiTModel(_ddit(vocab_size=64))
    assert not ddit.head.weight.any() and not ddit.head.bias.any()
    for block in _blocks(ddit):
        assert not _linear(block, "adaLN_modulation").weight.any()
    assert not _linear(ddit, "backbone.output_layer.adaLN_modulation").weight.any()
    bound = 1 / 32**0.5
    embedding = ddit.embedding.weight.detach()
    assert float(embedding.abs().max()) <= bound
    assert float(embedding.std()) > 0.5 * bound
    assert torch.equal(_blocks(ddit)[0].get_parameter("norm1.weight"), torch.ones(32))

    transformer = TransformerModel(TransformerConfig(vocab_size=64, **SIZES))
    assert not _linear(transformer, "backbone.out_modulation").weight.any()
    for block in _blocks(transformer):
        assert not _linear(block, "modulation").weight.any()

    elf = ELF(_elf())
    assert not elf.final_layer.linear.weight.any()
    assert not elf.self_cond_proj.bias.any()
    tokens = elf.t_emb_tokens.detach()
    assert 0.01 < float(tokens.std()) < 0.03


def test_weights_missing_from_a_checkpoint_follow_the_rule(tmp_path: Path) -> None:
    # from_pretrained initialises only the weights the file lacks, with the
    # network's `_init_weights`: a missing output head is zero (not
    # transformers' N(0, 0.02^2), and not left uninitialised), and the
    # weights in the file are kept.
    network = _randomized(DDiTModel(_ddit(vocab_size=64)))
    network.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    state = load_file(path)
    for key in (
        "head.weight",
        "head.bias",
        "backbone.blocks.0.adaLN_modulation.weight",
    ):
        del state[key]
    save_file(state, path, metadata={"format": "pt"})
    reloaded = DDiTModel.from_pretrained(tmp_path)
    assert not reloaded.head.weight.any() and not reloaded.head.bias.any()
    modulation = "backbone.blocks.0.adaLN_modulation"
    assert not _linear(reloaded, modulation).weight.any()
    assert torch.equal(
        _linear(reloaded, modulation).bias, _linear(network, modulation).bias
    )
    assert torch.equal(
        reloaded.get_parameter("embedding.weight"),
        network.get_parameter("embedding.weight"),
    )


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_networks_run_with_bf16_parameters(name: str) -> None:
    network = _randomized(AutoModel.from_config(NETWORKS[name]()))
    inputs = _inputs(network)
    with torch.no_grad():
        reference = network(**inputs).logits
        network = network.to(torch.bfloat16)
        out = network(**_inputs(network, torch.bfloat16)).logits
    # ELF's heads compute in float32; the others in the parameters' dtype.
    expected = torch.float32 if isinstance(network, ELF) else torch.bfloat16
    assert out.dtype == expected
    assert bool(out.isfinite().all())
    error = (out.float() - reference).abs().max() / reference.abs().max()
    assert float(error) < 0.1


@pytest.mark.parametrize(
    ("case", "config"),
    [
        ("mdlm_ddit", lambda: DDiTConfig(vocab_size=64, dropout=0.0, **SIZES)),
        ("mdlm_transformer", lambda: TransformerConfig(vocab_size=64, **SIZES)),
    ],
)
def test_standalone_network_reads_an_earlier_state_dict(
    golden_case, case: str, config: Callable[[], PreTrainedConfig]
) -> None:
    golden_data = golden_case(case)
    network = AutoModel.from_config(config()).eval()
    load_recorded(network, golden_data.state_dict)
    state = golden_data.with_prefix("predict/a/state")
    with torch.no_grad():
        out = network(input_ids=state["x"], timestep=state["t"])
    golden.assert_matches(
        out.logits, golden_data.tensor("predict/a/denoiser/output"), what=case
    )


@pytest.mark.parametrize("time_conditioning", [False, True])
def test_the_ddit_says_whether_it_reads_the_time(time_conditioning: bool) -> None:
    config = DDiTConfig(
        vocab_size=8,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
        time_conditioning=time_conditioning,
    )
    network = DDiTModel(config).eval()
    tokens = torch.tensor([[1, 2, 3]])
    # Every parameter random: the output and the adaLN layers start at zero.
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.normal_(generator=torch.Generator().manual_seed(0))
    early = network(tokens, timestep=torch.tensor([0.1])).logits
    late = network(tokens, timestep=torch.tensor([0.9])).logits
    assert network.reads_time is time_conditioning
    assert (not torch.equal(early, late)) is time_conditioning


def test_the_networks_say_whether_they_read_the_time() -> None:
    assert TransformerModel.reads_time and ELF.reads_time
    for name in ("llada", "dream"):
        assert not small_models.model_class(name).reads_time


# --- the DDiT's rotary frequency expression ------------------------------------

# A per-head dimension of 64, as in the 768-wide, 12-head DDiT, where the two
# float32 expressions give different values.
WIDE: dict[str, Any] = {"hidden_size": 128, "num_layers": 1, "num_heads": 2}


def _negative_power(head_dim: int) -> Tensor:
    """``10000^(-2j / d)`` in float32, the DDiT's expression so far."""
    half = head_dim // 2
    return 10_000.0 ** (-(torch.arange(half, dtype=torch.float32) / half))


def _reciprocal(head_dim: int) -> Tensor:
    """``1 / 10000^(2j / d)`` in float32, the expression of the published
    BD3-LM network."""
    return 1.0 / (10_000 ** (torch.arange(0, head_dim, 2).float() / head_dim))


def _frequencies(network: DDiTModel | DDiTConfig) -> Tensor:
    if isinstance(network, DDiTConfig):
        network = DDiTModel(network)
    backbone = network.backbone
    assert isinstance(backbone, DDiTBackbone)
    return backbone._inv_freq(torch.device("cpu"))


def test_the_two_expressions_differ_at_the_published_head_dimension() -> None:
    assert not torch.equal(_negative_power(64), _reciprocal(64))


def test_the_default_rotary_frequencies_are_the_negative_power() -> None:
    config = DDiTConfig(vocab_size=64, cond_dim=16, **WIDE)
    assert config.rotary_frequencies == "negative_power"
    assert torch.equal(_frequencies(config), _negative_power(64))


def test_the_reciprocal_rotary_frequencies_are_the_published_expression() -> None:
    config = DDiTConfig(
        vocab_size=64, cond_dim=16, rotary_frequencies="reciprocal", **WIDE
    )
    assert torch.equal(_frequencies(config), _reciprocal(64))


@pytest.mark.parametrize("value", ["inverse", "", None, 1])
def test_an_unknown_rotary_frequency_expression_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="rotary_frequencies"):
        DDiTConfig(vocab_size=64, cond_dim=16, rotary_frequencies=value, **WIDE)


def test_the_backbone_refuses_an_unknown_rotary_frequency_expression() -> None:
    with pytest.raises(ValueError, match="rotary_frequencies must be one of"):
        DDiTBackbone(
            32, 1, 2, 16, 0.0, time_conditioning=False, rotary_frequencies="inverse"
        )
    config = DDiTConfig(vocab_size=64, cond_dim=16, **WIDE)
    config.rotary_frequencies = "inverse"
    with pytest.raises(ValueError, match="rotary_frequencies must be one of"):
        DDiTModel(config)


@pytest.mark.parametrize("positions", [False, True])
def test_the_rotary_frequency_expression_changes_the_output(positions: bool) -> None:
    def run(expression: str) -> Tensor:
        config = DDiTConfig(
            vocab_size=64, cond_dim=16, rotary_frequencies=expression, **WIDE
        )
        network = _randomized(DDiTModel(config))
        ids = torch.randint(0, 64, (1, 512), generator=torch.Generator())
        position_ids = torch.arange(512)[None] if positions else None
        with torch.no_grad():
            return network(input_ids=ids, position_ids=position_ids).logits

    assert not torch.equal(run("negative_power"), run("reciprocal"))


def test_the_rotary_frequency_expression_is_saved_and_read_back(
    tmp_path: Path,
) -> None:
    config = DDiTConfig(
        vocab_size=64, cond_dim=16, rotary_frequencies="reciprocal", **WIDE
    )
    network = _randomized(DDiTModel(config))
    network.save_pretrained(tmp_path)
    reloaded = AutoModel.from_pretrained(tmp_path)
    assert reloaded.config.rotary_frequencies == "reciprocal"
    ids = torch.randint(0, 64, (1, 64), generator=torch.Generator())
    with torch.no_grad():
        assert torch.equal(
            reloaded(input_ids=ids).logits, network(input_ids=ids).logits
        )


def test_a_configuration_saved_without_the_field_reads_the_default(
    tmp_path: Path,
) -> None:
    DDiTModel(DDiTConfig(vocab_size=64, cond_dim=16, **WIDE)).save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    saved.pop("rotary_frequencies", None)
    path.write_text(json.dumps(saved))
    reloaded = AutoModel.from_pretrained(tmp_path)
    assert reloaded.config.rotary_frequencies == "negative_power"
    assert torch.equal(_frequencies(reloaded), _negative_power(64))
