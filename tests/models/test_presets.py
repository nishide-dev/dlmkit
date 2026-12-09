"""The presets give the earlier implementation's models (``create_mdlm``,
``create_sedd``, ``create_elf``), and the conversions rename checkpoints as
documented."""

import ast
import inspect
from pathlib import Path

import pytest
import torch

import dlmkit.models
from dlmkit.models import (
    DDiTConfig,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    ELFConfig,
    ELFRepresentationConfig,
    convert_checkpoint,
    elf_config,
    load_published,
    mdlm_config,
    sedd_config,
)
from dlmkit.models.conversion import _convert_ddit, _convert_elf
from dlmkit.models.elf.configuration_elf import T5_SMALL_REVISION, T5_SMALL_SOURCE

MODEL_PAGE = Path(__file__).resolve().parents[2] / "docs" / "concepts" / "model.md"
KEYWORD_TABLE_HEADER = "| Preset | Keyword | Default | Selects |"


def _meta(config: DiffusionLanguageModelConfig) -> DiffusionLanguageModel:
    with torch.device("meta"):
        return DiffusionLanguageModel(config)


def test_mdlm_preset() -> None:
    config = mdlm_config()
    network = config.network
    assert isinstance(network, DDiTConfig)
    assert (network.vocab_size, network.hidden_size, network.num_layers) == (
        50258,
        768,
        12,
    )
    assert (network.num_heads, network.cond_dim, network.dropout) == (12, 128, 0.1)
    assert network.time_conditioning is False
    assert config.process == {
        "type": "masked",
        "mask_token_id": 50257,
        "schedule": {"type": "log_linear", "eps": 0.001},
    }
    assert config.parameterization == {"type": "subs"}
    assert config.objective == {
        "type": "mdlm",
        "time_sampler": {
            "type": "uniform",
            "eps": 0.001,
            "low_discrepancy": True,
            "independent_strata": True,
        },
        "normalization": "token",
    }
    assert config.time_input == "t"
    # The 131 tensors of the published file, without the rotary frequencies.
    assert len(_meta(config).state_dict()) == 130


@pytest.mark.parametrize("graph", ["absorbing", "uniform"])
def test_sedd_preset(graph: str) -> None:
    config = sedd_config(graph=graph)  # ty: ignore[invalid-argument-type]
    network = config.network
    assert isinstance(network, DDiTConfig)
    assert network.time_conditioning is True and network.cond_dim == 128
    assert config.time_input == "total_noise"
    assert config.objective == {
        "type": "score_entropy",
        "score_from": "log_score",
        "time_sampler": {
            "type": "uniform",
            "eps": 0.001,
            "low_discrepancy": False,
            "independent_strata": False,
        },
    }
    schedule = {"type": "log_linear", "eps": 0.001}
    if graph == "absorbing":
        assert config.process == {
            "type": "masked",
            "mask_token_id": 50257,
            "schedule": schedule,
        }
        assert config.parameterization == {"type": "log_score", "scale_by_noise": True}
    else:
        assert config.process == {
            "type": "uniform",
            "vocab_size": 50258,
            "schedule": schedule,
        }
        assert config.parameterization == {"type": "log_score", "scale_by_noise": False}
    assert len(_meta(config).state_dict()) == 130


def test_elf_preset() -> None:
    config = elf_config()
    representation = config.representation
    assert isinstance(representation, ELFRepresentationConfig)
    assert representation.encoder_source == T5_SMALL_SOURCE
    assert representation.encoder_revision == T5_SMALL_REVISION
    assert representation.encoder.d_model == 512
    assert (representation.vocab_size, representation.latent_std) == (32100, 0.2)
    network = config.network
    assert isinstance(network, ELFConfig)
    assert (network.embedding_dim, network.hidden_size, network.num_layers) == (
        512,
        768,
        12,
    )
    assert (network.max_position_embeddings, network.bottleneck_dim) == (1024, 128)
    assert config.process == {
        "type": "gaussian",
        "schedule": {"type": "linear_gaussian", "noise_scale": 2.0},
    }
    assert config.objective is not None
    assert config.objective["mask_padding_in_denoiser"] is False
    model = _meta(config)
    trainable = {
        name: p
        for name, p in model.named_parameters()
        if not name.startswith("representation.encoder.")
    }
    # The published ELF-B weights: 167 tensors, 104,579,940 values.
    assert len(trainable) == 167
    assert sum(p.numel() for p in trainable.values()) == 104_579_940


def test_presets_take_one_replaced_part() -> None:
    network = mdlm_config(hidden_size=64, num_heads=4).network
    assert isinstance(network, DDiTConfig) and network.hidden_size == 64
    with pytest.raises(ValueError, match="either network or its options"):
        mdlm_config(network=DDiTConfig(), hidden_size=64)
    with pytest.raises(ValueError, match="graph"):
        sedd_config(graph="bogus")  # ty: ignore[invalid-argument-type]
    tiny = elf_config(encoder={"model_type": "t5", "d_model": 16, "num_layers": 1})
    assert tiny.representation is not None
    assert tiny.representation.encoder_source is None
    assert tiny.network is not None and tiny.network.embedding_dim == 16


def _rotary(head_dim: int) -> torch.Tensor:
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    return 1.0 / 10_000.0**exponents


def test_ddit_checkpoints_are_renamed() -> None:
    config = mdlm_config(vocab_size=64, hidden_size=32, num_layers=1, num_heads=2)
    tensor = torch.zeros(1)
    source = {
        "backbone.vocab_embed.embedding": tensor,
        "backbone.output_layer.linear.weight": tensor,
        "backbone.output_layer.linear.bias": tensor,
        "backbone.output_layer.norm_final.weight": tensor,
        "backbone.blocks.0.attn_qkv.weight": tensor,
        "backbone.rotary_emb.inv_freq": _rotary(16),
        "sampling_eps_min": tensor,
    }
    converted = _convert_ddit("backbone.", ("sampling_eps_min",))(source, config)
    assert set(converted) == {
        "network.embedding.weight",
        "network.head.weight",
        "network.head.bias",
        "network.backbone.output_layer.norm_final.weight",
        "network.backbone.blocks.0.attn_qkv.weight",
    }
    with pytest.raises(ValueError, match="deviates"):
        _convert_ddit("backbone.")(
            {"backbone.rotary_emb.inv_freq": 1.01 * _rotary(16)}, config
        )
    with pytest.raises(ValueError, match="not a key"):
        _convert_ddit("backbone.")({"sampling_eps_min": tensor}, config)


def test_elf_checkpoint_is_renamed_and_transposed() -> None:
    kernel = torch.arange(6.0).reshape(2, 3)
    source = {
        "ema_params1": {
            "proj_kernel": kernel,
            "unembed_kernel": kernel,
            "unembed_bias": torch.zeros(3),
            "t_emb_tokens": torch.zeros(1),
            "blocks.0.attn.qkv.weight": torch.zeros(1),
            "self_cond_proj.weight": torch.zeros(1),
        },
        "opt_state": {},
    }
    converted = _convert_elf(source, elf_config())
    assert torch.equal(converted["network.decode_proj.weight"], kernel.t())
    assert torch.equal(converted["representation.unembedding.weight"], kernel.t())
    assert set(converted) == {
        "network.decode_proj.weight",
        "representation.unembedding.weight",
        "representation.unembedding.bias",
        "network.backbone.time_tokens",
        "network.backbone.blocks.0.attn.qkv.weight",
        "network.self_cond_proj.weight",
    }
    with pytest.raises(ValueError, match="ema_params1"):
        _convert_elf({"params": {}}, elf_config())


def test_load_published_names_the_verified_checkpoints() -> None:
    with pytest.raises(KeyError, match="llada-8b-instruct"):
        load_published("llada")


def test_convert_checkpoint_names_its_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="mdlm-owt"):
        convert_checkpoint("llada", tmp_path)
    with pytest.raises(KeyError, match="load_published"):
        convert_checkpoint("llada-8b-instruct", tmp_path)
    with pytest.raises(TypeError, match="takes no options"):
        convert_checkpoint("mdlm-owt", tmp_path, local_files_only=True)
    with pytest.raises(TypeError, match="takes no options"):
        convert_checkpoint("sedd-small", tmp_path, encoder=tmp_path)


def _documented_keywords() -> list[tuple[str, str, str]]:
    """The rows ``(preset, keyword, default)`` of the table of preset keywords
    in ``docs/concepts/model.md``, with the code quotes removed."""
    lines = MODEL_PAGE.read_text(encoding="utf-8").splitlines()
    start = lines.index(KEYWORD_TABLE_HEADER) + 2
    rows: list[tuple[str, str, str]] = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        preset, keyword, default = (
            cell.strip().strip("`") for cell in line.strip().strip("|").split("|")[:3]
        )
        rows.append((preset, keyword, default))
    return rows


def _coded_keywords() -> list[tuple[str, str, object]]:
    """The keywords ``(preset, keyword, default)`` of every preset that
    ``dlmkit.models`` exports, in signature order; the network options are
    ``**network_options`` with no default."""
    presets = [
        name
        for name in dlmkit.models.__all__
        if name.endswith("_config")
        and getattr(dlmkit.models, name).__module__ == "dlmkit.models.presets"
    ]
    rows: list[tuple[str, str, object]] = []
    for name in presets:
        for parameter in inspect.signature(
            getattr(dlmkit.models, name)
        ).parameters.values():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                rows.append((name, f"**{parameter.name}", inspect.Parameter.empty))
            else:
                assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, parameter
                rows.append((name, parameter.name, parameter.default))
    return rows


def test_the_table_of_preset_keywords_is_the_code() -> None:
    documented = _documented_keywords()
    coded = _coded_keywords()
    # Grouped by preset in the order of the table, keywords in signature order.
    order = list(dict.fromkeys(preset for preset, _, _ in documented))
    coded.sort(key=lambda row: order.index(row[0]) if row[0] in order else len(order))
    assert [(p, k) for p, k, _ in documented] == [(p, k) for p, k, _ in coded]
    for (preset, keyword, written), (_, _, default) in zip(
        documented, coded, strict=True
    ):
        if default is inspect.Parameter.empty:
            assert written == "", (preset, keyword)
        else:
            assert ast.literal_eval(written) == default, (preset, keyword)
