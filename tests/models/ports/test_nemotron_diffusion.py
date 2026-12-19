"""The port of Nemotron-Labs-Diffusion at tiny sizes with random weights: the
network call in both attention modes, structured and padding masks, the
published configuration and names, saving and reading back, the causal model
from the same files, and the composed model of the preset."""

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import Ministral3Config, Ministral3ForCausalLM, PreTrainedConfig

from dlmkit.models import (
    DiffusionLanguageModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
    nemotron_diffusion_config,
)
from dlmkit.models.conversion import load_published_causal_lm
from dlmkit.models.nemotron_diffusion.published import (
    NEMOTRON_DIFFUSION_KEY_MAPPING,
    nemotron_diffusion_causal_lm_config,
    nemotron_diffusion_config_from_published,
)
from dlmkit.objectives import MDLMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.samplers import LLaDASampler, MaskedAncestralSampler, default_sampler
from dlmkit.schedules import (
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from tests.models.ports import test_ports as port_case
from tests.support.published import checkpoints, from_directory

PORTS = checkpoints()

VOCAB = 64
MASK = 60

# The published config.json of nvidia/Nemotron-Labs-Diffusion-8B (Instruct).
NEMOTRON_8B_PUBLISHED: dict[str, Any] = {
    "ar_loss_weight": 1.0,
    "architectures": ["NemotronLabsDiffusionModel"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_implementation": "sdpa",
    "auto_map": {
        "AutoConfig": (
            "configuration_nemotron_labs_diffusion.NemotronLabsDiffusionConfig"
        ),
        "AutoModel": "modeling_nemotron_labs_diffusion.NemotronLabsDiffusionModel",
    },
    "block_size": 32,
    "bos_token_id": 1,
    "dlm_loss_weight": None,
    "dlm_paradigm": "bidirectional",
    "dp_varying_mask_ratio": False,
    "eos_token_id": 11,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "mask_token_id": 100,
    "max_position_embeddings": 262144,
    "mlp_bias": False,
    "model_type": "nemotron_labs_diffusion",
    "num_attention_heads": 32,
    "num_hidden_layers": 34,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 16.0,
        "llama_4_scaling_beta": 0.1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 16384,
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
    },
    "sliding_window": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "5.0.0",
    "use_cache": False,
    "vocab_size": 131072,
}


def _tiny_published(**fields: Any) -> dict[str, Any]:
    return {
        **NEMOTRON_8B_PUBLISHED,
        "hidden_size": 32,
        "intermediate_size": 48,
        "head_dim": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": VOCAB,
        "mask_token_id": MASK,
        "bos_token_id": 1,
        "eos_token_id": 2,
        **fields,
    }


def _config(**options: Any) -> NemotronDiffusionConfig:
    config = nemotron_diffusion_config_from_published(_tiny_published())
    for key, value in options.items():
        setattr(config, key, value)
    return config


def _network(seed: int = 0, **options: Any) -> NemotronDiffusionModel:
    torch.manual_seed(seed)
    return NemotronDiffusionModel(_config(**options)).eval()


def _tokens(batch: int = 2, length: int = 12, seed: int = 0) -> Tensor:
    return torch.randint(
        0, MASK, (batch, length), generator=torch.Generator().manual_seed(seed)
    )


def _published_names(layers: int) -> list[str]:
    """The tensor names of a published Nemotron-Labs-Diffusion checkpoint."""
    names = [
        "encoder.embed_tokens.weight",
        "encoder.norm.weight",
        "diffusion_head.weight",
    ]
    for i in range(layers):
        names += [
            f"encoder.layers.{i}.{part}.weight"
            for part in (
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            )
        ]
    return names


def _rename(name: str, mapping: dict[str, str]) -> str:
    for pattern, target in mapping.items():
        name = re.sub(pattern, target, name)
    return name


def _write_published(
    directory: Path, seed: int = 1, **fields: Any
) -> tuple[dict[str, Tensor], NemotronDiffusionModel]:
    """A checkpoint in the published layout (config.json and safetensors) with
    random tensors, and the port that holds the same weights."""
    config = _tiny_published(**fields)
    torch.manual_seed(seed)
    reference = NemotronDiffusionModel(
        nemotron_diffusion_config_from_published(config)
    ).eval()
    by_port_name = {
        _rename(key, NEMOTRON_DIFFUSION_KEY_MAPPING): key
        for key in _published_names(config["num_hidden_layers"])
    }
    state = {
        by_port_name[key]: value.clone()
        for key, value in reference.state_dict().items()
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    save_file(state, directory / "model.safetensors")
    return state, reference


NAME = "nemotron-labs-diffusion-8b-instruct"


# --- the network call -------------------------------------------------------


def test_the_network_call_returns_logits_at_their_own_positions() -> None:
    network = _network()
    tokens = _tokens()
    with torch.no_grad():
        logits = network(input_ids=tokens, timestep=torch.rand(2)).logits
        hidden = network.model(input_ids=tokens).last_hidden_state
    assert logits.shape == (2, 12, VOCAB)
    # No shift: position i holds the prediction for position i.
    assert torch.equal(logits, network.lm_head(hidden))
    assert network.reads_time is False
    with pytest.raises(ValueError, match="latents"):
        network(input_ids=tokens, latents=torch.zeros(2, 12, 4))


def test_attention_is_bidirectional() -> None:
    network = _network()
    tokens = _tokens()
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % MASK
    with torch.no_grad():
        before = network(input_ids=tokens).logits
        after = network(input_ids=changed).logits
    assert not torch.equal(before[:, 0], after[:, 0])


def test_the_same_weights_run_causally_with_transformers_causal_class() -> None:
    network = _network()
    causal = Ministral3ForCausalLM(nemotron_diffusion_causal_lm_config(_config()))
    causal.load_state_dict(network.state_dict())
    causal.eval()
    tokens = _tokens()
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % MASK
    with torch.no_grad():
        logits = causal(input_ids=tokens).logits
        later = causal(input_ids=changed).logits
        bidirectional = network(input_ids=tokens).logits
        # transformers' own switch of the attention direction, on the port.
        switched = network.lm_head(
            network.model(input_ids=tokens, is_causal=True).last_hidden_state
        )
    assert torch.equal(logits[:, :-1], later[:, :-1])
    assert not torch.equal(logits[:, :-1], bidirectional[:, :-1])
    assert torch.equal(logits, switched)


def _prefix_block_mask(length: int, prefix: int) -> Tensor:
    """A causal prefix followed by a block that attends to every position:
    what the publishers' block decoding computes with a cache of the prefix."""
    allowed = torch.ones(length, length, dtype=torch.bool).tril()
    allowed[prefix:] = True
    return allowed[None, None]


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_a_structured_mask_is_applied_as_given(implementation: str) -> None:
    network = _network()
    network.set_attn_implementation(implementation)
    tokens = _tokens(batch=1, length=12)
    prefix = 8
    mask = _prefix_block_mask(12, prefix)
    with torch.no_grad():
        structured = network(input_ids=tokens, attention_mask=mask).logits
        as_integers = network(input_ids=tokens, attention_mask=mask.long()).logits
        as_floats = network(input_ids=tokens, attention_mask=mask.float()).logits
        causal_prefix = network.lm_head(
            network.model(
                input_ids=tokens[:, :prefix], is_causal=True
            ).last_hidden_state
        )
        bidirectional = network(input_ids=tokens).logits
    assert torch.equal(structured, as_integers)
    assert torch.equal(structured, as_floats)
    torch.testing.assert_close(structured[:, :prefix], causal_prefix)
    assert not torch.allclose(structured[:, prefix:], bidirectional[:, prefix:])


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_a_forbidden_key_does_not_reach_its_query(implementation: str) -> None:
    network = _network()
    network.set_attn_implementation(implementation)
    tokens = _tokens(batch=1, length=12)
    changed = tokens.clone()
    changed[0, 10] = (changed[0, 10] + 1) % MASK
    mask = _prefix_block_mask(12, 8)
    with torch.no_grad():
        before = network(input_ids=tokens, attention_mask=mask).logits
        after = network(input_ids=changed, attention_mask=mask).logits
    # Position 10 is in the block: no prefix query may attend to it.
    assert torch.equal(before[:, :8], after[:, :8])
    assert not torch.equal(before[:, 8:], after[:, 8:])


def test_the_attention_backends_agree_on_a_structured_mask() -> None:
    network = _network()
    tokens = _tokens(batch=2, length=12)
    mask = _prefix_block_mask(12, 8).expand(2, 1, 12, 12)
    with torch.no_grad():
        sdpa = network(input_ids=tokens, attention_mask=mask).logits
        network.set_attn_implementation("eager")
        eager = network(input_ids=tokens, attention_mask=mask).logits
    torch.testing.assert_close(sdpa, eager)


def test_a_structured_mask_is_refused_by_other_attention_backends() -> None:
    network = _network()
    network.set_attn_implementation("flex_attention")
    with pytest.raises(ValueError, match="sdpa"):
        network(input_ids=_tokens(batch=1), attention_mask=_prefix_block_mask(12, 8))


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        (torch.ones(2, 12, 12, dtype=torch.bool), "shape"),
        (torch.ones(2, 1, 1, 12, 12, dtype=torch.bool), "shape"),
        (torch.ones(2, 11, dtype=torch.bool), "shape"),
        (torch.ones(2, 2, 12, 12, dtype=torch.bool), "shape"),
        (torch.ones(2, 1, 12, 11, dtype=torch.bool), "shape"),
        # Broadcastable, but not one mask per row.
        (torch.ones(1, 1, 12, 12, dtype=torch.bool), "shape"),
        (torch.ones(1, 12, dtype=torch.bool), "shape"),
        # An additive mask (0 and the most negative value) is not accepted.
        (
            torch.zeros(2, 1, 12, 12).masked_fill(
                torch.ones(12, 12).triu(1).bool(), -1e9
            ),
            "0 and 1",
        ),
        (torch.full((2, 12), 2), "0 and 1"),
        (torch.full((2, 12), 0.5), "0 and 1"),
    ],
)
def test_masks_of_other_shapes_or_values_are_refused(
    mask: Tensor, message: str
) -> None:
    network = _network()
    with pytest.raises(ValueError, match=message):
        network(input_ids=_tokens(), attention_mask=mask)


def test_padded_positions_do_not_reach_the_valid_ones() -> None:
    network = _network()
    tokens = _tokens()
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, :4] = False
    changed = tokens.clone()
    changed[1, :4] = (changed[1, :4] + 1) % MASK
    with torch.no_grad():
        before = network(input_ids=tokens, attention_mask=valid).logits
        after = network(input_ids=changed, attention_mask=valid.long()).logits
    assert torch.equal(before[1, 4:], after[1, 4:])
    assert bool(torch.isfinite(before).all())


def test_a_left_padded_row_gives_the_logits_of_the_sequence_alone() -> None:
    network = _network()
    tokens = _tokens()
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, :4] = False
    with torch.no_grad():
        padded = network(input_ids=tokens, attention_mask=valid).logits
        alone = network(input_ids=tokens[1:, 4:]).logits
    torch.testing.assert_close(padded[1, 4:], alone[0])


def test_bf16_parameters_run() -> None:
    network = _network().to(torch.bfloat16)
    with torch.no_grad():
        logits = network(input_ids=_tokens()).logits
    assert logits.dtype == torch.bfloat16
    assert bool(torch.isfinite(logits).all())


def test_every_layer_is_called_as_a_module() -> None:
    network = _network()
    called: set[str] = set()
    for name, module in network.named_modules():
        if isinstance(module, torch.nn.Linear | torch.nn.Embedding):
            module.register_forward_hook(lambda *_, name=name: called.add(name))
    with torch.no_grad():
        network(input_ids=_tokens())
    assert called == {
        name
        for name, module in network.named_modules()
        if isinstance(module, torch.nn.Linear | torch.nn.Embedding)
    }


def test_the_port_is_registered_with_the_auto_classes(tmp_path: Path) -> None:
    from transformers import AutoModel

    network = _network()
    network.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path)
    assert type(loaded) is NemotronDiffusionModel
    assert loaded.config.to_diff_dict() == network.config.to_diff_dict()
    for key, value in network.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key


# --- the published configuration and names ----------------------------------


def test_the_key_mapping_covers_the_published_names_exactly() -> None:
    network = _network()
    published = _published_names(network.config.num_hidden_layers)
    renamed = [_rename(name, NEMOTRON_DIFFUSION_KEY_MAPPING) for name in published]
    assert sorted(renamed) == sorted(network.state_dict())
    assert len(set(renamed)) == len(renamed)


def test_a_causal_nemotron_configuration_is_refused() -> None:
    # The diffusion port is bidirectional; causal attention is asked for per
    # call, through the attention structure, or with the causal-LM class.
    with pytest.raises(ValueError, match=r"is_causal=True is not supported"):
        NemotronDiffusionConfig(is_causal=True)
    assert NemotronDiffusionConfig(is_causal=False).is_causal is False


def test_the_converter_reads_the_published_configuration() -> None:
    config = nemotron_diffusion_config_from_published(NEMOTRON_8B_PUBLISHED)
    assert config.to_dict() == NemotronDiffusionConfig().to_dict()
    assert (config.hidden_size, config.num_hidden_layers, config.vocab_size) == (
        4096,
        34,
        131072,
    )
    assert config.rope_parameters == NEMOTRON_8B_PUBLISHED["rope_parameters"]
    assert config.mask_token_id == 100
    assert config.pad_token_id is None
    assert config.is_causal is False
    # Fields that do not change the network are accepted and ignored.
    for key, value in (
        ("torch_dtype", "float32"),
        ("use_cache", True),
        ("block_size", 64),
        ("ar_loss_weight", 0.5),
        ("dlm_loss_weight", 0.3),
        ("dp_varying_mask_ratio", True),
        ("attn_implementation", "eager"),
    ):
        nemotron_diffusion_config_from_published({**NEMOTRON_8B_PUBLISHED, key: value})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dlm_paradigm", "block_diff"),
        ("dlm_paradigm", "autoregressive"),
        ("tie_word_embeddings", True),
        ("attention_bias", True),
        ("mlp_bias", True),
        ("sliding_window", 4096),
        ("new_option", 1),
    ],
)
def test_unsupported_published_options_are_refused(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        nemotron_diffusion_config_from_published({**NEMOTRON_8B_PUBLISHED, key: value})


def test_the_base_models_rotary_settings_are_read() -> None:
    # The Base models' configuration: 4096 positions and a YaRN factor of 0.25.
    rope = {**NEMOTRON_8B_PUBLISHED["rope_parameters"], "factor": 0.25}
    config = nemotron_diffusion_config_from_published(
        {
            **NEMOTRON_8B_PUBLISHED,
            "max_position_embeddings": 4096,
            "rope_parameters": rope,
            "eos_token_id": 2,
        }
    )
    assert config.max_position_embeddings == 4096
    assert config.rope_parameters == rope


def test_the_causal_configuration_is_transformers_ministral3() -> None:
    network = _config()
    causal = nemotron_diffusion_causal_lm_config(network)
    assert type(causal) is Ministral3Config
    assert getattr(causal, "is_causal", True) is True
    for key in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "rope_parameters",
        "pad_token_id",
        "eos_token_id",
        "tie_word_embeddings",
    ):
        assert getattr(causal, key) == getattr(network, key), key


# --- reading, saving, and the causal model from the published files ---------


def test_from_pretrained_reads_the_published_layout(tmp_path: Path) -> None:
    _, reference = _write_published(tmp_path / "published")
    model = from_directory(NAME, tmp_path / "published")
    assert not model.training
    assert type(model.network) is NemotronDiffusionModel
    for key, value in reference.state_dict().items():
        assert torch.equal(model.network.state_dict()[key], value), key
    tokens = _tokens()
    with torch.no_grad():
        assert torch.equal(
            model.network(input_ids=tokens).logits, reference(input_ids=tokens).logits
        )


def test_a_saved_port_holds_dlmkit_names_and_reads_back_bitwise(tmp_path: Path) -> None:
    _write_published(tmp_path / "published")
    model = from_directory(NAME, tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert sorted(saved) == sorted(model.state_dict())
    assert not any("encoder" in key or "diffusion_head" in key for key in saved)
    reloaded, info = DiffusionLanguageModel.from_pretrained(
        tmp_path / "saved", output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    batch = _tokens(batch=4)
    losses = [
        m(input_ids=batch, generator=torch.Generator().manual_seed(3)).loss
        for m in (model, reloaded)
    ]
    assert torch.equal(losses[0], losses[1])


def test_a_checkpoint_missing_or_adding_a_tensor_is_refused(tmp_path: Path) -> None:
    state, _ = _write_published(tmp_path)
    full = dict(state)
    del state["diffusion_head.weight"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing_keys"):
        from_directory(NAME, tmp_path)
    save_file(
        {**full, "encoder.extra.weight": torch.zeros(2)}, tmp_path / "model.safetensors"
    )
    with pytest.raises(ValueError, match="unexpected_keys"):
        from_directory(NAME, tmp_path)


def test_the_causal_model_reads_the_published_files(tmp_path: Path) -> None:
    _, reference = _write_published(tmp_path / "published")
    causal = load_published_causal_lm(tmp_path / "published")
    assert type(causal) is Ministral3ForCausalLM
    assert not causal.training
    tokens = _tokens()
    with torch.no_grad():
        expected = reference.lm_head(
            reference.model(input_ids=tokens, is_causal=True).last_hidden_state
        )
        assert torch.equal(causal(input_ids=tokens).logits, expected)
    _, info = load_published_causal_lm(
        str(tmp_path / "published"), output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]


def test_the_causal_model_reads_a_hub_repository_at_the_revision_given(
    tmp_path: Path,
) -> None:
    checkpoint = PORTS[NAME]
    folder = tmp_path / f"models--{checkpoint.repository.replace('/', '--')}"
    _, reference = _write_published(folder / "snapshots" / checkpoint.revision)
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(checkpoint.revision)
    causal = load_published_causal_lm(
        checkpoint.repository,
        revision=checkpoint.revision,
        cache_dir=tmp_path,
        local_files_only=True,
    )
    tokens = _tokens()
    with torch.no_grad():
        expected = reference.lm_head(
            reference.model(input_ids=tokens, is_causal=True).last_hidden_state
        )
        assert torch.equal(causal(input_ids=tokens).logits, expected)


def test_the_causal_model_reads_the_config_and_the_weights_at_one_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = PORTS[NAME]
    folder = tmp_path / f"models--{checkpoint.repository.replace('/', '--')}"
    _write_published(folder / "snapshots" / checkpoint.revision)
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(checkpoint.revision)
    revisions: list[tuple[str, Any]] = []
    read_config = PreTrainedConfig.get_config_dict.__func__
    read_weights = Ministral3ForCausalLM.from_pretrained.__func__

    def config_dict(cls: Any, source: Any, **options: Any) -> Any:
        revisions.append(("config", options.get("revision")))
        return read_config(cls, source, **options)

    def weights(cls: Any, source: Any, *args: Any, **options: Any) -> Any:
        revisions.append(("weights", options.get("revision")))
        return read_weights(cls, source, *args, **options)

    monkeypatch.setattr(PreTrainedConfig, "get_config_dict", classmethod(config_dict))
    monkeypatch.setattr(Ministral3ForCausalLM, "from_pretrained", classmethod(weights))
    # A branch, as the caller names it: both reads receive the commit it
    # resolves to, so the branch cannot move between them.
    load_published_causal_lm(
        checkpoint.repository, cache_dir=tmp_path, local_files_only=True
    )
    # huggingface_hub's resolved revision records the commit in ``resolved``.
    commits = [
        (read, getattr(revision, "resolved", None)) for read, revision in revisions
    ]
    assert ("config", checkpoint.revision) in commits
    assert ("weights", checkpoint.revision) in commits
    assert all(commit == checkpoint.revision for _, commit in commits)


def test_the_causal_model_reads_a_compatible_checkpoint_whatever_its_metadata(
    tmp_path: Path,
) -> None:
    _, reference = _write_published(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["model_type"] = "my_fine_tune"
    config["architectures"] = ["MyFineTune"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    causal = load_published_causal_lm(tmp_path)
    tokens = _tokens()
    with torch.no_grad():
        expected = reference.lm_head(
            reference.model(input_ids=tokens, is_causal=True).last_hidden_state
        )
        assert torch.equal(causal(input_ids=tokens).logits, expected)


def test_the_causal_model_takes_no_short_name_and_no_other_family(
    tmp_path: Path,
) -> None:
    # Only a repository or a directory names the files, as in transformers.
    with pytest.raises(OSError):
        load_published_causal_lm(NAME, local_files_only=True, cache_dir=tmp_path)
    port_case._write_published(tmp_path / "llada", "llada")
    # Another family's configuration is refused by the conversion.
    with pytest.raises(ValueError, match="fields the port does not know"):
        load_published_causal_lm(tmp_path / "llada")


def test_the_causal_model_refuses_a_checkpoint_that_does_not_fit(
    tmp_path: Path,
) -> None:
    state, _ = _write_published(tmp_path)
    del state["encoder.norm.weight"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing_keys"):
        load_published_causal_lm(tmp_path)


def test_every_size_is_a_port_name() -> None:
    names = {name for name in PORTS if name.startswith("nemotron-labs-diffusion-")}
    assert names == {
        f"nemotron-labs-diffusion-{size}-{kind}"
        for size in ("3b", "8b", "14b")
        for kind in ("base", "instruct")
    }
    for name in names:
        spec = PORTS[name]
        assert spec.repository.startswith("nvidia/Nemotron-Labs-Diffusion-")
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision)
        assert spec.tokenizer_class == "PreTrainedTokenizerFast"
        assert spec.key_mapping is NEMOTRON_DIFFUSION_KEY_MAPPING


# --- the preset and the composed model --------------------------------------


def test_the_preset_has_the_published_structure_and_no_default_sampler() -> None:
    config = nemotron_diffusion_config()
    assert isinstance(config.network, NemotronDiffusionConfig)
    assert (
        config.network.to_dict()
        == nemotron_diffusion_config_from_published(NEMOTRON_8B_PUBLISHED).to_dict()
    )
    assert (
        config.process
        == MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 100).to_config()
    )
    assert config.parameterization == SoftmaxParameterization().to_config()
    assert (
        config.objective
        == MDLMObjective(
            UniformTimeSampler(eps=1e-3, low_discrepancy=False)
        ).to_config()
    )
    # The publishers' block decoding is not reproduced: no default sampler.
    assert config.sampler is None
    model = DiffusionLanguageModel(nemotron_diffusion_config(network=_config()))
    with pytest.raises(ValueError, match="no sampler"):
        default_sampler(model)


def test_the_composed_port_trains_saves_and_takes_context(tmp_path: Path) -> None:
    network = _config()
    model = DiffusionLanguageModel(nemotron_diffusion_config(network=network))
    assert model.get_input_embeddings() is model.network.get_input_embeddings()
    assert set(model._no_split_modules or ()) >= {"Ministral3DecoderLayer"}
    clean = _tokens(batch=2, length=10)
    labels = clean.clone()
    labels[:, :4] = -100
    out = model(
        input_ids=clean, labels=labels, generator=torch.Generator().manual_seed(0)
    )
    out.loss.backward()
    assert math.isfinite(out.loss.item())
    model.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["network"]["model_type"] == "dlmkit_nemotron_diffusion"
    assert saved["sampler"] is None


def test_the_composed_port_trains_in_bf16() -> None:
    model = DiffusionLanguageModel(nemotron_diffusion_config(network=_config())).to(
        torch.bfloat16
    )
    loss = model(
        input_ids=_tokens(batch=2, length=10),
        generator=torch.Generator().manual_seed(0),
    ).loss
    loss.backward()
    assert math.isfinite(loss.item())
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
        if p.requires_grad
    )


@pytest.mark.parametrize(
    "sampler",
    [MaskedAncestralSampler(LinearTimeGrid(4)), LLaDASampler(num_steps=4)],
    ids=["masked_ancestral", "llada"],
)
def test_masked_samplers_run_over_the_whole_canvas(sampler: Any) -> None:
    # Runs, but is not the publishers' block decoding (no causal prefix cache,
    # no autoregressive first token per block): nothing more is claimed.
    model = DiffusionLanguageModel(nemotron_diffusion_config(network=_config()))
    prompt = _tokens(batch=2, length=4)
    out = sampler.sample(
        model,
        prompt_ids=prompt,
        seq_len=8,
        generator=torch.Generator().manual_seed(0),
    )
    assert out.tokens.shape == (2, 8)
    assert torch.equal(out.tokens[:, :4], prompt)
