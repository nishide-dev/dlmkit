"""``NemotronLabsDiffusionModel`` at tiny sizes with random weights: the
network call in both attention modes, structured and padding masks, the
published configuration and names, saving and reading back, the causal model
from the same files, and the network bound to its method."""

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import (
    AutoModel,
    Ministral3Config,
    Ministral3ForCausalLM,
    PreTrainedModel,
)

from dlmkit.methods import BoundMethod, nemotron_diffusion_method
from dlmkit.models import NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel
from dlmkit.objectives import MDLMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import LLaDASampler, MaskedAncestralSampler
from dlmkit.schedules import (
    LinearTimeGrid,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from tests.models.ports.complete_loading import read_complete

# Not used here: tests outside this directory import these names from this module.
from tests.models.ports.composed_ports import nemotron_config as _config  # noqa: F401
from tests.models.ports.composed_ports import (
    nemotron_network as _network,  # noqa: F401
)
from tests.models.ports.composed_ports import rename as _rename  # noqa: F401
from tests.models.ports.composed_ports import (
    write_nemotron_published as _write_published,  # noqa: F401
)
from tests.support.published_checkpoints import CHECKPOINTS
from tests.support.published_layouts import (
    NEMOTRON_8B_PUBLISHED,
    tiny_model,
    write_published,
)

# Not used here: tests of other directories import this name from this module.
from tests.support.published_layouts import (
    tiny_nemotron_published as _tiny_published,  # noqa: F401
)

PORTS = {row["name"]: row for row in CHECKPOINTS}

VOCAB = 64
MASK = 60
# What a configuration read from a file and one built in code may differ in.
LOADING = ("dtype", "architectures", "auto_map", "transformers_version")


def _model(seed: int = 0, **options: Any) -> NemotronLabsDiffusionModel:
    network = tiny_model("nemotron", seed, **options)
    assert isinstance(network, NemotronLabsDiffusionModel)
    return network


def _bound() -> BoundMethod:
    return nemotron_diffusion_method(mask_token_id=MASK).bind(_model())


def _causal_lm(network: PreTrainedModel) -> Ministral3ForCausalLM:
    """transformers' causal class with the network's configuration and weights,
    whose names there start with ``model`` and ``lm_head``."""
    own = ("model_type", "architectures", "is_causal", "use_cache")
    known = Ministral3Config().to_dict().keys() - set(own)
    fields = network.config.to_dict()
    config = Ministral3Config(**{key: fields[key] for key in known if key in fields})
    causal = Ministral3ForCausalLM(config)
    weights = {
        name.replace("encoder.", "model.", 1).replace("diffusion_head.", "lm_head."): w
        for name, w in network.state_dict().items()
    }
    causal.load_state_dict(weights, strict=True)
    return causal.eval()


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


# --- the network call -------------------------------------------------------


def test_the_network_call_returns_logits_at_their_own_positions() -> None:
    network = _model()
    tokens = _tokens()
    with torch.no_grad():
        logits = network(input_ids=tokens, timestep=torch.rand(2)).logits
        hidden = network.encoder(input_ids=tokens).last_hidden_state
    assert logits.shape == (2, 12, VOCAB)
    # No shift: position i holds the prediction for position i.
    assert torch.equal(logits, network.diffusion_head(hidden))
    assert network.reads_time is False
    with pytest.raises(ValueError, match="latents"):
        network(input_ids=tokens, latents=torch.zeros(2, 12, 4))


def test_attention_is_bidirectional() -> None:
    network = _model()
    tokens = _tokens()
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % MASK
    with torch.no_grad():
        before = network(input_ids=tokens).logits
        after = network(input_ids=changed).logits
    assert not torch.equal(before[:, 0], after[:, 0])


def test_the_same_weights_run_causally_with_transformers_causal_class() -> None:
    network = _model()
    causal = _causal_lm(network)
    tokens = _tokens()
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % MASK
    with torch.no_grad():
        logits = causal(input_ids=tokens).logits
        later = causal(input_ids=changed).logits
        bidirectional = network(input_ids=tokens).logits
        # transformers' own switch of the attention direction, on the port.
        switched = network.diffusion_head(
            network.encoder(input_ids=tokens, is_causal=True).last_hidden_state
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
    network = _model()
    network.set_attn_implementation(implementation)
    tokens = _tokens(batch=1, length=12)
    prefix = 8
    mask = _prefix_block_mask(12, prefix)
    with torch.no_grad():
        structured = network(input_ids=tokens, attention_mask=mask).logits
        as_integers = network(input_ids=tokens, attention_mask=mask.long()).logits
        as_floats = network(input_ids=tokens, attention_mask=mask.float()).logits
        causal_prefix = network.diffusion_head(
            network.encoder(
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
    network = _model()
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
    network = _model()
    tokens = _tokens(batch=2, length=12)
    mask = _prefix_block_mask(12, 8).expand(2, 1, 12, 12)
    with torch.no_grad():
        sdpa = network(input_ids=tokens, attention_mask=mask).logits
        network.set_attn_implementation("eager")
        eager = network(input_ids=tokens, attention_mask=mask).logits
    torch.testing.assert_close(sdpa, eager)


def test_a_structured_mask_is_refused_by_other_attention_backends() -> None:
    network = _model()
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
    network = _model()
    with pytest.raises(ValueError, match=message):
        network(input_ids=_tokens(), attention_mask=mask)


def test_padded_positions_do_not_reach_the_valid_ones() -> None:
    network = _model()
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
    network = _model()
    tokens = _tokens()
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, :4] = False
    with torch.no_grad():
        padded = network(input_ids=tokens, attention_mask=valid).logits
        alone = network(input_ids=tokens[1:, 4:]).logits
    torch.testing.assert_close(padded[1, 4:], alone[0])


def test_bf16_parameters_run() -> None:
    network = _model().to(torch.bfloat16)
    with torch.no_grad():
        logits = network(input_ids=_tokens()).logits
    assert logits.dtype == torch.bfloat16
    assert bool(torch.isfinite(logits).all())


def test_every_layer_is_called_as_a_module() -> None:
    network = _model()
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
    network = _model()
    network.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path)
    assert type(loaded) is NemotronLabsDiffusionModel
    assert loaded.config.to_diff_dict() == network.config.to_diff_dict()
    for key, value in network.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key


# --- the published configuration and names ----------------------------------


def test_the_network_has_the_published_names_exactly() -> None:
    network = _model()
    published = _published_names(network.config.num_hidden_layers)
    assert sorted(published) == sorted(network.state_dict())
    assert len(set(published)) == len(published)


def test_a_causal_nemotron_configuration_is_refused() -> None:
    # The network is bidirectional; causal attention is asked for per
    # call, through the attention structure, or with the causal-LM class.
    with pytest.raises(ValueError, match=r"is_causal=True is not supported"):
        NemotronLabsDiffusionConfig(is_causal=True)
    assert NemotronLabsDiffusionConfig(is_causal=False).is_causal is False


def test_the_configuration_reads_the_published_configuration() -> None:
    config = NemotronLabsDiffusionConfig(**NEMOTRON_8B_PUBLISHED)
    # Building it changes none of the published values it is given.
    default = NemotronLabsDiffusionConfig().to_dict()
    kept = config.to_dict()
    assert {k: kept[k] for k in default if k not in LOADING} == {
        k: v for k, v in default.items() if k not in LOADING
    }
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
        NemotronLabsDiffusionConfig(**{**NEMOTRON_8B_PUBLISHED, key: value})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dlm_paradigm", "block_diff"),
        ("dlm_paradigm", "autoregressive"),
        ("attention_bias", True),
        ("mlp_bias", True),
        ("sliding_window", 4096),
        ("new_option", 1),
    ],
)
def test_unsupported_published_options_are_refused(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        NemotronLabsDiffusionConfig(**{**NEMOTRON_8B_PUBLISHED, key: value})


def test_the_base_models_rotary_settings_are_read() -> None:
    # The Base models' configuration: 4096 positions and a YaRN factor of 0.25.
    rope = {**NEMOTRON_8B_PUBLISHED["rope_parameters"], "factor": 0.25}
    config = NemotronLabsDiffusionConfig(
        **{
            **NEMOTRON_8B_PUBLISHED,
            "max_position_embeddings": 4096,
            "rope_parameters": rope,
            "eos_token_id": 2,
        }
    )
    assert config.max_position_embeddings == 4096
    assert config.rope_parameters == rope


def test_the_causal_configuration_is_transformers_ministral3() -> None:
    network = _model()
    causal = _causal_lm(network).config
    assert type(causal) is Ministral3Config
    assert getattr(causal, "is_causal", True) is True
    assert causal.use_cache
    for key in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "rope_parameters",
        "pad_token_id",
        "eos_token_id",
        "tie_word_embeddings",
    ):
        assert getattr(causal, key) == getattr(network.config, key), key


# --- reading, saving, and the causal model from the published files ---------


def _same_weights(model: PreTrainedModel, other: PreTrainedModel) -> None:
    for key, value in other.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key


def test_from_pretrained_reads_the_published_layout(tmp_path: Path) -> None:
    _, reference = write_published(tmp_path / "published", "nemotron")
    # Refused if a tensor of the layout is missing or unexpected.
    model = read_complete(
        "nemotron-labs-diffusion-8b-instruct",
        tmp_path / "published",
        dtype=torch.float32,
    )
    assert not model.training
    assert type(model) is NemotronLabsDiffusionModel
    _same_weights(model, reference)
    tokens = _tokens()
    with torch.no_grad():
        assert torch.equal(
            model(input_ids=tokens).logits, reference(input_ids=tokens).logits
        )


def test_a_saved_port_holds_the_published_names_and_reads_back_bitwise(
    tmp_path: Path,
) -> None:
    published, _ = write_published(tmp_path / "published", "nemotron")
    model = AutoModel.from_pretrained(tmp_path / "published", dtype=torch.float32)
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert sorted(saved) == sorted(model.state_dict()) == sorted(published)
    reloaded, info = AutoModel.from_pretrained(
        tmp_path / "saved", output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    _same_weights(reloaded, model)
    batch = _tokens(batch=4)
    method = nemotron_diffusion_method(mask_token_id=MASK)
    losses = [
        method.loss(m, {"input_ids": batch}, torch.Generator().manual_seed(3)).loss
        for m in (model, reloaded)
    ]
    assert torch.equal(losses[0], losses[1])


def test_a_missing_and_an_added_tensor_are_reported(tmp_path: Path) -> None:
    # As for any model of transformers: loaded, with both named in the info.
    state, _ = write_published(tmp_path, "nemotron")
    del state["diffusion_head.weight"]
    state["encoder.extra.weight"] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors")
    _, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert set(info["missing_keys"]) == {"diffusion_head.weight"}
    assert set(info["unexpected_keys"]) == {"encoder.extra.weight"}


def test_the_autoregressive_mode_is_the_network_under_a_causal_structure(
    tmp_path: Path,
) -> None:
    _, reference = write_published(tmp_path / "published", "nemotron")
    assert isinstance(reference, NemotronLabsDiffusionModel)
    network = AutoModel.from_pretrained(tmp_path / "published", dtype=torch.float32)
    tokens = _tokens()
    length = tokens.shape[1]
    causal = torch.ones(length, length, dtype=torch.bool).tril()
    with torch.no_grad():
        expected = reference.diffusion_head(
            reference.encoder(input_ids=tokens, is_causal=True).last_hidden_state
        )
        logits = network(
            input_ids=tokens,
            attention_mask=causal.expand(tokens.shape[0], 1, length, length),
        ).logits
    assert torch.equal(logits, expected)


def test_every_size_is_a_port_name() -> None:
    names = {name for name in PORTS if name.startswith("nemotron-labs-diffusion-")}
    assert names == {
        f"nemotron-labs-diffusion-{size}-{kind}"
        for size in ("3b", "8b", "14b")
        for kind in ("base", "instruct")
    }
    for name in names:
        row = PORTS[name]
        assert row["repository"].startswith("nvidia/Nemotron-Labs-Diffusion-")
        assert re.fullmatch(r"[0-9a-f]{40}", row["revision"])
        assert row["model"] == "NemotronLabsDiffusionModel"


# --- the method, and the network bound to it --------------------------------


def test_the_method_has_the_published_structure() -> None:
    method = nemotron_diffusion_method()
    assert to_config(method.process) == to_config(
        MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 100)
    )
    assert to_config(method.parameterization) == to_config(SoftmaxParameterization())
    assert to_config(method.objective) == to_config(
        MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))
    )


def test_the_bound_port_trains_saves_and_takes_context(tmp_path: Path) -> None:
    model = _bound()
    network = model.network
    assert isinstance(network, NemotronLabsDiffusionModel)
    assert model.get_input_embeddings() is network.get_input_embeddings()
    assert set(network._no_split_modules or ()) >= {"Ministral3DecoderLayer"}
    clean = _tokens(batch=2, length=10)
    labels = clean.clone()
    labels[:, :4] = -100
    out = model(
        input_ids=clean, labels=labels, generator=torch.Generator().manual_seed(0)
    )
    out.loss.backward()
    assert math.isfinite(out.loss.item())
    network.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_type"] == "nemotron_labs_diffusion"


def test_the_bound_port_trains_in_bf16() -> None:
    model = _bound().to(torch.bfloat16)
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
    model = _bound()
    prompt = _tokens(batch=2, length=4)
    out = sampler.sample(
        model,
        prompt_ids=prompt,
        seq_len=8,
        generator=torch.Generator().manual_seed(0),
    )
    assert out.tokens.shape == (2, 8)
    assert torch.equal(out.tokens[:, :4], prompt)
