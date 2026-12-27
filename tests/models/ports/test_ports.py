"""The ports of published networks (LLaDA, Dream) at tiny sizes with random
weights: the network call, bidirectional attention, padding, the numerical
settings that the exactness against the publishers depends on, reading a
checkpoint in the published layout, saving and reading back, and the models
bound to their methods."""

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import AutoModel

from dlmkit.functional.masked import mdlm_weight
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    diffucoder_sampler,
    dream_method,
    dream_sampler,
    llada_method,
    llada_sampler,
)
from dlmkit.models import LLaDAModelLM, NemotronLabsDiffusionConfig
from dlmkit.models.dream._plain_configuration import DreamConfig
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.models.llada import _plain_modeling as modeling_llada
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.objectives import MDLMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import DreamSampler, LLaDASampler
from dlmkit.schedules import LogLinearInterpolatingSchedule, UniformTimeSampler
from dlmkit.types import DiffusionState
from tests.models.ports.complete_loading import (
    LISTS,
    IncompleteCheckpoint,
    check_complete,
    read_complete,
)

# Not used here: tests outside this directory import these names from this module.
from tests.models.ports.composed_ports import dream_config as _dream  # noqa: F401
from tests.models.ports.composed_ports import llada_config as _llada  # noqa: F401
from tests.models.ports.composed_ports import rename as _rename  # noqa: F401
from tests.models.ports.composed_ports import (
    write_published as _write_published,  # noqa: F401
)
from tests.support.published_checkpoints import CHECKPOINTS, made
from tests.support.published_layouts import (
    DREAM_7B_PUBLISHED,
    LLADA_8B_PUBLISHED,
    tiny_model,
    write_published,
)

# Not used here: tests of other directories import these names from this module.
from tests.support.published_layouts import (
    tiny_dream_published as _tiny_dream_published,  # noqa: F401
)
from tests.support.published_layouts import (
    tiny_llada_published as _tiny_llada_published,  # noqa: F401
)

PORTS = {row["name"]: row for row in CHECKPOINTS}

VOCAB = 64
MASK = 63

PORT_NETWORKS = ("llada", "dream")
CHECKPOINT_OF = {"llada": "llada-8b-instruct", "dream": "dream-v0-instruct-7b"}
METHODS: dict[str, Callable[..., DiffusionMethod]] = {
    "llada": llada_method,
    "dream": dream_method,
}


def _network(name: str, seed: int = 0, **options: Any) -> Any:
    return tiny_model(name, seed, **options)


def _bound(name: str) -> BoundMethod:
    return METHODS[name](mask_token_id=MASK).bind(_network(name))


def _tokens(batch: int = 2, length: int = 12, seed: int = 0) -> Tensor:
    return torch.randint(
        0, MASK, (batch, length), generator=torch.Generator().manual_seed(seed)
    )


# --- the network call -------------------------------------------------------


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_the_network_call_returns_logits_over_the_vocabulary(name: str) -> None:
    network = _network(name)
    tokens = _tokens()
    out = network(input_ids=tokens)
    assert out.logits.shape == (2, 12, VOCAB)
    assert network.reads_tokens and network.vocab_size == VOCAB
    with_time = network(input_ids=tokens, timestep=torch.tensor([0.3, 0.9])).logits
    assert torch.equal(out.logits, with_time)
    with pytest.raises(ValueError, match="latents was given"):
        network(input_ids=tokens, latents=torch.zeros(2, 12, 4))
    with pytest.raises(ValueError, match="needs input_ids"):
        network()


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_attention_is_bidirectional(name: str) -> None:
    network = _network(name)
    tokens = _tokens()
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % MASK
    with torch.no_grad():
        before, after = (
            network(input_ids=tokens).logits,
            network(input_ids=changed).logits,
        )
    # The first position sees the last token.
    assert not torch.equal(before[:, 0], after[:, 0])


def test_a_causal_dream_configuration_is_refused() -> None:
    # The port is bidirectional; causal attention is asked for per call,
    # through the attention structure.
    with pytest.raises(ValueError, match=r"is_causal=True is not supported"):
        DreamConfig(is_causal=True)
    assert DreamConfig(is_causal=False).is_causal is False


@pytest.mark.parametrize("config_class", [DreamConfig, NemotronLabsDiffusionConfig])
def test_a_saved_configuration_loads_and_a_causal_one_is_refused(
    config_class: type[DreamConfig] | type[NemotronLabsDiffusionConfig], tmp_path: Path
) -> None:
    config_class().save_pretrained(tmp_path)
    contents = json.loads((tmp_path / "config.json").read_text())
    assert contents["is_causal"] is False
    assert config_class.from_pretrained(tmp_path).is_causal is False
    (tmp_path / "config.json").write_text(json.dumps({**contents, "is_causal": True}))
    with pytest.raises(ValueError, match=r"is_causal=True is not supported"):
        config_class.from_pretrained(tmp_path)


def test_the_dream_check_detects_causal_attention() -> None:
    # The same check with transformers' causal masks: the earlier positions do
    # not change, so the check above would catch a silent return to causal
    # attention.
    network = _network("dream", shift_logits=False)
    # The configuration refuses it, so it is set on the built network.
    network.config.is_causal = True
    tokens = _tokens()
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % MASK
    with torch.no_grad():
        before, after = (
            network(input_ids=tokens).logits,
            network(input_ids=changed).logits,
        )
    assert torch.equal(before[:, :-1], after[:, :-1])


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_padded_positions_do_not_reach_the_valid_ones(name: str) -> None:
    network = _network(name)
    tokens = _tokens()
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, :4] = False
    other = tokens.clone()
    other[1, :4] = (other[1, :4] + 7) % MASK
    with torch.no_grad():
        logits = network(input_ids=tokens, attention_mask=valid).logits
        again = network(input_ids=other, attention_mask=valid.long()).logits
        unpadded = network(input_ids=tokens[:1]).logits
    # Every valid position, the first one of the padded row included (Dream
    # keeps the network's own output there instead of a padded query's).
    assert torch.equal(logits[1, 4:], again[1, 4:])
    assert torch.isfinite(logits).all()
    # A row without padding is computed as without a mask (up to the
    # attention kernel, which may differ with a mask).
    torch.testing.assert_close(logits[:1], unpadded)


def test_dream_counts_positions_from_the_first_valid_token() -> None:
    network = _network("dream")
    tokens = _tokens(batch=1, length=8)
    padded = torch.cat([torch.zeros(1, 3, dtype=torch.long), tokens], dim=1)
    valid = torch.cat([torch.zeros(1, 3), torch.ones(1, 8)], dim=1).bool()
    with torch.no_grad():
        alone = network(input_ids=tokens).logits
        left_padded = network(input_ids=padded, attention_mask=valid).logits
    # The valid tokens get the positions 0 .. 7 as without padding; only the
    # sums inside the attention over more (masked) keys may differ in the
    # last bits.
    torch.testing.assert_close(left_padded[:, 3:], alone, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_a_left_padded_row_gives_the_logits_of_the_sequence_alone(name: str) -> None:
    network = _network(name)
    tokens = _tokens(batch=2, length=10)
    # Row 1 is row 0's last seven tokens, left-padded with three tokens that
    # differ from row 0's first three.
    padded = tokens.clone()
    padded[1, 3:] = tokens[0, 3:]
    padded[1, :3] = (tokens[0, :3] + 5) % MASK
    valid = torch.ones(2, 10, dtype=torch.bool)
    valid[1, :3] = False
    with torch.no_grad():
        batch = network(input_ids=padded, attention_mask=valid).logits
        alone = network(input_ids=tokens[:1, 3:]).logits
    torch.testing.assert_close(batch[1, 3:], alone[0], rtol=1e-5, atol=1e-5)


def test_dream_keeps_each_rows_first_valid_output() -> None:
    network = _network("dream")
    tokens = _tokens()
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, :4] = False
    with torch.no_grad():
        shifted = network(input_ids=tokens, attention_mask=valid).logits
        network.config.shift_logits = False
        raw = network(input_ids=tokens, attention_mask=valid).logits
    # Row 0 has no padding: position 0 keeps its own output, the rest are
    # shifted by one. Row 1: its first valid position (4) keeps its own
    # output, the later ones are shifted.
    assert torch.equal(shifted[0, 0], raw[0, 0])
    assert torch.equal(shifted[0, 1:], raw[0, :-1])
    assert torch.equal(shifted[1, 4], raw[1, 4])
    assert torch.equal(shifted[1, 5:], raw[1, 4:-1])


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_a_left_padded_prompt_completion_batch_trains(name: str) -> None:
    model = _bound(name)
    tokens = _tokens(batch=2, length=12)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, :4] = False
    labels = tokens.clone()
    labels[~valid] = -100
    labels[0, :3] = -100
    labels[1, 4:6] = -100
    seen: dict[str, Tensor] = {}
    model.network.register_forward_hook(
        lambda module, args, kwargs, output: seen.update(noisy=kwargs["input_ids"]),
        with_kwargs=True,
    )
    out = model(
        input_ids=tokens,
        attention_mask=valid,
        labels=labels,
        generator=torch.Generator().manual_seed(0),
    )
    out.loss.backward()
    assert math.isfinite(out.loss.item())
    # Padding and prompts stay clean.
    clean = ~valid | (labels == -100)
    assert torch.equal(seen["noisy"][clean], tokens[clean])
    # A target at the first valid position of the padded row is predicted
    # from the row's own output there.
    state_t = torch.full((2,), 0.5)
    noisy = tokens.clone()
    noisy[1, 4] = MASK
    with torch.no_grad():
        batch = model.predict(DiffusionState(x=noisy, t=state_t, attention_mask=valid))
        alone = model.predict(DiffusionState(x=noisy[1:, 4:], t=state_t[:1]))
    assert batch.log_probs is not None and alone.log_probs is not None
    torch.testing.assert_close(
        batch.log_probs[1, 4:], alone.log_probs[0], rtol=1e-5, atol=1e-5
    )


def test_dream_shifts_its_outputs_to_their_positions() -> None:
    network = _network("dream")
    tokens = _tokens()
    with torch.no_grad():
        shifted = network(input_ids=tokens).logits
        network.config.shift_logits = False
        raw = network(input_ids=tokens).logits
    assert torch.equal(shifted[:, 0], raw[:, 0])
    assert torch.equal(shifted[:, 1:], raw[:, :-1])


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_bf16_parameters_run(name: str) -> None:
    network = _network(name).to(torch.bfloat16)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[0, :3] = False
    with torch.no_grad():
        logits = network(input_ids=_tokens(), attention_mask=valid).logits
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()


# --- the numerical settings of LLaDA ----------------------------------------


def test_llada_builds_its_rotary_table_on_the_cpu_in_float32() -> None:
    network = _network("llada")
    config = network.config
    sin, cos = network.rotary_table(10, torch.device("cpu"))
    dim = config.d_model // config.n_heads
    assert sin.shape == cos.shape == (1, 1, 10, dim)
    assert sin.dtype == cos.dtype == torch.float32
    exponents = torch.arange(0, dim, 2, dtype=torch.float64) / dim
    angles = torch.outer(
        torch.arange(10, dtype=torch.float64), 1.0 / config.rope_theta**exponents
    )
    angles = torch.cat((angles, angles), dim=-1)
    torch.testing.assert_close(sin[0, 0].double(), angles.sin(), rtol=0, atol=1e-6)
    torch.testing.assert_close(cos[0, 0].double(), angles.cos(), rtol=0, atol=1e-6)
    # The table covers the published length and is cut to the input's.
    full, _ = network.rotary_table(config.max_position_embeddings, torch.device("cpu"))
    assert torch.equal(full[:, :, :10], sin)
    longer, _ = network.rotary_table(config.max_position_embeddings + 5, "cpu")
    assert longer.shape[2] == config.max_position_embeddings + 5


def test_llada_rotates_in_float32_with_bf16_parameters() -> None:
    network = _network("llada").to(torch.bfloat16)
    attention = network.model.transformer.blocks[0]
    sin, cos = network.rotary_table(6, torch.device("cpu"))
    x = torch.randn(1, 4, 6, 8, generator=torch.Generator().manual_seed(0))
    x = x.to(torch.bfloat16)
    expected = x.float() * cos + torch.cat((-x[..., 4:], x[..., :4]), -1).float() * sin
    assert torch.equal(attention.rotate(x, sin, cos), expected.to(torch.bfloat16))
    attention.full_precision = False
    rounded = x * cos.to(x.dtype) + torch.cat((-x[..., 4:], x[..., :4]), -1) * sin.to(
        x.dtype
    )
    assert torch.equal(attention.rotate(x, sin, cos), rounded)


def _flags() -> tuple[bool, ...]:
    return (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
        torch.backends.cuda.cudnn_sdp_enabled(),
    )


def test_the_exact_kernel_excludes_the_memory_efficient_backend_and_restores_the_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sequential calls only: the flags are process-wide while an attention
    # call runs (other threads would see them), and restored after it.
    network = _network("llada")
    assert network.config.exact_attention_kernel
    seen: list[tuple[bool, ...]] = []
    attention = F.scaled_dot_product_attention

    def recording(*args: Any, **kwargs: Any) -> Tensor:
        seen.append(_flags())
        return attention(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording)
    before = _flags()
    assert before == (True, True, True, True)
    with torch.no_grad():
        network(input_ids=_tokens())
    assert seen == [(True, False, True, True)] * network.config.num_hidden_layers
    assert _flags() == before


def test_without_the_exact_kernel_the_flags_are_never_touched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network = _network("llada", exact_attention_kernel=False)

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("sdpa_kernel was called")

    monkeypatch.setattr(modeling_llada, "sdpa_kernel", refuse)
    seen: list[tuple[bool, ...]] = []
    attention = F.scaled_dot_product_attention

    def recording(*args: Any, **kwargs: Any) -> Tensor:
        seen.append(_flags())
        return attention(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording)
    before = _flags()
    with torch.no_grad():
        network(input_ids=_tokens())
    assert seen == [before] * network.config.num_hidden_layers


def test_llada_turns_key_padding_into_an_additive_bias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network = _network("llada").to(torch.bfloat16)
    masks: list[Tensor | None] = []
    attention = F.scaled_dot_product_attention

    def recording(*args: Any, **kwargs: Any) -> Tensor:
        masks.append(kwargs.get("attn_mask"))
        return attention(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, :4] = False
    with torch.no_grad():
        network(input_ids=_tokens(), attention_mask=torch.ones(2, 12))
        assert masks[-1] is None
        network(input_ids=_tokens(), attention_mask=valid)
    bias = masks[-1]
    assert bias is not None and bias.dtype == torch.bfloat16
    # A key bias, broadcast over the queries.
    assert bias.shape == (2, 1, 1, 12)
    lowest = torch.finfo(torch.bfloat16).min
    assert bool((bias[1, :, :, :4] == lowest).all())
    assert bool((bias[1, :, :, 4:] == 0).all()) and bool((bias[0] == 0).all())


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"d_model": 30}, "even per-head dimension"),
        ({"n_kv_heads": 3}, "must divide"),
        ({"mask_token_id": VOCAB}, "mask_token_id"),
        ({"exact_attention_kernel": 1}, "exact_attention_kernel"),
        ({"rope_theta": 0.0}, "rope_theta"),
    ],
)
def test_llada_configuration_rejects_bad_values(
    options: dict[str, Any], message: str
) -> None:
    sizes: dict[str, Any] = {
        "vocab_size": VOCAB,
        "embedding_size": VOCAB,
        "d_model": 32,
        "mlp_hidden_size": 48,
        "n_layers": 2,
        "n_heads": 4,
        "mask_token_id": MASK,
    }
    with pytest.raises((TypeError, ValueError), match=message):
        LLaDAConfig(**{**sizes, **options})


# --- the published layout ---------------------------------------------------


def _llada_published_names(layers: int) -> list[str]:
    """The tensor names of a published LLaDA checkpoint."""
    names = [
        "model.transformer.wte.weight",
        "model.transformer.ln_f.weight",
        "model.transformer.ff_out.weight",
    ]
    for i in range(layers):
        names += [
            f"model.transformer.blocks.{i}.{part}.weight"
            for part in (
                "q_proj",
                "k_proj",
                "v_proj",
                "attn_out",
                "attn_norm",
                "ff_norm",
                "ff_proj",
                "up_proj",
                "ff_out",
            )
        ]
    return names


def test_the_llada_network_has_the_published_names_exactly() -> None:
    network = _network("llada")
    published = _llada_published_names(network.config.n_layers)
    assert sorted(published) == sorted(network.state_dict())
    assert len(set(published)) == len(published)


def _same_weights(model: torch.nn.Module, other: torch.nn.Module) -> None:
    for key, value in other.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_from_pretrained_reads_the_published_layout(tmp_path: Path, name: str) -> None:
    _, reference = write_published(tmp_path / "published", name)
    model = read_complete(
        CHECKPOINT_OF[name], tmp_path / "published", dtype=torch.float32
    )
    assert not model.training
    assert type(model) is type(reference)
    _same_weights(model, reference)
    tokens = _tokens()
    with torch.no_grad():
        assert torch.equal(
            model(input_ids=tokens).logits, reference(input_ids=tokens).logits
        )


@pytest.mark.parametrize("change", ["missing", "unexpected", "mismatched"])
@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_an_incomplete_checkpoint_is_refused_by_the_comparisons_reading(
    tmp_path: Path, name: str, change: str
) -> None:
    # The tests on the published weights read with ``read_complete``.
    state, _ = write_published(tmp_path, name)
    changed = sorted(state)[0]
    if change == "missing":
        del state[changed]
    elif change == "unexpected":
        changed = "model.extra.weight"
        state[changed] = torch.zeros(2)
    else:
        state[changed] = torch.zeros(2, 2)
    save_file(state, tmp_path / "model.safetensors")
    options = {"ignore_mismatched_sizes": True} if change == "mismatched" else {}
    with pytest.raises(IncompleteCheckpoint, match=re.escape(changed)) as caught:
        read_complete(CHECKPOINT_OF[name], tmp_path, **options)
    assert f"{change}_keys" in str(caught.value)


def test_absent_loading_information_is_not_complete() -> None:
    with pytest.raises(IncompleteCheckpoint, match="error_msgs"):
        check_complete({"missing_keys": (), "unexpected_keys": ()})
    check_complete(dict.fromkeys(LISTS, ()))


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_a_port_returns_the_loading_info_when_asked(tmp_path: Path, name: str) -> None:
    # transformers' contract for output_loading_info=True: (model, info).
    _, reference = write_published(tmp_path / "published", name)
    model, info = AutoModel.from_pretrained(
        tmp_path / "published", output_loading_info=True
    )
    assert type(model) is type(reference)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    alone = AutoModel.from_pretrained(tmp_path / "published", output_loading_info=False)
    assert type(alone) is type(reference)


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_a_saved_port_holds_the_published_names_and_reads_back_bitwise(
    tmp_path: Path, name: str
) -> None:
    published, _ = write_published(tmp_path / "published", name)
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
    method = METHODS[name](mask_token_id=MASK)
    losses = [
        method.loss(m, {"input_ids": batch}, torch.Generator().manual_seed(3)).loss
        for m in (model, reloaded)
    ]
    assert torch.equal(losses[0], losses[1])


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_a_missing_and_an_unknown_tensor_are_reported(
    tmp_path: Path, name: str
) -> None:
    # As for any model of transformers: loaded, with both named in the info.
    state, _ = write_published(tmp_path, name)
    dropped = sorted(state)[0]
    del state[dropped]
    state["model.extra.weight"] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors")
    _, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert set(info["missing_keys"]) == {dropped}
    assert set(info["unexpected_keys"]) == {"model.extra.weight"}


@pytest.mark.parametrize(
    ("config_class", "published", "key", "value"),
    [
        (LLaDAConfig, LLADA_8B_PUBLISHED, "alibi", True),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "include_bias", True),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "weight_tying", True),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "block_type", "sequential"),
        (DreamConfig, DREAM_7B_PUBLISHED, "use_sliding_window", True),
        (DreamConfig, DREAM_7B_PUBLISHED, "rope_scaling", {"x": 1}),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "attention_dropout", 0.1),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "residual_dropout", 0.1),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "embedding_dropout", 0.1),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "clip_qkv", 8.0),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "new_option", 1),
        (DreamConfig, DREAM_7B_PUBLISHED, "new_option", 1),
    ],
)
def test_unsupported_published_options_are_refused(
    config_class: Any,
    published: dict[str, Any],
    key: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match=key):
        config_class(**{**published, key: value})


def test_the_configurations_read_what_the_ports_implement() -> None:
    llada = LLaDAConfig(**LLADA_8B_PUBLISHED)
    assert (llada.hidden_size, llada.num_hidden_layers, llada.vocab_size) == (
        4096,
        32,
        126464,
    )
    # Dream's attention dropout is implemented by transformers' Qwen2.
    dream = DreamConfig(**{**DREAM_7B_PUBLISHED, "attention_dropout": 0.1})
    assert dream.attention_dropout == 0.1
    # Fields that do not change the network are accepted and ignored.
    config_class: Any
    for config_class, published, key, value in (
        (LLaDAConfig, LLADA_8B_PUBLISHED, "precision", "fp32"),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "init_fn", "normal"),
        (LLaDAConfig, LLADA_8B_PUBLISHED, "flash_attention", True),
        (DreamConfig, DREAM_7B_PUBLISHED, "torch_dtype", "float32"),
        (DreamConfig, DREAM_7B_PUBLISHED, "use_cache", True),
    ):
        config_class(**{**published, key: value})


def test_the_real_weight_tests_fail_for_a_missing_model_once_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.models.ports.test_published_ports import WEIGHTS_VARIABLE, _weights

    monkeypatch.delenv(WEIGHTS_VARIABLE, raising=False)
    with pytest.raises(pytest.skip.Exception):
        _weights("llada-8b-instruct")
    monkeypatch.setenv(WEIGHTS_VARIABLE, str(tmp_path))
    with pytest.raises(pytest.fail.Exception, match="llada-8b-instruct"):
        _weights("llada-8b-instruct")
    (tmp_path / "llada-8b-instruct").mkdir()
    (tmp_path / "llada-8b-instruct" / "config.json").write_text("{}")
    assert _weights("llada-8b-instruct") == tmp_path / "llada-8b-instruct"


# --- published models that share a port's network ---------------------------

# What each published repository's config.json differs in from the sibling
# whose port it uses (LLaDA-8B-Instruct, Dream-v0-Instruct-7B), at the pinned
# revisions; every difference is a field that does not change the network.
SIBLING_CONFIG_DIFFERENCES: dict[str, dict[str, Any]] = {
    "llada-8b-base": {},
    "llada-1.5": {},
    "dream-v0-base-7b": {},
    "diffucoder-7b-base": {"torch_dtype": "float16", "transformers_version": "4.53.0"},
    "diffucoder-7b-instruct": {"transformers_version": "4.51.3", "use_cache": False},
    "diffucoder-7b-cpgrpo": {"transformers_version": "4.52.0.dev0"},
}


LLADA_AND_DREAM_PORTS = {
    "llada-8b-base",
    "llada-8b-instruct",
    "llada-1.5",
    "dream-v0-base-7b",
    "dream-v0-instruct-7b",
    "diffucoder-7b-base",
    "diffucoder-7b-instruct",
    "diffucoder-7b-cpgrpo",
}


def test_the_ports_name_the_published_repositories_at_full_revisions() -> None:
    assert set(PORTS) >= LLADA_AND_DREAM_PORTS
    for name, row in PORTS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", row["revision"]), name
    for name in LLADA_AND_DREAM_PORTS:
        # The name is the repository's, in lower case.
        assert PORTS[name]["repository"].split("/")[1].lower() == name
    assert PORTS["llada-1.5"]["repository"] == "GSAI-ML/LLaDA-1.5"
    assert PORTS["diffucoder-7b-cpgrpo"]["repository"] == "apple/DiffuCoder-7B-cpGRPO"


@pytest.mark.parametrize("name", sorted(SIBLING_CONFIG_DIFFERENCES))
def test_models_sharing_a_network_have_the_siblings_configuration(name: str) -> None:
    llada = name.startswith("llada")
    config_class: Any = LLaDAConfig if llada else DreamConfig
    sibling = LLADA_8B_PUBLISHED if llada else DREAM_7B_PUBLISHED
    differences = SIBLING_CONFIG_DIFFERENCES[name]
    own = config_class(**{**sibling, **differences}).to_dict()
    shared = config_class(**sibling).to_dict()
    # Read as they are, and saved; none of them is a setting of the network.
    ignored = {"dtype" if key == "torch_dtype" else key for key in differences}
    assert {key: value for key, value in own.items() if key not in ignored} == {
        key: value for key, value in shared.items() if key not in ignored
    }
    assert PORTS[name]["model"] == ("LLaDAModelLM" if llada else "DreamModel")


@pytest.mark.parametrize("name", sorted(LLADA_AND_DREAM_PORTS))
def test_every_port_name_has_its_method_and_sampler(name: str) -> None:
    family = "llada" if name.startswith("llada") else "dream"
    network = _network(family)
    row = PORTS[name]
    assert type(network).__name__ == row["model"]
    objective = made(row["method"], network).objective
    assert to_config(objective) == to_config(METHODS[family]().objective)
    expected = {
        "llada": LLaDASampler(),
        "dream": DreamSampler(),
        "diffucoder": DreamSampler(eps=1e-12),
    }[name.split("-")[0]]
    assert to_config(made(row["sampler"], network)) == to_config(expected)


def test_the_diffucoder_sampler_is_the_diffucoder_routine() -> None:
    # DiffuCoder's copy of Dream's routine always ends its time grid at 1e-12,
    # whatever eps it is given; the rest of its defaults are Dream's.
    assert to_config(diffucoder_sampler()) == to_config(DreamSampler(eps=1e-12))


# --- the methods, and the models bound to them ------------------------------


def test_the_defaults_have_the_published_structure() -> None:
    llada = LLaDAConfig()
    assert llada.max_position_embeddings == 4096
    dream = DreamConfig()
    published = DreamConfig(**DREAM_7B_PUBLISHED)
    assert dream.rope_parameters == published.rope_parameters
    assert dream.rope_parameters == {
        "rope_type": "default",
        "rope_theta": 1_000_000.0,
    }
    assert dream.max_position_embeddings == 131072
    for method, mask in ((llada_method(), 126336), (dream_method(), 151666)):
        assert to_config(method.process) == to_config(
            MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask)
        )
        assert to_config(method.parameterization) == to_config(
            SoftmaxParameterization()
        )
        assert to_config(method.objective) == to_config(
            MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))
        )
        assert method.time_input == "t"
    # The default samplers are the publishers' routines' defaults.
    assert to_config(llada_sampler()) == to_config(LLaDASampler())
    assert to_config(dream_sampler()) == to_config(DreamSampler())


def test_the_fine_tuning_loss_is_llada_s() -> None:
    # LLaDA's loss: mask ratio t (uniform on [1e-3, 1]), each token masked
    # with probability t, cross-entropy over the whole vocabulary divided by
    # t, summed and divided by the number of tokens.
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    t = torch.tensor([1e-3, 0.25, 0.5, 1.0])
    assert torch.equal(schedule.one_minus_alpha(t), t)
    # Up to the float32 rounding of 1 - alpha(t), which the weight computes.
    torch.testing.assert_close(
        mdlm_weight(schedule.alpha(t), schedule.alpha_prime(t)),
        1 / t,
        rtol=1e-4,
        atol=0,
    )
    model = _bound("llada")
    seen: dict[str, Tensor] = {}

    def keep(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
        seen.update(
            noisy=kwargs["input_ids"], t=kwargs["timestep"], logits=output.logits
        )

    model.network.register_forward_hook(keep, with_kwargs=True)
    clean = _tokens(batch=4, length=16)
    loss = model(input_ids=clean, generator=torch.Generator().manual_seed(5)).loss
    masked = seen["noisy"] == MASK
    assert bool(masked.any())
    nll = F.cross_entropy(
        seen["logits"][masked].float(), clean[masked], reduction="none"
    )
    expected = (
        nll / seen["t"][:, None].expand_as(masked)[masked]
    ).sum() / clean.numel()
    torch.testing.assert_close(loss, expected, rtol=1e-4, atol=0)


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_the_bound_ports_train_save_and_take_context(tmp_path: Path, name: str) -> None:
    model = _bound(name)
    network = model.network
    assert isinstance(network, LLaDAModelLM | DreamModel)
    assert model.get_input_embeddings() is network.get_input_embeddings()
    clean = _tokens(batch=2, length=10)
    labels = clean.clone()
    labels[:, :4] = -100
    out = model(
        input_ids=clean, labels=labels, generator=torch.Generator().manual_seed(0)
    )
    out.loss.backward()
    assert math.isfinite(out.loss.item())
    network.save_pretrained(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["model_type"] == type(network.config).model_type


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_the_bound_ports_train_in_bf16(name: str) -> None:
    model = _bound(name).to(torch.bfloat16)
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


def test_llada_supports_gradient_checkpointing() -> None:
    model = _bound("llada")
    network = model.network
    assert isinstance(network, LLaDAModelLM)
    model.train()
    batch = _tokens(batch=2, length=10)
    plain = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
    plain.backward()
    grads = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    model.zero_grad()
    network.activation_checkpointing_enable({"use_reentrant": False})
    checkpointed = model(
        input_ids=batch, generator=torch.Generator().manual_seed(0)
    ).loss
    checkpointed.backward()
    assert torch.equal(plain, checkpointed)
    for name, grad in grads.items():
        torch.testing.assert_close(model.get_parameter(name).grad, grad)


@pytest.mark.parametrize("name", PORT_NETWORKS)
def test_every_layer_is_called_as_a_module(name: str) -> None:
    # Adapters (PEFT) and offloading hooks wrap modules; a layer whose weight
    # were read directly would bypass them.
    network = _network(name)
    called: set[str] = set()
    for module_name, module in network.named_modules():
        if isinstance(module, torch.nn.Linear | torch.nn.Embedding):
            module.register_forward_hook(
                lambda *_, module_name=module_name: called.add(module_name)
            )
    with torch.no_grad():
        network(input_ids=_tokens())
    expected = {
        module_name
        for module_name, module in network.named_modules()
        if isinstance(module, torch.nn.Linear | torch.nn.Embedding)
    }
    assert called == expected


def test_the_ports_are_registered_with_the_auto_classes(tmp_path: Path) -> None:
    for name in PORT_NETWORKS:
        network = _network(name)
        network.save_pretrained(tmp_path / name)
        loaded = AutoModel.from_pretrained(tmp_path / name)
        assert type(loaded) is type(network)
        assert loaded.config.to_diff_dict() == network.config.to_diff_dict()


def test_llada_padding_bias_is_float32_whatever_the_default_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network = _network("llada").double()
    biases: list[Tensor | None] = []
    block = network.model.transformer.blocks[0]
    forward = block.forward

    def recording(
        hidden: Tensor, sin: Tensor, cos: Tensor, bias: Tensor | None
    ) -> Tensor:
        biases.append(bias)
        return forward(hidden, sin, cos, bias)

    monkeypatch.setattr(block, "forward", recording)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[1, :4] = False
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.no_grad():
            network(input_ids=_tokens(), attention_mask=valid)
    finally:
        torch.set_default_dtype(default)
    bias = biases[-1]
    assert bias is not None and bias.dtype == torch.float32
    assert bool((bias[1, ..., :4] == torch.finfo(torch.float32).min).all())
