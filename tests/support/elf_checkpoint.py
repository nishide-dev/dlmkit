"""A small checkpoint in the layout of ``embedded-language-flows/ELF-B-owt-torch``
with seeded random weights, the model with the same weights, and a small random
T5 encoder saved locally.

- ``config.yml``: a dump of the training settings (the published values below,
  with a small network's and a small encoder's names);
- ``checkpoint_95085``: the training state, of which ``ema_params1`` is the
  moving average of the weights.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch import Tensor, nn
from transformers.models.t5.configuration_t5 import T5Config
from transformers.models.t5.modeling_t5 import T5EncoderModel

from dlmkit.models.elf import _plain_conversion
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_modeling import ELF
from tests.support.bits import assert_same_bits
from tests.support.copies import on_copies

PUBLISHED: dict[str, Any] = {
    "data_path": "embedded-language-flows/openwebtext-t5",
    "max_length": 1024,
    "encoder_model_name": "t5-small",
    "latent_mean": 0.0,
    "latent_std": 0.2,
    "model": "ELF-B",
    "bottleneck_dim": 128,
    "num_time_tokens": 4,
    "num_self_cond_cfg_tokens": 4,
    "num_model_mode_tokens": 4,
    "denoiser_p_mean": -1.5,
    "denoiser_p_std": 0.8,
    "denoiser_noise_scale": 2.0,
    "t_eps": 0.05,
    "time_schedule": "logit_normal",
    "decoder_prob": 0.2,
    "decoder_noise_scale": 5.0,
    "decoder_p_mean": 0.8,
    "decoder_p_std": 0.8,
    "self_cond_prob": 0.5,
    "epochs": 5,
    "global_batch_size": 512,
    "blr": 0.001,
    "weight_decay": 0.0,
    "warmup_epochs": 0.5,
    "warmup_steps": -1,
    "optimizer": "muon",
    "ema_decay1": 0.9999,
    "sampling_configs_path": "src/configs/sampling_configs/uncond_sampling_configs.yml",
    "num_samples": 1000,
    "log_freq": 100,
    "save_freq": 1,
    "save_last_freq": 1,
    "eval_freq": 1,
    "output_dir": "outputs/elf_b-owt_torch",
    "resume": None,
    "use_wandb": True,
    "wandb_project": "elf",
    "wandb_entity": None,
    "wandb_run_name": "elf_b-owt",
    "seed": 42,
    "hf_repo_id": None,
}
"""The ``config.yml`` of ``embedded-language-flows/ELF-B-owt-torch`` at
revision ``146f84133c1389bfd4ef47f14ec7a955da22faa7``."""

ENCODER: dict[str, Any] = {
    "vocab_size": 64,
    "d_model": 16,
    "d_kv": 4,
    "d_ff": 32,
    "num_layers": 2,
    "num_heads": 4,
    "dropout_rate": 0.1,
}
VOCAB = 60
WIDTH = ENCODER["d_model"]
SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
FIELDS: dict[str, Any] = {
    **SIZES,
    "vocab_size": VOCAB,
    "max_position_embeddings": 16,
    "bottleneck_dim": 8,
}

KERNELS = {
    "decode_proj.weight": "proj_kernel",
    "unembedding.weight": "unembed_kernel",
}
"""The two names that are not the publisher's, whose values are transposed."""


def shapes(
    *, layers: int, width: int, heads: int, dim: int, bottleneck: int, vocab: int
) -> dict[str, tuple[int, ...]]:
    """The names and shapes of the published checkpoint, written out from its
    header, at any size."""
    inner = int(4 * width * 2 / 3)
    block = {
        "attn.k_norm.weight": (width // heads,),
        "attn.proj.bias": (width,),
        "attn.proj.weight": (width, width),
        "attn.q_norm.weight": (width // heads,),
        "attn.qkv.bias": (3 * width,),
        "attn.qkv.weight": (3 * width, width),
        "mlp.w12.bias": (2 * inner,),
        "mlp.w12.weight": (2 * inner, width),
        "mlp.w3.bias": (width,),
        "mlp.w3.weight": (width, inner),
        "norm1.weight": (width,),
        "norm2.weight": (width,),
    }
    embedder = {
        "mlp_0.bias": (width,),
        "mlp_0.weight": (width, 256),
        "mlp_2.bias": (width,),
        "mlp_2.weight": (width, width),
    }
    return {
        **{f"blocks.{i}.{n}": s for i in range(layers) for n, s in block.items()},
        "final_layer.linear.bias": (dim,),
        "final_layer.linear.weight": (dim, width),
        "final_layer.norm_final.weight": (width,),
        "mode_tokens": (1, 4, width),
        "proj_bias": (dim,),
        "proj_kernel": (width, dim),
        **{f"self_cond_cfg_embedder.{n}": s for n, s in embedder.items()},
        "self_cond_cfg_tokens": (1, 4, width),
        "self_cond_proj.bias": (dim,),
        "self_cond_proj.weight": (dim, 2 * dim),
        "t_emb_tokens": (1, 4, width),
        **{f"t_embedder.{n}": s for n, s in embedder.items()},
        "text_proj.proj1.weight": (bottleneck, dim),
        "text_proj.proj2.bias": (width,),
        "text_proj.proj2.weight": (width, bottleneck),
        "unembed_bias": (vocab,),
        "unembed_kernel": (dim, vocab),
    }


SMALL = shapes(layers=2, width=32, heads=2, dim=WIDTH, bottleneck=8, vocab=VOCAB)

_RECORDED = {
    "t_emb_tokens": "network.backbone.time_tokens",
    "self_cond_cfg_tokens": "network.backbone.guidance_tokens",
    "mode_tokens": "network.backbone.mode_tokens",
    "final_layer.norm_final.weight": "network.final_layer.norm.weight",
    "proj_bias": "network.decode_proj.bias",
    "proj_kernel": "network.decode_proj.weight",
    "unembed_bias": "representation.unembedding.bias",
    "unembed_kernel": "representation.unembedding.weight",
}


def _recorded_published_name(name: str) -> str:
    """The name of a published tensor in the recorded reference weights
    (``network.`` and ``representation.``)."""
    if name in _RECORDED:
        return _RECORDED[name]
    if name.startswith("blocks."):
        return f"network.backbone.{name}"
    for theirs, ours in (
        ("t_embedder.mlp_", "time_embedder.mlp."),
        ("self_cond_cfg_embedder.mlp_", "guidance_embedder.mlp."),
    ):
        if name.startswith(theirs):
            return f"network.backbone.{ours}{name.removeprefix(theirs)}"
    return f"network.{name}"


def recorded_name(name: str) -> str:
    """The name of a tensor of :class:`ELF` in the recorded reference weights."""
    if name.startswith("encoder."):
        return f"representation.{name}"
    return _recorded_published_name(KERNELS.get(name, name))


def random_tensors(seed: int) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        name: torch.randn(shape, generator=generator) * 0.3
        for name, shape in SMALL.items()
    }


def save_encoder(directory: Path) -> T5EncoderModel:
    """A T5 encoder with random weights, saved as a pretrained one is."""
    torch.manual_seed(1)
    encoder = T5EncoderModel(T5Config(**ENCODER)).eval()
    encoder.save_pretrained(directory)
    return encoder


def model(tensors: dict[str, Tensor], encoder: Path) -> ELF:
    """:class:`ELF` with the published tensors and the encoder, loaded here and
    not by the conversion."""
    built = ELF(ELFConfig(encoder=ENCODER, encoder_source=str(encoder), **FIELDS))
    missing, unexpected = built.load_state_dict(
        {
            {theirs: ours for ours, theirs in KERNELS.items()}.get(name, name): (
                value.t() if name in KERNELS.values() else value
            )
            for name, value in tensors.items()
        },
        strict=False,
    )
    assert not unexpected
    assert missing and all(name.startswith("encoder.") for name in missing)
    built.load_referenced_weights()
    return built.eval()


def checkpoint(tensors: dict[str, Tensor]) -> dict[str, Any]:
    """The training state around the moving average; ``params`` has other
    values."""
    return {
        "params": random_tensors(99),
        "ema_params1": tensors,
        "opt_state": {"state": {}, "param_groups": [{"lr": 1e-4, "use_muon": True}]},
        "lr_scheduler": None,
        "step": 95085,
        "epoch": 5,
        "dropout_rng": None,
        "grad_accum_buffers": {},
    }


def settings(**changes: Any) -> dict[str, Any]:
    return {
        **PUBLISHED,
        "model": "ELF-tiny",
        "encoder_model_name": "t5-tiny",
        "max_length": 16,
        "bottleneck_dim": 8,
        **changes,
    }


def write(directory: Path, tensors: dict[str, Tensor], **changes: Any) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.yml").write_text(yaml.safe_dump(settings(**changes)))
    torch.save(checkpoint(tensors), directory / "checkpoint_95085")


def know_the_small_names(monkeypatch: pytest.MonkeyPatch, encoder: Path) -> None:
    """Add the names ``ELF-tiny`` and ``t5-tiny`` to the conversion's tables of
    sizes, which the publisher's file does not state."""
    monkeypatch.setitem(_plain_conversion._MODELS, "ELF-tiny", SIZES)
    monkeypatch.setitem(
        _plain_conversion._ENCODERS,
        "t5-tiny",
        {
            "encoder": ENCODER,
            "encoder_source": str(encoder),
            "encoder_revision": None,
            "vocab_size": VOCAB,
        },
    )


def calls(dtype: torch.dtype = torch.float32) -> Iterator[dict[str, Any]]:
    """Calls of the network: with rows of both modes, padded, and without a
    self-conditioning input."""
    generator = torch.Generator().manual_seed(3)
    batch, length = 3, 10
    call: dict[str, Any] = {
        "latents": torch.randn(batch, length, WIDTH, generator=generator).to(dtype),
        "timestep": torch.tensor([0.2, 0.7, 0.0]),
        "guidance_scale": torch.tensor([0.5, 3.0, 1.0]),
        "decode": torch.tensor([False, False, True]),
    }
    yield call
    condition = torch.randn(batch, length, WIDTH, generator=generator).to(dtype)
    yield call | {"self_condition": condition}
    padding = torch.ones(batch, length, dtype=torch.long)
    padding[1, 6:] = 0
    yield call | {"self_condition": condition, "attention_mask": padding}


def tokens() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(4)
    ids = torch.randint(0, VOCAB, (3, 10), generator=generator)
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[1, 6:] = False
    return ids, mask


def assert_same_predictions(
    model: ELF, reference: ELF, dtype: torch.dtype = torch.float32
) -> None:
    """The network's output, the encoder's states and the unembedding, bit for
    bit with the other model's."""
    compare_predictions(model, reference, reference, dtype)


def compare_predictions(
    model: ELF, network: nn.Module, representation: Any, dtype: torch.dtype
) -> None:
    """:func:`assert_same_predictions` with a network and a representation.
    Each side gets its own copy of the inputs, which it must leave as they
    are."""
    with torch.no_grad():
        for index, call in enumerate(calls(dtype)):
            actual, expected = on_copies(
                call,
                lambda given: model(**given).logits,
                lambda given: network(**given).logits,
            )
            assert expected.isfinite().all() and expected.std() > 0
            assert_same_bits(actual, expected, f"call {index}")
            for what in ("unembed_logits", "unembed"):
                mine, theirs = on_copies(
                    expected, getattr(model, what), getattr(representation, what)
                )
                assert_same_bits(mine, theirs, what)
        ids, mask = tokens()
        for given in (None, mask):
            mine, states = on_copies(
                (ids, given),
                lambda inputs: model.encode(*inputs),
                lambda inputs: representation.encode(*inputs),
            )
            assert states.std() > 0
            assert_same_bits(mine, states, "states")
        assert not torch.equal(model.encode(ids, mask), model.encode(ids))


def assert_same_encoder(model: Any, encoder: T5EncoderModel) -> None:
    """The encoder holds the source's bits, frozen and in eval mode."""
    expected = encoder.state_dict()
    actual = model.encoder.state_dict()
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert_same_bits(actual[name], value, name)
    assert model.encoder_loaded
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert not any(module.training for module in model.encoder.modules())
