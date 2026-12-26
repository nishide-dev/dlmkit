"""The plain ELF model: the conversion of the publisher's checkpoint, the save
and the load, the frozen encoder held by reference, and the predictions.

The files are small, with seeded random weights and a small random T5 encoder
saved locally; no published weights are read. The predictions are compared,
bit for bit on the CPU, with those of the composed ELF (``ELFModel`` and
``ELFRepresentation``) with the same weights in the same process.
"""

import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import AutoModel, PreTrainedModel
from transformers.models.t5.configuration_t5 import T5Config
from transformers.models.t5.modeling_t5 import T5EncoderModel

from dlmkit._methods.method import DiffusionMethod
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.conversion import _convert_elf
from dlmkit.models.diffusion_language_model.modeling_diffusion_language_model import (
    check_assembly,
)
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_conversion import convert_elf_checkpoint
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.objectives import ELFObjective, GaussianX0Objective
from dlmkit.parameterizations import X0Parameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.protocols import (
    HasEncodingWithMask,
    HasTokenDecoding,
    HasTokenEncoding,
    HasUnembedding,
    satisfies,
)
from dlmkit.schedules import LinearGaussianSchedule
from tests.plain import elf_layout as layout
from tests.plain.ddit_layouts import checks
from tests.support.bits import assert_same_bits
from tests.support.copies import on_copies

Register = Callable[[Callable[[], object]], None]


@pytest.fixture
def published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The small checkpoint in ``published``, its encoder in ``t5``, and the
    composed model with the same weights."""
    encoder = layout.save_encoder(tmp_path / "t5")
    layout.know_the_small_names(monkeypatch, tmp_path / "t5")
    tensors = layout.random_tensors(0)
    layout.write(tmp_path / "published", tensors)
    return SimpleNamespace(
        directory=tmp_path / "published",
        source=tmp_path / "t5",
        encoder=encoder,
        tensors=tensors,
        composed=layout.composed(tensors, tmp_path / "t5"),
    )


def _config(source: Path | None, **options: Any) -> ELFConfig:
    return ELFConfig(
        **layout.FIELDS,
        encoder=layout.ENCODER,
        encoder_source=None if source is None else str(source),
        **options,
    )


def _without_encoder(model: ELF) -> dict[str, Tensor]:
    state = model.state_dict()
    return {k: v for k, v in state.items() if not k.startswith("encoder.")}


def _assert_the_published_tensors(
    actual: dict[str, Tensor], tensors: dict[str, Tensor]
) -> None:
    """The publisher's names and bits, but for the two kernels, which are
    transposed under the names of their linear layers."""
    assert set(actual) - set(tensors) == set(layout.KERNELS)
    assert set(tensors) - set(actual) == set(layout.KERNELS.values())
    for name, value in actual.items():
        kernel = layout.KERNELS.get(name)
        expected = tensors[name] if kernel is None else tensors[kernel].t()
        assert_same_bits(value, expected, name)


# --- the names and the save checks --------------------------------------------


def test_the_names_and_shapes_are_the_published_ones() -> None:
    """The names and shapes read from the header of ``checkpoint_95085``: 165 of
    the 167 as they are, the two kernels transposed."""
    expected = layout.shapes(
        layers=12, width=768, heads=12, dim=512, bottleneck=128, vocab=32100
    )
    assert len(expected) == 167
    with torch.device("meta"):
        model = ELF(ELFConfig())
    found = {name: tuple(v.shape) for name, v in _without_encoder(model).items()}
    assert len(found) == 167 and len(set(found) & set(expected)) == 165
    for name, kernel in layout.KERNELS.items():
        assert found.pop(name) == expected.pop(kernel)[::-1]
    assert found == expected


def test_the_converted_checkpoint_is_saved_and_read_back(
    published: Any, tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    model = convert_elf_checkpoint(published.directory)
    assert type(model) is ELF and not model.training
    _assert_the_published_tensors(_without_encoder(model), published.tensors)
    layout.assert_same_encoder(model, published.encoder)
    model.save_pretrained(tmp_path / "saved")
    # The encoder is referenced, so the save holds none of its weights.
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    _assert_the_published_tensors(saved, published.tensors)
    for entry in (AutoModel, ELF):
        again, info = entry.from_pretrained(
            tmp_path / "saved", output_loading_info=True
        )
        assert type(again) is ELF
        assert {kind: len(found) for kind, found in info.items()} == dict.fromkeys(
            checks.KINDS, 0
        )
        checks.assert_same_tensors(again.state_dict(), model.state_dict())
        layout.assert_same_encoder(again, published.encoder)
        layout.assert_same_predictions(again, published.composed)
    layout.assert_same_predictions(model, published.composed)


def test_the_conversion_agrees_with_the_existing_one(published: Any) -> None:
    """The tensors of ``convert_checkpoint("elf-b", ...)``, under its names."""
    existing = _convert_elf(
        layout.checkpoint(published.tensors), published.composed.config
    )
    converted = _without_encoder(convert_elf_checkpoint(published.directory))
    assert len(existing) == len(converted) == len(published.tensors)
    for name, value in converted.items():
        today = layout.todays_name(layout.KERNELS.get(name, name))
        assert_same_bits(value, existing[today], name)


def test_the_encoder_is_read_from_a_copy_when_given(
    published: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published.encoder.save_pretrained(tmp_path / "copy")
    layout.know_the_small_names(monkeypatch, tmp_path / "missing")
    with pytest.raises(OSError, match="cannot read the frozen T5 encoder of ELF"):
        convert_elf_checkpoint(published.directory, local_files_only=True)
    model = convert_elf_checkpoint(published.directory, encoder=tmp_path / "copy")
    layout.assert_same_encoder(model, published.encoder)
    assert model.config.encoder_source == str(tmp_path / "missing")


# --- what the conversion refuses ----------------------------------------------


@pytest.mark.parametrize(
    ("name", "change", "match"),
    [
        ("proj_bias", None, r"missing \['proj_bias'\]"),
        ("unembed_kernel", None, r"missing \['unembed_kernel'\]"),
        ("extra", lambda _: torch.zeros(2), r"unexpected \['extra'\]"),
        (
            "decode_proj.weight",
            lambda _: torch.zeros(16, 32),
            r"unexpected \['decode_proj\.weight'\]",
        ),
        (
            "encoder.shared.weight",
            lambda _: torch.zeros(64, 16),
            r"unexpected \['encoder\.shared\.weight'\]",
        ),
        (
            "proj_kernel",
            lambda v: v.t(),
            r"proj_kernel has shape \(16, 32\), expected \(32, 16\)$",
        ),
        (
            "blocks.0.norm1.weight",
            lambda v: v[:-1],
            r"blocks\.0\.norm1\.weight has shape \(31,\), expected \(32,\)$",
        ),
        (
            "blocks.0.norm1.weight",
            lambda v: v.double(),
            r"norm1\.weight is torch\.float64, expected torch\.float32$",
        ),
        (
            "blocks.0.norm1.weight",
            lambda _: 3,
            r"norm1\.weight is int, expected torch\.float32$",
        ),
    ],
)
def test_a_checkpoint_that_does_not_fit_is_not_converted(
    published: Any, name: str, change: Callable[[Any], Any] | None, match: str
) -> None:
    tensors: dict[str, Any] = dict(published.tensors)
    value = tensors.pop(name, None)
    if change is not None:
        tensors[name] = change(value)
    layout.write(published.directory, tensors)
    with pytest.raises(ValueError, match=match):
        convert_elf_checkpoint(published.directory)


def test_a_checkpoint_without_the_moving_average_is_not_converted(
    published: Any,
) -> None:
    state = layout.checkpoint(published.tensors)
    del state["ema_params1"]
    torch.save(state, published.directory / "checkpoint_95085")
    with pytest.raises(ValueError, match="has no ema_params1"):
        convert_elf_checkpoint(published.directory)


class _Other:
    """An object that a pickle can hold and a weights-only read refuses."""


def test_a_pickle_with_another_object_is_not_read(published: Any) -> None:
    state = layout.checkpoint(published.tensors) | {"extra": _Other()}
    torch.save(state, published.directory / "checkpoint_95085")
    with pytest.raises(Exception, match="Weights only load failed"):
        convert_elf_checkpoint(published.directory)


def test_settings_that_are_not_implemented_are_not_converted(published: Any) -> None:
    layout.write(published.directory, published.tensors, denoiser_noise_scale=1.0)
    with pytest.raises(
        ValueError, match=r"denoiser_noise_scale = 1\.0; the port implements only 2\.0"
    ):
        convert_elf_checkpoint(published.directory)
    (published.directory / "config.yml").write_text("- a list\n")
    with pytest.raises(ValueError, match="does not hold a mapping"):
        convert_elf_checkpoint(published.directory)


# --- the frozen encoder -------------------------------------------------------


def _assert_refuses_to_encode(model: ELF, match: str) -> None:
    ids, mask = layout.tokens()
    with pytest.raises(RuntimeError, match=match) as error:
        model.encode(ids, mask)
    assert "frozen T5 encoder of ELF has random weights" in str(error.value)
    assert "allow_random_encoder=True in ELFConfig" in str(error.value)


def test_a_random_encoder_is_refused_until_its_weights_are_read(
    published: Any,
) -> None:
    model = ELF(_config(published.source))
    _assert_refuses_to_encode(model, "load_referenced_weights")
    method = _method()
    ids, mask = layout.tokens()
    with pytest.raises(RuntimeError, match="has random weights"):
        method.loss(model, {"input_ids": ids, "attention_mask": mask})
    model.load_referenced_weights()
    layout.assert_same_encoder(model, published.encoder)
    model.encode(ids, mask)
    ELF(_config(published.source, allow_random_encoder=True)).encode(ids, mask)


def test_transformers_own_from_pretrained_leaves_the_encoder_refused(
    published: Any, tmp_path: Path
) -> None:
    """The override reads the encoder: around it, the encoder stays random and
    the model refuses to encode."""
    convert_elf_checkpoint(published.directory).save_pretrained(tmp_path / "saved")
    model = PreTrainedModel.from_pretrained.__func__(ELF, tmp_path / "saved")
    _assert_refuses_to_encode(model, "load_referenced_weights")


def test_an_encoder_in_the_weights_is_saved_and_counts_once_loaded(
    published: Any, tmp_path: Path
) -> None:
    """Without a source the encoder is part of the model's weights."""
    model = ELF(_config(None))
    _assert_refuses_to_encode(model, "part of the model")
    state = convert_elf_checkpoint(published.directory).state_dict()
    model.load_state_dict(state)
    layout.assert_same_encoder(model, published.encoder)
    model.save_pretrained(tmp_path / "full")
    file = tmp_path / "full" / "model.safetensors"
    saved = load_file(file)
    # The encoder's embedding is tied: saved once.
    encoder = {name for name in saved if name.startswith("encoder.")}
    assert len(encoder) == len(published.encoder.state_dict()) - 1
    again, info = ELF.from_pretrained(tmp_path / "full", output_loading_info=True)
    assert not any(len(found) for found in info.values())
    checks.assert_same_tensors(again.state_dict(), state)
    layout.assert_same_encoder(again, published.encoder)
    # A file without it leaves it random, and refused.
    save_file(
        {name: value for name, value in saved.items() if name not in encoder},
        file,
        metadata={"format": "pt"},
    )
    without, info = ELF.from_pretrained(tmp_path / "full", output_loading_info=True)
    assert info["missing_keys"] and all(
        name.startswith("encoder.") for name in info["missing_keys"]
    )
    _assert_refuses_to_encode(without, "part of the model")


def test_a_partly_loaded_encoder_is_refused(published: Any) -> None:
    model = ELF(_config(None))
    state = convert_elf_checkpoint(published.directory).state_dict()
    del state["encoder.encoder.final_layer_norm.weight"]
    model.load_state_dict(state, strict=False)
    _assert_refuses_to_encode(model, "part of the model")


def test_a_source_without_all_the_weights_is_refused(published: Any) -> None:
    file = published.source / "model.safetensors"
    state = load_file(file)
    del state["encoder.final_layer_norm.weight"]
    save_file(state, file, metadata={"format": "pt"})
    with pytest.raises(
        ValueError, match=r"lacks the weights \['encoder\.final_layer_norm\.weight'\]"
    ):
        convert_elf_checkpoint(published.directory)


def test_the_encoder_stays_frozen(published: Any) -> None:
    model = convert_elf_checkpoint(published.directory)
    trained = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trained == set(_without_encoder(model))
    assert model.train() is model and model.training and model.blocks.training
    layout.assert_same_encoder(model, published.encoder)
    ids, mask = layout.tokens()
    states = model.encode(ids, mask)
    assert not states.requires_grad
    # Without the encoder's dropout, whatever the model's mode.
    ids, mask = layout.tokens()
    assert_same_bits(states, model.eval().encode(ids, mask), "states")


def test_the_hub_options_reach_the_referenced_encoder(
    published: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    convert_elf_checkpoint(published.directory).save_pretrained(tmp_path / "saved")
    given: list[dict[str, Any]] = []
    original = T5EncoderModel.from_pretrained

    def recording(*args: Any, **kwargs: Any) -> Any:
        given.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(T5EncoderModel, "from_pretrained", recording)
    ELF.from_pretrained(tmp_path / "saved", local_files_only=True, revision="main")
    (options,) = given
    assert options["local_files_only"] is True
    # The outer revision is the checkpoint's; the encoder keeps its own.
    assert "revision" not in options


# --- the predictions ----------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16, torch.float16])
def test_the_predictions_in_other_dtypes(published: Any, dtype: torch.dtype) -> None:
    model = convert_elf_checkpoint(published.directory).to(dtype)
    layout.assert_same_predictions(model, published.composed.to(dtype), dtype)


def test_the_predictions_under_autocast(published: Any) -> None:
    model = convert_elf_checkpoint(published.directory)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        layout.assert_same_predictions(model, published.composed)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_model_read_in_a_low_precision_predicts_as_the_composed_one_cast(
    published: Any, tmp_path: Path, dtype: torch.dtype
) -> None:
    convert_elf_checkpoint(published.directory).save_pretrained(tmp_path / "saved")
    model = ELF.from_pretrained(tmp_path / "saved", dtype=dtype)
    assert {p.dtype for p in model.parameters()} == {dtype}
    layout.assert_same_predictions(model, published.composed.to(dtype), dtype)


@pytest.mark.parametrize(
    ("change", "error", "reason"),
    [
        ({"input_ids": torch.zeros(3, 10).long()}, ValueError, "input_ids was given"),
        ({"latents": None}, ValueError, "ELF needs latents"),
        (
            {"latents": torch.zeros(3, 10, 8)},
            ValueError,
            "latents must be [B, L, 16], got [3, 10, 8]",
        ),
        ({"timestep": None}, ValueError, "ELF needs timestep"),
        (
            {"decode": torch.zeros(3)},
            TypeError,
            "decode must be torch.bool, got torch.float32",
        ),
        (
            {"self_condition": torch.zeros(3, 9, 16)},
            ValueError,
            "self_condition must have shape [3, 10, 16], got [3, 9, 16]",
        ),
        (
            {"attention_mask": torch.ones(3, 9)},
            ValueError,
            "attention_mask must have shape [3, 10], got [3, 9]",
        ),
    ],
)
def test_the_calls_refused(
    change: dict[str, Any], error: type[Exception], reason: str
) -> None:
    model = ELF(_config(None))
    call = next(layout.calls()) | change
    with pytest.raises(error, match=re.escape(reason)):
        model(**call)


def test_a_text_longer_than_the_rotation_table_is_refused() -> None:
    model = ELF(_config(None))
    call = {**next(layout.calls()), "latents": torch.zeros(3, 17, layout.WIDTH)}
    with pytest.raises(ValueError, match=r"max_position_embeddings \(16\)"):
        model(**call)
    with pytest.raises(
        ValueError, match="y has width 8, but the unembedding takes width 16"
    ):
        model.unembed_logits(torch.zeros(1, 2, 8))


# --- the declarations and the method ------------------------------------------


def _method() -> DiffusionMethod:
    """The components of the composed preset, built here from their written
    out settings: no instance is shared with the composed model."""
    return DiffusionMethod(
        GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0)),
        X0Parameterization(),
        ELFObjective(
            decode_probability=0.2,
            self_condition_probability=0.5,
            min_time=0.05,
            time_mean=1.5,
            time_std=0.8,
            guidance_low=0.5,
            guidance_high=5.0,
            decode_signal_mean=0.8,
            decode_signal_std=0.8,
            decode_noise_scale=5.0,
            mask_padding_in_denoiser=False,
        ),
    )


def test_the_declarations_of_the_network(published: Any) -> None:
    model = ELF(_config(None))
    network = published.composed.network
    representation: Any = model.token_representation
    for ours, theirs, names in (
        (
            model,
            network,
            (
                "capabilities",
                "reads_tokens",
                "reads_time",
                "state_type",
                "state_inputs",
                "embedding_dim",
                "vocab_size",
            ),
        ),
        (
            representation,
            published.composed.representation,
            ("embedding_dim", "vocab_size"),
        ),
    ):
        for name in names:
            # An absent declaration is one too: neither side has it.
            assert getattr(ours, name, "none") == getattr(theirs, name, "none"), name
    assert not hasattr(model, "vocab_size")
    assert representation.vocab_size == layout.VOCAB
    for protocol in (
        HasEncodingWithMask,
        HasUnembedding,
        HasTokenEncoding,
        HasTokenDecoding,
    ):
        assert satisfies(representation, protocol) == satisfies(
            published.composed.representation, protocol
        ), protocol
    assert satisfies(representation, HasEncodingWithMask)
    assert satisfies(representation, HasUnembedding)
    # The declaration adds no child and no second name.
    assert len(_without_encoder(model)) == len(layout.SMALL)
    assert not model.can_generate() and not hasattr(model, "generate")
    with pytest.raises(NotImplementedError, match="ELF does not resize its vocabulary"):
        model.resize_token_embeddings(10)
    with pytest.raises(
        ValueError, match="attn_implementation='eager' is not available"
    ):
        ELF(_config(None, attn_implementation="eager"))


class _WithTokens(GaussianDiffusion):
    """A process of the user's that also states a vocabulary, which is not the
    unembedding's, and a mask token outside it."""

    vocab_size = layout.VOCAB + 5
    mask_token_id = layout.VOCAB + 4


def test_a_process_with_a_vocabulary_binds_as_it_composes(published: Any) -> None:
    """Neither network declares a vocabulary, so neither refuses the
    process."""
    method = _method().swap(
        process=_WithTokens(LinearGaussianSchedule(noise_scale=2.0))
    )
    composed = published.composed
    check_assembly(
        network=composed.network,
        representation=composed.representation,
        process=method.process,
        parameterization=method.parameterization,
        objective=method.objective,
        time_input=composed.config.time_input,
    )
    assert method.bind(ELF(_config(None))).process is method.process


def test_enabling_gradient_checkpointing_is_refused(published: Any) -> None:
    """Also for the encoder in the model, whose class supports it."""
    model = convert_elf_checkpoint(published.directory)
    refusal = "ELF does not support activation checkpointing"
    with pytest.raises(ValueError, match=refusal):
        model.activation_checkpointing_enable()
    # Of every module of the model, the encoder's included.
    assert not model.is_activation_checkpointing
    with (
        pytest.warns(FutureWarning, match="gradient_checkpointing_enable"),
        pytest.raises(ValueError, match=refusal),
    ):
        model.gradient_checkpointing_enable()
    assert not model.is_activation_checkpointing
    layout.assert_same_predictions(model, published.composed)


def _loss(model: Any, seed: int, batch: dict[str, Tensor]) -> Any:
    return model(**batch, generator=torch.Generator().manual_seed(seed))


def test_elfs_objective_binds_and_gives_the_composed_loss(published: Any) -> None:
    """The declared representation is what ``ELFObjective`` requires: the loss
    and the gradients of the bound model are the composed model's."""
    composed = published.composed.train()
    model = convert_elf_checkpoint(published.directory).train()
    method = _method()
    for name in ("process", "parameterization", "objective"):
        assert getattr(method, name) is not getattr(composed, name), name
    bound: Any = method.bind(model)
    assert bound.representation.model is model
    ids, mask = layout.tokens()
    for seed in range(4):
        composed.zero_grad()
        model.zero_grad()
        expected, actual = on_copies(
            {"input_ids": ids, "attention_mask": mask},
            partial(_loss, composed, seed),
            partial(_loss, bound, seed),
        )
        assert expected.loss is not None and actual.loss is not None
        assert_same_bits(actual.loss, expected.loss, "loss")
        expected.loss.backward()
        actual.loss.backward()
        gradients = {name: p.grad for name, p in composed.named_parameters()}
        for name, parameter in model.named_parameters():
            if name.startswith("encoder."):
                assert parameter.grad is None, name
                continue
            assert parameter.grad is not None, name
            theirs = layout.KERNELS.get(name, name)
            reference = gradients[layout.todays_name(theirs)]
            assert reference is not None, name
            assert_same_bits(parameter.grad, reference, name)


def test_an_objective_that_embeds_tokens_otherwise_is_refused() -> None:
    with pytest.raises(
        IncompatibleComponentsError,
        match="GaussianX0Objective requires a representation satisfying "
        "HasTokenEncoding",
    ):
        _method().swap(objective=GaussianX0Objective()).bind(ELF(_config(None)))


# --- new weights, adapters, offloading ----------------------------------------


def test_new_weights_follow_the_composed_models_rules() -> None:
    fields = layout.FIELDS | {"hidden_size": 256, "vocab_size": 500}
    torch.manual_seed(0)
    model = ELF(ELFConfig(**fields, encoder=T5Config(**layout.ENCODER)))
    state = _without_encoder(model)
    zero = {"proj_bias", "final_layer.linear.weight"}
    zero |= {name for name in state if name.endswith(".bias")}
    one = {n for n in state if "norm" in n}
    for name in zero:
        assert not state[name].any(), name
    for name in one:
        assert bool((state[name] == 1).all()), name
    for name in ("t_emb_tokens", "self_cond_cfg_tokens", "mode_tokens"):
        # 1024 draws of N(0, 0.02^2): the standard error of the standard
        # deviation is 0.02 / sqrt(2048), and five of them are allowed.
        assert abs(state[name].std().item() - 0.02) < 5 * 0.02 / 2048**0.5, name
    # A new linear layer's bias: uniform within 1 / sqrt(width).
    bound = layout.WIDTH**-0.5
    bias = state["unembed_bias"]
    assert 0.9 * bound < bias.abs().max().item() <= bound
    # Xavier uniform: within sqrt(6 / (in + out)).
    kernel = state["decode_proj.weight"].abs().max().item()
    limit = (6 / (256 + layout.WIDTH)) ** 0.5
    assert 0.9 * limit < kernel <= limit


def test_missing_weights_are_initialised_and_the_others_kept(
    published: Any, tmp_path: Path
) -> None:
    convert_elf_checkpoint(published.directory).save_pretrained(tmp_path / "saved")
    file = tmp_path / "saved" / "model.safetensors"
    state = load_file(file)
    absent = {name: state.pop(name) for name in ("proj_bias", "mode_tokens")}
    save_file(state, file, metadata={"format": "pt"})
    model, info = ELF.from_pretrained(tmp_path / "saved", output_loading_info=True)
    assert set(info["missing_keys"]) == set(absent)
    found = _without_encoder(model)
    assert not found.pop("proj_bias").any()
    assert 0 < found.pop("mode_tokens").std().item() < 0.03
    checks.assert_same_tensors(found, state)


@pytest.mark.parametrize(
    "targets",
    [["decode_proj"], ["unembedding"], ["decode_proj", "unembedding"]],
    ids=["decode_proj", "unembedding", "both"],
)
def test_adapters_on_the_two_kernels_give_the_composed_models_output(
    published: Any, targets: list[str]
) -> None:
    """Each adapter changes the output of its own layer, and only that one,
    and the two models agree."""
    peft = pytest.importorskip("peft")
    model = convert_elf_checkpoint(published.directory)
    composed = published.composed
    config = {"r": 2, "init_lora_weights": False}
    ours = peft.get_peft_model(model, peft.LoraConfig(target_modules=targets, **config))
    peft.get_peft_model(composed, peft.LoraConfig(target_modules=targets, **config))
    layers: Any = {
        "decode_proj": (model.decode_proj, composed.network.decode_proj),
        "unembedding": (model.unembedding, composed.representation.unembedding),
    }
    pairs = [layers[name] for name in targets]
    call = list(layout.calls())[1]
    with torch.no_grad():
        base = convert_elf_checkpoint(published.directory)
        (output_before,) = on_copies(call, lambda own: base(**own).logits)
        (logits_before,) = on_copies(output_before, base.unembed_logits)
        for mine, theirs in pairs:
            for factor in ("lora_A", "lora_B"):
                source = getattr(theirs, factor)["default"].weight
                assert source.count_nonzero() == source.numel()
                getattr(mine, factor)["default"].weight.copy_(source)
        for merged in (False, True):
            if merged:
                for mine, theirs in pairs:
                    mine.merge()
                    theirs.merge()
            output, expected = on_copies(
                call,
                lambda own: ours(**own).logits,
                lambda own: composed.network(**own).logits,
            )
            assert_same_bits(output, expected, "output")
            if "decode_proj" in targets:
                assert not torch.equal(output, output_before)
            else:
                assert_same_bits(output, output_before, "output without an adapter")
            # Of the same states, so that only the unembedding can differ.
            unembed = (model.unembed_logits, composed.representation.unembed_logits)
            logits, reference = on_copies(output_before, *unembed)
            if "unembedding" in targets:
                assert not torch.equal(logits, logits_before)
            else:
                assert_same_bits(logits, logits_before, "logits without an adapter")
            assert_same_bits(logits, reference, "logits of the base output")
            assert_same_bits(*on_copies(expected, *unembed), "logits")


def test_the_network_offloaded_to_the_disk_predicts_the_same(
    published: Any, tmp_path: Path
) -> None:
    """The encoder stays in memory: like the composed model, the model does not
    read a referenced encoder into an offloaded one."""
    pytest.importorskip("accelerate")
    from accelerate import disk_offload

    model = convert_elf_checkpoint(published.directory)
    disk_offload(
        model,
        str(tmp_path / "offload"),
        execution_device=torch.device("cpu"),
        offload_buffers=False,
    )
    assert model.unembed_bias.is_meta and model.decode_proj.weight.is_meta
    layout.assert_same_predictions(model, published.composed)
    assert model.unembed_bias.is_meta
