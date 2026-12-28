"""Offloading the publisher-named Nemotron-Labs-Sigma model, on the CPU.

The network reads the weights of its ``replaid_*`` modules and of
``gamma_bounds`` outside those modules' calls, where Accelerate has not loaded
them; torch multiplies by a placeholder on the CPU without an error. So it
refuses to read one that is offloaded, and takes the other modules offloaded.
``NemotronSigmaSampler``, which reads the table and the ends through the
network's own methods, does the same. Placing modules on several devices is
not covered here.

The first tests read a file with the published mix of dtypes; the last ones
use a smaller model in float32, saved with ``save_pretrained``."""

import copy
from collections.abc import Collection
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate import cpu_offload
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.presets import nemotron_sigma_method
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronLabsSigmaConfig,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import NemotronLabsSigmaModel
from dlmkit.samplers import NemotronSigmaSampler, SamplerOutput
from tests.models.ports.test_nemotron_sigma_published import write_published

CALLED = ("encoder.embed_tokens", "encoder.layers", "encoder.norm", "diffusion_head")
READ_BY_THE_CALL = (
    "replaid_input_linear",
    "replaid_selfcond_linear",
    "replaid_gamma_linear",
    "replaid_embedding_matrix",
)
NAMES = (*CALLED, "encoder.rotary_emb", *READ_BY_THE_CALL, "gamma_bounds")


def _whole(path: Path) -> NemotronLabsSigmaModel:
    """The model of a file with the published mix of dtypes, in memory."""
    write_published(path, torch.bfloat16)
    return NemotronLabsSigmaModel.from_pretrained(path).eval()


def _on_disk(path: Path, disk: Collection[str]) -> NemotronLabsSigmaModel:
    """The model of the same file with the modules ``disk`` on the disk and
    every other module on the CPU."""
    placed = {name: "disk" if name in disk else "cpu" for name in NAMES}
    model = NemotronLabsSigmaModel.from_pretrained(
        path, device_map=placed, offload_folder=str(path / "offload")
    )
    assert cast(Any, model).hf_device_map == placed
    return model.eval()


def _call(
    model: NemotronLabsSigmaModel, cache: DynamicCache | None = None
) -> torch.Tensor:
    """Two clean positions and three noisy ones with an estimate."""
    generator = torch.Generator().manual_seed(3)
    states, estimate = torch.randn(2, 1, 5, model.embedding_dim, generator=generator)
    with torch.no_grad():
        logits = model(
            latents=states,
            timestep=torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.5]]),
            clean_tokens=torch.arange(1, 6)[None],
            log_snr=torch.zeros(1, 5),
            self_condition=estimate,
            cache=cache,
        ).logits
    assert logits is not None
    return logits


@pytest.mark.parametrize("name", READ_BY_THE_CALL)
def test_a_call_that_reads_an_offloaded_weight_directly_is_refused(
    tmp_path: Path, name: str
) -> None:
    """Before anything is written to the cache."""
    _whole(tmp_path)
    model = _on_disk(tmp_path, ("encoder.embed_tokens", name))
    cache = DynamicCache()
    match = f"NemotronLabsSigmaModel cannot read {name}.*offloaded"
    with pytest.raises(IncompatibleComponentsError, match=match):
        _call(model, cache)
    assert cache.get_seq_length() == 0


def test_the_table_and_the_ends_are_not_given_while_offloaded(tmp_path: Path) -> None:
    whole = _whole(tmp_path)
    model = _on_disk(tmp_path, ("replaid_embedding_matrix", "gamma_bounds"))
    with pytest.raises(IncompatibleComponentsError, match="replaid_embedding_matrix"):
        model.normalized_embedding_matrix()
    with pytest.raises(IncompatibleComponentsError, match="gamma_bounds"):
        model.gamma_endpoints()
    # The call does not read the ends.
    ends_only = _on_disk(tmp_path, ("gamma_bounds",))
    assert torch.equal(_call(ends_only), _call(whole))


def test_the_called_modules_can_be_offloaded(tmp_path: Path) -> None:
    whole = _whole(tmp_path)
    model = _on_disk(tmp_path, CALLED)
    assert model.device.type == "meta"
    assert torch.equal(_call(model), _call(whole))
    assert torch.equal(
        model.normalized_embedding_matrix(), whole.normalized_embedding_matrix()
    )
    assert model.gamma_endpoints() == whole.gamma_endpoints()


def test_a_cached_call_makes_its_mask_where_the_states_are(tmp_path: Path) -> None:
    """A cached call without a mask, with only the token embedding offloaded,
    whose placeholder is the first parameter."""
    whole = _whole(tmp_path)
    model = copy.deepcopy(whole)
    cpu_offload(model.encoder.embed_tokens, execution_device=torch.device("cpu"))
    assert model.device.type == "meta"
    assert torch.equal(_call(model, DynamicCache()), _call(whole, DynamicCache()))


def test_weights_that_a_hook_loads_for_the_whole_call_are_taken(tmp_path: Path) -> None:
    """Accelerate's ``preload_module_classes`` loads every weight before the
    network's call: a placeholder outside the call is there when it is read."""
    whole = _whole(tmp_path)
    model = copy.deepcopy(whole)
    cpu_offload(
        model,
        execution_device=torch.device("cpu"),
        preload_module_classes=["NemotronLabsSigmaModel"],
    )
    assert {p.device.type for p in model.parameters()} == {"meta"}
    assert torch.equal(_call(model), _call(whole))


# --- through the method and the sampler ---------------------------------------------


def _sample(
    model: NemotronLabsSigmaModel,
    bounds: tuple[float, float] | None = None,
    device: str | None = None,
) -> SamplerOutput:
    """Two blocks with guidance."""
    sampler = NemotronSigmaSampler(
        2,
        block_length=4,
        guidance_scale=1.5,
        sampling_gamma_bounds=bounds,
        max_new_tokens=6,
    )
    return sampler.sample(
        model,
        method=nemotron_sigma_method(),
        prompt_ids=torch.arange(1, 6)[None],
        seq_len=11,
        generator=torch.Generator().manual_seed(4),
        device=device,
    )


@pytest.mark.parametrize("device", [None, "cpu"], ids=["default", "explicit"])
@pytest.mark.parametrize("name", [*READ_BY_THE_CALL, "gamma_bounds"])
def test_the_sampler_refuses_an_offloaded_weight_that_is_read_directly(
    tmp_path: Path, name: str, device: str | None
) -> None:
    """The token embedding, the first parameter, is offloaded too, so that the
    default device is that of the hooks."""
    _whole(tmp_path)
    model = _on_disk(tmp_path, ("encoder.embed_tokens", name))
    # The learned ends are read only when no bounds are given.
    bounds = None if name == "gamma_bounds" else (-5.0, 5.0)
    match = f"NemotronLabsSigmaModel cannot read {name}.*offloaded"
    with pytest.raises(IncompatibleComponentsError, match=match):
        _sample(model, bounds, device)


def test_the_sampler_runs_with_the_called_modules_offloaded(tmp_path: Path) -> None:
    """And with the learned ends offloaded, which given bounds replace."""
    whole = _whole(tmp_path)
    model = _on_disk(tmp_path, CALLED)
    ends_too = _on_disk(tmp_path, (*CALLED, "gamma_bounds"))
    for placed, bounds in ((model, None), (ends_too, (-5.0, 5.0))):
        mine, expected = _sample(placed, bounds), _sample(whole, bounds)
        assert torch.equal(mine.tokens, expected.tokens)
        assert mine.nfe == expected.nfe == 1 + 2 * 3 * 2 + 1


# --- a smaller model in float32 -------------------------------------------------------


def _float32_model() -> NemotronLabsSigmaModel:
    torch.manual_seed(0)
    config = NemotronLabsSigmaConfig(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    model = NemotronLabsSigmaModel(config).eval()
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    return model


def _float32_on_disk(
    path: Path, disk: Collection[str]
) -> tuple[NemotronLabsSigmaModel, NemotronLabsSigmaModel]:
    """The model read with the modules ``disk`` on the disk, and in memory."""
    whole = _float32_model()
    whole.save_pretrained(path)
    model = _on_disk(path, disk)
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    return model, whole


def _tokens(
    model: NemotronLabsSigmaModel,
    bounds: tuple[float, float] | None,
    device: str | None = None,
) -> torch.Tensor:
    """Two blocks without guidance."""
    sampler = NemotronSigmaSampler(
        2, block_length=4, max_new_tokens=6, sampling_gamma_bounds=bounds
    )
    return sampler.sample(
        model,
        method=nemotron_sigma_method(),
        prompt_ids=torch.arange(1, 6)[None],
        seq_len=11,
        generator=torch.Generator().manual_seed(0),
        device=device,
    ).tokens


@pytest.mark.parametrize("device", [None, "cpu"], ids=["default", "explicit"])
@pytest.mark.parametrize("name", [*READ_BY_THE_CALL, "gamma_bounds"])
def test_the_sampler_refuses_an_offloaded_float32_weight(
    name: str, device: str | None, tmp_path: Path
) -> None:
    model, _ = _float32_on_disk(tmp_path, ("encoder.embed_tokens", name))
    assert model.device.type == "meta"
    # The learned ends are read only when no bounds are given.
    bounds = None if name == "gamma_bounds" else (-5.0, 5.0)
    with pytest.raises(IncompatibleComponentsError, match=f"{name}.*offloaded"):
        _tokens(model, bounds, device)


def test_the_sampler_runs_with_the_called_float32_modules_offloaded(
    tmp_path: Path,
) -> None:
    """And with the learned ends, which are not read when bounds are given."""
    model, whole = _float32_on_disk(
        tmp_path,
        ("encoder.embed_tokens", "encoder.layers", "diffusion_head", "gamma_bounds"),
    )
    bounds = (-5.0, 5.0)
    assert torch.equal(_tokens(model, bounds), _tokens(whole, bounds))


@pytest.mark.parametrize("name", READ_BY_THE_CALL)
def test_the_refusal_of_a_float32_weight_leaves_the_cache_unchanged(name: str) -> None:
    model = _float32_model()
    cpu_offload(model.get_submodule(name), execution_device=torch.device("cpu"))
    cache = DynamicCache(config=model.encoder.config)
    with pytest.raises(IncompatibleComponentsError, match=f"{name}.*offloaded"):
        _call(model, cache)
    assert cache.get_seq_length() == 0


def test_a_cached_float32_call_makes_its_mask_where_the_states_are() -> None:
    """A cached call without a mask, with only the token embedding offloaded,
    whose placeholder is the first parameter."""
    whole = _float32_model()
    model = copy.deepcopy(whole)
    cpu_offload(model.encoder.embed_tokens, execution_device=torch.device("cpu"))
    assert model.device.type == "meta"
    states = torch.zeros(1, 5, model.embedding_dim)
    with torch.no_grad():
        actual, expected = (
            network(
                latents=states,
                timestep=torch.zeros(1, 5),
                clean_tokens=torch.arange(1, 6)[None],
                cache=DynamicCache(config=whole.encoder.config),
            ).logits
            for network in (model, whole)
        )
    assert torch.equal(actual, expected)


def test_float32_weights_that_a_hook_loads_for_the_whole_call_are_taken() -> None:
    whole = _float32_model()
    model = copy.deepcopy(whole)
    cpu_offload(
        model,
        execution_device=torch.device("cpu"),
        preload_module_classes=["NemotronLabsSigmaModel"],
    )
    assert {p.device.type for p in model.parameters()} == {"meta"}
    assert torch.equal(_call(model), _call(whole))
