"""The self-conditioning input of the DDiT and Transformer networks.

``self_condition=True`` with ``embedding_dim`` gives a network that reads
continuous states together with a previous estimate of the clean state per
position: ``[x, self_condition]`` goes through ``self_condition_proj``
(``2D -> D``, ``[I | 0]`` with a zero bias at initialisation) before the
input projection, and a call without the input reads zeros. At
initialisation the network is therefore the network without the flag.
"""

import json
import math
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import DynamicCache

from dlmkit.functional.block import block_causal_structure
from dlmkit.methods import BoundMethod, DiffusionMethod
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.objectives import GaussianX0Objective
from dlmkit.parameterizations import X0Parameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.schedules import LinearGaussianSchedule
from dlmkit.types import DiffusionState

VOCAB, DIM = 40, 8
SIZES = {"hidden_size": 16, "num_layers": 2, "num_heads": 2}
B, L = 2, 6


def _ddit(**options: object) -> DDiTConfig:
    return DDiTConfig(cond_dim=8, dropout=0.0, **SIZES, **options)  # ty: ignore[invalid-argument-type] - options are keyword arguments of the configuration


def _transformer(**options: object) -> TransformerConfig:
    return TransformerConfig(dropout=0.0, **SIZES, **options)  # ty: ignore[invalid-argument-type] - options are keyword arguments of the configuration


CONFIGS = {"ddit": _ddit, "transformer": _transformer}
OUTPUTS = {"state": {}, "logits": {"vocab_size": VOCAB, "output": "logits"}}


def _network(
    name: str, seed: int = 0, **options: object
) -> DDiTModel | TransformerModel:
    config = CONFIGS[name](**options)
    torch.manual_seed(seed)
    if isinstance(config, DDiTConfig):
        return DDiTModel(config).eval()
    return TransformerModel(config).eval()


def _randn(*shape: int, seed: int, dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.randn(
        *shape, generator=torch.Generator().manual_seed(seed), dtype=dtype
    )


def _fill_head(network: nn.Module, seed: int) -> None:
    """Nonzero weights in the zero-initialised output head (if any), so that
    the outputs compared are not all zero."""
    head = getattr(network, "head", None)
    if head is not None:
        with torch.no_grad():
            head.weight.copy_(_randn(*head.weight.shape, seed=seed))


def _call(network: nn.Module, latents: Tensor, **inputs: Any) -> Tensor:
    t = torch.full((latents.shape[0],), 0.4)
    return network(latents=latents, timestep=t, **inputs).logits


# --- The configuration -------------------------------------------------------


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_flag_is_off_by_default_and_in_a_saved_configuration_without_it(
    name: str, tmp_path
) -> None:
    config = CONFIGS[name](embedding_dim=DIM)
    assert config.self_condition is False
    saved = config.to_dict()
    del saved["self_condition"]
    (tmp_path / "config.json").write_text(json.dumps(saved))
    assert type(config).from_pretrained(tmp_path).self_condition is False


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_flag_needs_continuous_states(name: str) -> None:
    with pytest.raises(ValueError, match="self_condition"):
        CONFIGS[name](vocab_size=VOCAB, self_condition=True)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_flag_must_be_a_bool(name: str) -> None:
    with pytest.raises(TypeError, match="self_condition"):
        CONFIGS[name](embedding_dim=DIM, self_condition=1)


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("output", OUTPUTS)
def test_saving_and_loading_keeps_the_flag_and_the_projection(
    name: str, output: str, tmp_path
) -> None:
    network = _network(name, embedding_dim=DIM, self_condition=True, output=output)
    with torch.no_grad():
        network.self_condition_proj.weight.copy_(_randn(DIM, 2 * DIM, seed=3))
    network.save_pretrained(tmp_path)
    loaded = type(network).from_pretrained(tmp_path).eval()
    assert loaded.config.self_condition is True
    for key, value in network.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key


# --- The layers and the capability -------------------------------------------


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("output", OUTPUTS)
def test_the_flag_adds_only_the_projection(name: str, output: str) -> None:
    plain = _network(name, embedding_dim=DIM, output=output)
    flagged = _network(name, embedding_dim=DIM, self_condition=True, output=output)
    extra = set(flagged.state_dict()) - set(plain.state_dict())
    assert extra == {"self_condition_proj.weight", "self_condition_proj.bias"}
    assert set(plain.state_dict()) <= set(flagged.state_dict())


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("output", OUTPUTS)
def test_the_capability_follows_the_flag(name: str, output: str) -> None:
    plain = _network(name, embedding_dim=DIM, output=output)
    flagged = _network(name, embedding_dim=DIM, self_condition=True, output=output)
    assert "self_condition" not in plain.capabilities
    assert flagged.capabilities == (*plain.capabilities, "self_condition")


@pytest.mark.parametrize("time_conditioning", [False, True])
def test_the_ddit_capabilities_keep_their_dependence_on_time_conditioning(
    time_conditioning: bool,
) -> None:
    options = {"embedding_dim": DIM, "time_conditioning": time_conditioning}
    plain = _network("ddit", **options)
    flagged = _network("ddit", self_condition=True, **options)
    assert flagged.capabilities == (*plain.capabilities, "self_condition")
    assert ("prefix_cache" in flagged.capabilities) is not time_conditioning


# --- Initialisation ----------------------------------------------------------


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("output", OUTPUTS)
def test_at_initialisation_it_is_the_network_without_the_flag(
    name: str, output: str
) -> None:
    plain = _network(name, seed=7, embedding_dim=DIM, output=output)
    flagged = _network(
        name, seed=7, embedding_dim=DIM, self_condition=True, output=output
    )
    # The same draws for the shared parameters: the projection draws none.
    for key, value in plain.state_dict().items():
        assert torch.equal(flagged.state_dict()[key], value), key
    projection = flagged.self_condition_proj
    identity = torch.cat([torch.eye(DIM), torch.zeros(DIM, DIM)], dim=1)
    assert torch.equal(projection.weight, identity)
    assert projection.bias is not None and not projection.bias.any()
    _fill_head(plain, seed=8)
    _fill_head(flagged, seed=8)
    latents = _randn(B, L, DIM, seed=9)
    with torch.no_grad():
        expected = _call(plain, latents)
        without = _call(flagged, latents)
        zeros = _call(flagged, latents, self_condition=torch.zeros_like(latents))
        # At initialisation the second half is zero, so the input is ignored.
        given = _call(flagged, latents, self_condition=_randn(B, L, DIM, seed=10))
    assert expected.abs().max() > 0
    # x @ I + 0 is x exactly, so the outputs are equal, not only close.
    assert torch.equal(without, expected)
    assert torch.equal(zeros, expected)
    assert torch.equal(given, expected)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_input_reaches_the_output_and_the_gradient_reaches_its_weights(
    name: str,
) -> None:
    network = _network(name, embedding_dim=DIM, self_condition=True)
    latents = _randn(B, L, DIM, seed=1)
    condition = _randn(B, L, DIM, seed=2)
    loss = _call(network, latents, self_condition=condition).square().sum()
    loss.backward()
    grad = network.self_condition_proj.weight.grad
    assert grad is not None
    # The gradient of the zero half is the output's gradient times the input.
    assert grad[:, DIM:].abs().max() > 0
    with torch.no_grad():
        network.self_condition_proj.weight[:, DIM:] = _randn(DIM, DIM, seed=3)
        before = _call(network, latents, self_condition=condition)
        after = _call(network, latents, self_condition=-condition)
    assert not torch.allclose(before, after)


# --- The call ----------------------------------------------------------------


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_network_without_the_flag_refuses_the_input(name: str) -> None:
    network = _network(name, embedding_dim=DIM)
    latents = _randn(B, L, DIM, seed=1)
    with pytest.raises(ValueError, match="self_condition"):
        _call(network, latents, self_condition=torch.zeros_like(latents))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_input_must_have_the_shape_of_the_state(name: str) -> None:
    network = _network(name, embedding_dim=DIM, self_condition=True)
    latents = _randn(B, L, DIM, seed=1)
    with pytest.raises(ValueError, match="self_condition"):
        _call(network, latents, self_condition=torch.zeros(B, L - 1, DIM))


# --- Under the cache of a clean prefix --------------------------------------


# Float64 throughout: cached and uncached runs sum the same terms in other
# orders, so they differ by a few float64 rounding errors of O(1) values.
FLOAT64_ATOL = 1e-10


def _cached_model() -> BoundMethod:
    network = _ddit(embedding_dim=DIM, self_condition=True)
    config = EmbeddingDiffusionConfig(
        network=network,
        representation=EmbeddingRepresentationConfig(VOCAB, DIM, row_norm=1.2),
    )
    method = DiffusionMethod(
        process=GaussianDiffusion(LinearGaussianSchedule()),
        parameterization=X0Parameterization(),
        objective=GaussianX0Objective(),
    )
    model = EmbeddingDiffusionModel(config)
    generator = torch.Generator().manual_seed(0)
    scale = 0.2 * math.sqrt(32 / SIZES["hidden_size"])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)
    return method.bind(model.to(torch.float64).eval())


def _state(
    self_condition: Tensor | None, length: int = 12, block: int = 4
) -> DiffusionState:
    """A clean prefix at time 0 and noisier positions after it, under the
    block-causal structure."""
    t = torch.zeros(B, length, dtype=torch.float64)
    t[:, 8:] = 0.5
    return DiffusionState(
        x=_randn(B, length, DIM, seed=4, dtype=torch.float64),
        t=t,
        attention_structure=block_causal_structure(length, block),
        position_ids=torch.arange(length)[None],
        self_condition=self_condition,
    )


def _x0(model: BoundMethod, state: DiffusionState, **options: Any) -> Tensor:
    x0 = model.predict(state, **options).x0
    assert x0 is not None
    return x0


@pytest.mark.parametrize("given", [False, True])
def test_a_cached_prediction_is_the_uncached_one(given: bool) -> None:
    model = _cached_model()
    condition = _randn(B, 12, DIM, seed=5, dtype=torch.float64) if given else None
    state = _state(condition)
    cache = DynamicCache()
    with torch.no_grad():
        full = _x0(model, state)
        first = _x0(model, state, cache=cache, commit_until=8)
        again = _x0(model, state, cache=cache)
    torch.testing.assert_close(first, full, rtol=0.0, atol=FLOAT64_ATOL)
    torch.testing.assert_close(again, full[:, 8:], rtol=0.0, atol=FLOAT64_ATOL)


def test_the_prefix_self_condition_reaches_later_positions() -> None:
    """The dependency the cache must keep: a prefix position's
    self-conditioning changes a later position's prediction."""
    model = _cached_model()
    condition = _randn(B, 12, DIM, seed=5, dtype=torch.float64)
    changed = condition.clone()
    changed[:, :8] = _randn(B, 8, DIM, seed=6, dtype=torch.float64)
    with torch.no_grad():
        before = _x0(model, _state(condition))
        after = _x0(model, _state(changed))
    assert (after[:, 8:] - before[:, 8:]).abs().max() > 1e-6


# --- A subclass that overrides the three-argument run_ends ------------------


class _DDiTWithOldRunEnds(DDiTModel):
    """A subclass written for the three-argument ``run_ends``."""

    def run_ends(self, state: Tensor, time: Tensor, mask: Tensor | None) -> Tensor:  # ty: ignore[incompatible-method-override] - the old signature the test keeps working
        return super().run_ends(state, time, mask)


class _TransformerWithOldRunEnds(TransformerModel):
    def run_ends(self, state: Tensor, time: Tensor, mask: Tensor | None) -> Tensor:  # ty: ignore[incompatible-method-override] - the old signature the test keeps working
        return super().run_ends(state, time, mask)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_subclass_overriding_the_old_run_ends_reads_the_condition(name: str) -> None:
    # The projection is applied before run_ends, so an override of it with
    # the old signature still gets the self-conditioned state.
    network = _network(name, embedding_dim=DIM, self_condition=True)
    with torch.no_grad():
        network.self_condition_proj.weight[:, DIM:] = _randn(DIM, DIM, seed=3)
    if isinstance(network, DDiTModel):
        old: DDiTModel | TransformerModel = _DDiTWithOldRunEnds(network.config)
    else:
        old = _TransformerWithOldRunEnds(network.config)
    old.eval()
    old.load_state_dict(network.state_dict())
    assert "self_condition" in old.capabilities
    latents = _randn(B, L, DIM, seed=1)
    condition = _randn(B, L, DIM, seed=2)
    with torch.no_grad():
        for given in (None, condition):
            expected = _call(network, latents, self_condition=given)
            assert torch.equal(_call(old, latents, self_condition=given), expected)
        assert not torch.equal(
            _call(old, latents, self_condition=condition), _call(old, latents)
        )


# --- Loading a checkpoint saved without the flag ----------------------------


Network = DDiTModel | TransformerModel


def _load(
    network_class: type[Network], path, **options: Any
) -> tuple[Network, dict[str, list[str]]]:
    """``from_pretrained`` with ``output_loading_info=True``, whose pair
    transformers' annotation (the model alone) does not describe."""
    result = network_class.from_pretrained(path, output_loading_info=True, **options)
    return cast(tuple[Network, dict[str, list[str]]], result)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_checkpoint_without_the_flag_loads_with_the_identity_projection(
    name: str, tmp_path
) -> None:
    plain = _network(name, embedding_dim=DIM)
    plain.save_pretrained(tmp_path)
    loaded, info = _load(type(plain), tmp_path, self_condition=True)
    assert loaded.config.self_condition is True
    assert set(info["missing_keys"]) == {
        "self_condition_proj.weight",
        "self_condition_proj.bias",
    }
    projection = loaded.self_condition_proj
    identity = torch.cat([torch.eye(DIM), torch.zeros(DIM, DIM)], dim=1)
    assert torch.equal(projection.weight, identity)
    assert projection.bias is not None and not projection.bias.any()
    for key, value in plain.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_checkpoint_with_part_of_the_projection_keeps_that_part(
    name: str, tmp_path
) -> None:
    network = _network(name, embedding_dim=DIM, self_condition=True)
    weight = _randn(DIM, 2 * DIM, seed=3)
    with torch.no_grad():
        network.self_condition_proj.weight.copy_(weight)
        network.self_condition_proj.bias.fill_(0.5)
    network.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    tensors = load_file(path)
    del tensors["self_condition_proj.bias"]
    save_file(tensors, path, metadata={"format": "pt"})
    loaded, info = _load(type(network), tmp_path)
    assert set(info["missing_keys"]) == {"self_condition_proj.bias"}
    assert torch.equal(loaded.self_condition_proj.weight, weight)
    assert not loaded.self_condition_proj.bias.any()
