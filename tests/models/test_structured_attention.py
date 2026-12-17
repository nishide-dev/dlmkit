"""A structured attention mask, external position ids and a time per position
through the model's ``predict`` and the networks that declare them (DDiT,
Transformer, the LLaDA, Dream and Nemotron-Labs-Diffusion ports)."""

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    DreamModel,
    ELFModel,
    LLaDAModel,
    NemotronDiffusionModel,
    TransformerConfig,
    TransformerModel,
    dream_config,
    llada_config,
    mdlm_config,
    nemotron_diffusion_config,
    sedd_config,
)
from dlmkit.models.diffusion_language_model.modeling_diffusion_language_model import (
    check_assembly,
)
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion, UniformDiffusion
from dlmkit.protocols import (
    _effective_capabilities,
    check_capabilities,
)
from dlmkit.schedules import CosineGaussianSchedule, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.models.ports.test_nemotron_diffusion import _config as _nemotron_config
from tests.models.ports.test_ports import _dream, _llada

V, MASK, B, L, BLOCK = 64, 63, 2, 12, 4


def _randomize(module: torch.nn.Module, seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                * 0.3
            )


def _ddit(time_conditioning: bool = False) -> DDiTModel:
    network = DDiTModel(
        DDiTConfig(
            vocab_size=V,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            cond_dim=16,
            dropout=0.0,
            time_conditioning=time_conditioning,
        )
    ).eval()
    _randomize(network)
    return network


def _transformer() -> TransformerModel:
    network = TransformerModel(
        TransformerConfig(
            vocab_size=V, hidden_size=32, num_layers=2, num_heads=2, dropout=0.0
        )
    ).eval()
    _randomize(network)
    return network


def _nemotron() -> NemotronDiffusionModel:
    torch.manual_seed(0)
    return NemotronDiffusionModel(_nemotron_config()).eval()


def _llada_network() -> LLaDAModel:
    torch.manual_seed(0)
    return LLaDAModel(_llada()).eval()


def _dream_network(shift_logits: bool = False) -> DreamModel:
    # A structure or position ids need the unshifted output (see the
    # refusals below for the shifted one).
    torch.manual_seed(0)
    return DreamModel(_dream(shift_logits=shift_logits)).eval()


NETWORKS: dict[str, Callable[[], Any]] = {
    "ddit": _ddit,
    "ddit_time": lambda: _ddit(time_conditioning=True),
    "transformer": _transformer,
    "nemotron": _nemotron,
    "llada": _llada_network,
    "dream": _dream_network,
}

PRESETS: dict[str, Callable[..., Any]] = {
    "nemotron": nemotron_diffusion_config,
    "llada": llada_config,
    "dream": dream_config,
}


def _model(name: str) -> DiffusionLanguageModel:
    network = NETWORKS[name]()
    preset = PRESETS.get(name, mdlm_config)
    model = DiffusionLanguageModel(preset(network=network.config))
    model.network.load_state_dict(network.state_dict())
    return model.eval()


def _tokens(seed: int = 0) -> Tensor:
    return torch.randint(0, MASK, (B, L), generator=torch.Generator().manual_seed(seed))


def _times() -> Tensor:
    return torch.tensor([0.3, 0.7])


def _block_causal(length: int, block: int) -> Tensor:
    index = torch.arange(length) // block
    return (index[None, :] <= index[:, None])[None, None]


def _logits(model: DiffusionLanguageModel, state: DiffusionState) -> Tensor:
    with torch.no_grad():
        prediction = model.predict(state)
    out = prediction.log_probs
    assert out is not None
    return out


def _raw(network: Any, tokens: Tensor, **inputs: Any) -> Tensor:
    with torch.no_grad():
        return network(input_ids=tokens, timestep=_times(), **inputs).logits


def _same_bits(first: Tensor, second: Tensor) -> bool:
    """Whether the two tensors have the same dtype, shape and bit patterns
    (``torch.equal`` takes +0.0 and -0.0 for equal)."""
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    if not first.dtype.is_floating_point:
        return torch.equal(first, second)
    integer = {8: torch.int64, 4: torch.int32, 2: torch.int16}[first.element_size()]
    return torch.equal(
        first.contiguous().view(integer), second.contiguous().view(integer)
    )


# --- E5: what changes nothing changes nothing, bit for bit ----------------------


DTYPES = [torch.float32, torch.bfloat16]
# Every capability but self-conditioning, which only ELF declares.
LAYOUT_AND_CACHE = (
    "attention_structure",
    "position_ids",
    "positionwise_time",
    "prefix_cache",
)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("name", list(NETWORKS))
def test_explicit_positions_zero_to_l_give_the_output_without_them(
    name: str, dtype: torch.dtype
) -> None:
    network = NETWORKS[name]().to(dtype)
    tokens = _tokens()
    plain = _raw(network, tokens)
    assert plain.dtype == dtype

    assert _same_bits(_raw(network, tokens, position_ids=torch.arange(L)[None]), plain)
    assert _same_bits(
        _raw(network, tokens, position_ids=torch.arange(L).expand(B, L)), plain
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("name", list(NETWORKS))
def test_a_structure_that_allows_everything_gives_the_output_without_it(
    name: str, dtype: torch.dtype
) -> None:
    # Bit for bit on the CPU, also for the networks that pass the structure
    # to the attention as an additive bias of zeros (LLaDA, Dream,
    # Nemotron-Labs-Diffusion).
    network = NETWORKS[name]().to(dtype)
    tokens = _tokens()
    allowed = torch.ones(B, 1, L, L, dtype=torch.bool)
    assert _raw(network, tokens).dtype == dtype

    assert _same_bits(
        _raw(network, tokens, attention_mask=allowed), _raw(network, tokens)
    )


@pytest.mark.parametrize("name", list(NETWORKS))
def test_predict_without_the_new_fields_calls_the_network_as_before(name: str) -> None:
    model = _model(name)
    tokens = _tokens()
    seen: list[dict[str, Any]] = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(dict(kwargs)), with_kwargs=True
    )
    _logits(model, DiffusionState(x=tokens, t=_times()))

    assert set(seen[0]) == {"input_ids", "timestep", "attention_mask"}
    assert seen[0]["attention_mask"] is None


@pytest.mark.parametrize("name", ["ddit", "nemotron"])
def test_a_time_constant_along_rows_gives_the_output_of_the_time_per_row(
    name: str,
) -> None:
    model = _model(name)
    tokens = _tokens()
    per_row = _logits(model, DiffusionState(x=tokens, t=_times()))
    per_position = _logits(
        model, DiffusionState(x=tokens, t=_times()[:, None].expand(B, L))
    )

    assert torch.equal(per_row, per_position)


# --- E3: a block-causal structure built by hand --------------------------------


@pytest.mark.parametrize("name", list(NETWORKS))
def test_earlier_blocks_do_not_see_later_blocks(name: str) -> None:
    model = _model(name)
    tokens = _tokens()
    structure = _block_causal(L, BLOCK)
    changed = tokens.clone()
    changed[:, 2 * BLOCK :] = (changed[:, 2 * BLOCK :] + 1) % MASK

    first = _logits(
        model, DiffusionState(x=tokens, t=_times(), attention_structure=structure)
    )
    second = _logits(
        model, DiffusionState(x=changed, t=_times(), attention_structure=structure)
    )

    assert _same_bits(first[:, : 2 * BLOCK], second[:, : 2 * BLOCK])
    assert not torch.equal(first[:, 2 * BLOCK :], second[:, 2 * BLOCK :])


@pytest.mark.parametrize("name", list(NETWORKS))
def test_padded_keys_stay_hidden_under_a_structure(name: str) -> None:
    model = _model(name)
    tokens = _tokens()
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[0, -3:] = False
    changed = tokens.clone()
    changed[0, -3:] = (changed[0, -3:] + 5) % MASK
    structure = torch.ones(1, 1, L, L, dtype=torch.bool)

    def run(x: Tensor) -> Tensor:
        state = DiffusionState(
            x=x, t=_times(), attention_mask=valid, attention_structure=structure
        )
        return _logits(model, state)

    first, second = run(tokens), run(changed)
    assert torch.equal(first[:, :-3], second[:, :-3])
    assert torch.equal(first[1], second[1])


@pytest.mark.parametrize("name", list(NETWORKS))
def test_a_query_whose_structure_allows_only_padding_keeps_its_own_key(
    name: str,
) -> None:
    model = _model(name)
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[:, -2:] = False
    structure = torch.zeros(1, 1, L, L, dtype=torch.bool)
    structure[..., -1] = True  # every query may attend only to a padded key

    out = _logits(
        model,
        DiffusionState(
            x=_tokens(), t=_times(), attention_mask=valid, attention_structure=structure
        ),
    )
    assert not bool(out.isnan().any())


@pytest.mark.parametrize("name", list(NETWORKS))
def test_two_copies_with_shared_positions_give_the_same_output(name: str) -> None:
    model = _model(name)
    tokens = _tokens()
    stream = torch.arange(2 * L) // L
    structure = (stream[None, :] == stream[:, None])[None, None]

    doubled = _logits(
        model,
        DiffusionState(
            x=torch.cat([tokens, tokens], dim=1),
            t=_times(),
            attention_structure=structure,
            position_ids=torch.cat([torch.arange(L), torch.arange(L)])[None],
        ),
    )
    alone = _logits(model, DiffusionState(x=tokens, t=_times()))

    torch.testing.assert_close(doubled[:, :L], alone)
    torch.testing.assert_close(doubled[:, L:], alone)


# --- refusals of predict and of the networks -----------------------------------


def test_predict_refuses_what_a_shifting_dream_does_not_declare() -> None:
    # With shift_logits, the output at position i is the network's output at
    # position i - 1 in the sequence, which attends as row i - 1 of a
    # structure allows and encodes the position of i - 1: neither is what a
    # caller's structure or positions say of position i.
    model = DiffusionLanguageModel(dream_config(network=_dream())).eval()
    assert model.network.config.shift_logits
    tokens = _tokens()
    states = {
        "attention_structure": DiffusionState(
            x=tokens, t=_times(), attention_structure=_block_causal(L, BLOCK)
        ),
        "position_ids": DiffusionState(
            x=tokens, t=_times(), position_ids=torch.arange(L)[None]
        ),
    }
    for capability, state in states.items():
        with pytest.raises(IncompatibleComponentsError, match=capability):
            model.predict(state)


def test_a_shifting_dream_refuses_a_structure_or_positions_in_its_call() -> None:
    network = _dream_network(shift_logits=True)
    tokens = _tokens()
    structured = _block_causal(L, BLOCK).expand(B, 1, L, L)
    with pytest.raises(ValueError, match="shift_logits"):
        _raw(network, tokens, attention_mask=structured)
    with pytest.raises(ValueError, match="shift_logits"):
        _raw(network, tokens, position_ids=torch.arange(L)[None])
    # A padding mask still takes the published network's path.
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[0, :3] = False
    assert _raw(network, tokens, attention_mask=valid).shape == (B, L, V)


def test_dream_without_the_shift_gives_the_network_output_unshifted() -> None:
    shifting, plain = _dream_network(shift_logits=True), _dream_network()
    tokens = _tokens()
    shifted, unshifted = _raw(shifting, tokens), _raw(plain, tokens)

    assert _same_bits(shifted[:, 1:], unshifted[:, :-1])
    assert _same_bits(shifted[:, 0], unshifted[:, 0])


@pytest.mark.parametrize("name", list(NETWORKS))
def test_permuted_positions_and_inputs_give_the_permuted_output(name: str) -> None:
    # Bidirectional attention without a mask commutes with a permutation of
    # the sequence once the positions travel with the tokens; without the
    # positions the output differs, so the positions are really encoded.
    network = NETWORKS[name]()
    tokens = _tokens()
    order = torch.randperm(L, generator=torch.Generator().manual_seed(3))
    plain = _raw(network, tokens)
    permuted = _raw(network, tokens[:, order], position_ids=order[None])

    torch.testing.assert_close(permuted, plain[:, order])
    assert not torch.allclose(_raw(network, tokens[:, order]), plain[:, order])


@pytest.mark.parametrize("name", list(NETWORKS))
def test_a_key_no_other_query_may_see_changes_only_its_own_output(name: str) -> None:
    network = NETWORKS[name]()
    tokens = _tokens()
    hidden = 5
    allowed = torch.ones(B, 1, L, L, dtype=torch.bool)
    allowed[..., hidden] = False
    allowed[..., hidden, hidden] = True
    changed = tokens.clone()
    changed[:, hidden] = (changed[:, hidden] + 7) % MASK

    first = _raw(network, tokens, attention_mask=allowed)
    second = _raw(network, changed, attention_mask=allowed)
    others = torch.arange(L) != hidden

    assert _same_bits(first[:, others], second[:, others])
    assert not torch.equal(first[:, hidden], second[:, hidden])


def test_dream_takes_caller_positions_in_place_of_its_count_under_padding() -> None:
    network = _dream_network()
    tokens = _tokens()
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[0, :3] = False
    # The count from each row's first valid token (padding at 1), given
    # explicitly, and other positions.
    count = torch.where(valid, valid.long().cumsum(-1) - 1, 1)

    plain = _raw(network, tokens, attention_mask=valid)
    assert _same_bits(
        _raw(network, tokens, attention_mask=valid, position_ids=count), plain
    )
    other = _raw(
        network, tokens, attention_mask=valid, position_ids=torch.arange(L)[None]
    )
    assert not torch.allclose(other[0, 3:], plain[0, 3:])


@pytest.mark.parametrize("name", ["llada", "dream"])
def test_a_bf16_port_takes_a_structure_and_positions(name: str) -> None:
    network = NETWORKS[name]().to(torch.bfloat16)
    out = _raw(
        network,
        _tokens(),
        attention_mask=_block_causal(L, BLOCK).expand(B, 1, L, L),
        position_ids=torch.arange(L)[None] + 40,
    )
    assert out.dtype == torch.bfloat16 and bool(out.isfinite().all())


def test_llada_positions_beyond_its_table_leave_the_default_call_unchanged() -> None:
    network = _llada_network()
    tokens = _tokens()
    far = torch.arange(L)[None] + network.config.max_position_embeddings
    first = _raw(network, tokens, position_ids=far)

    assert _same_bits(_raw(network, tokens), _raw(_llada_network(), tokens))
    assert _same_bits(_raw(network, tokens, position_ids=far), first)


def test_llada_positions_beyond_its_table_are_not_kept_after_the_call() -> None:
    network = _llada_network()
    tokens = _tokens()
    _raw(network, tokens)
    _raw(network, tokens, position_ids=torch.arange(L)[None])
    kept = set(network._rotary)
    table = network.config.max_position_embeddings
    for top in range(table, table + 20):
        _raw(network, tokens, position_ids=torch.arange(top - L + 1, top + 1)[None])
    assert set(network._rotary) == kept


@pytest.mark.parametrize("offset", [0, 1, 37])
def test_llada_rows_beyond_its_table_are_those_of_the_default_computation(
    offset: int,
) -> None:
    network = _llada_network()
    top = network.config.max_position_embeddings + offset
    positions = torch.tensor([[0, 3, top - 2, top - 1], [top - 1, 1, 2, top - 5]])
    sin, cos = network.rotary_at(positions, torch.device("cpu"))
    # The default call of a sequence of length top builds the table of the
    # positions 0 .. top - 1 (on a fresh network, so nothing is reused).
    default_sin, default_cos = _llada_network().rotary_table(top, torch.device("cpu"))

    assert _same_bits(sin, default_sin[0, 0][positions].unsqueeze(1))
    assert _same_bits(cos, default_cos[0, 0][positions].unsqueeze(1))


def test_dream_under_eager_attention_agrees_with_sdpa_through_predict() -> None:
    model = _model("dream")
    state = DiffusionState(
        x=_tokens(),
        t=_times(),
        attention_structure=_block_causal(L, BLOCK),
        position_ids=torch.arange(L)[None],
    )
    sdpa = _logits(model, state)
    model.network.set_attn_implementation("eager")
    torch.testing.assert_close(_logits(model, state), sdpa)


def test_dream_refuses_a_structure_under_other_backends_through_predict() -> None:
    model = _model("dream")
    model.network.set_attn_implementation("flex_attention")
    state = DiffusionState(
        x=_tokens(), t=_times(), attention_structure=_block_causal(L, BLOCK)
    )
    with pytest.raises(ValueError, match="sdpa"):
        model.predict(state)


@pytest.mark.parametrize(
    "config",
    [lambda: llada_config(network=_llada()), lambda: dream_config(network=_dream())],
    ids=["llada", "dream"],
)
def test_llada_and_dream_take_a_time_per_position_and_ignore_it(config: Any) -> None:
    model = DiffusionLanguageModel(config()).eval()
    tokens = _tokens()
    per_row = _logits(model, DiffusionState(x=tokens, t=_times()))
    per_position = _logits(
        model, DiffusionState(x=tokens, t=_times()[:, None].expand(B, L))
    )
    assert torch.equal(per_row, per_position)


def test_predict_refuses_a_time_per_position_for_a_time_conditioned_network() -> None:
    model = _model("ddit_time")
    with pytest.raises(IncompatibleComponentsError, match="positionwise_time"):
        model.predict(DiffusionState(x=_tokens(), t=torch.zeros(B, L)))


@pytest.mark.parametrize("name", ["ddit", "transformer", "nemotron", "llada", "dream"])
def test_the_networks_refuse_masks_and_positions_of_other_shapes(name: str) -> None:
    network = NETWORKS[name]()
    tokens = _tokens()
    for mask in [torch.ones(B, 2, L, L, dtype=torch.bool), torch.ones(B, L, L).bool()]:
        with pytest.raises(ValueError, match="attention_mask"):
            _raw(network, tokens, attention_mask=mask)
    for positions in [torch.arange(L), torch.zeros(B, L - 1, dtype=torch.long)]:
        with pytest.raises(ValueError, match="position_ids"):
            _raw(network, tokens, position_ids=positions)


@pytest.mark.parametrize("name", ["ddit_time", "transformer"])
def test_a_time_conditioned_network_refuses_a_time_per_position(name: str) -> None:
    network = NETWORKS[name]()
    with pytest.raises(ValueError, match="timestep"):
        network(input_ids=_tokens(), timestep=torch.zeros(B, L))


def test_a_structured_mask_of_zeros_and_ones_is_read_as_booleans() -> None:
    network = _ddit()
    tokens = _tokens()
    allowed = _block_causal(L, BLOCK).expand(B, 1, L, L)

    assert torch.equal(
        _raw(network, tokens, attention_mask=allowed.long()),
        _raw(network, tokens, attention_mask=allowed),
    )


# --- reserved network arguments, old backbones, subclass validation ------------


@pytest.mark.parametrize(
    "argument",
    [
        "attention_mask",
        "position_ids",
        "self_condition",
        "timestep",
        "input_ids",
        "latents",
    ],
)
def test_state_inputs_may_not_fill_an_argument_predict_fills(argument: str) -> None:
    model = _model("ddit")
    model.network.state_inputs = {argument: "total_noise"}  # ty: ignore[invalid-assignment] - the mapping the test refuses
    state = DiffusionState(x=_tokens(), t=_times(), total_noise=torch.zeros(B))

    with pytest.raises(IncompatibleComponentsError, match=argument):
        model.predict(state)
    with pytest.raises(IncompatibleComponentsError, match=argument):
        check_assembly(
            network=model.network,
            representation=None,
            process=model.process,
            parameterization=model.parameterization,
            objective=model.objective,
            time_input="t",
        )


def test_no_built_in_network_maps_a_field_to_a_reserved_argument() -> None:
    reserved = {
        "attention_mask",
        "position_ids",
        "self_condition",
        "timestep",
        "input_ids",
        "latents",
    }
    for network in (
        DDiTModel,
        TransformerModel,
        NemotronDiffusionModel,
        ELFModel,
        LLaDAModel,
        DreamModel,
    ):
        assert not reserved & set(network.state_inputs), network.__name__


class _OldBackbone(torch.nn.Module):
    """A backbone written for the three-argument call of 0.1."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, h: Tensor, t: Tensor, attention_mask: Tensor | None) -> Tensor:
        return self.inner(h, t, attention_mask)


@pytest.mark.parametrize("continuous", [False, True])
def test_a_backbone_with_the_old_signature_still_runs(continuous: bool) -> None:
    config = DDiTConfig(
        vocab_size=None if continuous else V,
        embedding_dim=3 if continuous else None,
        hidden_size=32,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    network = DDiTModel(config).eval()
    _randomize(network)
    inputs: dict[str, Tensor] = (
        {"latents": torch.randn(B, L, 3)} if continuous else {"input_ids": _tokens()}
    )
    with torch.no_grad():
        expected = network(timestep=_times(), **inputs).logits
        network.backbone = _OldBackbone(network.backbone)
        assert torch.equal(network(timestep=_times(), **inputs).logits, expected)


class _StateWithOwnPostInit(DiffusionState):
    def __post_init__(self) -> None:
        pass  # does not call the base's check


def test_predict_checks_the_layout_of_a_state_whose_subclass_skipped_it() -> None:
    model = _model("ddit")
    state = _StateWithOwnPostInit(
        x=_tokens(), t=_times(), position_ids=torch.zeros(B, L - 1, dtype=torch.long)
    )
    with pytest.raises(ValueError, match="position_ids"):
        model.predict(state)


# --- positions: per row, repeated, out of range --------------------------------


@pytest.mark.parametrize("name", list(NETWORKS))
def test_each_row_may_have_its_own_positions(name: str) -> None:
    network = NETWORKS[name]()
    tokens = _tokens()
    positions = torch.stack([torch.arange(L), torch.arange(L).flip(0) + 3])
    together = _raw(network, tokens, position_ids=positions)
    for row in range(B):
        with torch.no_grad():
            alone = network(
                input_ids=tokens[row : row + 1],
                timestep=_times()[row : row + 1],
                position_ids=positions[row : row + 1],
            ).logits
        torch.testing.assert_close(together[row : row + 1], alone)


@pytest.mark.parametrize("name", list(NETWORKS))
@pytest.mark.parametrize("shift", [-5, 1000])
def test_rotary_positions_take_any_integer_and_only_differences_matter(
    name: str, shift: int
) -> None:
    # Every DLMKit network encodes positions with RoPE, which takes any
    # integer (negative or beyond the training length); there is no learned
    # position table, which would bound the ids. In DDiT and Transformer the
    # attention depends only on position differences. The
    # Nemotron-Labs-Diffusion port also scales its queries by a function of
    # the absolute position, the identity below position 16384, so a shift
    # within that range changes nothing either; it refuses negative ids,
    # whose log the scaling cannot take.
    network = NETWORKS[name]()
    tokens = _tokens()
    if name == "nemotron" and shift < 0:
        with pytest.raises(ValueError, match="at least 0"):
            _raw(network, tokens, position_ids=torch.arange(L)[None] + shift)
        return
    plain = _raw(network, tokens)
    shifted = _raw(network, tokens, position_ids=torch.arange(L)[None] + shift)
    torch.testing.assert_close(shifted, plain, rtol=1e-4, atol=1e-4)


# --- Nemotron's backends and its 4-D entry point -------------------------------


def test_nemotron_under_eager_attention_agrees_with_sdpa_through_predict() -> None:
    model = _model("nemotron")
    state = DiffusionState(
        x=_tokens(), t=_times(), attention_structure=_block_causal(L, BLOCK)
    )
    sdpa = _logits(model, state)
    model.network.set_attn_implementation("eager")
    torch.testing.assert_close(_logits(model, state), sdpa)


def test_nemotron_refuses_a_structure_under_other_backends_through_predict() -> None:
    model = _model("nemotron")
    model.network.set_attn_implementation("flex_attention")
    state = DiffusionState(
        x=_tokens(), t=_times(), attention_structure=_block_causal(L, BLOCK)
    )
    with pytest.raises(ValueError, match="sdpa"):
        model.predict(state)


def test_nemotron_applies_a_caller_mask_as_an_independently_built_bias() -> None:
    network = _nemotron()
    tokens = _tokens()
    allowed = _block_causal(L, BLOCK).expand(B, 1, L, L)
    dtype = network.model.embed_tokens.weight.dtype
    bias = torch.zeros(B, 1, L, L, dtype=dtype).masked_fill(
        ~allowed, torch.finfo(dtype).min
    )
    with torch.no_grad():
        through_port = network(input_ids=tokens, attention_mask=allowed).logits
        by_hand = network.lm_head(
            network.model(input_ids=tokens, attention_mask=bias).last_hidden_state
        )
    assert torch.equal(through_port, by_hand)


def test_a_bf16_ddit_takes_a_structure_and_positions() -> None:
    network = _ddit().to(torch.bfloat16)
    out = _raw(
        network,
        _tokens(),
        attention_mask=_block_causal(L, BLOCK).expand(B, 1, L, L),
        position_ids=torch.arange(L)[None],
    )
    assert out.dtype == torch.bfloat16 and bool(out.isfinite().all())


class _DDiTWithOldRunEnds(DDiTModel):
    """A subclass written for 0.1, overriding the three-argument ``run_ends``."""

    def run_ends(self, state: Tensor, time: Tensor, mask: Tensor | None) -> Tensor:  # ty: ignore[incompatible-method-override] - the 0.1 signature the test keeps working
        return super().run_ends(state, time, mask)


class _TransformerWithOldRunEnds(TransformerModel):
    def run_ends(self, state: Tensor, time: Tensor, mask: Tensor | None) -> Tensor:  # ty: ignore[incompatible-method-override] - the 0.1 signature the test keeps working
        return super().run_ends(state, time, mask)


@pytest.mark.parametrize("name", ["ddit", "transformer"])
def test_a_subclass_overriding_the_old_run_ends_still_runs(name: str) -> None:
    network = NETWORKS[name]()
    old_class = _DDiTWithOldRunEnds if name == "ddit" else _TransformerWithOldRunEnds
    old = old_class(network.config).eval()
    old.load_state_dict(network.state_dict())

    assert torch.equal(_raw(old, _tokens()), _raw(network, _tokens()))


@pytest.mark.parametrize("name", ["ddit", "transformer"])
def test_complex_position_ids_are_refused(name: str) -> None:
    network = NETWORKS[name]()
    positions = torch.arange(L)[None].to(torch.complex64)
    with pytest.raises(ValueError, match="integer"):
        _raw(network, _tokens(), position_ids=positions)


def test_a_time_per_row_with_singleton_dimensions_is_not_positionwise() -> None:
    # A [B, 1] time is one time per row: it needs no capability, as it did
    # not before the capabilities existed, and reaches the network as [B].
    model = DiffusionLanguageModel(llada_config(network=_llada())).eval()
    # A network that ignores the time and declares nothing (on its class).
    model.network.__class__ = type(
        "LLaDAWithoutCapabilities", (type(model.network),), {"capabilities": ()}
    )
    tokens = _tokens()
    per_row = _logits(model, DiffusionState(x=tokens, t=_times()))
    column = _logits(model, DiffusionState(x=tokens, t=_times()[:, None]))
    assert torch.equal(column, per_row)
    with pytest.raises(IncompatibleComponentsError, match="positionwise_time"):
        model.predict(DiffusionState(x=tokens, t=torch.rand(B, L)))
    seen: list[Tensor] = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs["timestep"]), with_kwargs=True
    )
    _logits(model, DiffusionState(x=tokens, t=_times()[:, None, None]))
    assert seen[0].shape == (B,)


# --- single times on the prediction path -----------------------------------------


@pytest.mark.parametrize(
    "name", ["ddit", "ddit_time", "transformer", "nemotron", "llada", "dream"]
)
def test_single_times_reach_the_network_as_before(name: str) -> None:
    if name == "llada":
        model = DiffusionLanguageModel(llada_config(network=_llada())).eval()
    elif name == "dream":
        model = DiffusionLanguageModel(dream_config(network=_dream())).eval()
    else:
        model = _model(name)
    seen: list[Tensor] = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs["timestep"]), with_kwargs=True
    )
    tokens = _tokens()
    zero_dim, one = torch.tensor(0.4), torch.tensor([0.4])
    try:
        first = _logits(model, DiffusionState(x=tokens, t=zero_dim))
    except (ValueError, IndexError, RuntimeError):
        first = None  # a network that reads one time per row refuses it
    assert seen[-1] is zero_dim  # passed exactly as given
    from_one = _logits(model, DiffusionState(x=tokens, t=one))
    assert seen[-1] is one
    from_rank_two = _logits(model, DiffusionState(x=tokens, t=one.reshape(1, 1)))
    assert seen[-1].shape == (1,)  # a single time of higher rank arrives as [1]
    assert torch.equal(from_rank_two, from_one)
    if first is not None:
        assert first.shape == from_one.shape


# --- capabilities of subclasses that override the implementing method ------------


def _capabilities_of(component: object, method: str) -> object:
    return _effective_capabilities(component, method)[0]


class _OldMaskedDiffusion(MaskedDiffusion):
    """A 0.1 subclass that overrides corrupt (written for [B] times)."""

    def corrupt(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Any:
        return super().corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        )


class _OldUniformDiffusion(UniformDiffusion):
    def corrupt(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Any:
        return super().corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        )


class _OldGaussianDiffusion(GaussianDiffusion):
    def corrupt(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Any:
        return super().corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        )


class _RedeclaredMaskedDiffusion(_OldMaskedDiffusion):
    capabilities = ("positionwise_time",)


class _OldDDiT(DDiTModel):
    """A 0.1 subclass that overrides forward (without position_ids)."""

    def forward(  # ty: ignore[incompatible-method-override] - the 0.1 signature, without position_ids
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
    ) -> Any:
        return super().forward(input_ids, timestep, attention_mask, latents=latents)


class _OldTransformer(TransformerModel):
    def forward(  # ty: ignore[incompatible-method-override] - the 0.1 signature, without position_ids
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
    ) -> Any:
        return super().forward(input_ids, timestep, attention_mask, latents=latents)


class _RedeclaredDDiT(_OldDDiT):
    capabilities = ("attention_structure", "position_ids")


def test_a_subclass_that_overrides_the_method_inherits_no_capability() -> None:
    schedule = LogLinearInterpolatingSchedule()
    pairs = [
        (MaskedDiffusion(schedule, MASK), _OldMaskedDiffusion(schedule, MASK)),
        (UniformDiffusion(schedule, V), _OldUniformDiffusion(schedule, V)),
        (
            GaussianDiffusion(CosineGaussianSchedule()),
            _OldGaussianDiffusion(CosineGaussianSchedule()),
        ),
    ]
    for built_in, old in pairs:
        assert _capabilities_of(built_in, "corrupt") == ("positionwise_time",)
        assert _capabilities_of(old, "corrupt") == ()
    redeclared = _RedeclaredMaskedDiffusion(schedule, MASK)
    assert _capabilities_of(redeclared, "corrupt") == ("positionwise_time",)
    ddit, transformer = _ddit(), _transformer()
    assert _capabilities_of(ddit, "forward") == LAYOUT_AND_CACHE
    assert _capabilities_of(_OldDDiT(ddit.config), "forward") == ()
    assert _capabilities_of(_OldTransformer(transformer.config), "forward") == ()
    assert _capabilities_of(_RedeclaredDDiT(ddit.config), "forward") == (
        "attention_structure",
        "position_ids",
    )
    assert _capabilities_of(_ddit(time_conditioning=True), "forward") == (
        "attention_structure",
        "position_ids",
    )


def test_assembly_refuses_an_old_subclass_only_for_a_capability() -> None:
    class Needs:
        requires_network = ("attention_structure",)
        requires_process = ("positionwise_time",)

    class Nothing:
        pass

    process = _OldMaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
    network = _OldDDiT(_ddit().config)
    check_capabilities(Nothing(), network=network, process=process)
    with pytest.raises(IncompatibleComponentsError, match="declares none"):
        check_capabilities(
            Needs(),
            network=network,
            process=MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK),
        )
    with pytest.raises(IncompatibleComponentsError, match="requires_process"):
        check_capabilities(Needs(), network=_ddit(), process=process)
    check_capabilities(
        Needs(),
        network=_RedeclaredDDiT(_ddit().config),
        process=_RedeclaredMaskedDiffusion(LogLinearInterpolatingSchedule(), MASK),
    )


# --- the class-level capability rule (fail closed) --------------------------------


class _ForwardMixin:
    """An unrelated mixin that overrides forward (and ignores the new inputs)."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        kwargs.pop("position_ids", None)
        return super().forward(*args, **kwargs)  # ty: ignore[missing-attribute] - a mixin


class _CorruptMixin:
    def corrupt(self, *args: Any, **kwargs: Any) -> Any:
        return super().corrupt(*args, **kwargs)  # ty: ignore[missing-attribute] - a mixin


class _MixedTransformer(_ForwardMixin, TransformerModel):
    pass


class _MixedMasked(_CorruptMixin, MaskedDiffusion):
    pass


class _Left(DDiTModel):
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


class _Right(DDiTModel):
    capabilities = ("position_ids",)


class _Diamond(_Left, _Right):
    """MRO: _Diamond, _Left, _Right, DDiTModel: _Left's forward comes before
    _Right's declaration."""


class _InitDeclared(_OldDDiT):
    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.__dict__["capabilities"] = ("attention_structure", "position_ids")


class _PlainNetwork(torch.nn.Module):
    """A user network that sets capabilities on the instance."""

    def __init__(self) -> None:
        super().__init__()
        self.capabilities = ("attention_structure",)

    def forward(self, input_ids: Tensor, **_: Any) -> Any:
        return input_ids


class _Forwarding(torch.nn.Module):
    """A proxy that forwards attribute access to the network it wraps."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.inner(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


class _DDiTOptingIn(_OldDDiT):
    @property
    def capabilities(self) -> tuple[str, ...]:
        return ("attention_structure",)


class _NeedsStructure:
    requires_network = ("attention_structure",)


class _NeedsNothing:
    pass


def _refused(network: object, *words: str) -> None:
    process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
    with pytest.raises(IncompatibleComponentsError) as caught:
        check_capabilities(_NeedsStructure(), network=network, process=process)
    for word in words:
        assert word in str(caught.value), str(caught.value)
    check_capabilities(_NeedsNothing(), network=network, process=process)


def test_an_unrelated_mixin_that_overrides_the_method_voids_the_declaration() -> None:
    mixed = _MixedTransformer(_transformer().config)
    assert _capabilities_of(mixed, "forward") == ()
    _refused(mixed, "_ForwardMixin overrides forward")
    masked = _MixedMasked(LogLinearInterpolatingSchedule(), MASK)
    assert _capabilities_of(masked, "corrupt") == ()


def test_a_diamond_compares_positions_in_the_mro() -> None:
    diamond = _Diamond(_ddit().config)
    assert _capabilities_of(diamond, "forward") == ()
    _refused(diamond, "_Left overrides forward")


def test_an_overriding_class_opts_in_by_declaring_on_its_class() -> None:
    redeclared = _RedeclaredDDiT(_ddit().config)
    check_capabilities(
        _NeedsStructure(),
        network=redeclared,
        process=MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK),
    )
    opting_in = _DDiTOptingIn(_ddit().config)
    assert _capabilities_of(opting_in, "forward") == ("attention_structure",)
    _refused(_OldDDiT(_ddit().config), "_OldDDiT overrides forward")


def test_capabilities_on_the_instance_declare_nothing() -> None:
    _refused(_InitDeclared(_ddit().config), "on the instance", "on the class")
    _refused(_PlainNetwork(), "declares no capabilities on its class", "instance")


def test_wrappers_declare_nothing() -> None:
    network = _ddit()
    _refused(_Forwarding(network), "_Forwarding declares no capabilities")
    compiled = torch.compile(network, backend="eager")
    _refused(compiled, type(compiled).__name__)


def test_every_built_in_declares_its_intended_set() -> None:
    schedule = LogLinearInterpolatingSchedule()
    assert _capabilities_of(MaskedDiffusion(schedule, MASK), "corrupt") == (
        "positionwise_time",
    )
    assert _capabilities_of(UniformDiffusion(schedule, V), "corrupt") == (
        "positionwise_time",
    )
    assert _capabilities_of(GaussianDiffusion(CosineGaussianSchedule()), "corrupt") == (
        "positionwise_time",
    )
    # The cache of a clean prefix: the DDiT without time conditioning, and the
    # Nemotron-Labs-Diffusion and unshifted Dream ports (their small
    # configurations use the rotary embeddings "yarn" and "default"), and
    # LLaDA in every configuration.
    assert _capabilities_of(_ddit(), "forward") == LAYOUT_AND_CACHE
    structure_and_positions = ("attention_structure", "position_ids")
    assert _capabilities_of(_ddit(True), "forward") == structure_and_positions
    assert _capabilities_of(_transformer(), "forward") == structure_and_positions
    assert _capabilities_of(_nemotron(), "forward") == LAYOUT_AND_CACHE
    assert "forward" in vars(NemotronDiffusionModel)
    assert isinstance(vars(NemotronDiffusionModel)["capabilities"], property)
    assert "forward" in vars(LLaDAModel)
    assert vars(LLaDAModel)["capabilities"] == LAYOUT_AND_CACHE
    assert "forward" in vars(DreamModel)
    assert isinstance(vars(DreamModel)["capabilities"], property)
    assert _capabilities_of(_dream_network(), "forward") == LAYOUT_AND_CACHE
    assert _capabilities_of(_dream_network(shift_logits=True), "forward") == (
        "positionwise_time",
    )
    assert "forward" in vars(ELFModel)
    assert vars(ELFModel)["capabilities"] == ("self_condition",)


# --- a time that is not a tensor is refused on the prediction path ---------------


NON_TENSOR_TIMES = {
    "float": 0.5,
    "int": 1,
    "none": None,
    "tuple": (0.3, 0.7),
    "numpy_scalar": np.float64(0.5),
}
# Networks that read the time and networks that ignore it.
REFUSING_NETWORKS = ["ddit_time", "transformer", "llada", "dream", "nemotron"]


@dataclasses.dataclass
class _UncheckedState(DiffusionState):
    """A subclass whose ``__post_init__`` does not call the base's, so that
    only ``predict`` checks it."""

    def __post_init__(self) -> None:
        pass


def _refused_before_the_network(model: DiffusionLanguageModel, call: Any) -> None:
    calls: list[object] = []
    model.network.register_forward_pre_hook(lambda *args: calls.append(args))
    with pytest.raises(TypeError) as caught, torch.no_grad():
        call()
    message = str(caught.value)
    assert "t must be a torch.Tensor" in message and "torch.tensor(t)" in message
    assert not calls


@pytest.mark.parametrize("time", NON_TENSOR_TIMES.values(), ids=NON_TENSOR_TIMES)
@pytest.mark.parametrize("name", REFUSING_NETWORKS)
def test_predict_refuses_a_time_that_is_not_a_tensor(name: str, time: object) -> None:
    model = _model(name)
    assigned = DiffusionState(x=_tokens(), t=_times())
    assigned.t = time  # ty: ignore[invalid-assignment] - the value the test refuses
    unchecked = _UncheckedState(x=_tokens(), t=time)  # ty: ignore[invalid-argument-type] - the value the test refuses

    _refused_before_the_network(model, lambda: model.predict(assigned))
    _refused_before_the_network(model, lambda: model.predict(unchecked))


# Without ``timestep`` (``None``), ``forward`` trains instead of predicting.
NUMBER_LIKE_TIMES = {k: v for k, v in NON_TENSOR_TIMES.items() if v is not None}


@pytest.mark.parametrize("time", NUMBER_LIKE_TIMES.values(), ids=NUMBER_LIKE_TIMES)
@pytest.mark.parametrize("name", REFUSING_NETWORKS)
def test_forward_refuses_a_timestep_that_is_not_a_tensor(
    name: str, time: object
) -> None:
    model = _model(name)

    _refused_before_the_network(
        model,
        lambda: model(input_ids=_tokens(), timestep=time),
    )


def test_the_total_noise_time_input_refuses_a_time_that_is_not_a_tensor() -> None:
    model = DiffusionLanguageModel(sedd_config(network=_ddit(True).config)).eval()
    state = DiffusionState(x=_tokens(), t=_times())
    state.t = 0.5  # ty: ignore[invalid-assignment] - the value the test refuses

    _refused_before_the_network(model, lambda: model.predict(state))


# The log-probabilities of ``_model(name)`` on ``_tokens()`` with the time
# given as the Python number 0.4, which these networks (they ignore the time)
# used to receive as it was: the sum in float64 and entries ``[1, 5, :4]``.
# The migration to ``torch.tensor(0.4)`` must reproduce them exactly.
PINNED_NUMBER_TIME_OUTPUTS = {
    "llada": (
        -6397.678160905838,
        [
            -4.137528419494629,
            -4.049510955810547,
            -4.051647186279297,
            -3.952354669570923,
        ],
    ),
    "dream": (
        -6398.05570435524,
        [
            -4.138023376464844,
            -4.1881489753723145,
            -4.269556999206543,
            -4.157402992248535,
        ],
    ),
    "nemotron": (
        -6397.988931655884,
        [-4.071295738220215, -4.096782207489014, -4.29794454574585, -4.032638072967529],
    ),
}


@pytest.mark.parametrize("name", PINNED_NUMBER_TIME_OUTPUTS)
def test_a_number_given_as_a_tensor_time_reproduces_the_number_time_output(
    name: str,
) -> None:
    total, entries = PINNED_NUMBER_TIME_OUTPUTS[name]
    out = _logits(_model(name), DiffusionState(x=_tokens(), t=torch.tensor(0.4)))

    assert out.dtype == torch.float32 and out.shape == (B, L, V)
    assert out.double().sum().item() == total
    assert out[1, 5, :4].tolist() == entries


# --- padding under eager attention -----------------------------------------------


def _eager_and_sdpa(
    name: str, side: str, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor]:
    """The logits of the same network under SDPA and under eager attention for
    a batch with one padded row (``side``: where its padding is), and the
    validity mask."""
    from tests.models.test_prefix_cache_ports import _network

    port, shift = {
        "dream_shifted": ("dream", True),
        "dream": ("dream", False),
        "nemotron": ("nemotron", False),
    }[name]
    valid = torch.ones(B, L, dtype=torch.bool)
    if side == "left":
        valid[0, :3] = False
    else:
        valid[0, -3:] = False
    tokens = _tokens()
    outputs = []
    for attention in ("sdpa", "eager"):
        network = _network(port, shift=shift, attention=attention, dtype=dtype)
        with torch.no_grad():
            outputs.append(network(input_ids=tokens, attention_mask=valid).logits)
    return outputs[0], outputs[1], valid


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("name", ["dream_shifted", "dream", "nemotron"])
def test_padding_under_eager_attention_agrees_with_sdpa(
    name: str, side: str, dtype: torch.dtype
) -> None:
    """Eager attention adds a mask to the scores, so a padding mask must reach
    it as an additive bias, not as booleans (which would add 1 and 0 and hide
    no key)."""
    sdpa, eager, valid = _eager_and_sdpa(name, side, dtype)
    # transformers' eager attention takes its softmax in float32 also for a
    # float64 network, so the two agree to float32's tolerance.
    torch.testing.assert_close(eager[valid].float(), sdpa[valid].float())
    assert bool(eager.isfinite().all())


class _MaskSeen:
    """Records the ``attention_mask`` that reaches the backbone."""

    def __init__(self, backbone: torch.nn.Module) -> None:
        self.masks: list[Any] = []
        backbone.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module: torch.nn.Module, args: Any, kwargs: Any) -> None:
        self.masks.append(kwargs.get("attention_mask"))


def test_dream_padding_reaches_sdpa_as_booleans_and_eager_as_a_bias() -> None:
    """Under SDPA the padding mask stays the boolean mask of pairs of valid
    positions that the publishers' routine passes (the exactness against
    their outputs rests on it); without padding no mask is passed."""
    from tests.models.test_prefix_cache_ports import _network

    valid = torch.ones(B, L, dtype=torch.bool)
    valid[0, :3] = False
    pairs = (valid.unsqueeze(-1) & valid.unsqueeze(-2)).unsqueeze(1)
    for attention in ("sdpa", "eager"):
        network = _network("dream", shift=True, attention=attention)
        seen = _MaskSeen(network.model)
        with torch.no_grad():
            network(input_ids=_tokens(), attention_mask=valid)
            network(input_ids=_tokens(), attention_mask=torch.ones_like(valid))
        mask, unpadded = seen.masks
        assert unpadded is None
        if attention == "sdpa":
            assert mask.dtype == torch.bool and torch.equal(mask, pairs)
        else:
            # The pairs of valid positions, and each padded query's own key.
            assert mask.dtype == torch.float32
            assert torch.equal(mask == 0, pairs | torch.eye(L, dtype=torch.bool))


def _shifted_dream_with_a_hole(attention: str, tokens: Tensor) -> Tensor:
    from tests.models.test_prefix_cache_ports import _network

    valid = torch.ones(B, L, dtype=torch.bool)
    valid[0, 4] = False
    network = _network("dream", shift=True, attention=attention)
    with torch.no_grad():
        return network(input_ids=tokens, attention_mask=valid).logits


def test_a_hole_with_the_shift_agrees_but_after_the_hole() -> None:
    """With ``shift_logits`` and an invalid position inside a row (position 4
    of row 0), eager and SDPA attention agree at every valid position except
    the one directly after the hole, whose output comes from the hole's
    hidden state (excluded: see the next test)."""
    tokens = _tokens()
    sdpa = _shifted_dream_with_a_hole("sdpa", tokens)
    eager = _shifted_dream_with_a_hole("eager", tokens)
    compared = torch.ones(B, L, dtype=torch.bool)
    compared[0, 4:6] = False
    torch.testing.assert_close(eager[compared], sdpa[compared])


def test_the_output_after_a_hole_depends_on_the_padded_token() -> None:
    """Why the position after a hole is excluded: under SDPA its shifted
    output changes when only the padded token changes, so it is no
    prediction of anything; the other positions do not change."""
    tokens = _tokens()
    other = tokens.clone()
    other[0, 4] = (tokens[0, 4] + 7) % MASK
    first = _shifted_dream_with_a_hole("sdpa", tokens)
    second = _shifted_dream_with_a_hole("sdpa", other)
    assert float((first[0, 5] - second[0, 5]).abs().max()) > 1e-2
    unaffected = torch.ones(B, L, dtype=torch.bool)
    unaffected[0, 5] = False
    assert torch.equal(first[unaffected], second[unaffected])
