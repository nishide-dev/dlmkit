"""A structured attention mask, external position ids and a time per position
through the model's ``predict`` and the networks that declare them (DDiT,
Transformer, the Nemotron-Labs-Diffusion port)."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    NemotronDiffusionModel,
    TransformerConfig,
    TransformerModel,
    llada_config,
    mdlm_config,
    nemotron_diffusion_config,
)
from dlmkit.types import DiffusionState
from tests.models.ports.test_nemotron_diffusion import _config as _nemotron_config
from tests.models.ports.test_ports import _llada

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


NETWORKS: dict[str, Callable[[], Any]] = {
    "ddit": _ddit,
    "ddit_time": lambda: _ddit(time_conditioning=True),
    "transformer": _transformer,
    "nemotron": _nemotron,
}


def _model(name: str) -> DiffusionLanguageModel:
    network = NETWORKS[name]()
    if name == "nemotron":
        model = DiffusionLanguageModel(
            nemotron_diffusion_config(network=network.config)
        )
    else:
        model = DiffusionLanguageModel(mdlm_config(network=network.config))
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


# --- E5: what changes nothing changes nothing, bit for bit ----------------------


@pytest.mark.parametrize("name", list(NETWORKS))
def test_explicit_positions_zero_to_l_give_the_output_without_them(name: str) -> None:
    network = NETWORKS[name]()
    tokens = _tokens()
    plain = _raw(network, tokens)

    assert torch.equal(_raw(network, tokens, position_ids=torch.arange(L)[None]), plain)
    assert torch.equal(
        _raw(network, tokens, position_ids=torch.arange(L).expand(B, L)), plain
    )


@pytest.mark.parametrize("name", ["ddit", "ddit_time", "transformer"])
def test_a_structure_that_allows_everything_gives_the_output_without_it(
    name: str,
) -> None:
    network = NETWORKS[name]()
    tokens = _tokens()
    allowed = torch.ones(B, 1, L, L, dtype=torch.bool)

    assert torch.equal(
        _raw(network, tokens, attention_mask=allowed), _raw(network, tokens)
    )


@pytest.mark.parametrize("name", ["ddit", "ddit_time", "transformer", "nemotron"])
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

    assert torch.equal(first[:, : 2 * BLOCK], second[:, : 2 * BLOCK])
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


def test_predict_refuses_what_the_network_does_not_declare() -> None:
    model = DiffusionLanguageModel(llada_config(network=_llada())).eval()
    tokens = _tokens()
    states = {
        "attention_structure": DiffusionState(
            x=tokens, t=_times(), attention_structure=_block_causal(L, BLOCK)
        ),
        "position_ids": DiffusionState(
            x=tokens, t=_times(), position_ids=torch.arange(L)[None]
        ),
        "positionwise_time": DiffusionState(x=tokens, t=torch.zeros(B, L)),
    }
    for capability, state in states.items():
        with pytest.raises(IncompatibleComponentsError, match=capability):
            model.predict(state)


def test_predict_refuses_a_time_per_position_for_a_time_conditioned_network() -> None:
    model = _model("ddit_time")
    with pytest.raises(IncompatibleComponentsError, match="positionwise_time"):
        model.predict(DiffusionState(x=_tokens(), t=torch.zeros(B, L)))


@pytest.mark.parametrize("name", ["ddit", "transformer", "nemotron"])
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
