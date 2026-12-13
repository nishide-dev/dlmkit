"""How the ports that run a transformers backbone (Nemotron-Labs-Diffusion
and Dream) hand a structured mask ``[B, 1, q, p + q]`` to the backbone
(``p`` cached positions), and what reaches the attention.

The rule (``structured_backbone_arguments``), decided from the mask the
network receives (padding included), every row alike:

1. every entry allowed: no mask;
2. a causal structure with nothing cached and consecutive positions: no mask
   and transformers' per-call ``is_causal=True``;
3. causal rows after ``p`` cached positions (row ``i`` allows keys
   ``0 .. p + i``), ``q > 1``, consecutive positions: the same, so
   transformers builds its own causal mask;
4. anything else: the additive bias, as before.

A configuration under which the backbone could restrict attention by itself
(a sliding window, chunked attention, layer types other than full attention)
keeps the bias, and an attention implementation other than SDPA and eager is
refused before any argument is chosen.

What reaches ``scaled_dot_product_attention`` follows transformers' own
handling: no mask lets it keep grouped key and value heads with
``enable_gqa``; a mask makes it repeat them. Under eager attention,
transformers builds an additive mask itself for the causal cases. The
outputs are compared with the bias route on small random networks on the
CPU: these are checks of the named configurations, not a claim about other
kernels or devices.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, NamedTuple

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import DynamicCache
from transformers.models.ministral3 import modeling_ministral3
from transformers.models.qwen2 import modeling_qwen2

from dlmkit.models import DreamModel, NemotronDiffusionModel
from dlmkit.models._layers import (
    structured_attention_bias,
    structured_backbone_arguments,
)
from dlmkit.models._prefix_cache import backbone_cache_keyword
from dlmkit.types import DiffusionState
from tests.models.test_prefix_cache_ports import (
    ATTENTION,
    MASK,
    PORTS,
    Network,
    _dream_config,
    _model,
    _nemotron_config,
    _ready,
    _tokens,
)

pytestmark = pytest.mark.filterwarnings("error")

FLOATS = [torch.float32, torch.bfloat16]
WINDOW = 2


def _network(
    port: str,
    *,
    attention: str = "sdpa",
    dtype: torch.dtype = torch.float32,
    grouped: bool = True,
    seed: int = 0,
) -> Network:
    """A fresh network with 4 query heads and 2 key and value heads
    (``grouped``) or 4 of each; the same arguments give the same weights."""
    if port == "nemotron":
        nemotron = _nemotron_config()
        if not grouped:
            nemotron.num_key_value_heads = nemotron.num_attention_heads
        network: Network = NemotronDiffusionModel(nemotron)
    else:
        dream = _dream_config()
        if not grouped:
            dream.num_key_value_heads = dream.num_attention_heads
        network = DreamModel(dream)
    _ready(network, attention, dtype, seed)
    return network


def _all(batch: int, queries: int, keys: int) -> Tensor:
    return torch.ones(batch, 1, queries, keys, dtype=torch.bool)


def _causal(batch: int, queries: int, past: int = 0) -> Tensor:
    """Rows ``past .. past + queries - 1`` of a causal structure."""
    rows = torch.ones(queries, past + queries, dtype=torch.bool).tril(past)
    return rows.expand(batch, 1, queries, past + queries).clone()


def _arange(batch: int, start: int, length: int) -> Tensor:
    return torch.arange(start, start + length)[None].expand(batch, length)


# --- the rule ---------------------------------------------------------------------


@pytest.mark.parametrize("port", PORTS)
def test_every_key_allowed_gives_no_mask_for_any_query_length(port: str) -> None:
    network = _network(port)
    for queries, past in [(1, 6), (1, 0), (3, 0), (3, 4)]:
        allowed = _all(2, queries, past + queries)
        arguments = structured_backbone_arguments(network, allowed, None, past)
        assert arguments == {"attention_mask": None}


@pytest.mark.parametrize("port", PORTS)
def test_every_key_allowed_takes_no_mask_whatever_the_positions(port: str) -> None:
    """No guard on the positions for this case: transformers' bidirectional
    fallback is not given them (see the fallback test below)."""
    network = _network(port)
    positions = torch.tensor([[0, 1, 2, 0, 1, 2]]).expand(2, 6)
    arguments = structured_backbone_arguments(network, _all(2, 6, 6), positions, 0)
    assert arguments == {"attention_mask": None}


@pytest.mark.parametrize("port", PORTS)
def test_a_causal_structure_with_nothing_cached_gives_is_causal(port: str) -> None:
    network = _network(port)
    expected = {"attention_mask": None, "is_causal": True}
    allowed = _causal(2, 5)
    assert structured_backbone_arguments(network, allowed, None, 0) == expected
    for start in (0, 3):
        positions = _arange(2, start, 5)
        assert structured_backbone_arguments(network, allowed, positions, 0) == expected


@pytest.mark.parametrize("port", PORTS)
def test_causal_rows_after_cached_positions_give_is_causal(port: str) -> None:
    network = _network(port)
    allowed = _causal(2, 3, past=5)
    for positions in (None, _arange(2, 5, 3)):
        arguments = structured_backbone_arguments(network, allowed, positions, 5)
        assert arguments == {"attention_mask": None, "is_causal": True}


@pytest.mark.parametrize("port", PORTS)
def test_a_one_position_causal_row_allows_every_key(port: str) -> None:
    network = _network(port)
    arguments = structured_backbone_arguments(network, _causal(2, 1, past=5), None, 5)
    assert arguments == {"attention_mask": None}


def _keeps_the_bias(network: Network, allowed: Tensor, arguments: dict[str, Any]):
    assert set(arguments) == {"attention_mask"}
    assert torch.equal(
        arguments["attention_mask"], structured_attention_bias(network, allowed)
    )


@pytest.mark.parametrize("port", PORTS)
def test_non_consecutive_positions_keep_the_bias_on_the_causal_cases(
    port: str,
) -> None:
    """Without a mask and a cache, transformers would read non-consecutive
    positions as packed sequences and split the attention."""
    network = _network(port)
    gap = torch.tensor([[0, 1, 2, 4, 5]]).expand(2, 5)
    _keeps_the_bias(
        network,
        _causal(2, 5),
        structured_backbone_arguments(network, _causal(2, 5), gap, 0),
    )
    after = torch.tensor([[5, 6, 8]]).expand(2, 3)
    allowed = _causal(2, 3, past=5)
    _keeps_the_bias(
        network, allowed, structured_backbone_arguments(network, allowed, after, 5)
    )


@pytest.mark.parametrize("port", PORTS)
def test_other_structures_and_mixed_rows_keep_the_bias(port: str) -> None:
    network = _network(port)
    # The block structure of an uncached block call: a causal prefix and a
    # block of three that attends to every position.
    block = torch.ones(7, 7, dtype=torch.bool).tril()
    block[4:] = True
    cases = [block.expand(2, 1, 7, 7)]
    # One row causal, the other allowing every key.
    mixed = _causal(2, 5)
    mixed[1] = True
    cases.append(mixed)
    # One row allowing every key, the other missing one key.
    missing = _all(2, 3, 8)
    missing[0, :, :, 2] = False
    cases.append(missing)
    # Rows after five cached positions that each see one key fewer than
    # causal rows would.
    cases.append(torch.ones(3, 8, dtype=torch.bool).tril(4).expand(2, 1, 3, 8))
    for allowed in cases:
        past = allowed.shape[-1] - allowed.shape[-2]
        _keeps_the_bias(
            network,
            allowed,
            structured_backbone_arguments(network, allowed, None, past),
        )


RESTRICTIONS = [
    {"sliding_window": WINDOW},
    {"layer_types": ["full_attention", "sliding_attention"]},
    {"attention_chunk_size": WINDOW},
]


@pytest.mark.parametrize(
    "setting", RESTRICTIONS, ids=["sliding_window", "layer_types", "chunk"]
)
@pytest.mark.parametrize("port", PORTS)
def test_a_configuration_that_restricts_attention_keeps_the_bias_in_every_case(
    port: str, setting: dict[str, Any]
) -> None:
    network = _network(port)
    for name, value in setting.items():
        setattr(network.config, name, value)
    for allowed, past in [
        (_all(2, 1, 7), 6),
        (_all(2, 3, 7), 4),
        (_causal(2, 5), 0),
        (_causal(2, 3, past=5), 5),
    ]:
        _keeps_the_bias(
            network,
            allowed,
            structured_backbone_arguments(network, allowed, None, past),
        )


@pytest.mark.parametrize("port", PORTS)
def test_another_attention_implementation_is_refused_before_any_case(
    port: str,
) -> None:
    network = _network(port)
    network.set_attn_implementation("flex_attention")
    for allowed, past in [
        (_all(2, 1, 7), 6),
        (_all(2, 3, 3), 0),
        (_causal(2, 5), 0),
        (_causal(2, 3, past=5), 5),
        (_causal(2, 5)[..., :4, :].clone(), 0),
    ]:
        with pytest.raises(ValueError, match="sdpa or eager"):
            structured_backbone_arguments(network, allowed, None, past)


# --- what reaches scaled_dot_product_attention ------------------------------------


class _Call(NamedTuple):
    query_heads: int
    key_heads: int
    keys: int
    mask: Tensor | None
    is_causal: bool
    enable_gqa: bool


@contextmanager
def _sdpa_calls(monkeypatch: pytest.MonkeyPatch) -> Generator[list[_Call]]:
    """Records the arguments of every ``scaled_dot_product_attention`` call
    (the function is wrapped, not replaced)."""
    calls: list[_Call] = []
    original: Callable[..., Tensor] = F.scaled_dot_product_attention

    def spy(query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any):
        mask = kwargs.get("attn_mask", args[0] if args else None)
        calls.append(
            _Call(
                query.shape[1],
                key.shape[1],
                key.shape[2],
                mask,
                bool(kwargs.get("is_causal", False)),
                bool(kwargs.get("enable_gqa", False)),
            )
        )
        return original(query, key, value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
        yield calls


def _prefilled(network: Network, ids: Tensor, prefix: int) -> DynamicCache:
    """A cache of the first ``prefix`` positions, filled by the backbone's
    causal call with an explicit bias (the route before this rule)."""
    cache = DynamicCache()
    allowed = _causal(ids.shape[0], prefix)
    network.model(
        input_ids=ids[:, :prefix],
        attention_mask=structured_attention_bias(network, allowed),
        position_ids=_arange(ids.shape[0], 0, prefix),
        **{backbone_cache_keyword(network.model): cache},
    )
    return cache


class _Case(NamedTuple):
    name: str
    prefix: int  # cached positions before the call
    allowed: Tensor  # [B, 1, q, prefix + q]


CASES = [
    _Case("every key, cached", 5, _all(2, 3, 8)),
    _Case("every key, uncached", 0, _all(2, 6, 6)),
    _Case("causal, nothing cached", 0, _causal(2, 6)),
    _Case("causal after the cache", 5, _causal(2, 3, past=5)),
]


def _call(network: Network, ids: Tensor, case: _Case, route: str) -> Tensor:
    """The network's logits for ``case`` on ``ids`` (``[B, prefix + q]``):
    through the port (``"port"``) or through the backbone with the explicit
    bias (``"bias"``)."""
    batch, prefix = ids.shape[0], case.prefix
    queries = case.allowed.shape[-2]
    positions = _arange(batch, prefix, queries)
    cache = _prefilled(network, ids, prefix) if prefix else None
    new = ids[:, prefix:]
    if route == "port":
        return network(
            input_ids=new,
            attention_mask=case.allowed,
            position_ids=positions,
            cache=cache,
        ).logits
    keyword = {backbone_cache_keyword(network.model): cache} if cache else {}
    hidden = network.model(
        input_ids=new,
        attention_mask=structured_attention_bias(network, case.allowed),
        position_ids=positions,
        **keyword,
    ).last_hidden_state
    return network.lm_head(hidden)


@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "not_grouped"])
@pytest.mark.parametrize("port", PORTS)
def test_what_reaches_sdpa_in_each_case(
    port: str, grouped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = _network(port, grouped=grouped)
    config = network.config
    query_heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    with torch.no_grad():
        for case in CASES:
            ids = _tokens(2, case.prefix + case.allowed.shape[-2], seed=3)
            with _sdpa_calls(monkeypatch) as calls:
                _call(network, ids, case, "port")
            queries = case.allowed.shape[-2]
            # The prefill of the cache (if any) comes first; then the call.
            layers = config.num_hidden_layers
            assert len(calls) == layers * (2 if case.prefix else 1), case.name
            for call in calls[-layers:]:
                assert call.query_heads == query_heads, case.name
                assert call.keys == case.prefix + queries, case.name
                if case.name == "causal after the cache":
                    # transformers' own causal mask; the heads are repeated.
                    assert call.mask is not None and call.mask.dtype == torch.bool
                    assert torch.equal(call.mask.expand_as(case.allowed), case.allowed)
                    assert call.key_heads == query_heads
                    assert not call.is_causal and not call.enable_gqa
                else:
                    assert call.mask is None, case.name
                    assert call.is_causal == (case.name == "causal, nothing cached")
                    assert call.key_heads == kv_heads, case.name
                    assert call.enable_gqa == grouped, case.name


@pytest.mark.parametrize("port", PORTS)
def test_the_uncached_block_structure_still_reaches_sdpa_as_the_bias(
    port: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = _network(port)
    block = torch.ones(7, 7, dtype=torch.bool).tril()
    block[4:] = True
    allowed = block.expand(2, 1, 7, 7)
    with torch.no_grad(), _sdpa_calls(monkeypatch) as calls:
        network(input_ids=_tokens(2, 7, seed=4), attention_mask=allowed)
    bias = structured_attention_bias(network, allowed)
    assert calls and all(
        call.mask is not None and torch.equal(call.mask, bias) for call in calls
    )


# --- eager attention --------------------------------------------------------------


@contextmanager
def _eager_masks(monkeypatch: pytest.MonkeyPatch) -> Generator[list[Tensor | None]]:
    """Records the mask each layer gives transformers' eager attention."""
    masks: list[Tensor | None] = []
    with monkeypatch.context() as patch:
        for module in (modeling_ministral3, modeling_qwen2):
            original = module.eager_attention_forward

            def spy(
                m: Any,
                q: Tensor,
                k: Tensor,
                v: Tensor,
                mask: Any,
                *a: Any,
                _original: Callable[..., Any] = original,
                **kw: Any,
            ) -> Any:
                masks.append(mask)
                return _original(m, q, k, v, mask, *a, **kw)

            patch.setattr(module, "eager_attention_forward", spy)
        yield masks


@pytest.mark.parametrize("port", PORTS)
def test_what_reaches_eager_attention_in_each_case(
    port: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No mask when every key is allowed; for the causal cases transformers'
    own additive causal mask, which has the values of the port's bias."""
    network = _network(port, attention="eager")
    with torch.no_grad():
        for case in CASES:
            ids = _tokens(2, case.prefix + case.allowed.shape[-2], seed=5)
            with _eager_masks(monkeypatch) as masks:
                _call(network, ids, case, "port")
            layers = network.config.num_hidden_layers
            assert len(masks) == layers * (2 if case.prefix else 1), case.name
            for mask in masks[-layers:]:
                if case.name.startswith("every key"):
                    assert mask is None, case.name
                else:
                    assert mask is not None and mask.is_floating_point(), case.name
                    assert torch.equal(
                        mask.expand(case.allowed.shape),
                        structured_attention_bias(network, case.allowed),
                    ), case.name


# --- outputs against the bias route (named configurations, CPU) -------------------


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("dtype", FLOATS, ids=str)
@pytest.mark.parametrize("grouped", [True, False], ids=["grouped", "not_grouped"])
@pytest.mark.parametrize("port", PORTS)
def test_each_case_gives_the_bits_of_the_bias_route(
    port: str, grouped: bool, dtype: torch.dtype, attention: str
) -> None:
    network = _network(port, attention=attention, dtype=dtype, grouped=grouped)
    with torch.no_grad():
        for case in CASES:
            ids = _tokens(2, case.prefix + case.allowed.shape[-2], seed=6)
            port_logits = _call(network, ids, case, "port")
            bias_logits = _call(network, ids, case, "bias")
            assert torch.equal(port_logits, bias_logits), case.name


@pytest.mark.parametrize("port", PORTS)
def test_the_bidirectional_fallback_ignores_non_consecutive_positions(
    port: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """transformers' fallback for a backbone configured as bidirectional is
    not given the positions, so they cannot be read as packed sequences: no
    mask gives the output of the explicit zero bias. If transformers starts
    passing the positions there, this test fails."""
    network = _network(port, dtype=torch.float64)
    ids = _tokens(2, 6, seed=7)
    positions = torch.tensor([[0, 1, 2, 0, 1, 2]]).expand(2, 6)
    allowed = _all(2, 6, 6)
    with torch.no_grad():
        with _sdpa_calls(monkeypatch) as calls:
            port_logits = network(
                input_ids=ids, attention_mask=allowed, position_ids=positions
            ).logits
        assert calls and all(call.mask is None for call in calls)
        hidden = network.model(
            input_ids=ids,
            attention_mask=structured_attention_bias(network, allowed),
            position_ids=positions,
        ).last_hidden_state
    assert torch.equal(port_logits, network.lm_head(hidden))


# --- padding through predict --------------------------------------------------


def _causal_state(x: Tensor, valid: Tensor) -> DiffusionState:
    length = x.shape[1]
    return DiffusionState(
        x=x,
        t=torch.zeros(x.shape),
        attention_mask=valid,
        attention_structure=torch.ones(length, length, dtype=torch.bool).tril()[
            None, None
        ],
        position_ids=torch.arange(length)[None],
    )


@pytest.mark.parametrize("port", PORTS)
def test_padding_is_decided_from_the_mask_the_network_receives(
    port: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left padding makes a causal structure non-causal (a valid query may
    not see a padded key before it): the bias. One padded position at the
    end of a causal structure leaves it causal (no valid query sees a later
    key, and the padded query keeps its own key): transformers' causal
    route, with the output of the unpadded call at the valid positions."""
    model = _model(port, dtype=torch.float64)
    x = _tokens(2, 6, seed=8)
    left = torch.ones(2, 6, dtype=torch.bool)
    left[0, :2] = False
    right = torch.ones(2, 6, dtype=torch.bool)
    right[1, 5] = False
    with torch.no_grad():
        with _sdpa_calls(monkeypatch) as calls:
            model.predict(_causal_state(x, left))
        assert calls and all(
            call.mask is not None and call.mask.is_floating_point() for call in calls
        )
        with _sdpa_calls(monkeypatch) as calls:
            predicted = model.predict(_causal_state(x, right))
        assert calls and all(call.mask is None and call.is_causal for call in calls)
        unpadded = model.predict(_causal_state(x, torch.ones(2, 6, dtype=torch.bool)))
    assert predicted.log_probs is not None and unpadded.log_probs is not None
    assert torch.equal(predicted.log_probs[0], unpadded.log_probs[0])
    assert torch.equal(predicted.log_probs[1, :5], unpadded.log_probs[1, :5])


# --- the configuration's is_causal ------------------------------------------------


@pytest.mark.parametrize("port", PORTS)
def test_the_configuration_stays_bidirectional_after_a_causal_call(
    port: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = _network(port)
    ids = _tokens(2, 6, seed=9)
    with torch.no_grad():
        network(input_ids=ids, attention_mask=_causal(2, 6))
    assert network.config.is_causal is False

    def fail(*_: Any, **__: Any) -> Any:
        raise RuntimeError("a failing layer")

    monkeypatch.setattr(network.model.layers[1], "forward", fail)
    with pytest.raises(RuntimeError, match="a failing layer"), torch.no_grad():
        network(input_ids=ids, attention_mask=_causal(2, 6))
    assert network.config.is_causal is False
    monkeypatch.undo()
    # A call without a mask is still bidirectional.
    with torch.no_grad():
        plain = network(input_ids=ids).logits
        explicit = _call(network, ids, CASES[1], "bias")
    assert torch.equal(plain, explicit)


# --- training -------------------------------------------------------------------


@pytest.mark.parametrize("port", PORTS)
def test_gradients_agree_with_the_bias_route_with_dropout_disabled(port: str) -> None:
    """The rule changes how an equivalent mask is expressed, also in
    training. With dropout disabled the loss and its gradients agree with
    the bias route (checked within float64 rounding; dropout, gradient
    checkpointing and compilation are not covered)."""
    network = _network(port, dtype=torch.float64)
    network.config.attention_dropout = 0.0
    network.train()
    ids = _tokens(2, 6, seed=10)
    gradients = []
    for route in ("port", "bias"):
        network.zero_grad()
        for case in (CASES[2], CASES[1]):
            _call(network, ids, case, route).square().mean().backward()
        gradients.append(
            {
                name: p.grad.clone()
                for name, p in network.named_parameters()
                if p.grad is not None
            }
        )
    assert gradients[0].keys() == gradients[1].keys() and gradients[0]
    for name, gradient in gradients[0].items():
        torch.testing.assert_close(gradient, gradients[1][name], rtol=1e-12, atol=1e-12)


# --- a configuration that is causal by itself -----------------------------------


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("port", PORTS)
def test_a_causal_configuration_keeps_the_bias_of_longer_structures(
    port: str, attention: str
) -> None:
    """The ports are configured as bidirectional (``config.is_causal`` is
    False); the cases without a mask assume it. Under a configuration that
    is causal by itself, no mask would let transformers attend causally, so
    every structure of more than one query position keeps the bias: an early
    query still sees a later token that the structure allows."""
    network = _network(port, attention=attention, dtype=torch.float64)
    network.config.is_causal = True
    for allowed, past in [
        (_all(2, 6, 6), 0),
        (_all(2, 3, 8), 5),
        (_causal(2, 5), 0),
        (_causal(2, 3, past=5), 5),
    ]:
        _keeps_the_bias(
            network,
            allowed,
            structured_backbone_arguments(network, allowed, None, past),
        )
    ids = _tokens(2, 6, seed=11)
    changed = ids.clone()
    changed[:, -1] = (changed[:, -1] + 1) % MASK
    with torch.no_grad():
        before = network(input_ids=ids, attention_mask=_all(2, 6, 6)).logits
        after = network(input_ids=changed, attention_mask=_all(2, 6, 6)).logits
        explicit = _call(network, ids, CASES[1], "bias")
    assert not torch.equal(before[:, 0], after[:, 0])
    assert torch.equal(before, explicit)


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("port", PORTS)
def test_a_causal_configuration_still_gives_one_query_no_mask(
    port: str, attention: str
) -> None:
    """One query position attends to every key either way: transformers
    makes a one-position query non-causal, so the call without a mask is
    right under a causal configuration too, and gives the bias route's
    output."""
    network = _network(port, attention=attention, dtype=torch.float64)
    network.config.is_causal = True
    case = _Case("one query after the cache", 6, _all(2, 1, 7))
    arguments = structured_backbone_arguments(network, case.allowed, None, 6)
    assert arguments == {"attention_mask": None}
    ids = _tokens(2, 7, seed=12)
    with torch.no_grad():
        assert torch.equal(
            _call(network, ids, case, "port"), _call(network, ids, case, "bias")
        )
