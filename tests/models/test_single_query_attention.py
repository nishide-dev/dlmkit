"""A single-position query that may attend to every key, on the ports that
run a transformers backbone (Nemotron-Labs-Diffusion and Dream).

For such a call the additive bias of the structure would be all zeros. The
ports then pass no mask, the call transformers' own decoding makes for one
new position: some transformers releases compute a one-position query with
grouped key and value heads in another arrangement when a mask is given,
which rounds differently. This is the case ``q = 1`` of the rule for every
query length, tested in ``test_backbone_attention_arguments.py``; a call with
a disallowed key in any row keeps the bias. The networks of
``test_prefix_cache_ports.py`` have grouped heads (4 query heads, 2 key and
value heads).
"""

from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache, PreTrainedModel
from transformers.modeling_utils import AttentionInterface

from dlmkit.models import DreamModel, NemotronDiffusionModel
from dlmkit.models._layers import (
    structured_attention_bias,
    structured_backbone_arguments,
)
from dlmkit.models._prefix_cache import backbone_cache_keyword
from dlmkit.types import DiffusionState
from tests.models.test_prefix_cache_ports import (
    ATTENTION,
    DTYPES,
    PORTS,
    Network,
    _close,
    _dream_config,
    _log_probs,
    _model,
    _nemotron_config,
    _network,
    _network_of,
    _ready,
    _tokens,
)

# --- the condition ---------------------------------------------------------------


def _allowed(batch: int, queries: int, keys: int) -> Tensor:
    return torch.ones(batch, 1, queries, keys, dtype=torch.bool)


def _backbone_mask(network: PreTrainedModel, allowed: Tensor) -> Any:
    """The ``attention_mask`` the port gives its backbone for ``allowed``
    after ``keys - queries`` cached positions (no positions given)."""
    past = allowed.shape[-1] - allowed.shape[-2]
    arguments = structured_backbone_arguments(network, allowed, None, past)
    assert set(arguments) == {"attention_mask"}
    return arguments["attention_mask"]


@pytest.mark.parametrize("port", PORTS)
def test_a_single_query_that_allows_every_key_gets_no_mask(port: str) -> None:
    network = _network(port)
    assert _backbone_mask(network, _allowed(2, 1, 7)) is None
    # Also without cached positions (a one-token sequence).
    assert _backbone_mask(network, _allowed(2, 1, 1)) is None


@pytest.mark.parametrize("port", PORTS)
def test_a_single_query_with_a_disallowed_key_keeps_its_bias(port: str) -> None:
    network = _network(port)
    allowed = _allowed(2, 1, 7)
    allowed[:, :, :, 3] = False
    mask = _backbone_mask(network, allowed)
    assert mask is not None
    assert torch.equal(mask, structured_attention_bias(network, allowed))


@pytest.mark.parametrize("port", PORTS)
def test_a_batch_where_only_some_rows_allow_every_key_keeps_the_bias(
    port: str,
) -> None:
    network = _network(port)
    allowed = _allowed(3, 1, 7)
    allowed[1, :, :, 0] = False
    mask = _backbone_mask(network, allowed)
    assert mask is not None
    assert torch.equal(mask, structured_attention_bias(network, allowed))
    # The rows that allow every key keep their zeros.
    assert bool((mask[0] == 0).all()) and bool((mask[2] == 0).all())


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("port", PORTS)
def test_a_longer_query_that_allows_every_key_gets_no_mask_too(
    port: str, dtype: torch.dtype
) -> None:
    """The one-position condition is the case ``q = 1`` of a rule for every
    query length (``tests/models/test_backbone_attention_arguments.py``)."""
    network = _network(port, dtype=dtype)
    for queries, keys in [(2, 2), (3, 7)]:
        assert _backbone_mask(network, _allowed(2, queries, keys)) is None


@pytest.mark.parametrize("port", PORTS)
def test_another_attention_implementation_is_still_refused(port: str) -> None:
    """The refusal of a structured mask under an attention other than SDPA
    and eager does not depend on the mask."""
    network = _network(port)
    network.set_attn_implementation("flex_attention")
    with pytest.raises(ValueError, match="sdpa or eager"):
        _backbone_mask(network, _allowed(2, 1, 7))


# --- what reaches transformers' attention ----------------------------------------


class _Masks:
    """Records the ``attention_mask`` that each layer gives transformers'
    SDPA attention function (the function is wrapped, not replaced)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.masks: list[Tensor | None] = []
        original = cast(Callable[..., Any], AttentionInterface._global_mapping["sdpa"])

        def spy(
            module: Any,
            query: Tensor,
            key: Tensor,
            value: Tensor,
            attention_mask: Tensor | None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            self.masks.append(attention_mask)
            return original(module, query, key, value, attention_mask, *args, **kwargs)

        monkeypatch.setitem(AttentionInterface._global_mapping, "sdpa", spy)

    def take(self) -> list[Tensor | None]:
        masks, self.masks = self.masks, []
        return masks


def _causal_state(x: Tensor, valid: Tensor | None = None) -> DiffusionState:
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


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("port", PORTS)
def test_a_single_query_cached_call_reaches_the_attention_without_a_mask(
    port: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A causal call of one new position over the cache (the last row of a
    causal structure allows every key): no mask in any layer, and the
    prediction agrees with the uncached prediction of the same state. The
    calls of more than one position are causal and take transformers' causal
    route, also without a mask."""
    model = _model(port, dtype=dtype)
    masks = _Masks(monkeypatch)
    x = _tokens(2, 9, seed=11)
    cache = DynamicCache()
    with torch.no_grad():
        for end in range(6, 10):
            state = _causal_state(x[:, :end])
            if end == 6:
                model.predict(state, cache=cache, commit_until=6)
                # The prompt call: six queries, causal, nothing cached.
                assert masks.take() == [None, None]
                continue
            cached = model.predict(state, cache=cache, commit_until=end)
            assert masks.take() == [None, None]
            uncached = model.predict(state)
            assert masks.take() == [None, None]
            _close(_log_probs(cached), _log_probs(uncached)[:, end - 1 :], dtype)


@pytest.mark.parametrize("port", PORTS)
def test_a_single_query_with_padding_in_one_row_keeps_the_bias(
    port: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One row with a padded key: the whole batch keeps the bias, and the
    prediction still agrees with the uncached one at the valid positions."""
    model = _model(port, dtype=torch.float64)
    masks = _Masks(monkeypatch)
    x = _tokens(2, 8, seed=12)
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[0, 2] = False
    state = _causal_state(x, valid)
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=7)
        masks.take()
        cached = model.predict(state, cache=cache)
        recorded = masks.take()
        uncached = model.predict(state)
    assert len(recorded) == 2
    for mask in recorded:
        assert mask is not None
        assert mask.shape[-2:] == (1, 8)
        assert bool((mask[0, ..., 2] < 0).all()) and bool((mask[1] == 0).all())
    _close(_log_probs(cached), _log_probs(uncached)[:, 7:], torch.float64)


@pytest.mark.parametrize("port", PORTS)
def test_a_one_token_sequence_without_a_cache_reaches_the_attention_without_a_mask(
    port: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = _network(port, dtype=torch.float64)
    masks = _Masks(monkeypatch)
    ids = _tokens(2, 1, seed=13)
    with torch.no_grad():
        structured = network(input_ids=ids, attention_mask=_allowed(2, 1, 1)).logits
        assert masks.take() == [None, None]
        plain = network(input_ids=ids).logits
    _close(structured, plain, torch.float64)


# --- the property the condition is for -----------------------------------------


def _prefilled(network: PreTrainedModel, ids: Tensor, prefix: int) -> DynamicCache:
    """A cache of the first ``prefix`` positions, filled by the port's causal
    call."""
    cache = DynamicCache()
    causal = torch.ones(prefix, prefix, dtype=torch.bool).tril()
    network(
        input_ids=ids[:, :prefix],
        attention_mask=causal.expand(ids.shape[0], 1, prefix, prefix),
        position_ids=torch.arange(prefix)[None],
        cache=cache,
    )
    return cache


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("port", PORTS)
def test_a_single_query_cached_call_is_the_decoding_call_bit_for_bit(
    port: str, dtype: torch.dtype
) -> None:
    """The port's call of one new position whose structure allows every key
    gives the bits of the same backbone called as transformers' decoding
    calls it (no mask), on the same cache in the same process. It is the
    same call, whatever the transformers release does with a mask."""
    network = _network(port, dtype=dtype)
    ids = _tokens(2, 10, seed=14)
    prefix = 9
    keyword = backbone_cache_keyword(network.model)
    with torch.no_grad():
        decoding = _prefilled(network, ids, prefix)
        hidden = network.model(
            input_ids=ids[:, prefix:],
            position_ids=torch.tensor([[prefix]]),
            **{keyword: decoding},
        ).last_hidden_state
        expected = network.lm_head(hidden)

        cache = _prefilled(network, ids, prefix)
        actual = network(
            input_ids=ids[:, prefix:],
            attention_mask=_allowed(2, 1, prefix + 1),
            position_ids=torch.tensor([[prefix]]),
            cache=cache,
        ).logits
    assert torch.equal(actual, expected)


def test_the_networks_have_grouped_key_and_value_heads() -> None:
    """The condition matters for grouped heads; the networks above have
    them."""
    for port in PORTS:
        config = _network_of(_model(port)).config
        groups = config.num_attention_heads // (config.num_key_value_heads or 0)
        assert groups > 1


# --- a sliding window keeps the bias ---------------------------------------------

WINDOW = 2


def _sliding_network(port: str, attention: str) -> Network:
    """A network whose backbone builds a sliding-window mask of its own when
    it is given no mask (Ministral 3's ``sliding_window``; Qwen2's sliding
    layers, here every layer)."""
    if port == "nemotron":
        nemotron = _nemotron_config()
        nemotron.sliding_window = WINDOW
        network: Network = NemotronDiffusionModel(nemotron)
    else:
        dream = _dream_config()
        dream.use_sliding_window = True
        dream.sliding_window = WINDOW
        dream.layer_types = ["sliding_attention"] * dream.num_hidden_layers
        network = DreamModel(dream)
    _ready(network, attention, torch.float64, seed=0)
    return network


@pytest.mark.parametrize("attention", ATTENTION)
@pytest.mark.parametrize("port", PORTS)
def test_a_sliding_window_keeps_the_bias_of_a_single_query_that_allows_every_key(
    port: str, attention: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Given no mask, the backbone would build its own sliding-window mask and
    hide the keys outside the window; the explicit bias lets the query attend
    to every key, as the structure says. So the port keeps the bias, and its
    output is that of the backbone called with the explicit bias."""
    network = _sliding_network(port, attention)
    allowed = _allowed(2, 1, 7)
    assert _backbone_mask(network, allowed) is not None
    ids = _tokens(2, 7, seed=15)
    keyword = backbone_cache_keyword(network.model)
    position = torch.tensor([[6]])
    with torch.no_grad():
        caches = [_prefilled(network, ids, 6) for _ in range(3)]
        explicit = network.lm_head(
            network.model(
                input_ids=ids[:, 6:],
                attention_mask=structured_attention_bias(network, allowed),
                position_ids=position,
                **{keyword: caches[0]},
            ).last_hidden_state
        )
        windowed = network.lm_head(
            network.model(
                input_ids=ids[:, 6:], position_ids=position, **{keyword: caches[1]}
            ).last_hidden_state
        )
        masks = _Masks(monkeypatch)
        actual = network(
            input_ids=ids[:, 6:],
            attention_mask=allowed,
            position_ids=position,
            cache=caches[2],
        ).logits
    # The window matters for this call: without a mask the output changes.
    assert float((windowed - explicit).abs().max()) > 1e-3
    assert torch.equal(actual, explicit)
    if attention == "sdpa":
        recorded = masks.take()
        assert len(recorded) == 2
        assert all(mask is not None for mask in recorded)


@pytest.mark.parametrize(
    "setting",
    [
        {"sliding_window": WINDOW},
        {"layer_types": ["full_attention", "sliding_attention"]},
        {"attention_chunk_size": WINDOW},
    ],
    ids=["sliding_window", "layer_types", "attention_chunk_size"],
)
@pytest.mark.parametrize("port", PORTS)
def test_any_setting_that_restricts_attention_without_a_mask_keeps_the_bias(
    port: str, setting: dict[str, Any]
) -> None:
    """When in doubt the bias is kept: a configuration under which the
    backbone, given no mask, could restrict attention by itself."""
    network = _network(port)
    allowed = _allowed(2, 1, 7)
    assert _backbone_mask(network, allowed) is None
    for name, value in setting.items():
        setattr(network.config, name, value)
    mask = _backbone_mask(network, allowed)
    assert mask is not None
    assert torch.equal(mask, structured_attention_bias(network, allowed))
