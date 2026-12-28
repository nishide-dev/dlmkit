"""The keys and values that DiffusionGemma's cache holds after a write.

After the encoder's write, the call checks how many keys and values each layer
holds, not only the length it reports. The computation itself is covered by the
recorded baseline and by the comparisons with transformers' model
(``tests/models/ports/test_diffusion_gemma.py``,
``tests/methods/test_diffusion_gemma_method.py``).
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, cast

import pytest
import torch
from torch import nn
from transformers import DynamicCache

from tests.models.ports import test_diffusion_gemma as port
from tests.support import small_diffusion_gemma as small


def _trim(name: str, index: int) -> Callable[[DynamicCache], None]:
    """Drops the first position that layer ``index`` keeps from its keys and
    values (``both``) or from its values alone (``values``); the length a
    sliding layer reports, and that a full layer reads from its keys, stays."""

    def damage(cache: DynamicCache) -> None:
        layer = cast(Any, cache.layers[index])
        if name == "both":
            layer.keys = layer.keys[:, :, 1:]
        layer.values = layer.values[:, :, 1:]

    return damage


def _repeat(cache: DynamicCache) -> None:
    """Gives the first (sliding) layer one position more than it should
    keep."""
    layer = cast(Any, cache.layers[0])
    layer.keys = torch.cat([layer.keys[:, :, :1], layer.keys], dim=2)
    layer.values = torch.cat([layer.values[:, :, :1], layer.values], dim=2)


DAMAGES: dict[str, tuple[int, Callable[[DynamicCache], None]]] = {
    "sliding layer, one fewer": (0, _trim("both", 0)),
    "sliding layer, one more": (0, _repeat),
    "sliding layer, fewer values": (2, _trim("values", 2)),
    "full layer, fewer values": (3, _trim("values", 3)),
}
"""The layer whose kept keys or values are wrong after the write, and what
makes them so. Every layer still reports the clean prefix."""


@contextmanager
def damaged_writes(
    encoder: nn.Module, damage: Callable[[DynamicCache], None]
) -> Generator[None]:
    """Within the block, the cache is damaged after each write of the
    encoder."""

    def hook(_: nn.Module, args: Any, kwargs: Any, output: Any) -> None:
        damage(kwargs["cache"])

    handle = encoder.register_forward_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def check_a_wrong_number_of_kept_keys_is_refused(
    model: Any, clean: int, name: str
) -> None:
    """``model.predict`` raises after the encoder's write and before the decoder
    runs, names the layer, and notes that the cache must be discarded: below the
    window too, where the layers can be cut back by the lengths they report, which
    would not give back the keys that are missing."""
    index, damage = DAMAGES[name]
    network = model.network
    cache = network.new_cache()
    state = port._state(port._tokens(2, clean + port.C, seed=50), clean)
    calls: list[str] = []
    handle = network.model.decoder.register_forward_pre_hook(
        lambda *_: calls.append("decoder")
    )
    try:
        with (
            torch.no_grad(),
            damaged_writes(network.model.encoder.language_model, damage),
            pytest.raises(
                ValueError, match=rf"after writing, layer {index} "
            ) as raised,
        ):
            model.predict(state, cache=cache, commit_until=clean)
    finally:
        handle.remove()
    assert calls == []
    assert any("discard it" in note for note in raised.value.__notes__)


@pytest.mark.parametrize("clean", [5, 13], ids=["below-window", "past-window"])
@pytest.mark.parametrize("name", list(DAMAGES))
def test_a_wrong_number_of_kept_keys_is_refused(clean: int, name: str) -> None:
    check_a_wrong_number_of_kept_keys_is_refused(small.bound(), clean, name)


@pytest.mark.parametrize("clean", [1, 6, 7, 8, 9, 20])
def test_the_kept_keys_of_a_right_write_are_accepted(clean: int) -> None:
    """Around the window of 8: a sliding layer keeps ``min(P, 7)`` positions
    and a full layer ``P``."""
    network = port._network()
    cache = network.new_cache()
    port._call(network, port._tokens(2, clean + port.C, seed=51), clean, cache=cache)
    kept = [keys.shape[2] for keys, _ in port._written(cache)]
    assert kept == [min(clean, port.W - 1)] * 3 + [clean]


def test_a_window_of_one_position_is_counted_as_transformers_keeps_it() -> None:
    """transformers' sliding layer keeps every position under a window of 1
    (its slice ``[-0:]``), and such a network computes as before."""
    network = port._network(sliding_window=1)
    cache = network.new_cache()
    port._call(network, port._tokens(2, 5 + port.C, seed=51), 5, cache=cache)
    assert [keys.shape[2] for keys, _ in port._written(cache)] == [5] * 4
