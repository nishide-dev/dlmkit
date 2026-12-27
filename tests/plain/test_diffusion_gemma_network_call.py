"""The private mixin that holds the network call of the DiffusionGemma
networks, and the public ``DiffusionGemmaModel`` that now takes it from there.

What stays as it was: the public name and import path, the public classes of
the method resolution order and their order, the state-dict keys and the
ties, the signatures and docstrings of the public members, the messages, and
the source of the moved code (pinned below by digest, but for the listed
edits). ``capabilities``, ``new_cache`` and ``forward`` are still in the
public class's own namespace; they are the mixin's objects.

What is observably different, and intended: the mixin appears in the method
resolution order right after the public class, and the moved functions name
the mixin and its module.

The computation itself is covered by the recorded baseline (strict mode) and
by the port's tests under ``tests/models/ports``.

Added since the move: after a write, the call also checks how many keys and
values each layer holds, not only the length it reports; and it refuses a
self-conditioning estimate while Accelerate keeps the decoder's token
embedding offloaded.
"""

import ast
import hashlib
import inspect
import subprocess
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn
from transformers import DynamicCache, PreTrainedModel
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaPreTrainedModel,
)

import dlmkit.models
from dlmkit.models import DiffusionGemmaModel, DiffusionNetwork
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.diffusion_gemma import _network_call as call
from dlmkit.models.diffusion_gemma import modeling_diffusion_gemma as modeling
from dlmkit.models.diffusion_gemma._network_call import DiffusionGemmaNetworkCall
from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
from dlmkit.protocols import _effective_capabilities
from tests.models.ports import test_diffusion_gemma as port
from tests.models.ports.composed_ports import gemma_network, gemma_publisher
from tests.plain.test_backbone_ends import _public_names
from tests.support import small_diffusion_gemma as small

MODULE = "dlmkit.models.diffusion_gemma._network_call"
STATED_ON_THE_CLASS = ("cache_layer_types", "capabilities", "new_cache", "forward")

SOURCE_SHA256 = {
    "capabilities": "8e4c4f29c3e81562f4f0483fa9a1f97634c51f70dfda4737ebc5dbc286b33530",
    "new_cache": "336a6efcb62e0c018baf88d8146d42e98f823546ef57af1138f8e0836250d19d",
    "forward": "f2a3e965be19836ef8a60df76e3ab61fb8f7616c0ca28b4762b6691c39c7a13a",
    "_check_cache_form": (
        "dd0a499f757ec3611d8fc9d7719626fb7a626672a859cb79089cc99cbdcdaca1"
    ),
    "_logits": "df513bd15c8f4edb24e7c30ad33aa5765b78af6c15c51a5813af4b33eac99ae2",
    "_text": "25efd32e2866d4b852412a2fa06ce538a656cda2152ab6d338c26f5cad209f9d",
    "_rope_types": "fdddb6b140fbcc01d8357f3aa4d781f21cfb52163c4cb29afb90dbec67294c4a",
    "_takes_cache_rope": (
        "7243559812023ff928e7943aec3e1e3430e19c6ff8f60abf1a3139caebb5ac35"
    ),
    "_check_cache_rope": (
        "c6bd5d7615389d70a7fa71424fc698f6a9e743f506cea888fd1a3d5c99bcba87"
    ),
    "_clean_length": "28f168afebb835ca1aebc5a80205d3146d478710f7ee6b81aa67707d476f1a38",
    "_check_structure": (
        "bd0a4cf2fc260b2553d20a5b096b0298e0dedd1c7acd87d407b48fc6e4d35f63"
    ),
    "_check_positions": (
        "49d163ddcbdf30078068206f501ef540b33672dc0a30e7c05b7c7dd967455deb"
    ),
    "_self_conditioning": (
        "a3d951926e3dc875554b214784b4c7a489981ac2e10343e72e2213cfbb4135ea"
    ),
    "_check_written": (
        "18b3d07fa26803a1b3e0b2618e694639003a263a5adb11ec7656d6cc977f3ccf"
    ),
}
"""The SHA-256 of the source text (``inspect.getsource``; of the getter for
``capabilities``) of the moved methods of the public class and functions of
its module, as they were before the move."""

SUBSTITUTIONS: dict[str, tuple[tuple[str, str], ...]] = {
    # The mixin's module does not import the composed configuration class,
    # which the function only named for the type checker.
    "_text": (
        (
            "    return cast(Any, config).text_config\n",
            "    return cast(\n"
            "        DiffusionGemmaTextConfig, "
            "cast(DiffusionGemmaConfig, config).text_config\n"
            "    )\n",
        ),
    ),
    "forward": (
        # The check of the keys and values kept, added after the move.
        (
            "each reporting the clean prefix's length and holding\n"
            "                the keys and values transformers' layer keeps of it.\n",
            "each reporting the clean prefix's length.\n",
        ),
        # The refusal of an estimate while the token embedding is offloaded,
        # added after the move: transformers' decoder would read a
        # placeholder in the place of the embedding's weight.
        (
            "        if estimate is not None:\n"
            "            _check_embedding_in_place(self.decoder.embed_tokens, name)\n",
            "",
        ),
        (
            "            IncompatibleComponentsError: If a row has an estimate and\n"
            "                Accelerate loads the decoder's token embedding for its "
            "own\n"
            "                call only (a ``device_map`` that offloads it).\n",
            "",
        ),
        # The refusal of a cache under gradient checkpointing, added after the
        # move: the decoder's layers would read it again in the backward pass.
        (
            """\
            # The decoder's layers read the cache and would read it again in
            # the backward pass; the cache this call builds itself (without
            # one given) is not changed afterwards.
            refuse_checkpointed_cache(self.decoder, readers=True)
""",
            "",
        ),
        (
            """\
            IncompatibleComponentsError: If a ``cache`` is given in training
                mode with gradients enabled while gradient checkpointing is
                on: the checkpointed decoder layers would read it again in
                the backward pass, when it may hold other positions.
""",
            "",
        ),
        # The encoder and the decoder are asked for an output with names, also
        # under a configuration with return_dict=False (each returned a tuple,
        # and the call failed).
        (
            """\
                position_ids=positions[None],
                # The field below is read whatever config.return_dict says.
                return_dict=True,
            ).last_hidden_state
""",
            """\
                position_ids=positions[None],
            ).last_hidden_state
""",
        ),
        (
            """\
            )[None],
            return_dict=True,
        ).last_hidden_state
""",
            """\
            )[None],
        ).last_hidden_state
""",
        ),
    ),
}
"""The only edits of the moved text, by function: each pair is (now,
before), and each must be found."""


def _before_the_added_check(source: str) -> str:
    """``_check_written`` as it was moved: its docstring then, and its body
    up to the loop over the layers."""
    head, _, rest = source.partition('    """After writing')
    _, _, body = rest.partition('"""\n')
    kept, added, _ = body.partition("    for index, layer in enumerate(")
    assert added
    docstring = (
        '    """After writing: one layer per attention layer, each reporting the\n'
        "    length of the clean prefix (the length a layer reports, not the\n"
        '    positions it kept)."""\n'
    )
    return head + docstring + kept


def _source(name: str) -> str:
    members = vars(DiffusionGemmaNetworkCall)
    value = members[name] if name in members else vars(call)[name]
    return inspect.getsource(value.fget if isinstance(value, property) else value)


@pytest.mark.parametrize("name", list(SOURCE_SHA256))
def test_the_moved_source_is_the_source_before_but_for_the_listed_edits(
    name: str,
) -> None:
    source = _source(name)
    if name == "_check_written":
        # The check of the keys and values kept was added after the move: the
        # body before it is the moved one, under a longer docstring.
        source = _before_the_added_check(source)
    for now, before in SUBSTITUTIONS.get(name, ()):
        assert source.count(now) == 1, now
        source = source.replace(now, before)
    assert hashlib.sha256(source.encode()).hexdigest() == SOURCE_SHA256[name]


def test_there_is_one_copy_of_the_moved_code() -> None:
    """The port's module defines none of the moved functions, and the public
    class none of the moved methods."""
    tree = ast.parse(inspect.getsource(modeling))
    defined = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    assert defined.isdisjoint(SOURCE_SHA256)


def test_the_port_keeps_its_public_name_and_import_path() -> None:
    assert "DiffusionGemmaModel" in dlmkit.models.__all__
    assert dlmkit.models.DiffusionGemmaModel is modeling.DiffusionGemmaModel
    assert DiffusionGemmaModel.__module__ == modeling.__name__
    assert DiffusionGemmaModel.__qualname__ == "DiffusionGemmaModel"


def test_the_public_classes_of_the_order_are_those_before() -> None:
    mro = DiffusionGemmaModel.__mro__
    assert mro[1] is DiffusionGemmaNetworkCall
    assert tuple(cls for cls in mro if cls is not DiffusionGemmaNetworkCall) == (
        DiffusionGemmaModel,
        DiffusionNetwork,
        OwnNamesOnSave,
        DiffusionGemmaPreTrainedModel,
        *PreTrainedModel.__mro__,
    )


def test_the_state_dict_keys_are_those_before() -> None:
    """The names are the port's own (``encoder.``, ``decoder.``,
    ``lm_head.``); transformers' model has the same ones under its own
    prefixes, apart from its vision part."""
    network = gemma_network()
    keys = set(network.state_dict())
    expected = {
        name.replace("model.encoder.language_model.", "encoder.").replace(
            "model.decoder.", "decoder."
        )
        for name in gemma_publisher(network).state_dict()
        if ".vision_tower." not in name and ".embed_vision." not in name
    }
    assert keys == expected
    assert {name.split(".")[0] for name in keys} == {"encoder", "decoder", "lm_head"}


def test_the_public_class_states_the_mixins_call_on_itself() -> None:
    for name in STATED_ON_THE_CLASS:
        mine = vars(DiffusionGemmaModel)[name]
        assert mine is vars(DiffusionGemmaNetworkCall)[name], name
    # The mixin holds the call only: the model setup stays on the public class.
    for name in ("__init__", "config_class", "_tied_weights_keys", "_init_weights"):
        assert name not in vars(DiffusionGemmaNetworkCall), name
        assert name in vars(DiffusionGemmaModel), name


def test_the_mixin_is_a_module_and_not_a_pretrained_model() -> None:
    """So that a plain ``nn.Module`` can take the call too."""
    assert issubclass(DiffusionGemmaNetworkCall, nn.Module)
    assert not issubclass(DiffusionGemmaNetworkCall, PreTrainedModel)


def test_a_subclass_that_overrides_forward_is_told_the_declaring_class() -> None:
    class Overriding(DiffusionGemmaWrapper):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return super().forward(*args, **kwargs)

    declaration, why = _effective_capabilities(Overriding(small.upstream()), "forward")
    assert declaration == ()
    assert why == (
        "Overriding overrides forward after DiffusionGemmaWrapper declared "
        "capabilities, so they do not hold for Overriding; declare capabilities "
        "on the overriding class to opt in."
    )


def test_the_mixin_module_imports_only_what_the_call_needs() -> None:
    tree = ast.parse(Path(call.__file__ or "").read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports"
            imported.add(node.module or "")
    # Nothing of the composed classes, their configurations or published
    # formats, so that another class can take the call without them.
    assert imported == {
        "collections.abc",
        "typing",
        "torch",
        "transformers",
        "transformers.cache_utils",
        "transformers.models.diffusion_gemma.configuration_diffusion_gemma",
        "transformers.models.diffusion_gemma.modeling_diffusion_gemma",
        # For the refusal of an estimate: Accelerate's hook classes, imported
        # when the token embedding has a hook, and the error.
        "dlmkit._optional",
        "dlmkit.exceptions",
        "dlmkit.models._layers",
        "dlmkit.models._network",
        "dlmkit.models._prefix_cache",
    }
    assert not hasattr(call, "__all__")


def test_no_all_lists_the_mixin() -> None:
    for source, listed in _public_names().items():
        assert "DiffusionGemmaNetworkCall" not in listed, source


def test_the_mixin_module_imports_first_without_a_cycle() -> None:
    code = (
        f"import {MODULE} as call\n"
        "import dlmkit.models as models\n"
        "mixin = call.DiffusionGemmaNetworkCall\n"
        "assert models.DiffusionGemmaModel.__mro__[1] is mixin\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# --- The keys the cache holds after a write -----------------------------------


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
    """``model.predict`` (a bound wrapper's) raises
    after the encoder's write and before the decoder runs, names the layer,
    and notes that the cache must be discarded: below the window too, where
    the layers can be cut back by the lengths they report, which would not
    give back the keys that are missing."""
    index, damage = DAMAGES[name]
    network = model.network
    cache = network.new_cache()
    state = port._state(port._tokens(2, clean + port.C, seed=50), clean)
    calls: list[str] = []
    handle = network.decoder.register_forward_pre_hook(
        lambda *_: calls.append("decoder")
    )
    try:
        with (
            torch.no_grad(),
            damaged_writes(network.encoder, damage),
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
    network = port._wrapper()
    cache = network.new_cache()
    port._call(network, port._tokens(2, clean + port.C, seed=51), clean, cache=cache)
    kept = [keys.shape[2] for keys, _ in port._written(cache)]
    assert kept == [min(clean, port.W - 1)] * 3 + [clean]


def test_a_window_of_one_position_is_counted_as_transformers_keeps_it() -> None:
    """transformers' sliding layer keeps every position under a window of 1
    (its slice ``[-0:]``), and such a network computes as before."""
    network = port._wrapper(sliding_window=1)
    cache = network.new_cache()
    port._call(network, port._tokens(2, 5 + port.C, seed=51), 5, cache=cache)
    assert [keys.shape[2] for keys, _ in port._written(cache)] == [5] * 4
