"""The private mixins that hold the network call of Dream and
Nemotron-Labs-Diffusion, and the public ``DreamModel`` and
``NemotronLabsDiffusionModel`` that take it from them.

``capabilities`` and ``forward`` are in each public class's own namespace (the
capability rule reads the class that declares them for its own ``forward``,
and names it in its message); they are the mixin's objects. The source of the
mixins' code is pinned below by digest: that of the networks it was moved
from, but for the listed edits.

The computation itself is covered by the recorded baseline
(``tests/baseline/test_weighted_baseline.py``).
"""

import ast
import hashlib
import inspect
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import PreTrainedModel
from transformers.models.ministral3.modeling_ministral3 import Ministral3PreTrainedModel
from transformers.models.qwen2.modeling_qwen2 import Qwen2PreTrainedModel

import dlmkit
import dlmkit.models
from dlmkit.models import (
    DiffusionNetwork,
    DreamConfig,
    DreamModel,
    NemotronLabsDiffusionConfig,
    NemotronLabsDiffusionModel,
)
from dlmkit.models.dream import _network_call as dream_call
from dlmkit.models.dream._network_call import DreamNetworkCall
from dlmkit.models.nemotron_diffusion import _network_call as nemotron_call
from dlmkit.models.nemotron_diffusion._network_call import (
    NemotronDiffusionNetworkCall,
)
from dlmkit.protocols import _effective_capabilities
from tests.models.test_backbone_ends import _public_names
from tests.support.published_layouts import (
    tiny_dream_published,
    tiny_nemotron_published,
)

PORTS = {
    "dream": (DreamModel, DreamNetworkCall, Qwen2PreTrainedModel),
    "nemotron": (
        NemotronLabsDiffusionModel,
        NemotronDiffusionNetworkCall,
        Ministral3PreTrainedModel,
    ),
}
MIXIN_MODULES = {
    "dream": "dlmkit.models.dream._network_call",
    "nemotron": "dlmkit.models.nemotron_diffusion._network_call",
}
MOVED = {
    "dream": ("capabilities", "forward", "_run_cached"),
    "nemotron": ("capabilities", "forward"),
}
STATED_ON_THE_CLASS = ("capabilities", "forward")

SOURCE_SHA256 = {
    ("dream", "capabilities"): (
        "312aba0679343af4b8de80c20ba25367b3a1bbc23a626bce4d26ea9d13f4607c"
    ),
    ("dream", "forward"): (
        "43ebb248f8f2ab9093a5569ea6b69d3a399369bb347209f68a41b11c01930ba9"
    ),
    ("dream", "_run_cached"): (
        "ff8c06d5056e18cbb172a09b5a1cc572947ae71fa2978cba7708b8dc9fe12b43"
    ),
    ("nemotron", "capabilities"): (
        "79f6b26e55a54383bfa2061830665c3ae1bfba573861272c00dac9896944f3db"
    ),
    ("nemotron", "forward"): (
        "285f31ddae73c707e124566b73d82f3fb39b0cdf31bb164a0d5ffb2b9ca50f7b"
    ),
}
"""The SHA-256 of the source text (``inspect.getsource``; of the getter for
``capabilities``) of the moved methods, as they were on the public classes
before the move."""

CHECKPOINTING_ERROR = (
    """            IncompatibleComponentsError: If a ``cache`` is given in training
                mode with gradients enabled while gradient checkpointing is
                on: transformers would run the checkpointed layers without
                it.
""",
    "",
)
"""The docstrings name the refusal of a cache that gradient checkpointing would
drop, which the shared call of the backbone makes."""

BOUND_PREDICT = {
    "dream": (
        (
            """\
                allow at least one key: :meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` builds the mask from
                the state's structure and validity mask and adds each
                query's own key; in a direct call, the output of a row
""",
            """\
                allow at least one key: the model's ``predict`` builds the
                mask from the state's structure and validity mask and adds
                each query's own key; in a direct call, the output of a row
""",
        ),
        (
            """\
                cache keeps what was appended (:meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` cuts it back).
""",
            """\
                cache keeps what was appended (the model's ``predict`` cuts
                it back).
""",
        ),
    ),
    "nemotron": (
        (
            """\
                L]``. The cache keeps what was appended
                (:meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` cuts it back).
""",
            """\
                L]``. The cache keeps what was appended (the model's
                ``predict`` cuts it back).
""",
        ),
    ),
}
"""The docstrings of ``forward`` name the bound method's ``predict``, not the
model's (a network has none)."""

SUBSTITUTIONS = {
    # The mixin does not import the port's configuration class, which the
    # call only named for the type checker.
    "dream": (
        CHECKPOINTING_ERROR,
        *BOUND_PREDICT["dream"],
        ("self.config.shift_logits", "cast(DreamConfig, self.config).shift_logits"),
        # The backbone is asked for an output with names, also under a
        # configuration with return_dict=False (it returned a tuple, and the
        # call failed).
        (
            """                position_ids=positions,
                return_dict=True,
                **structured_backbone_arguments(self, mask, positions),
            ).last_hidden_state""",
            """                position_ids=positions,
                **structured_backbone_arguments(self, mask, positions),
            ).last_hidden_state""",
        ),
        (
            """        hidden = self.model(
            input_ids=tokens,
            attention_mask=mask,
            position_ids=positions,
            return_dict=True,
        ).last_hidden_state""",
            """        hidden = self.model(
            input_ids=tokens, attention_mask=mask, position_ids=positions
        ).last_hidden_state""",
        ),
        (
            """        hidden = call_backbone(
            self.model,
            cache,
            input_ids=tokens,
            position_ids=positions,
            return_dict=True,
            **arguments,
        ).last_hidden_state""",
            """        hidden = call_backbone(
            self.model, cache, input_ids=tokens, position_ids=positions, **arguments
        ).last_hidden_state""",
        ),
    ),
    "nemotron": (
        CHECKPOINTING_ERROR,
        *BOUND_PREDICT["nemotron"],
        # The backbone is asked for a model output, whose field the call reads
        # (with config.return_dict False it gave a tuple).
        (
            "            # The field below is read whatever config.return_dict says.\n"
            "            return_dict=True,\n",
            "",
        ),
        # The backbone and the output layer are reached through the accessors.
        (
            """        hidden = call_backbone(
            self._backbone_module(),
            cache,
            input_ids=tokens,
            position_ids=positions,
            **arguments,
        ).last_hidden_state
        return NetworkOutput(logits=self._output_layer()(hidden))""",
            """        hidden = call_backbone(
            self.model, cache, input_ids=tokens, position_ids=positions, **arguments
        ).last_hidden_state
        return NetworkOutput(logits=self.lm_head(hidden))""",
        ),
    ),
}
"""The only edits of the moved text: each pair is (now, before)."""


def _layer_keys(backbone: str, layers: int, *, biases: bool) -> set[str]:
    keys = {f"{backbone}.embed_tokens.weight", f"{backbone}.norm.weight"}
    for i in range(layers):
        prefix = f"{backbone}.layers.{i}."
        keys |= {
            f"{prefix}input_layernorm.weight",
            f"{prefix}post_attention_layernorm.weight",
            *(
                f"{prefix}mlp.{name}.weight"
                for name in ("down_proj", "gate_proj", "up_proj")
            ),
            *(f"{prefix}self_attn.{p}_proj.weight" for p in "qkvo"),
        }
        if biases:
            keys |= {f"{prefix}self_attn.{p}_proj.bias" for p in "qkv"}
    return keys


STATE_KEYS = {
    "dream": {"lm_head.weight"} | _layer_keys("model", 2, biases=True),
    "nemotron": {"diffusion_head.weight"} | _layer_keys("encoder", 2, biases=False),
}


def _config(port: str) -> Any:
    if port == "dream":
        return DreamConfig(**tiny_dream_published())
    return NemotronLabsDiffusionConfig(**tiny_nemotron_published())


# --- The public classes ------------------------------------------------------


@pytest.mark.parametrize("port", PORTS)
def test_the_mixin_comes_first_in_the_order_of_the_classes(port: str) -> None:
    network, mixin, family = PORTS[port]
    mro = network.__mro__
    # The call, then DLMKit's declarations, then transformers' family.
    assert mro[1:3] == (mixin, DiffusionNetwork)
    assert mro.index(DiffusionNetwork) < mro.index(family)
    assert mro.index(family) < mro.index(PreTrainedModel)


def test_the_networks_are_not_instances_of_one_another() -> None:
    torch.manual_seed(0)
    dream = DreamModel(_config("dream"))
    nemotron = NemotronLabsDiffusionModel(_config("nemotron"))
    assert not isinstance(dream, NemotronDiffusionNetworkCall)
    assert not isinstance(nemotron, DreamNetworkCall)


@pytest.mark.parametrize("port", PORTS)
def test_the_state_dict_keys_and_the_tied_keys(port: str) -> None:
    network_class, _, _ = PORTS[port]
    torch.manual_seed(0)
    network = network_class(_config(port))
    assert set(network.state_dict()) == STATE_KEYS[port]
    head, embedding = {
        "dream": ("lm_head.weight", "model.embed_tokens.weight"),
        "nemotron": ("diffusion_head.weight", "encoder.embed_tokens.weight"),
    }[port]
    assert network_class._tied_weights_keys == {head: embedding}
    state = network.state_dict(keep_vars=True)
    assert state[head] is not state[embedding]


@pytest.mark.parametrize("port", PORTS)
def test_the_saved_network_and_its_pickle_are_those_of_the_public_class(
    port: str, tmp_path: Path
) -> None:
    network_class, _, _ = PORTS[port]
    config_class = type(_config(port))
    torch.manual_seed(0)
    network = network_class(_config(port)).eval()
    network.save_pretrained(tmp_path)
    saved = config_class.from_pretrained(tmp_path)
    assert saved.architectures == [network_class.__name__]
    assert saved.model_type == config_class.model_type
    loaded = network_class.from_pretrained(tmp_path)
    assert type(loaded) is network_class
    assert loaded.state_dict().keys() == network.state_dict().keys()
    copied = pickle.loads(pickle.dumps(network))
    assert type(copied) is network_class
    tokens = torch.randint(0, 60, (2, 7), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = network(input_ids=tokens).logits
        assert torch.equal(loaded.eval()(input_ids=tokens).logits, expected)
        assert torch.equal(copied(input_ids=tokens).logits, expected)


# --- The mixins --------------------------------------------------------------


@pytest.mark.parametrize("port", PORTS)
def test_the_public_class_states_the_mixin_s_call_on_itself(port: str) -> None:
    network, mixin, _ = PORTS[port]
    for name in STATED_ON_THE_CLASS:
        assert vars(network)[name] is vars(mixin)[name], name
    assert isinstance(vars(network)["capabilities"], property)
    for name in MOVED[port]:
        assert name in vars(mixin), name
        value = inspect.getattr_static(network, name)
        function = value.fget if isinstance(value, property) else value
        assert function.__qualname__ == f"{mixin.__name__}.{name}"
        assert function.__module__ == MIXIN_MODULES[port]
    assert "_run_cached" not in vars(network)
    # The mixin holds the call only: the model setup stays on the public class.
    for name in ("__init__", "config_class", "_tied_weights_keys", "_init_weights"):
        assert name not in vars(mixin), name
        assert name in vars(network), name
    assert "reads_time" in vars(network)
    assert "reads_time" not in vars(mixin)


@pytest.mark.parametrize("port", PORTS)
def test_the_moved_source_is_the_source_before_but_for_the_listed_edits(
    port: str,
) -> None:
    _, mixin, _ = PORTS[port]
    for name in MOVED[port]:
        value = vars(mixin)[name]
        function = value.fget if isinstance(value, property) else value
        source = inspect.getsource(function)
        for now, before in SUBSTITUTIONS[port]:
            source = source.replace(now, before)
        digest = hashlib.sha256(source.encode()).hexdigest()
        assert digest == SOURCE_SHA256[(port, name)], name


@pytest.mark.parametrize("port", PORTS)
def test_a_subclass_that_overrides_forward_is_told_the_public_class(
    port: str,
) -> None:
    network_class, _, _ = PORTS[port]

    class Overriding(network_class):  # ty: ignore[unsupported-base] - a class of each port
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return super().forward(*args, **kwargs)

    torch.manual_seed(0)
    network = Overriding(_config(port))
    declaration, why = _effective_capabilities(network, "forward")
    assert declaration == ()
    assert why == (
        f"Overriding overrides forward after {network_class.__name__} declared "
        "capabilities, so they do not hold for Overriding; declare capabilities "
        "on the overriding class to opt in."
    )


def test_nemotron_gives_its_own_modules_through_the_accessors() -> None:
    torch.manual_seed(0)
    network = NemotronLabsDiffusionModel(_config("nemotron"))
    assert network._backbone_module() is network.encoder
    assert network._output_layer() is network.diffusion_head
    for name in ("_backbone_module", "_output_layer"):
        assert name in vars(NemotronLabsDiffusionModel), name
        assert name in vars(NemotronDiffusionNetworkCall), name
    # Real attributes under the publishers' names, and no second name.
    modules = dict(network.named_modules(remove_duplicate=False))
    assert [name for name, m in modules.items() if m is network.encoder] == ["encoder"]
    head = network.diffusion_head
    assert [name for name, m in modules.items() if m is head] == ["diffusion_head"]


def test_the_nemotron_accessors_must_be_given() -> None:
    class Ungiven(NemotronDiffusionNetworkCall):
        pass

    holder = Ungiven.__new__(Ungiven)
    with pytest.raises(NotImplementedError, match="Ungiven does not give its"):
        holder._backbone_module()
    with pytest.raises(NotImplementedError, match="Ungiven does not give its"):
        holder._output_layer()


# --- The mixin modules are private and import only what the call needs -------


MIXIN_IMPORTS = {
    "dream": {
        "typing",
        "torch",
        "transformers",
        "transformers.models.qwen2.modeling_qwen2",
        "dlmkit.models._layers",
        "dlmkit.models._network",
        "dlmkit.models._prefix_cache",
    },
    "nemotron": {
        "typing",
        "torch",
        "transformers",
        "transformers.models.ministral3.modeling_ministral3",
        "dlmkit.models._layers",
        "dlmkit.models._network",
        "dlmkit.models._prefix_cache",
    },
}


@pytest.mark.parametrize("port", PORTS)
def test_the_mixin_module_imports_only_what_the_call_needs(port: str) -> None:
    module = {"dream": dream_call, "nemotron": nemotron_call}[port]
    tree = ast.parse(Path(module.__file__ or "").read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports"
            imported.add(node.module or "")
    # Nothing of the port's class or configuration, so that another class can
    # take the call without them.
    assert imported == MIXIN_IMPORTS[port]
    assert not hasattr(module, "__all__")


def test_no_all_lists_a_mixin() -> None:
    public = _public_names()
    assert "DreamModel" in public[Path(dlmkit.models.__file__ or "")]
    for source, listed in public.items():
        assert "DreamNetworkCall" not in listed, source
        assert "NemotronDiffusionNetworkCall" not in listed, source


@pytest.mark.parametrize("port", PORTS)
def test_the_mixin_module_imports_first_without_a_cycle(port: str) -> None:
    network, mixin, _ = PORTS[port]
    code = (
        f"import {MIXIN_MODULES[port]} as call\n"
        "import dlmkit.models as models\n"
        f"mixin = vars(call)[{mixin.__name__!r}]\n"
        f"assert mixin in models.{network.__name__}.__mro__\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
