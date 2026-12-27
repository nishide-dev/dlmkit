"""The private mixins that hold the network call of the Dream and
Nemotron-Labs-Diffusion ports, and DLMKit's own ``DreamModel`` (of
``dlmkit.models.dream.modeling_dream``) and ``NemotronDiffusionModel`` that take
it from them.

What stays as it was: the public names and import paths, the public classes
of the method resolution order and their order, ``isinstance`` relations,
the state-dict keys, ``_tied_weights_keys``, the saved configuration, the
docstrings and signatures of the public members, the messages, and the
source of the moved code (pinned below by digest, but for the substitutions
the move needs). ``capabilities`` and ``forward`` are still in each public
class's own namespace (the capability rule reads the class that declares
them for its own ``forward``, and names it in its message); they are the
mixin's objects.

What is observably different, and intended at this stage: the mixin appears
in the method resolution order right after the public class; ``forward``,
``capabilities`` and Dream's ``_run_cached`` are defined in the mixin's
module, so their ``__qualname__`` and ``__module__`` name the mixin; the
Nemotron-Labs-Diffusion port gives its backbone and output layer through two
private methods.

The computation itself is covered by the recorded baseline of the classes with
the publishers' names (``tests/plain/test_weighted_baseline.py``), which take
the same mixins.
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
from torch import nn
from transformers import PreTrainedModel
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel

import dlmkit
import dlmkit.models
from dlmkit.models import (
    DiffusionNetwork,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
)
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.dream import _network_call as dream_call
from dlmkit.models.dream._network_call import DreamNetworkCall
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.nemotron_diffusion import _network_call as nemotron_call
from dlmkit.models.nemotron_diffusion._network_call import (
    NemotronDiffusionNetworkCall,
)
from dlmkit.protocols import _effective_capabilities
from tests.plain.test_backbone_ends import _public_names
from tests.support.published_layouts import (
    tiny_dream_published,
    tiny_nemotron_published,
)

PORTS = {
    "dream": (DreamModel, DreamNetworkCall, Qwen2PreTrainedModel),
    "nemotron": (
        NemotronDiffusionModel,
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

SUBSTITUTIONS = {
    # The mixin does not import the port's configuration class, which the
    # call only named for the type checker.
    "dream": (
        CHECKPOINTING_ERROR,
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


def _layer_keys(layers: int, *, biases: bool) -> set[str]:
    keys = set()
    for i in range(layers):
        prefix = f"model.layers.{i}."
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


ENDS = {"lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"}
STATE_KEYS = {
    "dream": ENDS | _layer_keys(2, biases=True),
    "nemotron": ENDS | _layer_keys(2, biases=False),
}


SIZES = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "hidden_act",
    "max_position_embeddings",
    "rms_norm_eps",
    "mask_token_id",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
)
"""The settings of a published file that the ports take under the same names."""


def _dream(**options: Any) -> DreamConfig:
    published = tiny_dream_published()
    rope = {"rope_type": "default", "rope_theta": published["rope_theta"]}
    settings: dict[str, Any] = {name: published[name] for name in SIZES}
    settings |= {"rope_parameters": rope} | options
    return DreamConfig(**settings)


def _nemotron_config(**options: Any) -> NemotronDiffusionConfig:
    published = tiny_nemotron_published()
    names = (*SIZES, "head_dim", "rope_parameters")
    settings: dict[str, Any] = {name: published.get(name) for name in names}
    settings |= options
    return NemotronDiffusionConfig(**settings)


def _config(port: str, **options: Any) -> Any:
    return _dream(**options) if port == "dream" else _nemotron_config(**options)


def _randomised(network: nn.Module, seed: int = 0) -> nn.Module:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)
    return network.eval()


# --- The public classes ------------------------------------------------------


@pytest.mark.parametrize("port", PORTS)
def test_the_ports_keep_their_names_and_import_paths(port: str) -> None:
    network, _, _ = PORTS[port]
    module = {
        "dream": "dlmkit.models.dream.modeling_dream",
        "nemotron": "dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion",
    }[port]
    # The public ``DreamModel`` is the class with the publishers' name.
    public = getattr(dlmkit.models, network.__name__)
    assert (public is network) == (port == "nemotron")
    assert network.__module__ == module
    assert network.__qualname__ == network.__name__


@pytest.mark.parametrize("port", PORTS)
def test_the_public_classes_of_the_order_are_those_before(port: str) -> None:
    network, mixin, family = PORTS[port]
    assert network.__bases__ == (mixin, DiffusionNetwork, family)
    mro = network.__mro__
    # The mixin is new in the order, right after the public class; the
    # classes that were there before keep their relative order.
    assert mro[1] is mixin
    assert tuple(cls for cls in mro if cls is not mixin) == (
        network,
        DiffusionNetwork,
        OwnNamesOnSave,
        family,
        *PreTrainedModel.__mro__,
    )


@pytest.mark.parametrize("port", PORTS)
def test_the_isinstance_relations_are_those_before(port: str) -> None:
    network_class, _, family = PORTS[port]
    torch.manual_seed(0)
    network = network_class(_config(port))
    for cls in (DiffusionNetwork, OwnNamesOnSave, family, PreTrainedModel, nn.Module):
        assert isinstance(network, cls), cls
    other = {DreamModel: NemotronDiffusionModel, NemotronDiffusionModel: DreamModel}
    assert not isinstance(network, other[network_class])
    assert not issubclass(DreamNetworkCall, NemotronDiffusionNetworkCall)
    assert not issubclass(NemotronDiffusionNetworkCall, DreamNetworkCall)


@pytest.mark.parametrize("port", PORTS)
@pytest.mark.parametrize("tie", [False, True], ids=["untied", "tied"])
def test_the_state_dict_keys_and_the_tied_keys_are_those_before(
    port: str, tie: bool
) -> None:
    network_class, _, _ = PORTS[port]
    torch.manual_seed(0)
    network = network_class(_config(port, tie_word_embeddings=tie))
    assert set(network.state_dict()) == STATE_KEYS[port]
    assert network_class._tied_weights_keys == {
        "lm_head.weight": "model.embed_tokens.weight"
    }
    tied = network.lm_head.weight is network.model.embed_tokens.weight
    assert tied == tie


@pytest.mark.parametrize("port", PORTS)
def test_the_saved_network_and_its_pickle_are_those_of_the_public_class(
    port: str, tmp_path: Path
) -> None:
    network_class, _, _ = PORTS[port]
    config_class = {"dream": DreamConfig, "nemotron": NemotronDiffusionConfig}[port]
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


# --- The mixins (what this stage intends) ------------------------------------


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


def test_the_nemotron_port_gives_its_own_modules_through_the_accessors() -> None:
    torch.manual_seed(0)
    network = NemotronDiffusionModel(_nemotron_config())
    assert network._backbone_module() is network.model
    assert network._output_layer() is network.lm_head
    for name in ("_backbone_module", "_output_layer"):
        assert name in vars(NemotronDiffusionModel), name
        assert name in vars(NemotronDiffusionNetworkCall), name


def test_the_nemotron_accessors_must_be_given() -> None:
    class Ungiven(NemotronDiffusionNetworkCall):
        pass

    holder = Ungiven.__new__(Ungiven)
    with pytest.raises(NotImplementedError, match="Ungiven does not give its"):
        holder._backbone_module()
    with pytest.raises(NotImplementedError, match="Ungiven does not give its"):
        holder._output_layer()


# --- Another class shares the call without the public class ------------------


class _PublisherNamedNemotron(
    NemotronDiffusionNetworkCall, DiffusionNetwork, Ministral3PreTrainedModel
):
    """A network under the publishers' names (``encoder``, ``diffusion_head``)
    that takes the call from the mixin and is not a ``NemotronDiffusionModel``."""

    config_class = NemotronDiffusionConfig
    base_model_prefix = "encoder"
    _init_weights = Ministral3PreTrainedModel._init_weights
    reads_time = False

    def __init__(self, config: NemotronDiffusionConfig) -> None:
        super().__init__(config)
        self.encoder = Ministral3Model(config)
        self.diffusion_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        self.post_init()

    def _backbone_module(self) -> Ministral3Model:
        return self.encoder

    def _output_layer(self) -> nn.Linear:
        return self.diffusion_head

    capabilities = NemotronDiffusionNetworkCall.capabilities
    forward = NemotronDiffusionNetworkCall.forward


class _OtherDream(DreamNetworkCall, DiffusionNetwork, Qwen2PreTrainedModel):
    """A Dream network that takes the call from the mixin and is not a
    ``DreamModel``."""

    config_class = DreamConfig
    _init_weights = Qwen2PreTrainedModel._init_weights
    reads_time = False

    def __init__(self, config: DreamConfig) -> None:
        super().__init__(config)
        self.model = Qwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    capabilities = DreamNetworkCall.capabilities
    forward = DreamNetworkCall.forward


def _renamed(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.replace("model.", "encoder.", 1).replace(
            "lm_head.", "diffusion_head.", 1
        ): value
        for key, value in state.items()
    }


@pytest.mark.parametrize("shift_logits", [False, True], ids=["unshifted", "shifted"])
def test_another_dream_class_computes_as_the_port(shift_logits: bool) -> None:
    config = _dream(shift_logits=shift_logits)
    torch.manual_seed(0)
    port = _randomised(DreamModel(config))
    other = _OtherDream(config).eval()
    other.load_state_dict(port.state_dict())
    assert not isinstance(other, DreamModel)
    assert other.capabilities == port.capabilities
    tokens = torch.randint(0, 60, (2, 7), generator=torch.Generator().manual_seed(1))
    valid = torch.ones(2, 7, dtype=torch.bool)
    valid[0, :2] = False
    with torch.no_grad():
        for mask in (None, valid):
            got = other(input_ids=tokens, attention_mask=mask).logits
            assert torch.equal(got, port(input_ids=tokens, attention_mask=mask).logits)


def test_a_publisher_named_nemotron_class_computes_as_the_port() -> None:
    config = _nemotron_config()
    torch.manual_seed(0)
    port = _randomised(NemotronDiffusionModel(config))
    named = _PublisherNamedNemotron(config).eval()
    named.load_state_dict(_renamed(port.state_dict()))
    assert not isinstance(named, NemotronDiffusionModel)
    # Real attributes under the publishers' names, and no second name.
    modules = dict(named.named_modules())
    assert modules["encoder"] is named.encoder
    assert modules["diffusion_head"] is named.diffusion_head
    assert "model" not in modules
    assert "lm_head" not in modules
    assert set(named.state_dict()) == set(_renamed(port.state_dict()))
    assert named.capabilities == port.capabilities
    tokens = torch.randint(0, 60, (2, 7), generator=torch.Generator().manual_seed(1))
    causal = torch.ones(7, 7, dtype=torch.bool).tril().expand(2, 1, 7, 7)
    with torch.no_grad():
        for mask in (None, causal):
            got = named(input_ids=tokens, attention_mask=mask).logits
            assert torch.equal(got, port(input_ids=tokens, attention_mask=mask).logits)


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
    _, mixin, _ = PORTS[port]
    public = {"dream": "DreamModel", "nemotron": "NemotronDiffusionModel"}[port]
    code = (
        f"import {MIXIN_MODULES[port]} as call\n"
        "import dlmkit.models as models\n"
        f"mixin = vars(call)[{mixin.__name__!r}]\n"
        f"assert mixin in models.{public}.__mro__\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
