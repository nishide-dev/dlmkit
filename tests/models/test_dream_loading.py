"""Loading and saving the Dream network under the publishers' names.

A small checkpoint in the published layout (``config.json`` and safetensors
under the publishers' tensor names) is read with ``from_pretrained`` alone:
no conversion. The loading information is checked explicitly to be empty,
the tensors are the published ones, the default save writes the published
names and values, and reading the save back is again empty and equal. The
network's output is compared bit for bit with transformers' ``Qwen2Model`` and
the output layer called directly on the same weights.

The small file says ``torch_dtype: bfloat16``, as the published ones do, and
holds float32 tensors, so the tests that compare values ask for float32.
"""

import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import AutoModel, DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel

from dlmkit.models._network import DiffusionPreTrainedModel
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.protocols import _effective_capabilities
from dlmkit.types import DiffusionState
from tests.models.ports.test_ports import _tokens
from tests.support.bits import assert_same_bits
from tests.support.published_layouts import (
    layer_keys,
    tiny_dream_published,
    write_published,
)

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")


def _assert_empty(info: dict[str, Any]) -> None:
    assert set(info) == set(LOADING_INFO)
    for kind in LOADING_INFO:
        assert len(info[kind]) == 0, (kind, info[kind])


def _load_auto(directory: Path) -> DreamModel:
    model, info = AutoModel.from_pretrained(
        directory, dtype=torch.float32, output_loading_info=True
    )
    _assert_empty(info)
    assert type(model) is DreamModel
    return model


def test_a_published_checkpoint_loads_with_nothing_missing_unexpected_or_mismatched(
    tmp_path: Path,
) -> None:
    state, reference = write_published(tmp_path / "published", "dream")
    model = _load_auto(tmp_path / "published")
    assert type(model.config) is DreamConfig
    # The tensors are the published ones, under the published names.
    assert sorted(model.state_dict()) == sorted(state)
    assert sorted(state) == sorted(reference.state_dict())
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name], name)


def test_the_class_itself_loads_the_checkpoint(tmp_path: Path) -> None:
    state, _ = write_published(tmp_path / "published", "dream")
    # transformers' annotation (the model alone) does not describe the pair.
    model, info = cast(
        tuple[DreamModel, dict[str, Any]],
        DreamModel.from_pretrained(
            tmp_path / "published", dtype=torch.float32, output_loading_info=True
        ),
    )
    _assert_empty(info)
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name], name)


@pytest.mark.parametrize("original_format", [None, True, False])
def test_the_save_writes_the_published_names_and_values(
    tmp_path: Path, original_format: bool | None
) -> None:
    """With no renaming at loading, the save writes the published names
    whatever the value of ``save_original_format`` (and by default)."""
    state, _ = write_published(tmp_path / "published", "dream")
    model = _load_auto(tmp_path / "published")
    if original_format is None:
        model.save_pretrained(tmp_path / "saved")
    else:
        model.save_pretrained(tmp_path / "saved", save_original_format=original_format)
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert sorted(saved) == sorted(state)
    for name, value in state.items():
        assert_same_bits(saved[name], value, name)


def test_a_saved_model_reads_back_with_nothing_missing_and_the_same_values(
    tmp_path: Path,
) -> None:
    write_published(tmp_path / "published", "dream")
    model = _load_auto(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    again = _load_auto(tmp_path / "saved")
    assert sorted(again.state_dict()) == sorted(model.state_dict())
    for name, value in model.state_dict().items():
        assert_same_bits(again.state_dict()[name], value, name)
    assert again.config.to_dict() | {"_name_or_path": None} == (
        model.config.to_dict() | {"_name_or_path": None}
    )


def test_the_default_precision_is_the_files(tmp_path: Path) -> None:
    """transformers loads in the precision the configuration names."""
    state, _ = write_published(tmp_path / "published", "dream")
    model = DreamModel.from_pretrained(tmp_path / "published")
    assert model.dtype == torch.bfloat16
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name].to(torch.bfloat16), name)
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert {value.dtype for value in saved.values()} == {torch.bfloat16}


# --- The outputs --------------------------------------------------------------


def _padding() -> Tensor:
    """Valid positions of two rows of 12: the first padded on the left."""
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[0, :3] = False
    return valid


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize("padded", [False, True], ids=["full", "padded"])
@pytest.mark.parametrize("shift_logits", [True, False], ids=["shifted", "unshifted"])
def test_the_outputs_are_those_of_transformers_backbone(
    tmp_path: Path, shift_logits: bool, padded: bool, attention: str
) -> None:
    """The published model calls the backbone with a bidirectional mask and
    with positions counted from the first valid token, and gives each position
    the output of the one before it; the first valid position keeps its
    own."""
    state, _ = write_published(tmp_path / "published", "dream")
    model = DreamModel.from_pretrained(
        tmp_path / "published",
        dtype=torch.float32,
        attn_implementation=attention,
        shift_logits=shift_logits,
    ).eval()
    # The file's use_cache is kept.
    assert model.config.use_cache is True
    tokens = _tokens()
    valid = _padding() if padded else torch.ones(2, 12, dtype=torch.bool)
    backbone = Qwen2Model(model.config).eval()
    backbone.load_state_dict(
        {
            name.removeprefix("model."): value
            for name, value in state.items()
            if name.startswith("model.")
        },
        strict=True,
    )
    bias = None
    if padded:
        bias = torch.zeros(2, 1, 12, 12)
        bias.masked_fill_(~valid[:, None, None, :], torch.finfo(torch.float32).min)
    masks: Any = {"full_attention": bias}
    with torch.no_grad():
        actual = model(
            input_ids=tokens, attention_mask=valid if padded else None
        ).logits
        hidden = backbone(
            input_ids=tokens,
            attention_mask=masks,
            position_ids=(valid.long().cumsum(1) - 1).clamp(min=0),
            use_cache=False,
            is_causal=False,
        ).last_hidden_state
    expected = hidden @ state["lm_head.weight"].T
    if shift_logits:
        shifted = torch.cat([expected[:, :1], expected[:, :-1]], dim=1)
        first = valid & (valid.long().cumsum(1) == 1)
        expected = torch.where(first[..., None], expected, shifted)
    assert bool(expected.isfinite().all())
    assert_same_bits(actual[valid], expected[valid], "logits")


@pytest.mark.parametrize("call", ["shifted", "structured", "cached"])
def test_the_call_does_not_depend_on_return_dict(tmp_path: Path, call: str) -> None:
    """transformers' backbone returns a tuple under ``return_dict=False``;
    each of the call's three paths asks it for an output with names."""
    write_published(tmp_path, "dream")
    model = DreamModel.from_pretrained(tmp_path, dtype=torch.float32).eval()
    model.config.shift_logits = call == "shifted"
    structure = torch.ones(12, 12, dtype=torch.bool).tril(3).expand(2, 1, 12, 12)
    logits = []
    for return_dict in (True, False):
        model.config.return_dict = return_dict
        arguments: dict[str, Any] = {
            "shifted": {},
            "structured": {"attention_mask": structure},
            "cached": {"cache": DynamicCache()},
        }[call]
        with torch.no_grad():
            logits.append(model(input_ids=_tokens(), **arguments).logits)
    assert_same_bits(logits[1], logits[0], "logits")


def test_the_backbone_creates_no_cache_though_the_file_asks_for_one(
    tmp_path: Path,
) -> None:
    write_published(tmp_path / "published", "dream")
    model = DreamModel.from_pretrained(tmp_path / "published").eval()
    assert model.config.use_cache is True
    given: list[object] = []
    model.model.layers[0].register_forward_pre_hook(
        lambda module, args, kwargs: given.append(kwargs["cache"]), with_kwargs=True
    )
    with torch.no_grad():
        model(input_ids=_tokens())
        # transformers' own backbone reads the field and creates one: the
        # hook would see it.
        Qwen2Model.forward(model.model, input_ids=_tokens())
    assert given[0] is None
    assert given[1] is not None


# --- The declarations --------------------------------------------------------


def _tiny() -> DreamConfig:
    return DreamConfig(**tiny_dream_published())


def test_the_bases_of_the_network() -> None:
    assert DreamModel.__bases__ == (DiffusionPreTrainedModel, Qwen2PreTrainedModel)
    for name in ("capabilities", "forward"):
        assert name in vars(DreamModel), name


def test_the_declarations_of_the_network() -> None:
    assert DreamModel.config_class is DreamConfig
    assert DreamModel.base_model_prefix == "model"
    assert DreamModel._no_split_modules == ["Qwen2DecoderLayer"]
    assert DreamModel._tied_weights_keys == {
        "lm_head.weight": "model.embed_tokens.weight"
    }
    assert DreamModel.supports_gradient_checkpointing is True
    assert DreamModel._init_weights is Qwen2PreTrainedModel._init_weights
    assert DreamModel.reads_time is False
    assert DreamModel.reads_tokens is True
    assert DreamModel.state_type is DiffusionState
    assert DreamModel.cache_layer_types == (DynamicLayer,)


def test_the_capabilities_follow_the_shift() -> None:
    model = DreamModel(_tiny())
    unshifted = (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
    )
    for shift, expected in ((True, ("positionwise_time",)), (False, unshifted)):
        model.config.shift_logits = shift
        assert model.capabilities == expected
        # Declared by this class for its own forward.
        assert _effective_capabilities(model, "forward")[0] == expected


def test_the_model_generates_without_transformers_generation() -> None:
    """What it generates is in ``test_dream_generate.py``."""
    model = DreamModel(_tiny())
    assert not model.can_generate()
    assert callable(model.generate)
    assert "generate" in vars(DreamModel)


def test_the_embeddings_are_the_published_modules() -> None:
    model = DreamModel(_tiny())
    assert model.get_input_embeddings() is model.model.embed_tokens
    assert model.get_output_embeddings() is model.lm_head
    assert model.vocab_size == 64
    assert model.lm_head.weight is not model.model.embed_tokens.weight


# --- the class's own call ------------------------------------------------------


def _published_configuration() -> DreamConfig:
    return DreamConfig(**tiny_dream_published())


def test_the_state_dict_keys_and_the_tied_keys() -> None:
    torch.manual_seed(0)
    model = DreamModel(_published_configuration())
    assert set(model.state_dict()) == {"lm_head.weight"} | layer_keys(
        "model", 2, biases=True
    )
    head, embedding = "lm_head.weight", "model.embed_tokens.weight"
    assert DreamModel._tied_weights_keys == {head: embedding}
    state = model.state_dict(keep_vars=True)
    assert state[head] is not state[embedding]


def test_the_saved_network_and_its_pickle_are_those_of_the_class(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    model = DreamModel(_published_configuration()).eval()
    model.save_pretrained(tmp_path)
    saved = DreamConfig.from_pretrained(tmp_path)
    assert saved.architectures == [DreamModel.__name__]
    assert saved.model_type == DreamConfig.model_type
    loaded = DreamModel.from_pretrained(tmp_path)
    assert type(loaded) is DreamModel
    assert loaded.state_dict().keys() == model.state_dict().keys()
    copied = pickle.loads(pickle.dumps(model))
    assert type(copied) is DreamModel
    tokens = torch.randint(0, 60, (2, 7), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = model(input_ids=tokens).logits
        assert torch.equal(loaded.eval()(input_ids=tokens).logits, expected)
        assert torch.equal(copied(input_ids=tokens).logits, expected)


def test_a_subclass_that_overrides_forward_is_told_the_declaring_class() -> None:
    class Overriding(DreamModel):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return super().forward(*args, **kwargs)

    torch.manual_seed(0)
    declaration, why = _effective_capabilities(
        Overriding(_published_configuration()), "forward"
    )
    assert declaration == ()
    assert why == (
        "Overriding overrides forward after DreamModel declared "
        "capabilities, so they do not hold for Overriding; declare capabilities "
        "on the overriding class to opt in."
    )


def test_the_module_imports_first_without_a_cycle() -> None:
    code = (
        "import dlmkit.models.dream.modeling_dream as first\n"
        "import dlmkit.models as models\n"
        "assert models.DreamModel is first.DreamModel\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
